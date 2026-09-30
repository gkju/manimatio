module;

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <mdspan>
#include <stdexcept>
#include <type_traits>
#include <utility>

export module math:tensor_exprops;
import :tensor_ops;
import :tensor_traits;
import :exprops;
import :expression;

// These adapters build host FuncNode callbacks around the eager operations.
// CUDA C++/JIT lowering will need explicit operation descriptors here: the
// current graph records dependencies, but sees the callbacks as OpaqueFunc.
namespace math::detail {
// Keep tracked and immutable inputs; snapshot raw mutable values and readers.
template <typename T> auto tensor_operand(const T &value) {
  if constexpr (IsExpr<T> || is_tensor<std::remove_cvref_t<T>> ||
                is_compact<std::remove_cvref_t<T>> || !TensorLike<T>) {
    return value;
  } else {
    return generate_result<element_t<T>, ResultKind::Tensor>(
        read_shape(value), [&](const auto &index) {
          return static_cast<element_t<T>>(indexed(value, index));
        });
  }
}

// Connect the callable to operand nodes without evaluating any dependencies.
template <typename F, typename... T> auto lift_tensor(F f, const T &...value) {
  return math::apply(std::move(f), tensor_operand(value)...);
}

// Require both a graph dependency and a tensor value; scalar partners are fine.
template <typename A, typename B>
concept TensorExpressionOperands =
    (IsExpr<A> || IsExpr<B>) &&
    EagerTensorOperands<expr_value_t<A>, expr_value_t<B>>;
template <typename T>
concept TensorExpression = IsExpr<T> && TensorLike<expr_value_t<T>>;

// The brace overload uses this leaf type to accept parameters and literals
// without evaluating either during graph construction.
template <typename T> struct tensor_entry : Expr<T> {
  tensor_entry(T value) : Expr<T>(value) {}

  template <IsExpr V>
    requires std::convertible_to<expr_value_t<V>, T>
  tensor_entry(const V &value) : Expr<T>(convert(value)) {}

private:
  // Reuse matching expression nodes; defer casts of reactive values.
  template <IsExpr V> static Expr<T> convert(const V &value) {
    if constexpr (std::same_as<expr_value_t<V>, T>)
      return Expr<T>(value.get_node());
    else
      return math::apply([](const auto &v) { return static_cast<T>(v); },
                         value);
  }
};

// Read a flat row-major entry by descending arrays. This avoids pointer
// arithmetic across subarray bounds and preserves references to graph entries.
template <typename T, std::size_t N>
constexpr const auto &array_entry(const T (&values)[N], std::size_t index) {
  if constexpr (std::is_array_v<T>) {
    constexpr auto stride = sizeof(T) / sizeof(std::remove_all_extents_t<T>);
    return array_entry(values[index / stride], index % stride);
  } else {
    return values[index];
  }
}
} // namespace math::detail

export namespace math {

// Construct row-major values; any reactive entry makes the whole result lazy.
template <typename T, std::size_t... E, typename... Values>
  requires((std::convertible_to<expr_value_t<Values>, T>) && ...)
auto tensor(std::extents<std::size_t, E...> shape, const Values &...values) {
  using Shape = decltype(shape);
  if constexpr (Shape::rank_dynamic() == 0)
    static_assert(detail::element_count(Shape{}) == sizeof...(Values),
                  "Tensor initializer count does not match its shape");
  else if (detail::element_count(shape) != sizeof...(Values))
    throw std::invalid_argument(
        "Tensor initializer count does not match its shape");
  auto build = [shape](const auto &...items) {
    std::array<T, sizeof...(items)> flat{static_cast<T>(items)...};
    MutableTensor<T, E...> result(shape);
    std::copy(flat.begin(), flat.end(), result.view().data_handle());
    return std::move(result).freeze();
  };
  if constexpr ((IsExpr<Values> || ...))
    return math::apply(build, values...);
  else
    return build(values...);
}

// Infer dimensions from the array type. Only reactive entries need individual
// graph arguments; eager arrays use a loop regardless of their element count.
template <typename T, typename Array>
  requires(
      std::is_bounded_array_v<Array> &&
      std::convertible_to<expr_value_t<std::remove_all_extents_t<Array>>, T>)
auto tensor(const Array &values) {
  constexpr auto shape = []<std::size_t... Axis>(std::index_sequence<Axis...>) {
    return std::extents<std::size_t, std::extent_v<Array, Axis>...>{};
  }(std::make_index_sequence<std::rank_v<Array>>{});
  if constexpr (IsExpr<std::remove_all_extents_t<Array>>) {
    return [&]<std::size_t... I>(std::index_sequence<I...>) {
      return tensor<T>(shape, detail::array_entry(values, I)...);
    }(std::make_index_sequence<detail::element_count(shape)>{});
  } else {
    std::size_t next = 0;
    return detail::generate_result<T, detail::ResultKind::Tensor>(
        shape, [&](const auto &) {
          return static_cast<T>(detail::array_entry(values, next++));
        });
  }
}

// Braces need fixed-rank signatures for deduction; construction is shared.
// Deduce homogeneous source types before converting, so {int_variable, 1}
// does not narrow while binding a temporary float array.
template <typename T, typename Source, std::size_t N>
  requires(!std::same_as<T, Source> &&
           std::convertible_to<expr_value_t<Source>, T>)
auto tensor(const Source (&values)[N]) {
  return tensor<T, Source[N]>(values);
}
template <typename T, typename Source, std::size_t R, std::size_t C>
  requires(!std::same_as<T, Source> &&
           std::convertible_to<expr_value_t<Source>, T>)
auto tensor(const Source (&values)[R][C]) {
  return tensor<T, Source[R][C]>(values);
}
template <typename T, std::size_t N> auto tensor(const T (&values)[N]) {
  return tensor<T, T[N]>(values);
}
template <typename T, std::size_t R, std::size_t C>
auto tensor(const T (&values)[R][C]) {
  return tensor<T, T[R][C]>(values);
}
template <typename T, std::size_t N>
auto tensor(const detail::tensor_entry<T> (&values)[N]) {
  return tensor<T, detail::tensor_entry<T>[N]>(values);
}
template <typename T, std::size_t R, std::size_t C>
auto tensor(const detail::tensor_entry<T> (&values)[R][C]) {
  return tensor<T, detail::tensor_entry<T>[R][C]>(values);
}

// Eager kernels recheck dynamic shapes whenever the operand nodes evaluate.
template <typename A, typename B>
  requires((IsExpr<A> || IsExpr<B>) && TensorLike<expr_value_t<A>> &&
           TensorLike<expr_value_t<B>> && expr_value_t<A>::rank() > 0 &&
           expr_value_t<B>::rank() > 0)
auto matmul(const A &a, const B &b) {
  return detail::lift_tensor(
      [](const auto &x, const auto &y) { return math::matmul(x, y); }, a, b);
}
template <typename LA, typename RA, typename A, typename B>
  requires((IsExpr<A> || IsExpr<B>) && TensorLike<expr_value_t<A>> &&
           TensorLike<expr_value_t<B>>)
auto contract(const A &a, const B &b) {
  return detail::lift_tensor(
      [](const auto &x, const auto &y) { return math::contract<LA, RA>(x, y); },
      a, b);
}

// Capture the shape by value; recheck source compatibility at each evaluation.
template <IsExpr T, std::integral Index, std::size_t... E>
  requires(detail::is_tensor<expr_value_t<T>> &&
           sizeof...(E) >= expr_value_t<T>::rank())
auto broadcast_to(const T &value,
                  const std::extents<Index, E...> &target_shape) {
  return math::apply(
      [target_shape](const auto &v) {
        return math::broadcast_to(v, target_shape);
      },
      value);
}

// Build the same captured shape from template extents and dynamic sizes.
template <std::size_t... E, IsExpr T, std::integral... Sizes>
  requires(detail::is_tensor<expr_value_t<T>> &&
           sizeof...(E) >= expr_value_t<T>::rank() &&
           sizeof...(Sizes) == std::extents<std::size_t, E...>::rank_dynamic())
auto broadcast_to(const T &value, Sizes... sizes) {
  return math::broadcast_to(
      value, std::extents<std::size_t, E...>{detail::checked_extent(sizes)...});
}

// Lookup here also finds tensor operators for readers from other namespaces.
template <typename A, typename B>
  requires detail::TensorExpressionOperands<A, B>
auto operator+(const A &a, const B &b) {
  return detail::lift_tensor([](const auto &x, const auto &y) { return x + y; },
                             a, b);
}

template <typename A, typename B>
  requires detail::TensorExpressionOperands<A, B>
auto operator-(const A &a, const B &b) {
  return detail::lift_tensor([](const auto &x, const auto &y) { return x - y; },
                             a, b);
}

template <typename A, typename B>
  requires detail::TensorExpressionOperands<A, B>
auto operator*(const A &a, const B &b) {
  return detail::lift_tensor([](const auto &x, const auto &y) { return x * y; },
                             a, b);
}

template <typename A, typename B>
  requires detail::TensorExpressionOperands<A, B>
auto operator/(const A &a, const B &b) {
  return detail::lift_tensor([](const auto &x, const auto &y) { return x / y; },
                             a, b);
}

template <detail::TensorExpression T> auto operator-(const T &value) {
  return detail::lift_tensor([](const auto &x) { return -x; }, value);
}

// Keep the conversion in the graph so parameter updates recalculate it.
template <typename R, detail::TensorExpression T>
  requires requires(const expr_value_t<T> &value) { math::astype<R>(value); }
auto astype(const T &value) {
  return detail::lift_tensor([](const auto &x) { return math::astype<R>(x); },
                             value);
}

template <detail::TensorExpression T> auto sin(const T &value) {
  return detail::lift_tensor([](const auto &x) { return math::sin(x); }, value);
}

template <detail::TensorExpression T> auto cos(const T &value) {
  return detail::lift_tensor([](const auto &x) { return math::cos(x); }, value);
}

template <detail::TensorExpression T> auto tan(const T &value) {
  return detail::lift_tensor([](const auto &x) { return math::tan(x); }, value);
}

template <detail::TensorExpression T> auto asin(const T &value) {
  return detail::lift_tensor([](const auto &x) { return math::asin(x); },
                             value);
}

template <detail::TensorExpression T> auto acos(const T &value) {
  return detail::lift_tensor([](const auto &x) { return math::acos(x); },
                             value);
}

template <detail::TensorExpression T> auto atan(const T &value) {
  return detail::lift_tensor([](const auto &x) { return math::atan(x); },
                             value);
}

template <detail::TensorExpression T> auto exp(const T &value) {
  return detail::lift_tensor([](const auto &x) { return math::exp(x); }, value);
}

template <detail::TensorExpression T> auto log(const T &value) {
  return detail::lift_tensor([](const auto &x) { return math::log(x); }, value);
}

template <detail::TensorExpression T> auto sqrt(const T &value) {
  return detail::lift_tensor([](const auto &x) { return math::sqrt(x); },
                             value);
}

template <detail::TensorExpression T> auto abs(const T &value) {
  return detail::lift_tensor([](const auto &x) { return math::abs(x); }, value);
}

template <typename A, typename B>
  requires detail::TensorExpressionOperands<A, B>
auto atan2(const A &a, const B &b) {
  return detail::lift_tensor(
      [](const auto &x, const auto &y) { return math::atan2(x, y); }, a, b);
}

template <typename A, typename B>
  requires detail::TensorExpressionOperands<A, B>
auto pow(const A &a, const B &b) {
  return detail::lift_tensor(
      [](const auto &x, const auto &y) { return math::pow(x, y); }, a, b);
}

template <typename A, typename B>
  requires detail::TensorExpressionOperands<A, B>
auto min(const A &a, const B &b) {
  return detail::lift_tensor(
      [](const auto &x, const auto &y) { return math::min(x, y); }, a, b);
}

template <typename A, typename B>
  requires detail::TensorExpressionOperands<A, B>
auto max(const A &a, const B &b) {
  return detail::lift_tensor(
      [](const auto &x, const auto &y) { return math::max(x, y); }, a, b);
}

} // namespace math
