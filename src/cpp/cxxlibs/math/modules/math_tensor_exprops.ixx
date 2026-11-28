module;

#include <array>
#include <concepts>
#include <cstddef>
#include <mdspan>
#include <type_traits>
#include <utility>

export module math:tensor_exprops;
import :tensor_ops;
import :tensor_traits;
import :exprops;
import :expression;

namespace math::detail {
// The brace overload uses this leaf type to accept parameters and literals
// without evaluating either during graph construction.
template <typename T> struct tensor_entry : Expr<T> {
  tensor_entry(T value) : Expr<T>(value) {}

  template <IsExpr V>
    requires std::convertible_to<const expr_value_t<V> &, T>
  tensor_entry(const V &value) : Expr<T>(math::cast<T>(value)) {}
};

// Read a flat row-major entry by descending arrays. This avoids pointer
// arithmetic across subarray bounds and preserves references to graph entries.
template <typename T, std::size_t N>
constexpr const auto &array_entry(const T (&values)[N],
                                  std::size_t flat_index) {
  if constexpr (std::is_array_v<T>) {
    constexpr auto subarray_size =
        sizeof(T) / sizeof(std::remove_all_extents_t<T>);
    return array_entry(values[flat_index / subarray_size],
                       flat_index % subarray_size);
  } else {
    return values[flat_index];
  }
}

// Entries follow row-major order. An Expr/Param entry makes the result an Expr.
template <typename R, typename... Values>
auto construct_shaped(typename R::Shape shape, const Values &...values) {
  using Shape = typename R::Shape;
  if constexpr (Shape::rank_dynamic() == 0)
    static_assert(element_count(Shape{}) == sizeof...(Values),
                  "Tensor initializer count does not match its shape");
  if constexpr ((IsExpr<Values> || ...))
    return make_intrinsic(Intrinsic<IntrinsicOpType::TensorConstruct,
                                    R(intrinsic_value_t<Values>...)>{shape},
                          values...);
  else
    return Intrinsic<IntrinsicOpType::TensorConstruct,
                     R(expr_value_t<Values>...)>{shape}(values...);
}
} // namespace math::detail

export namespace math {

// Build a statically shaped Tensor, Vec or Matrix from row-major entries.
template <typename R, typename... Values>
  requires((detail::is_tensor<R> || detail::is_inline<R>) &&
           R::Shape::rank_dynamic() == 0 &&
           (std::convertible_to<const expr_value_t<Values> &,
                                typename R::value_type> &&
            ...))
auto construct(const Values &...values) {
  return detail::construct_shaped<R>(typename R::Shape{}, values...);
}

// The shape may have runtime extents; the entry count must match it.
template <typename T, std::size_t... E, typename... Values>
  requires((std::convertible_to<const expr_value_t<Values> &, T>) && ...)
auto tensor(std::extents<std::size_t, E...> shape, const Values &...values) {
  return detail::construct_shaped<Tensor<T, E...>>(shape, values...);
}

// Array extents determine the shape. Expr/Param entries become graph inputs.
// Plain values use a loop to avoid a template argument per element.
template <typename T, typename Array>
  requires(std::is_bounded_array_v<Array> &&
           std::convertible_to<
               const expr_value_t<std::remove_all_extents_t<Array>> &, T>)
auto tensor(const Array &values) {
  constexpr auto shape = []<std::size_t... Axis>(std::index_sequence<Axis...>) {
    return std::extents<std::size_t, std::extent_v<Array, Axis>...>{};
  }(std::make_index_sequence<std::rank_v<Array>>{});
  if constexpr (IsExpr<std::remove_all_extents_t<Array>>) {
    return [&]<std::size_t... I>(std::index_sequence<I...>) {
      return tensor<T>(shape, detail::array_entry(values, I)...);
    }(std::make_index_sequence<detail::element_count(shape)>{});
  } else {
    std::size_t flat_index = 0;
    return detail::generate_tensor_result<T, detail::ResultKind::Tensor>(
        shape, [&](const auto &) {
          return static_cast<T>(detail::array_entry(values, flat_index++));
        });
  }
}

// Braces need fixed-rank signatures for deduction; construction is shared.
// Deduce homogeneous source types before converting, so {int_variable, 1}
// does not narrow while binding a temporary float array.
template <typename T, typename Source, std::size_t N>
  requires(!std::same_as<T, Source> &&
           std::convertible_to<const expr_value_t<Source> &, T>)
auto tensor(const Source (&values)[N]) {
  return tensor<T, Source[N]>(values);
}
template <typename T, typename Source, std::size_t R, std::size_t C>
  requires(!std::same_as<T, Source> &&
           std::convertible_to<const expr_value_t<Source> &, T>)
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

template <typename LA, typename RA, typename A, typename B>
  requires((IsExpr<A> || IsExpr<B>) && TensorLike<expr_value_t<A>> &&
           TensorLike<expr_value_t<B>> &&
           detail::ProductAccumulable<expr_value_t<A>, expr_value_t<B>>)
auto contract(const A &left, const B &right) {
  using Left = detail::intrinsic_value_t<A>;
  using Right = detail::intrinsic_value_t<B>;
  using Result = decltype(math::contract<LA, RA>(
      std::declval<const Left &>(), std::declval<const Right &>()));
  constexpr auto left_axes = detail::axis_list<LA>::values;
  constexpr auto right_axes = detail::axis_list<RA>::values;
  return make_intrinsic(
      Intrinsic<IntrinsicOpType::Contract, Result(Left, Right)>{
          ContractAttributes{{left_axes.begin(), left_axes.end()},
                             {right_axes.begin(), right_axes.end()}}},
      left, right);
}

// Capture the shape by value; recheck source compatibility at each evaluation.
template <IsExpr T, std::integral Index, std::size_t... E>
  requires(detail::is_tensor<expr_value_t<T>> &&
           sizeof...(E) >= expr_value_t<T>::rank())
auto broadcast_to(const T &value,
                  const std::extents<Index, E...> &target_shape) {
  using Source = expr_value_t<T>;
  using Result = Tensor<typename Source::value_type, E...>;
  static_assert(detail::static_axes_broadcastable<typename Source::Shape,
                                                  typename Result::Shape>(),
                "Incompatible static broadcast dimensions");
  auto normalized_shape = [&]<std::size_t... I>(std::index_sequence<I...>) {
    return typename Result::Shape{std::array<std::size_t, sizeof...(E)>{
        detail::checked_extent(target_shape.extent(I))...}};
  }(std::make_index_sequence<sizeof...(E)>{});
  return make_intrinsic(
      Intrinsic<IntrinsicOpType::BroadcastTo, Result(Source)>{normalized_shape},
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

} // namespace math
