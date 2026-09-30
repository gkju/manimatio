module;

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <functional>
#include <mdspan>
#include <stdexcept>
#include <type_traits>
#include <utility>

export module math:tensor_ops;
import :tensor_traits;
import :tensor;
import :vec;
import :matrix;

// Shape inference and CPU evaluation live here; graph construction is in
// :tensor_exprops so the same value operations can be used without a graph.
export namespace math {
// Ordered contraction axes; left and right lists are paired by position.
template <std::size_t... I> using axes = std::index_sequence<I...>;
} // namespace math

namespace math::detail {
// Keep declared static extents when available. Other readers use dynamic
// extents, while scalar operands have rank zero.
template <typename T> auto operand_shape_type() {
  using V = std::remove_cvref_t<T>;
  if constexpr (!TensorLike<V>)
    return std::type_identity<std::extents<std::size_t>>{};
  else if constexpr (requires { typename V::Shape; })
    return std::type_identity<typename V::Shape>{};
  else if constexpr (requires { typename V::extents_type; })
    return std::type_identity<typename V::extents_type>{};
  else
    return std::type_identity<std::dextents<std::size_t, V::rank()>>{};
}
template <typename T>
using shape_t = typename decltype(operand_shape_type<T>())::type;

// Validate runtime sizes against static metadata before constructing extents.
template <TensorLike T> auto read_shape(const T &value) {
  std::array<std::size_t, std::remove_cvref_t<T>::rank()> sizes{};
  for (std::size_t axis = 0; axis < sizes.size(); ++axis)
    sizes[axis] = checked_extent(value.extent(axis));
  using S = shape_t<T>;
  for (std::size_t axis = 0; axis < sizes.size(); ++axis)
    if (S::static_extent(axis) != DynExtent &&
        S::static_extent(axis) != sizes[axis])
      throw std::invalid_argument(
          "Reader extent disagrees with its static shape");
  auto shape = [&]<std::size_t... I>(std::index_sequence<I...>) {
    return std::extents<std::size_t, S::static_extent(I)...>{sizes};
  }(std::make_index_sequence<S::rank()>{});
  element_count(shape);
  return shape;
}

// Prefer the declared value type: indexing may return a borrowing proxy.
// Readers returning values or references can omit both aliases.
template <typename T> auto operand_element_type() {
  using V = std::remove_cvref_t<T>;
  if constexpr (!TensorLike<V>)
    return std::type_identity<V>{};
  else if constexpr (requires { typename V::value_type; })
    return std::type_identity<std::remove_cv_t<typename V::value_type>>{};
  else if constexpr (requires { typename V::element_type; })
    return std::type_identity<std::remove_cv_t<typename V::element_type>>{};
  else
    return std::type_identity<std::remove_cvref_t<decltype(indexed(
        std::declval<const V &>(), std::array<std::size_t, V::rank()>{}))>>{};
}
template <typename T>
using element_t = typename decltype(operand_element_type<T>())::type;

// Vec and Matrix keep their elements inline instead of sharing a heap buffer.
template <typename T> inline constexpr bool is_compact = false;
template <typename T, std::size_t N>
inline constexpr bool is_compact<Vec<T, N>> = true;
template <typename T, std::size_t R, std::size_t C>
inline constexpr bool is_compact<Matrix<T, R, C>> = true;

// Immutable tensors can be captured by sharing storage, without a deep copy.
template <typename T> inline constexpr bool is_tensor = false;
template <typename T, std::size_t... E>
inline constexpr bool is_tensor<Tensor<T, E...>> = true;

enum class ResultKind { Scalar, Compact, Tensor };

// Keep rank 1/2 results inline only for operations on Vec/Matrix and scalars.
template <typename Shape, typename... T>
inline constexpr ResultKind elementwise_result =
    (Shape::rank() == 1 || Shape::rank() == 2) &&
            ((is_compact<std::remove_cvref_t<T>> || !TensorLike<T>) && ...)
        ? ResultKind::Compact
        : ResultKind::Tensor;

template <typename Shape, typename... T>
inline constexpr ResultKind contraction_result =
    Shape::rank() == 0 ? ResultKind::Scalar : elementwise_result<Shape, T...>;

// Fill a result from logical coordinates. The caller chooses scalar, inline
// Vec/Matrix or owning Tensor storage explicitly.
template <typename R, ResultKind Kind, std::size_t... E, typename F>
auto generate_result(const std::extents<std::size_t, E...> &shape, F &&f) {
  using Shape = std::extents<std::size_t, E...>;
  static_assert(Kind != ResultKind::Scalar || Shape::rank() == 0);
  static_assert(Kind != ResultKind::Compact || Shape::rank() == 1 ||
                Shape::rank() == 2);
  element_count(shape);
  if constexpr (Kind == ResultKind::Scalar) {
    return static_cast<R>(std::invoke(f, std::array<std::size_t, 0>{}));
  } else {
    auto work = [&] {
      if constexpr (Kind == ResultKind::Compact && Shape::rank() == 1)
        return Vec<R, Shape::static_extent(0)>{};
      else if constexpr (Kind == ResultKind::Compact && Shape::rank() == 2)
        return Matrix<R, Shape::static_extent(0), Shape::static_extent(1)>{};
      else
        return MutableTensor<R, E...>(shape);
    }();
    // Fresh results are dense and visited in storage order.
    auto *out = work.view().data_handle();
    for_each_index(shape,
                   [&](const auto &index) { *out++ = std::invoke(f, index); });
    if constexpr (is_compact<decltype(work)>)
      return work;
    else
      return std::move(work).freeze();
  }
}

// Turn a compile-time shape calculation into the result's extents type.
template <auto Dimensions, std::size_t... I>
auto shape_from_dimensions(std::index_sequence<I...>)
    -> std::extents<std::size_t, Dimensions[I]...>;
template <auto Dimensions>
using dimensions_shape_t = decltype(shape_from_dimensions<Dimensions>(
    std::make_index_sequence<Dimensions.size()>{}));

// Match equal sizes or stretch a singleton; 0 with 1 stays empty.
constexpr std::size_t broadcast_extent(std::size_t a, std::size_t b) {
  if (a == b)
    return a;
  if (a == 1)
    return b;
  if (b == 1)
    return a;
  throw std::invalid_argument("Incompatible broadcast dimensions");
}

// Keep what the types prove; dynamic compatibility is checked at evaluation.
constexpr std::size_t static_broadcast_extent(std::size_t a, std::size_t b) {
  if (a == DynExtent && b == DynExtent)
    return DynExtent;
  if (a == DynExtent)
    return b == 1 ? DynExtent : b;
  if (b == DynExtent)
    return a == 1 ? DynExtent : a;
  return broadcast_extent(a, b);
}

// Present static metadata through the same interface as runtime extents.
template <typename Shape> struct static_shape {
  static constexpr std::size_t rank() { return Shape::rank(); }
  constexpr std::size_t extent(std::size_t axis) const {
    return Shape::static_extent(axis);
  }
};

// Align trailing axes; matmul excludes its final two matrix axes first.
template <typename Shape>
constexpr std::size_t aligned_extent(const Shape &shape, std::size_t rank,
                                     std::size_t axis,
                                     std::size_t excluded = 0) {
  const auto source_rank = Shape::rank() - std::min(Shape::rank(), excluded);
  return axis < rank - source_rank ? 1
                                   : shape.extent(axis - (rank - source_rank));
}

// Static and runtime inference share alignment, but handle unknown sizes
// differently through the supplied extent combiner.
template <typename SA, typename SB, typename Combine>
constexpr auto broadcast_dimensions(const SA &a, const SB &b, Combine combine) {
  constexpr auto rank = std::max(SA::rank(), SB::rank());
  std::array<std::size_t, rank> result{};
  for (std::size_t axis = 0; axis < rank; ++axis)
    result[axis] =
        combine(aligned_extent(a, rank, axis), aligned_extent(b, rank, axis));
  return result;
}

// Infer the result type's dimensions and reject incompatible static axes.
template <typename A, typename B> consteval auto broadcast_dimensions() {
  return broadcast_dimensions(static_shape<shape_t<A>>{},
                              static_shape<shape_t<B>>{},
                              static_broadcast_extent);
}

// Scalars participate in broadcasting as rank-zero operands.
template <typename T> auto operand_shape(const T &value) {
  if constexpr (TensorLike<T>)
    return read_shape(value);
  else
    return std::extents<std::size_t>{};
}

// Fill the inferred shape with checked runtime sizes from both operands.
template <typename A, typename B> auto broadcast_shape(const A &a, const B &b) {
  using Out = dimensions_shape_t<broadcast_dimensions<A, B>()>;
  return Out{broadcast_dimensions(operand_shape(a), operand_shape(b),
                                  broadcast_extent)};
}

// Map an output coordinate back to an operand; singleton axes use index zero.
template <typename T, std::size_t Rank>
decltype(auto) broadcast_read(const T &value,
                              const std::array<std::size_t, Rank> &out) {
  if constexpr (!TensorLike<T>) {
    return (value);
  } else {
    constexpr auto rank = std::remove_cvref_t<T>::rank();
    std::array<std::size_t, rank> index{};
    for (std::size_t axis = 0; axis < rank; ++axis)
      index[axis] = value.extent(axis) == 1 ? 0 : out[Rank - rank + axis];
    return indexed(value, index);
  }
}

// Apply a scalar callable to logical elements, respecting the reader's strides.
template <typename F, TensorLike T> auto map_unary(F f, const T &value) {
  using R = std::remove_cvref_t<std::invoke_result_t<F, element_t<T>>>;
  auto shape = read_shape(value);
  return generate_result<R, elementwise_result<decltype(shape), T>>(
      shape,
      [&](const auto &index) { return std::invoke(f, indexed(value, index)); });
}

// Broadcast both inputs, then apply a scalar callable to each pair of values.
template <typename F, typename A, typename B>
auto map_binary(F f, const A &a, const B &b) {
  using R =
      std::remove_cvref_t<std::invoke_result_t<F, element_t<A>, element_t<B>>>;
  auto shape = broadcast_shape(a, b);
  return generate_result<R, elementwise_result<decltype(shape), A, B>>(
      shape, [&](const auto &index) {
        return std::invoke(f, broadcast_read(a, index),
                           broadcast_read(b, index));
      });
}

// Plain scalar partners are arithmetic values. Invalid operands must fail the
// constraint before return-type deduction instantiates a tensor kernel.
template <typename T>
concept TensorOperand =
    TensorLike<T> || std::is_arithmetic_v<std::remove_cvref_t<T>>;
template <typename A, typename B>
concept EagerTensorOperands =
    (TensorLike<A> || TensorLike<B>) && TensorOperand<A> && TensorOperand<B>;

// Let scalar arithmetic determine promotion and the accumulation type.
template <typename A, typename B>
using product_t = std::remove_cvref_t<decltype(std::declval<element_t<A>>() *
                                               std::declval<element_t<B>>())>;
template <typename A, typename B>
using sum_product_t =
    std::remove_cvref_t<decltype(std::declval<product_t<A, B>>() +
                                 std::declval<product_t<A, B>>())>;

// Dynamic contraction sizes are checked later, when values are available.
consteval void check_static_contraction(std::size_t a, std::size_t b) {
  if (a != DynExtent && b != DynExtent && a != b)
    throw "Incompatible static contraction dimensions";
}

// Broadcast batch axes and omit the implicit row/column axis of vector inputs.
template <typename SA, typename SB, typename Combine>
constexpr auto matmul_dimensions(const SA &a, const SB &b, Combine combine) {
  constexpr std::size_t ar = SA::rank(), br = SB::rank();
  constexpr auto ab = ar > 2 ? ar - 2 : 0, bb = br > 2 ? br - 2 : 0;
  constexpr auto batches = std::max(ab, bb);
  std::array<std::size_t, batches + (ar != 1) + (br != 1)> sizes{};
  for (std::size_t i = 0; i < batches; ++i)
    sizes[i] = combine(aligned_extent(a, batches, i, 2),
                       aligned_extent(b, batches, i, 2));
  if constexpr (ar != 1)
    sizes[batches] = a.extent(ar - 2);
  if constexpr (br != 1)
    sizes.back() = b.extent(br - 1);
  return sizes;
}

template <TensorLike A, TensorLike B> consteval auto matmul_dimensions() {
  using SA = shape_t<A>;
  using SB = shape_t<B>;
  check_static_contraction(
      SA::static_extent(SA::rank() - 1),
      SB::static_extent(SB::rank() == 1 ? 0 : SB::rank() - 2));
  return matmul_dimensions(static_shape<SA>{}, static_shape<SB>{},
                           static_broadcast_extent);
}

// Make the axis pack iterable during shape inference and evaluation.
template <typename Axes> struct axis_list;
template <std::size_t... I> struct axis_list<axes<I...>> {
  static constexpr std::array<std::size_t, sizeof...(I)> values{I...};
};

// Compute free axes once; each output element reuses the same index map.
template <std::size_t Rank, typename Axes> consteval auto free_axes() {
  constexpr auto reduced = axis_list<Axes>::values;
  if constexpr (valid_axes<Rank>(reduced)) {
    std::array<std::size_t, Rank - reduced.size()> result{};
    std::size_t next = 0;
    for (std::size_t axis = 0; axis < Rank; ++axis)
      if (std::find(reduced.begin(), reduced.end(), axis) == reduced.end())
        result[next++] = axis;
    return result;
  }
}

// Pair reduction axes by list position; retain free left axes, then free right
// axes, in their original order.
template <typename LA, typename RA, TensorLike A, TensorLike B>
consteval auto contraction_dimensions() {
  using SA = shape_t<A>;
  using SB = shape_t<B>;
  constexpr auto left = axis_list<LA>::values;
  constexpr auto right = axis_list<RA>::values;
  static_assert(left.size() == right.size(),
                "Contraction axis lists must have equal length");
  static_assert(valid_axes<SA::rank()>(left), "Invalid left contraction axes");
  static_assert(valid_axes<SB::rank()>(right),
                "Invalid right contraction axes");
  // Guard the rank calculation so invalid axis lists do not underflow it.
  if constexpr (left.size() == right.size() && valid_axes<SA::rank()>(left) &&
                valid_axes<SB::rank()>(right)) {
    for (std::size_t i = 0; i < left.size(); ++i)
      check_static_contraction(SA::static_extent(left[i]),
                               SB::static_extent(right[i]));
    std::array<std::size_t, SA::rank() + SB::rank() - 2 * left.size()> sizes{};
    std::size_t next = 0;
    for (auto axis : free_axes<SA::rank(), LA>())
      sizes[next++] = SA::static_extent(axis);
    for (auto axis : free_axes<SB::rank(), RA>())
      sizes[next++] = SB::static_extent(axis);
    return sizes;
  }
}
} // namespace math::detail

export namespace math {

// Matrix products over trailing axes, with broadcast batches and vector
// promotion. Two vectors contract to a scalar.
template <TensorLike A, TensorLike B>
  requires(std::remove_cvref_t<A>::rank() > 0 &&
           std::remove_cvref_t<B>::rank() > 0)
auto matmul(const A &a, const B &b) {
  constexpr std::size_t ar = std::remove_cvref_t<A>::rank(),
                        br = std::remove_cvref_t<B>::rank();
  constexpr auto ab = ar > 2 ? ar - 2 : 0, bb = br > 2 ? br - 2 : 0;
  using Out = detail::dimensions_shape_t<detail::matmul_dimensions<A, B>()>;
  constexpr auto batches = Out::rank() - (ar != 1) - (br != 1);
  using R = detail::sum_product_t<A, B>;
  auto sa = detail::read_shape(a);
  auto sb = detail::read_shape(b);
  const auto inner = sa.extent(ar - 1);
  if (inner != sb.extent(br == 1 ? 0 : br - 2))
    throw std::invalid_argument("Incompatible matmul contraction dimensions");
  auto sizes = detail::matmul_dimensions(sa, sb, detail::broadcast_extent);
  return detail::generate_result<R, detail::contraction_result<Out, A, B>>(
      Out{sizes}, [&](const auto &out) {
        std::array<std::size_t, ar> ai{};
        std::array<std::size_t, br> bi{};
        for (std::size_t i = 0; i < ab; ++i)
          ai[i] = sa.extent(i) == 1 ? 0 : out[batches - ab + i];
        for (std::size_t i = 0; i < bb; ++i)
          bi[i] = sb.extent(i) == 1 ? 0 : out[batches - bb + i];
        if constexpr (ar != 1)
          ai[ar - 2] = out[batches];
        if constexpr (br != 1)
          bi[br - 1] = out[batches + (ar != 1)];
        R sum{};
        for (std::size_t k = 0; k < inner; ++k) {
          ai[ar - 1] = k;
          bi[br == 1 ? 0 : br - 2] = k;
          sum += detail::indexed(a, ai) * detail::indexed(b, bi);
        }
        return sum;
      });
}

// Sum over paired axes; output keeps free left axes before free right axes.
// Empty axis lists give an outer product; reducing every axis gives a scalar.
template <typename LeftAxes, typename RightAxes, TensorLike A, TensorLike B>
auto contract(const A &a, const B &b) {
  using Out = detail::dimensions_shape_t<
      detail::contraction_dimensions<LeftAxes, RightAxes, A, B>()>;
  using R = detail::sum_product_t<A, B>;
  constexpr auto left = detail::axis_list<LeftAxes>::values;
  constexpr auto right = detail::axis_list<RightAxes>::values;
  auto sa = detail::read_shape(a);
  auto sb = detail::read_shape(b);
  constexpr auto left_free =
      detail::free_axes<decltype(sa)::rank(), LeftAxes>();
  constexpr auto right_free =
      detail::free_axes<decltype(sb)::rank(), RightAxes>();
  std::array<std::size_t, left.size()> reduced{};
  for (std::size_t i = 0; i < left.size(); ++i) {
    reduced[i] = sa.extent(left[i]);
    if (reduced[i] != sb.extent(right[i]))
      throw std::invalid_argument("Incompatible contraction dimensions");
  }
  auto reduction = std::dextents<std::size_t, left.size()>{reduced};
  detail::element_count(reduction);
  std::array<std::size_t, Out::rank()> sizes{};
  std::size_t next = 0;
  for (auto axis : left_free)
    sizes[next++] = sa.extent(axis);
  for (auto axis : right_free)
    sizes[next++] = sb.extent(axis);
  return detail::generate_result<R, detail::contraction_result<Out, A, B>>(
      Out{sizes}, [&](const auto &out) {
        std::array<std::size_t, std::remove_cvref_t<A>::rank()> ai{};
        std::array<std::size_t, std::remove_cvref_t<B>::rank()> bi{};
        std::size_t position = 0;
        for (auto axis : left_free)
          ai[axis] = out[position++];
        for (auto axis : right_free)
          bi[axis] = out[position++];
        R sum{};
        detail::for_each_index(reduction, [&](const auto &index) {
          for (std::size_t i = 0; i < left.size(); ++i) {
            ai[left[i]] = index[i];
            bi[right[i]] = index[i];
          }
          sum += detail::indexed(a, ai) * detail::indexed(b, bi);
        });
        return sum;
      });
}

// Return a broadcast view with shared ownership of the input's storage.
template <typename T, std::size_t... From, std::integral Index,
          std::size_t... Target>
  requires(sizeof...(Target) >= sizeof...(From))
auto broadcast_to(const Tensor<T, From...> &value,
                  const std::extents<Index, Target...> &target_shape) {
  return value.broadcast_to(target_shape);
}

template <std::size_t... E, typename T, std::size_t... From,
          std::integral... Sizes>
  requires requires(const Tensor<T, From...> &value, Sizes... sizes) {
    value.template broadcast_to<E...>(sizes...);
  }
auto broadcast_to(const Tensor<T, From...> &value, Sizes... sizes) {
  return value.template broadcast_to<E...>(sizes...);
}

// Arithmetic operators are elementwise; matmul and contract perform reductions.
template <typename A, typename B>
  requires detail::EagerTensorOperands<A, B>
auto operator+(const A &a, const B &b) {
  return detail::map_binary(std::plus<>{}, a, b);
}

template <typename A, typename B>
  requires detail::EagerTensorOperands<A, B>
auto operator-(const A &a, const B &b) {
  return detail::map_binary(std::minus<>{}, a, b);
}

template <typename A, typename B>
  requires detail::EagerTensorOperands<A, B>
auto operator*(const A &a, const B &b) {
  return detail::map_binary(std::multiplies<>{}, a, b);
}

template <typename A, typename B>
  requires detail::EagerTensorOperands<A, B>
auto operator/(const A &a, const B &b) {
  return detail::map_binary(std::divides<>{}, a, b);
}

template <TensorLike T> auto operator-(const T &value) {
  return detail::map_unary(std::negate<>{}, value);
}

// Convert elements explicitly, preserving logical shape and compact storage.
// Narrowing follows static_cast; ordinary arithmetic still uses C++ promotion.
template <typename R, TensorLike T>
  requires(std::is_arithmetic_v<R> &&
           requires(detail::element_t<T> x) { static_cast<R>(x); })
auto astype(const T &value) {
  return detail::map_unary([](const auto &x) { return static_cast<R>(x); },
                           value);
}

// Scalar math determines each result element's type, e.g. sqrt(int) gives
// double.
template <TensorLike T> auto sin(const T &value) {
  return detail::map_unary([](auto x) { return std::sin(x); }, value);
}

template <TensorLike T> auto cos(const T &value) {
  return detail::map_unary([](auto x) { return std::cos(x); }, value);
}

template <TensorLike T> auto tan(const T &value) {
  return detail::map_unary([](auto x) { return std::tan(x); }, value);
}

template <TensorLike T> auto asin(const T &value) {
  return detail::map_unary([](auto x) { return std::asin(x); }, value);
}

template <TensorLike T> auto acos(const T &value) {
  return detail::map_unary([](auto x) { return std::acos(x); }, value);
}

template <TensorLike T> auto atan(const T &value) {
  return detail::map_unary([](auto x) { return std::atan(x); }, value);
}

template <TensorLike T> auto exp(const T &value) {
  return detail::map_unary([](auto x) { return std::exp(x); }, value);
}

template <TensorLike T> auto log(const T &value) {
  return detail::map_unary([](auto x) { return std::log(x); }, value);
}

template <TensorLike T> auto sqrt(const T &value) {
  return detail::map_unary([](auto x) { return std::sqrt(x); }, value);
}

template <TensorLike T> auto abs(const T &value) {
  return detail::map_unary([](auto x) { return std::abs(x); }, value);
}

template <typename A, typename B>
  requires detail::EagerTensorOperands<A, B>
auto atan2(const A &a, const B &b) {
  return detail::map_binary([](auto x, auto y) { return std::atan2(x, y); }, a,
                            b);
}

template <typename A, typename B>
  requires detail::EagerTensorOperands<A, B>
auto pow(const A &a, const B &b) {
  return detail::map_binary([](auto x, auto y) { return std::pow(x, y); }, a,
                            b);
}

template <typename A, typename B>
  requires detail::EagerTensorOperands<A, B>
auto min(const A &a, const B &b) {
  return detail::map_binary(
      [](auto x, auto y) {
        using R = std::common_type_t<decltype(x), decltype(y)>;
        return std::min(R(x), R(y));
      },
      a, b);
}

template <typename A, typename B>
  requires detail::EagerTensorOperands<A, B>
auto max(const A &a, const B &b) {
  return detail::map_binary(
      [](auto x, auto y) {
        using R = std::common_type_t<decltype(x), decltype(y)>;
        return std::max(R(x), R(y));
      },
      a, b);
}

} // namespace math
