module;

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <functional>
#include <mdspan>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>

export module math:tensor_ops;
import :tensor_traits;
import :tensor;
import :vec;
import :matrix;

// Shape inference and CPU kernels also serve the intrinsic evaluators.
export namespace math {
// Ordered contraction axes; left and right lists are paired by position.
template <std::size_t... I> using axes = std::index_sequence<I...>;
} // namespace math

namespace math::detail {
// Validate runtime sizes against static metadata before constructing extents.
template <TensorLike T> auto read_shape(const T &value) {
  std::array<std::size_t, std::remove_cvref_t<T>::rank()> sizes{};
  for (std::size_t axis = 0; axis < sizes.size(); ++axis)
    sizes[axis] = checked_extent(value.extent(axis));
  using Shape = shape_t<T>;
  for (std::size_t axis = 0; axis < sizes.size(); ++axis)
    if (Shape::static_extent(axis) != DynExtent &&
        Shape::static_extent(axis) != sizes[axis])
      throw std::invalid_argument(
          "Reader extent disagrees with its static shape");
  auto shape = [&]<std::size_t... I>(std::index_sequence<I...>) {
    return std::extents<std::size_t, Shape::static_extent(I)...>{sizes};
  }(std::make_index_sequence<Shape::rank()>{});
  element_count(shape);
  return shape;
}

// Vec and Matrix store their elements in the object itself.
template <typename T> inline constexpr bool is_inline = false;
template <typename T, std::size_t N>
inline constexpr bool is_inline<Vec<T, N>> = true;
template <typename T, std::size_t R, std::size_t C>
inline constexpr bool is_inline<Matrix<T, R, C>> = true;

// Immutable tensors can be captured by sharing storage, without a deep copy.
template <typename T> inline constexpr bool is_tensor = false;
template <typename T, std::size_t... E>
inline constexpr bool is_tensor<Tensor<T, E...>> = true;

enum class ResultKind { Scalar, Inline, Tensor };

// Keep rank 1/2 results inline only for operations on Vec/Matrix and scalars.
template <typename Shape, typename... T>
inline constexpr ResultKind elementwise_result_kind =
    (Shape::rank() == 1 || Shape::rank() == 2) &&
            ((is_inline<std::remove_cvref_t<T>> || !TensorLike<T>) && ...)
        ? ResultKind::Inline
        : ResultKind::Tensor;

template <typename Shape, typename... T>
inline constexpr ResultKind contraction_result_kind =
    Shape::rank() == 0 ? ResultKind::Scalar
                       : elementwise_result_kind<Shape, T...>;

// Determine the return type without instantiating storage or a kernel body.
template <typename T, typename Shape, ResultKind Kind> struct result_type {
  using type = void;
};
template <typename T, typename Index>
struct result_type<T, std::extents<Index>, ResultKind::Scalar> {
  using type = T;
};
template <typename T, typename Index, std::size_t... E>
struct result_type<T, std::extents<Index, E...>, ResultKind::Tensor> {
  using type = Tensor<T, E...>;
};
template <typename T, typename Index, std::size_t N>
  requires(N != DynExtent)
struct result_type<T, std::extents<Index, N>, ResultKind::Inline> {
  using type = Vec<T, N>;
};
template <typename T, typename Index, std::size_t Rows, std::size_t Columns>
  requires(Rows != DynExtent && Columns != DynExtent)
struct result_type<T, std::extents<Index, Rows, Columns>, ResultKind::Inline> {
  using type = Matrix<T, Rows, Columns>;
};
template <typename T, typename Shape, ResultKind Kind>
using result_t = typename result_type<T, Shape, Kind>::type;

// Fill a result from logical coordinates. The caller chooses scalar, inline
// Vec/Matrix or owning Tensor storage explicitly.
template <typename R, ResultKind Kind, std::size_t... E, typename F>
auto generate_tensor_result(const std::extents<std::size_t, E...> &shape,
                            F &&element_at)
    -> result_t<R, std::extents<std::size_t, E...>, Kind> {
  using Shape = std::extents<std::size_t, E...>;
  static_assert(Kind != ResultKind::Scalar || Shape::rank() == 0);
  static_assert(Kind != ResultKind::Inline || Shape::rank() == 1 ||
                Shape::rank() == 2);
  element_count(shape);
  if constexpr (Kind == ResultKind::Scalar) {
    return static_cast<R>(
        std::invoke(element_at, std::array<std::size_t, 0>{}));
  } else {
    auto output = [&] {
      if constexpr (Kind == ResultKind::Inline && Shape::rank() == 1)
        return Vec<R, Shape::static_extent(0)>{};
      else if constexpr (Kind == ResultKind::Inline && Shape::rank() == 2)
        return Matrix<R, Shape::static_extent(0), Shape::static_extent(1)>{};
      else
        return MutableTensor<R, E...>(shape);
    }();
    // Fresh results are dense and visited in storage order.
    auto *next_element = output.view().data_handle();
    for_each_index(shape, [&](const auto &index) {
      *next_element++ = std::invoke(element_at, index);
    });
    if constexpr (is_inline<decltype(output)>)
      return output;
    else
      return std::move(output).freeze();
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
constexpr std::size_t aligned_extent(const Shape &shape, std::size_t output_rank,
                                     std::size_t output_axis,
                                     std::size_t excluded_axes = 0) {
  const auto source_rank =
      Shape::rank() - std::min(Shape::rank(), excluded_axes);
  return output_axis < output_rank - source_rank
             ? 1
             : shape.extent(output_axis - (output_rank - source_rank));
}

// Static and runtime inference share alignment, but handle unknown sizes
// differently through the supplied extent combiner.
template <typename LeftShape, typename RightShape, typename Combine>
constexpr auto broadcast_dimensions(const LeftShape &left_shape,
                                    const RightShape &right_shape,
                                    Combine combine) {
  constexpr auto output_rank = std::max(LeftShape::rank(), RightShape::rank());
  std::array<std::size_t, output_rank> output_sizes{};
  for (std::size_t axis = 0; axis < output_rank; ++axis)
    output_sizes[axis] =
        combine(aligned_extent(left_shape, output_rank, axis),
                aligned_extent(right_shape, output_rank, axis));
  return output_sizes;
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
  using OutputShape = dimensions_shape_t<broadcast_dimensions<A, B>()>;
  return OutputShape{broadcast_dimensions(operand_shape(a), operand_shape(b),
                                          broadcast_extent)};
}

// Map an output coordinate back to an operand; singleton axes use index zero.
template <typename T, std::size_t Rank>
decltype(auto)
broadcast_read(const T &value,
               const std::array<std::size_t, Rank> &output_index) {
  if constexpr (!TensorLike<T>) {
    return (value);
  } else {
    constexpr auto source_rank = std::remove_cvref_t<T>::rank();
    std::array<std::size_t, source_rank> source_index{};
    for (std::size_t axis = 0; axis < source_rank; ++axis)
      source_index[axis] =
          value.extent(axis) == 1 ? 0 : output_index[Rank - source_rank + axis];
    return indexed(value, source_index);
  }
}

// Apply a scalar callable to logical elements, respecting the reader's strides.
template <typename F, TensorLike T>
auto map_unary(F scalar_function, const T &value) {
  using R = std::remove_cvref_t<std::invoke_result_t<F, const element_t<T> &>>;
  auto shape = read_shape(value);
  return generate_tensor_result<R, elementwise_result_kind<decltype(shape), T>>(
      shape, [&](const auto &index) {
        return std::invoke(scalar_function, indexed(value, index));
      });
}

// Broadcast both inputs, then apply a scalar callable to each pair of values.
template <typename F, typename A, typename B>
auto map_binary(F scalar_function, const A &left, const B &right) {
  using R = std::remove_cvref_t<
      std::invoke_result_t<F, const element_t<A> &, const element_t<B> &>>;
  auto shape = broadcast_shape(left, right);
  return generate_tensor_result<R,
                                elementwise_result_kind<decltype(shape), A, B>>(
      shape, [&](const auto &index) {
        return std::invoke(scalar_function, broadcast_read(left, index),
                           broadcast_read(right, index));
      });
}

// Plain scalar partners are arithmetic values. Invalid operands must fail the
// constraint before return-type deduction instantiates a tensor kernel.
template <typename T>
concept TensorOperand =
    TensorLike<T> || std::is_arithmetic_v<std::remove_cvref_t<T>>;
template <typename A, typename B>
concept TensorValueOperands =
    (TensorLike<A> || TensorLike<B>) && TensorOperand<A> && TensorOperand<B>;

// Use the same scalar overloads for plain tensors and Expr/Param, including
// ADL.
#define MATH_SCALAR_FUNCTION(name)                                             \
  using std::name;                                                             \
  struct scalar_##name {                                                       \
    template <typename... A>                                                   \
    auto operator()(const A &...a) const -> decltype(name(a...)) {             \
      return name(a...);                                                       \
    }                                                                          \
  };
MATH_SCALAR_FUNCTION(sin)
MATH_SCALAR_FUNCTION(cos)
MATH_SCALAR_FUNCTION(tan)
MATH_SCALAR_FUNCTION(asin)
MATH_SCALAR_FUNCTION(acos)
MATH_SCALAR_FUNCTION(atan)
MATH_SCALAR_FUNCTION(atan2)
MATH_SCALAR_FUNCTION(hypot)
MATH_SCALAR_FUNCTION(exp)
MATH_SCALAR_FUNCTION(log)
MATH_SCALAR_FUNCTION(sqrt)
MATH_SCALAR_FUNCTION(abs)
MATH_SCALAR_FUNCTION(pow)
#undef MATH_SCALAR_FUNCTION

// Plain values and Expr/Param use the same min/max promotion.
template <typename A, typename B>
concept CommonOrdered = requires(const A &a, const B &b) {
  {
    std::common_type_t<A, B>(a) < std::common_type_t<A, B>(b)
  } -> std::convertible_to<bool>;
};
struct scalar_min {
  template <typename A, typename B>
    requires CommonOrdered<A, B>
  auto operator()(const A &a, const B &b) const {
    using R = std::common_type_t<A, B>;
    return std::min(R(a), R(b));
  }
};
struct scalar_max {
  template <typename A, typename B>
    requires CommonOrdered<A, B>
  auto operator()(const A &a, const B &b) const {
    using R = std::common_type_t<A, B>;
    return std::max(R(a), R(b));
  }
};

// Let scalar arithmetic determine promotion and the accumulation type.
template <typename A, typename B>
using product_t =
    std::remove_cvref_t<decltype(std::declval<const element_t<A> &>() *
                                 std::declval<const element_t<B> &>())>;
template <typename A, typename B>
using sum_product_t =
    std::remove_cvref_t<decltype(std::declval<product_t<A, B>>() +
                                 std::declval<product_t<A, B>>())>;

// Reduction kernels start from a default value and accumulate with +=.
template <typename A, typename B>
concept ProductAccumulable =
    requires { typename sum_product_t<A, B>; } &&
    std::default_initializable<sum_product_t<A, B>> &&
    requires(sum_product_t<A, B> &sum, const element_t<A> &a,
             const element_t<B> &b) { sum += a * b; };

// A dynamic extent can still match the other axis at evaluation.
constexpr bool static_extents_agree(std::size_t a, std::size_t b) {
  return a == DynExtent || b == DynExtent || a == b;
}

constexpr void check_static_contraction(std::size_t a, std::size_t b) {
  if (!static_extents_agree(a, b))
    throw std::invalid_argument("Incompatible static contraction dimensions");
}

// Broadcast batch axes and omit the implicit row/column axis of vector inputs.
template <typename LeftShape, typename RightShape, typename Combine>
constexpr auto matmul_dimensions(const LeftShape &left_shape,
                                 const RightShape &right_shape,
                                 Combine combine) {
  constexpr std::size_t left_rank = LeftShape::rank(),
                        right_rank = RightShape::rank();
  constexpr auto left_batch_rank = left_rank > 2 ? left_rank - 2 : 0,
                 right_batch_rank = right_rank > 2 ? right_rank - 2 : 0;
  constexpr auto batch_rank = std::max(left_batch_rank, right_batch_rank);
  std::array<std::size_t, batch_rank + (left_rank != 1) + (right_rank != 1)>
      output_sizes{};
  for (std::size_t axis = 0; axis < batch_rank; ++axis)
    output_sizes[axis] =
        combine(aligned_extent(left_shape, batch_rank, axis, 2),
                aligned_extent(right_shape, batch_rank, axis, 2));
  if constexpr (left_rank != 1)
    output_sizes[batch_rank] = left_shape.extent(left_rank - 2);
  if constexpr (right_rank != 1)
    output_sizes.back() = right_shape.extent(right_rank - 1);
  return output_sizes;
}

template <TensorLike A, TensorLike B> consteval auto matmul_dimensions() {
  using LeftShape = shape_t<A>;
  using RightShape = shape_t<B>;
  check_static_contraction(
      LeftShape::static_extent(LeftShape::rank() - 1),
      RightShape::static_extent(
          RightShape::rank() == 1 ? 0 : RightShape::rank() - 2));
  return matmul_dimensions(static_shape<LeftShape>{},
                           static_shape<RightShape>{}, static_broadcast_extent);
}

// Make the axis pack iterable during shape inference and evaluation.
template <typename Axes> struct axis_list;
template <std::size_t... I> struct axis_list<axes<I...>> {
  static constexpr std::array<std::size_t, sizeof...(I)> values{I...};
};

// Compute free axes once; output elements reuse the same index map.
template <std::size_t Rank, std::size_t Count>
constexpr auto free_axes(std::span<const std::size_t> contracted_axes) {
  static_assert(Count <= Rank);
  if (contracted_axes.size() != Count || !valid_axes<Rank>(contracted_axes))
    throw std::invalid_argument("Invalid contraction axes");
  std::array<std::size_t, Rank - Count> remaining_axes{};
  std::size_t free_axis_index = 0;
  for (std::size_t axis = 0; axis < Rank; ++axis)
    if (std::find(contracted_axes.begin(), contracted_axes.end(), axis) ==
        contracted_axes.end())
      remaining_axes[free_axis_index++] = axis;
  return remaining_axes;
}

// Validate axis lists once; repeated evaluations reuse these index maps.
template <std::size_t LeftRank, std::size_t RightRank, std::size_t Count>
  requires(Count <= LeftRank && Count <= RightRank)
struct ContractionAxes {
  std::array<std::size_t, Count> left_axes;
  std::array<std::size_t, Count> right_axes;
  std::array<std::size_t, LeftRank - Count> left_free_axes;
  std::array<std::size_t, RightRank - Count> right_free_axes;

  constexpr ContractionAxes(std::span<const std::size_t> left,
                            std::span<const std::size_t> right)
      : left_free_axes(free_axes<LeftRank, Count>(left)),
        right_free_axes(free_axes<RightRank, Count>(right)) {
    std::copy(left.begin(), left.end(), left_axes.begin());
    std::copy(right.begin(), right.end(), right_axes.begin());
  }
};

// Free left axes precede free right axes in both static and runtime shapes.
template <typename LeftShape, typename RightShape, std::size_t Count>
constexpr auto contraction_dimensions(
    const LeftShape &left_shape, const RightShape &right_shape,
    const ContractionAxes<LeftShape::rank(), RightShape::rank(), Count> &axes) {
  std::array<std::size_t, LeftShape::rank() + RightShape::rank() - 2 * Count>
      output_sizes{};
  std::size_t output_axis = 0;
  for (auto axis : axes.left_free_axes)
    output_sizes[output_axis++] = left_shape.extent(axis);
  for (auto axis : axes.right_free_axes)
    output_sizes[output_axis++] = right_shape.extent(axis);
  return output_sizes;
}

// Pair reduction axes by list position; retain free left axes, then free right
// axes, in their original order.
template <typename LA, typename RA, TensorLike A, TensorLike B>
consteval auto contraction_dimensions() {
  using LeftShape = shape_t<A>;
  using RightShape = shape_t<B>;
  constexpr auto left_axes = axis_list<LA>::values;
  constexpr auto right_axes = axis_list<RA>::values;
  static_assert(left_axes.size() == right_axes.size(),
                "Contraction axis lists must have equal length");
  static_assert(valid_axes<LeftShape::rank()>(left_axes),
                "Invalid left contraction axes");
  static_assert(valid_axes<RightShape::rank()>(right_axes),
                "Invalid right contraction axes");
  // Guard the rank calculation so invalid axis lists do not underflow it.
  if constexpr (left_axes.size() == right_axes.size() &&
                valid_axes<LeftShape::rank()>(left_axes) &&
                valid_axes<RightShape::rank()>(right_axes)) {
    for (std::size_t axis_pair = 0; axis_pair < left_axes.size(); ++axis_pair)
      check_static_contraction(
          LeftShape::static_extent(left_axes[axis_pair]),
          RightShape::static_extent(right_axes[axis_pair]));
    return contraction_dimensions(
        static_shape<LeftShape>{}, static_shape<RightShape>{},
        ContractionAxes<LeftShape::rank(), RightShape::rank(),
                        left_axes.size()>{left_axes, right_axes});
  }
}
// Both typed axis packs and intrinsic attributes execute this same kernel.
template <typename R, typename OutputShape, ResultKind Kind, TensorLike A,
          TensorLike B, std::size_t Count>
auto contract_values(const A &left, const B &right,
                     const ContractionAxes<A::rank(), B::rank(), Count> &axes) {
  auto left_shape = detail::read_shape(left);
  auto right_shape = detail::read_shape(right);
  std::array<std::size_t, Count> reduction_sizes{};
  for (std::size_t axis_pair = 0; axis_pair < Count; ++axis_pair) {
    reduction_sizes[axis_pair] = left_shape.extent(axes.left_axes[axis_pair]);
    if (reduction_sizes[axis_pair] !=
        right_shape.extent(axes.right_axes[axis_pair]))
      throw std::invalid_argument("Incompatible contraction dimensions");
  }
  auto reduction_shape = std::dextents<std::size_t, Count>{reduction_sizes};
  detail::element_count(reduction_shape);
  auto output_sizes = contraction_dimensions(left_shape, right_shape, axes);
  for (std::size_t axis = 0; axis < output_sizes.size(); ++axis)
    if (OutputShape::static_extent(axis) != DynExtent &&
        output_sizes[axis] != OutputShape::static_extent(axis))
      throw std::invalid_argument(
          "Contraction result disagrees with its static shape");
  return detail::generate_tensor_result<R, Kind>(
      OutputShape{output_sizes}, [&](const auto &output_index) {
        std::array<std::size_t, std::remove_cvref_t<A>::rank()> left_index{};
        std::array<std::size_t, std::remove_cvref_t<B>::rank()> right_index{};
        std::size_t output_axis = 0;
        for (auto axis : axes.left_free_axes)
          left_index[axis] = output_index[output_axis++];
        for (auto axis : axes.right_free_axes)
          right_index[axis] = output_index[output_axis++];
        R sum{};
        detail::for_each_index(
            reduction_shape, [&](const auto &reduction_index) {
              for (std::size_t axis_pair = 0; axis_pair < Count; ++axis_pair) {
                left_index[axes.left_axes[axis_pair]] =
                    reduction_index[axis_pair];
                right_index[axes.right_axes[axis_pair]] =
                    reduction_index[axis_pair];
              }
              sum += detail::indexed(left, left_index) *
                     detail::indexed(right, right_index);
            });
        return sum;
      });
}
} // namespace math::detail

export namespace math {

// Matrix products over trailing axes, with broadcast batches and vector
// promotion. Two vectors contract to a scalar.
template <TensorLike A, TensorLike B>
  requires(std::remove_cvref_t<A>::rank() > 0 &&
           std::remove_cvref_t<B>::rank() > 0 &&
           detail::ProductAccumulable<A, B>)
auto matmul(const A &left, const B &right) {
  constexpr std::size_t left_rank = std::remove_cvref_t<A>::rank(),
                        right_rank = std::remove_cvref_t<B>::rank();
  constexpr auto left_batch_rank = left_rank > 2 ? left_rank - 2 : 0,
                 right_batch_rank = right_rank > 2 ? right_rank - 2 : 0;
  using OutputShape =
      detail::dimensions_shape_t<detail::matmul_dimensions<A, B>()>;
  constexpr auto batch_rank =
      OutputShape::rank() - (left_rank != 1) - (right_rank != 1);
  using R = detail::sum_product_t<A, B>;
  auto left_shape = detail::read_shape(left);
  auto right_shape = detail::read_shape(right);
  const auto contraction_size = left_shape.extent(left_rank - 1);
  if (contraction_size !=
      right_shape.extent(right_rank == 1 ? 0 : right_rank - 2))
    throw std::invalid_argument("Incompatible matmul contraction dimensions");
  auto output_sizes = detail::matmul_dimensions(left_shape, right_shape,
                                                detail::broadcast_extent);
  return detail::generate_tensor_result<
      R, detail::contraction_result_kind<OutputShape, A, B>>(
      OutputShape{output_sizes}, [&](const auto &output_index) {
        std::array<std::size_t, left_rank> left_index{};
        std::array<std::size_t, right_rank> right_index{};
        for (std::size_t axis = 0; axis < left_batch_rank; ++axis)
          left_index[axis] =
              left_shape.extent(axis) == 1
                  ? 0
                  : output_index[batch_rank - left_batch_rank + axis];
        for (std::size_t axis = 0; axis < right_batch_rank; ++axis)
          right_index[axis] =
              right_shape.extent(axis) == 1
                  ? 0
                  : output_index[batch_rank - right_batch_rank + axis];
        if constexpr (left_rank != 1)
          left_index[left_rank - 2] = output_index[batch_rank];
        if constexpr (right_rank != 1)
          right_index[right_rank - 1] =
              output_index[batch_rank + (left_rank != 1)];
        R sum{};
        for (std::size_t k = 0; k < contraction_size; ++k) {
          left_index[left_rank - 1] = k;
          right_index[right_rank == 1 ? 0 : right_rank - 2] = k;
          sum += detail::indexed(left, left_index) *
                 detail::indexed(right, right_index);
        }
        return sum;
      });
}

// Sum over paired axes; output keeps free left axes before free right axes.
// Empty axis lists give an outer product; reducing every axis gives a scalar.
template <typename LeftAxes, typename RightAxes, TensorLike A, TensorLike B>
  requires detail::ProductAccumulable<A, B>
auto contract(const A &left, const B &right) {
  using OutputShape = detail::dimensions_shape_t<
      detail::contraction_dimensions<LeftAxes, RightAxes, A, B>()>;
  using R = detail::sum_product_t<A, B>;
  constexpr auto left_axes = detail::axis_list<LeftAxes>::values;
  constexpr auto right_axes = detail::axis_list<RightAxes>::values;
  constexpr detail::ContractionAxes<A::rank(), B::rank(), left_axes.size()>
      contracted_axes{left_axes, right_axes};
  return detail::contract_values<
      R, OutputShape, detail::contraction_result_kind<OutputShape, A, B>>(
      left, right, contracted_axes);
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
  requires detail::TensorValueOperands<A, B>
auto operator+(const A &a, const B &b) {
  return detail::map_binary(std::plus<>{}, a, b);
}

template <typename A, typename B>
  requires detail::TensorValueOperands<A, B>
auto operator-(const A &a, const B &b) {
  return detail::map_binary(std::minus<>{}, a, b);
}

template <typename A, typename B>
  requires detail::TensorValueOperands<A, B>
auto operator*(const A &a, const B &b) {
  return detail::map_binary(std::multiplies<>{}, a, b);
}

template <typename A, typename B>
  requires detail::TensorValueOperands<A, B>
auto operator/(const A &a, const B &b) {
  return detail::map_binary(std::divides<>{}, a, b);
}

template <TensorLike T> auto operator-(const T &value) {
  return detail::map_unary(std::negate<>{}, value);
}

// Convert elements explicitly, preserving logical shape and inline storage.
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
  return detail::map_unary(detail::scalar_sin{}, value);
}

template <TensorLike T> auto cos(const T &value) {
  return detail::map_unary(detail::scalar_cos{}, value);
}

template <TensorLike T> auto tan(const T &value) {
  return detail::map_unary(detail::scalar_tan{}, value);
}

template <TensorLike T> auto asin(const T &value) {
  return detail::map_unary(detail::scalar_asin{}, value);
}

template <TensorLike T> auto acos(const T &value) {
  return detail::map_unary(detail::scalar_acos{}, value);
}

template <TensorLike T> auto atan(const T &value) {
  return detail::map_unary(detail::scalar_atan{}, value);
}

template <TensorLike T> auto exp(const T &value) {
  return detail::map_unary(detail::scalar_exp{}, value);
}

template <TensorLike T> auto log(const T &value) {
  return detail::map_unary(detail::scalar_log{}, value);
}

template <TensorLike T> auto sqrt(const T &value) {
  return detail::map_unary(detail::scalar_sqrt{}, value);
}

template <TensorLike T> auto abs(const T &value) {
  return detail::map_unary(detail::scalar_abs{}, value);
}

template <typename A, typename B>
  requires detail::TensorValueOperands<A, B>
auto atan2(const A &a, const B &b) {
  return detail::map_binary(detail::scalar_atan2{}, a, b);
}

template <typename A, typename B>
  requires detail::TensorValueOperands<A, B>
auto hypot(const A &a, const B &b) {
  return detail::map_binary(detail::scalar_hypot{}, a, b);
}

template <typename A, typename B>
  requires detail::TensorValueOperands<A, B>
auto pow(const A &a, const B &b) {
  return detail::map_binary(detail::scalar_pow{}, a, b);
}

template <typename A, typename B>
  requires detail::TensorValueOperands<A, B>
auto min(const A &a, const B &b) {
  return detail::map_binary(detail::scalar_min{}, a, b);
}

template <typename A, typename B>
  requires detail::TensorValueOperands<A, B>
auto max(const A &a, const B &b) {
  return detail::map_binary(detail::scalar_max{}, a, b);
}

// Match std::min/max's same-type overloads for plain TensorLike values too.
template <TensorLike T> auto min(const T &a, const T &b) {
  return detail::map_binary(detail::scalar_min{}, a, b);
}
template <TensorLike T> auto max(const T &a, const T &b) {
  return detail::map_binary(detail::scalar_max{}, a, b);
}

} // namespace math
