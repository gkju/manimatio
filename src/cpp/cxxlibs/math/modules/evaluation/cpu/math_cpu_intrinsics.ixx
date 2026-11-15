module;

#include <algorithm>
#include <array>
#include <concepts>
#include <functional>
#include <mdspan>
#include <stdexcept>
#include <type_traits>
#include <utility>

export module math:cpu_intrinsics;
import :intrinsic;
import :node_desc;
import :tensor_traits;
import :tensor;
import :tensor_ops;

namespace math::detail {
// The same scalar callable determines promotion and runs each tensor element.
template <IntrinsicOpType Op> struct scalar_intrinsic {};
template <> struct scalar_intrinsic<IntrinsicOpType::Add> : std::plus<> {};
template <> struct scalar_intrinsic<IntrinsicOpType::Sub> : std::minus<> {};
template <>
struct scalar_intrinsic<IntrinsicOpType::Mul> : std::multiplies<> {};
template <> struct scalar_intrinsic<IntrinsicOpType::Div> : std::divides<> {};
template <> struct scalar_intrinsic<IntrinsicOpType::Negate> : std::negate<> {};

#define MATH_SCALAR_INTRINSIC(Op, name)                                        \
  template <> struct scalar_intrinsic<IntrinsicOpType::Op> : scalar_##name {};
MATH_SCALAR_INTRINSIC(Sin, sin)
MATH_SCALAR_INTRINSIC(Cos, cos)
MATH_SCALAR_INTRINSIC(Tan, tan)
MATH_SCALAR_INTRINSIC(Asin, asin)
MATH_SCALAR_INTRINSIC(Acos, acos)
MATH_SCALAR_INTRINSIC(Atan, atan)
MATH_SCALAR_INTRINSIC(Atan2, atan2)
MATH_SCALAR_INTRINSIC(Exp, exp)
MATH_SCALAR_INTRINSIC(Log, log)
MATH_SCALAR_INTRINSIC(Sqrt, sqrt)
MATH_SCALAR_INTRINSIC(Abs, abs)
MATH_SCALAR_INTRINSIC(Pow, pow)
#undef MATH_SCALAR_INTRINSIC

template <> struct scalar_intrinsic<IntrinsicOpType::Min> : scalar_min {};
template <> struct scalar_intrinsic<IntrinsicOpType::Max> : scalar_max {};

// Tensor and scalar defaults share promotion and the concrete mapping kernels.
template <IntrinsicOpType Op> struct default_intrinsic {
  template <typename A>
    requires std::invocable<scalar_intrinsic<Op>, const element_t<A> &>
  auto operator()(const A &a) const {
    if constexpr (TensorLike<A>)
      return map_unary(scalar_intrinsic<Op>{}, a);
    else
      return scalar_intrinsic<Op>{}(a);
  }
  template <typename A, typename B>
    requires(std::invocable<scalar_intrinsic<Op>, const element_t<A> &,
                            const element_t<B> &> &&
             ((!TensorLike<A> && !TensorLike<B>) || TensorValueOperands<A, B>))
  auto operator()(const A &a, const B &b) const {
    if constexpr (TensorLike<A> || TensorLike<B>)
      return map_binary(scalar_intrinsic<Op>{}, a, b);
    else
      return scalar_intrinsic<Op>{}(a, b);
  }
};
template <> struct default_intrinsic<IntrinsicOpType::MatMul> {
  template <TensorLike A, TensorLike B>
    requires(A::rank() > 0 && B::rank() > 0 && ProductAccumulable<A, B>)
  auto operator()(const A &a, const B &b) const {
    return math::matmul(a, b);
  }
};

template <IntrinsicOpType Op, typename... A>
using intrinsic_result_t = std::remove_cvref_t<
    std::invoke_result_t<default_intrinsic<Op>, const A &...>>;
} // namespace math::detail

export namespace math {
// A declared signature can exist without a host implementation. Defaults must
// match the result exactly: converting the answer here would hide narrowing.
template <IntrinsicOpType Op, typename R, typename... A>
struct Intrinsic<Op, R(A...)> {
  static constexpr bool supported = [] {
    if constexpr (std::invocable<detail::default_intrinsic<Op>, const A &...>)
      return std::same_as<R, detail::intrinsic_result_t<Op, A...>>;
    else
      return false;
  }();

  R operator()(const A &...a) const {
    if constexpr (supported)
      return detail::default_intrinsic<Op>{}(a...);
    else
      throw UnsupportedIntrinsic(Op);
  }
};

template <typename R, typename A>
struct Intrinsic<IntrinsicOpType::Cast, R(A)> {
  static constexpr bool supported = [] {
    if constexpr (TensorLike<R> && TensorLike<A>) {
      if constexpr (requires(const A &a) {
                      math::astype<detail::element_t<R>>(a);
                    })
        return std::same_as<R, decltype(math::astype<detail::element_t<R>>(
                                   std::declval<const A &>()))>;
      else
        return false;
    } else {
      return requires(const A &a) { static_cast<R>(a); };
    }
  }();

  R operator()(const A &a) const {
    if constexpr (!supported)
      throw UnsupportedIntrinsic(IntrinsicOpType::Cast);
    else if constexpr (TensorLike<R> && TensorLike<A>)
      return math::astype<detail::element_t<R>>(a);
    else
      return static_cast<R>(a);
  }
};

template <typename T, std::size_t... Out, std::size_t... In>
class Intrinsic<IntrinsicOpType::BroadcastTo,
                Tensor<T, Out...>(Tensor<T, In...>)> {
  typename Tensor<T, Out...>::Shape target_shape;

public:
  using Result = Tensor<T, Out...>;
  static constexpr bool supported =
      detail::static_axes_broadcastable<typename Tensor<T, In...>::Shape,
                                        typename Result::Shape>();
  explicit Intrinsic(typename Result::Shape shape) : target_shape(shape) {}
  Result operator()(const Tensor<T, In...> &value) const {
    if constexpr (supported)
      return math::broadcast_to(value, target_shape);
    else
      throw UnsupportedIntrinsic(IntrinsicOpType::BroadcastTo);
  }
  IntrinsicAttributes attributes() const {
    return BroadcastAttributes{detail::shape_sizes(target_shape)};
  }
};

template <typename R, typename... A>
  requires(detail::is_tensor<R> || detail::is_inline<R>)
class Intrinsic<IntrinsicOpType::TensorConstruct, R(A...)> {
  typename R::Shape shape;
  using T = typename R::value_type;

public:
  static constexpr bool supported =
      (std::convertible_to<const A &, T> && ...) &&
      (R::Shape::rank_dynamic() != 0 ||
       detail::element_count(typename R::Shape{}) == sizeof...(A));
  explicit Intrinsic(typename R::Shape shape) : shape(shape) {
    if (detail::element_count(shape) != sizeof...(A))
      throw std::invalid_argument(
          "Tensor initializer count does not match its shape");
  }
  R operator()(const A &...items) const {
    if constexpr (supported) {
      std::array<T, sizeof...(A)> converted_elements{static_cast<T>(items)...};
      if constexpr (detail::is_inline<R>) {
        return R{converted_elements};
      } else {
        return [&]<std::size_t... E>(std::extents<std::size_t, E...>) {
          MutableTensor<T, E...> output(shape);
          std::copy(converted_elements.begin(), converted_elements.end(),
                    output.view().data_handle());
          return std::move(output).freeze();
        }(shape);
      }
    } else {
      throw UnsupportedIntrinsic(IntrinsicOpType::TensorConstruct);
    }
  }
  IntrinsicAttributes attributes() const {
    return TensorConstructAttributes{detail::shape_sizes(shape)};
  }
};

template <typename R, TensorLike A, TensorLike B>
  requires(detail::shape_t<R>::rank() <= A::rank() + B::rank() &&
           (A::rank() + B::rank() - detail::shape_t<R>::rank()) % 2 == 0 &&
           (A::rank() + B::rank() - detail::shape_t<R>::rank()) / 2 <=
               std::min<std::size_t>(A::rank(), B::rank()))
class Intrinsic<IntrinsicOpType::Contract, R(A, B)> {
  static constexpr auto reduction_rank =
      (A::rank() + B::rank() - detail::shape_t<R>::rank()) / 2;
  detail::ContractionAxes<A::rank(), B::rank(), reduction_rank> contracted_axes;

public:
  using Shape = detail::shape_t<R>;
  static constexpr auto result_kind =
      detail::contraction_result_kind<Shape, A, B>;
  static constexpr bool supported = [] {
    if constexpr (detail::ProductAccumulable<A, B>)
      return std::same_as<
          R, detail::result_t<detail::sum_product_t<A, B>, Shape, result_kind>>;
    else
      return false;
  }();

  explicit Intrinsic(ContractAttributes axes)
      : contracted_axes(axes.left_axes, axes.right_axes) {
    using LeftShape = detail::shape_t<A>;
    using RightShape = detail::shape_t<B>;
    for (std::size_t axis_pair = 0; axis_pair < reduction_rank; ++axis_pair)
      detail::check_static_contraction(
          LeftShape::static_extent(contracted_axes.left_axes[axis_pair]),
          RightShape::static_extent(contracted_axes.right_axes[axis_pair]));
    auto output_sizes = detail::contraction_dimensions(
        detail::static_shape<LeftShape>{}, detail::static_shape<RightShape>{},
        contracted_axes);
    for (std::size_t axis = 0; axis < output_sizes.size(); ++axis) {
      auto declared_extent = Shape::static_extent(axis);
      if (output_sizes[axis] != DynExtent && declared_extent != DynExtent &&
          output_sizes[axis] != declared_extent)
        throw std::invalid_argument(
            "Contraction result disagrees with its static shape");
    }
  }
  R operator()(const A &a, const B &b) const {
    if constexpr (supported)
      return detail::contract_values<detail::sum_product_t<A, B>, Shape,
                                     result_kind>(a, b, contracted_axes);
    else
      throw UnsupportedIntrinsic(IntrinsicOpType::Contract);
  }
  IntrinsicAttributes attributes() const {
    return ContractAttributes{
        {contracted_axes.left_axes.begin(), contracted_axes.left_axes.end()},
        {contracted_axes.right_axes.begin(), contracted_axes.right_axes.end()}};
  }
};
} // namespace math
