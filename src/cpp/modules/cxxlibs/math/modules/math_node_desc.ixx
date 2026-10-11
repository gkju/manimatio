module;

#include <math/node_desc.hpp>

#include <concepts>
#include <cstddef>
#include <mdspan>
#include <memory>
#include <type_traits>
#include <typeindex>
#include <utility>
#include <variant>
#include <vector>

export module math:node_desc;
import :tensor_traits;

export namespace math {
// Descriptors are shared header types, not separate module-owned definitions.
using ::math::Backend;
using ::math::BroadcastAttributes;
using ::math::CapabilitySet;
using ::math::ConstantDesc;
using ::math::ConstantView;
using ::math::ContractAttributes;
using ::math::Dim;
using ::math::DynamicDim;
using ::math::ElementType;
using ::math::intrinsic_name;
using ::math::IntrinsicAttributes;
using ::math::IntrinsicDesc;
using ::math::IntrinsicOpType;
using ::math::NodeDesc;
using ::math::NodeType;
using ::math::OpaqueFuncDesc;
using ::math::OpaqueType;
using ::math::ParamDesc;
using ::math::ScalarConstantView;
using ::math::ScalarKind;
using ::math::StaticDim;
using ::math::TensorConstantView;
using ::math::TensorConstructAttributes;
using ::math::TensorType;
using ::math::type_descriptor;
using ::math::TypeDesc;
using ::math::VarDesc;
} // namespace math

namespace math::detail {
template <typename Shape> auto shape_sizes(const Shape &shape) {
  std::vector<std::size_t> sizes(Shape::rank());
  for (std::size_t axis = 0; axis < sizes.size(); ++axis)
    sizes[axis] = shape.extent(axis);
  return sizes;
}
} // namespace math::detail

export namespace math {
// Specializations describe host types; they do not grant backend support.
template <typename T>
  requires(!detail::scalar_kind<T>().has_value())
TypeDesc type_descriptor() {
  using V = std::remove_cvref_t<T>;
  if constexpr (!std::same_as<T, V>) {
    return type_descriptor<V>();
  } else if constexpr (TensorLike<V>) {
    using Element = detail::element_t<V>;
    // A custom scalar description does not define its array representation.
    ElementType element_type = OpaqueType{typeid(Element)};
    if constexpr (constexpr auto kind = detail::scalar_kind<Element>();
                  kind.has_value())
      element_type = *kind;
    using Shape = detail::shape_t<V>;
    std::vector<Dim> shape;
    for (std::size_t axis = 0; axis < Shape::rank(); ++axis) {
      auto extent = Shape::static_extent(axis);
      if (extent == std::dynamic_extent)
        shape.emplace_back(DynamicDim{});
      else
        shape.emplace_back(StaticDim{extent});
    }
    return {typeid(V), TensorType{element_type, std::move(shape)}};
  } else {
    return {typeid(V), OpaqueType{typeid(V)}};
  }
}

// Custom readers can specialize this when they have a stable buffer view.
template <typename T> ConstantView constant_view(const T &value) {
  if constexpr (detail::scalar_kind<T>().has_value()) {
    return ScalarConstantView{std::addressof(value)};
  } else if constexpr (
      TensorLike<T> &&
      detail::scalar_kind<detail::element_t<T>>().has_value() && requires {
        { value.view().data_handle() } -> std::convertible_to<const void *>;
        value.view().mapping().stride(0);
        requires std::same_as<
            typename decltype(value.view())::accessor_type,
            std::default_accessor<
                typename decltype(value.view())::element_type>>;
        requires std::same_as<
            std::remove_cv_t<typename decltype(value.view())::element_type>,
            detail::element_t<T>>;
      }) {
    auto view = value.view();
    if (!view.is_strided())
      return std::monostate{};
    TensorConstantView tensor_view{
        view.data_handle(), detail::shape_sizes(view.extents()), {}};
    for (std::size_t axis = 0; axis < T::rank(); ++axis) {
      auto stride = view.mapping().stride(axis);
      if (std::cmp_less(stride, 0))
        return std::monostate{};
      tensor_view.physical_strides.push_back(stride);
    }
    return tensor_view;
  } else {
    return std::monostate{};
  }
}
} // namespace math
