module;

#include <climits>
#include <concepts>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <mdspan>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <typeindex>
#include <utility>
#include <variant>
#include <vector>

export module math:node_desc;
import :tensor_traits;

export namespace math {
enum class NodeType { Constant, Param, Var, IntrinsicOp, OpaqueFunc };
enum class ScalarKind { Bool, I8, U8, I16, U16, I32, U32, I64, U64, F32, F64 };

struct OpaqueType {
  std::type_index cpp_type;
  bool operator==(const OpaqueType &) const = default;
};
using ElementType = std::variant<ScalarKind, OpaqueType>;

struct StaticDim {
  std::size_t value;
  bool operator==(const StaticDim &) const = default;
};
struct DynamicDim {
  // Unknown size; equality does not imply equal sizes between axes.
  bool operator==(const DynamicDim &) const = default;
};
using Dim = std::variant<StaticDim, DynamicDim>;

struct TensorType {
  ElementType element;
  std::vector<Dim> shape;
  bool operator==(const TensorType &) const = default;
};

// Equal logical types may have different C++ representations (Vec and Tensor).
struct TypeDesc {
  std::type_index cpp_type;
  std::variant<ScalarKind, TensorType, OpaqueType> value;
  bool operator==(const TypeDesc &) const = default;
};

enum class Backend { Cpu, Jit, Cuda, CuBlas };

// Bits mean available implementations, not guesses based on an operation name.
class CapabilitySet {
  unsigned backend_bits = 0;

public:
  constexpr CapabilitySet() = default;
  constexpr CapabilitySet(std::initializer_list<Backend> backends) {
    for (auto backend : backends)
      backend_bits |= 1u << static_cast<unsigned>(backend);
  }
  constexpr bool contains(Backend backend) const {
    return (backend_bits & (1u << static_cast<unsigned>(backend))) != 0;
  }
  friend constexpr CapabilitySet operator|(CapabilitySet a, CapabilitySet b) {
    a.backend_bits |= b.backend_bits;
    return a;
  }
  constexpr bool operator==(const CapabilitySet &) const = default;
};

enum class IntrinsicOpType {
  Add,
  Sub,
  Mul,
  Div,
  Sin,
  Cos,
  Tan,
  Asin,
  Acos,
  Atan,
  Atan2,
  Exp,
  Log,
  Sqrt,
  Abs,
  Pow,
  Min,
  Max,
  Negate,
  MatMul,
  Contract,
  Cast,
  BroadcastTo,
  TensorConstruct
};

constexpr std::string_view intrinsic_name(IntrinsicOpType op) {
  switch (op) {
  case IntrinsicOpType::Add:
    return "Add";
  case IntrinsicOpType::Sub:
    return "Sub";
  case IntrinsicOpType::Mul:
    return "Mul";
  case IntrinsicOpType::Div:
    return "Div";
  case IntrinsicOpType::Sin:
    return "Sin";
  case IntrinsicOpType::Cos:
    return "Cos";
  case IntrinsicOpType::Tan:
    return "Tan";
  case IntrinsicOpType::Asin:
    return "Asin";
  case IntrinsicOpType::Acos:
    return "Acos";
  case IntrinsicOpType::Atan:
    return "Atan";
  case IntrinsicOpType::Atan2:
    return "Atan2";
  case IntrinsicOpType::Exp:
    return "Exp";
  case IntrinsicOpType::Log:
    return "Log";
  case IntrinsicOpType::Sqrt:
    return "Sqrt";
  case IntrinsicOpType::Abs:
    return "Abs";
  case IntrinsicOpType::Pow:
    return "Pow";
  case IntrinsicOpType::Min:
    return "Min";
  case IntrinsicOpType::Max:
    return "Max";
  case IntrinsicOpType::Negate:
    return "Negate";
  case IntrinsicOpType::MatMul:
    return "MatMul";
  case IntrinsicOpType::Contract:
    return "Contract";
  case IntrinsicOpType::Cast:
    return "Cast";
  case IntrinsicOpType::BroadcastTo:
    return "BroadcastTo";
  case IntrinsicOpType::TensorConstruct:
    return "TensorConstruct";
  }
  return "Unknown";
}

// Nodes need the signature declaration; :intrinsics supplies the CPU kernels.
template <IntrinsicOpType Op, typename Signature> struct Intrinsic;

class UnsupportedIntrinsic : public std::runtime_error {
public:
  explicit UnsupportedIntrinsic(IntrinsicOpType op)
      : std::runtime_error("No CPU implementation for " +
                           std::string(intrinsic_name(op))) {}
};

struct ContractAttributes {
  std::vector<std::size_t> left_axes;
  std::vector<std::size_t> right_axes;
  bool operator==(const ContractAttributes &) const = default;
};
struct CastAttributes {
  TypeDesc destination;
  bool operator==(const CastAttributes &) const = default;
};
struct BroadcastAttributes {
  std::vector<std::size_t> target_shape;
  bool operator==(const BroadcastAttributes &) const = default;
};
struct TensorConstructAttributes {
  std::vector<std::size_t> shape;
  bool operator==(const TensorConstructAttributes &) const = default;
};
using IntrinsicAttributes =
    std::variant<std::monostate, ContractAttributes, CastAttributes,
                 BroadcastAttributes, TensorConstructAttributes>;

// These views borrow from the constant node, which must remain alive.
struct ScalarConstantView {
  const void *data;
};
struct TensorConstantView {
  const void *data;
  std::vector<std::size_t> logical_shape;
  std::vector<std::size_t> physical_strides;
};
using ConstantView =
    std::variant<std::monostate, ScalarConstantView, TensorConstantView>;

struct ConstantDesc {
  ConstantView value;
};
struct ParamDesc {};
struct VarDesc {};
struct IntrinsicDesc {
  IntrinsicOpType op;
  IntrinsicAttributes attributes;
};
struct OpaqueFuncDesc {};

struct NodeDesc {
  TypeDesc result_type;
  std::variant<ConstantDesc, ParamDesc, VarDesc, IntrinsicDesc, OpaqueFuncDesc>
      node;
  CapabilitySet capabilities;
};
} // namespace math

namespace math::detail {
template <typename T> constexpr std::optional<ScalarKind> scalar_kind() {
  using V = std::remove_cvref_t<T>;
  if constexpr (std::same_as<V, bool>) {
    return ScalarKind::Bool;
  } else if constexpr (std::is_integral_v<V>) {
    constexpr auto bit_width = sizeof(V) * CHAR_BIT;
    // Padding bits are not an integer representation we currently describe.
    if constexpr (std::numeric_limits<V>::digits + std::is_signed_v<V> !=
                  bit_width)
      return std::nullopt;
    if constexpr (std::is_signed_v<V>) {
      if constexpr (bit_width == 8)
        return ScalarKind::I8;
      if constexpr (bit_width == 16)
        return ScalarKind::I16;
      if constexpr (bit_width == 32)
        return ScalarKind::I32;
      if constexpr (bit_width == 64)
        return ScalarKind::I64;
    } else {
      if constexpr (bit_width == 8)
        return ScalarKind::U8;
      if constexpr (bit_width == 16)
        return ScalarKind::U16;
      if constexpr (bit_width == 32)
        return ScalarKind::U32;
      if constexpr (bit_width == 64)
        return ScalarKind::U64;
    }
  } else if constexpr (std::is_floating_point_v<V> &&
                       std::numeric_limits<V>::is_iec559) {
    if constexpr (sizeof(V) * CHAR_BIT == 32 &&
                  std::numeric_limits<V>::digits == 24)
      return ScalarKind::F32;
    if constexpr (sizeof(V) * CHAR_BIT == 64 &&
                  std::numeric_limits<V>::digits == 53)
      return ScalarKind::F64;
  }
  return std::nullopt;
}

template <typename Shape> auto shape_sizes(const Shape &shape) {
  std::vector<std::size_t> sizes(Shape::rank());
  for (std::size_t axis = 0; axis < sizes.size(); ++axis)
    sizes[axis] = shape.extent(axis);
  return sizes;
}
} // namespace math::detail

export namespace math {
// Specializations describe host types; they do not grant backend support.
template <typename T> TypeDesc type_descriptor() {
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
  } else if constexpr (constexpr auto kind = detail::scalar_kind<V>();
                       kind.has_value()) {
    return {typeid(V), *kind};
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
