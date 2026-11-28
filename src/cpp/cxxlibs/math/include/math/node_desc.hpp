#pragma once

#include <climits>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <optional>
#include <string_view>
#include <type_traits>
#include <typeindex>
#include <variant>
#include <vector>

// These host types contain STL objects and require a matching C++ ABI.
// Kernel launchers exchange buffers through cuda_ext.h instead.
namespace math {
enum class NodeType : std::uint32_t {
  Constant,
  Param,
  Var,
  IntrinsicOp,
  OpaqueFunc
};
enum class ScalarKind : std::uint32_t {
  Bool,
  I8,
  U8,
  I16,
  U16,
  I32,
  U32,
  I64,
  U64,
  F32,
  F64
};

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

namespace detail {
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
} // namespace detail

// Native scalar descriptions are available without the math module.
template <typename T>
  requires(detail::scalar_kind<T>().has_value())
TypeDesc type_descriptor() {
  using V = std::remove_cvref_t<T>;
  if constexpr (!std::same_as<T, V>)
    return type_descriptor<V>();
  else
    return {typeid(V), *detail::scalar_kind<V>()};
}

enum class Backend : std::uint32_t { Cpu, Jit, Cuda, CuBlas };

// Bits mean available implementations, not guesses based on an operation name.
class CapabilitySet {
  std::uint32_t backend_bits = 0;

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

enum class IntrinsicOpType : std::uint32_t {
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
  TensorConstruct,
  Hypot,
  ElementAt,
  WithElement,
  Select,
  Less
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
  case IntrinsicOpType::Hypot:
    return "Hypot";
  case IntrinsicOpType::ElementAt:
    return "ElementAt";
  case IntrinsicOpType::WithElement:
    return "WithElement";
  case IntrinsicOpType::Select:
    return "Select";
  case IntrinsicOpType::Less:
    return "Less";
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

struct ContractAttributes {
  std::vector<std::size_t> left_axes;
  std::vector<std::size_t> right_axes;
  bool operator==(const ContractAttributes &) const = default;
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
    std::variant<std::monostate, ContractAttributes, BroadcastAttributes,
                 TensorConstructAttributes>;

// These views borrow from the constant node, which must remain alive.
struct ScalarConstantView {
  const void *data;
};
struct TensorConstantView {
  const void *data;
  std::vector<std::size_t> logical_shape;
  // Strides are in elements; zero reuses the same value along a broadcast axis.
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
  // Cast uses this as its destination type; it needs no separate attribute.
  TypeDesc result_type;
  std::variant<ConstantDesc, ParamDesc, VarDesc, IntrinsicDesc, OpaqueFuncDesc>
      node;
  CapabilitySet capabilities;
};
} // namespace math
