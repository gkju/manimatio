module;

#include <array>
#include <concepts>
#include <cstddef>
#include <mdspan>
#include <type_traits>
#include <utility>

export module math:tensor_traits;

namespace math::detail {
// Check indexing with exactly rank() indices, including value[] for scalars.
template <typename T, std::size_t... I>
consteval bool readable_indices(std::index_sequence<I...>) {
  return requires(const T &value) {
    value[(static_cast<void>(I), std::size_t{})...];
  };
}
} // namespace math::detail

export namespace math {
// Tensor call overloads can accept graph handles without importing nodes.
template <typename T> class Expr;

// value_type names what snapshots store, since indexing may return a proxy.
// Shape (math types) or extents_type (std::mdspan) carries the static extents.
template <typename T>
concept TensorLike =
    requires(const std::remove_cvref_t<T> &value) {
      typename std::remove_cvref_t<T>::value_type;
      typename std::integral_constant<std::size_t,
                                      std::remove_cvref_t<T>::rank()>;
      requires std::integral<decltype(value.extent(0))>;
    } &&
    (requires { typename std::remove_cvref_t<T>::Shape; } ||
     requires { typename std::remove_cvref_t<T>::extents_type; }) &&
    detail::readable_indices<std::remove_cvref_t<T>>(
        std::make_index_sequence<std::remove_cvref_t<T>::rank()>{});
} // namespace math

namespace math::detail {
// Unpack a logical coordinate into operator[], including value[] for rank zero.
template <typename Value, std::size_t Rank>
decltype(auto) indexed(Value &&value,
                       const std::array<std::size_t, Rank> &index) {
  return [&]<std::size_t... I>(std::index_sequence<I...>) -> decltype(auto) {
    return std::forward<Value>(value)[index[I]...];
  }(std::make_index_sequence<Rank>{});
}

// Scalar operands have rank zero.
template <typename T> auto operand_shape_type() {
  using V = std::remove_cvref_t<T>;
  if constexpr (!TensorLike<V>)
    return std::type_identity<std::extents<std::size_t>>{};
  else if constexpr (requires { typename V::Shape; })
    return std::type_identity<typename V::Shape>{};
  else
    return std::type_identity<typename V::extents_type>{};
}
template <typename T>
using shape_t = typename decltype(operand_shape_type<T>())::type;

template <typename T> auto operand_element_type() {
  using V = std::remove_cvref_t<T>;
  if constexpr (TensorLike<V>)
    return std::type_identity<std::remove_cv_t<typename V::value_type>>{};
  else
    return std::type_identity<V>{};
}
template <typename T>
using element_t = typename decltype(operand_element_type<T>())::type;

// Call syntax is reserved for linear maps; batched products use matmul.
template <typename T>
concept VectorOrMatrix =
    TensorLike<T> && (std::remove_cvref_t<T>::rank() == 1 ||
                      std::remove_cvref_t<T>::rank() == 2);

// a(b) applies the linear map a to b, for values and Expr/Param alike. The dependent
// matmul call selects the matching value or Expr overload.
template <typename Value> struct linear_map_call {
  template <typename Self, VectorOrMatrix B>
    requires(TensorLike<Value> && Value::rank() == 2)
  auto operator()(this const Self &self, const B &value) {
    return matmul(self, value);
  }
  template <typename Self, VectorOrMatrix B>
    requires(TensorLike<Value> && Value::rank() == 2)
  auto operator()(this const Self &self, const Expr<B> &value) {
    return matmul(self, value);
  }
};
} // namespace math::detail
