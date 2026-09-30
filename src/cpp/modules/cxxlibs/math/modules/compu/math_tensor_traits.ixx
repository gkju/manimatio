module;

#include <concepts>
#include <cstddef>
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

// Reader protocol: a static rank, integral extents and const indexing.
template <typename T>
concept TensorLike =
    requires(const std::remove_cvref_t<T> &value) {
      typename std::integral_constant<std::size_t,
                                      std::remove_cvref_t<T>::rank()>;
      requires std::integral<decltype(value.extent(0))>;
    } &&
    detail::readable_indices<std::remove_cvref_t<T>>(
        std::make_index_sequence<std::remove_cvref_t<T>::rank()>{});
} // namespace math

namespace math::detail {
// Call syntax is reserved for linear maps; batched products use matmul.
template <typename T>
concept VectorOrMatrix =
    TensorLike<T> && (std::remove_cvref_t<T>::rank() == 1 ||
                      std::remove_cvref_t<T>::rank() == 2);

// Share linear-map call syntax across values and graph handles. The dependent
// matmul call selects eager evaluation or lazy capture, including snapshots.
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
