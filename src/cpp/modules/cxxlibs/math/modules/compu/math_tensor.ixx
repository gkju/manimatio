module;

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <functional>
#include <limits>
#include <mdspan>
#include <memory>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>

export module math:tensor;
import :array;

namespace math::detail {

template <std::integral Size> std::size_t checked_extent(Size size) {
  if constexpr (std::is_signed_v<Size>) {
    if (size < 0)
      throw std::invalid_argument("Tensor extent cannot be negative");
  }
  if constexpr (std::numeric_limits<Size>::digits >
                std::numeric_limits<std::size_t>::digits) {
    if (size > static_cast<Size>(std::numeric_limits<std::size_t>::max()))
      throw std::length_error("Tensor extent is too large");
  }
  return static_cast<std::size_t>(size);
}

constexpr std::size_t checked_product(std::size_t a, std::size_t b) {
  if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b)
    throw std::length_error("Tensor size or stride overflows");
  return a * b;
}

template <typename Shape>
constexpr std::size_t element_count(const Shape &shape) {
  for (std::size_t axis = 0; axis < Shape::rank(); ++axis)
    if (shape.extent(axis) == 0)
      return 0;
  std::size_t count = 1;
  for (std::size_t axis = 0; axis < Shape::rank(); ++axis)
    count = checked_product(count, shape.extent(axis));
  return count;
}

template <typename Shape> auto row_major_mapping(const Shape &shape) {
  element_count(shape); // Validate before constructing an mdspan mapping.
  std::array<std::size_t, Shape::rank()> strides{};
  std::size_t stride = 1;
  for (std::size_t axis = Shape::rank(); axis-- > 0;) {
    strides[axis] = stride;
    // layout_stride requires positive strides, even for empty tensors.
    if (axis != 0)
      stride =
          checked_product(stride, std::max(std::size_t{1}, shape.extent(axis)));
  }
  return std::layout_stride::mapping<Shape>{shape, strides};
}

template <std::size_t Rank, std::size_t... Axes>
consteval bool is_permutation() {
  if constexpr (sizeof...(Axes) != Rank)
    return false;
  std::array<bool, Rank> seen{};
  for (auto axis : std::array<std::size_t, sizeof...(Axes)>{Axes...}) {
    if (axis >= Rank || seen[axis])
      return false;
    seen[axis] = true;
  }
  return true;
}

template <std::size_t... Axes, typename Mapping>
auto permuted_mapping(const Mapping &mapping) {
  using Shape = typename Mapping::extents_type;
  using Result = std::extents<std::size_t, Shape::static_extent(Axes)...>;
  return std::layout_stride::mapping<Result>{
      Result{mapping.extents().extent(Axes)...},
      std::array<std::size_t, sizeof...(Axes)>{mapping.stride(Axes)...}};
}

template <typename Self> auto transpose_last_two(Self &&self) {
  constexpr auto rank = std::remove_cvref_t<Self>::rank();
  return [&]<std::size_t... Axes>(std::index_sequence<Axes...>) {
    return std::forward<Self>(self)
        .template permute<(Axes == rank - 2   ? rank - 1
                           : Axes == rank - 1 ? rank - 2
                                              : Axes)...>();
  }(std::make_index_sequence<rank>{});
}

} // namespace math::detail

export namespace math {

inline constexpr std::size_t DynExtent = std::dynamic_extent;

template <typename T, std::size_t... Extents> class MutableTensor;

// Immutable shared buffer with shape and strides.
template <typename T, std::size_t... Extents> class Tensor {
public:
  using value_type = T;
  using Shape = std::extents<std::size_t, Extents...>;

private:
  using Mapping = std::layout_stride::mapping<Shape>;
  Mapping mapping;
  std::shared_ptr<const Array<T>> storage;

  template <typename, std::size_t...> friend class Tensor;
  template <typename, std::size_t...> friend class MutableTensor;

  Tensor(Mapping mapping, std::shared_ptr<const Array<T>> storage)
      : mapping(mapping), storage(std::move(storage)) {}

public:
  Tensor() : Tensor(Shape{}) {}
  explicit Tensor(Shape shape)
      : mapping(detail::row_major_mapping(shape)),
        storage(
            std::make_shared<const Array<T>>(detail::element_count(shape))) {}

  template <std::integral... Sizes>
    requires(sizeof...(Sizes) > 0 && sizeof...(Sizes) == Shape::rank_dynamic())
  explicit Tensor(Sizes... sizes)
      : Tensor(Shape{detail::checked_extent(sizes)...}) {}

  explicit Tensor(std::array<T, detail::element_count(Shape{})> values)
    requires(Shape::rank_dynamic() == 0)
      : Tensor(detail::row_major_mapping(Shape{}),
               std::make_shared<const Array<T>>(std::span<const T>{values})) {}

  static constexpr std::size_t rank() noexcept { return Shape::rank(); }
  std::size_t extent(std::size_t axis) const noexcept {
    return mapping.extents().extent(axis);
  }
  std::size_t size() const noexcept { return storage->size(); }

  auto view() const & {
    return std::mdspan<const T, Shape, std::layout_stride>{storage->data(),
                                                           mapping};
  }
  auto view() && = delete;
  auto view() const && = delete;

  template <std::integral... Indices>
    requires(sizeof...(Indices) == Shape::rank())
  const T &operator[](Indices... indices) const {
    return view()[indices...];
  }

  template <std::size_t... Axes>
    requires(detail::is_permutation<Shape::rank(), Axes...>())
  auto permute() const {
    using Result = Tensor<T, Shape::static_extent(Axes)...>;
    return Result(detail::permuted_mapping<Axes...>(mapping), storage);
  }

  auto transpose() const
    requires(Shape::rank() >= 2)
  {
    return detail::transpose_last_two(*this);
  }
  MutableTensor<T, Extents...> to_mutable() const;

  template <typename F> Tensor updated(F &&update) const;
};

// Writable tensor; copies and lvalue permutations own separate storage.
template <typename T, std::size_t... Extents> class MutableTensor {
public:
  using value_type = T;
  using Shape = std::extents<std::size_t, Extents...>;

private:
  using Mapping = std::layout_stride::mapping<Shape>;
  Mapping mapping;
  Array<T> storage;

  template <typename, std::size_t...> friend class Tensor;
  template <typename, std::size_t...> friend class MutableTensor;

  MutableTensor(Mapping mapping, Array<T> storage)
      : mapping(mapping), storage(std::move(storage)) {}

public:
  MutableTensor() : MutableTensor(Shape{}) {}
  explicit MutableTensor(Shape shape)
      : mapping(detail::row_major_mapping(shape)),
        storage(detail::element_count(shape)) {}

  template <std::integral... Sizes>
    requires(sizeof...(Sizes) > 0 && sizeof...(Sizes) == Shape::rank_dynamic())
  explicit MutableTensor(Sizes... sizes)
      : MutableTensor(Shape{detail::checked_extent(sizes)...}) {}

  explicit MutableTensor(std::array<T, detail::element_count(Shape{})> values)
    requires(Shape::rank_dynamic() == 0)
      : MutableTensor() {
    std::copy(values.begin(), values.end(), storage.data());
  }

  MutableTensor(const MutableTensor &) = default;
  MutableTensor(MutableTensor &&) = default;
  MutableTensor &operator=(MutableTensor other) noexcept {
    using std::swap;
    swap(mapping, other.mapping);
    swap(storage, other.storage);
    return *this;
  }

  static constexpr std::size_t rank() noexcept { return Shape::rank(); }
  std::size_t extent(std::size_t axis) const noexcept {
    return mapping.extents().extent(axis);
  }
  std::size_t size() const noexcept { return storage.size(); }

  auto view() & {
    return std::mdspan<T, Shape, std::layout_stride>{storage.data(), mapping};
  }
  auto view() const & {
    return std::mdspan<const T, Shape, std::layout_stride>{storage.data(),
                                                           mapping};
  }
  auto view() && = delete;
  auto view() const && = delete;

  template <std::integral... Indices>
    requires(sizeof...(Indices) == Shape::rank())
  T &operator[](Indices... indices) {
    return view()[indices...];
  }
  template <std::integral... Indices>
    requires(sizeof...(Indices) == Shape::rank())
  const T &operator[](Indices... indices) const {
    return view()[indices...];
  }

  template <std::size_t... Axes>
    requires(detail::is_permutation<Shape::rank(), Axes...>())
  auto permute() const & {
    using Result = MutableTensor<T, Shape::static_extent(Axes)...>;
    return Result(detail::permuted_mapping<Axes...>(mapping), storage);
  }
  template <std::size_t... Axes>
    requires(detail::is_permutation<Shape::rank(), Axes...>())
  auto permute() && {
    using Result = MutableTensor<T, Shape::static_extent(Axes)...>;
    return Result(detail::permuted_mapping<Axes...>(mapping),
                  std::move(storage));
  }

  auto transpose() const &
    requires(Shape::rank() >= 2)
  {
    return detail::transpose_last_two(*this);
  }
  auto transpose() &&
    requires(Shape::rank() >= 2)
  {
    return detail::transpose_last_two(std::move(*this));
  }

  Tensor<T, Extents...> freeze() && {
    return Tensor<T, Extents...>(
        mapping, std::make_shared<const Array<T>>(std::move(storage)));
  }
};

template <typename T, std::size_t... Extents>
MutableTensor<T, Extents...> Tensor<T, Extents...>::to_mutable() const {
  return MutableTensor<T, Extents...>(mapping, *storage);
}

template <typename T, std::size_t... Extents>
template <typename F>
Tensor<T, Extents...> Tensor<T, Extents...>::updated(F &&update) const {
  auto work = to_mutable();
  std::invoke(std::forward<F>(update), work);
  return std::move(work).freeze();
}
} // namespace math
