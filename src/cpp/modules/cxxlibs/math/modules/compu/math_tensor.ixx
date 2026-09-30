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
import :tensor_traits;

namespace math::detail {

// Reject negative or unrepresentable sizes before constructing std::extents.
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

// Sizes and strides must never wrap around to a smaller allocation.
constexpr std::size_t checked_product(std::size_t a, std::size_t b) {
  if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b)
    throw std::length_error("Tensor size or stride overflows");
  return a * b;
}

// Rank zero has one element. Check for empty axes before multiplying so an
// empty shape cannot overflow just because another axis is large.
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

// Dense row-major strides for a newly allocated tensor.
template <typename Shape> auto row_major_mapping(const Shape &logical_shape) {
  // Validate before constructing an mdspan mapping.
  element_count(logical_shape);
  std::array<std::size_t, Shape::rank()> physical_strides{};
  std::size_t stride = 1;
  for (std::size_t axis = Shape::rank(); axis-- > 0;) {
    physical_strides[axis] = stride;
    // layout_stride requires positive strides, even for empty tensors.
    if (axis != 0)
      stride = checked_product(
          stride, std::max(std::size_t{1}, logical_shape.extent(axis)));
  }
  return std::layout_stride::mapping<Shape>{logical_shape, physical_strides};
}
} // namespace math::detail

export namespace math {
// Read-only mdspan layout; offsets may repeat but must cover their full span.
// Keeping the policy in math also gives its views ADL for tensor operations.
struct tensor_layout {
  template <typename Shape> class mapping {
    // Logical dimensions bound valid indices, including broadcast repeats.
    Shape logical_shape_{};
    // Buffer distance in elements for one step along each logical axis.
    // A zero stride repeats the same elements without growing the buffer.
    std::array<std::size_t, Shape::rank()> physical_strides_{};
    std::size_t logical_size_ = detail::element_count(logical_shape_);
    // Construction validates coverage and overflow once for this span.
    std::size_t physical_span_ = 0;

    // Layout checks follow physical strides, regardless of logical axis order.
    auto axes_by_physical_stride() const noexcept {
      std::array<std::size_t, Shape::rank()> order{};
      for (std::size_t i = 0; i < Shape::rank(); ++i)
        order[i] = i;
      std::sort(order.begin(), order.end(), [&](auto a, auto b) {
        return physical_strides_[a] < physical_strides_[b];
      });
      return order;
    }

    // Shortest strides must fill a contiguous prefix before longer strides
    // extend it. Repeated offsets are allowed; gaps reject the mapping.
    std::size_t checked_physical_span() const {
      if (logical_size_ == 0)
        return 0;
      std::size_t physical_span = 1;
      for (auto axis : axes_by_physical_stride()) {
        if (logical_shape_.extent(axis) <= 1)
          continue;
        if (physical_strides_[axis] > physical_span)
          throw std::invalid_argument(
              "Tensor layout must cover its physical span without gaps");
        auto contribution = detail::checked_product(
            logical_shape_.extent(axis) - 1, physical_strides_[axis]);
        if (contribution >
            std::numeric_limits<std::size_t>::max() - physical_span)
          throw std::length_error("Tensor span overflows");
        physical_span += contribution;
      }
      return physical_span;
    }

  public:
    using extents_type = Shape;
    using index_type = typename Shape::index_type;
    using size_type = typename Shape::size_type;
    using rank_type = typename Shape::rank_type;
    using layout_type = tensor_layout;

    mapping() : mapping(detail::row_major_mapping(Shape{})) {}
    mapping(const std::layout_stride::mapping<Shape> &other)
        : logical_shape_(other.extents()) {
      for (std::size_t i = 0; i < Shape::rank(); ++i)
        physical_strides_[i] = other.stride(i);
      physical_span_ = checked_physical_span();
    }
    mapping(Shape logical_shape,
            std::array<std::size_t, Shape::rank()> physical_strides)
        : logical_shape_(logical_shape), physical_strides_(physical_strides) {
      physical_span_ = checked_physical_span();
    }

    const Shape &extents() const noexcept { return logical_shape_; }
    std::size_t size() const noexcept { return logical_size_; }
    auto strides() const noexcept { return physical_strides_; }
    std::size_t stride(std::size_t axis) const noexcept {
      return physical_strides_[axis];
    }

    template <std::integral... I>
      requires(sizeof...(I) == Shape::rank())
    std::size_t operator()(I... indices) const noexcept {
      std::array<std::size_t, Shape::rank()> logical_index{
          static_cast<std::size_t>(indices)...};
      std::size_t physical_offset = 0;
      for (std::size_t i = 0; i < Shape::rank(); ++i)
        physical_offset += logical_index[i] * physical_strides_[i];
      return physical_offset;
    }

    // Every offset in this span is reachable, possibly more than once.
    std::size_t required_span_size() const noexcept { return physical_span_; }
    static constexpr bool is_always_unique() noexcept { return false; }
    static constexpr bool is_always_exhaustive() noexcept { return true; }
    static constexpr bool is_always_strided() noexcept { return true; }
    bool is_strided() const noexcept { return true; }

    // With full coverage, equal logical and physical counts rule out aliasing.
    bool is_unique() const noexcept { return logical_size_ == physical_span_; }
    constexpr bool is_exhaustive() const noexcept { return true; }
    friend bool operator==(const mapping &, const mapping &) = default;
  };
};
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

// Visit logical coordinates in row-major order: once for a scalar, never for
// an empty tensor. Physical strides do not affect this traversal.
template <typename Shape, typename F>
void for_each_index(const Shape &shape, F &&f) {
  const auto count = element_count(shape);
  std::array<std::size_t, Shape::rank()> index{};
  for (std::size_t n = 0; n < count; ++n) {
    std::invoke(f, index);
    for (std::size_t axis = Shape::rank(); axis-- > 0;) {
      if (++index[axis] != shape.extent(axis))
        break;
      index[axis] = 0;
    }
  }
}

// Both permutations and contractions need distinct, in-range axes.
template <std::size_t Rank, std::size_t Count>
consteval bool valid_axes(const std::array<std::size_t, Count> &axes) {
  std::array<bool, Rank> seen{};
  for (auto axis : axes) {
    if (axis >= Rank || seen[axis])
      return false;
    seen[axis] = true;
  }
  return true;
}

// A permutation additionally has to name every input axis.
template <std::size_t Rank, std::size_t... Axes>
consteval bool is_permutation() {
  return sizeof...(Axes) == Rank &&
         valid_axes<Rank>(std::array<std::size_t, sizeof...(Axes)>{Axes...});
}

// Move each extent together with its stride; the element buffer stays put.
template <std::size_t... Axes, typename Mapping>
auto permuted_mapping(const Mapping &mapping) {
  using Shape = typename Mapping::extents_type;
  using Result = std::extents<std::size_t, Shape::static_extent(Axes)...>;
  return typename Mapping::layout_type::template mapping<Result>{
      Result{mapping.extents().extent(Axes)...},
      std::array<std::size_t, sizeof...(Axes)>{mapping.stride(Axes)...}};
}

// Swap matrix axes while leaving any leading batch axes in place.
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

// Immutable host tensor with logical extents and element strides.
template <typename T, std::size_t... Extents>
class Tensor : public detail::linear_map_call<Tensor<T, Extents...>> {
  // Zero strides represent broadcast axes; the buffer need not match size().
  tensor_layout::mapping<std::extents<std::size_t, Extents...>> mapping;
  // Copies, broadcasts and permutations share this immutable allocation.
  std::shared_ptr<const Array<T>> storage;

  using Mapping = decltype(mapping);

  template <typename, std::size_t...> friend class Tensor;
  template <typename, std::size_t...> friend class MutableTensor;

  Tensor(Mapping mapping, std::shared_ptr<const Array<T>> storage)
      : mapping(mapping), storage(std::move(storage)) {}

public:
  using value_type = T;
  using Shape = typename Mapping::extents_type;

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

  // Logical count, including repeats. Construction already checked overflow.
  std::size_t size() const noexcept { return mapping.size(); }

  // Allocation size bounds flat pointer access; it can differ from size().
  std::size_t storage_size() const noexcept { return storage->size(); }

  // Borrow storage; an owning Tensor must outlive the returned mdspan.
  auto view() const & {
    return std::mdspan<const T, Shape, tensor_layout>{storage->data(), mapping};
  }
  auto view() && = delete;
  auto view() const && = delete;

  template <std::integral... Indices>
    requires(sizeof...(Indices) == Shape::rank())
  const T &operator[](Indices... indices) const {
    return storage->data()[mapping(indices...)];
  }

  operator T() const
    requires(Shape::rank() == 0)
  {
    return (*this)[];
  }

  // Right-align axes and expand singletons with zero strides, sharing storage.
  template <std::integral Index, std::size_t... Target>
    requires(sizeof...(Target) >= Shape::rank())
  auto broadcast_to(const std::extents<Index, Target...> &target_shape) const {
    using Result = Tensor<T, Target...>;
    using Out = typename Result::Shape;
    constexpr auto leading = Out::rank() - Shape::rank();
    static_assert(
        [] {
          for (std::size_t axis = 0; axis < Shape::rank(); ++axis) {
            auto from = Shape::static_extent(axis);
            auto to = Out::static_extent(axis + leading);
            if (from != DynExtent && to != DynExtent && from != 1 && from != to)
              return false;
          }
          return true;
        }(),
        "Incompatible static broadcast dimensions");
    // Foreign extents may use another index type; normalize before mapping.
    std::array<std::size_t, Out::rank()> sizes{};
    for (std::size_t axis = 0; axis < Out::rank(); ++axis)
      sizes[axis] = detail::checked_extent(target_shape.extent(axis));
    Out logical_shape{sizes};
    std::array<std::size_t, Out::rank()> physical_strides{};
    for (std::size_t axis = 0; axis < Shape::rank(); ++axis) {
      auto from = extent(axis);
      auto to = logical_shape.extent(axis + leading);
      if (from != to && from != 1)
        throw std::invalid_argument("Incompatible broadcast dimensions");
      physical_strides[axis + leading] = from == to ? mapping.stride(axis) : 0;
    }
    return Result(typename Result::Mapping{logical_shape, physical_strides},
                  storage);
  }

  // Template extents describe the shape; arguments fill only dynamic slots.
  template <std::size_t... Target, std::integral... Sizes>
    requires(sizeof...(Target) >= Shape::rank() &&
             sizeof...(Sizes) ==
                 std::extents<std::size_t, Target...>::rank_dynamic())
  auto broadcast_to(Sizes... sizes) const {
    return broadcast_to(
        std::extents<std::size_t, Target...>{detail::checked_extent(sizes)...});
  }

  // Reorder axes by changing metadata only; retain shared ownership.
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

  // Copy into a dense buffer; row-major inputs use a bulk copy and broadcasts
  // expand their repeated logical entries.
  MutableTensor<T, Extents...> to_mutable() const;

  // Apply edits to a private copy and return its frozen snapshot.
  template <typename F> Tensor updated(F &&update) const;
};

// Writable tensor; copies and lvalue permutations own separate storage.
template <typename T, std::size_t... Extents>
class MutableTensor
    : public detail::linear_map_call<MutableTensor<T, Extents...>> {
  // Writable mappings stay unique, including after an axis permutation.
  std::layout_stride::mapping<std::extents<std::size_t, Extents...>> mapping;
  // Exclusive ownership: copying Array copies its elements.
  Array<T> storage;

  using Mapping = decltype(mapping);

  template <typename, std::size_t...> friend class Tensor;
  template <typename, std::size_t...> friend class MutableTensor;

  MutableTensor(Mapping mapping, Array<T> storage)
      : mapping(mapping), storage(std::move(storage)) {}

public:
  using value_type = T;
  using Shape = typename Mapping::extents_type;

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

  // Borrow storage; the owning MutableTensor must outlive either view.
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
    return storage.data()[mapping(indices...)];
  }
  template <std::integral... Indices>
    requires(sizeof...(Indices) == Shape::rank())
  const T &operator[](Indices... indices) const {
    return storage.data()[mapping(indices...)];
  }

  operator T() const
    requires(Shape::rank() == 0)
  {
    return (*this)[];
  }

  // Lvalues copy the buffer; rvalues transfer it. Ownership stays exclusive.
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

  // Transfer the buffer to shared immutable ownership without copying elements.
  Tensor<T, Extents...> freeze() && {
    return Tensor<T, Extents...>(
        mapping, std::make_shared<const Array<T>>(std::move(storage)));
  }
};

template <typename T, std::size_t... Extents>
MutableTensor<T, Extents...> Tensor<T, Extents...>::to_mutable() const {
  auto dense = detail::row_major_mapping(mapping.extents());
  if (mapping == Mapping{dense})
    return MutableTensor<T, Extents...>(dense, *storage);
  MutableTensor<T, Extents...> result(mapping.extents());
  auto *out = result.view().data_handle();
  detail::for_each_index(mapping.extents(), [&](const auto &index) {
    *out++ = detail::indexed(*this, index);
  });
  return result;
}

template <typename T, std::size_t... Extents>
template <typename F>
Tensor<T, Extents...> Tensor<T, Extents...>::updated(F &&update) const {
  auto work = to_mutable();
  std::invoke(std::forward<F>(update), work);
  return std::move(work).freeze();
}
} // namespace math
