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
import :tensor_traits;

namespace math::detail {

// Tensor storage: a flat, exclusively owned allocation. Copies are deep.
template <typename T> class Array {
  std::unique_ptr<T[]> buffer;
  std::size_t count = 0;

public:
  Array() = default;

  explicit Array(std::size_t count) : count(count) {
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
      throw std::length_error("Array allocation is too large");
    if (count != 0)
      buffer = std::make_unique<T[]>(count);
  }

  explicit Array(std::span<const T> values) : Array(values.size()) {
    std::copy(values.begin(), values.end(), buffer.get());
  }

  Array(const Array &other) : Array(std::span<const T>{other.data(), other.size()}) {}
  Array(Array &&other) noexcept
      : buffer(std::move(other.buffer)), count(std::exchange(other.count, 0)) {}

  Array &operator=(Array other) noexcept {
    buffer.swap(other.buffer);
    std::swap(count, other.count);
    return *this;
  }

  std::size_t size() const noexcept { return count; }
  T *data() noexcept { return buffer.get(); }
  const T *data() const noexcept { return buffer.get(); }
};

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

// Check known axes here; dynamic sizes are checked against actual values.
template <typename From, typename To>
consteval bool static_axes_broadcastable() {
  if constexpr (From::rank() > To::rank()) {
    return false;
  } else {
    constexpr auto leading_axes = To::rank() - From::rank();
    for (std::size_t axis = 0; axis < From::rank(); ++axis) {
      auto source_extent = From::static_extent(axis);
      auto target_extent = To::static_extent(axis + leading_axes);
      if (source_extent != std::dynamic_extent &&
          target_extent != std::dynamic_extent && source_extent != 1 &&
          source_extent != target_extent)
        return false;
    }
    return true;
  }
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
      std::array<std::size_t, Shape::rank()> sorted_axes{};
      for (std::size_t i = 0; i < Shape::rank(); ++i)
        sorted_axes[i] = i;
      std::sort(sorted_axes.begin(), sorted_axes.end(), [&](auto a, auto b) {
        return physical_strides_[a] < physical_strides_[b];
      });
      return sorted_axes;
    }

    std::size_t checked_physical_span() const {
      if (logical_size_ == 0)
        return 0;
      std::size_t physical_span = 1;
      for (auto axis : axes_by_physical_stride()) {
        if (logical_shape_.extent(axis) <= 1)
          continue;
        // A stride beyond the offsets covered so far leaves a hole in the buffer.
        if (physical_strides_[axis] > physical_span)
          throw std::invalid_argument(
              "Tensor layout must cover its physical span without gaps");
        auto axis_span = detail::checked_product(
            logical_shape_.extent(axis) - 1, physical_strides_[axis]);
        if (axis_span > std::numeric_limits<std::size_t>::max() - physical_span)
          throw std::length_error("Tensor span overflows");
        physical_span += axis_span;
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
// Visit logical coordinates in row-major order: once for a scalar, never for
// an empty tensor. Physical strides do not affect this traversal.
template <typename Shape, typename F>
void for_each_index(const Shape &shape, F &&visit) {
  const auto logical_size = element_count(shape);
  std::array<std::size_t, Shape::rank()> logical_index{};
  for (std::size_t linear_index = 0; linear_index < logical_size;
       ++linear_index) {
    std::invoke(visit, logical_index);
    for (std::size_t axis = Shape::rank(); axis-- > 0;) {
      if (++logical_index[axis] != shape.extent(axis))
        break;
      logical_index[axis] = 0;
    }
  }
}

// Both permutations and contractions need distinct, in-range axes.
template <std::size_t Rank>
constexpr bool valid_axes(std::span<const std::size_t> axes) {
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
  std::shared_ptr<const detail::Array<T>> storage;

  using Mapping = decltype(mapping);

  template <typename, std::size_t...> friend class Tensor;
  template <typename, std::size_t...> friend class MutableTensor;

  Tensor(Mapping mapping, std::shared_ptr<const detail::Array<T>> storage)
      : mapping(mapping), storage(std::move(storage)) {}

public:
  using value_type = T;
  using Shape = typename Mapping::extents_type;

  Tensor() : Tensor(Shape{}) {}
  explicit Tensor(Shape shape)
      : mapping(detail::row_major_mapping(shape)),
        storage(std::make_shared<const detail::Array<T>>(
            mapping.required_span_size())) {}

  template <std::integral... Sizes>
    requires(sizeof...(Sizes) > 0 && sizeof...(Sizes) == Shape::rank_dynamic())
  explicit Tensor(Sizes... sizes)
      : Tensor(Shape{detail::checked_extent(sizes)...}) {}

  explicit Tensor(std::array<T, detail::element_count(Shape{})> values)
    requires(Shape::rank_dynamic() == 0)
      : Tensor(detail::row_major_mapping(Shape{}),
               std::make_shared<const detail::Array<T>>(
                   std::span<const T>{values})) {}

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
    using OutputShape = typename Result::Shape;
    constexpr auto leading_axes = OutputShape::rank() - Shape::rank();
    static_assert(detail::static_axes_broadcastable<Shape, OutputShape>(),
                  "Incompatible static broadcast dimensions");
    // Foreign extents may use another index type; normalize before mapping.
    std::array<std::size_t, OutputShape::rank()> sizes{};
    for (std::size_t axis = 0; axis < OutputShape::rank(); ++axis)
      sizes[axis] = detail::checked_extent(target_shape.extent(axis));
    OutputShape logical_shape{sizes};
    std::array<std::size_t, OutputShape::rank()> physical_strides{};
    for (std::size_t axis = 0; axis < Shape::rank(); ++axis) {
      auto source_extent = extent(axis);
      auto target_extent = logical_shape.extent(axis + leading_axes);
      if (source_extent != target_extent && source_extent != 1)
        throw std::invalid_argument("Incompatible broadcast dimensions");
      physical_strides[axis + leading_axes] =
          source_extent == target_extent ? mapping.stride(axis) : 0;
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

  // Edit a private copy and return it as an immutable Tensor.
  template <typename F> Tensor updated(F &&update) const;
};

// Writable tensor; copies and lvalue permutations own separate storage.
template <typename T, std::size_t... Extents>
class MutableTensor
    : public detail::linear_map_call<MutableTensor<T, Extents...>> {
  // Writable mappings stay unique, including after an axis permutation.
  std::layout_stride::mapping<std::extents<std::size_t, Extents...>> mapping;
  // Exclusive ownership: copying Array copies its elements.
  detail::Array<T> storage;

  using Mapping = decltype(mapping);

  template <typename, std::size_t...> friend class Tensor;
  template <typename, std::size_t...> friend class MutableTensor;

  MutableTensor(Mapping mapping, detail::Array<T> storage)
      : mapping(mapping), storage(std::move(storage)) {}

public:
  using value_type = T;
  using Shape = typename Mapping::extents_type;

  MutableTensor() : MutableTensor(Shape{}) {}
  explicit MutableTensor(Shape shape)
      : mapping(detail::row_major_mapping(shape)),
        storage(mapping.required_span_size()) {}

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
        mapping, std::make_shared<const detail::Array<T>>(std::move(storage)));
  }
};

template <typename T, std::size_t... Extents>
MutableTensor<T, Extents...> Tensor<T, Extents...>::to_mutable() const {
  auto dense_mapping = detail::row_major_mapping(mapping.extents());
  if (mapping == Mapping{dense_mapping})
    return MutableTensor<T, Extents...>(dense_mapping, *storage);
  MutableTensor<T, Extents...> mutable_copy(mapping.extents());
  auto *next_element = mutable_copy.view().data_handle();
  detail::for_each_index(mapping.extents(), [&](const auto &index) {
    *next_element++ = detail::indexed(*this, index);
  });
  return mutable_copy;
}

template <typename T, std::size_t... Extents>
template <typename F>
Tensor<T, Extents...> Tensor<T, Extents...>::updated(F &&update) const {
  auto mutable_copy = to_mutable();
  std::invoke(std::forward<F>(update), mutable_copy);
  return std::move(mutable_copy).freeze();
}
} // namespace math
