module;

#include <array>
#include <concepts>
#include <cstddef>
#include <limits>
#include <mdspan>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

export module math:array;

export namespace math {

inline constexpr std::size_t DynExtent = std::dynamic_extent;

template <typename T, std::size_t... Extents> class Array {
public:
  using value_type = T;
  using Shape = std::extents<std::size_t, Extents...>;

private:
  // vector<bool> does not provide the bool* required by a default mdspan.
  static_assert(Shape::rank_dynamic() == 0 || !std::is_same_v<T, bool>,
                "Dynamic bool arrays require unpacked storage");

  template <std::integral Size>
  static constexpr std::size_t checked_extent(Size size) {
    if constexpr (std::is_signed_v<Size>) {
      if (size < 0)
        throw std::invalid_argument("Array extent cannot be negative");
    }

    if constexpr (std::numeric_limits<Size>::digits >
                  std::numeric_limits<std::size_t>::digits) {
      if (size > static_cast<Size>(std::numeric_limits<std::size_t>::max()))
        throw std::length_error("Array extent is too large");
    }
    return static_cast<std::size_t>(size);
  }

  static constexpr std::size_t element_count(const Shape &shape) {
    for (std::size_t i = 0; i < Shape::rank(); ++i) {
      if (shape.extent(i) == 0)
        return 0;
    }

    std::size_t count = 1;
    for (std::size_t i = 0; i < Shape::rank(); ++i) {
      if (count > std::numeric_limits<std::size_t>::max() / shape.extent(i))
        throw std::length_error("Array element count overflows");
      count *= shape.extent(i);
    }
    return count;
  }

  static constexpr auto allocate(const Shape &shape) {
    if constexpr (Shape::rank_dynamic() == 0) {
      return std::array<T, element_count(Shape{})>{};
    } else {
      return std::vector<T>(element_count(shape));
    }
  }

  using Storage = decltype(allocate(Shape{}));

  [[no_unique_address]] Shape shape;
  Storage data;

public:
  constexpr Array() : shape{}, data(allocate(shape)) {}

  template <std::integral... Sizes>
    requires(sizeof...(Sizes) > 0 &&
             sizeof...(Sizes) == Shape::rank_dynamic())
  constexpr explicit Array(Sizes... sizes)
      : shape(checked_extent(sizes)...), data(allocate(shape)) {}

  // Flat, row-major values for a fully static shape.
  constexpr explicit Array(Storage values)
    requires(Shape::rank_dynamic() == 0)
      : shape{}, data(std::move(values)) {}

  static constexpr std::size_t rank() noexcept { return Shape::rank(); }
  constexpr std::size_t extent(std::size_t axis) const noexcept {
    return shape.extent(axis);
  }
  constexpr std::size_t size() const noexcept { return data.size(); }

  constexpr auto view() & {
    return std::mdspan<T, Shape>{data.data(), shape};
  }
  constexpr auto view() const & {
    return std::mdspan<const T, Shape>{data.data(), shape};
  }
  auto view() && = delete;
  auto view() const && = delete;

  template <std::integral... Indices>
    requires(sizeof...(Indices) == Shape::rank())
  constexpr T &operator[](Indices... indices) {
    return view()[indices...];
  }
  template <std::integral... Indices>
    requires(sizeof...(Indices) == Shape::rank())
  constexpr const T &operator[](Indices... indices) const {
    return view()[indices...];
  }
};
} // namespace math
