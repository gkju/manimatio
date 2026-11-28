module;

#include <array>
#include <cstddef>
#include <mdspan>

export module math:vec;

export namespace math {

// Renderer-friendly value type: only the components occupy storage.
template <typename T, std::size_t N> class Vec {
  std::array<T, N> values{};

public:
  using value_type = T;
  using Shape = std::extents<std::size_t, N>;

  constexpr Vec() = default;
  constexpr explicit Vec(std::array<T, N> values) : values(values) {}

  static constexpr std::size_t rank() noexcept { return 1; }
  static constexpr std::size_t size() noexcept { return N; }
  static constexpr std::size_t extent(std::size_t axis) noexcept {
    return Shape{}.extent(axis);
  }

  constexpr T &operator[](std::size_t index) { return values[index]; }
  constexpr const T &operator[](std::size_t index) const {
    return values[index];
  }

  constexpr auto view() & { return std::mdspan<T, Shape>{values.data()}; }
  constexpr auto view() const & {
    return std::mdspan<const T, Shape>{values.data()};
  }
  auto view() && = delete;
  auto view() const && = delete;
};

using Vec2 = Vec<double, 2>;
using Vec3 = Vec<double, 3>;

} // namespace math
