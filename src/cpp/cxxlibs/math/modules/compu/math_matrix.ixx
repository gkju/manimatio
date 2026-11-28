module;

#include <array>
#include <cstddef>
#include <limits>
#include <mdspan>

export module math:matrix;
import :tensor_traits;

export namespace math {

// Compact, row-major matrix for fixed-size renderer calculations.
template <typename T, std::size_t Rows, std::size_t Columns>
class Matrix : public detail::linear_map_call<Matrix<T, Rows, Columns>> {
  static_assert(Rows == 0 ||
                    Columns <= std::numeric_limits<std::size_t>::max() / Rows,
                "Matrix element count overflows");
  std::array<T, Rows * Columns> values{};

public:
  using value_type = T;
  using Shape = std::extents<std::size_t, Rows, Columns>;

  constexpr Matrix() = default;
  constexpr explicit Matrix(std::array<T, Rows * Columns> values)
      : values(values) {}

  static constexpr std::size_t rank() noexcept { return 2; }
  static constexpr std::size_t size() noexcept { return Rows * Columns; }
  static constexpr std::size_t extent(std::size_t axis) noexcept {
    return Shape{}.extent(axis);
  }

  constexpr T &operator[](std::size_t row, std::size_t column) {
    return values[row * Columns + column];
  }
  constexpr const T &operator[](std::size_t row, std::size_t column) const {
    return values[row * Columns + column];
  }

  constexpr auto transpose() const {
    Matrix<T, Columns, Rows> result;
    for (std::size_t row = 0; row < Rows; ++row)
      for (std::size_t column = 0; column < Columns; ++column)
        result[column, row] = (*this)[row, column];
    return result;
  }

  constexpr auto view() & { return std::mdspan<T, Shape>{values.data()}; }
  constexpr auto view() const & {
    return std::mdspan<const T, Shape>{values.data()};
  }
  auto view() && = delete;
  auto view() const && = delete;
};

using Matrix4x4 = Matrix<double, 4, 4>;

} // namespace math
