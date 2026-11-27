#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <limits>
#include <mdspan>
#include <stdexcept>
#include <type_traits>
#include <utility>

import math;

namespace {
template <typename T>
concept HasInverse = requires(const T &value) { math::inverse(value); };

void require_identity(const math::TensorLike auto &matrix) {
  for (std::size_t row = 0; row < matrix.extent(0); ++row)
    for (std::size_t column = 0; column < matrix.extent(1); ++column)
      REQUIRE(matrix[row, column] ==
              Catch::Approx(row == column ? 1 : 0).margin(1e-12));
}
} // namespace

TEST_CASE("Matrix inverse preserves inline storage and element type",
          "[math][inverse]") {
  const math::Matrix<float, 2, 2> small{{4, 7, 2, 6}};
  const auto small_inverse = math::inverse(small);
  STATIC_REQUIRE(
      std::is_same_v<decltype(small_inverse), const math::Matrix<float, 2, 2>>);
  REQUIRE(small_inverse[0, 0] == Catch::Approx(0.6f));
  REQUIRE(small_inverse[0, 1] == Catch::Approx(-0.7f));
  REQUIRE(small_inverse[1, 0] == Catch::Approx(-0.2f));
  REQUIRE(small_inverse[1, 1] == Catch::Approx(0.4f));
  REQUIRE(small[0, 0] == 4);

  const math::Matrix<double, 3, 3> pivoted{{0, 2, 1, 1, 0, 3, 4, 1, 0}};
  const auto inverse = math::inverse(pivoted);
  require_identity(math::matmul(pivoted, inverse));
  require_identity(math::matmul(inverse, pivoted));
  STATIC_REQUIRE_FALSE(HasInverse<math::Vec<double, 3>>);
  STATIC_REQUIRE_FALSE(HasInverse<math::Matrix<int, 2, 2>>);
}

TEST_CASE("Matrix inverse accepts dynamic tensors and strided readers",
          "[math][inverse]") {
  math::MutableTensor<double, math::DynExtent, math::DynExtent> matrix(5, 5);
  for (std::size_t row = 0; row < 5; ++row)
    for (std::size_t column = 0; column < 5; ++column)
      matrix[row, column] =
          row == column ? 8 : double((row + 2 * column) % 3) - 1;
  const auto tensor = std::move(matrix).freeze();
  const auto inverted = math::inverse(tensor);
  STATIC_REQUIRE(std::is_same_v<
                 decltype(inverted),
                 const math::Tensor<double, math::DynExtent, math::DynExtent>>);
  require_identity(math::matmul(tensor, inverted));
  require_identity(math::matmul(inverted, tensor));

  double storage[]{4, 7, 99, 99, 2, 6, 99, 99};
  using Shape = std::dextents<int, 2>;
  const std::mdspan<double, Shape, std::layout_stride> view{
      storage,
      std::layout_stride::mapping<Shape>{Shape{2, 2}, std::array{4, 1}}};
  const auto view_inverse = math::inverse(view);
  require_identity(math::matmul(view, view_inverse));
  require_identity(math::matmul(view_inverse, view));
  REQUIRE(storage[0] == 4);
  REQUIRE(storage[2] == 99);
}

TEST_CASE("Matrix inverse retains small terms beside large entries",
          "[math][inverse]") {
  const math::Matrix<double, 2, 2> matrix{{1e200, 1e-200, 0, 1e-200}};
  const auto inverted = math::inverse(matrix);
  REQUIRE(inverted[0, 1] / -1e-200 == Catch::Approx(1));
  require_identity(math::matmul(matrix, inverted));
  require_identity(math::matmul(inverted, matrix));
}

TEST_CASE("Matrix inverse handles a rotation followed by nonuniform scaling", "[math][inverse]") {
  const double c = std::cos(0.001), s = std::sin(0.001);
  const math::Matrix<double, 2, 2> matrix{{c, -s, 1000 * s, 1000 * c}};
  const auto inverse = math::inverse(matrix);
  require_identity(math::matmul(matrix, inverse));
  require_identity(math::matmul(inverse, matrix));
}

TEST_CASE("Large translations and shears have representable inverses",
          "[math][inverse]") {
  const math::Matrix<float, 2, 2> shear{{1, 300000, 0, 1}};
  const auto unshear = math::inverse(shear);
  REQUIRE(unshear[0, 1] == -300000);
  require_identity(math::matmul(shear, unshear));
  require_identity(math::matmul(unshear, shear));

  constexpr float scale = 0.001f, offset = 1000.f;
  const math::Matrix<float, 4, 4> translated{
      {scale, 0, 0, offset, 0, scale, 0, 0, 0, 0, scale, 0, 0, 0, 0, 1}};
  const auto inverted = math::inverse(translated);
  for (std::size_t axis = 0; axis < 3; ++axis)
    REQUIRE(inverted[axis, axis] == 1.f / scale);
  REQUIRE(inverted[0, 3] == -offset / scale);
}

TEST_CASE("Matrix inverse rejects invalid inputs and handles empty matrices",
          "[math][inverse]") {
  STATIC_REQUIRE_FALSE(HasInverse<math::Matrix<double, 2, 3>>);
  const math::MutableTensor<double, 2, math::DynExtent> rectangular(3);
  REQUIRE_THROWS_AS(math::inverse(rectangular), std::invalid_argument);
  REQUIRE_THROWS_AS(math::inverse(math::Matrix<double, 2, 2>{{1, 2, 2, 4}}),
                    std::domain_error);
  const auto infinity = std::numeric_limits<double>::infinity();
  const auto nan = std::numeric_limits<double>::quiet_NaN();
  REQUIRE_THROWS_AS(math::inverse(math::Matrix<double, 2, 2>{{1, nan, 0, 1}}),
                    std::domain_error);
  REQUIRE_THROWS_AS(
      math::inverse(math::Matrix<double, 2, 2>{{infinity, 0, 0, 1}}),
      std::domain_error);
  REQUIRE_THROWS_AS(math::inverse(math::Matrix<double, 1, 1>{{1e-320}}),
                    std::domain_error);
  // The inverse entries fit in float, but two products in A * inverse overflow.
  const math::Matrix<float, 2, 2> product_overflow{{1e30f, 1e30f, 0, 1e-10f}};
  REQUIRE_THROWS_AS(math::inverse(product_overflow), std::domain_error);
  // Here every product fits. The sum in the last column still overflows.
  constexpr float large = 2e38f;
  const math::Matrix<float, 4, 4> sum_overflow{
      {1, 1, 1, -large, 0, 1, 0, -large, 0, 0, 1, large, 0, 0, 0, 1}};
  REQUIRE_THROWS_AS(math::inverse(sum_overflow), std::domain_error);
  const auto empty = math::inverse(math::Matrix<double, 0, 0>{});
  REQUIRE(empty.size() == 0);
}
