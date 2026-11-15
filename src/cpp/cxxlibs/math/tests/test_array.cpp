#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

import math;

namespace {
template <typename T>
concept HasTemporaryView = requires(T &&value) { std::move(value).view(); };
} // namespace

TEST_CASE("Renderer math types have compact value storage", "[math][small]") {
  STATIC_REQUIRE(sizeof(math::Vec2) == 2 * sizeof(double));
  STATIC_REQUIRE(sizeof(math::Vec3) == 3 * sizeof(double));
  STATIC_REQUIRE(sizeof(math::Matrix4x4) == 16 * sizeof(double));
  STATIC_REQUIRE(std::is_trivially_copyable_v<math::Vec3>);
  STATIC_REQUIRE(std::is_trivially_copyable_v<math::Matrix4x4>);
  constexpr math::Vec2 point{{2.0, 3.0}};
  STATIC_REQUIRE(point[0] == 2.0);
  STATIC_REQUIRE(point[1] == 3.0);
  STATIC_REQUIRE(point.size() == 2);
  STATIC_REQUIRE(point.x() == 2.0);
  STATIC_REQUIRE(point.y() == 3.0);

  math::Matrix4x4 matrix;
  REQUIRE(matrix.rank() == 2);
  REQUIRE(matrix.size() == 16);
  REQUIRE(matrix[1, 2] == 0.0);
  matrix[1, 2] = 7.0;
  REQUIRE(matrix.view().data_handle()[6] == 7.0);

  constexpr math::Matrix<int, 2, 3> rectangular{{1, 2, 3, 4, 5, 6}};
  constexpr auto transposed = rectangular.transpose();
  STATIC_REQUIRE(transposed.extent(0) == 3);
  STATIC_REQUIRE(transposed.extent(1) == 2);
  STATIC_REQUIRE(transposed[2, 1] == 6);
}

TEST_CASE("Arrays are flat allocations with deep copies", "[math][array]") {
  math::Array<int> values(24);
  REQUIRE(values.size() == 24);
  REQUIRE(values[23] == 0);
  values[23] = 9;
  REQUIRE(values.view()[23] == 9);
  auto copy = values;
  copy[23] = 10;
  REQUIRE(values[23] == 9);
  REQUIRE(copy.data() != values.data());

  auto *allocation = copy.data();
  auto moved = std::move(copy);
  REQUIRE(moved.data() == allocation);
  REQUIRE(copy.size() == 0);
  REQUIRE(copy.data() == nullptr);

  math::Array<int> empty;
  REQUIRE(empty.size() == 0);
  REQUIRE(empty.view().empty());
  empty = moved;
  empty[0] = 7;
  REQUIRE(moved[0] == 0);
  REQUIRE(empty.size() == 24);

  math::Array<bool> flags(2);
  flags[1] = true;
  REQUIRE(flags.view()[1]);
  STATIC_REQUIRE_FALSE(HasTemporaryView<math::Array<int>>);
  STATIC_REQUIRE(
      std::is_same_v<decltype(std::as_const(values).view()[0]), const int &>);
}

TEST_CASE("Array views preserve ownership and constness", "[math][array]") {
  math::Vec3 original{{1.0, 2.0, 3.0}};
  auto copy = original;
  copy.view()[0] = 10.0;
  REQUIRE(original[0] == 1.0);
  REQUIRE(copy[0] == 10.0);

  auto moved = std::move(copy);
  moved.view()[1] = 20.0;
  REQUIRE(moved[1] == 20.0);
  REQUIRE(original[1] == 2.0);

  math::Array<int> dynamic(2);
  dynamic[0] = 5;
  auto dynamic_copy = dynamic;
  dynamic_copy.view()[0] = 6;
  REQUIRE(dynamic[0] == 5);
  auto dynamic_moved = std::move(dynamic_copy);
  REQUIRE(dynamic_moved.view()[0] == 6);

  const auto &read_only = original;
  STATIC_REQUIRE(std::is_same_v<decltype(read_only.view()[0]), const double &>);
  STATIC_REQUIRE_FALSE(HasTemporaryView<math::Vec3>);
  STATIC_REQUIRE_FALSE(HasTemporaryView<const math::Vec3>);
}

TEST_CASE("Arrays reject overflowing byte counts", "[math][array]") {
  REQUIRE_THROWS_AS(
      (math::Array<double>(std::numeric_limits<std::size_t>::max())),
      std::length_error);
}

TEST_CASE("Renderer vectors work as expression values", "[math][small][expr]") {
  math::Param<math::Vec3> position{math::Vec3{{1.0, 2.0, 3.0}}};
  auto x = math::apply([](math::Vec3 p) { return p[0]; }, position);
  REQUIRE(x.evaluate() == 1.0);

  position = math::Vec3{{4.0, 5.0, 6.0}};
  REQUIRE(x.evaluate() == 4.0);
}
