#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

import math;

namespace {
template <typename T>
concept HasTemporaryView = requires(T &&value) {
  std::move(value).view();
};
} // namespace

TEST_CASE("Static arrays and spatial aliases", "[math][array]") {
  constexpr math::Vec2 point{{2.0, 3.0}};
  STATIC_REQUIRE(point[0] == 2.0);
  STATIC_REQUIRE(point[1] == 3.0);
  STATIC_REQUIRE(point.size() == 2);

  math::Matrix4x4 matrix;
  REQUIRE(matrix.rank() == 2);
  REQUIRE(matrix.size() == 16);
  REQUIRE(matrix[1, 2] == 0.0);
  matrix[1, 2] = 7.0;
  REQUIRE(matrix.view().data_handle()[6] == 7.0);

  math::Array<double> scalar;
  REQUIRE(scalar.rank() == 0);
  REQUIRE(scalar.size() == 1);
  scalar[] = 4.0;
  REQUIRE(scalar[] == 4.0);
}

TEST_CASE("Arrays accept only dynamic extent arguments", "[math][array]") {
  using Mixed = math::Array<double, math::DynExtent, 3, math::DynExtent>;
  STATIC_REQUIRE(std::is_constructible_v<Mixed, int, unsigned>);
  STATIC_REQUIRE_FALSE(std::is_constructible_v<Mixed, int>);
  STATIC_REQUIRE_FALSE(std::is_constructible_v<Mixed, int, int, int>);

  Mixed values(2, 4u);
  REQUIRE(values.extent(0) == 2);
  REQUIRE(values.extent(1) == 3);
  REQUIRE(values.extent(2) == 4);
  REQUIRE(values.size() == 24);
  values[1, 2, 3] = 9.0;
  REQUIRE(values.view().data_handle()[23] == 9.0);

  Mixed empty;
  REQUIRE(empty.extent(0) == 0);
  REQUIRE(empty.extent(1) == 3);
  REQUIRE(empty.extent(2) == 0);
  REQUIRE(empty.size() == 0);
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

  math::Array<int, math::DynExtent> dynamic(2);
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

TEST_CASE("Array extents reject invalid allocation sizes", "[math][array]") {
  using Dynamic = math::Array<double, math::DynExtent, math::DynExtent>;
  REQUIRE_THROWS_AS((Dynamic(-1, 3)), std::invalid_argument);
  REQUIRE_THROWS_AS((Dynamic(std::numeric_limits<std::size_t>::max(), 2)),
                    std::length_error);

  using Empty = math::Array<double, math::DynExtent, math::DynExtent, 0>;
  Empty empty(std::numeric_limits<std::size_t>::max(), 2);
  REQUIRE(empty.size() == 0);
}

TEST_CASE("Arrays work as aggregate expression values", "[math][array][expr]") {
  math::Param<math::Vec3> position{math::Vec3{{1.0, 2.0, 3.0}}};
  auto x = math::apply([](math::Vec3 p) { return p[0]; }, position);
  REQUIRE(x.evaluate() == 1.0);

  position = math::Vec3{{4.0, 5.0, 6.0}};
  REQUIRE(x.evaluate() == 4.0);

  using Dynamic = math::Array<double, math::DynExtent>;
  math::Param<Dynamic> values{Dynamic(2)};
  auto first = math::apply([](const Dynamic &a) { return a[0]; }, values);
  REQUIRE(first.evaluate() == 0.0);
  Dynamic replacement(2);
  replacement[0] = 8.0;
  values = replacement;
  REQUIRE(first.evaluate() == 8.0);
}
