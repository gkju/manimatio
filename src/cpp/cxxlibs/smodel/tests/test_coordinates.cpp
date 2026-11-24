#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <type_traits>
#include <variant>

import math;
import smodel;

using namespace smodel;

TEST_CASE("Local and global coordinates require an explicit transform",
          "[smodel][coordinates]") {
  STATIC_REQUIRE_FALSE(
      std::is_convertible_v<LocalCoordinates, GlobalCoordinates>);
  STATIC_REQUIRE_FALSE(std::is_convertible_v<math::Vec3, LocalCoordinates>);
  const LocalCoordinates local{1, 2, 3};
  const auto transform = Transform::translation(4, 5, 6) *
                         Transform::rotation_x(std::numbers::pi / 2) *
                         Transform::uniform_scale(2);
  const auto global = to_global(transform, local);
  REQUIRE(global[0] == Catch::Approx(6));
  REQUIRE(global[1] == Catch::Approx(-1));
  REQUIRE(global[2] == Catch::Approx(10));
  const auto roundtrip = to_local(transform, global);
  for (std::size_t axis = 0; axis < 3; ++axis)
    REQUIRE(roundtrip[axis] == Catch::Approx(local[axis]));
}

TEST_CASE("Coordinate expressions retain their space and parameter inputs",
          "[smodel][coordinates][expr]") {
  math::Param<LocalCoordinates> local{LocalCoordinates{1, 2, 3}};
  math::Param<double> x{4};
  Square square;
  square.translate(x, 0, 0);
  const auto global = square.to_global(local);
  STATIC_REQUIRE(
      std::is_same_v<decltype(global), const math::Expr<GlobalCoordinates>>);
  REQUIRE(global.evaluate()[0] == 5);
  const auto roundtrip = square.to_local(global);
  STATIC_REQUIRE(
      std::is_same_v<decltype(roundtrip), const math::Expr<LocalCoordinates>>);
  REQUIRE(roundtrip.evaluate()[0] == 1);
  local = LocalCoordinates{-2, 3, 4};
  x = 8;
  REQUIRE(global.evaluate()[0] == 6);
  REQUIRE(roundtrip.evaluate()[0] == Catch::Approx(-2));

  const math::Expr<LocalCoordinates> constant{LocalCoordinates{1, 2, 3}};
  const auto description = constant.get_node()->describe();
  REQUIRE(description.result_type.cpp_type == typeid(LocalCoordinates));
  const auto &buffer = std::get<math::TensorConstantView>(
      std::get<math::ConstantDesc>(description.node).value);
  REQUIRE(buffer.logical_shape.size() == 1);
  REQUIRE(buffer.logical_shape[0] == 3);
  REQUIRE(static_cast<const double *>(buffer.data)[2] == 3);
}

TEST_CASE("Coordinate conversion inverts general projective transforms",
          "[smodel][coordinates]") {
  Transform projective{
      math::Matrix4x4{{0, 1, 0, 2, 1, 0, 0, 3, 0, 0, 2, 1, 0, 0, 0.5, 1}}};
  const LocalCoordinates local{2, 3, 4};
  const auto global = to_global(projective, local);
  REQUIRE(global[0] == Catch::Approx(5.0 / 3));
  REQUIRE(global[1] == Catch::Approx(5.0 / 3));
  REQUIRE(global[2] == Catch::Approx(3));
  const auto roundtrip = to_local(projective, global);
  for (std::size_t axis = 0; axis < 3; ++axis)
    REQUIRE(roundtrip[axis] == Catch::Approx(local[axis]));

  math::Param<Transform> placement{projective};
  const auto animated = to_local(placement, to_global(placement, local));
  for (std::size_t axis = 0; axis < 3; ++axis)
    REQUIRE(animated.evaluate()[axis] == Catch::Approx(local[axis]));
  placement = Transform::translation(3, 4, 5);
  REQUIRE(animated.evaluate()[0] == Catch::Approx(2));
}

TEST_CASE("Only inverse coordinate queries reject singular transforms",
          "[smodel][coordinates]") {
  const auto collapsed = Transform::uniform_scale(0);
  REQUIRE(to_global(collapsed, LocalCoordinates{1, 2, 3})[0] == 0);
  REQUIRE_THROWS_AS(to_local(collapsed, GlobalCoordinates{}),
                    std::domain_error);

  math::Param<Transform> placement{collapsed};
  const auto local = to_local(placement, GlobalCoordinates{});
  REQUIRE_THROWS_AS(local.evaluate(), std::domain_error);
  placement = Transform{};
  REQUIRE(local.evaluate()[0] == 0);

  const auto nonfinite =
      Transform::uniform_scale(std::numeric_limits<double>::infinity());
  REQUIRE_THROWS_AS(nonfinite.inverse(), std::domain_error);
}
