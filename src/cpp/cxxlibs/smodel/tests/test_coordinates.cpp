#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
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

  auto distant = Transform::translation(1e15, 0, 0);
  distant[3, 3] = 2;
  const auto inverse = distant.inverse();
  REQUIRE(inverse[0, 3] == -5e14);
  REQUIRE(inverse[3, 3] == 0.5);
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

TEST_CASE("Taking the inverse rejects numerical singularities and overflow",
          "[smodel][coordinates]") {
  const Transform rank_deficient{
      math::Matrix4x4{{1, 2, 3, 0, 4, 5, 6, 0, 7, 8, 9, 0, 0, 0, 0, 1}}};
  REQUIRE_THROWS_AS(rank_deficient.inverse(), std::domain_error);
  const Transform dependent_rows{math::Matrix4x4{
      {0, 6, -5, -6, 9, -9, -5, 0, 5, 5, -10, -2, 3, -27, 15, 0}}};
  REQUIRE_THROWS_AS(dependent_rows.inverse(), std::domain_error);
  REQUIRE_THROWS_AS(Transform::uniform_scale(1e-320).inverse(),
                    std::domain_error);

  Transform nearly_dependent;
  nearly_dependent[0, 1] = nearly_dependent[1, 0] = 1;
  nearly_dependent[1, 1] += std::numeric_limits<double>::epsilon();
  REQUIRE_THROWS_AS(nearly_dependent.inverse(), std::domain_error);
}

TEST_CASE("Inverse tolerances account for different coordinate scales",
          "[smodel][coordinates]") {
  for (const auto scale : {1e-200, 1e200}) {
    const auto inverse = Transform::uniform_scale(scale).inverse();
    for (std::size_t axis = 0; axis < 3; ++axis)
      REQUIRE(inverse[axis, axis] == Catch::Approx(1 / scale));
    REQUIRE(inverse[3, 3] == 1);
  }
  const auto inverse = Transform::translation(1e200, -1e200, 1e200).inverse();
  REQUIRE(inverse[0, 3] == Catch::Approx(-1e200));
  REQUIRE(inverse[1, 3] == Catch::Approx(1e200));
  REQUIRE(inverse[2, 3] == Catch::Approx(-1e200));

  // Each inverse entry fits in double even though 1 / row_scale does not.
  math::Matrix4x4 tiny{{1, 1, 1, 1, 1, -1, 1, -1, 1, 1, -1, -1, 1, -1, -1, 1}};
  for (std::size_t row = 0; row < 4; ++row)
    for (std::size_t column = 0; column < 4; ++column)
      tiny[row, column] *= 4e-309;
  const auto tiny_inverse = Transform{tiny}.inverse();
  const auto identity = math::matmul(tiny, tiny_inverse.matrix());
  for (std::size_t row = 0; row < 4; ++row)
    for (std::size_t column = 0; column < 4; ++column)
      REQUIRE(identity[row, column] ==
              Catch::Approx(row == column ? 1 : 0).margin(1e-14));
}

TEST_CASE("Affine inverse keeps translation out of the linear solve",
          "[smodel][coordinates]") {
  const auto identity = Transform{}.inverse();
  for (std::size_t axis = 0; axis < 3; ++axis) {
    REQUIRE(identity[axis, 3] == 0);
    REQUIRE_FALSE(std::signbit(identity[axis, 3]));
  }

  const auto angle = std::numbers::pi / 4;
  const auto rotation = Transform::rotation_z(angle);
  for (const auto offset : {1e16, 1e200}) {
    auto shear = Transform::translation(offset, 1, -offset);
    shear[0, 1] = shear[0, 2] = -1;
    REQUIRE(shear.inverse()[0, 3] == -1);

    const auto inverse =
        (Transform::translation(offset, 0, 0) * rotation).inverse();
    REQUIRE(inverse[0, 0] == Catch::Approx(rotation[0, 0]));
    REQUIRE(inverse[0, 1] == Catch::Approx(rotation[1, 0]));
    REQUIRE(inverse[0, 3] / offset == Catch::Approx(-rotation[0, 0]));
    REQUIRE(inverse[1, 3] / offset == Catch::Approx(-rotation[0, 1]));
    REQUIRE(inverse[3, 3] == 1);
  }

  Transform mixed_scales;
  mixed_scales[0, 0] = 1e200;
  mixed_scales[0, 1] = mixed_scales[1, 1] = 1e-200;
  const auto inverse = mixed_scales.inverse();
  REQUIRE(inverse[0, 1] / -1e-200 == Catch::Approx(1));
  REQUIRE((mixed_scales * inverse)[0, 1] == Catch::Approx(0).margin(1e-14));
}
