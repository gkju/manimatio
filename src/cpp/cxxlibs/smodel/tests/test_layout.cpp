#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <type_traits>

import math;
import smodel;

using namespace smodel;

TEST_CASE("Spatial composition distinguishes points and directions",
          "[smodel][spatial]") {
  const auto transform = Transform::translation(math::Vec3{{10, 20, 30}}) *
                         Transform::uniform_scale(2);
  const auto point = transform.point(math::Vec3{{1, 2, 3}});
  const auto direction = transform.direction(math::Vec3{{1, 2, 3}});
  REQUIRE(point[0] == 12);
  REQUIRE(point[1] == 24);
  REQUIRE(point[2] == 36);
  REQUIRE(direction[0] == 2);
  REQUIRE(direction[1] == 4);
  REQUIRE(direction[2] == 6);
}

TEST_CASE("Rotations and front frames use right-handed Z-up coordinates",
          "[smodel][spatial]") {
  const auto quarter_turn = std::numbers::pi / 2;
  const auto rotated_x =
      Transform::rotation_z(quarter_turn).direction(math::Vec3{{1, 0, 0}});
  REQUIRE(rotated_x[0] == Catch::Approx(0).margin(1e-12));
  REQUIRE(rotated_x[1] == Catch::Approx(1));
  const auto rotated_z =
      Transform::rotation_y(quarter_turn).direction(math::Vec3{{0, 0, 1}});
  REQUIRE(rotated_z[0] == Catch::Approx(1));
  REQUIRE(rotated_z[2] == Catch::Approx(0).margin(1e-12));

  Camera2D camera;
  camera.frame = front_frame({}, math::Vec3{{0, -10, 0}});
  const auto forward = camera.frame.transform.direction(camera.forward);
  const auto up = camera.frame.transform.direction(math::Vec3{{0, 1, 0}});
  REQUIRE(forward[1] == Catch::Approx(1));
  REQUIRE(forward[2] == Catch::Approx(0).margin(1e-12));
  REQUIRE(up[2] == Catch::Approx(1));
}

TEST_CASE("Layout aligns native content in the target frame's axes",
          "[smodel][layout]") {
  const Rect content{math::Vec2{{100, 50}}, math::Vec2{{200, 100}}};
  const auto target = front_frame({math::Vec2{{2, 3}}, math::Vec2{{8, 6}}},
                                  math::Vec3{{10, 20, 30}});
  const auto placed = place(content, target,
                            {.sizing = FitWidth{8},
                             .source = anchors::TopCenter,
                             .target = anchors::TopCenter,
                             .offset = math::Vec2{{0, -0.5}}});

  REQUIRE(placed.rect.size[0] == 200);
  REQUIRE(placed.rect.size[1] == 100);
  const auto top = placed.transform.point(math::Vec3{{100, 100, 0}});
  const auto bottom = placed.transform.point(math::Vec3{{100, 0, 0}});
  REQUIRE(top[0] == Catch::Approx(12));
  REQUIRE(top[1] == Catch::Approx(20));
  REQUIRE(top[2] == Catch::Approx(35.5));
  REQUIRE(bottom[0] == Catch::Approx(12));
  REQUIRE(bottom[2] == Catch::Approx(31.5));
}

TEST_CASE("Layout fits uniformly without stretching", "[smodel][layout]") {
  const Rect content{math::Vec2{{200, 50}}, math::Vec2{{400, 100}}};
  const Frame target{{math::Vec2{}, math::Vec2{{6, 4}}}, {}};
  const auto scale = [&](Layout layout) { return place(content, target, layout).transform[0, 0]; };
  REQUIRE(scale({.sizing = FitWidth{8}}) == Catch::Approx(0.02));
  REQUIRE(scale({.sizing = FitHeight{2}}) == Catch::Approx(0.02));
  REQUIRE(scale({.sizing = FitInside{}}) == Catch::Approx(0.015));

  const auto fitted = place(content, target, {.sizing = FitInside{}});
  const auto top_right = fitted.transform.point(math::Vec3{{400, 100, 0}});
  REQUIRE(top_right[0] == Catch::Approx(3));
  REQUIRE(top_right[1] == Catch::Approx(0.75));

  const auto tall = place(content, target, {.sizing = FitHeight{2}});
  REQUIRE(tall.transform.point(math::Vec3{{400, 100, 0}})[0] ==
          Catch::Approx(4));
  REQUIRE(tall.transform.point(math::Vec3{{400, 100, 0}})[1] ==
          Catch::Approx(1));

  const auto scaled = place(content, target, {.sizing = UniformScale{0.5}});
  const auto center = scaled.transform.point(math::Vec3{{200, 50, 0}});
  REQUIRE(center[0] == Catch::Approx(0));
  REQUIRE(center[1] == Catch::Approx(0));
}

TEST_CASE("Layout rejects undefined fits and nonfinite placement",
          "[smodel][layout]") {
  const Rect empty{math::Vec2{}, math::Vec2{{0, 0}}};
  const Frame target{};
  REQUIRE_THROWS_AS(place(empty, target, {.sizing = FitWidth{2}}),
                    std::invalid_argument);
  REQUIRE_THROWS_AS(place(Rect{}, target, {.sizing = UniformScale{-1}}),
                    std::invalid_argument);
  const auto nan = std::numeric_limits<double>::quiet_NaN();
  REQUIRE_THROWS_AS(place(Rect{}, target, {.offset = math::Vec2{{nan, 0}}}),
                    std::invalid_argument);
}

TEST_CASE("Transforms preserve unchecked matrix entries", "[smodel][spatial]") {
  const auto nan = std::numeric_limits<double>::quiet_NaN();
  const auto infinity = std::numeric_limits<double>::infinity();
  const auto translation = Transform::translation(nan, 0, 0);
  const auto scale = Transform::uniform_scale(infinity);
  REQUIRE(std::isnan(translation[0, 3]));
  REQUIRE(std::isinf(scale[0, 0]));
  REQUIRE_NOTHROW(Transform{} * translation);
  REQUIRE_NOTHROW(translation * Transform{});
}

TEST_CASE("Projective points divide by w and retain homogeneous coordinates",
          "[smodel][spatial]") {
  Transform projection;
  projection[3, 2] = 0.5;
  STATIC_REQUIRE(std::is_assignable_v<decltype(projection[3, 2]), double>);
  const auto point = projection.point(math::Vec3{{2, 4, 2}});
  REQUIRE(point[0] == 1);
  REQUIRE(point[1] == 2);
  REQUIRE(point[2] == 1);
  const auto negative_w = projection.point(math::Vec3{{2, 4, -4}});
  REQUIRE(negative_w[0] == -2);
  REQUIRE(negative_w[1] == -4);
  REQUIRE(negative_w[2] == 4);

  const auto at_infinity =
      projection.homogeneous(math::Vec<double, 4>{{2, 0, -2, 1}});
  REQUIRE(at_infinity[0] == 2);
  REQUIRE(at_infinity[2] == -2);
  REQUIRE(at_infinity[3] == 0);
  const auto divided = projection.point(math::Vec3{{2, 0, -2}});
  REQUIRE(std::isinf(divided[0]));
  REQUIRE(std::isnan(divided[1]));

  const auto translated = Transform::translation(1, -2, 3);
  const math::Vec3 input{{2, 4, 2}};
  const auto composed = (projection * translated).point(input);
  const auto sequential = projection.point(translated.point(input));
  auto scaled_matrix = projection.matrix();
  for (std::size_t row = 0; row < 4; ++row)
    for (std::size_t column = 0; column < 4; ++column)
      scaled_matrix[row, column] *= -3;
  const auto rescaled = Transform{scaled_matrix}.point(input);
  for (std::size_t axis = 0; axis < 3; ++axis) {
    REQUIRE(composed[axis] == Catch::Approx(sequential[axis]));
    REQUIRE(rescaled[axis] == Catch::Approx(point[axis]));
  }
}

TEST_CASE("Projective directions are tangents at their supplied point",
          "[smodel][spatial]") {
  Transform projection;
  projection[3, 2] = 0.5;
  const math::Vec3 at{{2, 4, 2}}, vector{{0, 0, 1}};
  const auto tangent = projection.direction(vector, at);
  REQUIRE(tangent[0] == -0.25);
  REQUIRE(tangent[1] == -0.5);
  REQUIRE(tangent[2] == 0.25);
  REQUIRE(projection.direction(vector)[2] == 1);

  constexpr double step = 1e-5;
  const auto forward = projection.point(at + vector * step);
  const auto backward = projection.point(at - vector * step);
  for (std::size_t axis = 0; axis < 3; ++axis)
    REQUIRE(tangent[axis] ==
            Catch::Approx((forward[axis] - backward[axis]) / (2 * step))
                .margin(1e-9));

  const auto affine =
      Transform::translation(4, 5, 6) * Transform::uniform_scale(3);
  const auto affine_tangent = affine.direction(vector, at);
  for (std::size_t axis = 0; axis < 3; ++axis)
    REQUIRE(affine_tangent[axis] == affine.direction(vector)[axis]);
}

TEST_CASE("FitInside needs content with area; a fit along a line's length works",
          "[smodel][layout]") {
  const Rect horizontal{math::Vec2{}, math::Vec2{{100, 0}}};
  const Rect vertical{math::Vec2{}, math::Vec2{{0, 100}}};
  const Rect point{math::Vec2{}, math::Vec2{{0, 0}}};
  const Frame target{{math::Vec2{}, math::Vec2{{8, 6}}}, {}};
  for (const auto &content : {horizontal, vertical, point})
    REQUIRE_THROWS_AS(place(content, target, {.sizing = FitInside{}}), std::invalid_argument);
  REQUIRE(place(horizontal, target, {.sizing = FitWidth{8}}).transform[0, 0] == 0.08);
  REQUIRE(place(vertical, target, {.sizing = FitHeight{6}}).transform[1, 1] == 0.06);
  const Rect mirrored{math::Vec2{}, math::Vec2{{-100, 50}}};
  REQUIRE_THROWS_AS(place(mirrored, target, {.sizing = FitWidth{-8}}), std::invalid_argument);
}
