#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <vector>

import gfx;
import math;
import smodel;

using namespace std::chrono_literals;

TEST_CASE("Scenes share objects without changing their parent or identity",
          "[smodel][scene]") {
  smodel::Scene first, second;
  auto parent = first.add<smodel::Group>();
  auto circle = first.add_circle(0.25);
  circle->set_parent(parent);
  REQUIRE(second.add(circle) == circle);
  REQUIRE(second.add(circle) == circle);
  REQUIRE(second.members.size() == 1);
  REQUIRE(second.members[0].object == first.members[1].object);
  REQUIRE(circle->parent() == parent);
  second.add(smodel::Obj<smodel::Group>{});
  REQUIRE(second.members.size() == 2);
  REQUIRE_THROWS_AS(second.add(std::shared_ptr<smodel::Circle>{}),
                    std::invalid_argument);
  REQUIRE_THROWS_AS(second.add(std::shared_ptr<smodel::Circle>{}, true),
                    std::invalid_argument);
  REQUIRE(second.members.size() == 2);
}

TEST_CASE("A member is present whenever any of its additions is", "[smodel][scene]") {
  math::Param<double> t{0};
  smodel::Scene scene;
  auto circle = std::make_shared<smodel::Circle>();
  REQUIRE(scene.add(circle, t < 1.0) == circle);
  scene.add(circle, 2.0 < t);
  REQUIRE(scene.members.size() == 1);
  const auto present_at = [&](double time) {
    t = time;
    return scene.members[0].present.evaluate();
  };
  REQUIRE(present_at(0.5));
  REQUIRE_FALSE(present_at(1.5));
  REQUIRE(present_at(3));
  scene.add(circle);
  REQUIRE(present_at(1.5));
  scene.add(circle, t < 0.0);
  REQUIRE(present_at(1.5));
}

TEST_CASE("A typed Typst source Param keeps its node and fits its content by default",
          "[smodel][typst]") {
  smodel::Scene scene;
  math::Param<gfx::TypstSource> typed{gfx::typst("Hello").dpi(144)};
  auto title = scene.add_typst(typed);
  REQUIRE(title->source.get_node() == typed.get_node());
  const auto fitted = title->source.evaluate().layout_content();
  REQUIRE(fitted);
  REQUIRE(fitted->metrics().width_in() > 0);
  REQUIRE(fitted->metrics().width_in() < 2);
  REQUIRE_FALSE(fitted->svg().empty());
}

TEST_CASE("Writable position edits the origin in parent axes and preserves the "
          "linear map",
          "[smodel][position]") {
  smodel::Scene scene;
  auto parent = scene.add<smodel::Group>();
  parent->translate(4, 0, 0);
  auto circle = scene.add_circle();
  circle->set_parent(parent);
  auto initial = smodel::Transform::translation(1e16, -2, 5) *
                 smodel::Transform::rotation_z(0.3);
  initial[1, 2] = 0.7;
  circle->set_transform(initial);
  const auto old = circle->local_transform();
  math::Param<double> time{0};
  circle->position[0] = 1.0;
  circle->position[2] = math::sin(time);
  const auto saved_z = math::Expr<double>{circle->position[2]};
  const auto local = circle->local_transform();
  const auto world = circle->world_transform();
  time = std::numbers::pi / 2;
  const auto value = local.evaluate();
  REQUIRE(value[0, 3] == 1);
  REQUIRE(value[1, 3] == -2);
  REQUIRE(value[2, 3] == Catch::Approx(1));
  REQUIRE(world.evaluate()[0, 3] == 5);
  REQUIRE(old.evaluate()[0, 3] == 1e16);
  for (std::size_t row = 0; row < 3; ++row)
    for (std::size_t col = 0; col < 3; ++col)
      REQUIRE(value[row, col] == initial[row, col]);

  math::Param<math::Vec3> xyz{math::Vec3{{-5, 2, 4}}};
  circle->position = xyz;
  circle->position[1] = circle->position[0];
  xyz = math::Vec3{{8, 0, -4}};
  REQUIRE(circle->position[1].evaluate() == 8);
  REQUIRE(circle->position[2].evaluate() == -4);
  REQUIRE(saved_z.evaluate() == Catch::Approx(1));
  REQUIRE_THROWS_AS(circle->position[3], std::out_of_range);

  circle->position[2] = math::apply(
      [](double) -> double { throw std::runtime_error("replaced coordinate"); },
      time);
  const auto discarded = circle->local_transform();
  circle->position[2] = 3.0;
  REQUIRE(circle->local_transform().evaluate()[2, 3] == 3);
  REQUIRE_THROWS_AS(discarded.evaluate(), std::runtime_error);
}

TEST_CASE("Replacing a translation drops the old coordinate from the local transform", "[smodel][position]") {
  smodel::Circle circle;
  math::Param<double> t{0};
  circle.translate(t, 2, 1.0 / t);
  const auto before = circle.local_transform();
  circle.position[2] = 3.0;
  const auto after = circle.local_transform();
  REQUIRE(std::isinf(before.evaluate()[2, 3]));
  REQUIRE(after.evaluate()[2, 3] == 3);
  REQUIRE(after.evaluate()[2, 2] == 1);
  t = 2;
  REQUIRE(before.evaluate()[2, 3] == 0.5);
  REQUIRE(after.evaluate()[0, 3] == 2);

  int calls = 0;
  circle.translate(0, 0,
                   math::apply(
                       [&](double) -> double {
                         ++calls;
                         throw std::runtime_error("old height");
                       },
                       t));
  circle.rotate_z(0.25).scale(2);
  circle.position[2] = 5.0;
  REQUIRE(circle.local_transform().evaluate()[2, 3] == 5);
  REQUIRE(calls == 0);
}

TEST_CASE("Position edits retain the other components of a supplied vector or matrix", "[smodel][position]") {
  smodel::Circle circle;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  math::Param<math::Vec3> xyz{math::Vec3{{nan, 2, 4}}};
  circle.position = xyz;
  circle.position[0] = 3.;
  REQUIRE(circle.local_transform().evaluate()[1, 3] == 2);
  REQUIRE(circle.local_transform().evaluate()[2, 3] == 4);

  math::Param<smodel::Transform> input{smodel::Transform::translation(nan, 2., 4.)};
  circle.set_transform(input);
  circle.position[0] = 3.;
  int calls = 0;
  auto dz = math::apply(
      [&](double value) {
        ++calls;
        return value;
      },
      math::Expr<double>{6.});
  circle.translate(0, 0, dz).rotate_z(0.);
  circle.position[2] = 5.;
  auto local = circle.local_transform();
  auto value = local.evaluate();
  REQUIRE(calls == 0);
  REQUIRE(value[0, 3] == 3.);
  REQUIRE(value[1, 3] == 2.);
  REQUIRE(value[2, 3] == 5.);
  REQUIRE(value[2, 2] == 1.);

  smodel::Transform projective;
  projective[3, 0] = 0.5;
  projective[3, 3] = 2.;
  input = projective;
  value = local.evaluate();
  REQUIRE(calls == 1);
  REQUIRE(value[2, 0] == 3.); // The same displacement now affects the basis.
  REQUIRE(value[0, 3] == 6.);
  REQUIRE(value[2, 3] == 10.);
  REQUIRE(value[3, 3] == 2.);

  projective[3, 3] = 0.;
  projective[1, 3] = 7.;
  input = projective;
  REQUIRE(local.evaluate()[1, 3] == 7.);

  projective[3, 3] = 2.;
  projective[3, 1] = -0.25;
  circle.set_transform(projective).rotate_y(0.3).scale(2, 3, 4).translate(5, -2, 4);
  const auto expected = smodel::Transform::translation(5, -2, 4) * projective *
                        smodel::Transform::rotation_y(0.3) * smodel::Transform::scale(2, 3, 4);
  const auto actual = circle.local_transform().evaluate();
  for (std::size_t row = 0; row < 4; ++row)
    for (std::size_t column = 0; column < 4; ++column)
      REQUIRE(actual[row, column] == Catch::Approx(expected[row, column]).margin(1e-12));
}

TEST_CASE("Animator samples the half-open interval and restores the external "
          "time parameter",
          "[smodel][animator]") {
  math::Param<double> clock{13}, source{4};
  smodel::Animator animation{clock};
  REQUIRE(animation.t.get_node() == clock.get_node());
  animation.start = 250ms;
  animation.duration = 1250ms;
  std::vector<double> times;
  REQUIRE(animation.for_each_frame(2, [&](std::size_t i) {
    REQUIRE(i == times.size());
    times.push_back(clock.get());
    animation.seek(2);
  }) == 3);
  REQUIRE(times == std::vector<double>{0.25, 0.75, 1.25});
  REQUIRE(clock.get() == 13);
  animation.seek(-1);
  REQUIRE(clock.get() == -1);
  clock.track(source + 1);
  REQUIRE_THROWS_AS(animation.for_each_frame(2,
                                             [&](std::size_t) {
                                               REQUIRE(clock.get() == 0.25);
                                               throw std::runtime_error(
                                                   "writer failed");
                                             }),
                    std::runtime_error);
  source = 7;
  REQUIRE(clock.get() == 8);
  clock.untrack();
  REQUIRE(clock.get() == -1);
  animation.duration = 0s;
  REQUIRE(animation.for_each_frame(
              24, [](auto) { FAIL("zero-length animation"); }) == 0);
  REQUIRE_THROWS_AS(animation.for_each_frame(0, [](auto) {}),
                    std::invalid_argument);
  REQUIRE_THROWS_AS(animation.seek(std::numeric_limits<double>::infinity()),
                    std::invalid_argument);
}
