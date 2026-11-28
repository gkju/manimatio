#include <algorithm>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <type_traits>
#include <variant>

import math;
import smodel;

using namespace smodel;

TEST_CASE("Spatial defaults", "[smodel][spatial]") {
  Transform transform;

  for (std::size_t row = 0; row < 4; ++row) {
    for (std::size_t column = 0; column < 4; ++column) {
      const auto expected = row == column ? 1.0 : 0.0;
      REQUIRE(transform[row, column] == expected);
    }
  }

  transform[1, 2] = 3.0;
  REQUIRE(transform[1, 2] == 3.0);
}

TEST_CASE("Camera defaults", "[smodel][camera]") {
  Camera2D camera_2d;
  REQUIRE(camera_2d.forward[0] == 0.0);
  REQUIRE(camera_2d.forward[1] == 0.0);
  REQUIRE(camera_2d.forward[2] == -1.0);
  REQUIRE(camera_2d.frame.rect.size[0] == 2.0);
  REQUIRE(camera_2d.frame.rect.size[1] == 2.0);

  Camera3D camera_3d;
  REQUIRE(camera_3d.forward[2] == -1.0);
  REQUIRE(std::holds_alternative<PerspectiveProjection>(camera_3d.projection));

  const auto &perspective =
      std::get<PerspectiveProjection>(camera_3d.projection);
  REQUIRE(perspective.vertical_fov == Catch::Approx(std::numbers::pi / 4.0));
  REQUIRE(perspective.near_clip == Catch::Approx(0.01));
  REQUIRE(perspective.far_clip == Catch::Approx(1000.0));

  camera_3d.projection = OrthographicProjection{};
  REQUIRE(std::holds_alternative<OrthographicProjection>(camera_3d.projection));
}

TEST_CASE("Scene object identity and primitives", "[smodel][objects]") {
  STATIC_REQUIRE(std::is_abstract_v<SObj>);
  STATIC_REQUIRE_FALSE(std::is_copy_constructible_v<Circle>);
  STATIC_REQUIRE_FALSE(std::is_move_constructible_v<Group>);

  auto circle = std::make_shared<Circle>();
  auto group = std::make_shared<Group>();
  auto typst = std::make_shared<TypstObj>();

  const auto circle_id = circle->get_id().as_bytes();
  const auto group_id = group->get_id().as_bytes();
  const auto typst_id = typst->get_id().as_bytes();
  REQUIRE_FALSE(std::equal(circle_id.begin(), circle_id.end(),
                           group_id.begin(), group_id.end()));
  REQUIRE_FALSE(std::equal(circle_id.begin(), circle_id.end(), typst_id.begin(),
                           typst_id.end()));
  REQUIRE(circle->radius.evaluate() == 1.0);
  REQUIRE_FALSE(group->get_capability<RenderDescription>());

  Scene scene;
  scene.members.push_back(circle);
  scene.members.push_back(group);
  scene.members.push_back(typst);

  REQUIRE(scene.members.size() == 3);
  REQUIRE(std::dynamic_pointer_cast<Circle>(scene.members[0].object) == circle);
  REQUIRE(std::dynamic_pointer_cast<Group>(scene.members[1].object) == group);
  REQUIRE(std::dynamic_pointer_cast<TypstObj>(scene.members[2].object) == typst);
  REQUIRE(scene.members[2].present.evaluate());
  REQUIRE_THROWS_AS(scene.members.push_back(std::shared_ptr<Circle>{}), std::invalid_argument);
}

TEST_CASE("Render descriptor expression", "[smodel][render]") {
  STATIC_REQUIRE_FALSE(std::is_constructible_v<SdfRenderDesc, math::Expr<double>>);
  math::Param<double> distance{2.0};
  auto sdf = make_sdf([&](auto x, auto, auto) { return x + distance; });
  REQUIRE(sdf.expr.evaluate() == 2.0);
  sdf.x.set(3.0);
  distance = -1.0;
  REQUIRE(sdf.expr.evaluate() == 2.0);

  math::Param<double> x, y, z;
  const SdfRenderDesc bound{x + z, x, y, z};
  z.set(4.0);
  REQUIRE(bound.expr.evaluate() == 4.0);

  // A sphere lowers to the exact distance length(p) - radius.
  auto sphere = to_sdf(SphereDesc{0.25});
  sphere.x.set(3);
  sphere.y.set(0);
  sphere.z.set(4);
  REQUIRE(sphere.expr.evaluate() == 5 - 0.25);
}
