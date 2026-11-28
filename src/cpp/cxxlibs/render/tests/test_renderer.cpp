#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

import math;
import render;
import smodel;

namespace {
using smodel::SceneColor;
using smodel::Transform;

struct RenderOnlyObject
    : smodel::CapSet<RenderOnlyObject, smodel::RenderDescription> {
  smodel::RenderDescription description;

  explicit RenderOnlyObject(smodel::RenderDescription desc)
      : description(std::move(desc)) {}

  smodel::RenderDescription capability(std::type_identity<smodel::RenderDescription>) const { return description; }
};

auto surface(smodel::SurfaceGeometry geometry, smodel::Material material) {
  return std::make_shared<smodel::Surface>(
      std::move(geometry), std::vector<smodel::Material>{std::move(material)});
}

auto camera_above(double x = 0, double y = 0, double z = 4) {
  smodel::Camera3D camera;
  camera.frame.transform = Transform::translation(x, y, z);
  camera.projection = smodel::OrthographicProjection{};
  return camera;
}

auto center_pixel(render::PreparedScene &scene, const smodel::Camera3D &camera) {
  render::RenderTarget target{1, 1};
  render::render_frame(scene, camera, target, render::stratified_pattern(1));
  return std::as_const(target)[0, 0];
}
} // namespace

TEST_CASE(
    "Preparing native spheres captures placement and retains animation inputs",
    "[render][sdf]") {
  math::Param<double> radius{0.25}, x{0.55};
  auto sphere = surface(smodel::SphereDesc{radius},
                        smodel::Emission{SceneColor{2, 0, 0}});
  auto parent = std::make_shared<smodel::Group>();
  parent->translate(x, 0, 0);
  sphere->set_parent(parent);
  smodel::Scene scene{{parent, sphere}};
  const auto description = sphere->get_capability<smodel::RenderDescription>();
  REQUIRE(std::holds_alternative<smodel::SphereDesc>(
      std::get<smodel::SurfaceDesc>(*description).geometry));
  auto prepared = render::prepare(scene);
  const auto camera = camera_above();
  REQUIRE(center_pixel(prepared, camera)[3] == 0);
  radius = 0.85;
  REQUIRE(center_pixel(prepared, camera)[0] == 2);
  x = 2;
  REQUIRE(center_pixel(prepared, camera)[3] == 0);
  sphere->set_parent(nullptr);
  REQUIRE(center_pixel(prepared, camera)[3] == 0);
  prepared = render::prepare(scene);
  REQUIRE(center_pixel(prepared, camera)[3] == 1);
}

TEST_CASE(
    "A shadow ray stops at the point light and obeys inverse-square falloff",
    "[render][lighting]") {
  const auto floor = surface(smodel::RectangleDesc{},
                             smodel::Diffuse{SceneColor{1, 0.5f, 0.25f}});
  const float intensity = float(8 * std::numbers::pi * std::sqrt(2.0));
  auto light = std::make_shared<smodel::PointLight>(
      smodel::PointLightDesc{SceneColor{intensity, intensity, intensity}});
  math::Param<double> position{2};
  light->translate(position, 0, position);
  const auto blocker = surface(smodel::SphereDesc{0.25}, smodel::Diffuse{});
  math::Param<double> blocker_position{3};
  blocker->translate(blocker_position, 0, blocker_position);
  auto scene = render::prepare(smodel::Scene{{blocker, floor, light}});
  const auto camera = camera_above();
  const auto lit = center_pixel(scene, camera);
  REQUIRE(lit[0] == Catch::Approx(1));
  REQUIRE(lit[1] == Catch::Approx(0.5));
  REQUIRE(lit[2] == Catch::Approx(0.25));
  blocker_position = 1;
  const auto shadow = center_pixel(scene, camera);
  REQUIRE(shadow[0] == 0);
  REQUIRE(shadow[3] == 1);
  blocker_position = 8;
  position = 4;
  REQUIRE(center_pixel(scene, camera)[0] == Catch::Approx(0.25));
}

TEST_CASE("A distant camera does not make a plane shadow itself",
          "[render][lighting]") {
  auto plane =
      surface(smodel::RectangleDesc{}, smodel::Diffuse{SceneColor{1, 1, 1}});
  plane->translate(0, 0, 0.3);
  auto light = std::make_shared<smodel::PointLight>();
  light->translate(0, 0, 1.3);
  auto scene = render::prepare(smodel::Scene{{plane, light}});
  for (double camera_height : {3., 999.})
    REQUIRE(center_pixel(scene, camera_above(0, 0, camera_height))[0] ==
            Catch::Approx(1 / std::numbers::pi));
}

TEST_CASE("Translating a scene far from the origin preserves its shadow",
          "[render][lighting]") {
  for (const auto [x, z] :
       {std::pair{0., 0.}, std::pair{1e15, 0.}, std::pair{0., 1e15}}) {
    CAPTURE(x, z);
    const auto floor = surface(smodel::RectangleDesc{}, smodel::Diffuse{});
    floor->translate(x, 0, z);
    auto light = std::make_shared<smodel::PointLight>();
    light->translate(x + 2, 0, z + 2);
    const auto camera = camera_above(x, 0, z + 4);
    auto lit = render::prepare(smodel::Scene{{floor, light}});
    REQUIRE(center_pixel(lit, camera)[0] > 0);

    const auto blocker = surface(smodel::SphereDesc{0.25}, smodel::Diffuse{});
    blocker->translate(x + 1, 0, z + 1);
    auto shadowed = render::prepare(smodel::Scene{{floor, blocker, light}});
    const auto pixel = center_pixel(shadowed, camera);
    REQUIRE(pixel[3] == 1);
    REQUIRE(pixel[0] == 0);
  }
}

TEST_CASE("A rotated rectangle retains its local detail far from the origin",
          "[render][placement]") {
  const double center = 0.5 / std::sqrt(2.);
  const auto patch =
      surface(smodel::RectangleDesc{{math::Vec2{{center, -center}},
                                     math::Vec2{{0.04, 0.04}}}},
              smodel::Emission{});
  for (const double offset : {0., 1e15}) {
    CAPTURE(offset);
    patch->set_transform(Transform::translation(offset, offset, 0) *
                         Transform::rotation_z(std::numbers::pi / 4));
    auto scene = render::prepare(smodel::Scene{{patch}});
    REQUIRE(center_pixel(scene, camera_above(offset + 0.5, offset))[3] == 1);
    REQUIRE(center_pixel(scene, camera_above(offset, offset))[3] == 0);
  }
}

TEST_CASE("Render-only children follow the nearest animated transform",
          "[render][parenting]") {
  auto parent = std::make_shared<smodel::Group>();
  math::Param<double> x{2};
  parent->translate(x, 0, 0);
  auto light = std::make_shared<RenderOnlyObject>(smodel::PointLightDesc{});
  light->set_parent(parent);
  // Off the light's position, so the plane cannot block the floor below the light.
  auto plane = std::make_shared<RenderOnlyObject>(smodel::SurfaceDesc{
      smodel::RectangleDesc{{math::Vec2{{0, 2}}, math::Vec2{{2, 2}}}}, {smodel::Emission{}}});
  plane->set_parent(light);
  auto floor = surface(smodel::RectangleDesc{{{}, math::Vec2{{20, 2}}}},
                       smodel::Diffuse{SceneColor{1, 1, 1}});
  floor->translate(0, 0, -1);

  auto scene = render::prepare(smodel::Scene{{plane, light, floor}});
  for (double position : {2., 4.}) {
    x = position;
    REQUIRE(center_pixel(scene, camera_above(position, 2))[3] == 1);
    REQUIRE(center_pixel(scene, camera_above(0, 2))[3] == 0);
    // The floor point one unit straight below the light receives intensity / pi.
    REQUIRE(center_pixel(scene, camera_above(position))[0] ==
            Catch::Approx(1 / std::numbers::pi));
  }
}

TEST_CASE("Scaled and rotated SDF hits use the incoming ray parameter",
          "[render][sdf]") {
  math::Param<double> stretch{2};
  auto sphere =
      surface(smodel::SphereDesc{}, smodel::Emission{SceneColor{1, 0, 0}});
  sphere->rotate_y(std::numbers::pi / 2).scale(stretch, 1, 0.5);
  const auto plane =
      surface(smodel::RectangleDesc{}, smodel::Emission{SceneColor{0, 0, 1}});
  plane->translate(0, 0, 1);
  auto scene = render::prepare(smodel::Scene{{plane, sphere}});
  auto camera = camera_above(0, 0, 6);
  REQUIRE(center_pixel(scene, camera)[0] == 1);
  camera.projection = smodel::PerspectiveProjection{0.6, 0.1, 3.95};
  REQUIRE(center_pixel(scene, camera)[3] == 0);
  camera.projection = smodel::PerspectiveProjection{0.6, 3.95, 4.05};
  REQUIRE(center_pixel(scene, camera)[0] == 1);
  stretch = 0.5;
  camera.projection = smodel::PerspectiveProjection{};
  REQUIRE(center_pixel(scene, camera)[2] == 1);
}

TEST_CASE("Diffuse shading transforms the SDF normal under nonuniform scale",
          "[render][lighting]") {
  const auto sphere =
      surface(smodel::SphereDesc{}, smodel::Diffuse{SceneColor{1, 1, 1}});
  sphere->scale(2, 1, 1);
  auto light = std::make_shared<smodel::PointLight>(
      smodel::PointLightDesc{SceneColor{float(4 * std::numbers::pi), 0, 0}});
  light->translate(3.2, 0, 0.8);
  auto scene = render::prepare(smodel::Scene{{sphere, light}});
  // The hit has local normal (0.6, 0, 0.8). In world space the x component
  // halves.
  REQUIRE(center_pixel(scene, camera_above(1.2))[0] ==
          Catch::Approx(0.3 / std::hypot(0.3, 0.8)).margin(0.001));
}

TEST_CASE("Field coordinate Params select material slots at the final hit",
          "[render][sdf]") {
  auto field =
      smodel::make_sdf([](const auto &x, const auto &y, const auto &z) {
        return 0.7 * (math::sqrt(x * x + y * y + z * z) - 1.0);
      });
  field.material_slot = math::apply(
      [](double x) -> std::size_t { return x < 0 ? 0 : 1; }, field.x);
  const auto object = surface(field, smodel::Emission{SceneColor{3, 0, 0}});
  object->description.materials.push_back(
      smodel::Emission{SceneColor{0, 2, 0}});
  auto scene = render::prepare(smodel::Scene{{object}});
  REQUIRE(center_pixel(scene, camera_above(-0.5))[0] == 3);
  REQUIRE(center_pixel(scene, camera_above(0.5))[1] == 2);
  REQUIRE(center_pixel(scene, camera_above(1.5))[3] == 0);
  auto out_of_range = std::get<smodel::SdfRenderDesc>(object->description.geometry);
  out_of_range.material_slot = std::size_t{7};
  object->description.geometry = out_of_range;
  scene = render::prepare(smodel::Scene{{object}});
  REQUIRE_THROWS_WITH(center_pixel(scene, camera_above()),
                      "Material slot 7 is out of range for a surface with 2 slots");
}

TEST_CASE("A ray inside an SDF finds its exit", "[render][sdf]") {
  auto sphere =
      surface(smodel::SphereDesc{}, smodel::Emission{SceneColor{1, 1, 1}});
  auto scene = render::prepare(smodel::Scene{{sphere}});
  auto camera = camera_above(0, 0, 0);
  camera.projection = smodel::OrthographicProjection{0.01, 0.5};
  REQUIRE(center_pixel(scene, camera)[3] == 0);
  camera.projection = smodel::OrthographicProjection{0.01, 1.1};
  REQUIRE(center_pixel(scene, camera)[3] == 1);
}

TEST_CASE("March settings bound the steps a ray takes through a field", "[render][sdf]") {
  // The ray starts at the near clip, 2.99 above the unit sphere: one full step lands on it,
  // while half steps need about 15 more to come within the hit tolerance.
  auto sphere = surface(smodel::SphereDesc{}, smodel::Emission{SceneColor{1, 1, 1}});
  auto scene = render::prepare(smodel::Scene{{sphere}});
  const auto coverage = [&](const smodel::MarchSettings &march) {
    render::RenderTarget target{1, 1};
    render::render_frame(scene, camera_above(), target, render::stratified_pattern(1), march);
    return std::as_const(target)[0, 0][3];
  };
  REQUIRE(coverage({}) == 1);
  REQUIRE(coverage({.max_steps = 2}) == 1);
  REQUIRE(coverage({.max_steps = 1}) == 0);
  REQUIRE(coverage({.max_steps = 8, .step_fraction = 0.5}) == 0);
  REQUIRE(coverage({.max_steps = 32, .step_fraction = 0.5}) == 1);
  // Half steps sample |f| = 2.99, 1.495, 0.7475: a tolerance of 1 accepts the third.
  REQUIRE(coverage({.hit_tolerance = 1, .max_steps = 3, .step_fraction = 0.5}) == 1);
  REQUIRE(coverage({.max_steps = 3, .step_fraction = 0.5}) == 0);

  constexpr double inf = std::numeric_limits<double>::infinity();
  for (const smodel::MarchSettings invalid :
       {smodel::MarchSettings{.hit_tolerance = 0}, smodel::MarchSettings{.hit_tolerance = inf},
        smodel::MarchSettings{.max_steps = 0}, smodel::MarchSettings{.step_fraction = 0},
        smodel::MarchSettings{.step_fraction = 1.5}})
    REQUIRE_THROWS_AS(coverage(invalid), std::invalid_argument);
}

TEST_CASE("A field hit in front of a plane wins in either scene order",
          "[render][sdf]") {
  auto crossing = smodel::make_sdf(
      [](const auto &, const auto &, const auto &z) { return z; });
  auto field = surface(crossing, smodel::Emission{SceneColor{1, 0, 0}});
  auto behind =
      surface(smodel::RectangleDesc{}, smodel::Emission{SceneColor{0, 0, 1}});
  behind->translate(0, 0, -0.2);
  auto camera = camera_above(0, 0, 1);
  for (const auto &objects :
       {smodel::Scene{{behind, field}}, smodel::Scene{{field, behind}}}) {
    auto scene = render::prepare(objects);
    REQUIRE(center_pixel(scene, camera)[0] == 1);
  }
}

TEST_CASE("Zero-radius spheres leave other surfaces visible", "[render][sdf]") {
  smodel::Scene scene;
  math::Param<double> radius{0};
  scene.add_sphere(radius);
  auto prepared = render::prepare(scene);
  const auto camera = scene.camera.evaluate();
  REQUIRE(center_pixel(prepared, camera)[3] == 0);
  radius = -1e-8;
  REQUIRE(center_pixel(prepared, camera)[3] == 0);
  radius = 0.1;
  REQUIRE(center_pixel(prepared, camera)[3] == 1);

  scene.add_circle()->translate(0, 1, 0);
  radius = 0;
  prepared = render::prepare(scene);
  REQUIRE(center_pixel(prepared, camera)[0] > 0);
}

TEST_CASE("A field that is zero with no gradient cannot be shaded", "[render][sdf]") {
  // f = 0 everywhere meets the distance contract trivially, so every ray hits at its near clip.
  auto field = smodel::make_sdf([](auto, auto, auto) { return 0.; });
  auto scene = render::prepare(smodel::Scene{{surface(field, smodel::Emission{})}});
  REQUIRE_THROWS_WITH(center_pixel(scene, camera_above()), "SDF has no gradient at its hit");
}

TEST_CASE("Animated radii hide a disk or sphere at or below zero and reject nonfinite values",
          "[render][scene]") {
  math::Param<double> radius{-1e-9};
  smodel::Scene disk;
  disk.add_circle(radius);
  smodel::Scene sphere;
  sphere.add_sphere(radius);
  const auto camera = disk.camera.evaluate();
  for (auto *scene : {&disk, &sphere}) {
    auto prepared = render::prepare(*scene);
    radius = -1e-9;
    REQUIRE(center_pixel(prepared, camera)[3] == 0);
    radius = 0.5;
    REQUIRE(center_pixel(prepared, camera)[3] == 1);
    radius = std::numeric_limits<double>::quiet_NaN();
    REQUIRE_THROWS_AS(center_pixel(prepared, camera), std::invalid_argument);
    radius = std::numeric_limits<double>::infinity();
    REQUIRE_THROWS_AS(center_pixel(prepared, camera), std::invalid_argument);
  }
  // Group items share their object's presence; an empty item must not hide its siblings.
  auto sphere_item = [](double r) {
    return smodel::PlacedSurfaceDesc{{}, Transform{}, {smodel::SphereDesc{r}, {smodel::Emission{}}}};
  };
  auto group = std::make_shared<RenderOnlyObject>(
      std::vector<smodel::PlacedSurfaceDesc>{sphere_item(0), sphere_item(1)});
  auto prepared = render::prepare(smodel::Scene{{group}});
  REQUIRE(center_pixel(prepared, camera)[3] == 1);

  auto inverted = surface(smodel::RectangleDesc{{math::Vec2{}, math::Vec2{{-1, 1}}}}, smodel::Emission{});
  REQUIRE_THROWS_AS(render::prepare(smodel::Scene{{inverted}}), std::invalid_argument);
}

TEST_CASE("A drawing flattened along its normal keeps its picture", "[render][scene]") {
  smodel::Scene scene;
  scene.add_circle()->scale(1, 0, 1);
  auto disk = render::prepare(scene);
  REQUIRE(center_pixel(disk, scene.camera.evaluate())[3] == 1);

  math::Param<double> width{1}, depth{1};
  auto floor = surface(smodel::RectangleDesc{}, smodel::Diffuse{SceneColor{1, 1, 1}});
  floor->scale(width, 1, depth);
  auto light = std::make_shared<smodel::PointLight>();
  light->translate(0, 0, 2);
  auto prepared = render::prepare(smodel::Scene{{floor, light}});
  const auto camera = camera_above();
  const auto lit = center_pixel(prepared, camera)[0];
  REQUIRE(lit > 0);
  depth = 0;
  REQUIRE(center_pixel(prepared, camera)[0] == Catch::Approx(lit));
  width = 0;
  REQUIRE(center_pixel(prepared, camera)[3] == 0);
}

TEST_CASE("Escaping rays can march to an infinite far clip", "[render][sdf]") {
  auto scene = render::prepare(smodel::Scene{{surface(smodel::SphereDesc{}, smodel::Emission{})}});
  auto camera = camera_above(2);
  camera.projection = smodel::OrthographicProjection{
      0, std::numeric_limits<double>::infinity()};
  REQUIRE(center_pixel(scene, camera)[3] == 0);
}

TEST_CASE("A nonfinite SDF sample is an error", "[render][sdf]") {
  const auto infinity = std::numeric_limits<double>::infinity();
  for (const double invalid : {infinity, -infinity, std::numeric_limits<double>::quiet_NaN()}) {
    CAPTURE(invalid);
    // Finite at the camera, so the error comes after stepping away.
    auto field = smodel::make_sdf([&](auto, auto, auto z) {
      return math::apply([=](double height) { return height < 1 ? invalid : 5 - height; }, z);
    });
    auto scene = render::prepare(smodel::Scene{{surface(field, smodel::Emission{})}});
    // An infinite far clip once excused +inf on a receding ray; it no longer does.
    auto camera = camera_above();
    camera.projection = smodel::OrthographicProjection{0, infinity};
    REQUIRE_THROWS_WITH(center_pixel(scene, camera), "SDF returned a nonfinite distance");
  }
}

TEST_CASE("Camera rows run down and orthographic pixels stay square",
          "[render][camera]") {
  const auto strip = surface(
      smodel::RectangleDesc{{math::Vec2{{0, 0.6}}, math::Vec2{{1.9, 0.75}}}},
      smodel::Emission{});
  auto scene = render::prepare(smodel::Scene{{strip}});
  render::RenderTarget target{5, 3};
  render::render_frame(scene, camera_above(), target, render::stratified_pattern(1));
  REQUIRE(target[0, 2][3] == 1);
  REQUIRE(target[1, 2][3] == 0);
  REQUIRE(target[2, 2][3] == 0);
  REQUIRE(target[0, 0][3] == 0);
}

TEST_CASE("Pixel sampling preserves HDR radiance and silhouette coverage",
          "[render][sampling]") {
  const auto left_half = surface(
      smodel::RectangleDesc{{math::Vec2{{-0.5, 0}}, math::Vec2{{1, 2}}}},
      smodel::Emission{SceneColor{4, 2, 1}});
  const auto camera = camera_above();
  auto scene = render::prepare(smodel::Scene{{left_half}});
  render::RenderTarget pixel{1, 1};
  render::render_frame(scene, camera, pixel, render::stratified_pattern(4));
  REQUIRE(pixel[0, 0][0] == 2);
  REQUIRE(pixel[0, 0][1] == 1);
  REQUIRE(pixel[0, 0][2] == 0.5);
  REQUIRE(pixel[0, 0][3] == 0.5);
  REQUIRE(center_pixel(scene, camera)[3] == 1);

  const auto background =
      surface(smodel::RectangleDesc{}, smodel::Emission{SceneColor{0, 0, 3}});
  background->translate(0, 0, -1);
  scene = render::prepare(smodel::Scene{{left_half, background}});
  render::render_frame(scene, camera, pixel, render::stratified_pattern(4));
  REQUIRE(pixel[0, 0][0] == 2);
  REQUIRE(pixel[0, 0][2] == 2);
  REQUIRE(pixel[0, 0][3] == 1);
}

TEST_CASE("The default render target is 1080p", "[render][camera]") {
  const auto target = render::make_render_target();
  REQUIRE(target.width() == 1920);
  REQUIRE(target.height() == 1080);
}

TEST_CASE("The layer tolerance never widens the camera clip interval",
          "[render][camera][layers]") {
  const auto outside =
      surface(smodel::RectangleDesc{}, smodel::Emission{SceneColor{1, 0, 0}});
  const auto inside =
      surface(smodel::RectangleDesc{}, smodel::Emission{SceneColor{0, 1, 0}});
  auto camera = camera_above(0, 0, 1);
  constexpr double gap = std::numeric_limits<double>::epsilon();
  SECTION("near clip includes its endpoint") {
    camera.projection = smodel::OrthographicProjection{1, 2};
    outside->translate(0, 0, gap);
  }
  SECTION("far clip excludes its endpoint") {
    camera.projection = smodel::OrthographicProjection{0, 1};
    inside->translate(0, 0, gap);
  }
  auto prepared = render::prepare(smodel::Scene{{outside, inside}});
  REQUIRE(center_pixel(prepared, camera)[1] == 1);
}

TEST_CASE("Distinct planes near a distant camera still sort by depth", "[render][layers]") {
  const auto back = surface(smodel::RectangleDesc{}, smodel::Emission{SceneColor{1, 0, 0}});
  const auto front = surface(smodel::RectangleDesc{}, smodel::Emission{SceneColor{0, 1, 0}});
  back->translate(0, 0, 1e15);
  front->translate(0, 0, std::nextafter(1e15, 2e15));
  auto scene = render::prepare(smodel::Scene{{back, front}});
  REQUIRE(center_pixel(scene, camera_above(0, 0, 1e15 + 1))[1] == 1);
}

TEST_CASE("Planes crossing at a shallow angle keep their own depths", "[render][layers]") {
  const smodel::RectangleDesc wide{{{}, math::Vec2{{4e15, 2}}}};
  const auto level = surface(wide, smodel::Emission{SceneColor{1, 0, 0}});
  const auto tilted = surface(wide, smodel::Emission{SceneColor{0, 1, 0}});
  tilted->rotate_y(1e-15);
  auto scene = render::prepare(smodel::Scene{{level, tilted}});
  REQUIRE(center_pixel(scene, camera_above(5e14))[0] == 1);
  REQUIRE(center_pixel(scene, camera_above(-5e14))[1] == 1);
}

TEST_CASE("HDR samples narrow to the framebuffer after averaging",
          "[render][sampling]") {
  const float brightest = std::numeric_limits<float>::max();
  const auto floor =
      surface(smodel::RectangleDesc{{math::Vec2{{-0.0005, 0}},
                                     math::Vec2{{0.001, 0.002}}}},
              smodel::Diffuse{SceneColor{1, 0, 0}});
  auto light = std::make_shared<smodel::PointLight>(
      smodel::PointLightDesc{SceneColor{brightest, 0, 0}});
  light->translate(0, 0, std::sqrt(2 / (3 * std::numbers::pi)));
  auto scene = render::prepare(smodel::Scene{{floor, light}});
  auto camera = camera_above();
  camera.frame.rect.size = math::Vec2{{0.002, 0.002}};
  render::RenderTarget target{1, 1};
  render::render_frame(scene, camera, target, render::stratified_pattern(4));
  // Half the pixel sees a surface with radiance 1.5 times float's maximum.
  REQUIRE(target[0, 0][3] == 0.5f);
  REQUIRE(target[0, 0][0] / brightest == Catch::Approx(0.75).margin(1e-5));
}

TEST_CASE("A stratified pattern puts one sample in each strip and each cell",
          "[render][sampling]") {
  for (std::size_t n = 1; n <= 5; ++n) {
    CAPTURE(n);
    const auto pattern = render::stratified_pattern(n);
    REQUIRE(pattern.period == 2);
    REQUIRE(pattern.cells.size() == 4);
    for (const auto &cell : pattern.cells) {
      REQUIRE(cell.size() == n * n);
      std::vector<int> x_strips(n * n), y_strips(n * n), grid(n * n);
      for (const auto &offset : cell) {
        for (const double coordinate : {offset[0], offset[1]}) {
          REQUIRE(coordinate >= 0);
          REQUIRE(coordinate < 1);
        }
        ++x_strips[std::size_t(offset[0] * double(n * n))];
        ++y_strips[std::size_t(offset[1] * double(n * n))];
        ++grid[std::size_t(offset[1] * double(n)) * n + std::size_t(offset[0] * double(n))];
      }
      for (const auto &counts : {x_strips, y_strips, grid})
        REQUIRE(std::ranges::all_of(counts, [](int count) { return count == 1; }));
    }
    // Adjacent pixels mirror x and diagonal neighbours repeat the grid.
    for (std::size_t i = 0; i < n * n; ++i) {
      const auto &base = pattern.cells[0][i], &mirrored = pattern.cells[1][i];
      REQUIRE(mirrored[0] == 1 - base[0]);
      REQUIRE(mirrored[1] == base[1]);
      for (std::size_t axis = 0; axis < 2; ++axis) {
        REQUIRE(pattern.cells[2][i][axis] == mirrored[axis]);
        REQUIRE(pattern.cells[3][i][axis] == base[axis]);
      }
    }
  }
  const auto centre = render::stratified_pattern(1).at(0, 0).at(0);
  REQUIRE(centre[0] == 0.5);
  REQUIRE(centre[1] == 0.5);
}

TEST_CASE("A pixel pattern is data: each pixel averages the cell its position selects",
          "[render][sampling]") {
  // Rectangles over the left half of each pixel column in a 2-by-2 frame.
  const auto left = [](double x) {
    return surface(smodel::RectangleDesc{{math::Vec2{{x, 0}}, math::Vec2{{0.5, 2}}}},
                   smodel::Emission{});
  };
  auto scene = render::prepare(smodel::Scene{{left(-0.75), left(0.25)}});
  render::RenderTarget target{2, 2};
  const math::Vec2 in{{0.25, 0.5}}, out{{0.75, 0.5}};
  render::render_frame(scene, camera_above(), target, {2, {{in}, {out}, {out}, {in}}});
  REQUIRE(target[0, 0][3] == 1);
  REQUIRE(target[0, 1][3] == 0);
  REQUIRE(target[1, 0][3] == 0);
  REQUIRE(target[1, 1][3] == 1);
  render::render_frame(scene, camera_above(), target, {1, {{in, out}}});
  for (std::size_t row = 0; row < 2; ++row)
    for (std::size_t col = 0; col < 2; ++col)
      REQUIRE(target[row, col][3] == 0.5);

  for (const render::PixelPattern &invalid :
       {render::PixelPattern{0, {}}, render::PixelPattern{2, {{in}}}, render::PixelPattern{1, {{}}}})
    REQUIRE_THROWS_AS(render::render_frame(scene, camera_above(), target, invalid),
                      std::invalid_argument);
}

TEST_CASE("Both projections map the pattern's strips and cells onto the frame",
          "[render][sampling]") {
  // The pattern itself is checked as data above; two samples per axis are enough here.
  constexpr std::size_t side = 2, sample_count = side * side;
  render::RenderTarget pixel{1, 1};
  auto camera = camera_above();
  for (bool perspective : {false, true}) {
    // At z=0 both projections see a 2-by-2 square centered at the origin.
    if (perspective)
      camera.projection = smodel::PerspectiveProjection{2 * std::atan(0.25)};
    const auto coverage = [&](double x, double y, double width, double height) {
      const auto rectangle =
          surface(smodel::RectangleDesc{{math::Vec2{{x, y}}, math::Vec2{{width, height}}}},
                  smodel::Emission{});
      auto scene = render::prepare(smodel::Scene{{rectangle}});
      render::render_frame(scene, camera, pixel, render::stratified_pattern(side));
      return pixel[0, 0][3];
    };
    const auto one_ray = Catch::Approx(1.0 / double(sample_count));
    const double strip_width = 2.0 / double(sample_count);
    for (std::size_t strip = 0; strip < sample_count; ++strip) {
      const double center = -1 + (double(strip) + 0.5) * strip_width;
      REQUIRE(coverage(center, 0, strip_width, 2) == one_ray);
      REQUIRE(coverage(0, center, 2, strip_width) == one_ray);
    }
    const double cell_width = 2.0 / double(side);
    for (std::size_t row = 0; row < side; ++row)
      for (std::size_t col = 0; col < side; ++col)
        REQUIRE(coverage(-1 + (double(col) + 0.5) * cell_width,
                         -1 + (double(row) + 0.5) * cell_width, cell_width,
                         cell_width) == one_ray);
  }
}

TEST_CASE("Returning to an animation pose reproduces the same edge pixels",
          "[render][sampling]") {
  auto sphere =
      surface(smodel::SphereDesc{0.8}, smodel::Emission{SceneColor{3, 1, 2}});
  math::Param<double> x{-0.3};
  sphere->translate(x, 0.4, 0);
  auto scene = render::prepare(smodel::Scene{{sphere}});
  auto camera = camera_above();
  render::RenderTarget first{4, 3}, frame{4, 3};
  render::render_frame(scene, camera, first, render::stratified_pattern(4));
  REQUIRE(first[1, 1][3] > 0);
  x = 5;
  render::render_frame(scene, camera, frame, render::stratified_pattern(4));
  REQUIRE(frame[1, 1][3] == 0);
  x = -0.3;
  render::render_frame(scene, camera, frame, render::stratified_pattern(4));
  bool partial_coverage = false;
  for (std::size_t row = 0; row < frame.height(); ++row) {
    for (std::size_t col = 0; col < frame.width(); ++col) {
      const auto pixel = std::as_const(frame)[row, col];
      partial_coverage |= pixel[3] > 0 && pixel[3] < 1;
      for (std::size_t channel = 0; channel < 4; ++channel)
        REQUIRE(pixel[channel] == first[row, col][channel]);
    }
  }
  REQUIRE(partial_coverage);
}

TEST_CASE("The CPU renderer reports invalid geometry and sampling settings",
          "[render][sdf]") {
  auto floor = surface(smodel::RectangleDesc{}, smodel::Diffuse{});
  // A placement that cannot be inverted has nothing to draw, even when its scale is not exactly zero.
  floor->scale(1, std::numeric_limits<double>::denorm_min(), 1);
  auto scene = render::prepare(smodel::Scene{{floor}});
  REQUIRE(center_pixel(scene, camera_above())[3] == 0);
  Transform projective;
  projective[3, 2] = 0.1;
  floor->set_transform(projective);
  scene = render::prepare(smodel::Scene{{floor}});
  REQUIRE_THROWS_AS(center_pixel(scene, camera_above()), std::invalid_argument);
  REQUIRE_THROWS_AS(render::stratified_pattern(0), std::invalid_argument);
  for (const auto &collapse : {Transform::scale(0., 0., 0.), Transform::scale(1., 0., 1.), Transform::scale(1., 1., 0.)}) {
    auto camera = camera_above();
    camera.frame.transform = camera.frame.transform * collapse;
    REQUIRE_THROWS_WITH(center_pixel(scene, camera), "Camera placement has a collapsed axis");
  }

  floor->set_transform(Transform{});
  floor->description.materials = {smodel::Diffuse{SceneColor{1, 1, 1, 0.5f}}};
  scene = render::prepare(smodel::Scene{{floor}});
  REQUIRE_THROWS_AS(center_pixel(scene, camera_above()), std::invalid_argument);
}

TEST_CASE("A surface can grow from zero scale", "[render][scene][animator]") {
  math::Param scale{0.0};
  smodel::Scene scene;
  auto object = scene.add_sphere();
  SECTION("uniform scale") { object->scale(scale); }
  SECTION("one collapsed axis") { object->scale(1, scale, 1); }
  SECTION("two collapsed axes") { object->scale(scale, 1, scale); }
  SECTION("collapsed axis in a rotated basis") {
    object->rotate_x(0.37).rotate_z(1.2).scale(1, scale, 1).rotate_y(0.41).rotate_z(0.78);
  }
  auto prepared = render::prepare(scene);
  REQUIRE(center_pixel(prepared, scene.camera.evaluate())[3] == 0);
  scale = 0.5;
  REQUIRE(center_pixel(prepared, scene.camera.evaluate())[3] == 1);
}
