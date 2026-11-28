#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <cmath>
#include <limits>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <stduuid/uuid.h>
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

auto surface(smodel::render_desc_t geometry, smodel::Material material) {
  return std::make_shared<smodel::Surface>(
      std::move(geometry), std::vector<smodel::Material>{std::move(material)});
}

auto camera_above(double x = 0, double y = 0, double z = 4) {
  smodel::Camera3D camera;
  camera.frame.transform = Transform::translation(x, y, z);
  camera.projection = smodel::OrthographicProjection{};
  return camera;
}

auto center_pixel(render::PreparedScene &scene, const smodel::Camera3D &camera,
                  const render::MarchSettings &settings = {}) {
  render::RenderTarget target{1, 1};
  render::render_frame(scene, camera, target, settings, 1);
  return std::as_const(target)[0, 0];
}
} // namespace

TEST_CASE(
    "Preparing native spheres captures placement and retains animation inputs",
    "[render][sdf]") {
  math::Param<double> radius{0.25}, x{0.55};
  auto sphere = surface(smodel::SphereDesc{radius},
                        smodel::Emission{SceneColor{2, 0, 0}});
  auto parent = std::make_shared<smodel::Square>();
  parent->translate(x, 0, 0);
  sphere->set_parent(parent);
  smodel::Scene scene{{parent, sphere}};
  const auto description = sphere->get_capability<smodel::RenderDescription>();
  REQUIRE(std::holds_alternative<smodel::SphereDesc>(
      std::get<smodel::SurfaceDesc>(*description).geometry));
  auto prepared = render::prepare(scene);
  REQUIRE(prepared.surfaces.size() == 1);
  REQUIRE(prepared.surfaces[0].id == sphere->get_id());
  const auto &field =
      std::get<smodel::SdfRenderDesc>(prepared.surfaces[0].geometry);
  REQUIRE(field.kind == smodel::SDFKind::Exact);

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
  auto parent = std::make_shared<smodel::Square>();
  math::Param<double> x{2};
  parent->translate(x, 0, 0);
  auto light = std::make_shared<RenderOnlyObject>(smodel::PointLightDesc{});
  light->set_parent(parent);
  auto plane = std::make_shared<RenderOnlyObject>(
      smodel::SurfaceDesc{smodel::RectangleDesc{}, {smodel::Emission{}}});
  plane->set_parent(light);

  auto scene = render::prepare(smodel::Scene{{plane, light}});
  for (double position : {2., 4.}) {
    x = position;
    REQUIRE(scene.lights.at(0).world_from_local.evaluate()[0, 3] == position);
    REQUIRE(center_pixel(scene, camera_above(position))[3] == 1);
    REQUIRE(center_pixel(scene, camera_above())[3] == 0);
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
  REQUIRE(field.kind == smodel::SDFKind::Estimate);
  field.material_slot = math::apply(
      [](double x) -> std::size_t { return x < 0 ? 0 : 1; }, field.x);
  const auto object = surface(field, smodel::Emission{SceneColor{3, 0, 0}});
  object->description.materials.push_back(
      smodel::Emission{SceneColor{0, 2, 0}});
  auto scene = render::prepare(smodel::Scene{{object}});
  REQUIRE(center_pixel(scene, camera_above(-0.5))[0] == 3);
  REQUIRE(center_pixel(scene, camera_above(0.5))[1] == 2);
  REQUIRE(center_pixel(scene, camera_above(1.5))[3] == 0);
  auto &prepared_field = std::get<smodel::SdfRenderDesc>(scene.surfaces[0].geometry);
  prepared_field.material_slot = std::size_t{7};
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

TEST_CASE("Distance estimates refine crossings inside the closest-hit interval",
          "[render][sdf]") {
  auto crossing = smodel::make_sdf(
      [](const auto &, const auto &, const auto &z) { return 2.0 * z; });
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

  // A tiny positive field value alone is insufficient evidence of a surface.
  auto plateau = smodel::make_sdf([](const auto &...) { return 1e-8; });
  auto scene =
      render::prepare(smodel::Scene{{surface(plateau, smodel::Emission{})}});
  REQUIRE(center_pixel(scene, camera)[3] == 0);
}

TEST_CASE("A ray at the center of a tiny sphere marches to its surface",
          "[render][sdf]") {
  auto sphere =
      surface(smodel::SphereDesc{5e-5}, smodel::Emission{SceneColor{2, 0, 0}});
  auto camera = camera_above(0, 0, 0);
  camera.projection = smodel::OrthographicProjection{0, 1};
  auto scene = render::prepare(smodel::Scene{{sphere}});
  REQUIRE(center_pixel(scene, camera)[0] == 2);

  auto plane =
      surface(smodel::RectangleDesc{}, smodel::Emission{SceneColor{0, 0, 3}});
  plane->translate(0, 0, -2.5e-5);
  scene = render::prepare(smodel::Scene{{sphere, plane}});
  REQUIRE(center_pixel(scene, camera)[2] == 3);
}

TEST_CASE("Empty fields and zero-radius spheres leave other surfaces visible", "[render][sdf]") {
  smodel::Scene scene;
  math::Param<double> radius{0};
  scene.AddSphere(radius);
  auto field = smodel::make_sdf([](auto, auto, auto) { return 0.; });
  scene.add(surface(field, smodel::Emission{}));
  auto prepared = render::prepare(scene);
  const auto camera = scene.resolved_camera();
  REQUIRE(center_pixel(prepared, camera)[3] == 0);
  radius = -1e-8;
  REQUIRE(center_pixel(prepared, camera)[3] == 0);
  radius = 0.1;
  REQUIRE(center_pixel(prepared, camera)[3] == 1);

  scene.AddCircle()->translate(0, 1, 0);
  radius = 0;
  prepared = render::prepare(scene);
  REQUIRE(center_pixel(prepared, camera)[0] > 0);
}

TEST_CASE("Animated radii hide a disk or sphere at or below zero and reject nonfinite values",
          "[render][scene]") {
  math::Param<double> radius{-1e-9};
  smodel::Scene disk;
  disk.AddCircle(radius);
  smodel::Scene sphere;
  sphere.AddSphere(radius);
  const auto camera = disk.resolved_camera();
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
  render::PreparedScene hand_built;
  hand_built.surfaces.push_back({{}, Transform{}, smodel::DiskDesc{radius}, {smodel::Emission{}}, {}});
  radius = -1;
  REQUIRE(center_pixel(hand_built, camera)[3] == 0);
  radius = std::numeric_limits<double>::quiet_NaN();
  REQUIRE_THROWS_AS(center_pixel(hand_built, camera), std::invalid_argument);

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
  scene.AddCircle()->scale(1, 0, 1);
  auto disk = render::prepare(scene);
  REQUIRE(center_pixel(disk, scene.resolved_camera())[3] == 1);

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
  smodel::render_desc_t geometry = smodel::SphereDesc{};
  SECTION("exact distance") {}
  SECTION("polynomial estimate") {
    geometry = smodel::make_sdf(
        [](auto x, auto y, auto z) { return x * x + y * y + z * z - 1; });
  }
  auto scene = render::prepare(smodel::Scene{{surface(geometry, smodel::Emission{})}});
  auto camera = camera_above(2);
  camera.projection = smodel::OrthographicProjection{
      0, std::numeric_limits<double>::infinity()};
  REQUIRE(center_pixel(scene, camera, {.max_steps = 1024})[3] == 0);
}

TEST_CASE("Invalid SDF samples still report an error", "[render][sdf]") {
  const auto infinity = std::numeric_limits<double>::infinity();
  auto camera = camera_above();
  camera.projection = smodel::OrthographicProjection{0, infinity};
  double invalid = infinity;
  double invalid_below = 1;
  SECTION("nonfinite on the first sample") { invalid_below = infinity; }
  SECTION("NaN after stepping away") {
    invalid = std::numeric_limits<double>::quiet_NaN();
  }
  SECTION("negative infinity after stepping away") { invalid = -infinity; }
  SECTION("positive infinity inside a finite clip") {
    camera.projection = smodel::OrthographicProjection{0, 100};
  }
  auto field = smodel::make_sdf([&](auto, auto, auto z) {
    return math::apply(
        [=](double height) { return height < invalid_below ? invalid : 5 - height; },
        z);
  });
  auto scene = render::prepare(smodel::Scene{{surface(field, smodel::Emission{})}});
  REQUIRE_THROWS_WITH(center_pixel(scene, camera), "SDF returned a nonfinite distance");
}

TEST_CASE("Camera rows run down and orthographic pixels stay square",
          "[render][camera]") {
  const auto strip = surface(
      smodel::RectangleDesc{{math::Vec2{{0, 0.6}}, math::Vec2{{1.9, 0.75}}}},
      smodel::Emission{});
  auto scene = render::prepare(smodel::Scene{{strip}});
  render::RenderTarget target{5, 3};
  render::render_frame(scene, camera_above(), target, {}, 1);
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
  render::render_frame(scene, camera, pixel);
  REQUIRE(pixel[0, 0][0] == 2);
  REQUIRE(pixel[0, 0][1] == 1);
  REQUIRE(pixel[0, 0][2] == 0.5);
  REQUIRE(pixel[0, 0][3] == 0.5);
  REQUIRE(center_pixel(scene, camera)[3] == 1);

  const auto background =
      surface(smodel::RectangleDesc{}, smodel::Emission{SceneColor{0, 0, 3}});
  background->translate(0, 0, -1);
  scene = render::prepare(smodel::Scene{{left_half, background}});
  render::render_frame(scene, camera, pixel);
  REQUIRE(pixel[0, 0][0] == 2);
  REQUIRE(pixel[0, 0][2] == 2);
  REQUIRE(pixel[0, 0][3] == 1);
}

TEST_CASE("The default render target is 1080p", "[render][camera]") {
  const auto target = render::make_render_target();
  REQUIRE(target.width() == 1920);
  REQUIRE(target.height() == 1080);
}

TEST_CASE("Coplanar depth tolerance preserves the camera clip interval",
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
  render::render_frame(scene, camera, target);
  // Half the pixel sees a surface with radiance 1.5 times float's maximum.
  REQUIRE(target[0, 0][3] == 0.5f);
  REQUIRE(target[0, 0][0] / brightest == Catch::Approx(0.75).margin(1e-5));
}

TEST_CASE("One camera ray lands in each subpixel strip and each square cell",
          "[render][sampling]") {
  render::RenderTarget pixel{1, 1};
  auto camera = camera_above();
  for (bool perspective : {false, true}) {
    // At z=0 both projections see a 2-by-2 square centered at the origin.
    if (perspective)
      camera.projection = smodel::PerspectiveProjection{2 * std::atan(0.25)};
    for (std::size_t side : {2, 3, 4, 5}) {
      const auto coverage = [&](double x, double y, double width,
                                double height) {
        const auto rectangle =
            surface(smodel::RectangleDesc{{math::Vec2{{x, y}},
                                           math::Vec2{{width, height}}}},
                    smodel::Emission{});
        auto scene = render::prepare(smodel::Scene{{rectangle}});
        render::render_frame(scene, camera, pixel, {}, side);
        return pixel[0, 0][3];
      };
      const auto sample_count = side * side;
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
  render::render_frame(scene, camera, first);
  REQUIRE(first[1, 1][3] > 0);
  x = 5;
  render::render_frame(scene, camera, frame);
  REQUIRE(frame[1, 1][3] == 0);
  x = -0.3;
  render::render_frame(scene, camera, frame);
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
  floor->scale(1, std::numeric_limits<double>::denorm_min(), 1);
  auto scene = render::prepare(smodel::Scene{{floor}});
  REQUIRE_THROWS_AS(center_pixel(scene, camera_above()), std::domain_error);
  Transform projective;
  projective[3, 2] = 0.1;
  floor->set_transform(projective);
  scene = render::prepare(smodel::Scene{{floor}});
  REQUIRE_THROWS_AS(center_pixel(scene, camera_above()), std::invalid_argument);
  render::RenderTarget target{1, 1};
  auto empty_scene = render::prepare(smodel::Scene{});
  REQUIRE_THROWS_AS(
      render::render_frame(empty_scene, camera_above(), target, {}, 0),
      std::invalid_argument);
  REQUIRE_THROWS_AS(
      render::render_frame(scene, camera_above(), target, {.hit_epsilon = 0}),
      std::invalid_argument);

  floor->set_transform(Transform{});
  floor->description.materials = {smodel::Diffuse{SceneColor{1, 1, 1, 0.5f}}};
  scene = render::prepare(smodel::Scene{{floor}});
  REQUIRE_THROWS_AS(center_pixel(scene, camera_above()), std::invalid_argument);
}

TEST_CASE("A surface can grow from zero scale", "[render][scene][animator]") {
  math::Param scale{0.0};
  smodel::Scene scene;
  auto object = scene.AddSphere();
  SECTION("uniform scale") { object->scale(scale); }
  SECTION("one collapsed axis") { object->scale(1, scale, 1); }
  SECTION("two collapsed axes") { object->scale(scale, 1, scale); }
  SECTION("collapsed axis in a rotated basis") {
    object->rotate_x(0.37).rotate_z(1.2).scale(1, scale, 1).rotate_y(0.41).rotate_z(0.78);
  }
  auto prepared = render::prepare(scene);
  REQUIRE(center_pixel(prepared, scene.resolved_camera())[3] == 0);
  scale = 0.5;
  REQUIRE(center_pixel(prepared, scene.resolved_camera())[3] == 1);
}
