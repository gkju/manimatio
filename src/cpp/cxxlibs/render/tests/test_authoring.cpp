#include <OpenImageIO/imageio.h>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

import gfx;
import math;
import render;
import smodel;

namespace {
auto page_with_quadrant(const std::string &fill) {
  return std::string{"#set page(width: 2in, height: 2in, margin: 0pt)\n"} +
         "#rect(width: 1in, height: 1in, fill: rgb(\"" + fill +
         "\"), stroke: none)";
}

struct OutputDirectory {
  const std::filesystem::path path =
      std::filesystem::temp_directory_path() /
      ("manimatio-authoring-" +
       std::to_string(
           std::chrono::steady_clock::now().time_since_epoch().count()));
  OutputDirectory() { REQUIRE(std::filesystem::create_directory(path)); }
  ~OutputDirectory() {
    std::error_code ignored;
    std::filesystem::remove_all(path, ignored);
  }
};

std::vector<float> read_frame(const std::filesystem::path &file, int width,
                              int height) {
  auto image = OIIO::ImageInput::open(file.string());
  REQUIRE(image);
  const auto &spec = image->spec();
  REQUIRE(spec.width == width);
  REQUIRE(spec.height == height);
  REQUIRE(spec.nchannels == 4);
  if (std::string_view{image->format_name()} == "openexr") {
    REQUIRE(spec.format == OIIO::TypeDesc::FLOAT);
    REQUIRE(spec.get_string_attribute("colorInteropID") == "lin_ap1_scene");
  }
  std::vector<float> pixels(width * height * 4);
  REQUIRE(image->read_image(0, 0, 0, 4, OIIO::TypeDesc::FLOAT, pixels.data()));
  return pixels;
}

auto render_image(render::PreparedScene &prepared,
                  const smodel::Camera3D &camera, std::size_t width,
                  std::size_t height) {
  render::RenderTarget target{width, height};
  render::render_frame(prepared, camera, target, render::stratified_pattern(1));
  return std::move(target).freeze();
}
} // namespace

TEST_CASE("Prepared markers follow their final expressions and overlays belong to their scene", "[render][embedding]") {
  smodel::Animator anim;
  smodel::Scene scene, always_visible;
  smodel::EmbeddedVector vec{1};
  smodel::EmbeddingSet groups{vec};
  scene.add<smodel::EmbeddingVisualiser>(groups);
  auto guide = always_visible.AddCircle(1.0);
  auto seq = anim.subsequence();
  seq.anim(vec.morph([](double) { return math::Vec3{{2, 0, 0}}; }));
  scene.add(seq.overlay(guide));
  auto prepared = render::prepare(scene);
  REQUIRE(prepared.surfaces.size() == 2);
  REQUIRE(prepared.surfaces[0].id == vec.element_id(0));
  auto camera = scene.resolved_camera();
  for (double time : {2., 0.5, -1., 1.}) {
    anim.seek(time);
    REQUIRE(prepared.surfaces[0].world_from_local.evaluate()[0, 3] == (time < 0 ? 0 : time < 1 ? 2 * time : 2));
    REQUIRE(render_image(prepared, camera, 1, 1)[0, 0][3] == (time < 1 ? 1 : 0));
  }
  auto other = render::prepare(always_visible);
  REQUIRE(render_image(other, camera, 1, 1)[0, 0][3] == 1);
}

TEST_CASE("Overlay intervals combine and hidden geometry and lights are skipped", "[render][embedding]") {
  smodel::Animator anim;
  smodel::Scene scene;
  auto seq = anim.subsequence();
  auto wait = [](const auto &) {};
  const auto first = seq.anim(wait);
  seq.anim(wait);
  const auto third = seq.anim(wait);
  auto radius = math::apply([](double t) {
    if (t < 0 || (1 <= t && t < 2) || t >= 3) throw std::domain_error("hidden geometry");
    return 1.;
  }, anim.t);
  auto circle = std::make_shared<smodel::Circle>(radius);
  auto light = std::make_shared<smodel::PointLight>();
  light->description.intensity = math::apply([](double) -> smodel::SceneColor {
    throw std::domain_error("visible light");
  }, anim.t);
  scene.add(seq.overlay(circle, first));
  scene.add(seq.overlay(circle, third));
  scene.add(seq.overlay(light, third));
  auto prepared = render::prepare(scene);
  REQUIRE(prepared.surfaces.size() == 1);
  for (double t : {-1., 0., 1., 3.}) {
    anim.seek(t);
    REQUIRE(render_image(prepared, scene.resolved_camera(), 1, 1)[0, 0][3] == (t == 0 ? 1 : 0));
  }
  anim.seek(2.);
  REQUIRE_THROWS_WITH(render_image(prepared, scene.resolved_camera(), 1, 1), "visible light");
}

TEST_CASE("The default light depends on authored lights, not on their presence", "[render][lighting]") {
  smodel::Animator anim;
  smodel::Scene scene;
  scene.AddCircle();
  const auto camera = scene.resolved_camera();
  auto default_lit = render::prepare(scene);
  REQUIRE(default_lit.lights.size() == 1);
  REQUIRE(render_image(default_lit, camera, 1, 1)[0, 0][0] > 0);

  auto seq = anim.subsequence();
  const auto clip = seq.anim([](const auto &) {});
  auto light = std::make_shared<smodel::PointLight>();
  light->translate(0, -2, 0);
  scene.add(seq.overlay(light, clip));
  auto prepared = render::prepare(scene);
  REQUIRE(prepared.lights.size() == 1);
  for (double t : {-1., 0.5, 1.}) {
    anim.seek(t);
    const auto pixel = render_image(prepared, camera, 1, 1)[0, 0];
    REQUIRE(pixel[3] == 1);
    REQUIRE((pixel[0] > 0) == (t == 0.5));
  }

  render::PreparedScene hand_built;
  hand_built.surfaces = std::move(default_lit.surfaces);
  REQUIRE(render_image(hand_built, camera, 1, 1)[0, 0][0] == 0);
}

TEST_CASE("Rendering uses the replacement for a nonfinite translation", "[render][position]") {
  smodel::Scene scene;
  auto circle = scene.AddCircle();
  math::Param<double> t{0};
  circle->translate(0, 0, 1.0 / t);
  circle->position[2] = 0.;
  auto prepared = render::prepare(scene);
  render::RenderTarget pixel{1, 1};
  render::render_frame(prepared, scene.resolved_camera(), pixel, render::stratified_pattern(1));
  REQUIRE(pixel[0, 0][3] == 1);
}

TEST_CASE("Typst keeps its vector source and composites the animated page in "
          "scene space",
          "[render][typst][scene]") {
  smodel::Scene scene;
  math::Param<std::string> text{page_with_quadrant("#ffffff80")};
  auto label = scene.AddTypst(text);
  auto description = label->get_capability<smodel::RenderDescription>();
  const auto &native = std::get<smodel::TypstDesc>(
      std::get<smodel::SurfaceDesc>(*description).geometry);
  REQUIRE(native.source.evaluate().code() == text.get());
  REQUIRE(native.source.evaluate().layout_content()->metrics().width_in() ==
          Catch::Approx(2));
  smodel::Scene second;
  second.add(label);
  auto background = scene.AddCircle(2);
  background->position[1] = 1.0;
  background->material = smodel::Emission{smodel::SceneColor{0, 0, 1}};
  auto camera = scene.resolved_camera();
  camera.frame.rect.size = math::Vec2{{2, 2}};
  render::RenderTarget target{2, 2};
  const auto &pixels = std::as_const(target);
  auto label_only = render::prepare(second);
  auto layered = render::prepare(scene);
  const auto draw = [&](auto &prepared) {
    render::render_frame(prepared, camera, target, render::stratified_pattern(1));
  };
  draw(label_only);
  const double half = 128. / 255;
  REQUIRE(pixels[0, 0][3] == Catch::Approx(half));
  REQUIRE(pixels[0, 0][0] == Catch::Approx(half).margin(0.001));
  REQUIRE(pixels[1, 0][3] == 0);
  REQUIRE(pixels[0, 1][3] == 0);
  draw(layered);
  REQUIRE(pixels[0, 0][0] == Catch::Approx(half).margin(0.001));
  REQUIRE(pixels[0, 0][2] == Catch::Approx(1).margin(0.001));
  REQUIRE(pixels[0, 0][3] == 1);
  REQUIRE(pixels[0, 1][2] == 1);
  REQUIRE(pixels[0, 1][0] == 0);

  // Labels and drawings lie on the same plane at their default placement.
  background->position[1] = 0.0;
  auto coplanar = render::prepare(scene);
  draw(coplanar);
  REQUIRE(pixels[0, 0][0] == Catch::Approx(half).margin(0.001));
  REQUIRE(pixels[0, 0][2] == Catch::Approx(1).margin(0.001));
  REQUIRE(pixels[0, 0][3] == 1);

  text = "#let =";
  REQUIRE_THROWS_AS(draw(layered), std::runtime_error);
  text = page_with_quadrant("#000000");
  draw(layered);
  REQUIRE(pixels[0, 0][0] == 0);
  REQUIRE(pixels[0, 0][2] == 0);
  REQUIRE(pixels[0, 0][3] == 1);
  draw(label_only);
  REQUIRE(pixels[0, 1][3] == 0);

  math::Param<gfx::TypstSource> typed{gfx::typst("Hello").dpi(144)};
  auto title = second.AddTypst(typed);
  REQUIRE(title->source.get_node() == typed.get_node());
  const auto fitted = title->source.evaluate().layout_content();
  REQUIRE(fitted);
  REQUIRE(fitted->metrics().width_in() > 0);
  REQUIRE(fitted->metrics().width_in() < 2);
  REQUIRE_FALSE(fitted->svg().empty());
}

TEST_CASE("Scene renders a still and an EXR sequence using the camera at each "
          "sampled time",
          "[render][scene][animator]") {
  using namespace std::chrono_literals;
  OutputDirectory output;
  smodel::Animator animator;
  animator.duration = 1s;
  smodel::Scene scene;
  auto circle = scene.AddCircle(0.8);
  circle->position[2] = math::sin(animator.t);
  scene.camera = math::apply(
      [](double t) -> std::optional<smodel::Camera3D> {
        if (t == 0)
          return std::nullopt;
        auto camera = smodel::default_camera();
        camera.frame.rect.center[0] = 30;
        return camera;
      },
      animator.t);
  const smodel::RenderOptions settings{
      .width = 5, .height = 5, .samples_per_axis = 1, .fps = 2};
  animator.seek(7);
  REQUIRE(scene.renderFrames(animator, output.path / "sequence", settings) ==
          2);
  REQUIRE(animator.t.evaluate() == 7);
  constexpr int center = (2 * 5 + 2) * 4;
  auto pixels = read_frame(output.path / "sequence/frame-000000.exr", 5, 5);
  REQUIRE(pixels[center] > 0);
  REQUIRE(pixels[center + 3] == 1);
  pixels = read_frame(output.path / "sequence/frame-000001.exr", 5, 5);
  REQUIRE(pixels[center + 3] == 0);
  REQUIRE_FALSE(
      std::filesystem::exists(output.path / "sequence/frame-000002.exr"));

  animator.seek(0);
  scene.use_default_light = false;
  scene.renderFrame(output.path / "dark.EXR", settings);
  pixels = read_frame(output.path / "dark.EXR", 5, 5);
  REQUIRE(pixels[center] == 0);
  REQUIRE(pixels[center + 3] == 1);
  scene.renderFrame(output.path / "preview.PnG", settings);
  REQUIRE(read_frame(output.path / "preview.PnG", 5, 5)[3] == 1);
  animator.seek(7);
  REQUIRE_THROWS(scene.renderFrames(animator, output.path / "dark.EXR", settings));
  REQUIRE(animator.t.evaluate() == 7);
}

TEST_CASE("Invalid output paths fail before tracing the affected frame",
          "[render][scene][animator]") {
  using namespace std::chrono_literals;
  OutputDirectory output;
  smodel::Animator animator;
  animator.duration = 2s;
  animator.seek(7);
  smodel::Scene scene;
  int camera_evaluations = 0;
  scene.camera = math::apply(
      [&](double) -> std::optional<smodel::Camera3D> {
        ++camera_evaluations;
        return std::nullopt;
      },
      animator.t);
  const smodel::RenderOptions settings{
      .width = 1, .height = 1, .samples_per_axis = 1, .fps = 1};
  REQUIRE_THROWS_AS(scene.renderFrame(output.path / "poster.jpg", settings),
                    std::invalid_argument);
  REQUIRE(camera_evaluations == 0);
  REQUIRE(std::filesystem::create_directory(output.path / "frame-000001.exr"));
  REQUIRE_THROWS_AS(scene.renderFrames(animator, output.path, settings),
                    std::invalid_argument);
  REQUIRE(camera_evaluations == 1);
  REQUIRE(std::filesystem::is_regular_file(output.path / "frame-000000.exr"));
  REQUIRE(animator.t.evaluate() == 7);
}

TEST_CASE("Fitted coplanar pages composite in scene order", "[render][typst][layers]") {
  smodel::Scene scene;
  const auto page =
      "#set page(width: 1in, height: 1in, margin: 0pt)\n"
      "#rect(width: 1in, height: 1in, fill: rgb(\"#ffffff80\"), stroke: none)";
  auto first = scene.AddTypst(page);
  first->layout.sizing = smodel::FitHeight{0.3};
  first->layout.offset = math::Vec2{{0.025, -0.015}};
  first->material = smodel::Emission{smodel::SceneColor{1, 0, 0}};
  auto second = scene.AddTypst(page);
  second->layout.sizing = smodel::FitHeight{0.7};
  second->material = smodel::Emission{smodel::SceneColor{0, 1, 0}};
  auto disk = scene.AddCircle(3);
  disk->material = smodel::Emission{smodel::SceneColor{0, 0, 1}};
  auto camera = scene.resolved_camera();
  camera.frame.rect.size = math::Vec2{{1, 1}};
  smodel::Transform placement;
  double label_x = 0;
  SECTION("orthographic") { first->layout.sizing = smodel::FitHeight{0.61}; }
  SECTION("translated and rotated with a close orthographic camera") {
    placement = smodel::Transform::translation(10, 7, 3) * smodel::Transform::rotation_z(1.0);
    camera.frame.transform = smodel::front_frame({}, math::Vec3{{0, -0.5, 0}}).transform;
    first->layout.sizing = smodel::FitHeight{0.61};
  }
  SECTION("translated and rotated with a perspective camera") {
    placement = smodel::Transform::translation(150, 105, 45) * smodel::Transform::rotation_z(1.0);
    camera.frame.transform =
        smodel::Transform::translation(0, -3, 1) * smodel::Transform::rotation_x(1.25);
    camera.projection = smodel::PerspectiveProjection{.vertical_fov = 0.35};
  }
  SECTION("separate object origins on the same tilted plane") {
    placement = smodel::Transform::translation(150, 105, 45) * smodel::Transform::rotation_z(1.0);
    camera.frame.transform = smodel::front_frame({}, math::Vec3{{0, -0.5, 0}}).transform;
    label_x = 0.0625;
  }
  first->set_transform(placement * smodel::Transform::translation(label_x, 0, 0));
  second->set_transform(placement);
  disk->set_transform(placement);
  camera.frame.transform = placement * camera.frame.transform;
  auto layers = render::prepare(scene);
  auto front_only = render::prepare(smodel::Scene{{first}});
  const auto front = render_image(front_only, camera, 63, 63);
  auto pixels = render_image(layers, camera, 63, 63);
  int covered = 0, misordered = 0;
  const double alpha = 128.0 / 255;
  for (std::size_t row = 0; row < front.height(); ++row)
    for (std::size_t column = 0; column < front.width(); ++column) {
      if (front[row, column][3] < 0.5f)
        continue;
      ++covered;
      const auto pixel = pixels[row, column];
      if (std::abs(pixel[0] - alpha) > 0.001 ||
          std::abs(pixel[1] - (1 - alpha) * alpha) > 0.001 ||
          std::abs(pixel[2] - (1 - alpha) * (1 - alpha)) > 0.001)
        ++misordered;
    }
  REQUIRE(covered > 100);
  REQUIRE(misordered == 0);

  auto disk_first = render::prepare(smodel::Scene{{disk, second, first}});
  REQUIRE(render_image(disk_first, camera, 1, 1)[0, 0][2] == 1);

  // A disk physically in front occludes both pages, even when added last.
  disk->set_transform(placement * smodel::Transform::translation(0, -1e-8, 0));
  layers = render::prepare(scene);
  pixels = render_image(layers, camera, 63, 63);
  REQUIRE(pixels[31, 31][2] == 1);
}

TEST_CASE("Typst coverage transmits shadow rays to a diffuse surface",
          "[render][typst][lighting]") {
  smodel::Scene scene;
  scene.AddCircle();
  auto light = scene.AddPointLight({smodel::SceneColor{50, 50, 50}});
  light->translate(2, -2, 0);
  const auto camera = scene.resolved_camera();
  render::RenderTarget target{1, 1};
  const auto center = [&] {
    auto prepared = render::prepare(scene);
    render::render_frame(prepared, camera, target, render::stratified_pattern(1));
    return std::as_const(target)[0, 0][0];
  };
  const float directly_lit = center();
  REQUIRE(directly_lit > 0);
  auto label = scene.AddTypst("#rect(width: 0.5in, height: 0.5in, fill: "
                              "rgb(\"#ffffff80\"), stroke: none)");
  label->translate(1, -1, 0);
  REQUIRE(center() == Catch::Approx(directly_lit * (1.0 - 128.0 / 255)));
  label->source = gfx::typst("");
  REQUIRE(center() == Catch::Approx(directly_lit));
}

TEST_CASE("Scene captions accept format arguments and native Typst bindings",
          "[render][scene][typst]") {
  smodel::Scene scene;
  math::Param t{0.5};
  auto caption = scene.AddTypst("$z = sin({:.2f})$", t);
  REQUIRE(caption->source.get_node()->get_children().at(0) == t.get_node());
  REQUIRE(caption->source.evaluate().code() == "$z = sin(0.50)$");
  t = 1.0;
  REQUIRE(caption->source.evaluate().code() == "$z = sin(1.00)$");

  smodel::Scene swatches;
  swatches.AddTypst(
      gfx::typst("#let color = if sys.inputs.t > 0 { white } else { black }\n"
                 "#rect(width: 1in, height: 1in, fill: color, stroke: none)")
          .with_inputs(gfx::typst_input("t", t)));
  auto prepared = render::prepare(swatches);
  render::RenderTarget target{1, 1};
  const auto draw = [&] {
    render::render_frame(prepared, swatches.resolved_camera(), target, render::stratified_pattern(1));
    return std::as_const(target)[0, 0];
  };
  REQUIRE(draw()[0] == Catch::Approx(1).margin(0.001));
  t = 0;
  const auto black = draw();
  REQUIRE(black[0] == 0);
  REQUIRE(black[3] == 1);
}

TEST_CASE("Rendering reports an oversized Typst raster without losing the scene", "[render][typst]") {
  smodel::Scene scene;
  const auto caption = "#rect(width: 1in, height: 1in, fill: white, stroke: none)";
  math::Param source{gfx::typst(caption).dpi(1e9f)};
  scene.AddTypst(source);
  auto prepared = render::prepare(scene);
  const auto camera = scene.resolved_camera();
  REQUIRE_THROWS_WITH(render_image(prepared, camera, 1, 1), Catch::Matchers::ContainsSubstring("pixel limit"));
  source.set(gfx::typst(caption));
  REQUIRE(render_image(prepared, camera, 1, 1)[0, 0][3] == 1);
}

TEST_CASE("A reserved Typst number leaves the equation and unit in place",
          "[render][typst][layout]") {
  smodel::Scene scene;
  math::Param<std::string> number{"$0.5$"};
  auto label = scene.AddTypst(
      gfx::typst("#set text(fill: white)\n$t = #box(width: 1.4em)[{}]$ s")
          .dpi(384)
          .format(number));
  label->layout.sizing = smodel::FitHeight{0.32};
  auto camera = scene.resolved_camera();
  camera.frame.rect.size = math::Vec2{{2, 0.5}};
  auto prepared = render::prepare(scene);
  const auto draw = [&] { return render_image(prepared, camera, 256, 64); };
  const auto five = draw();
  number = "$0.7$";
  const auto seven = draw();
  number = "#hide[$0.5$]";
  const auto fixed_text = draw();

  bool saw_prefix = false, saw_suffix = false, digit_changed = false;
  for (std::size_t row = 0; row < five.height(); ++row)
    for (std::size_t col = 0; col < five.width(); ++col) {
      const auto a = five[row, col], b = seven[row, col];
      const auto reference = fixed_text[row, col];
      if (reference[3] > 0) {
        saw_prefix |= col < five.width() / 2;
        saw_suffix |= col > five.width() / 2;
        for (std::size_t channel = 0; channel < 4; ++channel) {
          REQUIRE(a[channel] == reference[channel]);
          REQUIRE(b[channel] == reference[channel]);
        }
      } else if (a[3] != b[3]) {
        digit_changed = true;
      }
    }
  REQUIRE(saw_prefix);
  REQUIRE(saw_suffix);
  REQUIRE(digit_changed);
}

TEST_CASE("An anchored Typst page keeps its pixel spacing as its bounds change",
          "[render][typst][layout]") {
  smodel::Scene scene;
  math::Param width{24.25}, height{12.25};
  auto label = scene.AddTypst(
      gfx::typst("#set page(width: {}pt, height: {}pt, margin: 0pt)\n"
                 "#place(top + left, dx: 1.25pt, dy: 1.25pt, "
                 "rect(width: 3.5pt, height: 6pt, fill: white, stroke: none))")
          .dpi(72)
          .format(width, height));
  auto camera = scene.resolved_camera();
  camera.frame.rect.size = math::Vec2{{0.75, 0.5}};
  label->target_bounds = camera.frame.rect;
  label->layout.source = label->layout.target = smodel::anchors::TopLeft;
  auto prepared = render::prepare(scene);
  const auto first = render_image(prepared, camera, 108, 72);
  width = 33.75;
  height = 18.75;
  const auto second = render_image(prepared, camera, 108, 72);
  REQUIRE(first[6, 6][3] == 1);
  for (std::size_t row = 0; row < first.height(); ++row)
    for (std::size_t col = 0; col < first.width(); ++col)
      REQUIRE(first[row, col][3] == second[row, col][3]);
}

TEST_CASE("A prepared image fills its frame without a source DPI",
          "[render][image]") {
  auto camera = smodel::default_camera();
  camera.frame.rect.size = math::Vec2{{2, 1}};
  render::RenderTarget swatches{2, 1};
  swatches[0, 0] = {1, 0, 0, 1};
  swatches[0, 1] = {0, 0, 1, 1};
  render::PreparedScene::RasterPage page{smodel::front_frame(camera.frame.rect),
                                         std::move(swatches).freeze()};
  math::Param raster{page};
  render::PreparedScene scene;
  scene.surfaces.push_back(
      {{}, smodel::Transform{}, raster, {smodel::Emission{}}});
  const auto pixels = render_image(scene, camera, 2, 1);
  REQUIRE(pixels[0, 0][0] == 1);
  REQUIRE(pixels[0, 1][2] == 1);
  page.dpi = std::numeric_limits<float>::quiet_NaN();
  raster = page;
  REQUIRE_THROWS_AS(render_image(scene, camera, 2, 1), std::invalid_argument);
}
