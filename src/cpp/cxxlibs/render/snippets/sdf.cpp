#include <chrono>
#include <cstddef>
#include <filesystem>
#include <format>
#include <iostream>
#include <memory>
#include <numbers>
#include <stdexcept>

import math;
import render;
import smodel;

namespace fs = std::filesystem;

static smodel::Scene demo_scene(const math::Expr<double> &phase) {
  const auto bounce = math::sin(phase);
  const auto radius = 0.8 + 0.16 * bounce;
  auto sphere = std::make_shared<smodel::Surface>(smodel::SphereDesc{radius});
  sphere->description.materials = {
      smodel::Diffuse{smodel::SceneColor{0.88f, 0.18f, 0.055f}}};
  sphere->translate(0.8 * math::cos(phase), 0.0, radius + 0.32 + 0.28 * bounce);

  auto floor = std::make_shared<smodel::Surface>(
      smodel::RectangleDesc{{{}, math::Vec2{{8.0, 6.0}}}});
  floor->description.materials = {
      smodel::Diffuse{smodel::SceneColor{0.26f, 0.42f, 0.50f}}};
  auto light = std::make_shared<smodel::PointLight>(
      smodel::PointLightDesc{smodel::SceneColor{155, 148, 140}});
  light->translate(-2.5, -3.0, 4.8);
  return {{floor, sphere, light}};
}

int main(int argc, char **argv) try {
  const fs::path directory = argc > 1 ? argv[1] : "build/frames/sdf-demo";
  smodel::Animator animation;
  animation.duration = std::chrono::seconds{2};
  auto prepared = render::prepare(demo_scene(animation.t * std::numbers::pi));
  smodel::Camera3D camera;
  camera.frame.transform = smodel::Transform::translation(1.15, -6.6, 3.55) *
                           smodel::Transform::rotation_z(0.17) *
                           smodel::Transform::rotation_x(1.18);
  camera.projection = smodel::PerspectiveProjection{0.59};

  auto target = render::make_render_target();
  const auto pattern = render::stratified_pattern(4);
  const auto frame_count = animation.for_each_frame(12, [&](std::size_t i) {
    render::render_frame(prepared, camera, target, pattern);
    const auto name = std::format("sphere-{:03}", i);
    render::write_frame(directory / (name + ".exr"), target);
    render::write_frame(directory / "preview" / (name + ".png"), target);
  });
  std::cout << "Wrote " << frame_count
            << " ACEScg EXR frames and sRGB previews to " << directory << '\n';
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
