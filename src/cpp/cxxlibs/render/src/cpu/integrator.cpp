module;
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <vector>

module render;
import :cpu;
import gfx;
import math;
import smodel;

namespace render {
namespace {
using SampleColor = gfx::Color<RenderTarget::encoding, double>;

math::Vec3 shade(const cpu::RenderScene &scene, const cpu::ShadingPoint &hit,
                 const MarchSettings &settings) {
  const auto &material = hit.material;
  if (material.kind == cpu::Material::Kind::Emission)
    return material.color;
  math::Vec3 color;
  for (const auto &light : scene.lights) {
    const auto to_light = light.position - hit.point;
    const double distance = cpu::length(to_light);
    if (distance == 0)
      continue;
    const double cosine = math::matmul(hit.normal, to_light) / distance;
    if (cosine <= 0)
      continue;
    // Exclude the surface (t = 0) and the light (t = 1) from the shadow test.
    constexpr cpu::Interval shadow_interval{
        std::numeric_limits<double>::denorm_min(), 1};
    const Ray shadow{hit.shadow_origin, light.position - hit.shadow_origin};
    // The offset can carry the origin past a very close light. Then there's no shadow segment left to test.
    const double visible =
        math::matmul(shadow.direction, to_light) > 0
            ? cpu::visibility(scene, shadow, shadow_interval, settings)
            : 1;
    if (visible == 0)
      continue;
    const double weight =
        visible * cosine / (std::numbers::pi * distance * distance);
    for (std::size_t channel = 0; channel < 3; ++channel)
      color[channel] +=
          material.color[channel] * light.intensity[channel] * weight;
  }
  return color;
}

SampleColor radiance(const cpu::RenderScene &scene, const Ray &ray,
                     cpu::Interval interval, const MarchSettings &settings,
                     std::vector<cpu::Intersection> &hits) {
  math::Vec3 color;
  double transmission = 1, coverage = 0;
  cpu::collect_intersections(scene, ray, interval, settings, hits);
  for (const auto &intersection : hits) {
    const auto hit = cpu::shading_point(intersection, ray, settings);
    // The texture's RGB already includes its own alpha.
    color = color + shade(scene, hit, settings) * transmission;
    if (intersection.coverage() == 1)
      return {color[0], color[1], color[2], 1};
    coverage += transmission * intersection.coverage();
    transmission *= 1 - intersection.coverage();
    if (transmission == 0)
      break;
  }
  return {color[0], color[1], color[2], coverage};
}
} // namespace

void render_frame(PreparedScene &prepared, const smodel::Camera3D &camera,
                  RenderTarget &target, const MarchSettings &settings,
                  std::size_t samples_per_axis) {
  if (!(settings.hit_epsilon > 0 && std::isfinite(settings.hit_epsilon)) ||
      settings.max_steps == 0 ||
      !(settings.step_fraction > 0 && settings.step_fraction <= 1))
    throw std::invalid_argument("Invalid SDF march settings");
  if (samples_per_axis == 0)
    throw std::invalid_argument("A pixel needs at least one sample per axis");
  const auto width = target.width(), height = target.height();
  if (width == 0 || height == 0)
    return;
  const auto rays = cpu::camera_rays(camera, double(width), double(height));
  const auto samples = cpu::pixel_samples(samples_per_axis);
  const auto scene = cpu::evaluate_scene(prepared);
  std::vector<cpu::Intersection> hits;
  const double sample_weight = 1.0 / double(samples.size());

  for (std::size_t row = 0; row < height; ++row) {
    const double top = double(height) / 2 - double(row);
    for (std::size_t column = 0; column < width; ++column) {
      const double left = double(column) - double(width) / 2;
      // Mirror every other pixel to break up repeating diagonals. Each pixel
      // keeps the same sample positions throughout the animation.
      const bool mirror = ((row ^ column) & 1) != 0;
      math::Vec<double, 4> sum;
      for (const auto &offset : samples) {
        const double dx = mirror ? 1.0 - offset[0] : offset[0];
        const auto ray = rays.at(left + dx, top - offset[1]);
        const auto sample = radiance(scene, ray, rays.clip, settings, hits);
        sum = sum + sample.rgba;
      }
      const SampleColor average{sum * sample_weight};
      target[row, column] = RenderTarget::color_type{average};
    }
  }
}
} // namespace render
