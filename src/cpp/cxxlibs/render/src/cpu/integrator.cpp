module;
#include <algorithm>
#include <cstddef>
#include <numbers>
#include <stdexcept>
#include <vector>

module render;
import :cpu;
import math;
import smodel;

namespace render {
namespace {
math::Vec3 shade(const cpu::RenderScene &scene, const cpu::ShadingPoint &hit) {
  const auto &material = hit.material;
  if (material.kind == cpu::Material::Kind::Emission)
    return material.color;
  math::Vec3 color;
  for (const auto &light : scene.lights) {
    const auto to_light = light.position - hit.point;
    const double distance = cpu::length(to_light);
    const double cosine = distance > 0 ? math::matmul(hit.normal, to_light) / distance : 0;
    if (cosine <= 0)
      continue;
    const double weight = cpu::transmittance(scene, hit, light.position) * cosine /
                          (std::numbers::pi * distance * distance);
    color = color + material.color * light.intensity * weight;
  }
  return color;
}

// Premultiplied RGB and alpha, composited front to back.
math::Vec<double, 4> radiance(const cpu::RenderScene &scene, const cpu::Ray &ray,
                              cpu::Interval clip, std::vector<cpu::Intersection> &hits) {
  math::Vec3 color;
  double transmission = 1;
  cpu::collect_intersections(scene, ray, clip, hits);
  for (const auto &intersection : hits) {
    // The texture's RGB already includes its own alpha.
    color = color + shade(scene, cpu::shading_point(intersection, ray)) * transmission;
    transmission *= 1 - intersection.local.coverage();
    if (transmission == 0)
      break;
  }
  return math::Vec<double, 4>{{color[0], color[1], color[2], 1 - transmission}};
}

void require_valid(const PixelPattern &pattern) {
  const auto period = pattern.period, cells = pattern.cells.size();
  // Division rather than period * period, which could wrap.
  const bool tiles = period > 0 && cells % period == 0 && cells / period == period;
  if (!tiles || std::ranges::any_of(pattern.cells, [](const auto &cell) { return cell.empty(); }))
    throw std::invalid_argument("A pixel pattern needs period * period cells with a sample each");
}
} // namespace

void render_frame(PreparedScene &prepared, const smodel::Camera3D &camera,
                  RenderTarget &target, const PixelPattern &pattern,
                  const smodel::MarchSettings &march) {
  require_valid(pattern);
  cpu::require_valid(march);
  // Before evaluate_scene, which rasterises Typst pages.
  const auto rays = cpu::camera_rays(camera, target.width(), target.height());
  const auto scene = cpu::evaluate_scene(*prepared.lowered, march);
  std::vector<cpu::Intersection> hits;
  for (std::size_t row = 0; row < target.height(); ++row)
    for (std::size_t col = 0; col < target.width(); ++col) {
      const auto &samples = pattern.at(row, col);
      math::Vec<double, 4> sum;
      for (const auto &offset : samples)
        sum = sum + radiance(scene, rays.at(math::Vec2{{double(col) + offset[0], double(row) + offset[1]}}),
                             rays.clip, hits);
      target.set(row, col, RenderTarget::color_type{math::astype<float>(sum / double(samples.size()))});
    }
}
} // namespace render
