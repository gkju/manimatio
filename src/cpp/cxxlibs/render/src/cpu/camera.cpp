module;
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <stdexcept>
#include <variant>
#include <vector>

module render;
import :cpu;
import math;
import smodel;

namespace render::cpu {
std::vector<math::Vec2> pixel_samples(std::size_t samples_per_axis) {
  std::vector<math::Vec2> samples;
  if (samples_per_axis > samples.max_size() / samples_per_axis)
    throw std::length_error("Too many camera samples per pixel");
  samples.reserve(samples_per_axis * samples_per_axis);

  // Bit-reversed order spreads the offsets in neighboring cells apart, breaking up diagonal lines of samples.
  std::vector<std::size_t> offset_order{0};
  offset_order.reserve(samples_per_axis);
  for (auto stride = std::bit_floor(samples_per_axis - 1); stride; stride /= 2) {
    const auto count = offset_order.size();
    for (std::size_t i = 0; i < count; ++i)
      if (offset_order[i] + stride < samples_per_axis)
        offset_order.push_back(offset_order[i] + stride);
  }

  // Place one sample in each grid cell. Stagger x by row and y by column so
  // no two samples in the pixel share an x or y coordinate.
  const double cell_width = 1.0 / double(samples_per_axis);
  const double offset_spacing = 1.0 / (double(samples_per_axis) + 1.0);
  for (std::size_t row = 0; row < samples_per_axis; ++row) {
    const double x_in_cell = double(offset_order[row] + 1) * offset_spacing;
    for (std::size_t col = 0; col < samples_per_axis; ++col) {
      const double y_in_cell = double(samples_per_axis - offset_order[col]) * offset_spacing;
      samples.push_back(math::Vec2{{(double(col) + x_in_cell) * cell_width,
                                    (double(row) + y_in_cell) * cell_width}});
    }
  }
  return samples;
}

CameraRays camera_rays(const smodel::Camera3D &camera, double width,
                       double height) {
  const auto &placement = camera.frame.transform;
  require_affine(placement);
  CameraRays rays;
  const auto *perspective =
      std::get_if<smodel::PerspectiveProjection>(&camera.projection);
  rays.perspective = perspective != nullptr;
  rays.clip = std::visit(
      [](const auto &p) { return Interval{p.near_clip, p.far_clip}; },
      camera.projection);
  if (!(rays.clip.min >= 0 && rays.clip.min < rays.clip.max))
    throw std::invalid_argument("Invalid camera clipping planes");
  const auto linear = placement.linear_part();
  rays.center.origin = placement.translation_part();
  // Leave the direction unnormalized so the ray parameter measures depth along the camera's forward axis.
  rays.center.direction = math::matmul(linear, smodel::Camera3D::forward);
  double pixel_size;
  if (perspective) {
    if (!(perspective->vertical_fov > 0 &&
          perspective->vertical_fov < std::numbers::pi))
      throw std::invalid_argument(
          "Perspective FOV must be between zero and pi");
    pixel_size = 2 * std::tan(perspective->vertical_fov / 2) / height;
  } else {
    const auto &rect = camera.frame.rect;
    if (!(rect.size[0] > 0 && rect.size[1] > 0) ||
        !std::isfinite(rect.size[0]) || !std::isfinite(rect.size[1]) ||
        !std::isfinite(rect.center[0]) || !std::isfinite(rect.center[1]))
      throw std::invalid_argument("Orthographic frame needs positive extents");
    // Use the larger scale so square pixels cover the whole camera frame.
    pixel_size = std::max(rect.size[0] / width, rect.size[1] / height);
    rays.center.origin =
        rays.center.origin +
        math::matmul(linear, math::Vec3{{rect.center[0], rect.center[1], 0}});
  }
  rays.pixel_right = math::matmul(linear, math::Vec3{{pixel_size, 0, 0}});
  rays.pixel_up = math::matmul(linear, math::Vec3{{0, pixel_size, 0}});
  return rays;
}
} // namespace render::cpu
