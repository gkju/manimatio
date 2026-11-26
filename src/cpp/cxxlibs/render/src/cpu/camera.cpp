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
// Correlated multi-jittered camera samples. Each coarse cell gets a ray,
// and each horizontal and vertical strip of the pixel gets one too.
std::vector<math::Vec2> pixel_samples(std::size_t side) {
  std::vector<math::Vec2> samples;
  if (side > samples.max_size() / side)
    throw std::length_error("Too many camera samples per pixel");
  samples.reserve(side * side);

  // Bit-reversal visits separated strips first (0, 2, 1, 3 for four strips).
  // Skip indices past the last strip when side is not a power of two.
  std::vector<std::size_t> strip_order{0};
  strip_order.reserve(side);
  for (auto stride = std::bit_floor(side - 1); stride; stride /= 2) {
    const auto count = strip_order.size();
    for (std::size_t i = 0; i < count; ++i)
      if (strip_order[i] + stride < side)
        strip_order.push_back(strip_order[i] + stride);
  }

  const double cell_width = 1.0 / double(side);
  // Stagger x by row and y by column. The offsets 1..side divided by side+1
  // stay in their fine strips and leave equal gaps at the cell boundaries.
  const double strip_spacing = 1.0 / (double(side) + 1.0);
  for (std::size_t row = 0; row < side; ++row) {
    const double x_in_cell = double(strip_order[row] + 1) * strip_spacing;
    for (std::size_t col = 0; col < side; ++col) {
      const double y_in_cell = double(side - strip_order[col]) * strip_spacing;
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
  rays.center.direction = math::matmul(linear, smodel::Camera3D::forward);
  double pixel_size;
  if (perspective) {
    if (!(perspective->vertical_fov > 0 &&
          perspective->vertical_fov < std::numbers::pi))
      throw std::invalid_argument(
          "Perspective FOV must be between zero and pi");
    pixel_size = 2 * std::tan(perspective->vertical_fov / 2) / height;
  } else {
    // Fit the entire frame using square pixels at any target aspect ratio.
    const auto &rect = camera.frame.rect;
    if (!(rect.size[0] > 0 && rect.size[1] > 0) ||
        !std::isfinite(rect.size[0]) || !std::isfinite(rect.size[1]) ||
        !std::isfinite(rect.center[0]) || !std::isfinite(rect.center[1]))
      throw std::invalid_argument("Orthographic frame needs positive extents");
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
