module;
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <variant>

module render;
import :cpu;
import math;
import smodel;

namespace render::cpu {
namespace {
bool has_collapsed_axis(const math::Matrix<double, 3, 3> &linear) {
  // Remove the scale of each axis before testing whether the three span a volume.
  math::Matrix<long double, 3, 3> axes;
  for (std::size_t col = 0; col < 3; ++col) {
    const long double scale =
        std::max({std::abs(linear[0, col]), std::abs(linear[1, col]), std::abs(linear[2, col])});
    if (scale == 0)
      return true;
    for (std::size_t row = 0; row < 3; ++row)
      axes[row, col] = linear[row, col] / scale;
  }
  long double determinant = 0, magnitude = 0;
  for (std::size_t i = 0; i < 3; ++i) {
    const auto j = (i + 1) % 3, k = (i + 2) % 3;
    const auto positive = axes[0, i] * axes[1, j] * axes[2, k];
    const auto negative = axes[0, i] * axes[1, k] * axes[2, j];
    determinant += positive - negative;
    magnitude += std::abs(positive) + std::abs(negative);
  }
  return std::abs(determinant) <= 8 * std::numeric_limits<double>::epsilon() * magnitude;
}
} // namespace

CameraRays camera_rays(const smodel::Camera3D &camera, std::size_t width, std::size_t height) {
  const auto &placement = camera.frame.transform;
  require_affine(placement);
  const auto linear = placement.linear_part();
  // A collapsed axis gives zero or parallel ray directions and a smeared or empty image.
  if (has_collapsed_axis(linear))
    throw std::invalid_argument("Camera placement has a collapsed axis");
  CameraRays rays;
  const auto *perspective =
      std::get_if<smodel::PerspectiveProjection>(&camera.projection);
  rays.perspective = perspective != nullptr;
  rays.clip = std::visit(
      [](const auto &p) { return Interval{p.near_clip, p.far_clip}; },
      camera.projection);
  if (!(rays.clip.min >= 0 && rays.clip.min < rays.clip.max))
    throw std::invalid_argument("Invalid camera clipping planes");
  // Leave the direction unnormalized so the ray parameter measures depth along the camera's forward axis.
  Ray center{placement.translation_part(), math::matmul(linear, smodel::Camera3D::forward)};
  double pixel_size;
  if (perspective) {
    if (!(perspective->vertical_fov > 0 &&
          perspective->vertical_fov < std::numbers::pi))
      throw std::invalid_argument(
          "Perspective FOV must be between zero and pi");
    pixel_size = 2 * std::tan(perspective->vertical_fov / 2) / double(height);
  } else {
    const auto &rect = camera.frame.rect;
    if (!(rect.size[0] > 0 && rect.size[1] > 0) ||
        !std::isfinite(rect.size[0]) || !std::isfinite(rect.size[1]) ||
        !std::isfinite(rect.center[0]) || !std::isfinite(rect.center[1]))
      throw std::invalid_argument("Orthographic frame needs positive extents");
    // Use the larger scale so square pixels cover the whole camera frame.
    pixel_size = std::max(rect.size[0] / double(width), rect.size[1] / double(height));
    center.origin = center.origin + math::matmul(linear, math::Vec3{{rect.center[0], rect.center[1], 0}});
  }
  rays.pixel_right = math::matmul(linear, math::Vec3{{pixel_size, 0, 0}});
  rays.pixel_down = math::matmul(linear, math::Vec3{{0, -pixel_size, 0}});
  // at() steps from the corner ray, so stepping back half a frame from the centre finds it.
  rays.corner = center;
  rays.corner = rays.at(math::Vec2{{-double(width) / 2, -double(height) / 2}});
  return rays;
}
} // namespace render::cpu
