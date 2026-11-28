module;
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <format>
#include <limits>
#include <optional>
#include <stdexcept>
#include <variant>
#include <vector>

module render;
import :cpu;
import math;
import smodel;

namespace render::cpu {
namespace {
// Drawings authored on one plane meet a ray at depths that differ only by transform
// roundoff, about 1e-14 relative at scene scale. A hit within this relative depth of a
// layer's nearest hit joins that layer, where scene order decides.
constexpr double layer_tolerance = 1e-9;

void bind_point(const Field &field, const math::Vec3 &point) {
  field.sdf->x.set(point[0]);
  field.sdf->y.set(point[1]);
  field.sdf->z.set(point[2]);
}

double distance(const Field &field, const math::Vec3 &point) {
  bind_point(field, point);
  const double value = field.sdf->expr.evaluate();
  if (!std::isfinite(value))
    throw std::domain_error("SDF returned a nonfinite distance");
  return value;
}

// A step of at most |f| cannot cross the surface, from outside or inside, as long as |f| never
// overstates the distance. step_fraction covers fields that break that.
std::optional<double> sphere_trace(const Field &field, const Ray &unit, Interval span) {
  const auto &march = field.march;
  double t = span.min;
  for (std::size_t i = 0; i < march.max_steps && t < span.max; ++i) {
    const double step = std::abs(distance(field, unit.at(t)));
    if (step <= march.hit_tolerance)
      return t;
    t += step * march.step_fraction;
  }
  return std::nullopt;
}

bool inside_outline(const Plane &plane, const math::Vec3 &point) {
  const auto &rect = plane.bounds;
  const double dx = point[0] - rect.center[0], dy = point[1] - rect.center[1];
  if (plane.outline == Outline::Rectangle)
    return std::abs(dx) <= 0.5 * rect.size[0] && std::abs(dy) <= 0.5 * rect.size[1];
  const double u = dx / (0.5 * rect.size[0]), v = dy / (0.5 * rect.size[1]);
  return u * u + v * v <= 1;
}

// Bilinear, with offsets in local units from the image's top-left corner, y down.
RenderTarget::color_type sample(const RasterImage &raster, const math::Vec2 &from_top_left) {
  const auto &image = raster.image;
  const double x = std::clamp(from_top_left[0] * raster.pixels_per_unit[0] - 0.5, 0.,
                              double(image.width() - 1));
  const double y = std::clamp(from_top_left[1] * raster.pixels_per_unit[1] - 0.5, 0.,
                              double(image.height() - 1));
  const auto left = static_cast<std::size_t>(x), top = static_cast<std::size_t>(y);
  const auto right = std::min(left + 1, image.width() - 1);
  const auto bottom = std::min(top + 1, image.height() - 1);
  const auto top_left = image[top, left], top_right = image[top, right];
  const auto bottom_left = image[bottom, left], bottom_right = image[bottom, right];
  const float dx = static_cast<float>(x - left), dy = static_cast<float>(y - top);
  RenderTarget::color_type texel;
  for (std::size_t c = 0; c < 4; ++c)
    texel[c] = std::lerp(std::lerp(top_left[c], top_right[c], dx),
                         std::lerp(bottom_left[c], bottom_right[c], dx), dy);
  return texel;
}

std::optional<Intersection> intersect_surface(const Surface &surface, const Ray &ray,
                                              Interval interval) {
  // Subtract in world space first to preserve small offsets between a distant
  // object and camera.
  const Ray local{math::matmul(surface.local_from_world, ray.origin - surface.world_origin),
                  math::matmul(surface.local_from_world, ray.direction)};
  const auto hit = std::visit([&](const auto &geometry) { return intersect(geometry, local, interval); },
                              surface.geometry);
  if (!hit)
    return std::nullopt;
  return Intersection{&surface, *hit};
}

ShadingPoint world_shading_point(const Intersection &hit, const math::Vec3 &normal,
                                 double normal_offset, const Material &material) {
  const auto &surface = *hit.surface;
  // Computing ray.at(t) from a distant camera can lose precision near the
  // surface. Transform the local hit back to world space instead.
  constexpr double dot_roundoff = 4 * std::numeric_limits<double>::epsilon();
  math::Vec3 point;
  for (std::size_t row = 0; row < 3; ++row) {
    double coordinate = 0, magnitude = 0;
    for (std::size_t column = 0; column < 3; ++column) {
      const double term = surface.world_from_local[row, column] * hit.local.point[column];
      coordinate += term;
      magnitude += std::abs(term);
    }
    point[row] = surface.world_origin[row] + coordinate;
    // Move the shadow ray past the possible rounding error along the normal.
    normal_offset += std::abs(normal[row]) * dot_roundoff * magnitude;
  }
  auto shadow_origin = point + normal * normal_offset;
  // A small offset can round back onto the surface. Round outward so the
  // shadow ray starts clear of its own surface.
  for (std::size_t axis = 0; axis < 3; ++axis)
    if (normal[axis] != 0)
      shadow_origin[axis] = std::nextafter(
          shadow_origin[axis],
          std::copysign(std::numeric_limits<double>::infinity(), normal[axis]));
  return {point, normal, shadow_origin, material};
}

double layer_limit(double t) {
  return t + std::max(std::abs(t) * layer_tolerance, std::numeric_limits<double>::denorm_min());
}
} // namespace

void require_valid(const smodel::MarchSettings &march) {
  if (!(march.hit_tolerance > 0 && std::isfinite(march.hit_tolerance)) || march.max_steps == 0 ||
      !(march.step_fraction > 0 && march.step_fraction <= 1))
    throw std::invalid_argument(
        "March settings need a finite positive hit tolerance, at least one step and a step fraction in (0, 1]");
}

std::optional<LocalHit> intersect(const Plane &plane, const Ray &local, Interval interval) {
  // A ray parallel to the plane gets an infinite or NaN t, which the interval rejects.
  const double t = -local.origin[2] / local.direction[2];
  if (!(t >= interval.min && t < interval.max))
    return std::nullopt;
  auto point = local.at(t);
  point[2] = 0; // Remove roundoff in the plane's local z coordinate.
  if (!inside_outline(plane, point))
    return std::nullopt;
  LocalHit hit{t, point};
  if (plane.texture) {
    const auto origin = smodel::anchor_point(plane.bounds, smodel::anchors::TopLeft);
    hit.tint = sample(*plane.texture, math::Vec2{{point[0] - origin[0], origin[1] - point[1]}});
    if (hit.coverage() == 0)
      return std::nullopt;
  }
  return hit;
}

std::optional<LocalHit> intersect(const Field &field, const Ray &local, Interval interval) {
  // The camera rejects a collapsed basis and every placement here was inverted.
  const double speed = length(local.direction);
  assert(speed > 0 && std::isfinite(speed));
  // Trace in object-space distance, then convert the hit back to the incoming ray's parameter.
  const Ray unit{local.origin, local.direction / speed};
  const auto travel = sphere_trace(field, unit, {interval.min * speed, interval.max * speed});
  if (!travel)
    return std::nullopt;
  // Rescaling can round t onto the excluded end of the interval.
  const double t = *travel / speed;
  if (!(t >= interval.min && t < interval.max))
    return std::nullopt;
  return LocalHit{t, unit.at(*travel), {1, 1, 1, 1}, field.march.hit_tolerance};
}

math::Vec3 local_normal(const Plane &, const math::Vec3 &) { return math::Vec3{{0, 0, 1}}; }

// Central differences are second order. A four-tap tetrahedral stencil would save two samples, but its
// nonzero third moment leaves an O(h / r) bias that tilts every normal on a curved field.
math::Vec3 local_normal(const Field &field, const math::Vec3 &point) {
  math::Vec3 gradient;
  for (std::size_t axis = 0; axis < 3; ++axis) {
    auto above = point, below = point;
    above[axis] += field.march.hit_tolerance;
    below[axis] -= field.march.hit_tolerance;
    // Divide by the step that survived rounding.
    gradient[axis] = (distance(field, above) - distance(field, below)) / (above[axis] - below[axis]);
  }
  const double norm = length(gradient);
  if (!(norm > 0))
    throw std::domain_error("SDF has no gradient at its hit");
  return gradient / norm;
}

std::size_t material_slot(const Field &field, const math::Vec3 &point) {
  const auto &slot = field.sdf->material_slot;
  if (!slot)
    return 0;
  bind_point(field, point);
  return slot->evaluate();
}

void collect_intersections(const RenderScene &scene, const Ray &ray, Interval clip,
                           std::vector<Intersection> &hits) {
  hits.clear();
  double opaque = clip.max;
  for (const auto &surface : scene.surfaces) {
    const auto hit = intersect_surface(surface, ray, {clip.min, opaque});
    if (!hit)
      continue;
    hits.push_back(*hit);
    // Keep searching the opaque hit's layer, which may hold surfaces drawn in front of it.
    if (hit->local.coverage() == 1)
      opaque = std::min(opaque, layer_limit(hit->local.t));
  }
  const auto depth = [](const Intersection &hit) { return hit.local.t; };
  std::ranges::sort(hits, {}, depth);
  for (auto first = hits.begin(); first != hits.end();) {
    // Measure from the nearest hit in this layer so the tolerance can't grow
    // from one hit to the next.
    const double limit = layer_limit(first->local.t);
    auto next = std::find_if(first + 1, hits.end(), [&](const auto &hit) { return depth(hit) >= limit; });
    // The first surface added is in front. All pointers refer into scene.surfaces.
    std::ranges::sort(first, next, {}, &Intersection::surface);
    first = next;
  }
}

ShadingPoint shading_point(const Intersection &hit, const Ray &ray) {
  const auto &surface = *hit.surface;
  const auto *field = std::get_if<Field>(&surface.geometry);
  const std::size_t slot = field ? material_slot(*field, hit.local.point) : 0;
  if (slot >= surface.materials.size())
    throw std::out_of_range(
        std::format("Material slot {} is out of range for a surface with {} slots",
                    slot, surface.materials.size()));

  const auto local = std::visit(
      [&](const auto &geometry) { return local_normal(geometry, hit.local.point); }, surface.geometry);
  // Multiplying the normal as a row vector applies the inverse transpose.
  auto normal = math::matmul(local, surface.local_from_world);
  const double normal_scale = length(normal);
  normal = normal / normal_scale;
  if (math::matmul(normal, ray.direction) > 0)
    normal = -normal;
  // The hit may lie up to its tolerance inside the surface, and a field's shadow ray must start
  // where |f| exceeds that tolerance, so any clearance of 2x or less hits its own surface.
  // Dividing by normal_scale converts the local clearance to world units along the normal.
  const double shadow_clearance = 4 * hit.local.tolerance / normal_scale;
  auto material = surface.materials[slot];
  for (std::size_t c = 0; c < 3; ++c)
    material.color[c] *= hit.local.tint[c];
  return world_shading_point(hit, normal, shadow_clearance, material);
}

double transmittance(const RenderScene &scene, const ShadingPoint &from, const math::Vec3 &light) {
  const Ray shadow{from.shadow_origin, light - from.shadow_origin};
  // The offset can carry the origin past a very close light. Then there's no shadow segment left to test.
  if (!(math::matmul(shadow.direction, light - from.point) > 0))
    return 1;
  // Exclude the surface (t = 0) and the light (t = 1).
  constexpr Interval segment{std::numeric_limits<double>::denorm_min(), 1};
  double transmission = 1;
  for (const auto &surface : scene.surfaces)
    if (const auto hit = intersect_surface(surface, shadow, segment)) {
      transmission *= 1 - hit->local.coverage();
      if (transmission == 0)
        break;
    }
  return transmission;
}
} // namespace render::cpu
