module;
#include <algorithm>
#include <cassert>
#include <cmath>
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
// A field sample with |f| at most this, in the object's local units, is a hit.
constexpr double hit_tolerance = 1e-4;
constexpr std::size_t step_budget = 192;

void bind_point(const Surface::Field &field, const math::Vec3 &point) {
  field.get().x.set(point[0]);
  field.get().y.set(point[1]);
  field.get().z.set(point[2]);
}

double distance(const Surface::Field &field, const math::Vec3 &point) {
  bind_point(field, point);
  const double value = field.get().expr.evaluate();
  if (!std::isfinite(value))
    throw std::domain_error("SDF returned a nonfinite distance");
  return value;
}

std::size_t material_slot(const Surface::Field &field, const math::Vec3 &point) {
  const auto &slot = field.get().material_slot;
  if (!slot)
    return 0;
  bind_point(field, point);
  return slot->evaluate();
}

// |f| never overstates the distance, so a step of |f| cannot cross the surface, from outside or inside.
std::optional<double> sphere_trace(const Surface::Field &field, const Ray &unit, Interval span) {
  double t = span.min;
  for (std::size_t i = 0; i < step_budget && t < span.max; ++i) {
    const double step = std::abs(distance(field, unit.at(t)));
    if (step <= hit_tolerance)
      return t;
    t += step;
  }
  return std::nullopt;
}

math::Vec3 local_normal(const Plane &, const math::Vec3 &) { return math::Vec3{{0, 0, 1}}; }

// Central differences are second order. A four-tap tetrahedral stencil would save two samples, but its
// nonzero third moment leaves an O(h / r) bias that tilts every normal on a curved field.
math::Vec3 local_normal(const Surface::Field &field, const math::Vec3 &point) {
  math::Vec3 gradient;
  for (std::size_t axis = 0; axis < 3; ++axis) {
    auto above = point, below = point;
    above[axis] += hit_tolerance;
    below[axis] -= hit_tolerance;
    // Divide by the step that survived rounding.
    gradient[axis] = (distance(field, above) - distance(field, below)) / (above[axis] - below[axis]);
  }
  const double norm = length(gradient);
  if (!(norm > 0))
    throw std::domain_error("SDF has no gradient at its hit");
  return gradient / norm;
}

std::optional<Intersection> intersect_surface(const Surface &surface, const Ray &ray,
                                              Interval interval) {
  // Subtract in world space first to preserve small offsets between a distant
  // object and camera.
  Ray local{math::matmul(surface.local_from_world, (ray.origin - surface.world_origin) - surface.layout_offset),
            math::matmul(surface.local_from_world, ray.direction)};
  if (const auto *field = std::get_if<Surface::Field>(&surface.geometry)) {
    // The camera rejects a collapsed basis and every placement here was inverted.
    const double speed = length(local.direction);
    assert(speed > 0 && std::isfinite(speed));
    // Trace in object-space distance, then convert the hit back to the camera
    // or shadow ray's original parameter.
    local.direction = local.direction / speed;
    const auto travel = sphere_trace(*field, local, {interval.min * speed, interval.max * speed});
    if (!travel)
      return std::nullopt;
    const double t = *travel / speed;
    if (!(t >= interval.min && t < interval.max))
      return std::nullopt;
    return Intersection{&surface, t, local.at(*travel)};
  }
  const auto &plane = std::get<Plane>(surface.geometry);
  const auto &rect = plane.bounds;
  // A ray parallel to the plane gets an infinite or NaN t, which the interval rejects.
  const double t = -local.origin[2] / local.direction[2];
  if (!(t >= interval.min && t < interval.max))
    return std::nullopt;
  auto point = local.at(t);
  point[2] = 0; // Remove roundoff in the plane's local z coordinate.
  for (std::size_t axis = 0; axis < 2; ++axis)
    if (!(std::abs(point[axis] - rect.center[axis]) <= 0.5 * rect.size[axis]))
      return std::nullopt;
  if (plane.disk_radius &&
      std::hypot(point[0] - rect.center[0], point[1] - rect.center[1]) >
          *plane.disk_radius)
    return std::nullopt;
  Intersection hit{&surface, t, point};
  if (plane.texture) {
    const auto origin = smodel::anchor_point(rect, smodel::anchors::TopLeft);
    hit.tint = plane.texture->sample(
        math::Vec2{{point[0] - origin[0], origin[1] - point[1]}});
    if (hit.coverage() == 0)
      return std::nullopt;
  }
  return hit;
}

ShadingPoint world_shading_point(const Intersection &hit, const math::Vec3 &normal,
                                 double normal_offset, Material material) {
  const auto &surface = *hit.surface;
  // Computing ray.at(t) from a distant camera can lose precision near the
  // surface. Transform the local hit back to world space instead.
  constexpr double dot_roundoff = 4 * std::numeric_limits<double>::epsilon();
  math::Vec3 point;
  for (std::size_t row = 0; row < 3; ++row) {
    double coordinate = surface.layout_offset[row];
    double magnitude = std::abs(coordinate);
    for (std::size_t column = 0; column < 3; ++column) {
      const double term =
          surface.world_from_local[row, column] * hit.local_point[column];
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
  for (std::size_t c = 0; c < 3; ++c)
    material.color[c] *= hit.tint[c];
  return {point, normal, shadow_origin, material};
}

// Coplanar surfaces can give slightly different depths after their transforms.
double layer_depth_limit(double t) {
  constexpr double roundoff = 8 * std::numeric_limits<double>::epsilon();
  return t + std::max(std::abs(t) * roundoff, std::numeric_limits<double>::denorm_min());
}
} // namespace

void collect_intersections(const RenderScene &scene, const Ray &ray, Interval interval,
                           std::vector<Intersection> &hits) {
  hits.clear();
  double opaque_limit = std::numeric_limits<double>::infinity();
  for (const auto &surface : scene.surfaces) {
    auto search = interval;
    std::optional<double> compositing_depth;
    if (const auto *plane = std::get_if<Plane>(&surface.geometry)) {
      // Use the shared depth to order drawings. Test the camera clips against each drawing's actual plane.
      compositing_depth = plane->compositing_offset.ray_depth(ray);
      if (compositing_depth && *compositing_depth >= opaque_limit)
        continue;
    } else {
      search.max = std::min(search.max, opaque_limit);
    }
    auto hit = intersect_surface(surface, ray, search);
    if (!hit)
      continue;
    if (compositing_depth)
      hit->depth = *compositing_depth;
    hits.push_back(*hit);
    if (hit->coverage() == 1)
      opaque_limit = std::min(opaque_limit, layer_depth_limit(hit->depth));
  }
  if (hits.size() < 2)
    return;
  std::erase_if(hits, [&](const auto &hit) { return hit.depth >= opaque_limit; });
  std::ranges::sort(hits, {}, &Intersection::depth);
  for (auto first = hits.begin(); first != hits.end();) {
    // Measure from the nearest hit in this layer so the tolerance can't grow
    // from one hit to the next.
    const double limit = layer_depth_limit(first->depth);
    auto next = std::find_if(first + 1, hits.end(), [limit](const auto &hit) { return hit.depth >= limit; });
    // Resolve ties in scene order. All pointers refer into scene.surfaces.
    std::ranges::sort(first, next, {}, &Intersection::surface);
    first = next;
  }
}

ShadingPoint shading_point(const Intersection &hit, const Ray &ray) {
  const auto &surface = *hit.surface;
  const auto *field = std::get_if<Surface::Field>(&surface.geometry);
  const std::size_t slot = field ? material_slot(*field, hit.local_point) : 0;
  if (slot >= surface.materials.size())
    throw std::out_of_range(
        std::format("Material slot {} is out of range for a surface with {} slots",
                    slot, surface.materials.size()));

  const auto local = std::visit(
      [&](const auto &geometry) { return local_normal(geometry, hit.local_point); }, surface.geometry);
  // Multiplying the normal as a row vector applies the inverse transpose.
  auto normal = math::matmul(local, surface.local_from_world);
  const double normal_scale = length(normal);
  normal = normal / normal_scale;
  if (math::matmul(normal, ray.direction) > 0)
    normal = -normal;
  // Convert the SDF hit tolerance to a world-space offset for the shadow ray.
  const double shadow_clearance = field ? 4 * hit_tolerance / normal_scale : 0;
  return world_shading_point(hit, normal, shadow_clearance, surface.materials[slot]);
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
      transmission *= 1 - hit->coverage();
      if (transmission == 0)
        break;
    }
  return transmission;
}
} // namespace render::cpu
