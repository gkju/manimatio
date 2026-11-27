module;
#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <numeric>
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
using smodel::SdfRenderDesc;

void bind_point(SdfRenderDesc &field, const math::Vec3 &point) {
  field.x.set(point[0]);
  field.y.set(point[1]);
  field.z.set(point[2]);
}

double distance_at(SdfRenderDesc &field, const math::Vec3 &point) {
  bind_point(field, point);
  return field.expr.evaluate();
}

double finite_distance(double value) {
  if (!std::isfinite(value))
    throw std::domain_error("SDF returned a nonfinite distance");
  return value;
}

math::Vec3 gradient_at(SdfRenderDesc &field, math::Vec3 point, double epsilon) {
  math::Vec3 gradient;
  for (std::size_t axis = 0; axis < 3; ++axis) {
    const auto center = point[axis];
    const auto step = std::max(
        epsilon, std::abs(center) * 4 * std::numeric_limits<double>::epsilon());
    point[axis] = center + step;
    const auto above = finite_distance(distance_at(field, point));
    point[axis] = center - step;
    const auto below = finite_distance(distance_at(field, point));
    gradient[axis] = (above - below) / ((center + step) - (center - step));
    point[axis] = center;
  }
  return gradient;
}

// The two ends of the interval are on opposite sides of the surface.
double refine_crossing(SdfRenderDesc &field, const Ray &ray, Interval bracket,
                       bool starts_inside, double epsilon) {
  while (bracket.max - bracket.min > epsilon) {
    const double middle = std::midpoint(bracket.min, bracket.max);
    if (middle == bracket.min || middle == bracket.max)
      break;
    const double value = finite_distance(distance_at(field, ray.at(middle)));
    if (value == 0)
      return middle;
    if ((value < 0) == starts_inside)
      bracket.min = middle;
    else
      bracket.max = middle;
  }
  return std::midpoint(bracket.min, bracket.max);
}

struct SdfHit {
  double travel;
  math::Vec3 normal;
};

std::optional<SdfHit> march(SdfRenderDesc &field, const Ray &ray, Interval interval,
                            const MarchSettings &settings) {
  const bool exact = field.kind == smodel::SDFKind::Exact;
  double travel = interval.min, previous_travel = travel, previous_value = 0;
  bool receding = false;
  for (std::size_t step = 0; step < settings.max_steps && travel < interval.max;
       ++step) {
    const auto point = ray.at(travel);
    const double value = distance_at(field, point);
    // On a miss with no far clip, an increasing distance estimate can overflow.
    if (value == std::numeric_limits<double>::infinity() && receding &&
        std::isinf(interval.max))
      return std::nullopt;
    finite_distance(value);
    const bool crossed = step > 0 && value != 0 && (value < 0) != (previous_value < 0);
    const double magnitude = std::abs(value);
    if (crossed || magnitude <= settings.hit_epsilon) {
      const double hit = crossed ? refine_crossing(field, ray, {previous_travel, travel}, previous_value < 0,
                                                   settings.hit_epsilon)
                                 : travel;
      const auto gradient = gradient_at(field, ray.at(hit), settings.hit_epsilon);
      const double slope = length(gradient);
      // For an estimate, divide by the local slope to get a distance in object units.
      if (slope > 0 && std::isfinite(slope) && (exact || crossed || magnitude / slope <= settings.hit_epsilon))
        return SdfHit{hit, gradient / slope};
      if (value == 0)
        return std::nullopt;
    }
    receding = previous_value > 0 && value > previous_value;
    previous_value = value;
    previous_travel = travel;
    travel += magnitude * (exact ? 1.0 : settings.step_fraction);
    // A step past the interval can still cross a surface inside it. Sample just
    // before the endpoint to catch a change of sign.
    if (!exact && travel >= interval.max && std::isfinite(interval.max))
      travel = std::nextafter(interval.max, previous_travel);
    if (travel <= previous_travel)
      break;
  }
  return std::nullopt;
}

std::optional<Intersection> intersect_surface(const Surface &surface, const Ray &ray,
                                              Interval interval,
                                              const MarchSettings &settings) {
  // Subtract in world space first to preserve small offsets between a distant
  // object and camera.
  Ray local{math::matmul(surface.local_from_world, (ray.origin - surface.world_origin) - surface.layout_offset),
            math::matmul(surface.local_from_world, ray.direction)};
  if (auto *field = std::get_if<Surface::Field>(&surface.geometry)) {
    const double speed = length(local.direction);
    if (!(speed > 0) || !std::isfinite(speed))
      throw std::domain_error("Invalid ray direction in SDF coordinates");
    // March in object-space distance, then convert the hit back to the camera
    // or shadow ray's original parameter.
    local.direction = local.direction / speed;
    const auto hit = march(field->get(), local, {interval.min * speed, interval.max * speed}, settings);
    if (!hit)
      return std::nullopt;
    const double t = hit->travel / speed;
    if (!(t >= interval.min && t < interval.max))
      return std::nullopt;
    return Intersection{&surface, t, local.at(hit->travel), hit->normal};
  }
  const auto &plane = std::get<Plane>(surface.geometry);
  const auto &rect = plane.bounds;
  if (local.direction[2] == 0)
    return std::nullopt;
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
                           const MarchSettings &settings,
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
    auto hit = intersect_surface(surface, ray, search, settings);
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

ShadingPoint shading_point(const Intersection &hit, const Ray &ray,
                           const MarchSettings &settings) {
  double local_error = 0;
  std::size_t slot = 0;
  const auto &surface = *hit.surface;
  if (auto *field = std::get_if<Surface::Field>(&surface.geometry)) {
    local_error = settings.hit_epsilon;
    if (field->get().material_slot) {
      bind_point(field->get(), hit.local_point);
      slot = field->get().material_slot->evaluate();
    }
  }
  if (slot >= surface.materials.size())
    throw std::out_of_range(
        std::format("Material slot {} is out of range for a surface with {} slots",
                    slot, surface.materials.size()));

  // Multiplying the normal as a row vector applies the inverse transpose.
  auto normal = math::matmul(hit.local_normal, surface.local_from_world);
  const double normal_scale = length(normal);
  normal = normal / normal_scale;
  if (math::matmul(normal, ray.direction) > 0)
    normal = -normal;
  // Convert the SDF hit tolerance to a world-space offset for the shadow ray.
  const double shadow_clearance = 4 * local_error / normal_scale;
  return world_shading_point(hit, normal, shadow_clearance, surface.materials[slot]);
}

double visibility(const RenderScene &scene, const Ray &ray, Interval interval,
                  const MarchSettings &settings) {
  double transmission = 1;
  for (const auto &surface : scene.surfaces)
    if (const auto hit = intersect_surface(surface, ray, interval, settings)) {
      transmission *= 1 - hit->coverage();
      if (transmission == 0)
        break;
    }
  return transmission;
}
} // namespace render::cpu
