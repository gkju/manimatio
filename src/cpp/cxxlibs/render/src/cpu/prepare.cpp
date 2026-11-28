module;
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

module render;
import :cpu;
import math;
import smodel;

namespace render {
// Animated extents may pass through zero, so a nonpositive one hides the surface for that frame.
static bool positive_extent(double extent) {
  if (!std::isfinite(extent))
    throw std::invalid_argument("Surface extents must be finite");
  return extent > 0;
}

// select is lazy, so a surface hidden by its presence never evaluates its radius.
static math::Expr<bool> shown_while_positive(const std::optional<math::Expr<bool>> &present,
                                             const math::Expr<double> &radius) {
  auto positive = math::apply(positive_extent, radius);
  return present ? math::select(*present, positive, false) : positive;
}

static void require_bounds(const smodel::Rect &rect) {
  for (std::size_t axis = 0; axis < 2; ++axis)
    if (!std::isfinite(rect.center[axis]) || !std::isfinite(rect.size[axis]) || rect.size[axis] < 0)
      throw std::invalid_argument("Plane bounds must be finite and nonnegative");
}

PreparedScene prepare(const smodel::Scene &scene) {
  PreparedScene prepared;
  for (const auto &object : scene.objects) {
    if (!object)
      throw std::invalid_argument("Scene contains a null object");
    auto description = object->get_capability<smodel::RenderDescription>();
    if (!description)
      continue;
    auto placement =
        smodel::nearest_world_transform(object).value_or(smodel::Transform{});
    std::optional<math::Expr<bool>> present;
    if (auto it = scene.presence.find(object->get_id()); it != scene.presence.end())
      present = it->second;
    auto add_surface = [&](const auto &id, math::Expr<smodel::Transform> world, smodel::SurfaceDesc &surface) {
      if (surface.materials.empty())
        throw std::invalid_argument("A surface needs a material in slot zero");
      // Group items share the object's presence, so each sphere folds its own radius into a copy.
      auto shown = present;
      auto geometry = std::visit(
          [&](auto &shape) -> PreparedScene::Geometry {
            using Shape = std::decay_t<decltype(shape)>;
            if constexpr (std::is_same_v<Shape, smodel::SphereDesc>) {
              shown = shown_while_positive(shown, shape.radius);
              return smodel::to_sdf(shape);
            } else if constexpr (std::is_same_v<Shape, smodel::RectangleDesc>) {
              require_bounds(shape.rect);
              return std::move(shape);
            } else if constexpr (std::is_same_v<Shape, smodel::TypstDesc>)
              return cpu::prepare_typst(shape);
            else
              return std::move(shape);
          },
          surface.geometry);
      prepared.surfaces.push_back({id, std::move(world), std::move(geometry),
                                   std::move(surface.materials), std::move(shown)});
    };
    if (auto *surface = std::get_if<smodel::SurfaceDesc>(&*description)) {
      add_surface(object->get_id(), placement, *surface);
    } else if (auto *group = std::get_if<std::vector<smodel::PlacedSurfaceDesc>>(&*description)) {
      for (auto &item : *group)
        add_surface(item.id, placement * item.placement, item.surface);
    } else {
      prepared.lights.push_back(
          {object->get_id(), std::move(placement),
           std::get<smodel::PointLightDesc>(*description), present});
    }
  }
  // Authored lights count even while presence hides them, so lighting cannot jump at a clip boundary.
  if (prepared.lights.empty() && scene.use_default_light) {
    auto [placement, light] = smodel::default_light();
    prepared.lights.push_back({{}, std::move(placement), std::move(light), {}});
  }
  return prepared;
}

namespace cpu {
void require_affine(const smodel::Transform &transform) {
  if (!transform.has_affine_form())
    throw std::invalid_argument("CPU rendering requires an affine placement");
  for (std::size_t row = 0; row < 3; ++row)
    for (std::size_t column = 0; column < 4; ++column)
      if (!std::isfinite(transform[row, column]))
        throw std::invalid_argument("Nonfinite render placement");
}

static math::Vec3 rgb(const smodel::SceneColor &color) {
  for (std::size_t channel = 0; channel < 3; ++channel)
    if (!std::isfinite(color[channel]))
      throw std::invalid_argument("Nonfinite render color");
  return math::Vec3{{color[0], color[1], color[2]}};
}

static math::Vec3 opaque_rgb(const smodel::SceneColor &color) {
  if (color[3] != 1)
    throw std::invalid_argument(
        "The CPU integrator requires an opaque surface material");
  return rgb(color);
}

static bool has_collapsed_axis(const math::Matrix<double, 3, 3> &linear) {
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

static bool coplanar(const CompositingOffset &a, const CompositingOffset &b) {
  constexpr double epsilon = std::numeric_limits<double>::epsilon();
  const auto orientation = math::matmul(a.normal, b.normal) < 0 ? -1.0 : 1.0;
  double separation = 0, projected_magnitude = 0, origin_roundoff = 0;
  for (std::size_t axis = 0; axis < 3; ++axis) {
    const double normal = a.normal[axis], other_normal = orientation * b.normal[axis];
    if (std::abs(normal - other_normal) > 8 * epsilon * std::max(std::abs(normal), std::abs(other_normal)))
      return false;
    const double from = a.world_origin[axis], to = b.world_origin[axis];
    const double origin_delta = to - from;
    const double layout_delta = b.layout_offset[axis] - a.layout_offset[axis];
    const double projection = normal * (origin_delta + layout_delta);
    separation += projection;
    projected_magnitude += std::abs(projection);
    // Two in-plane positions can round independently when placed far from zero.
    const double uncertainty = epsilon * std::max(std::abs(from), std::abs(to));
    origin_roundoff += std::abs(normal) * std::min(std::abs(origin_delta), uncertainty);
  }
  const double gap = std::abs(separation);
  // A separation directly along the normal is real, even one ULP from the next plane.
  return gap == 0 || (gap < projected_magnitude && gap <= origin_roundoff + 8 * epsilon * projected_magnitude);
}

static CompositingOffset compositing_offset_for(const Surface &surface, std::vector<CompositingOffset> &planes) {
  const auto &inverse = surface.local_from_world;
  math::Vec3 normal{{inverse[2, 0], inverse[2, 1], inverse[2, 2]}};
  normal = normal / std::max({std::abs(normal[0]), std::abs(normal[1]), std::abs(normal[2])});
  CompositingOffset offset{normal / length(normal), surface.world_origin, surface.layout_offset};
  for (const auto &other : planes)
    if (coplanar(other, offset))
      return other;
  planes.push_back(offset);
  return offset;
}

static bool has_area(const smodel::Rect &rect) {
  bool area = true;
  for (std::size_t axis = 0; axis < 2; ++axis) {
    if (!std::isfinite(rect.center[axis]))
      throw std::invalid_argument("Plane bounds must be finite");
    area &= positive_extent(rect.size[axis]);
  }
  return area;
}

// Dividing by the largest component first keeps tiny or huge vectors from
// underflowing or overflowing on their way to unit length.
static std::optional<math::Vec3> direction(math::Vec3 v) {
  const double scale = std::max({std::abs(v[0]), std::abs(v[1]), std::abs(v[2])});
  if (!(scale > 0))
    return std::nullopt;
  v = v / scale;
  return v / length(v);
}

// Only the in-plane axes place a drawing, so zero scale along its normal must not hide it.
// With the unit normal as the third axis, row 2 of the inverse is that normal, and the
// hit distance, in-plane coordinates and shading normal of every drawing with area are unchanged.
static bool replace_normal_axis(math::Matrix<double, 3, 3> &linear) {
  auto axis = [&](std::size_t column) {
    return direction(math::Vec3{{linear[0, column], linear[1, column], linear[2, column]}});
  };
  const auto u = axis(0), v = axis(1);
  if (!u || !v)
    return false;
  const auto normal = direction(math::Vec3{{(*u)[1] * (*v)[2] - (*u)[2] * (*v)[1],
                                            (*u)[2] * (*v)[0] - (*u)[0] * (*v)[2],
                                            (*u)[0] * (*v)[1] - (*u)[1] * (*v)[0]}});
  if (!normal)
    return false;
  for (std::size_t row = 0; row < 3; ++row)
    linear[row, 2] = (*normal)[row];
  return true;
}

RenderScene evaluate_scene(PreparedScene &prepared) {
  RenderScene scene;
  std::vector<CompositingOffset> compositing_planes;
  scene.surfaces.reserve(prepared.surfaces.size());
  for (auto &source : prepared.surfaces) {
    if (source.present && !source.present->evaluate())
      continue;
    const auto placement = source.world_from_local.evaluate();
    require_affine(placement);
    Surface surface{};
    surface.world_origin = placement.translation_part();
    surface.world_from_local = placement.linear_part();
    if (auto *field = std::get_if<smodel::SdfRenderDesc>(&source.geometry)) {
      surface.geometry = std::ref(*field);
    } else {
      Plane plane;
      auto place_plane = [&](const smodel::Transform &frame) {
        const auto world = placement * frame;
        require_affine(world);
        surface.layout_offset = math::matmul(surface.world_from_local, frame.translation_part());
        surface.world_from_local = world.linear_part();
      };
      if (const auto *rectangle =
              std::get_if<smodel::RectangleDesc>(&source.geometry)) {
        // prepare rejected negative and nonfinite bounds.
        plane.bounds = rectangle->rect;
        if (plane.bounds.size[0] == 0 || plane.bounds.size[1] == 0)
          continue;
      } else if (const auto *disk =
                     std::get_if<smodel::DiskDesc>(&source.geometry)) {
        const double radius = disk->radius.evaluate();
        if (!positive_extent(radius))
          continue;
        plane.disk_radius = radius;
        plane.bounds.size = math::Vec2{{2 * radius, 2 * radius}};
        // A drawing faces forward in XZ. The plane intersector works in XY.
        place_plane(smodel::front_frame().transform);
      } else {
        auto page =
            std::get<math::Expr<PreparedScene::RasterPage>>(source.geometry)
                .evaluate();
        plane.bounds = page.frame.rect;
        if (page.image.width() == 0 || page.image.height() == 0 || !has_area(plane.bounds))
          continue;
        place_plane(page.frame.transform);
        plane.texture.emplace(std::move(page));
      }
      if (!replace_normal_axis(surface.world_from_local))
        continue;
      surface.geometry = std::move(plane);
    }
    try {
      surface.local_from_world = math::inverse(surface.world_from_local);
    } catch (const std::domain_error &) {
      if (has_collapsed_axis(surface.world_from_local))
        continue;
      throw;
    }
    if (auto *plane = std::get_if<Plane>(&surface.geometry))
      plane->compositing_offset = compositing_offset_for(surface, compositing_planes);
    surface.materials.reserve(source.materials.size());
    for (const auto &slot : source.materials) {
      if (const auto *diffuse = std::get_if<smodel::Diffuse>(&slot))
        surface.materials.push_back(
            {Material::Kind::Diffuse,
             opaque_rgb(diffuse->reflectance.evaluate())});
      else
        surface.materials.push_back(
            {Material::Kind::Emission,
             opaque_rgb(std::get<smodel::Emission>(slot).radiance.evaluate())});
    }
    scene.surfaces.push_back(std::move(surface));
  }
  scene.lights.reserve(prepared.lights.size());
  for (const auto &source : prepared.lights) {
    if (source.present && !source.present->evaluate())
      continue;
    const auto placement = source.world_from_local.evaluate();
    require_affine(placement);
    scene.lights.push_back(
        {placement.translation_part(), rgb(source.light.intensity.evaluate())});
  }
  return scene;
}
} // namespace cpu
} // namespace render
