module;
#include <algorithm>
#include <cmath>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

module render;
import :cpu;
import math;
import smodel;

namespace render {
namespace {
// Animated extents may pass through zero, so a nonpositive one hides the surface for that frame.
bool positive_extent(double extent) {
  if (!std::isfinite(extent))
    throw std::invalid_argument("Surface extents must be finite");
  return extent > 0;
}

// Group items share the object's presence, so a sphere folds its radius into its own copy.
// select is lazy, so a surface hidden by its presence never evaluates its radius.
math::Expr<bool> shown(const smodel::render_desc_t &shape, const math::Expr<bool> &present) {
  if (const auto *sphere = std::get_if<smodel::SphereDesc>(&shape))
    return math::select(present, math::apply(positive_extent, sphere->radius), false);
  return present;
}

void require_bounds(const smodel::Rect &rect) {
  for (std::size_t axis = 0; axis < 2; ++axis)
    if (!std::isfinite(rect.center[axis]) || !std::isfinite(rect.size[axis]) || rect.size[axis] < 0)
      throw std::invalid_argument("Plane bounds must be finite and nonnegative");
}

// Each smodel geometry kind lowers to a field or a drawing here; shown() adds a sphere's
// radius to its presence.
using LoweredGeometry = decltype(cpu::LoweredSurface::geometry);

LoweredGeometry lower(smodel::SdfRenderDesc &&field) { return std::move(field); }

LoweredGeometry lower(smodel::SphereDesc &&sphere) { return smodel::to_sdf(sphere); }

LoweredGeometry lower(smodel::RectangleDesc &&rectangle) {
  require_bounds(rectangle.rect);
  return math::Expr<cpu::Drawing>{cpu::Drawing{{rectangle.rect}}};
}

LoweredGeometry lower(smodel::DiskDesc &&disk) {
  return math::apply(
      [](double radius) {
        // A disk faces forward in XZ. Drawings lie in their frame's XY plane.
        return cpu::Drawing{smodel::front_frame({{}, math::Vec2{{2 * radius, 2 * radius}}}),
                            cpu::Outline::Ellipse};
      },
      disk.radius);
}

LoweredGeometry lower(smodel::TypstDesc &&document) { return cpu::prepare_typst(document); }
} // namespace

PreparedScene::PreparedScene(cpu::LoweredScene lowered)
    : lowered(std::make_unique<cpu::LoweredScene>(std::move(lowered))) {}
PreparedScene::PreparedScene(PreparedScene &&) noexcept = default;
PreparedScene &PreparedScene::operator=(PreparedScene &&) noexcept = default;
PreparedScene::~PreparedScene() = default;

PreparedScene prepare(const smodel::Scene &scene) {
  cpu::LoweredScene lowered;
  for (const auto &object : scene.objects) {
    if (!object)
      throw std::invalid_argument("Scene contains a null object");
    auto description = object->get_capability<smodel::RenderDescription>();
    if (!description)
      continue;
    auto placement =
        smodel::nearest_world_transform(object).value_or(smodel::Transform{});
    math::Expr<bool> present{true};
    if (auto it = scene.presence.find(object->get_id()); it != scene.presence.end())
      present = it->second;
    auto add_surface = [&](math::Expr<smodel::Transform> world, smodel::SurfaceDesc &surface) {
      if (surface.materials.empty())
        throw std::invalid_argument("A surface needs a material in slot zero");
      auto surface_present = shown(surface.geometry, present);
      auto geometry = std::visit([](auto &shape) { return lower(std::move(shape)); }, surface.geometry);
      lowered.surfaces.push_back({std::move(world), std::move(geometry),
                                  std::move(surface.materials), std::move(surface_present)});
    };
    if (auto *surface = std::get_if<smodel::SurfaceDesc>(&*description)) {
      add_surface(placement, *surface);
    } else if (auto *group = std::get_if<std::vector<smodel::PlacedSurfaceDesc>>(&*description)) {
      for (auto &item : *group)
        add_surface(placement * item.placement, item.surface);
    } else {
      lowered.lights.push_back(
          {std::move(placement), std::get<smodel::PointLightDesc>(*description), present});
    }
  }
  // Authored lights count even while presence hides them, so lighting cannot jump at a clip boundary.
  if (lowered.lights.empty() && scene.use_default_light) {
    auto [placement, light] = smodel::default_light();
    lowered.lights.push_back({std::move(placement), std::move(light)});
  }
  return PreparedScene{std::move(lowered)};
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

static std::vector<Material> evaluate_materials(const std::vector<smodel::Material> &slots) {
  std::vector<Material> materials;
  materials.reserve(slots.size());
  for (const auto &slot : slots) {
    if (const auto *diffuse = std::get_if<smodel::Diffuse>(&slot))
      materials.push_back({Material::Kind::Diffuse, opaque_rgb(diffuse->reflectance.evaluate())});
    else
      materials.push_back({Material::Kind::Emission,
                           opaque_rgb(std::get<smodel::Emission>(slot).radiance.evaluate())});
  }
  return materials;
}

static std::optional<Surface> place(Geometry geometry, const smodel::Transform &world) {
  Surface surface{std::move(geometry), world.translation_part(), world.linear_part()};
  if (std::holds_alternative<Plane>(surface.geometry) && !replace_normal_axis(surface.world_from_local))
    return std::nullopt;
  try {
    surface.local_from_world = math::inverse(surface.world_from_local);
  } catch (const std::domain_error &) {
    // The placement is finite and affine, so an axis has collapsed and there is nothing to draw.
    return std::nullopt;
  }
  return surface;
}

static std::optional<Surface> evaluate_surface(LoweredSurface &source) {
  if (!source.present.evaluate())
    return std::nullopt;
  const auto placement = source.world_from_local.evaluate();
  require_affine(placement);
  std::optional<Surface> surface;
  if (auto *field = std::get_if<smodel::SdfRenderDesc>(&source.geometry)) {
    surface = place(Field{field}, placement);
  } else {
    auto drawing = std::get<math::Expr<Drawing>>(source.geometry).evaluate();
    if (!has_area(drawing.frame.rect))
      return std::nullopt;
    // Lowering builds frames from validated layouts, so only the authored placement needs checking.
    surface = place(Plane{drawing.frame.rect, drawing.outline, std::move(drawing.texture)},
                    placement * drawing.frame.transform);
  }
  if (surface)
    surface->materials = evaluate_materials(source.materials);
  return surface;
}

RenderScene evaluate_scene(LoweredScene &lowered) {
  RenderScene scene;
  scene.surfaces.reserve(lowered.surfaces.size());
  for (auto &source : lowered.surfaces)
    if (auto surface = evaluate_surface(source))
      scene.surfaces.push_back(std::move(*surface));
  scene.lights.reserve(lowered.lights.size());
  for (const auto &source : lowered.lights) {
    if (!source.present.evaluate())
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
