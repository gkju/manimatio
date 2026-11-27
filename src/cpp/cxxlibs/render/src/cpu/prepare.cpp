module;
#include <cmath>
#include <functional>
#include <memory>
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
PreparedScene prepare(const smodel::Scene &scene) {
  PreparedScene prepared;
  prepared.use_default_light = scene.use_default_light;
  for (const auto &object : scene.objects) {
    if (!object)
      throw std::invalid_argument("Scene contains a null object");
    auto description = object->get_capability<smodel::RenderDescription>();
    if (!description)
      continue;
    auto placement =
        smodel::nearest_world_transform(object).value_or(smodel::Transform{});
    if (auto *surface = std::get_if<smodel::SurfaceDesc>(&*description)) {
      if (surface->materials.empty())
        throw std::invalid_argument("A surface needs a material in slot zero");
      auto geometry = std::visit(
          [](auto &shape) -> PreparedScene::Geometry {
            using Shape = std::decay_t<decltype(shape)>;
            if constexpr (std::is_same_v<Shape, smodel::SphereDesc>)
              return smodel::to_sdf(shape);
            else if constexpr (std::is_same_v<Shape, smodel::TypstDesc>)
              return cpu::prepare_typst(shape);
            else
              return std::move(shape);
          },
          surface->geometry);
      prepared.surfaces.push_back({object->get_id(), std::move(placement),
                                   std::move(geometry),
                                   std::move(surface->materials)});
    } else {
      prepared.lights.push_back(
          {object->get_id(), std::move(placement),
           std::get<smodel::PointLightDesc>(*description)});
    }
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

static bool collapses_to_point(const math::Matrix<double, 3, 3> &linear) {
  for (std::size_t row = 0; row < 3; ++row)
    for (std::size_t column = 0; column < 3; ++column)
      if (linear[row, column] != 0)
        return false;
  return true;
}

RenderScene evaluate_scene(PreparedScene &prepared) {
  RenderScene scene;
  scene.surfaces.reserve(prepared.surfaces.size());
  for (auto &source : prepared.surfaces) {
    auto placement = source.world_from_local.evaluate();
    Surface surface{};
    if (auto *field = std::get_if<smodel::SdfRenderDesc>(&source.geometry)) {
      surface.geometry = std::ref(*field);
    } else {
      Plane plane;
      if (const auto *rectangle =
              std::get_if<smodel::RectangleDesc>(&source.geometry)) {
        plane.bounds = rectangle->rect;
      } else if (const auto *disk =
                     std::get_if<smodel::DiskDesc>(&source.geometry)) {
        const double radius = disk->radius.evaluate();
        plane.disk_radius = radius;
        plane.bounds.size = math::Vec2{{2 * radius, 2 * radius}};
        // A drawing faces forward in XZ. The plane intersector works in XY.
        placement = placement * smodel::front_frame().transform;
      } else {
        auto page =
            std::get<math::Expr<PreparedScene::RasterPage>>(source.geometry)
                .evaluate();
        plane.bounds = page.frame.rect;
        if (page.image.width() == 0 || page.image.height() == 0 ||
            plane.bounds.size[0] == 0 || plane.bounds.size[1] == 0)
          continue;
        placement = placement * page.frame.transform;
        plane.texture.emplace(std::move(page));
      }
      const auto &rect = plane.bounds;
      for (std::size_t axis = 0; axis < 2; ++axis)
        if (!std::isfinite(rect.center[axis]) ||
            !std::isfinite(rect.size[axis]) || rect.size[axis] < 0)
          throw std::invalid_argument(
              "Plane bounds must be finite and nonnegative");
      if (rect.size[0] == 0 || rect.size[1] == 0)
        continue;
      surface.geometry = std::move(plane);
    }
    require_affine(placement);
    surface.world_origin = placement.translation_part();
    surface.world_from_local = placement.linear_part();
    if (collapses_to_point(surface.world_from_local))
      continue;
    surface.local_from_world = math::inverse(surface.world_from_local);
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
    const auto placement = source.world_from_local.evaluate();
    require_affine(placement);
    scene.lights.push_back(
        {placement.translation_part(), rgb(source.light.intensity.evaluate())});
  }
  if (scene.lights.empty() && prepared.use_default_light)
    scene.lights.push_back(
        {math::Vec3{{-3, -6, 5}}, math::Vec3{{150, 150, 150}}});
  return scene;
}
} // namespace cpu
} // namespace render
