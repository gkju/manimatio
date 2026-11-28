module;

#include <cstddef>
#include <optional>
#include <stduuid/uuid.h>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

export module smodel:render_desc;

export import math;
import gfx;
import :sobj;
import :spatial;
import :layout;

export namespace smodel {
// The field is negative inside, in local units, and |expr| never exceeds the distance to the
// surface: the renderer steps by |expr|. A field whose gradient can reach L > 1 divides by L.
//
// The renderer writes x, y and z for every sample and re-evaluates expr, so it mutates this
// description's graph: frames that share a field must render one at a time.
struct SdfRenderDesc {
  math::Expr<double> expr;
  // The renderer sets these to the sample position in the object's local coordinates.
  math::Param<double> x, y, z;
  // Material index at the hit point. Omit to use slot zero.
  std::optional<math::Expr<std::size_t>> material_slot;

  SdfRenderDesc(math::Expr<double> expr, math::Param<double> x, math::Param<double> y,
                math::Param<double> z, std::optional<math::Expr<std::size_t>> material_slot = {})
      : expr(std::move(expr)), x(std::move(x)), y(std::move(y)), z(std::move(z)),
        material_slot(std::move(material_slot)) {}
};

// Call distance once to build the expression from local x, y and z.
template <typename F> SdfRenderDesc make_sdf(F &&distance) {
  math::Param<double> x, y, z;
  auto expr = std::forward<F>(distance)(
      math::Expr<double>{x}, math::Expr<double>{y}, math::Expr<double>{z});
  return {std::move(expr), std::move(x), std::move(y), std::move(z)};
}

struct SphereDesc {
  math::Expr<double> radius{1.0};
};

inline SdfRenderDesc to_sdf(const SphereDesc &sphere) {
  return make_sdf([&](const auto &x, const auto &y, const auto &z) {
    return math::hypot(math::hypot(x, y), z) - sphere.radius;
  });
}

// A finite surface in the object's local XY plane.
struct RectangleDesc {
  Rect rect;
};

// The disk lies in the local XZ plane, with +Z up.
struct DiskDesc {
  math::Expr<double> radius{1.0};
};

struct TypstDesc {
  math::Expr<gfx::TypstSource> source;
  Rect target_bounds;
  Layout layout;
};

using render_desc_t =
    std::variant<SdfRenderDesc, SphereDesc, RectangleDesc, DiskDesc, TypstDesc>;
using SceneColor = gfx::Color<gfx::encodings::ACEScg>;

struct Diffuse {
  math::Expr<SceneColor> reflectance{SceneColor{0.8f, 0.8f, 0.8f}};
};
struct Emission {
  math::Expr<SceneColor> radiance{SceneColor{1, 1, 1}};
};
using Material = std::variant<Diffuse, Emission>;

struct SurfaceDesc {
  render_desc_t geometry;
  std::vector<Material> materials{Diffuse{}};
};

// Isotropic radiant intensity in the scene's linear RGB working space.
struct PointLightDesc {
  math::Expr<SceneColor> intensity{SceneColor{1, 1, 1}};
};

struct PlacedSurfaceDesc {
  uuids::uuid id;
  math::Expr<Transform> placement;
  SurfaceDesc surface;
};

using RenderDescription = std::variant<SurfaceDesc, PointLightDesc, std::vector<PlacedSurfaceDesc>>;
template <> struct CapabilityTraits<RenderDescription> {
  using value_type = RenderDescription;
  static constexpr std::string_view name = "smodel.render_description";
  static constexpr auto core = CoreCapability::RenderDescription;
};
} // namespace smodel
