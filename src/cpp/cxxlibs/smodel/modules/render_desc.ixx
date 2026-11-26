module;

#include <cstddef>
#include <optional>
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
// Exact fields give the signed distance to the nearest surface in object space.
// An estimate can be a conservative bound or a heuristic.
enum class SDFKind { Estimate, Exact };

struct SdfRenderDesc {
  math::Expr<double> expr;
  SDFKind kind = SDFKind::Estimate;
  // The field owns its local sampling coordinates independently of animation.
  math::Param<double> x, y, z;
  // A compound field can select a material at the hit point.
  std::optional<math::Expr<std::size_t>> material_slot;
};

// The builder gets Expr handles. The renderer keeps the writable coordinate
// Params.
template <typename F>
SdfRenderDesc make_sdf(F &&distance, SDFKind kind = SDFKind::Estimate) {
  math::Param<double> x, y, z;
  auto expr = std::forward<F>(distance)(
      math::Expr<double>{x}, math::Expr<double>{y}, math::Expr<double>{z});
  return {std::move(expr), kind, std::move(x), std::move(y), std::move(z), {}};
}

struct SphereDesc {
  math::Expr<double> radius{1.0};
};

inline SdfRenderDesc to_sdf(const SphereDesc &sphere) {
  return make_sdf(
      [&](const auto &x, const auto &y, const auto &z) {
        return math::hypot(math::hypot(x, y), z) - sphere.radius;
      },
      SDFKind::Exact);
}

// A finite surface in the object's local XY plane.
struct RectangleDesc {
  Rect rect;
};

// Drawings use the object's front frame: right is +X and up is +Z.
struct DiskDesc {
  math::Expr<double> radius{1.0};
};

struct TypstDesc {
  math::Expr<gfx::TypstSource> source;
  Rect frame;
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

using RenderDescription = std::variant<SurfaceDesc, PointLightDesc>;
template <> struct CapabilityTraits<RenderDescription> {
  using value_type = RenderDescription;
  static constexpr std::string_view name = "smodel.render_description";
  static constexpr auto core = CoreCapability::RenderDescription;
};
} // namespace smodel
