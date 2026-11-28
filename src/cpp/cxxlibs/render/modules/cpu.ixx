module;
#include <cmath>
#include <cstddef>
#include <optional>
#include <variant>
#include <vector>

module render:cpu;
import :scene;
import gfx;
import math;
import smodel;

namespace render::cpu {
struct Ray {
  math::Vec3 origin, direction;

  // Parameter t is a distance only when direction has unit length.
  math::Vec3 at(double t) const { return origin + direction * t; }
};
struct Interval {
  // Ray hits include min and exclude max.
  double min, max;
};
struct Material {
  enum class Kind { Diffuse, Emission };
  Kind kind;
  math::Vec3 color;
};

enum class Outline { Rectangle, Ellipse };
struct RasterImage {
  gfx::Image<RenderTarget::encoding> image;
  // Per axis, so an image can be stretched to fill a frame.
  math::Vec2 pixels_per_unit;
};
// A flat patch in its frame's local XY plane: a rectangle, a disk or a Typst page.
struct Drawing {
  smodel::Frame frame;
  Outline outline = Outline::Rectangle;
  std::optional<RasterImage> texture;
};

// prepare's output. The expressions stay live; evaluate_scene samples them once per frame.
struct LoweredSurface {
  math::Expr<smodel::Transform> world_from_local;
  std::variant<smodel::SdfRenderDesc, math::Expr<Drawing>> geometry;
  std::vector<smodel::Material> materials;
  // prepare folds a sphere's radius into this: a nonpositive radius hides it.
  math::Expr<bool> present{true};
};
struct LoweredLight {
  math::Expr<smodel::Transform> world_from_local;
  smodel::PointLightDesc light;
  math::Expr<bool> present{true};
};
struct LoweredScene {
  std::vector<LoweredSurface> surfaces;
  // prepare adds smodel::default_light() here when the scene authors no light.
  std::vector<LoweredLight> lights;
};

// Geometry kinds, in their surface's local space. Each kind provides
//   std::optional<LocalHit> intersect(const Kind &, const Ray &local, Interval);
//   math::Vec3 local_normal(const Kind &, const math::Vec3 &point);
// A Field also chooses its material slot; the other kinds use slot zero.
struct Plane {
  smodel::Rect bounds;
  Outline outline;
  std::optional<RasterImage> texture;
};
struct Field {
  // LoweredScene owns the SDF and the coordinate Params that sampling writes.
  smodel::SdfRenderDesc *sdf;
  smodel::MarchSettings march;
};
using Geometry = std::variant<Plane, Field>;

struct LocalHit {
  // The incoming ray's parameter, which its image in local space shares.
  double t;
  math::Vec3 point;
  RenderTarget::color_type tint{1, 1, 1, 1};
  // How far point may lie from the surface, on either side, in local units.
  double tolerance = 0;

  double coverage() const { return tint[3]; }
};

std::optional<LocalHit> intersect(const Plane &plane, const Ray &local, Interval interval);
std::optional<LocalHit> intersect(const Field &field, const Ray &local, Interval interval);
math::Vec3 local_normal(const Plane &plane, const math::Vec3 &point);
math::Vec3 local_normal(const Field &field, const math::Vec3 &point);
std::size_t material_slot(const Field &field, const math::Vec3 &point);

struct Surface {
  Geometry geometry;
  math::Vec3 world_origin;
  math::Matrix<double, 3, 3> world_from_local, local_from_world;
  std::vector<Material> materials;
};
struct PointLight {
  math::Vec3 position, intensity;
};
// Surfaces and lights evaluated at the current animation time.
struct RenderScene {
  std::vector<Surface> surfaces;
  std::vector<PointLight> lights;
};

struct CameraRays {
  // The ray through raster (0, 0), the image's top-left corner.
  Ray corner;
  math::Vec3 pixel_right, pixel_down;
  Interval clip;
  bool perspective;

  // Raster coordinates in pixels: x right and y down from the top-left corner.
  Ray at(const math::Vec2 &raster) const {
    const auto step = pixel_right * raster[0] + pixel_down * raster[1];
    return perspective ? Ray{corner.origin, corner.direction + step}
                       : Ray{corner.origin + step, corner.direction};
  }
};
struct Intersection {
  const Surface *surface;
  LocalHit local;
};
struct ShadingPoint {
  math::Vec3 point;
  math::Vec3 normal;
  math::Vec3 shadow_origin;
  Material material;
};

inline double length(const math::Vec3 &v) {
  return std::hypot(v[0], v[1], v[2]);
}

void require_affine(const smodel::Transform &transform);
// Rejects an invalid camera once per frame, so rays need no per-sample checks.
CameraRays camera_rays(const smodel::Camera3D &camera, std::size_t width, std::size_t height);
// Throws std::invalid_argument unless every setting is in its documented range.
void require_valid(const smodel::MarchSettings &march);
RenderScene evaluate_scene(LoweredScene &lowered, const smodel::MarchSettings &march);
math::Expr<Drawing> prepare_typst(const smodel::TypstDesc &document);
// Sorts hits front to back. Within a layer of nearly equal depths, the first surface added is in front.
void collect_intersections(const RenderScene &scene, const Ray &ray, Interval clip,
                           std::vector<Intersection> &hits);
ShadingPoint shading_point(const Intersection &hit, const Ray &ray);
// The unblocked share of the segment from a shading point to a light.
double transmittance(const RenderScene &scene, const ShadingPoint &from, const math::Vec3 &light);
} // namespace render::cpu
