module;
#include <cmath>
#include <cstddef>
#include <functional>
#include <optional>
#include <variant>
#include <vector>

module render:cpu;
import :scene;
import :rays;
import gfx;
import math;
import smodel;

namespace render::cpu {
struct Material {
  enum class Kind { Diffuse, Emission };
  Kind kind;
  math::Vec3 color;
};
// Coplanar drawings share one depth along each ray so their scene order breaks the tie.
struct CompositingOffset {
  math::Vec3 normal, world_origin, layout_offset;

  std::optional<double> ray_depth(const Ray &ray) const {
    const double denominator = math::matmul(normal, ray.direction);
    if (denominator == 0)
      return std::nullopt;
    const auto to_plane = (world_origin - ray.origin) + layout_offset;
    const double depth = math::matmul(normal, to_plane) / denominator;
    if (!std::isfinite(depth))
      return std::nullopt;
    return depth;
  }
};
struct Plane {
  struct Texture {
    gfx::Image<RenderTarget::encoding> image;
    math::Vec2 pixels_per_unit;

    explicit Texture(PreparedScene::RasterPage &&page);
    RenderTarget::color_type sample(const math::Vec2 &from_top_left) const;
  };
  smodel::Rect bounds;
  std::optional<double> disk_radius;
  std::optional<Texture> texture;
  CompositingOffset compositing_offset;
};
struct Surface {
  // PreparedScene owns the SDF and its coordinate Params.
  using Field = std::reference_wrapper<smodel::SdfRenderDesc>;
  std::variant<Plane, Field> geometry;
  math::Vec3 world_origin;
  // Keep the layout offset separate so a distant object's position cannot round it away.
  math::Vec3 layout_offset;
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

struct Interval {
  // Ray hits include min and exclude max.
  double min, max;
};
struct CameraRays {
  Ray center;
  math::Vec3 pixel_right, pixel_up;
  Interval clip;
  bool perspective;

  // Pixel offsets from the image center, with y increasing upward.
  Ray at(double x, double y) const {
    auto ray = center;
    auto &component = perspective ? ray.direction : ray.origin;
    for (std::size_t axis = 0; axis < 3; ++axis)
      component[axis] += x * pixel_right[axis] + y * pixel_up[axis];
    return ray;
  }
};
struct Intersection {
  const Surface *surface;
  double depth;
  math::Vec3 local_point;
  math::Vec3 local_normal{{0, 0, 1}};
  RenderTarget::color_type tint{1, 1, 1, 1};
  double coverage() const { return tint[3]; }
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
CameraRays camera_rays(const smodel::Camera3D &camera, double width,
                       double height);
std::vector<math::Vec2> pixel_samples(std::size_t samples_per_axis);
RenderScene evaluate_scene(PreparedScene &prepared);
math::Expr<PreparedScene::RasterPage> prepare_typst(const smodel::TypstDesc &document);
void collect_intersections(const RenderScene &scene, const Ray &ray, Interval interval,
                           const MarchSettings &settings,
                           std::vector<Intersection> &hits);
ShadingPoint shading_point(const Intersection &hit, const Ray &ray,
                           const MarchSettings &settings);
double visibility(const RenderScene &scene, const Ray &ray, Interval interval,
                  const MarchSettings &settings);
} // namespace render::cpu
