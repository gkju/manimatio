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
};
struct Surface {
  // SDF coordinate Params belong to the prepared scene; planes are fixed for a
  // frame.
  using Field = std::reference_wrapper<smodel::SdfRenderDesc>;
  std::variant<Plane, Field> geometry;
  math::Vec3 world_origin;
  // Linear maps between the surface axes and world axes.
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
  double min, max;
};
struct CameraRays {
  Ray center;
  math::Vec3 pixel_right, pixel_up;
  Interval clip;
  bool perspective;

  // Pixel offsets shift the origin of an orthographic ray, or the direction
  // of a perspective ray. Its parameter always measures camera-local depth.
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
  double t;
  math::Vec3 local_point;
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

// Object and camera placements use affine frames in the CPU renderer.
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
