module;

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <filesystem>
#include <format>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

export module smodel:scene;
import gfx;
import math;
import :animation;
import :obj;
import :sobj;
import :sobj.primitives;
import :sobj.typst;
import :render_desc;
import :spatial;

export namespace smodel {
// Sphere tracing through SDF surfaces. The defaults suit the snippets' scenes.
struct MarchSettings {
  // A field sample with |f| at most this, in the object's local units, is a hit. It is also
  // the finite-difference step for normals, and shadow rays start 4x this off the surface.
  double hit_tolerance = 1e-4;
  // A ray that takes more steps than this through one field misses it.
  std::size_t max_steps = 192;
  // Each step advances this fraction of |f|, in (0, 1]. Lower it for fields whose value can
  // overstate the distance, such as blends or non-uniformly scaled SDFs.
  double step_fraction = 1;
};

struct RenderOptions {
  std::size_t width = 1920, height = 1080;
  std::size_t samples_per_axis = 4; // A 4×4 grid traces 16 camera rays per pixel.
  double fps = 24;
  MarchSettings march;
};

inline Camera3D default_camera() {
  return {front_frame({{}, math::Vec2{{8, 4.5}}}, math::Vec3{{0, -10, 0}}),
          OrthographicProjection{}};
}

// From about 8.4 units away, an intensity of 150 shades a default Diffuse at the
// origin, facing the default camera, to roughly 0.4 scene-linear.
inline std::pair<Transform, PointLightDesc> default_light() {
  return {Transform::translation(-3.0, -6.0, 5.0), {SceneColor{150, 150, 150}}};
}

// Presence gates drawing only: a hidden light still counts as authored, so it keeps
// the default light off.
struct SceneMember {
  std::shared_ptr<SObj> object;
  math::Expr<bool> present;

  template <std::derived_from<SObj> T>
  SceneMember(std::shared_ptr<T> object, math::Expr<bool> present = true)
      : object(std::move(object)), present(std::move(present)) {
    if (!this->object)
      throw std::invalid_argument("Cannot add a null scene object");
  }
};

class Scene {
  SceneMember *find(const std::shared_ptr<SObj> &object) {
    const auto it = std::ranges::find(members, object, &SceneMember::object);
    return it == members.end() ? nullptr : &*it;
  }

public:
  std::vector<SceneMember> members;
  math::Expr<Camera3D> camera{default_camera()};
  bool use_default_light = true;

  // Membership is per scene. The object keeps its identity and parent.
  template <std::derived_from<SObj> T>
  std::shared_ptr<T> add(std::shared_ptr<T> object) {
    if (auto *member = find(object))
      member->present = true;
    else
      members.emplace_back(object);
    return object;
  }
  // A member added again is present whenever any of its additions is.
  template <std::derived_from<SObj> T>
  std::shared_ptr<T> add(std::shared_ptr<T> object, math::Expr<bool> present) {
    if (auto *member = find(object))
      member->present = math::select(member->present, true, std::move(present));
    else
      members.emplace_back(object, std::move(present));
    return object;
  }
  template <std::derived_from<SObj> T>
  std::shared_ptr<T> add(const Obj<T> &object) {
    return add(object.get_shared());
  }
  template <std::derived_from<SObj> T, typename... Args>
    requires std::constructible_from<T, Args...>
  std::shared_ptr<T> add(Args &&...args) {
    return add(std::make_shared<T>(std::forward<Args>(args)...));
  }

  auto add_circle(math::Expr<double> radius = 1.0) {
    return add<Circle>(std::move(radius));
  }
  auto add_sphere(math::Expr<double> radius = 1.0) {
    return add<Surface>(SphereDesc{std::move(radius)});
  }
  auto add_point_light(PointLightDesc light = {}) {
    return add<PointLight>(std::move(light));
  }
  template <typename... Args>
    requires std::constructible_from<TypstObj, Args...>
  auto add_typst(Args &&...args) {
    return add<TypstObj>(std::forward<Args>(args)...);
  }

  template <typename... Args>
    requires(sizeof...(Args) > 0)
  auto add_typst(std::format_string<math::expr_value_t<Args>...> pattern,
                 const Args &...args) {
    return add<TypstObj>(gfx::typst(pattern, args...));
  }

  // The render library defines these: link it to call them.
  void render_still(const std::filesystem::path &file,
                    const RenderOptions &options = {}) const;
  // Write frame-000000.exr onwards and return the number of frames written.
  std::size_t render_frames(Animator &animator,
                            const std::filesystem::path &directory,
                            const RenderOptions &options = {}) const;
};
} // namespace smodel
