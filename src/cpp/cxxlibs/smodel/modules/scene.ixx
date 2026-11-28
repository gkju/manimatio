module;

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <filesystem>
#include <format>
#include <memory>
#include <optional>
#include <stdexcept>
#include <stduuid/uuid.h>
#include <unordered_map>
#include <utility>
#include <vector>

export module smodel:scene;
export import :animation;
export import math;
import gfx;
import :obj;
import :sobj;
import :sobj.primitives;
import :sobj.typst;
import :render_desc;
import :spatial;

export namespace smodel {
struct RenderOptions {
  std::size_t width = 1920, height = 1080;
  std::size_t samples_per_axis = 4; // A 4×4 grid traces 16 camera rays per pixel.
  double fps = 24;
};

inline Camera3D default_camera() {
  return {front_frame({{}, math::Vec2{{6, 4.5}}}, math::Vec3{{0, -10, 0}}),
          OrthographicProjection{}};
}

// From about 8.4 units away, an intensity of 150 shades a default Diffuse at the
// origin, facing the default camera, to roughly 0.4 scene-linear.
inline std::pair<Transform, PointLightDesc> default_light() {
  return {Transform::translation(-3.0, -6.0, 5.0), {SceneColor{150, 150, 150}}};
}

class Scene {
public:
  std::vector<std::shared_ptr<SObj>> objects;
  math::Expr<std::optional<Camera3D>> camera{std::optional<Camera3D>{}};
  bool use_default_light = true;
  std::unordered_map<uuids::uuid, math::Expr<bool>> presence;

  Camera3D resolved_camera() const {
    if (auto current = camera.evaluate())
      return *current;
    return default_camera();
  }

  // Membership is per scene. The object keeps its identity and parent.
  template <std::derived_from<SObj> T>
  std::shared_ptr<T> add(std::shared_ptr<T> object) {
    if (!object)
      throw std::invalid_argument("Cannot add a null scene object");
    if (std::find(objects.begin(), objects.end(), object) == objects.end())
      objects.push_back(object);
    presence.erase(object->get_id());
    return object;
  }
  std::shared_ptr<SObj> add(SceneOverlay overlay) {
    const auto &object = overlay.object;
    if (!object)
      throw std::invalid_argument("Cannot overlay a null scene object");
    if (std::find(objects.begin(), objects.end(), object) == objects.end()) {
      presence.insert_or_assign(object->get_id(), std::move(overlay.present));
      objects.push_back(object);
    } else if (auto it = presence.find(object->get_id()); it != presence.end())
      it->second = math::select(it->second, true, overlay.present);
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

  auto AddCircle(math::Expr<double> radius = 1.0) {
    return add<Circle>(std::move(radius));
  }
  auto AddSphere(math::Expr<double> radius = 1.0) {
    return add<Surface>(SphereDesc{std::move(radius)});
  }
  auto AddPointLight(PointLightDesc light = {}) {
    return add<PointLight>(std::move(light));
  }
  template <typename... Args>
    requires std::constructible_from<TypstObj, Args...>
  auto AddTypst(Args &&...args) {
    return add<TypstObj>(std::forward<Args>(args)...);
  }

  template <typename... Args>
    requires(sizeof...(Args) > 0)
  auto AddTypst(std::format_string<math::expr_value_t<Args>...> pattern,
                const Args &...args) {
    return add<TypstObj>(gfx::typst(pattern, args...));
  }

  void renderFrame(const std::filesystem::path &file,
                   const RenderOptions &options = {}) const;
  // Write frame-000000.exr onwards and return the number of frames written.
  std::size_t renderFrames(Animator &animator,
                           const std::filesystem::path &directory,
                           const RenderOptions &options = {}) const;
};
} // namespace smodel
