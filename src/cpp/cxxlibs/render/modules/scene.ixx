module;
#include <cstddef>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <stduuid/uuid.h>
#include <variant>
#include <vector>

export module render:scene;
import gfx;
import math;
import smodel;

export namespace render {
using RenderTarget = gfx::Framebuffer<gfx::encodings::ACEScg.with_alpha(
    gfx::AlphaMode::PremultipliedLinear)>;

inline RenderTarget make_render_target(const smodel::RenderOptions &options = {}) {
  if (options.width == 0 || options.height == 0)
    throw std::invalid_argument("A frame needs positive width and height");
  return {options.width, options.height};
}

struct PreparedScene {
  struct RasterPage {
    smodel::Frame frame;
    gfx::Image<RenderTarget::encoding> image;
    // An SVG raster can end in a partial texel. Plain images fill the frame.
    std::optional<float> dpi;
  };
  using Geometry = std::variant<smodel::SdfRenderDesc, smodel::RectangleDesc,
                                smodel::DiskDesc, math::Expr<RasterPage>>;

  struct Surface {
    uuids::uuid id;
    math::Expr<smodel::Transform> world_from_local;
    Geometry geometry;
    std::vector<smodel::Material> materials;
  };
  struct PointLight {
    uuids::uuid id;
    math::Expr<smodel::Transform> world_from_local;
    smodel::PointLightDesc light;
  };
  std::vector<Surface> surfaces;
  std::vector<PointLight> lights;
  bool use_default_light = false;
};

struct MarchSettings {
  // Distances and the normal difference interval are measured in object space.
  double hit_epsilon = 1e-4;
  std::size_t max_steps = 192;
  double estimate_step_scale = 0.8;
};

// Capture object descriptions and their current parent chains once per edit.
PreparedScene prepare(const smodel::Scene &scene);

// Trace samples_per_axis² rays per pixel. One ray samples the pixel center.
void render_frame(
    PreparedScene &scene, const smodel::Camera3D &camera, RenderTarget &target,
    const MarchSettings &settings = {},
    std::size_t samples_per_axis = smodel::RenderOptions{}.samples_per_axis);

// Check the destination and create its parent directories before tracing.
void prepare_frame_path(const std::filesystem::path &file);

// EXR retains scene-linear RGBA. PNG applies the sRGB display view over a
// backdrop.
void write_frame(const std::filesystem::path &file, const RenderTarget &frame);
} // namespace render
