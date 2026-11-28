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
    // Pixels per inch of the original page. Omit to fit the image to the frame.
    std::optional<float> dpi;
  };
  using Geometry = std::variant<smodel::SdfRenderDesc, smodel::RectangleDesc,
                                smodel::DiskDesc, math::Expr<RasterPage>>;

  struct Surface {
    uuids::uuid id;
    math::Expr<smodel::Transform> world_from_local;
    Geometry geometry;
    std::vector<smodel::Material> materials;
    // Retain a native sphere's radius so an empty sphere can skip ray marching.
    std::optional<math::Expr<double>> sphere_radius;
    std::optional<math::Expr<bool>> present;
  };
  struct PointLight {
    uuids::uuid id;
    math::Expr<smodel::Transform> world_from_local;
    smodel::PointLightDesc light;
    std::optional<math::Expr<bool>> present;
  };
  std::vector<Surface> surfaces;
  std::vector<PointLight> lights;
  bool use_default_light = false;
};

struct MarchSettings {
  // Surface hit tolerance in the object's local units.
  double hit_epsilon = 1e-4;
  // Maximum marching steps per ray through one SDF.
  std::size_t max_steps = 192;
  // Fraction of the estimated distance to march, in (0, 1]. Exact SDFs use the full distance.
  double step_fraction = 0.8;
};

// Prepare again after adding objects, reparenting them, or replacing their expressions.
PreparedScene prepare(const smodel::Scene &scene);

// With one sample per axis, each ray passes through the pixel center.
void render_frame(PreparedScene &scene, const smodel::Camera3D &camera, RenderTarget &target,
                  const MarchSettings &settings = {},
                  std::size_t samples_per_axis = smodel::RenderOptions{}.samples_per_axis);

// Check the destination and create its parent directories before tracing.
void prepare_frame_path(const std::filesystem::path &file);

// EXR stores scene-linear RGBA. PNG shows the frame over a dark background in sRGB.
void write_frame(const std::filesystem::path &file, const RenderTarget &frame);
} // namespace render
