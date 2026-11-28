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
    // prepare folds a sphere's radius into this: a nonpositive radius hides it.
    math::Expr<bool> present{true};
  };
  struct PointLight {
    uuids::uuid id;
    math::Expr<smodel::Transform> world_from_local;
    smodel::PointLightDesc light;
    math::Expr<bool> present{true};
  };
  std::vector<Surface> surfaces;
  // prepare adds smodel::default_light() here when the scene authors no light.
  std::vector<PointLight> lights;
};

// Sample offsets in [0,1)^2 from a pixel's top-left corner, y down, equally weighted.
// The tile repeats every `period` pixels: pixel (row, col) uses
// cells[(row % period) * period + col % period].
struct PixelPattern {
  std::size_t period = 1;
  std::vector<std::vector<math::Vec2>> cells;

  const std::vector<math::Vec2> &at(std::size_t row, std::size_t col) const {
    return cells[(row % period) * period + col % period];
  }
};

// One sample in each cell of an n-by-n grid, with no two sharing an x or a y.
// Diagonal neighbours share the grid and adjacent pixels mirror its x, a 2-by-2 tile.
// One sample per axis gives the pixel centre; zero throws.
PixelPattern stratified_pattern(std::size_t samples_per_axis);

// Prepare again after adding objects, reparenting them, or replacing their expressions.
PreparedScene prepare(const smodel::Scene &scene);

void render_frame(PreparedScene &scene, const smodel::Camera3D &camera, RenderTarget &target,
                  const PixelPattern &pattern);

// Check the destination and create its parent directories before tracing.
void prepare_frame_path(const std::filesystem::path &file);

// EXR stores scene-linear RGBA. PNG shows the frame over a dark background in sRGB.
void write_frame(const std::filesystem::path &file, const RenderTarget &frame);
} // namespace render
