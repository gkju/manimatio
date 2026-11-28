module;
#include <cstddef>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <vector>

export module render:scene;
import gfx;
import math;
import smodel;

namespace render::cpu {
struct LoweredScene;
}

export namespace render {
using RenderTarget = gfx::Framebuffer<gfx::encodings::ACEScg.with_alpha(
    gfx::AlphaMode::PremultipliedLinear)>;

inline RenderTarget make_render_target(const smodel::RenderOptions &options = {}) {
  if (options.width == 0 || options.height == 0)
    throw std::invalid_argument("A frame needs positive width and height");
  return {options.width, options.height};
}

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

class PreparedScene;
// Prepare again after adding objects, reparenting them, or replacing their expressions.
PreparedScene prepare(const smodel::Scene &scene);

void render_frame(PreparedScene &scene, const smodel::Camera3D &camera, RenderTarget &target,
                  const PixelPattern &pattern, const smodel::MarchSettings &march = {});

// A scene lowered for the CPU renderer. It keeps the scene's expressions, so each
// render_frame sees the current Param values. Only prepare builds one.
class PreparedScene {
public:
  PreparedScene(PreparedScene &&) noexcept;
  PreparedScene &operator=(PreparedScene &&) noexcept;
  ~PreparedScene();

private:
  explicit PreparedScene(cpu::LoweredScene lowered);
  // LoweredScene is defined in :cpu, which imports this partition, so it is boxed to keep
  // the CPU representation out of this interface.
  std::unique_ptr<cpu::LoweredScene> lowered;

  friend PreparedScene prepare(const smodel::Scene &scene);
  friend void render_frame(PreparedScene &scene, const smodel::Camera3D &camera,
                           RenderTarget &target, const PixelPattern &pattern,
                           const smodel::MarchSettings &march);
};

// EXR stores scene-linear RGBA. PNG shows the frame over a dark background in sRGB.
void write_frame(const std::filesystem::path &file, const RenderTarget &frame);

// Each entry point prepares the scene once and checks a destination before tracing into it.
// The still uses the current playhead.
void render_still(const smodel::Scene &scene, const std::filesystem::path &file,
                  const smodel::RenderOptions &options = {});
// Write frame-000000.exr onwards and return the number of frames written.
std::size_t render_frames(const smodel::Scene &scene, smodel::Animator &animator,
                          const std::filesystem::path &directory,
                          const smodel::RenderOptions &options = {});
} // namespace render
