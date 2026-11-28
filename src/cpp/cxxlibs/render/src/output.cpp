module;
#include <OpenImageIO/imageio.h>
#include <OpenImageIO/strutil.h>
#include <cstddef>
#include <filesystem>
#include <format>
#include <limits>
#include <stdexcept>
#include <vector>

module render;
import :cpu;
import gfx;
import math;
import smodel;

namespace fs = std::filesystem;
namespace render {
namespace {
enum class FrameFormat { EXR, PNG };

FrameFormat frame_format(const fs::path &file) {
  const auto extension = file.extension().string();
  if (OIIO::Strutil::iequals(extension, ".exr"))
    return FrameFormat::EXR;
  if (OIIO::Strutil::iequals(extension, ".png"))
    return FrameFormat::PNG;
  throw std::invalid_argument("Frame output requires an .exr or .png file: " +
                              file.string());
}

void prepare_destination(const fs::path &file) {
  if (file.has_parent_path())
    fs::create_directories(file.parent_path());
  if (fs::is_directory(file))
    throw std::invalid_argument("Frame output path is a directory: " + file.string());
}

void write_image(const fs::path &file, const OIIO::ImageSpec &spec,
                 const std::vector<float> &rgba) {
  const auto path = file.string();
  auto output = OIIO::ImageOutput::create(path);
  if (!output)
    throw std::runtime_error(path + ": " + OIIO::geterror());
  if (!output->open(path, spec) ||
      !output->write_image(OIIO::TypeDesc::FLOAT, rgba.data()) ||
      !output->close())
    throw std::runtime_error(path + ": " + output->geterror());
}

OIIO::ImageSpec acescg_exr(int width, int height) {
  OIIO::ImageSpec exr(width, height, 4, OIIO::TypeDesc::FLOAT);
  exr.attribute("oiio:ColorSpace", "ACEScg");
  exr.attribute("colorInteropID", "lin_ap1_scene");
  constexpr float ap1_chromaticities[]{0.713f, 0.293f, 0.165f,   0.830f,
                                       0.128f, 0.044f, 0.32168f, 0.33767f};
  exr.attribute("chromaticities", OIIO::TypeDesc{OIIO::TypeDesc::FLOAT, 8},
                ap1_chromaticities);
  return exr;
}

OIIO::ImageSpec srgb_png(int width, int height) {
  OIIO::ImageSpec png(width, height, 4, OIIO::TypeDesc::UINT8);
  png.attribute("oiio:ColorSpace", "sRGB");
  return png;
}

std::vector<float> packed_rgba(const RenderTarget &frame) {
  std::vector<float> rgba;
  rgba.reserve(frame.pixels.size());
  for (std::size_t row = 0; row < frame.height(); ++row)
    for (std::size_t column = 0; column < frame.width(); ++column) {
      const auto pixel = frame[row, column];
      rgba.insert(rgba.end(), {pixel[0], pixel[1], pixel[2], pixel[3]});
    }
  return rgba;
}

void composite_over_backdrop(std::vector<float> &rgba) {
  constexpr math::Vec<float, 3> backdrop{{0.018f, 0.025f, 0.04f}};
  for (std::size_t pixel = 0; pixel < rgba.size(); pixel += 4) {
    const float uncovered = 1 - rgba[pixel + 3];
    for (std::size_t channel = 0; channel < 3; ++channel)
      rgba[pixel + channel] += uncovered * backdrop[channel];
    rgba[pixel + 3] = 1;
  }
}

// Fail before tracing a frame that could not be written.
void prepare_frame_path(const fs::path &file) {
  frame_format(file);
  prepare_destination(file);
}

void trace_to(const fs::path &file, PreparedScene &prepared, const smodel::Scene &scene,
              RenderTarget &target, const PixelPattern &pattern, const smodel::MarchSettings &march) {
  prepare_frame_path(file);
  render_frame(prepared, scene.camera.evaluate(), target, pattern, march);
  write_frame(file, target);
}
} // namespace

void write_frame(const fs::path &file, const RenderTarget &frame) {
  const auto format = frame_format(file);
  constexpr auto max_dimension = std::numeric_limits<int>::max();
  if (frame.width() == 0 || frame.height() == 0 ||
      frame.width() > max_dimension || frame.height() > max_dimension)
    throw std::invalid_argument("Invalid output image dimensions");
  prepare_destination(file);

  const auto width = static_cast<int>(frame.width()), height = static_cast<int>(frame.height());
  auto rgba = packed_rgba(frame);
  if (format == FrameFormat::EXR) {
    write_image(file, acescg_exr(width, height), rgba);
    return;
  }
  // Composite over the backdrop in scene space before applying the display view.
  composite_over_backdrop(rgba);
  gfx::apply_srgb_display_view(rgba, frame.width(), frame.height());
  write_image(file, srgb_png(width, height), rgba);
}

// The entry points check their options before prepare, which can compile documents.
void render_still(const smodel::Scene &scene, const fs::path &file,
                  const smodel::RenderOptions &options) {
  // trace_to repeats this cheap check; doing it first keeps a bad path from paying for prepare.
  prepare_frame_path(file);
  auto target = make_render_target(options);
  const auto pattern = stratified_pattern(options.samples_per_axis);
  cpu::require_valid(options.march);
  auto prepared = prepare(scene);
  trace_to(file, prepared, scene, target, pattern, options.march);
}

std::size_t render_frames(const smodel::Scene &scene, smodel::Animator &animator,
                          const fs::path &directory, const smodel::RenderOptions &options) {
  auto target = make_render_target(options);
  const auto pattern = stratified_pattern(options.samples_per_axis);
  cpu::require_valid(options.march);
  auto prepared = prepare(scene);
  return animator.for_each_frame(options.fps, [&](std::size_t index) {
    trace_to(directory / std::format("frame-{:06}.exr", index), prepared, scene, target, pattern,
             options.march);
  });
}
} // namespace render
