module;
#include <OpenColorIO/OpenColorIO.h>
#include <OpenImageIO/imageio.h>
#include <OpenImageIO/strutil.h>
#include <cstddef>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <vector>

module render;
import gfx;
import math;

namespace fs = std::filesystem;
namespace OCIO = OCIO_NAMESPACE;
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
                 const float *rgba,
                 OIIO::stride_t pixel_stride = OIIO::AutoStride,
                 OIIO::stride_t row_stride = OIIO::AutoStride) {
  const auto path = file.string();
  auto output = OIIO::ImageOutput::create(path);
  if (!output)
    throw std::runtime_error(path + ": " + OIIO::geterror());
  if (!output->open(path, spec) ||
      !output->write_image(OIIO::TypeDesc::FLOAT, rgba, pixel_stride,
                           row_stride) ||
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

OCIO::ConstCPUProcessorRcPtr srgb_display_view() {
  const auto config =
      OCIO::Config::CreateFromBuiltinConfig(gfx::ocio_config_name);
  const char *display = "sRGB - Display";
  return config
      ->getProcessor("ACEScg", display, config->getDefaultView(display),
                     OCIO::TRANSFORM_DIR_FORWARD)
      ->getDefaultCPUProcessor();
}

// Composite over the backdrop in scene space before applying the display view.
void write_preview(const fs::path &file, const RenderTarget &frame) {
  constexpr math::Vec<float, 3> backdrop{{0.018f, 0.025f, 0.04f}};
  const auto pixels = frame.pixels.view();
  std::vector<float> preview(frame.pixels.size());
  auto output = preview.begin();
  for (std::size_t row = 0; row < frame.height(); ++row)
    for (std::size_t column = 0; column < frame.width(); ++column) {
      const float uncovered = 1 - pixels[row, column, 3];
      for (std::size_t channel = 0; channel < 3; ++channel)
        *output++ =
            pixels[row, column, channel] + uncovered * backdrop[channel];
      *output++ = 1;
    }
  OIIO::ImageSpec png(static_cast<int>(frame.width()),
                      static_cast<int>(frame.height()), 4,
                      OIIO::TypeDesc::UINT8);
  png.attribute("oiio:ColorSpace", "sRGB");
  OCIO::PackedImageDesc image(preview.data(), png.width, png.height, 4);
  static const auto display = srgb_display_view();
  display->apply(image);
  write_image(file, png, preview.data());
}

} // namespace

void prepare_frame_path(const fs::path &file) {
  frame_format(file);
  prepare_destination(file);
}

void write_frame(const fs::path &file, const RenderTarget &frame) {
  const auto format = frame_format(file);
  constexpr auto max_dimension = std::numeric_limits<int>::max();
  if (frame.width() == 0 || frame.height() == 0 ||
      frame.width() > max_dimension || frame.height() > max_dimension)
    throw std::invalid_argument("Invalid output image dimensions");
  prepare_destination(file);

  if (format == FrameFormat::PNG) {
    write_preview(file, frame);
    return;
  }
  const auto spec = acescg_exr(static_cast<int>(frame.width()),
                               static_cast<int>(frame.height()));
  const auto pixels = frame.pixels.view();
  if (pixels.stride(2) == 1) {
    write_image(file, spec, pixels.data_handle(),
                pixels.stride(1) * sizeof(float),
                pixels.stride(0) * sizeof(float));
  } else {
    // OpenImageIO accepts row and pixel strides, but channels must be adjacent.
    std::vector<float> packed;
    packed.reserve(frame.pixels.size());
    for (std::size_t row = 0; row < frame.height(); ++row)
      for (std::size_t col = 0; col < frame.width(); ++col)
        for (std::size_t c = 0; c < 4; ++c)
          packed.push_back(pixels[row, col, c]);
    write_image(file, spec, packed.data());
  }
}
} // namespace render
