module;

#include "rust_bridge/lib.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <string>
#include <utility>

export module gfx;

export import :color;
export import :image;
export import :raster_sdf;

export namespace gfx {

enum class TypstErrorStage { Compile, Rasterize, InvalidInput };

struct TypstError {
  TypstErrorStage stage = TypstErrorStage::Compile;
  std::string message;
};

template <typename T> using Result = std::expected<T, TypstError>;

struct PixelSize {
  std::uint32_t width = 0;
  std::uint32_t height = 0;
};

struct TypstMetrics {
  // Physical page size in Typst points (1/72 inch).
  double width_pt = 0.0;
  double height_pt = 0.0;

  [[nodiscard]] constexpr double width_in() const { return width_pt / 72.0; }
  [[nodiscard]] constexpr double height_in() const { return height_pt / 72.0; }

  [[nodiscard]] double aspect() const {
    return height_pt > 0.0 ? width_pt / height_pt : 0.0;
  }

  [[nodiscard]] PixelSize pixels_at(double dpi) const {
    return {ceil_to_u32(width_in() * dpi), ceil_to_u32(height_in() * dpi)};
  }

  [[nodiscard]] double dpi_for_width_px(double width_px) const {
    const double inches = width_in();
    return inches > 0.0 && width_px > 0.0 ? width_px / inches : 0.0;
  }

  [[nodiscard]] double dpi_for_height_px(double height_px) const {
    const double inches = height_in();
    return inches > 0.0 && height_px > 0.0 ? height_px / inches : 0.0;
  }

  [[nodiscard]] double dpi_for_fit_px(double width_px, double height_px) const {
    const double by_width = dpi_for_width_px(width_px);
    const double by_height = dpi_for_height_px(height_px);

    if (by_width <= 0.0) {
      return by_height;
    }
    if (by_height <= 0.0) {
      return by_width;
    }
    return std::min(by_width, by_height);
  }

private:
  [[nodiscard]] static std::uint32_t ceil_to_u32(double value) {
    if (!std::isfinite(value) || value <= 0.0) {
      return 0;
    }

    constexpr double max_u32 =
        static_cast<double>(std::numeric_limits<std::uint32_t>::max());
    return static_cast<std::uint32_t>(std::ceil(std::min(value, max_u32)));
  }
};

// SVG rasterization premultiplies encoded sRGB; all channels are in [0, 1].
using TypstRaster =
    Image<encodings::SRGB.with_alpha(AlphaMode::PremultipliedEncoded)>;

class TypstLayout {
  std::string svg_;
  TypstMetrics metrics_;

public:
  TypstLayout() = default;

  TypstLayout(std::string svg, TypstMetrics metrics)
      : svg_(std::move(svg)), metrics_(metrics) {}

  [[nodiscard]] const std::string &svg() const { return svg_; }
  [[nodiscard]] const TypstMetrics &metrics() const { return metrics_; }

  [[nodiscard]] Result<TypstRaster> rgba(float dpi) const {
    if (!std::isfinite(dpi) || dpi <= 0.0f) {
      return std::unexpected(TypstError{TypstErrorStage::InvalidInput,
                                        "DPI must be finite and positive"});
    }

    auto raw = ::rasterize_svg(svg_, dpi);
    auto raw_error = static_cast<std::string>(raw.error);
    if (!raw_error.empty()) {
      return std::unexpected(
          TypstError{TypstErrorStage::Rasterize, std::move(raw_error)});
    }

    Framebuffer<TypstRaster::encoding> frame(raw.width, raw.height);
    if (raw.data.size() != frame.pixels.size()) {
      return std::unexpected(
          TypstError{TypstErrorStage::Rasterize, "RGBA buffer size mismatch"});
    }
    auto *channel = frame.pixels.view().data_handle();
    for (std::size_t i = 0; i < raw.data.size(); ++i)
      *channel++ = raw.data.data()[i] / 255.0f;
    return std::move(frame).freeze();
  }
};

class TypstSource {
  std::string code_;
  float raster_dpi_ = 96.0f;

public:
  explicit TypstSource(std::string code) : code_(std::move(code)) {}

  TypstSource &dpi(float value) & {
    raster_dpi_ = value;
    return *this;
  }

  TypstSource dpi(float value) && {
    raster_dpi_ = value;
    return std::move(*this);
  }

  // Compile the first page to SVG, retaining its physical size.
  [[nodiscard]] Result<TypstLayout> layout() const {
    auto raw = ::layout_typst(code_);
    auto raw_error = static_cast<std::string>(raw.error);
    if (!raw_error.empty()) {
      return std::unexpected(
          TypstError{TypstErrorStage::Compile, std::move(raw_error)});
    }

    return TypstLayout(static_cast<std::string>(raw.svg),
                       TypstMetrics{raw.width_pt, raw.height_pt});
  }

  [[nodiscard]] Result<TypstRaster> rgba() const {
    auto laid_out = layout();
    if (!laid_out) {
      return std::unexpected(laid_out.error());
    }
    return laid_out->rgba(raster_dpi_);
  }
};

[[nodiscard]] inline TypstSource typst(std::string code) {
  return TypstSource(std::move(code));
}

inline int forty_two() { return 42; }

} // namespace gfx
