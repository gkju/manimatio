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
#include <vector>

export module gfx;

export namespace gfx {

enum class TypstErrorStage { Compile, Rasterize, Sdf, InvalidInput };

struct TypstError {
  TypstErrorStage stage = TypstErrorStage::Compile;
  std::string message;
};

template <typename T> using Result = std::expected<T, TypstError>;

template <typename T> [[nodiscard]] bool is_ok(const Result<T> &result) {
  return result.has_value();
}

template <typename T> [[nodiscard]] bool is_error(const Result<T> &result) {
  return !result.has_value();
}

template <typename T> [[nodiscard]] T &value(Result<T> &result) {
  return result.value();
}

template <typename T> [[nodiscard]] const T &value(const Result<T> &result) {
  return result.value();
}

template <typename T> [[nodiscard]] TypstError &error(Result<T> &result) {
  return result.error();
}

template <typename T>
[[nodiscard]] const TypstError &error(const Result<T> &result) {
  return result.error();
}

template <typename T> [[nodiscard]] T *value_if(Result<T> &result) {
  return result.has_value() ? &*result : nullptr;
}

template <typename T> [[nodiscard]] const T *value_if(const Result<T> &result) {
  return result.has_value() ? &*result : nullptr;
}

template <typename T> [[nodiscard]] TypstError *error_if(Result<T> &result) {
  return result.has_value() ? nullptr : &result.error();
}

template <typename T>
[[nodiscard]] const TypstError *error_if(const Result<T> &result) {
  return result.has_value() ? nullptr : &result.error();
}

struct PixelSize {
  std::uint32_t width = 0;
  std::uint32_t height = 0;
};

struct TypstMetrics {
  double width_pt = 0.0;
  double height_pt = 0.0;
  double width_in = 0.0;
  double height_in = 0.0;

  [[nodiscard]] double aspect() const {
    return height_in > 0.0 ? width_in / height_in : 0.0;
  }

  [[nodiscard]] PixelSize pixels_at(double dpi) const {
    return {ceil_to_u32(width_in * dpi), ceil_to_u32(height_in * dpi)};
  }

  [[nodiscard]] double dpi_for_width_px(double width_px) const {
    return width_in > 0.0 && width_px > 0.0 ? width_px / width_in : 0.0;
  }

  [[nodiscard]] double dpi_for_height_px(double height_px) const {
    return height_in > 0.0 && height_px > 0.0 ? height_px / height_in : 0.0;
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

struct ScalarField {
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  std::vector<float> data;
};

struct RgbaFieldF32 {
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  std::vector<float> data;
};

struct RgbaImage {
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  std::vector<std::uint8_t> data;

  [[nodiscard]] Result<ScalarField> alpha_sdf() const {
    if (!has_expected_size()) {
      return std::unexpected(TypstError{TypstErrorStage::InvalidInput,
                                        "RGBA buffer size mismatch"});
    }

    std::vector<std::uint8_t> alpha;
    alpha.reserve(static_cast<std::size_t>(width) *
                  static_cast<std::size_t>(height));
    for (std::size_t i = 3; i < data.size(); i += 4) {
      alpha.push_back(data[i]);
    }

    auto raw = ::compute_esdt_alpha(
        width, height,
        rust::Slice<const std::uint8_t>(alpha.data(), alpha.size()));

    auto raw_error = static_cast<std::string>(raw.error);
    if (!raw_error.empty()) {
      return std::unexpected(
          TypstError{TypstErrorStage::Sdf, std::move(raw_error)});
    }

    return ScalarField{raw.width, raw.height,
                       std::vector<float>(raw.data.begin(), raw.data.end())};
  }

  [[nodiscard]] Result<RgbaImage> rgba_sdf8(float spread) const {
    if (!has_expected_size()) {
      return std::unexpected(TypstError{TypstErrorStage::InvalidInput,
                                        "RGBA buffer size mismatch"});
    }

    auto raw = ::compute_esdt_rgba8(
        width, height,
        rust::Slice<const std::uint8_t>(data.data(), data.size()), spread);

    auto raw_error = static_cast<std::string>(raw.error);
    if (!raw_error.empty()) {
      return std::unexpected(
          TypstError{TypstErrorStage::Sdf, std::move(raw_error)});
    }

    return RgbaImage{
        raw.width, raw.height,
        std::vector<std::uint8_t>(raw.data.begin(), raw.data.end())};
  }

  [[nodiscard]] Result<RgbaFieldF32> rgba_sdf_f32() const {
    if (!has_expected_size()) {
      return std::unexpected(TypstError{TypstErrorStage::InvalidInput,
                                        "RGBA buffer size mismatch"});
    }

    auto raw = ::compute_esdt_rgba32f(
        width, height,
        rust::Slice<const std::uint8_t>(data.data(), data.size()));

    auto raw_error = static_cast<std::string>(raw.error);
    if (!raw_error.empty()) {
      return std::unexpected(
          TypstError{TypstErrorStage::Sdf, std::move(raw_error)});
    }

    return RgbaFieldF32{
        raw.width, raw.height,
        std::vector<float>(raw.data.begin(), raw.data.end())};
  }

private:
  [[nodiscard]] bool has_expected_size() const {
    return data.size() == static_cast<std::size_t>(width) *
                              static_cast<std::size_t>(height) * 4;
  }
};

class TypstLayout {
  std::string svg_;
  TypstMetrics metrics_;

public:
  TypstLayout() = default;

  TypstLayout(std::string svg, TypstMetrics metrics)
      : svg_(std::move(svg)), metrics_(metrics) {}

  [[nodiscard]] const std::string &svg() const { return svg_; }
  [[nodiscard]] const TypstMetrics &metrics() const { return metrics_; }

  [[nodiscard]] Result<RgbaImage> rgba(float dpi) const {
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

    return RgbaImage{
        raw.width, raw.height,
        std::vector<std::uint8_t>(raw.data.begin(), raw.data.end())};
  }

  [[nodiscard]] Result<ScalarField> alpha_sdf(float dpi) const {
    auto image = rgba(dpi);
    if (const auto *err = error_if(image)) {
      return std::unexpected(*err);
    }
    return value(image).alpha_sdf();
  }

  [[nodiscard]] Result<RgbaImage> rgba_sdf8(float dpi,
                                            float spread = 16.0f) const {
    auto image = rgba(dpi);
    if (const auto *err = error_if(image)) {
      return std::unexpected(*err);
    }
    return value(image).rgba_sdf8(spread);
  }

  [[nodiscard]] Result<RgbaFieldF32> rgba_sdf_f32(float dpi) const {
    auto image = rgba(dpi);
    if (const auto *err = error_if(image)) {
      return std::unexpected(*err);
    }
    return value(image).rgba_sdf_f32();
  }
};

class TypstSnippet {
  std::string code_;
  float dpi_ = 96.0f;
  float spread_ = 16.0f;

public:
  explicit TypstSnippet(std::string code) : code_(std::move(code)) {}

  TypstSnippet &dpi(float value) & {
    dpi_ = value;
    return *this;
  }

  TypstSnippet dpi(float value) && {
    dpi_ = value;
    return std::move(*this);
  }

  TypstSnippet &spread(float value) & {
    spread_ = value;
    return *this;
  }

  TypstSnippet spread(float value) && {
    spread_ = value;
    return std::move(*this);
  }

  [[nodiscard]] Result<TypstLayout> layout() const {
    auto raw = ::layout_typst(code_);
    auto raw_error = static_cast<std::string>(raw.error);
    if (!raw_error.empty()) {
      return std::unexpected(
          TypstError{TypstErrorStage::Compile, std::move(raw_error)});
    }

    return TypstLayout(
        static_cast<std::string>(raw.svg),
        TypstMetrics{raw.width_pt, raw.height_pt, raw.width_in,
                     raw.height_in});
  }

  [[nodiscard]] Result<RgbaImage> rgba() const {
    auto laid_out = layout();
    if (const auto *err = error_if(laid_out)) {
      return std::unexpected(*err);
    }
    return value(laid_out).rgba(dpi_);
  }

  [[nodiscard]] Result<ScalarField> alpha_sdf() const {
    auto laid_out = layout();
    if (const auto *err = error_if(laid_out)) {
      return std::unexpected(*err);
    }
    return value(laid_out).alpha_sdf(dpi_);
  }

  [[nodiscard]] Result<RgbaImage> rgba_sdf8() const {
    auto laid_out = layout();
    if (const auto *err = error_if(laid_out)) {
      return std::unexpected(*err);
    }
    return value(laid_out).rgba_sdf8(dpi_, spread_);
  }

  [[nodiscard]] Result<RgbaFieldF32> rgba_sdf_f32() const {
    auto laid_out = layout();
    if (const auto *err = error_if(laid_out)) {
      return std::unexpected(*err);
    }
    return value(laid_out).rgba_sdf_f32(dpi_);
  }
};

[[nodiscard]] inline TypstSnippet typst(std::string code) {
  return TypstSnippet(std::move(code));
}

inline int forty_two() { return 42; }

} // namespace gfx
