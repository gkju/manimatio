module;

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

export module gfx;

export import :color;
export import :image;
export import :raster_sdf;
export import :typst_inputs;
import math;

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

  [[nodiscard]] Result<TypstRaster> rgba(float dpi) const;
};

class TypstSource {
  Result<std::string> code_;
  float raster_dpi_ = 96.0f;
  std::map<std::string, TypstValue> inputs_;

  Result<TypstLayout> layout_code(const std::string &code) const;
  void format_code(std::format_args args);

public:
  TypstSource() = default;
  explicit TypstSource(std::string code) : code_(std::move(code)) {}

  const std::string &code() const & { return code_.value(); }
  std::string code() && { return std::move(code_).value(); }
  float raster_dpi() const { return raster_dpi_; }
  const auto &inputs() const & { return inputs_; }
  auto inputs() && { return std::move(inputs_); }

  TypstSource &dpi(float value) & {
    raster_dpi_ = value;
    return *this;
  }

  TypstSource dpi(float value) && {
    raster_dpi_ = value;
    return std::move(*this);
  }

  // Formatted values become Typst source and may contain markup.
  template <typename... Args>
    requires(sizeof...(Args) > 0)
  math::Expr<TypstSource> format(const Args &...args) const {
    return math::apply(
        [source = *this](auto &&...values) {
          auto result = source;
          result.format_code(std::make_format_args(values...));
          return result;
        },
        detail::capture_typst_operand(args)...);
  }

  // Replace sys.inputs with these named values, keeping the source text intact.
  template <typename... T>
    requires(sizeof...(T) > 0)
  math::Expr<TypstSource> with_inputs(const TypstBinding<T> &...bindings) const {
    std::array names{bindings.name...};
    for (auto name = names.begin(); name != names.end(); ++name)
      if (std::find(names.begin(), name, *name) != name)
        throw std::invalid_argument("Duplicate Typst input: " + *name);
    return math::apply(
        [source = *this, names = std::move(names)](const T &...values) {
          auto result = source;
          result.inputs_.clear();
          std::size_t index = 0;
          (result.inputs_.emplace(names[index++], to_typst_value(values)), ...);
          return result;
        },
        bindings.value...);
  }

  // Compile the first page to SVG, retaining its physical size.
  [[nodiscard]] Result<TypstLayout> layout() const {
    return code_.and_then([this](const auto &code) { return layout_code(code); });
  }

  [[nodiscard]] Result<TypstRaster> rgba() const {
    auto laid_out = layout();
    if (!laid_out) {
      return std::unexpected(laid_out.error());
    }
    return laid_out->rgba(raster_dpi_);
  }

  // Fit the page to its contents by default. The document can override this page size.
  [[nodiscard]] Result<TypstLayout> layout_content() const {
    return code_.and_then([this](const auto &code) {
      return layout_code("#set page(width: auto, height: auto, margin: 0pt)\n" + code);
    });
  }
};

[[nodiscard]] inline TypstSource typst(std::string code) {
  return TypstSource(std::move(code));
}

template <typename... Args>
  requires(sizeof...(Args) > 0)
[[nodiscard]] math::Expr<TypstSource> typst(float dpi, std::format_string<math::expr_value_t<Args>...> pattern,
                                            const Args &...args) {
  return typst(std::string(pattern.get())).dpi(dpi).format(args...);
}

template <typename... Args>
  requires(sizeof...(Args) > 0)
[[nodiscard]] math::Expr<TypstSource> typst(std::format_string<math::expr_value_t<Args>...> pattern,
                                            const Args &...args) {
  return typst(std::string(pattern.get())).format(args...);
}

[[nodiscard]] inline math::Expr<TypstSource> typst(const math::Expr<std::string> &code) {
  return math::apply([](std::string text) { return typst(std::move(text)); },
                     code);
}

inline int forty_two() { return 42; }

} // namespace gfx
