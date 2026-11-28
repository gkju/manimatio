module;

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <format>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <map>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

export module gfx:typst;
import math;
import :color;
import :image;

export namespace gfx {
// A JSON value lets a binding pass arrays, dictionaries or null to Typst.
struct TypstJson {
  std::string json;
};
using TypstValue =
    std::variant<bool, std::int64_t, double, std::string, TypstJson>;

template <typename T> struct TypstBinding {
  std::string name;
  math::Expr<T> value;
};
} // namespace gfx

namespace gfx::detail {
constexpr std::string utf8_character(char32_t codepoint) {
  // Surrogates encode UTF-16 pairs; neither half alone is a character.
  if ((codepoint >= 0xd800 && codepoint <= 0xdfff) || codepoint > 0x10ffff)
    throw std::invalid_argument(
        std::format("Invalid Unicode scalar value U+{:04X}", static_cast<std::uint32_t>(codepoint)));
  const auto byte = [](char32_t bits) { return static_cast<char>(bits); };
  const auto continuation = [&](int shift) { return byte(0x80 | ((codepoint >> shift) & 0x3f)); };
  if (codepoint < 0x80)
    return {byte(codepoint)};
  if (codepoint < 0x800)
    return {byte(0xc0 | codepoint >> 6), continuation(0)};
  if (codepoint < 0x10000)
    return {byte(0xe0 | codepoint >> 12), continuation(6), continuation(0)};
  return {byte(0xf0 | codepoint >> 18), continuation(12), continuation(6), continuation(0)};
}

template <typename T>
inline constexpr bool copy_typst_range = std::is_array_v<T>;
template <typename T, std::size_t N>
inline constexpr bool copy_typst_range<std::span<T, N>> = true;
template <typename T>
inline constexpr bool copy_typst_range<std::initializer_list<T>> = true;

// Captions often outlive the buffers passed during scene authoring.
template <typename T> auto capture_typst_operand(const T &value) {
  if constexpr (math::IsExpr<T>)
    return math::Expr<math::expr_value_t<T>>{value.get_node()};
  else if constexpr (std::is_bounded_array_v<T> &&
                     std::same_as<std::remove_extent_t<T>, char>)
    return std::string(value,
                       std::find(std::begin(value), std::end(value), '\0'));
  else if constexpr (std::same_as<T, char *> || std::same_as<T, const char *>) {
    if (!value)
      throw std::invalid_argument("Null Typst string argument");
    return std::string(value);
  } else if constexpr (std::same_as<T, std::string_view>)
    return std::string(value);
  else if constexpr (copy_typst_range<T>) {
    std::vector<decltype(capture_typst_operand(*std::begin(value)))> elements;
    elements.reserve(std::size(value));
    for (const auto &element : value)
      elements.push_back(capture_typst_operand(element));
    return elements;
  } else
    return value;
}

} // namespace gfx::detail

export namespace gfx {
// Overload this alongside a user type to give it a native Typst representation.
template <typename T> TypstValue to_typst_value(const T &value) {
  if constexpr (std::same_as<T, bool> || std::same_as<T, std::string> ||
                std::same_as<T, TypstJson> || std::same_as<T, TypstValue>)
    return value;
  // String views and literals are text, not ranges of characters.
  else if constexpr (std::convertible_to<const T &, std::string_view>)
    return std::string(std::string_view(value));
  else if constexpr (std::same_as<T, char> || std::same_as<T, char8_t>)
    return std::string(1, static_cast<char>(value));
  // These satisfy std::integral too; this branch keeps U'Ω' from becoming 937.
  else if constexpr (std::same_as<T, wchar_t> || std::same_as<T, char16_t> ||
                     std::same_as<T, char32_t>)
    return detail::utf8_character(static_cast<char32_t>(value));
  else if constexpr (std::integral<T>) {
    if constexpr (std::numeric_limits<T>::digits >
                  std::numeric_limits<std::int64_t>::digits)
      if (!std::in_range<std::int64_t>(value))
        throw std::out_of_range("Typst integers are signed 64-bit values");
    return static_cast<std::int64_t>(value);
  } else if constexpr (std::floating_point<T>)
    return static_cast<double>(value);
  else {
    static_assert(!std::ranges::range<T>,
                  "Typst would receive this range as its formatted text; pass arrays as gfx::TypstJson");
    return std::format("{}", value);
  }
}

// Bind one graph input to the key that the document reads from sys.inputs.
template <typename T> auto typst_input(std::string name, const T &value) {
  auto argument = detail::capture_typst_operand(value);
  using Value = math::expr_value_t<decltype(argument)>;
  return TypstBinding<Value>{std::move(name), std::move(argument)};
}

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

  // Throws std::invalid_argument for a DPI that is not finite and positive, and
  // the bridge's std::exception when the SVG cannot be rasterized.
  [[nodiscard]] TypstRaster rgba(float dpi) const;
};

class TypstSource {
  std::string code_;
  float raster_dpi_ = 96.0f;
  std::map<std::string, TypstValue> inputs_;

  void format_code(std::format_args args);

public:
  TypstSource() = default;
  explicit TypstSource(std::string code) : code_(std::move(code)) {}

  const std::string &code() const & { return code_; }
  std::string code() && { return std::move(code_); }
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

  // Formatted values become Typst source and may contain markup. A malformed
  // pattern throws std::invalid_argument when the Expr is evaluated.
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

  // Compile the first page to SVG, retaining its physical size. The page fits its
  // content unless the source sets its own page size. Compile errors and invalid
  // JSON inputs throw the bridge's std::exception; text that is not UTF-8 throws
  // std::invalid_argument.
  [[nodiscard]] TypstLayout layout() const;

  // Every page, from one compile. Driving an animation from an array in sys.inputs, one
  // page per frame, is much cheaper than a layout per frame. Each page fits its own content
  // unless the source sets a page size; errors are as for layout().
  [[nodiscard]] std::vector<TypstLayout> layout_pages() const;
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

} // namespace gfx
