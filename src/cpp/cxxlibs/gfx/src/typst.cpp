module;

#include "rust/cxx.h"
#include "rust_bridge/lib.h"
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <map>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

module gfx;

namespace gfx {
namespace {
rust::Box<manimatio::rust::TypstInputs> native_inputs(const std::map<std::string, TypstValue> &bindings) {
  auto inputs = manimatio::rust::new_typst_inputs();
  for (const auto &[name, input] : bindings)
    std::visit(
        [&](const auto &value) {
          using T = std::decay_t<decltype(value)>;
          if constexpr (std::is_same_v<T, bool>)
            inputs->set_bool(name, value);
          else if constexpr (std::is_same_v<T, std::int64_t>)
            inputs->set_int(name, value);
          else if constexpr (std::is_same_v<T, double>)
            inputs->set_float(name, value);
          else if constexpr (std::is_same_v<T, std::string>)
            inputs->set_text(name, value);
          else
            inputs->set_json(name, value.json);
        },
        input);
  return inputs;
}

// Later set rules win, so a page size set in the source replaces this fit.
std::string fitted_pages(const std::string &code) {
  return "#set page(width: auto, height: auto, margin: 0pt)\n" + code;
}

TypstLayout to_layout(const manimatio::rust::TypstPage &page) {
  return {std::string(page.svg), {page.width_pt, page.height_pt}};
}
} // namespace

void TypstSource::format_code(std::format_args args) {
  try {
    code_ = std::vformat(code_, args);
  } catch (const std::format_error &error) {
    throw std::invalid_argument(
        std::format("Invalid Typst format string ({}). Double literal braces in the source.\n{}", error.what(),
                    code_));
  }
}

TypstLayout TypstSource::layout() const {
  return to_layout(manimatio::rust::layout_typst(fitted_pages(code_), native_inputs(inputs_)));
}

std::vector<TypstLayout> TypstSource::layout_pages() const {
  const auto pages = manimatio::rust::layout_typst_pages(fitted_pages(code_), native_inputs(inputs_));
  std::vector<TypstLayout> layouts;
  layouts.reserve(pages.size());
  for (const auto &page : pages)
    layouts.push_back(to_layout(page));
  return layouts;
}

TypstRaster TypstLayout::rgba(float dpi) const {
  if (!std::isfinite(dpi) || dpi <= 0)
    throw std::invalid_argument("DPI must be finite and positive");
  const auto raster = manimatio::rust::rasterize_svg(svg_, dpi);
  Framebuffer<TypstRaster::encoding> frame(raster.width, raster.height);
  auto *channels = frame.pixels.view().data_handle();
  for (std::size_t i = 0; i < raster.data.size(); ++i)
    channels[i] = raster.data[i] / 255.0f;
  return std::move(frame).freeze();
}
} // namespace gfx
