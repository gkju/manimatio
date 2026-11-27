module;

#include "rust/cxx.h"
#include "rust_bridge/lib.h"
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <expected>
#include <format>
#include <map>
#include <new>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>

module gfx;

namespace gfx {
namespace {
rust::Box<::TypstInputs> native_inputs(const std::map<std::string, TypstValue> &bindings) {
  auto inputs = ::new_typst_inputs();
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

auto invalid_input(const std::exception &error) {
  return std::unexpected(
      TypstError{TypstErrorStage::InvalidInput, error.what()});
}
} // namespace

std::string detail::utf8_character(char32_t codepoint) {
  try {
    return static_cast<std::string>(::utf8_character(codepoint));
  } catch (const rust::Error &error) {
    throw std::invalid_argument(error.what());
  }
}

void TypstSource::format_code(std::format_args args) {
  if (!code_)
    return;
  try {
    *code_ = std::vformat(*code_, args);
  } catch (const std::format_error &error) {
    code_ = std::unexpected(TypstError{
        TypstErrorStage::InvalidInput,
        std::format("Invalid Typst format string ({}). Double literal braces in the source.\n{}", error.what(),
                    *code_)});
  }
}

Result<TypstLayout> TypstSource::layout_code(const std::string &code) const {
  try {
    const auto page =
        inputs_.empty()
            ? ::layout_typst(code)
            : ::layout_typst_with_inputs(code, *native_inputs(inputs_));
    if (!page.error.empty())
      return std::unexpected(TypstError{TypstErrorStage::Compile,
                                        static_cast<std::string>(page.error)});
    return TypstLayout{static_cast<std::string>(page.svg),
                       {page.width_pt, page.height_pt}};
  } catch (const rust::Error &error) {
    return invalid_input(error); // A binding contained invalid JSON.
  } catch (const std::invalid_argument &error) {
    return invalid_input(error); // rust::Str requires UTF-8.
  }
}

Result<TypstRaster> TypstLayout::rgba(float dpi) const {
  if (!std::isfinite(dpi) || dpi <= 0)
    return std::unexpected(TypstError{TypstErrorStage::InvalidInput,
                                      "DPI must be finite and positive"});
  try {
    const auto raster = ::rasterize_svg(svg_, dpi);
    if (!raster.error.empty())
      return std::unexpected(TypstError{
          TypstErrorStage::Rasterize, static_cast<std::string>(raster.error)});
    Framebuffer<TypstRaster::encoding> frame(raster.width, raster.height);
    if (raster.data.size() != frame.pixels.size())
      return std::unexpected(
          TypstError{TypstErrorStage::Rasterize, "RGBA buffer size mismatch"});
    auto *channels = frame.pixels.view().data_handle();
    for (std::size_t i = 0; i < raster.data.size(); ++i)
      channels[i] = raster.data.data()[i] / 255.0f;
    return std::move(frame).freeze();
  } catch (const std::bad_alloc &) {
    return std::unexpected(TypstError{TypstErrorStage::Rasterize, "Cannot allocate the Typst framebuffer"});
  } catch (const std::invalid_argument &error) {
    return invalid_input(error);
  }
}
} // namespace gfx
