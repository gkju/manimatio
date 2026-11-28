module;
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

module render;
import :cpu;
import gfx;
import math;
import smodel;

namespace render::cpu {
namespace {
gfx::Image<RenderTarget::encoding> scene_image(const gfx::TypstRaster &raster) {
  // Treat SVG white as scene-linear white (1) when converting the page to ACEScg.
  constexpr auto premult = gfx::AlphaMode::PremultipliedLinear;
  using LinearSRGB = gfx::Color<gfx::encodings::LinearSRGB.with_alpha(premult)>;
  using SceneRGB =
      gfx::Color<gfx::encodings::SceneLinearRec709.with_alpha(premult)>;
  RenderTarget image{raster.width(), raster.height()};
  for (std::size_t row = 0; row < image.height(); ++row)
    for (std::size_t col = 0; col < image.width(); ++col) {
      const LinearSRGB linear{raster[row, col]};
      image.set(row, col, RenderTarget::color_type{SceneRGB{linear.rgba}});
    }
  return std::move(image).freeze();
}
} // namespace

math::Expr<Drawing> prepare_typst(const smodel::TypstDesc &document) {
  return math::apply(
      [target = document.target_bounds,
       layout = document.layout](const gfx::TypstSource &source) -> Drawing {
        const auto page = source.layout_content();
        if (!page)
          throw std::runtime_error("Typst layout failed: " +
                                   page.error().message);
        const auto &metrics = page->metrics();
        const smodel::Rect bounds{
            {}, math::Vec2{{metrics.width_in(), metrics.height_in()}}};
        // An empty frame hides the page. Rect{} would be a 2-by-2 square.
        if (bounds.size[0] == 0 || bounds.size[1] == 0)
          return {smodel::Frame{smodel::Rect{{}, math::Vec2{}}}};
        const auto placement =
            smodel::place(bounds, smodel::front_frame(target), layout);
        const auto dpi = source.raster_dpi();
        const auto raster = page->rgba(dpi);
        if (!raster)
          throw std::runtime_error("Typst rasterization failed: " +
                                   raster.error().message);
        // SVG rasterization rounds the image dimensions up to whole pixels. Using
        // the source DPI keeps the text at its authored size: one inch is one unit.
        return {placement, Outline::Rectangle,
                RasterImage{scene_image(*raster), math::Vec2{{dpi, dpi}}}};
      },
      document.source);
}
} // namespace render::cpu
