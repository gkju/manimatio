module;
#include <algorithm>
#include <cmath>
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
      image[row, col] = RenderTarget::color_type{SceneRGB{linear.rgba}};
    }
  return std::move(image).freeze();
}
} // namespace

math::Expr<PreparedScene::RasterPage> prepare_typst(const smodel::TypstDesc &document) {
  return math::apply(
      [target = document.target_bounds,
       layout = document.layout](const gfx::TypstSource &source) -> PreparedScene::RasterPage {
        const auto page = source.layout_content();
        if (!page)
          throw std::runtime_error("Typst layout failed: " +
                                   page.error().message);
        const auto &metrics = page->metrics();
        const smodel::Rect bounds{
            {}, math::Vec2{{metrics.width_in(), metrics.height_in()}}};
        if (bounds.size[0] == 0 || bounds.size[1] == 0)
          return {};
        const auto placement =
            smodel::place(bounds, smodel::front_frame(target), layout);
        const auto dpi = source.raster_dpi();
        const auto raster = page->rgba(dpi);
        if (!raster)
          throw std::runtime_error("Typst rasterization failed: " +
                                   raster.error().message);

        return {placement, scene_image(*raster), dpi};
      },
      document.source);
}

Plane::Texture::Texture(PreparedScene::RasterPage &&page)
    : image(std::move(page.image)) {
  // SVG rasterization rounds the image dimensions up to whole pixels. Using
  // the original DPI keeps the text at its authored size.
  if (page.dpi)
    pixels_per_unit = math::Vec2{{*page.dpi, *page.dpi}};
  else
    pixels_per_unit = math::Vec2{{image.width() / page.frame.rect.size[0],
                                  image.height() / page.frame.rect.size[1]}};
  for (std::size_t axis = 0; axis < 2; ++axis)
    if (!(pixels_per_unit[axis] > 0 && std::isfinite(pixels_per_unit[axis])))
      throw std::invalid_argument(
          "Raster pixel density must be finite and positive");
}

RenderTarget::color_type Plane::Texture::sample(const math::Vec2 &from_top_left) const {
  const double x = std::clamp(from_top_left[0] * pixels_per_unit[0] - 0.5, 0.,
                              double(image.width() - 1));
  const double y = std::clamp(from_top_left[1] * pixels_per_unit[1] - 0.5, 0.,
                              double(image.height() - 1));
  const auto left = static_cast<std::size_t>(x),
             top = static_cast<std::size_t>(y);
  const auto right = std::min(left + 1, image.width() - 1);
  const auto bottom = std::min(top + 1, image.height() - 1);
  const auto top_left = image[top, left], top_right = image[top, right];
  const auto bottom_left = image[bottom, left],
             bottom_right = image[bottom, right];
  const float dx = static_cast<float>(x - left),
              dy = static_cast<float>(y - top);
  RenderTarget::color_type sample;
  for (std::size_t c = 0; c < 4; ++c)
    sample[c] = std::lerp(std::lerp(top_left[c], top_right[c], dx),
                          std::lerp(bottom_left[c], bottom_right[c], dx), dy);
  return sample;
}
} // namespace render::cpu
