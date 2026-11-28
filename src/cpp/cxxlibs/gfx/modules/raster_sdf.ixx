module;

#include <concepts>
#include <cstddef>
#include <expected>
#include <limits>
#include <span>
#include <string>
#include <utility>
#include <vector>

export module gfx:raster_sdf;
import math;
import :color;
import :image;

export namespace gfx::esdt {

// Signed distance in pixels, negative inside the shape.
using DistanceField = math::Tensor<float, math::DynExtent, math::DynExtent>;

struct DistanceTransform {
  DistanceField distances;
  // color_sources[row, column] tells which input pixel supplies RGB at that output position.
  // The value is source_row * width + source_column, or SIZE_MAX if the whole image is transparent.
  // propagate_colors indexes the image with these unchecked; build them with distance_transform.
  math::Tensor<std::size_t, math::DynExtent, math::DynExtent> color_sources;
};

} // namespace gfx::esdt

namespace gfx::detail {

// Coverage must be finite, in [0, 1] and packed row-major for a nonempty image;
// the Rust transform relies on that without checking.
esdt::DistanceTransform transform_coverage(std::span<const float> coverage, std::size_t width,
                                           std::size_t height);

template <ColorEncoding Encoding, std::floating_point Channel>
std::expected<std::vector<float>, std::string> esdt_coverage(const Image<Encoding, Channel> &image) {
  if (image.width() == 0 || image.height() == 0)
    return std::unexpected("ESDT requires a nonempty image");
  std::vector<float> coverage;
  coverage.reserve(image.pixels.size() / 4);
  const auto pixels = image.pixels.view();
  // An image view can be strided. Pack its alpha values in row order for Rust.
  for (std::size_t row = 0; row < image.height(); ++row) {
    for (std::size_t column = 0; column < image.width(); ++column) {
      const auto alpha = pixels[row, column, 3];
      if (!(alpha >= 0 && alpha <= 1))
        return std::unexpected("ESDT coverage must be finite and in [0, 1]");
      coverage.push_back(static_cast<float>(alpha));
    }
  }
  return coverage;
}

} // namespace gfx::detail

export namespace gfx::esdt {

// Images with the same alpha values can share this distance transform.
template <ColorEncoding Encoding, std::floating_point Channel>
std::expected<DistanceTransform, std::string> distance_transform(const Image<Encoding, Channel> &image) {
  return detail::esdt_coverage(image).transform([&](const std::vector<float> &coverage) {
    return detail::transform_coverage(coverage, image.width(), image.height());
  });
}

template <ColorEncoding Encoding, std::floating_point Channel>
std::expected<DistanceField, std::string> alpha_sdf(const Image<Encoding, Channel> &image) {
  return distance_transform(image).transform(
      [](DistanceTransform transform) { return std::move(transform.distances); });
}

// Copy edge colors into fully transparent pixels while preserving their zero alpha.
template <ColorEncoding Encoding, std::floating_point Channel>
auto propagate_colors(const Image<Encoding, Channel> &image, const DistanceTransform &transform)
    -> std::expected<Image<Encoding.with_alpha(AlphaMode::Straight), Channel>, std::string> {
  if (transform.color_sources.extent(0) != image.height() ||
      transform.color_sources.extent(1) != image.width())
    return std::unexpected(
        "ESDT color sources must match the image dimensions");
  constexpr auto straight = Encoding.with_alpha(AlphaMode::Straight);
  Framebuffer<straight, Channel> colors(image.width(), image.height());
  const auto sources = transform.color_sources.view();
  for (std::size_t row = 0; row < image.height(); ++row) {
    for (std::size_t column = 0; column < image.width(); ++column) {
      const auto original = image[row, column];
      Color<straight, Channel> color{original};
      if (original[3] == 0) {
        const auto source = sources[row, column];
        if (source != std::numeric_limits<std::size_t>::max()) {
          color = Color<straight, Channel>{
              image[source / image.width(), source % image.width()]};
          color[3] = 0;
        }
      }
      colors.set(row, column, color);
    }
  }
  return std::move(colors).freeze();
}

template <ColorEncoding Encoding, std::floating_point Channel>
auto propagate_colors(const Image<Encoding, Channel> &image) {
  auto transform = distance_transform(image);
  using Result = decltype(propagate_colors(image, *transform));
  if (!transform)
    return Result{std::unexpected(transform.error())};
  return propagate_colors(image, *transform);
}

} // namespace gfx::esdt
