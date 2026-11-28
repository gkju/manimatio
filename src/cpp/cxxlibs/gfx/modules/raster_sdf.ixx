module;

#include "rust_bridge/lib.h"
#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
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

namespace gfx::detail {

template <ColorEncoding Encoding, std::floating_point Channel>
std::expected<std::vector<float>, std::string> esdt_coverage(const Image<Encoding, Channel> &image) {
  constexpr auto max_dimension = std::numeric_limits<std::uint32_t>::max();
  if (image.width() == 0 || image.height() == 0 ||
      image.width() > max_dimension || image.height() > max_dimension)
    return std::unexpected("ESDT requires nonempty dimensions that fit uint32");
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

template <typename T>
auto copy_raster(std::span<const T> values, std::size_t width,
                 std::size_t height) {
  math::MutableTensor<T, math::DynExtent, math::DynExtent> raster(height,
                                                                  width);
  std::copy_n(values.data(), values.size(), raster.view().data_handle());
  return std::move(raster).freeze();
}

} // namespace gfx::detail

export namespace gfx::esdt {

// Signed distance in pixels, negative inside the shape.
using DistanceField = math::Tensor<float, math::DynExtent, math::DynExtent>;

struct DistanceTransform {
  DistanceField distances;
  // color_sources[row, column] tells which input pixel supplies RGB at that output position.
  // The value is source_row * width + source_column, or SIZE_MAX if the whole image is transparent.
  math::Tensor<std::size_t, math::DynExtent, math::DynExtent> color_sources;
};

// Images with the same alpha values can share this distance transform.
template <ColorEncoding Encoding, std::floating_point Channel>
std::expected<DistanceTransform, std::string> distance_transform(const Image<Encoding, Channel> &image) {
  auto coverage = detail::esdt_coverage(image);
  if (!coverage)
    return std::unexpected(coverage.error());
  auto raw = ::compute_esdt(
      static_cast<std::uint32_t>(image.width()),
      static_cast<std::uint32_t>(image.height()),
      rust::Slice<const float>(coverage->data(), coverage->size()));
  if (!raw.error.empty())
    return std::unexpected(static_cast<std::string>(raw.error));
  if (raw.distances.size() != coverage->size() ||
      raw.color_sources.size() != coverage->size())
    return std::unexpected("ESDT output size mismatch");
  return DistanceTransform{
      detail::copy_raster<float>({raw.distances.data(), raw.distances.size()},
                                 image.width(), image.height()),
      detail::copy_raster<std::size_t>(
          {raw.color_sources.data(), raw.color_sources.size()}, image.width(),
          image.height())};
}

template <ColorEncoding Encoding, std::floating_point Channel>
std::expected<DistanceField, std::string> alpha_sdf(const Image<Encoding, Channel> &image) {
  auto coverage = detail::esdt_coverage(image);
  if (!coverage)
    return std::unexpected(coverage.error());
  auto raw = ::compute_esdt_alpha(
      static_cast<std::uint32_t>(image.width()),
      static_cast<std::uint32_t>(image.height()),
      rust::Slice<const float>(coverage->data(), coverage->size()));
  if (!raw.error.empty())
    return std::unexpected(static_cast<std::string>(raw.error));
  if (raw.data.size() != coverage->size())
    return std::unexpected("ESDT output size mismatch");
  return detail::copy_raster<float>({raw.data.data(), raw.data.size()},
                                    image.width(), image.height());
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
  const auto pixel_count = image.pixels.size() / 4;
  for (std::size_t row = 0; row < image.height(); ++row) {
    for (std::size_t column = 0; column < image.width(); ++column) {
      const auto original = image[row, column];
      Color<straight, Channel> color{original};
      if (original[3] == 0) {
        const auto source = sources[row, column];
        if (source != std::numeric_limits<std::size_t>::max()) {
          if (source >= pixel_count)
            return std::unexpected("ESDT color source is outside the image");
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
