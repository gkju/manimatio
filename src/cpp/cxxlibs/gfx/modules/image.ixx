module;

#include <concepts>
#include <cstddef>
#include <utility>

export module gfx:image;
import math;
export import :color;

export namespace gfx {

template <ColorEncoding Encoding, std::floating_point Channel = float>
struct Image {
  math::Tensor<Channel, math::DynExtent, math::DynExtent, 4> pixels;

  static constexpr ColorEncoding encoding = Encoding;
  using color_type = Color<Encoding, Channel>;

  std::size_t height() const noexcept { return pixels.extent(0); }
  std::size_t width() const noexcept { return pixels.extent(1); }

  // Const prevents writes that would only change a temporary color.
  const color_type operator[](std::size_t row, std::size_t column) const {
    return {pixels[row, column, 0], pixels[row, column, 1],
            pixels[row, column, 2], pixels[row, column, 3]};
  }
};

// Row 0 is the top of the image. The final tensor axis is always RGBA.
template <ColorEncoding Encoding, std::floating_point Channel = float>
struct Framebuffer {
  math::MutableTensor<Channel, math::DynExtent, math::DynExtent, 4> pixels;

  static constexpr ColorEncoding encoding = Encoding;
  using color_type = Color<Encoding, Channel>;

  Framebuffer() = default;
  Framebuffer(std::size_t width, std::size_t height) : pixels(height, width) {}

  std::size_t height() const noexcept { return pixels.extent(0); }
  std::size_t width() const noexcept { return pixels.extent(1); }

  // Reads copy the pixel. Const prevents writes that would only change that temporary.
  const color_type operator[](std::size_t row, std::size_t column) const {
    return {pixels[row, column, 0], pixels[row, column, 1],
            pixels[row, column, 2], pixels[row, column, 3]};
  }
  // Takes only this buffer's encoding: other colors need an explicit conversion first.
  void set(std::size_t row, std::size_t column, const color_type &color) {
    for (std::size_t channel = 0; channel < 4; ++channel)
      pixels[row, column, channel] = color[channel];
  }

  Image<Encoding, Channel> freeze() && {
    Image<Encoding, Channel> image{std::move(pixels).freeze()};
    pixels = decltype(pixels){}; // Reset the extents along with the moved buffer.
    return image;
  }
};

} // namespace gfx
