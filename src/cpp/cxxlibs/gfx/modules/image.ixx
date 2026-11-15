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

  // Borrow the four scalar channels, including tensors with strided channels.
  class PixelReference {
    Channel *first_channel;
    std::size_t channel_stride;

  public:
    PixelReference(Channel *first_channel, std::size_t channel_stride)
        : first_channel(first_channel), channel_stride(channel_stride) {}
    PixelReference(const PixelReference &) = default;
    // Copies borrow. Moving would make std::swap's temporary alias its input.
    PixelReference(PixelReference &&) = delete;

    Channel &operator[](std::size_t channel) const {
      return first_channel[channel * channel_stride];
    }
    operator color_type() const {
      return {(*this)[0], (*this)[1], (*this)[2], (*this)[3]};
    }
    PixelReference &operator=(const color_type &color) {
      for (std::size_t channel = 0; channel < 4; ++channel)
        (*this)[channel] = color[channel];
      return *this;
    }
    // Pixel-to-pixel assignment copies values, rather than rebinding the view.
    PixelReference &operator=(const PixelReference &other) {
      return *this = static_cast<color_type>(other);
    }
    friend void swap(const PixelReference &left,
                     const PixelReference &right) noexcept {
      for (std::size_t channel = 0; channel < 4; ++channel)
        std::swap(left[channel], right[channel]);
    }
    friend void swap(PixelReference &left, PixelReference &right) noexcept {
      swap(std::as_const(left), std::as_const(right));
    }
  };

  Framebuffer() = default;
  Framebuffer(std::size_t width, std::size_t height) : pixels(height, width) {}

  std::size_t height() const noexcept { return pixels.extent(0); }
  std::size_t width() const noexcept { return pixels.extent(1); }

  const color_type operator[](std::size_t row, std::size_t column) const & {
    return {pixels[row, column, 0], pixels[row, column, 1],
            pixels[row, column, 2], pixels[row, column, 3]};
  }
  PixelReference operator[](std::size_t row, std::size_t column) & {
    auto view = pixels.view();
    return {&view[row, column, 0], view.stride(2)};
  }

  // The retained image owns this allocation; no pixels are copied.
  Image<Encoding, Channel> freeze() && {
    Image<Encoding, Channel> image{std::move(pixels).freeze()};
    pixels = decltype(pixels){};
    return image;
  }
};

} // namespace gfx
