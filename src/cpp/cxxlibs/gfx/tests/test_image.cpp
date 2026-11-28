#include <catch2/catch_test_macros.hpp>
#include <type_traits>
#include <utility>

import gfx;
import math;

TEST_CASE("Framebuffer dimensions and color encoding follow its tensor",
          "[gfx][image]") {
  constexpr auto encoding =
      gfx::encodings::ACEScg.with_alpha(gfx::AlphaMode::PremultipliedLinear);
  gfx::Framebuffer<encoding> frame{3, 2};
  REQUIRE(frame.width() == 3);
  REQUIRE(frame.height() == 2);
  REQUIRE(frame.pixels.extent(2) == 4);
  REQUIRE(frame.pixels.size() == 24);
  REQUIRE(frame[0, 0][3] == 0.0f);

  frame.set(1, 2, {4.0f, -0.25f, 0.5f, 0.75f});
  REQUIRE(frame.pixels[1, 2, 0] == 4.0f);
  REQUIRE(frame[1, 2][1] == -0.25f);
  REQUIRE(frame[1, 2][3] == 0.75f);

  // A tensor replacement cannot leave cached width/height out of sync.
  frame.pixels = decltype(frame.pixels){4, 5};
  REQUIRE(frame.width() == 5);
  REQUIRE(frame.height() == 4);
}

TEST_CASE("Retaining a framebuffer transfers its allocation and encoding",
          "[gfx][image]") {
  gfx::Framebuffer<gfx::encodings::ACEScg> frame{2, 1};
  frame.set(0, 1, {2, 0.5f, -0.1f, 1});
  auto *allocation = frame.pixels.view().data_handle();
  const auto image = std::move(frame).freeze();
  const auto shared_image = image;
  STATIC_REQUIRE(decltype(image)::encoding == gfx::encodings::ACEScg);
  STATIC_REQUIRE_FALSE(
      std::is_assignable_v<decltype(image[0, 0]), decltype(image)::color_type>);
  REQUIRE(frame.width() == 0);
  REQUIRE(frame.height() == 0);
  REQUIRE(frame.pixels.size() == 0);
  REQUIRE(image.width() == 2);
  REQUIRE(image.height() == 1);
  REQUIRE(image.pixels.view().data_handle() == allocation);
  REQUIRE(shared_image.pixels.view().data_handle() == allocation);
  REQUIRE(shared_image[0, 1][0] == 2.0f);
}

template <typename Frame, typename Color>
concept stores = requires(Frame &frame, const Color &color) { frame.set(0, 0, color); };

TEST_CASE("Pixel writes respect channel strides and color encoding",
          "[gfx][image]") {
  using Color = gfx::Color<gfx::encodings::ACEScg>;
  math::MutableTensor<float, 4, math::DynExtent, math::DynExtent> planes{2, 3};
  gfx::Framebuffer<gfx::encodings::ACEScg> frame;
  frame.pixels = std::move(planes).permute<1, 2, 0>();
  REQUIRE(frame.pixels.view().stride(2) == 6);
  STATIC_REQUIRE(stores<decltype(frame), Color>);
  STATIC_REQUIRE_FALSE(stores<decltype(frame), gfx::Color<gfx::encodings::SRGB>>);
  STATIC_REQUIRE_FALSE(std::is_assignable_v<decltype(frame[0, 0]), Color>);
  STATIC_REQUIRE(std::is_same_v<decltype(frame[0, 0]), const Color>);

  frame.set(1, 2, Color{4, -0.25f, 0.5f, 1});
  auto copied = frame[1, 2];
  copied[1] = 0.75f;
  frame.set(0, 0, copied);
  REQUIRE(frame.pixels[0, 0, 0] == 4);
  REQUIRE(frame.pixels[0, 0, 1] == 0.75f);
  REQUIRE(frame.pixels[0, 0, 2] == 0.5f);
  REQUIRE(frame.pixels[0, 0, 3] == 1);
  // Editing the copy left its source pixel unchanged.
  REQUIRE(frame.pixels[1, 2, 1] == -0.25f);
}
