#include <catch2/catch_test_macros.hpp>
#include <ranges>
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

  frame[1, 2] = {4.0f, -0.25f, 0.5f, 0.75f};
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
  frame[0, 1] = {2, 0.5f, -0.1f, 1};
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

TEST_CASE("Pixel assignment respects channel strides and color encoding",
          "[gfx][image]") {
  using Color = gfx::Color<gfx::encodings::ACEScg>;
  math::MutableTensor<float, 4, math::DynExtent, math::DynExtent> planes{2, 3};
  gfx::Framebuffer<gfx::encodings::ACEScg> frame;
  frame.pixels = std::move(planes).permute<1, 2, 0>();
  REQUIRE(frame.pixels.view().stride(2) == 6);
  STATIC_REQUIRE_FALSE(std::is_assignable_v<decltype(frame[0, 0]),
                                            gfx::Color<gfx::encodings::SRGB>>);
  STATIC_REQUIRE_FALSE(
      std::is_assignable_v<decltype(std::as_const(frame)[0, 0]), Color>);

  frame[1, 2] = Color{4, -0.25f, 0.5f, 1};
  frame[0, 0] = frame[1, 2];
  frame[0, 0][1] = 0.75f;
  REQUIRE(frame.pixels[0, 0, 0] == 4);
  REQUIRE(frame.pixels[0, 0, 1] == 0.75f);
  REQUIRE(frame.pixels[0, 0, 2] == 0.5f);
  REQUIRE(frame.pixels[0, 0, 3] == 1);
  REQUIRE(frame.pixels[1, 2, 1] == -0.25f);

  const Color copied = frame[1, 2];
  const auto const_read = std::as_const(frame)[1, 2];
  STATIC_REQUIRE(std::is_same_v<decltype(const_read), const Color>);
  frame[1, 2][0] = 8;
  REQUIRE(copied[0] == 4);
  REQUIRE(const_read[0] == 4);
}

TEST_CASE("Pixel swaps exchange values without aliasing the temporary",
          "[gfx][image]") {
  gfx::Framebuffer<gfx::encodings::SRGB> frame(2, 1);
  frame[0, 0] = {1, 0, 0, 1};
  frame[0, 1] = {0, 0, 1, 0.5};
  using std::swap;
  swap(frame[0, 0], frame[0, 1]);
  REQUIRE(frame[0, 0][2] == 1);
  REQUIRE(frame[0, 1][0] == 1);
  REQUIRE(frame[0, 0][3] == 0.5);
  auto left = frame[0, 0];
  auto right = frame[0, 1];
  std::ranges::swap(left, right);
  REQUIRE(frame[0, 0][0] == 1);
  REQUIRE(frame[0, 1][2] == 1);
  std::ranges::swap(frame[0, 0], frame[0, 1]);
  REQUIRE(frame[0, 0][2] == 1);
  REQUIRE(frame[0, 1][0] == 1);
  STATIC_REQUIRE_FALSE(std::is_move_constructible_v<decltype(left)>);
}
