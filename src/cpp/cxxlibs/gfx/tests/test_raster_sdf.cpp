#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <limits>
#include <utility>

import gfx;
import math;

TEST_CASE("Raster SDF keeps pixel distances and respects image strides",
          "[gfx][esdt]") {
  gfx::Framebuffer<gfx::encodings::ACEScg> frame(64, 8);
  for (std::size_t row = 0; row < frame.height(); ++row)
    for (std::size_t column = 0; column < 32; ++column)
      frame.set(row, column, {4, 0, 0, 1});
  auto image = std::move(frame).freeze();
  auto distances = gfx::esdt::alpha_sdf(image);
  REQUIRE(distances.has_value());
  REQUIRE(distances->extent(0) == 8);
  REQUIRE(distances->extent(1) == 64);
  REQUIRE((*distances)[4, 4] < -16.0f);
  REQUIRE((*distances)[4, 60] > 16.0f);

  gfx::Image<gfx::encodings::ACEScg> transposed{
      image.pixels.permute<1, 0, 2>()};
  auto transposed_distances = gfx::esdt::alpha_sdf(transposed);
  REQUIRE(transposed_distances.has_value());
  for (std::size_t row = 0; row < image.height(); ++row)
    for (std::size_t column = 0; column < image.width(); ++column)
      REQUIRE((*distances)[row, column] ==
              Catch::Approx((*transposed_distances)[column, row]));
}

TEST_CASE("ESDT color propagation preserves alpha separately from RGB",
          "[gfx][esdt]") {
  gfx::Framebuffer<gfx::TypstRaster::encoding> frame(3, 1);
  constexpr float alpha = 0.98f;
  frame.set(0, 1, {alpha, 0, 0, alpha});
  auto image = std::move(frame).freeze();
  auto colors = gfx::esdt::propagate_colors(image);
  REQUIRE(colors.has_value());
  REQUIRE(colors->encoding == gfx::encodings::SRGB);
  for (std::size_t column = 0; column < 3; ++column) {
    const auto color = (*colors)[0, column];
    REQUIRE(color[0] == 1.0f);
    REQUIRE(color[1] == 0.0f);
    REQUIRE(color[2] == 0.0f);
    REQUIRE(color[3] == image[0, column][3]);
  }
}

TEST_CASE("Raster SDF rejects empty images and invalid coverage",
          "[gfx][esdt]") {
  gfx::Image<gfx::encodings::SRGB> empty;
  REQUIRE_FALSE(gfx::esdt::alpha_sdf(empty).has_value());

  for (float alpha : {-0.1f, 1.1f, std::numeric_limits<float>::quiet_NaN()}) {
    gfx::Framebuffer<gfx::encodings::SRGB> frame(1, 1);
    frame.set(0, 0, {0, 0, 0, alpha});
    auto image = std::move(frame).freeze();
    REQUIRE_FALSE(gfx::esdt::alpha_sdf(image).has_value());
  }
}

TEST_CASE(
    "Color extension preserves translucent colors and uses their own space",
    "[gfx][esdt]") {
  constexpr auto encoding = gfx::encodings::DisplayP3.with_alpha(
      gfx::AlphaMode::PremultipliedEncoded);
  gfx::Framebuffer<encoding, double> frame(4, 1);
  frame.set(0, 0, {0.5, 0, 0, 0.5});
  frame.set(0, 1, {0, 0, 1, 1});
  frame.set(0, 2, {0.25, 0, 0, 0.25});
  const auto image = std::move(frame).freeze();
  auto transform = gfx::esdt::distance_transform(image);
  REQUIRE(transform.has_value());
  auto colors = gfx::esdt::propagate_colors(image, *transform);
  REQUIRE(colors.has_value());
  REQUIRE(colors->encoding == gfx::encodings::DisplayP3);
  REQUIRE((*colors)[0, 0][0] == 1.0);
  REQUIRE((*colors)[0, 0][2] == 0.0);
  REQUIRE((*colors)[0, 0][3] == 0.5);
  REQUIRE((*colors)[0, 1][2] == 1.0);
  REQUIRE((*colors)[0, 2][0] == 1.0);
  REQUIRE((*colors)[0, 3][0] + (*colors)[0, 3][2] == 1.0);
  REQUIRE((*colors)[0, 3][3] == 0.0);
  auto distances_only = gfx::esdt::alpha_sdf(image);
  REQUIRE(distances_only.has_value());
  for (std::size_t column = 0; column < 4; ++column)
    REQUIRE(transform->distances[0, column] == (*distances_only)[0, column]);
}

TEST_CASE("Color extension works without any opaque seed or byte quantization",
          "[gfx][esdt]") {
  gfx::Framebuffer<gfx::encodings::SRGB> frame(3, 1);
  frame.set(0, 1, {0.123456f, 0.654321f, 0, 0.001f});
  const auto image = std::move(frame).freeze();
  auto colors = gfx::esdt::propagate_colors(image);
  REQUIRE(colors.has_value());
  for (std::size_t column = 0; column < 3; ++column) {
    REQUIRE((*colors)[0, column][0] == image[0, 1][0]);
    REQUIRE((*colors)[0, column][1] == image[0, 1][1]);
    REQUIRE((*colors)[0, column][3] == image[0, column][3]);
  }
}
