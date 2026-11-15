#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <string>

import gfx;

namespace {

std::string fixed_page_typst() {
  return R"(
#set page(width: 2in, height: 1in, margin: 0pt)
#rect(width: 1in, height: 0.5in, fill: black)
)";
}

} // namespace

TEST_CASE("Typst layout exposes physical measurements", "[gfx][typst]") {
  auto layout_result = gfx::typst(fixed_page_typst()).layout();

  REQUIRE(layout_result.has_value());

  const auto &layout = layout_result.value();
  REQUIRE_FALSE(layout.svg().empty());

  const auto &metrics = layout.metrics();
  REQUIRE(metrics.width_in() == Catch::Approx(2.0));
  REQUIRE(metrics.height_in() == Catch::Approx(1.0));
  REQUIRE(metrics.width_pt == Catch::Approx(144.0));
  REQUIRE(metrics.height_pt == Catch::Approx(72.0));
  REQUIRE(metrics.aspect() == Catch::Approx(2.0));

  const auto pixels = metrics.pixels_at(300.0);
  REQUIRE(pixels.width == 600);
  REQUIRE(pixels.height == 300);
  REQUIRE(metrics.dpi_for_width_px(1200.0) == Catch::Approx(600.0));
  REQUIRE(metrics.dpi_for_height_px(900.0) == Catch::Approx(900.0));
  REQUIRE(metrics.dpi_for_fit_px(1200.0, 900.0) == Catch::Approx(600.0));
}

TEST_CASE("Typst layout rasterizes to a typed image", "[gfx][typst]") {
  auto layout = gfx::typst(fixed_page_typst()).layout();
  REQUIRE(layout.has_value());
  auto raster = layout->rgba(96.0f);
  REQUIRE(raster.has_value());
  REQUIRE(raster->width() == 192);
  REQUIRE(raster->height() == 96);
  REQUIRE(raster->pixels.size() == 192 * 96 * 4);
  REQUIRE(raster->encoding == gfx::encodings::SRGB.with_alpha(
                                  gfx::AlphaMode::PremultipliedEncoded));
  REQUIRE((*raster)[24, 48][3] == 1.0f);
  REQUIRE((*raster)[72, 144][3] == 0.0f);

  auto distances = gfx::esdt::alpha_sdf(*raster);
  REQUIRE(distances.has_value());
  REQUIRE(distances->extent(0) == raster->height());
  REQUIRE(distances->extent(1) == raster->width());
  REQUIRE((*distances)[24, 48] < 0.0f);
  REQUIRE((*distances)[72, 144] > 0.0f);

  auto larger = layout->rgba(192.0f);
  REQUIRE(larger.has_value());
  REQUIRE(larger->width() == 384);
  REQUIRE(larger->height() == 192);
}

TEST_CASE("Typst raster preserves encoded premultiplied color",
          "[gfx][typst]") {
  auto raster = gfx::typst(R"(
#set page(width: 1in, height: 1in, margin: 0pt)
#rect(width: 1in, height: 1in, fill: rgb("#ff000080"), stroke: none)
)")
                    .rgba();
  REQUIRE(raster.has_value());
  const auto pixel = (*raster)[48, 48];
  REQUIRE(pixel[0] == Catch::Approx(128.0f / 255));
  REQUIRE(pixel[1] == 0.0f);
  REQUIRE(pixel[2] == 0.0f);
  REQUIRE(pixel[3] == Catch::Approx(128.0f / 255));
  const gfx::Color<gfx::encodings::SRGB> straight(pixel);
  REQUIRE(straight[0] == Catch::Approx(1.0f));
}

TEST_CASE("Typst errors are surfaced as ADT errors", "[gfx][typst]") {
  auto layout = gfx::typst("#let =").layout();

  REQUIRE_FALSE(layout.has_value());
  REQUIRE(layout.error().stage == gfx::TypstErrorStage::Compile);
  REQUIRE_FALSE(layout.error().message.empty());

  auto invalid_dpi = gfx::typst(fixed_page_typst()).layout().value().rgba(0.0f);
  REQUIRE_FALSE(invalid_dpi.has_value());
  REQUIRE(invalid_dpi.error().stage == gfx::TypstErrorStage::InvalidInput);
}
