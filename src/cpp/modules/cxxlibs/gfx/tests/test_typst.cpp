#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <cstdint>
#include <string>

import gfx;

namespace {

std::string fixed_page_typst() {
  return R"(
#set page(width: 2in, height: 1in, margin: 0pt)
#rect(width: 1in, height: 0.5in, fill: black)
)";
}

std::size_t pixel_count(std::uint32_t width, std::uint32_t height) {
  return static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
}

} // namespace

TEST_CASE("Typst layout exposes physical measurements", "[gfx][typst]") {
  auto layout_result = gfx::typst(fixed_page_typst()).layout();

  REQUIRE(gfx::is_ok(layout_result));

  const auto &layout = gfx::value(layout_result);
  REQUIRE_FALSE(layout.svg().empty());

  const auto &metrics = layout.metrics();
  REQUIRE(metrics.width_in == Catch::Approx(2.0));
  REQUIRE(metrics.height_in == Catch::Approx(1.0));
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

TEST_CASE("Typst layout renders reusable RGBA and SDF buffers", "[gfx][typst]") {
  auto layout_result = gfx::typst(fixed_page_typst()).layout();
  REQUIRE(gfx::is_ok(layout_result));

  const auto &layout = gfx::value(layout_result);

  auto rgba_result = layout.rgba(96.0f);
  REQUIRE(gfx::is_ok(rgba_result));

  const auto &rgba = gfx::value(rgba_result);
  REQUIRE(rgba.width == 192);
  REQUIRE(rgba.height == 96);
  REQUIRE(rgba.data.size() == pixel_count(rgba.width, rgba.height) * 4);

  auto alpha_sdf_result = rgba.alpha_sdf();
  REQUIRE(gfx::is_ok(alpha_sdf_result));

  const auto &alpha_sdf = gfx::value(alpha_sdf_result);
  REQUIRE(alpha_sdf.width == rgba.width);
  REQUIRE(alpha_sdf.height == rgba.height);
  REQUIRE(alpha_sdf.data.size() == pixel_count(rgba.width, rgba.height));

  auto rgba_sdf8_result = rgba.rgba_sdf8(16.0f);
  REQUIRE(gfx::is_ok(rgba_sdf8_result));

  const auto &rgba_sdf8 = gfx::value(rgba_sdf8_result);
  REQUIRE(rgba_sdf8.width == rgba.width);
  REQUIRE(rgba_sdf8.height == rgba.height);
  REQUIRE(rgba_sdf8.data.size() == pixel_count(rgba.width, rgba.height) * 4);

  auto rgba_sdf_f32_result = rgba.rgba_sdf_f32();
  REQUIRE(gfx::is_ok(rgba_sdf_f32_result));

  const auto &rgba_sdf_f32 = gfx::value(rgba_sdf_f32_result);
  REQUIRE(rgba_sdf_f32.width == rgba.width);
  REQUIRE(rgba_sdf_f32.height == rgba.height);
  REQUIRE(rgba_sdf_f32.data.size() == pixel_count(rgba.width, rgba.height) * 4);
}

TEST_CASE("Typst errors are surfaced as ADT errors", "[gfx][typst]") {
  auto layout = gfx::typst("#let =").layout();

  REQUIRE(gfx::is_error(layout));
  REQUIRE(gfx::error(layout).stage == gfx::TypstErrorStage::Compile);
  REQUIRE_FALSE(gfx::error(layout).message.empty());

  auto invalid_dpi = gfx::value(gfx::typst(fixed_page_typst()).layout()).rgba(0.0f);
  REQUIRE(gfx::is_error(invalid_dpi));
  REQUIRE(gfx::error(invalid_dpi).stage == gfx::TypstErrorStage::InvalidInput);
}
