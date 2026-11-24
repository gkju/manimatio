#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>

import gfx;
import math;

using namespace gfx;

TEST_CASE("Color conversions preserve their reference and luminance units",
          "[gfx][color]") {
  using SceneColor = Color<encodings::ACEScg>;
  using DisplayColor = Color<encodings::SRGB>;
  using PqColor = Color<encodings::Rec2100PQ>;

  STATIC_REQUIRE_FALSE(std::is_constructible_v<DisplayColor, SceneColor>);
  STATIC_REQUIRE_FALSE(std::is_constructible_v<SceneColor, DisplayColor>);
  STATIC_REQUIRE_FALSE(std::is_constructible_v<PqColor, DisplayColor>);
  STATIC_REQUIRE_FALSE(
      std::is_convertible_v<DisplayColor, Color<encodings::DisplayP3>>);

  const SceneColor color{math::Vec<float, 4>{{4.0f, -0.5f, 0.25f, 0.75f}}};
  const Color<encodings::ACEScg, double> precise{color};
  REQUIRE(precise[0] == 4.0);
  REQUIRE(precise[1] == -0.5);
  REQUIRE(precise[3] == 0.75);
}

TEST_CASE("sRGB conversion keeps HDR and out-of-gamut values", "[gfx][color]") {
  const Color<encodings::SRGB, double> encoded{0.5, -0.5, 2.0, 0.25};
  const Color<encodings::LinearSRGB, double> linear{encoded};
  REQUIRE(linear[0] == Catch::Approx(0.21404114048223255));
  REQUIRE(linear[1] == Catch::Approx(-0.21404114048223255));
  REQUIRE(linear[2] > 1.0);
  REQUIRE(linear[3] == 0.25);

  const Color<encodings::SRGB, double> round_trip{linear};
  for (auto channel : {0, 1, 2, 3})
    REQUIRE(round_trip[channel] == Catch::Approx(encoded[channel]));
}

TEST_CASE("RGB primary conversion includes white-point adaptation",
          "[gfx][color]") {
  const Color<encodings::SRGB, double> red{1, 0, 0};
  const Color<encodings::DisplayP3, double> p3_red{red};
  REQUIRE(p3_red[0] == Catch::Approx(0.9174875573));
  REQUIRE(p3_red[1] == Catch::Approx(0.2002868077));
  REQUIRE(p3_red[2] == Catch::Approx(0.1385605912));

  const Color<encodings::SceneLinearRec709, double> neutral{2, 2, 2};
  const Color<encodings::ACEScg, double> aces_neutral{neutral};
  for (auto channel : {0, 1, 2})
    REQUIRE(aces_neutral[channel] == Catch::Approx(2.0));

  const Color<encodings::ACEScg, double> aces{4, -0.1, 0.5};
  const Color<encodings::SceneLinearRec709, double> rec709{aces};
  const Color<encodings::ACEScg, double> round_trip{rec709};
  for (auto channel : {0, 1, 2})
    REQUIRE(round_trip[channel] == Catch::Approx(aces[channel]));
}

TEST_CASE("Alpha association distinguishes linear and encoded RGB",
          "[gfx][color]") {
  constexpr auto associated_linear =
      encodings::SRGB.with_alpha(AlphaMode::PremultipliedLinear);
  constexpr auto associated_encoded =
      encodings::SRGB.with_alpha(AlphaMode::PremultipliedEncoded);
  constexpr auto linear_pixels =
      encodings::LinearSRGB.with_alpha(AlphaMode::PremultipliedLinear);
  const Color<encodings::SRGB, double> straight{0.5, 0.25, 1.0, 0.25};

  const Color<associated_encoded, double> encoded{straight};
  REQUIRE(encoded[0] == Catch::Approx(0.125));
  REQUIRE(encoded[1] == Catch::Approx(0.0625));
  REQUIRE(encoded[2] == Catch::Approx(0.25));

  const Color<associated_linear, double> linear{straight};
  REQUIRE(linear[0] > encoded[0]);
  const Color<linear_pixels, double> decoded{linear};
  REQUIRE(decoded[0] == Catch::Approx(0.05351028512055814));
  REQUIRE(decoded[2] == Catch::Approx(0.25));
  REQUIRE(decoded[3] == 0.25);

  const Color<encodings::SRGB, double> from_linear{linear};
  const Color<encodings::SRGB, double> from_encoded{encoded};
  for (auto channel : {0, 1, 2, 3}) {
    REQUIRE(from_linear[channel] == Catch::Approx(straight[channel]));
    REQUIRE(from_encoded[channel] == Catch::Approx(straight[channel]));
  }

  const Color<associated_encoded, double> transparent{0.2, 0.4, 0.8, 0};
  const Color<encodings::SRGB, double> unassociated{transparent};
  for (auto channel : {0, 1, 2, 3})
    REQUIRE(unassociated[channel] == 0.0);
}

TEST_CASE("PQ conversion uses absolute luminance without hidden tone mapping",
          "[gfx][color]") {
  using Linear = Color<encodings::LinearRec2020Nits, double>;
  using PQ = Color<encodings::Rec2100PQ, double>;
  const Linear luminance{100, 10000, 0, 0.5};
  const PQ encoded{luminance};
  REQUIRE(encoded[0] == Catch::Approx(0.5080784215));
  REQUIRE(encoded[1] == Catch::Approx(1.0));
  REQUIRE(encoded[2] == Catch::Approx(7.3095590258e-7).margin(1e-10));
  REQUIRE(encoded[3] == 0.5);
  const Linear decoded{encoded};
  REQUIRE(decoded[0] == Catch::Approx(100.0));
  REQUIRE(decoded[1] == Catch::Approx(10000.0));
  REQUIRE(decoded[2] == Catch::Approx(0.0).margin(1e-10));

  const Linear negative{-1, 0, 0}, too_bright{10001, 0, 0};
  const PQ invalid_code{1.1, 0, 0};
  REQUIRE_THROWS_AS(PQ{negative}, std::domain_error);
  REQUIRE_THROWS_AS(PQ{too_bright}, std::domain_error);
  REQUIRE_THROWS_AS(Linear{invalid_code}, std::domain_error);
}

TEST_CASE(
    "PQ absorbs rounding at peak white but rejects actual gamut violations",
    "[gfx][color]") {
  constexpr ColorEncoding rec709_nits{
      RgbSpace::Rec709, TransferFunction::Linear, ColorReference::Display,
      LuminanceUnit::Nits};
  constexpr ColorEncoding p3_nits{RgbSpace::DisplayP3, TransferFunction::Linear,
                                  ColorReference::Display, LuminanceUnit::Nits};
  const Color<encodings::Rec2100PQ, double> white{
      Color<rec709_nits, double>{10000, 10000, 10000}};
  for (auto channel : {0, 1, 2})
    REQUIRE(white[channel] == Catch::Approx(1.0));

  const Color<p3_nits, double> red{100, 0, 0};
  const Color<encodings::LinearRec2020Nits, double> converted{red};
  REQUIRE(converted[2] < -0.1); // P3 red really lies outside Rec.2020.
  REQUIRE_THROWS_AS((Color<encodings::Rec2100PQ, double>{red}),
                    std::domain_error);

  const auto check_round_trip = []<typename Channel>() {
    using PQ = Color<encodings::Rec2100PQ, Channel>;
    using Associated =
        Color<encodings::Rec2100PQ.with_alpha(AlphaMode::PremultipliedLinear),
              Channel>;
    for (int step = 1; step <= 1000; ++step) {
      const PQ original{1, 1, 1, Channel(step) / 1000};
      INFO("alpha = " << original[3]);
      const PQ restored{Associated{original}};
      REQUIRE(restored[0] == Catch::Approx(1.0).margin(1e-6));
    }
  };
  check_round_trip.template operator()<float>();
  check_round_trip.template operator()<double>();
}

TEST_CASE("Associated color conversion preserves zero-alpha emission",
          "[gfx][color]") {
  constexpr auto aces =
      encodings::ACEScg.with_alpha(AlphaMode::PremultipliedLinear);
  constexpr auto rec709 =
      encodings::SceneLinearRec709.with_alpha(AlphaMode::PremultipliedLinear);
  const Color<aces, double> glow{2, 1, 0.5, 0};
  const Color<rec709, double> converted{glow};
  const Color<encodings::SceneLinearRec709, double> expected{
      Color<encodings::ACEScg, double>{2, 1, 0.5}};
  for (auto channel : {0, 1, 2})
    REQUIRE(converted[channel] == Catch::Approx(expected[channel]));
  REQUIRE(converted[3] == 0);
}

TEST_CASE("Encoded alpha changes do not round-trip the transfer curve",
          "[gfx][color]") {
  using Straight = Color<encodings::SRGB, double>;
  using Associated =
      Color<encodings::SRGB.with_alpha(AlphaMode::PremultipliedEncoded),
            double>;
  const Straight original{0.123456789, -0.345678901, 1.23456789, 0.5};
  const Associated associated{original};
  const Straight restored{associated};
  for (auto channel : {0, 1, 2}) {
    REQUIRE(associated[channel] == original[channel] * 0.5);
    REQUIRE(restored[channel] == original[channel]);
  }
}

TEST_CASE("Nonlinear primary conversions retain associated RGB and alpha",
          "[gfx][color]") {
  constexpr ColorEncoding linear_p3{
      RgbSpace::DisplayP3, TransferFunction::Linear, ColorReference::Display,
      LuminanceUnit::Relative, AlphaMode::PremultipliedLinear};
  constexpr auto encoded_rec709 =
      encodings::SRGB.with_alpha(AlphaMode::PremultipliedLinear);

  for (double alpha : {0.0, 0.123456789012345, 0.5, 1.0}) {
    INFO("alpha = " << alpha);
    const Color<linear_p3, double> original{2, -0.2, 0.5, alpha};
    const Color<encoded_rec709, double> converted{original};
    const Color<linear_p3, double> restored{converted};
    REQUIRE(converted[0] > 1.0);
    REQUIRE(converted[1] < 0.0);
    for (auto channel : {0, 1, 2})
      REQUIRE(restored[channel] ==
              Catch::Approx(original[channel]).margin(2e-6));
    REQUIRE(converted[3] == alpha);
    REQUIRE(restored[3] == alpha);
  }
}
