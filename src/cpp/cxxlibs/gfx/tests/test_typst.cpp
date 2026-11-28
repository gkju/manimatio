#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <cstdint>
#include <format>
#include <initializer_list>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <variant>

import gfx;
import math;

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
  const auto unknown = gfx::typst("$abc$").layout();
  REQUIRE_FALSE(unknown);
  const auto &diagnostic = unknown.error().message;
  INFO(diagnostic);
  REQUIRE(diagnostic.starts_with("unknown variable: abc\nhint: "));
  REQUIRE(diagnostic.find("`a b c`") != std::string::npos);
  REQUIRE(diagnostic.find("SourceDiagnostic") == std::string::npos);

  auto invalid_dpi = gfx::typst(fixed_page_typst()).layout().value().rgba(0.0f);
  REQUIRE_FALSE(invalid_dpi.has_value());
  REQUIRE(invalid_dpi.error().stage == gfx::TypstErrorStage::InvalidInput);

  auto oversized = gfx::typst(fixed_page_typst()).dpi(1e9f).rgba();
  REQUIRE_FALSE(oversized);
  REQUIRE(oversized.error().stage == gfx::TypstErrorStage::Rasterize);
  REQUIRE(oversized.error().message.find("pixel limit") != std::string::npos);

  const std::string invalid_utf8(1, static_cast<char>(0xff));
  auto invalid_source = gfx::typst(invalid_utf8).layout();
  REQUIRE_FALSE(invalid_source);
  REQUIRE(invalid_source.error().stage == gfx::TypstErrorStage::InvalidInput);
  auto invalid_text = gfx::typst("#sys.inputs.label")
                          .with_inputs(gfx::typst_input("label", invalid_utf8))
                          .evaluate()
                          .layout();
  REQUIRE_FALSE(invalid_text);
  REQUIRE(invalid_text.error().stage == gfx::TypstErrorStage::InvalidInput);
  const auto invalid_svg = gfx::TypstLayout{invalid_utf8, {}}.rgba(96);
  REQUIRE_FALSE(invalid_svg);
  REQUIRE(invalid_svg.error().stage == gfx::TypstErrorStage::InvalidInput);
}

TEST_CASE("Typst format errors identify the source and keep their error stage", "[gfx][typst][expression]") {
  math::Param<double> t{0.5};
  const std::string pattern = "#let f(x) = { x }\n{}";
  const auto invalid = gfx::typst(pattern).format(t).evaluate();
  for (const auto &layout : {invalid.layout(), invalid.layout_content()}) {
    REQUIRE_FALSE(layout);
    REQUIRE(layout.error().stage == gfx::TypstErrorStage::InvalidInput);
    REQUIRE(layout.error().message.find(pattern) != std::string::npos);
  }
  const auto valid = gfx::typst(384, "#let f(x) = {{ x }}\n{}", t).evaluate();
  REQUIRE(valid.code() == "#let f(x) = { x }\n0.5");
  REQUIRE(valid.raster_dpi() == 384);
}

struct Tick {
  int number;
  explicit Tick(int number) : number(number) {}
};

TEST_CASE("Named Typst inputs distinguish characters from byte-sized integers",
          "[gfx][typst][expression]") {
  math::Param unit{'s'};
  auto label =
      gfx::typst(R"(#assert.eq(sys.inputs.byte, 115)
#assert.eq(sys.inputs.micro, "µ")
#assert.eq(sys.inputs.omega, "Ω")
#assert.eq(sys.inputs.star, "🌟")
#assert.eq(sys.inputs.slash, "/")
#("m/" + sys.inputs.unit))")
          .with_inputs(gfx::typst_input("unit", unit),
                       gfx::typst_input("byte", std::uint8_t{115}),
                       gfx::typst_input("micro", L'µ'), gfx::typst_input("omega", u'Ω'),
                       gfx::typst_input("star", U'🌟'),
                       gfx::typst_input("slash", u8'/'));
  REQUIRE(std::get<std::string>(label.evaluate().inputs().at("unit")) == "s");
  auto page = label.evaluate().layout();
  INFO((page ? "" : page.error().message));
  REQUIRE(page);
  unit = 'h';
  REQUIRE(std::get<std::string>(label.evaluate().inputs().at("unit")) == "h");
  REQUIRE_THROWS_AS(gfx::to_typst_value(char16_t{0xd800}), std::invalid_argument);
  REQUIRE_THROWS_AS(gfx::to_typst_value(char32_t{0x110000}), std::invalid_argument);
  // The last code point of each UTF-8 length.
  REQUIRE(std::get<std::string>(gfx::to_typst_value(U'\x7f')) == "\x7f");
  REQUIRE(std::get<std::string>(gfx::to_typst_value(U'߿')) == "߿");
  REQUIRE(std::get<std::string>(gfx::to_typst_value(u'￿')) == "￿");
  REQUIRE(std::get<std::string>(gfx::to_typst_value(U'\U0010ffff')) == "\U0010ffff");
  REQUIRE(std::get<std::string>(gfx::to_typst_value(std::string_view{"ab"})) == "ab");
  REQUIRE(std::get<std::string>(gfx::to_typst_value("ab")) == "ab");
  math::Param<std::string_view> symbol{"kg"};
  const auto bound = gfx::typst("").with_inputs(gfx::typst_input("symbol", symbol));
  REQUIRE(std::get<std::string>(bound.evaluate().inputs().at("symbol")) == "kg");
}
struct Phase {
  double radians{};
};
gfx::TypstValue to_typst_value(const Phase &phase) { return phase.radians; }

template <> struct std::formatter<Tick> : std::formatter<int> {
  auto format(const Tick &tick, std::format_context &context) const {
    return std::formatter<int>::format(tick.number, context);
  }
};

TEST_CASE("Typst formatting retains its explicit graph operands and owns "
          "literal text",
          "[gfx][typst][expression]") {
  math::Param time{0.5};
  math::Param tick{Tick{7}};
  int calls = 0;
  const auto phase = math::apply(
      [&](double t) {
        ++calls;
        return 2 * t;
      },
      time);
  auto label =
      gfx::typst("$z = sin({0:.1f})$, tick {1:03}, again {0:.2f}", phase, tick);
  const auto children = label.get_node()->get_children();
  REQUIRE(children.size() == 2);
  REQUIRE(children[0] == phase.get_node());
  REQUIRE(children[1] == tick.get_node());
  REQUIRE(calls == 0);
  REQUIRE(label.evaluate().code() == "$z = sin(1.0)$, tick 007, again 1.00");
  REQUIRE(calls == 1);
  time = 1.25;
  tick = Tick{23};
  REQUIRE(label.evaluate().code() == "$z = sin(2.5)$, tick 023, again 2.50");
  REQUIRE(calls == 2);

  auto owned = [&] {
    std::string units = "inches";
    char label[] = "radius";
    return gfx::typst("{{{}}} = {:.1f} {}")
        .dpi(192)
        .format(label, time, std::string_view{units});
  }();
  REQUIRE(owned.evaluate().code() == "{radius} = 1.2 inches");
  REQUIRE(owned.evaluate().raster_dpi() == 192);
  int samples[]{3, 5};
  auto values = gfx::typst("{} {} {}", samples, std::span{samples},
                           std::initializer_list<int>{1, 2});
  samples[0] = 8;
  REQUIRE(values.evaluate().code() == "[3, 5] [3, 5] [1, 2]");
  math::Param caption{gfx::typst("Hello")};
  STATIC_REQUIRE(
      std::is_same_v<decltype(caption), math::Param<gfx::TypstSource>>);
  REQUIRE(caption.get().code() == "Hello");
}

TEST_CASE("Named Typst inputs preserve the document and reach layout with "
          "their native types",
          "[gfx][typst][expression]") {
  const std::string code = R"typ(
#let p = sys.inputs
#assert.eq(type(p.phase), float)
#assert.eq(type(p.count), int)
#assert.eq(p.visible, true)
#assert.eq(p.at("display name"), "#panic()")
#assert.eq(p.series.values.at(1), 7)
#assert.eq(p.series.keys(), ("values", "name"))
#set page(width: p.phase * 1in, height: 1in, margin: 0pt)
#text(p.at("display name"))
)typ";
  math::Param phase{Phase{1}};
  math::Param<int> count{3};
  const auto bound = gfx::typst(code).dpi(144).with_inputs(
      gfx::typst_input("phase", phase), gfx::typst_input("count", count),
      gfx::typst_input("visible", true),
      gfx::typst_input("display name", "#panic()"),
      gfx::typst_input("series",
                       gfx::TypstJson{R"({"values":[1,7],"name":"ticks"})"}));
  const auto nodes = bound.get_node()->get_children();
  REQUIRE(nodes.size() == 5);
  REQUIRE(nodes.at(0) == phase.get_node());
  REQUIRE(nodes.at(1) == count.get_node());
  auto first = bound.evaluate();
  REQUIRE(first.code() == code);
  REQUIRE(first.raster_dpi() == 144);
  REQUIRE(std::get<std::int64_t>(first.inputs().at("count")) == 3);
  const auto first_page = first.layout();
  INFO((first_page ? "" : first_page.error().message));
  REQUIRE(first_page);
  REQUIRE(first_page->metrics().width_in() == Catch::Approx(1));
  phase = Phase{2};
  count = 8;
  auto second = bound.evaluate();
  REQUIRE(second.code() == code);
  REQUIRE(std::get<std::int64_t>(second.inputs().at("count")) == 8);
  const auto second_page = second.layout_content();
  INFO((second_page ? "" : second_page.error().message));
  REQUIRE(second_page);
  REQUIRE(second_page->metrics().width_in() == Catch::Approx(2));
  REQUIRE(std::get<double>(first.inputs().at("phase")) == 1);

  REQUIRE_THROWS_AS(gfx::typst("").with_inputs(gfx::typst_input("x", phase),
                                               gfx::typst_input("x", count)),
                    std::invalid_argument);
  REQUIRE_THROWS_AS(gfx::typst("")
                        .with_inputs(gfx::typst_input(
                            "large", std::numeric_limits<std::uint64_t>::max()))
                        .evaluate(),
                    std::out_of_range);
  const auto bad =
      gfx::typst("")
          .with_inputs(gfx::typst_input("data", gfx::TypstJson{"["}))
          .evaluate()
          .layout();
  REQUIRE_FALSE(bad);
  REQUIRE(bad.error().stage == gfx::TypstErrorStage::InvalidInput);
  REQUIRE(bad.error().message.find("data") != std::string::npos);
}
