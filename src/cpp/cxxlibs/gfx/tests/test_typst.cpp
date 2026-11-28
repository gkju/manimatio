#include "rust/cxx.h"
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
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
  const auto layout = gfx::typst(fixed_page_typst()).layout();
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
  const auto layout = gfx::typst(fixed_page_typst()).layout();
  const auto raster = layout.rgba(96.0f);
  REQUIRE(raster.width() == 192);
  REQUIRE(raster.height() == 96);
  REQUIRE(raster.pixels.size() == 192 * 96 * 4);
  REQUIRE(raster.encoding == gfx::encodings::SRGB.with_alpha(
                                 gfx::AlphaMode::PremultipliedEncoded));
  REQUIRE(raster[24, 48][3] == 1.0f);
  REQUIRE(raster[72, 144][3] == 0.0f);

  auto distances = gfx::esdt::alpha_sdf(raster);
  REQUIRE(distances.has_value());
  REQUIRE(distances->extent(0) == raster.height());
  REQUIRE(distances->extent(1) == raster.width());
  REQUIRE((*distances)[24, 48] < 0.0f);
  REQUIRE((*distances)[72, 144] > 0.0f);

  const auto larger = layout.rgba(192.0f);
  REQUIRE(larger.width() == 384);
  REQUIRE(larger.height() == 192);
}

TEST_CASE("Typst raster preserves encoded premultiplied color",
          "[gfx][typst]") {
  const auto raster = gfx::typst(R"(
#set page(width: 1in, height: 1in, margin: 0pt)
#rect(width: 1in, height: 1in, fill: rgb("#ff000080"), stroke: none)
)")
                          .layout()
                          .rgba(96);
  const auto pixel = raster[48, 48];
  REQUIRE(pixel[0] == Catch::Approx(128.0f / 255));
  REQUIRE(pixel[1] == 0.0f);
  REQUIRE(pixel[2] == 0.0f);
  REQUIRE(pixel[3] == Catch::Approx(128.0f / 255));
  const gfx::Color<gfx::encodings::SRGB> straight(pixel);
  REQUIRE(straight[0] == Catch::Approx(1.0f));
}

TEST_CASE("Typst errors are thrown with readable diagnostics", "[gfx][typst]") {
  using Catch::Matchers::ContainsSubstring;
  using Catch::Matchers::StartsWith;
  REQUIRE_THROWS_WITH(gfx::typst("#let =").layout(), StartsWith("expected pattern"));
  REQUIRE_THROWS_WITH(gfx::typst("$abc$").layout(),
                      StartsWith("unknown variable: abc\nhint: ") && ContainsSubstring("`a b c`") &&
                          !ContainsSubstring("SourceDiagnostic"));

  const auto layout = gfx::typst(fixed_page_typst()).layout();
  REQUIRE_THROWS_AS(layout.rgba(0.0f), std::invalid_argument);
  REQUIRE_THROWS_AS(layout.rgba(1e9f), rust::Error);
  REQUIRE_THROWS_WITH(layout.rgba(1e9f), ContainsSubstring("pixel limit"));

  // rust::Str rejects text that is not UTF-8 before it reaches Rust.
  const std::string invalid_utf8(1, static_cast<char>(0xff));
  REQUIRE_THROWS_AS(gfx::typst(invalid_utf8).layout(), std::invalid_argument);
  const auto invalid_text = gfx::typst("#sys.inputs.label")
                                .with_inputs(gfx::typst_input("label", invalid_utf8))
                                .evaluate();
  REQUIRE_THROWS_AS(invalid_text.layout(), std::invalid_argument);
  REQUIRE_THROWS_AS(gfx::TypstLayout(invalid_utf8, {}).rgba(96), std::invalid_argument);
}

TEST_CASE("Typst format errors identify the source", "[gfx][typst][expression]") {
  math::Param<double> t{0.5};
  const std::string pattern = "#let f(x) = { x }\n{}";
  const auto invalid = gfx::typst(pattern).format(t);
  REQUIRE_THROWS_AS(invalid.evaluate(), std::invalid_argument);
  REQUIRE_THROWS_WITH(invalid.evaluate(), Catch::Matchers::ContainsSubstring(pattern));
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
  REQUIRE_NOTHROW(label.evaluate().layout());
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
  REQUIRE(first.layout().metrics().width_in() == Catch::Approx(1));
  phase = Phase{2};
  count = 8;
  auto second = bound.evaluate();
  REQUIRE(second.code() == code);
  REQUIRE(std::get<std::int64_t>(second.inputs().at("count")) == 8);
  REQUIRE(second.layout().metrics().width_in() == Catch::Approx(2));
  REQUIRE(std::get<double>(first.inputs().at("phase")) == 1);

  REQUIRE_THROWS_AS(gfx::typst("").with_inputs(gfx::typst_input("x", phase),
                                               gfx::typst_input("x", count)),
                    std::invalid_argument);
  REQUIRE_THROWS_AS(gfx::typst("")
                        .with_inputs(gfx::typst_input(
                            "large", std::numeric_limits<std::uint64_t>::max()))
                        .evaluate(),
                    std::out_of_range);
  const auto bad = gfx::typst("")
                       .with_inputs(gfx::typst_input("data", gfx::TypstJson{"["}))
                       .evaluate();
  REQUIRE_THROWS_WITH(bad.layout(), Catch::Matchers::StartsWith("Input data:"));
}

TEST_CASE("One compile lays out a page per frame of an input array", "[gfx][typst][expression]") {
  // Each frame is one entry of the array, so a sequence costs a single compile.
  const std::string code = R"typ(
#for (i, width) in sys.inputs.widths.enumerate() {
  if i > 0 { pagebreak() }
  rect(width: width * 1in, height: 0.5in, fill: black)
}
)typ";
  math::Param<std::string> widths{"[1, 2, 0.5]"};
  const auto source = gfx::typst(code).with_inputs(
      gfx::typst_input("widths", math::apply([](const std::string &json) { return gfx::TypstJson{json}; },
                                             widths)));
  const auto pages = source.evaluate().layout_pages();
  REQUIRE(pages.size() == 3);
  REQUIRE(pages[0].metrics().width_in() == Catch::Approx(1));
  REQUIRE(pages[1].metrics().width_in() == Catch::Approx(2));
  REQUIRE(pages[2].metrics().width_in() == Catch::Approx(0.5));
  for (const auto &page : pages) {
    REQUIRE(page.metrics().height_in() == Catch::Approx(0.5));
    // 72 DPI gives 72 pixels per inch, give or take the raster's rounding up.
    const auto raster = page.rgba(72);
    REQUIRE(double(raster.width()) == Catch::Approx(72 * page.metrics().width_in()).margin(1));
  }

  widths = "[3]";
  REQUIRE(source.evaluate().layout_pages().size() == 1);
  // An empty document still has its one blank page, as for layout().
  REQUIRE(gfx::typst("").layout_pages().size() == 1);
  REQUIRE_THROWS_WITH(gfx::typst("#let =").layout_pages(), Catch::Matchers::StartsWith("expected pattern"));
}
