# gfx

Typed colors, tensor-backed images, Typst documents and raster signed distance
fields. Typst compilation, SVG rasterization and the ESDT run in the Rust crate
(`src/rust`) behind a cxx bridge; color conversion uses OpenColorIO.

## Colors

`gfx::ColorEncoding` describes RGB primaries and white point, transfer function,
scene or display reference, luminance units and alpha association. It is a
constant template argument, so the same description is available both to the
type system and to code inspecting an image.

```cpp
import gfx;

using SceneColor = gfx::Color<gfx::encodings::ACEScg>;
SceneColor highlight{4.0f, 1.0f, 0.5f}; // Already scene-linear AP1 values.

constexpr auto pixel_encoding = gfx::encodings::ACEScg.with_alpha(
    gfx::AlphaMode::PremultipliedLinear);
gfx::Framebuffer<pixel_encoding> frame{1920, 1080};
frame.set(0, 0, gfx::Color<pixel_encoding>{highlight});
auto image = std::move(frame).freeze();
```

`gfx::encodings` names ACEScg, SceneLinearRec709, LinearSRGB, SRGB, DisplayP3,
LinearRec2020Nits and Rec2100PQ. All colors store RGBA in a
`math::Vec<Channel, 4>`. Raw component construction means the values are already
in the specified encoding. Explicit converting constructors use OpenColorIO for
transfer functions and primary/white-point conversion; the wrapper handles alpha
association. Linear and sRGB conversions retain negative and above-one values.
AP1 uses ACES white; Rec.709, Display P3 and Rec.2020 use D65.

Conversions use OCIO's bundled `cg-config-v4.0.0_aces-v2.0_ocio-v2.5`. The config
is explicit, so the `OCIO` environment variable does not change the meaning of a
typed color. gfx loads it once. sRGB uses OCIO's mirrored-negative curve and PQ
its built-in ST-2084 transforms, and conversion processors use lossless
optimization. OCIO evaluates RGB in float32 even for `Color<encoding, double>`;
double storage does not imply double-precision color conversion. Alpha bypasses
OCIO, and copies within the same encoding retain the storage type's precision.

`gfx::apply_srgb_display_view(rgba, width, height)` maps packed scene-linear
ACEScg RGBA, row by row, through the same config's sRGB display view in place,
leaving alpha alone.

Scene and display colors cannot be converted by these constructors, and neither
can relative and absolute luminance. Those transitions need an explicit
view/output transform, including exposure, tone/gamut mapping and a luminance
scale; that API is still to come. `Rec2100PQ` holds PQ code values, and a PQ
encoding must be display-referred in nits (a compile-time check). Its linear
counterpart uses nits, with no implicit reference-white multiplier. Decoding PQ
rejects code values outside [0, 1], and encoding rejects values outside 0–10000
nits, allowing only a small tolerance for conversion roundoff; both throw
`std::domain_error`. P3 red has a genuinely negative Rec.2020 blue component;
handling that requires an explicit gamut-mapping policy.

For linear RGB `c`, alpha `a` and encoding curve `E`, the alpha modes store:

| Mode | Stored RGB |
| --- | --- |
| Straight | `E(c)` |
| PremultipliedLinear | `E(a * c)` |
| PremultipliedEncoded | `a * E(c)` |

Alpha itself is never transfer-encoded. Conversions between linear-associated
colors preserve emission at zero alpha, as used by
[OpenEXR](https://openexr.com/en/latest/TechnicalIntroduction.html).
Unassociating zero-alpha pixels gives black because their straight RGB cannot be
recovered. Changes between straight and encoded-premultiplied alpha skip the
transfer curves when the RGB encoding is unchanged. Compositing and filtering
should use linear premultiplied RGBA; Typst rasters, which are encoded
premultiplied sRGB, need conversion first.

References:
[OCIO processors](https://opencolorio.readthedocs.io/en/v2.5.1/api/processors.html),
[ACEScg](https://docs.acescentral.com/encodings/acescg/),
[CSS Color](https://www.w3.org/TR/css-color-4/),
[PQ](https://www.w3.org/TR/css-color-hdr-1/).

## Images

`Framebuffer<encoding, Channel>` owns a `MutableTensor` with shape
`[height, width, 4]`. Row zero is the top, column zero the left. `pixels`
exposes the tensor, and width and height are always read from its extents. New
buffers are transparent black. `freeze()` transfers storage into an `Image`,
whose immutable tensor can be shared without copying pixels, and leaves the
framebuffer empty. Neither type stores a second set of dimensions or placement
metadata; integer packing and file output live with their users (render writes
EXR and PNG through OpenImageIO).

Indexing a framebuffer or image returns a copy of the pixel as a const `Color`,
so editing a read can never write into the buffer. `set(row, column, color)`
writes all four channels and accepts only a color in the framebuffer's
encoding; convert other colors explicitly first. Both go through the tensor's
strides, so an image needs no particular memory layout.

## Typst

`gfx::typst(code)` returns a `TypstSource`. `layout()` compiles its first page to
a `TypstLayout` holding SVG and `TypstMetrics`. The page fits its content with no
margin unless the source sets its own page size: later set rules win. It stays
vector content until a caller asks for `layout.rgba(dpi)`, a `gfx::TypstRaster`:
an `Image` with normalized, encoded premultiplied sRGB channels.

`layout_pages()` returns every page from one compile, each fitted the same way.
For a sequence of frames with changing inputs, pass the per-frame values as one
`TypstJson` array and emit a page per entry; that costs a single compile instead
of one per frame:

```cpp
auto pages = gfx::typst(R"(#for (i, w) in sys.inputs.widths.enumerate() {
  if i > 0 { pagebreak() }
  rect(width: w * 1in, height: 0.5in)
})").with_inputs(gfx::typst_input("widths", gfx::TypstJson{"[1, 2, 3]"}))
     .evaluate().layout_pages();
auto first = pages[0].rgba(192);
```

Measurements use Typst points (1/72 inch); `width_in()`, `height_in()` and
`aspect()` derive from them. The DPI helpers answer sizing questions without
rasterizing: `pixels_at(dpi)` rounds each side up to whole pixels, and
`dpi_for_width_px`, `dpi_for_height_px` and `dpi_for_fit_px(width, height)`
return the DPI that reaches a pixel size (zero when undefined). A source carries
its raster DPI, 96 by default, through `dpi(value)` and `raster_dpi()`.

Documents can import Typst packages, which are downloaded into the user's package
cache on first use (over native-tls, hence OpenSSL). Fonts come from the system
plus Typst's embedded set, and `datetime.today()` is the local date.

`layout()`, `layout_pages()` and `rgba()` throw on failure. Typst diagnostics (each message
followed by its hints, without line numbers, since the fit rule is prepended),
invalid `TypstJson` inputs, and rasterizing an empty page or one past 67,108,864
pixels throw the bridge's `rust::Error`, a `std::exception`. Source, input or
SVG text that is not UTF-8, and a DPI that is not finite and positive, throw
`std::invalid_argument`.

### Formatting and inputs

`gfx::typst(pattern, args...)` uses C++ format syntax and returns an
`Expr<TypstSource>`. Each argument supplies one graph operand, so the source
updates when a supplied Param or Expr changes; plain values become constants. C
arrays, spans, string views and initializer lists are copied at authoring time.
Formatted text becomes Typst markup, so double literal braces as in
`std::format`. `gfx::typst(384, pattern, args...)` checks the format string at
compile time and sets 384 DPI. For a pattern loaded at runtime,
`gfx::typst(pattern).dpi(384).format(args...)` throws `std::invalid_argument`,
quoting the source, when it is evaluated with a malformed format.

To pass values as data, bind the names the document reads from `sys.inputs`. The
source text stays identical across frames; changes to an input still trigger
layout and rasterization. [Typst system inputs](https://typst.app/docs/reference/foundations/sys/)

```cpp
math::Param<double> phase{0.0};
math::Expr<gfx::TypstSource> formula =
    gfx::typst("$z = sin(#sys.inputs.phase)$").with_inputs(
        gfx::typst_input("phase", phase));
```

`with_inputs` replaces `sys.inputs` and rejects duplicate names. Booleans,
integers, floating-point numbers and strings retain their Typst types; an integer
outside the signed 64-bit range throws `std::out_of_range`. Character inputs
supply text. For a character spanning several UTF-8 bytes, pass a UTF-8
`std::string` or a `char32_t`; `wchar_t`, `char16_t` and `char32_t` are encoded in
C++, and a lone surrogate or a value past U+10FFFF throws `std::invalid_argument`.
Signed and unsigned bytes remain integers. String views and string literals
supply text, but binding any other range (an array, span or vector) is a compile
error, since Typst would receive its formatted text. `gfx::TypstJson` carries
arrays, dictionaries and null through Typst's JSON conversion, preserving
dictionary key order. A user type can provide a `std::formatter` for text, or a
`to_typst_value(const T&)` overload in its namespace for a native value.

## Raster signed distance fields

`gfx:raster_sdf` works on any image, independently of Typst:

```cpp
auto image = gfx::typst(code).layout().rgba(192);
auto transform = gfx::esdt::distance_transform(image).value();
auto distances = transform.distances;
auto colors = gfx::esdt::propagate_colors(image, transform).value();
```

`distances` is a float tensor `[height, width]` in raster pixels: negative inside,
positive outside. Alpha is read as shape coverage, so material opacity should be
applied separately. Distances are neither clipped nor packed into an alpha
channel; interpolation and reconstruction of coverage belong to the caller.

`distance_transform` keeps the distances and, per pixel, the source pixel
supplying its color, so color propagation can reuse one ESDT computation. Reuse
requires the same coverage; colors may change. `alpha_sdf(image)` returns just
the distances. The ESDT functions return `std::expected` with a message for an
empty image, coverage outside [0, 1], or color sources of the wrong size.

Color propagation is optional. It returns an `Image` in the input's RGB space
with straight alpha. Covered pixels keep their own colors, including translucent
pixels; only fully transparent pixels take RGB from covered neighbors, and alpha
is unchanged. Color association uses the C++ color conversions, so HDR RGB never
passes through byte quantization.

`just snippet gfx main` morphs between two Typst renderings by blending their
distance fields: "Rust" into "C++" in `mono/`, and a cetz circle into a square
with propagated colors in `color/`, 60 PNG frames each under
`build/frames/gfx-demo/` or the directory in its first argument. It keeps colors
separate from distances and computes coverage only when producing each frame.
Its cetz import needs network access the first time.
