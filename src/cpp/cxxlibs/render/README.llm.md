# Renderer foundations

Expression evaluation and rendering are separate for now. `gfx` owns color and
image values, `smodel` owns spatial placement and layout, and `render` starts with
the ray type. Spatial queries, materials and the rendering loop are the next step.

## Colors and images

`gfx::ColorEncoding` describes RGB primaries/white point, transfer function,
scene/display reference, luminance units and alpha association. It is a constant
template argument, so the same description is available both to the type system
and to code inspecting an image.

```cpp
import gfx;

using SceneColor = gfx::Color<gfx::encodings::ACEScg>;
SceneColor highlight{4.0f, 1.0f, 0.5f}; // Already scene-linear AP1 values.

constexpr auto pixel_encoding = gfx::encodings::ACEScg.with_alpha(
    gfx::AlphaMode::PremultipliedLinear);
gfx::Framebuffer<pixel_encoding> frame{1920, 1080};
frame[0, 0] = gfx::Color<pixel_encoding>{highlight};
auto image = std::move(frame).freeze();
```

All colors store RGBA in a `math::Vec<Channel, 4>`. Raw component construction
means the values are already in the specified encoding. Explicit converting
constructors use OpenColorIO for transfer functions and primary/white-point
conversion. Our wrapper handles alpha association. Linear and sRGB conversions
retain negative and above-one values. AP1 uses ACES white; Rec.709, Display P3 and
Rec.2020 use D65.

Primary conversions use OCIO's bundled
`cg-config-v4.0.0_aces-v2.0_ocio-v2.5`. The config is explicit, so the `OCIO`
environment variable does not change the meaning of a typed color. sRGB uses
OCIO's mirrored-negative curve and PQ uses its built-in ST-2084 transforms.
Processors are cached and reused, with lossless optimization settings. OCIO
evaluates RGB in float32 even for `Color<encoding, double>`; double storage does
not imply double-precision color conversion. Alpha bypasses OCIO, and copies
within the same encoding retain the storage type's precision.

Scene and display colors cannot be converted by these constructors. Neither can
relative and absolute luminance. Those transitions need an explicit view/output
transform, including exposure, tone/gamut mapping and a luminance scale; that API
is still to come. `Rec2100PQ` holds PQ code values. Its linear counterpart uses
nits, with no implicit reference-white multiplier. Conversion to PQ rejects
values outside 0–10000 nits, allowing only a small tolerance for conversion
roundoff. P3 red has a genuinely negative Rec.2020 blue component; handling that
requires an explicit gamut-mapping policy.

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
transfer curves when the RGB encoding is unchanged. Compositing and
mipmap generation should use linear premultiplied RGBA. In particular, Typst's
raster API returns `Image` values with encoded premultiplied sRGB channels in
[0, 1]; these need conversion before filtering in the scene working space.

`Framebuffer<encoding, Channel>` owns a mutable tensor with shape
`[height, width, 4]`. Row zero is the top, column zero the left. `pixels` exposes
the tensor; width and height are always read from its extents. New buffers are
transparent black. `freeze()` transfers storage into an `Image` whose immutable
tensor can be shared without copying pixels, and leaves the framebuffer empty.
Neither wrapper stores a second
set of dimensions or placement metadata. Integer packing and image output are
not implemented here.

Mutable indexing returns a borrowed pixel reference; assignment updates all four
channels. Read into a `Color`, or index a const framebuffer/image, to copy the
color value. Like tensor views, pixel references must not outlive the buffer or
be used after `freeze()`. Exchange pixels with `using std::swap; swap(a, b)` or
`std::ranges::swap`. Qualified `std::swap` is disabled for the borrowing proxy:
its temporary would alias an input instead of retaining a pixel value.

Color references:
[OCIO processors](https://opencolorio.readthedocs.io/en/v2.5.1/api/processors.html),
[ACEScg](https://docs.acescentral.com/encodings/acescg/),
[CSS Color](https://www.w3.org/TR/css-color-4/),
[PQ](https://www.w3.org/TR/css-color-hdr-1/).

## Object capabilities

`SObj` retains object identity. `get_capability<Transform>()` returns an optional
`Expr<Transform>` mapping local coordinates to global coordinates. Resolve it
when preparing a render/export descriptor and retain the expression; reading a
position or evaluating a frame then needs no capability lookup.

`Circle`, `Square`, and `TypstObj` inherit `CapSet<ConcreteType, Transform>` and
`Transformable`. `CapSet` builds a shared getter table and presence bitset from
its list of core capabilities. Queries through `SObj` use this table; only the
existing destructor is virtual. An object supplies
`capability(std::type_identity<Transform>) const`, either itself or through the
default `Transformable` implementation. The capability contract fixes the return
type, not the implementation.

The template belongs on concrete object declarations. `Derived` lets each getter
call that object's implementation, and the remaining template arguments name
its core capabilities. `Scene::objects` stores `shared_ptr<SObj>`, so renderers
and exporters can query a mixed collection through the same `SObj` API without
knowing any object's concrete type or capability pack. Runtime extensions remain
per-object registrations and do not need a new `CapSet` instantiation.

```cpp
math::Param<double> angle{0};
auto parent = std::make_shared<smodel::Circle>();
parent->translate(4, 0, 0);
smodel::Square square;
square.set_parent(parent).translate(2, 0, 0).rotate_z(angle).scale(0.5);
auto placement = *square.get_capability<smodel::Transform>();
angle = 0.7;
auto matrix = placement.evaluate();
```

`Transformable` stores a local-to-parent `Expr<Transform>`. Translation uses
parent axes; rotation and uniform scaling use local axes. `set_transform` replaces
the local expression. `set_parent` preserves that expression, so world placement
may change; passing `nullptr` removes the parent. A child retains its parent,
cycles are rejected, and a parent must supply a transform. The default provider
composes `parent_world * local` without evaluating either expression. Graphs
already captured by descriptors retain their old topology after reparenting or
other authoring changes: rebuild descriptors then. Updating a captured `Param`
continues to invalidate and update its dependent expressions normally.

`capabilities()` lists names and `std::type_index` return types without calling
providers. `has_capability<Transform>()` uses the core bitset. Runtime extensions
use `provide_capability("plugin.name", callback)` and named `get_capability`,
which returns `optional<any>`. An explicit `CapabilityDescription` plus an
`any`-returning callback supports registration when the value type is known at
runtime. Providers must return that declared type, and replacement cannot change
it. The `smodel.*` namespace is reserved for core capabilities.

A C++ extension can specialize `CapabilityTraits<MyCapability>` with `name` and
`value_type` to use typed `get_capability<MyCapability>()`. Named extensions use
an `unordered_map`; core queries use fixed slots. Python bindings and SDF payload
contracts are deferred; neither requires a second object hierarchy.

## Coordinates and layout

World space is right-handed and Z-up, with XY as the ground plane. Camera-local
axes are +X right, +Y up, looking along -Z. Frames have local XY bounds and a +Z
normal. Column-vector transforms compose as `parent * local`; rotations use
radians and the right-hand rule. `Transform` stores an unrestricted homogeneous
4x4 matrix, supporting both affine placement and projective mappings.

Entries are editable through `transform[row, column]`. Construction and
composition impose no affine or finite-value checks. `point(p)` returns
`xyz / w`, following the usual
[homogeneous point transform](https://www.pbr-book.org/4ed/Geometry_and_Transformations/Applying_Transformations).
`homogeneous(v)` returns all four components for clipping and points at infinity.
At `w == 0`, `point()` follows floating-point division and yields infinities/NaNs.

`direction(v, at_point)` transforms a tangent by differentiating `xyz / w` at
`at_point`, which defaults to the origin. Affine results are independent of that
point; projective results generally are not. The result is not normalized.

Translation, uniform scale and axis-rotation factories accept plain values or
Expr/Param inputs:

```cpp
math::Param<double> angle{0.0}, x{0.0};
auto animated = smodel::Transform::translation(x, 0.0, 0.0) *
                smodel::Transform::rotation_z(angle);
// Change the parameters, then evaluate the placement for this frame.
angle = 0.5;
smodel::Transform placement = animated.evaluate();
```

Plain inputs produce a `Transform`; Expr/Param inputs produce an
`Expr<Transform>`. Translation also accepts a `Vec3` or `Expr<Vec3>`. Expression
factories retain the original parameter nodes, and composition records `MatMul`.
Scalar trigonometry, tensor construction and representation casts remain visible
in the graph. Matrix construction uses inline storage, and each factory shares
its repeated zero/one constants. Transform descriptors expose their 4x4 double matrix, including a
borrowed buffer view for constants. Evaluated transforms are the renderer values;
building these expressions does not evaluate their inputs.

`LocalCoordinates` and `GlobalCoordinates` are distinct position types wrapping
`Vec3`; converting between them requires a transform. `to_global(transform, p)`
and `to_local(transform, p)` accept plain values or Expr/Param inputs, as do the
matching `Transformable` methods. Local coordinates refer to the object/frame
used for the conversion; their type does not distinguish individual objects.
Directions still use the explicit `Transform::direction` operation.

Forward coordinate expressions use casts, matrix products and the homogeneous
divide. `Transform::inverse()` rejects singular or nonfinite inputs. For
expressions, taking the inverse currently uses a CPU `apply` node, since there is
no inverse intrinsic yet. Its operand remains visible to graph inspection.

`Frame::rect` keeps the content's native coordinates; `Frame::transform` places
them in world space. A frame can be a content placement or a layout target. It
does not imply clipping, and an oriented frame is not a world-axis bounding box.

```cpp
import smodel;

// Native bounds of a 400 x 100 image or vector document.
smodel::Rect content{math::Vec2{{200, 50}}, math::Vec2{{400, 100}}};
auto target = smodel::front_frame(
    {math::Vec2{}, math::Vec2{{8, 6}}});
auto placed = smodel::place(content, target,
    {.sizing = smodel::FitWidth{8},
     .source = smodel::anchors::TopCenter,
     .target = smodel::anchors::TopCenter,
     .offset = math::Vec2{{0, -0.25}}});
```

`place` preserves `content` and computes a new transform. Sizing is uniform:
`UniformScale`, `FitWidth`, `FitHeight`, or `FitInside` the target. Anchors and
offsets are in target-local coordinates, so “top” rotates with the target.
`scale_to_width`, `scale_to_height`, `scale_to_fit` and `anchor_point` are also
available for direct calculations. `FitInside` can fit a horizontal or vertical
line using its nonzero dimension; fitting a point has no defined scale and throws.
`Anchor` is a `math::Vec2` alias with coordinates measured as fractions of the
bounds. `Layout` explicitly defaults both anchors to `anchors::Center`.

`front_frame` maps local right/up/normal to world +X/+Z/-Y, giving a front view
of the XZ plane. A camera with
`camera.frame = front_frame({}, math::Vec3{{0, -10, 0}})` faces the origin with
world +Z up. Default transforms remain identity until positioned explicitly.
Pixel centers map to frame coordinates with
`u = (column + 0.5) / width`, `v = 1 - (row + 0.5) / height`.

`render::Ray` contains only origin and direction. `at(t)` evaluates its parametric
line; `t` is a world distance only for a unit direction. Intersection intervals,
surface queries and ray differentials will be designed with the tracing API.

## Native scene content and raster resolution

`gfx::typst(code).layout()` compiles the first page to a `TypstLayout` containing
SVG and physical measurements. This remains vector content until a caller asks
for `layout.rgba(dpi)`. Measurements use Typst points (1/72 inch); `width_in()` and
`height_in()` derive inches. The raster is a `gfx::TypstRaster`, an `Image` with
normalized, encoded premultiplied sRGB channels, built through a `Framebuffer`.

Raster-to-SDF helpers live in `gfx:raster_sdf`, independently of Typst:

```cpp
auto layout = gfx::typst(code).layout().value();
auto image = layout.rgba(192).value();
auto transform = gfx::esdt::distance_transform(image).value();
auto distances = transform.distances;
auto colors = gfx::esdt::propagate_colors(image, transform).value();
```

`distances` is a float tensor `[height, width]` in raster pixels: negative inside,
positive outside. Alpha is interpreted as shape coverage, so material opacity
should be applied separately. Distances are neither clipped nor packed into an
alpha channel. Interpolation and reconstruction of coverage belong to the caller.

`distance_transform` retains distances and source pixel indices, so color
propagation can reuse one ESDT computation. Reuse requires the same coverage;
colors may change. `alpha_sdf(image)` computes only distances when no color
extension is needed. Coverage stays floating-point throughout the Rust boundary.

Color propagation is optional. It returns an `Image` in the input's RGB space
with straight alpha. Covered pixels keep their own colors, including translucent
pixels; only fully transparent pixels acquire RGB from covered neighbors. Alpha
is unchanged. Color association uses the common C++ color conversions, so HDR
RGB never passes through byte quantization. The morphing sample keeps colors
separate from distances and computes coverage only when producing each frame.

The intended evaluated scene retains native content: Typst SVG plus its bounds,
images, and identifiable shapes/SDFs. Rasterization is a consumer decision. The
CPU renderer may turn SVG into RGBA plus mipmaps; a Blender adapter should retain
supported vector geometry and convert or bake only what it needs. Blender's
[SVG importer](https://docs.blender.org/manual/en/latest/files/import_export/svg_curve.html)
has limited support, so preserving SVG in our scene does not imply every SVG can
be imported unchanged.

For offline animation, the proposed policy is a stable base raster resolution
per unchanged SVG over a shot or known interval, based on maximum projected
sampling demand with a margin. Changing the base raster grid can change edge
coverage even with mipmaps. A fixed pyramid removes that source of popping; it
does not replace spatial/temporal sampling or footprint-based filtering. Oblique
views may need anisotropic filtering, as described in
[PBRT's image textures](https://pbr-book.org/4ed/Textures_and_Materials/Image_Texture).
Interactive rendering can instead use cached resolution tiers with hysteresis.
This cache and resolution policy are not implemented yet.

Spatial queries and `findparams(expr)` remain open. Transparency should allow
continuation through further surfaces within a PBRT-style rendering model.
Rendering and export will consume descriptors from the scene objects, resolving
their supported capabilities during descriptor construction.
