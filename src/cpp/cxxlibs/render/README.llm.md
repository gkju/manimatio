# Renderer foundations

`smodel` describes scene objects, `math` evaluates their expressions, and
`render` traces camera and shadow rays on one CPU thread. `gfx` owns colors
and the tensor-backed framebuffer.

## CPU renderer

In the development shell, run `just preset=nix-release reconfigure` once, then
`just preset=nix-release snippet render sdf`. nix-release is an optimised
RelWithDebInfo build. The default nix-dev preset is an unoptimised Debug build,
and nix-release-lto (`just release`) adds ThinLTO across the C++ libraries, the
tests, the snippets and the Rust crate.

The demo animates a sphere above a finite floor lit by an isotropic point light. It writes
24 full-HD (1920×1080) float RGBA OpenEXR frames in ACEScg to
`build/frames/sdf-demo/` and sRGB PNGs in `preview/` using an OpenColorIO display
view. The executable accepts an output directory as its first argument.
The focused tests are in the `test_cxxlib_render` build target and executable.
To encode the display preview, run

```sh
ffmpeg -framerate 12 -i build/frames/sdf-demo/preview/sphere-%03d.png \
  -vf scale=out_color_matrix=bt709 -colorspace bt709 -color_primaries bt709 -color_trc iec61966-2-1 \
  -c:v libx264 -crf 15 -pix_fmt yuv420p -movflags +faststart build/frames/sdf-demo/sphere.mp4
```

`render::prepare(scene)` asks each object for its optional
`smodel::RenderDescription`. A surface supplies native geometry and material
bindings. A point light supplies intensity and uses its transformed origin for
its position. An object can also supply a list of placed surfaces, each with
its own identity and local placement. The returned `PreparedScene` is opaque:
it retains world-transform expressions and the material and geometry inputs,
and only `render_frame` reads it. Preparation lowers each smodel geometry kind
once. A native `SphereDesc` lowers to the exact local field
`length(p) - radius`, and an `SdfRenderDesc` is kept as is. Rectangles, disks
and Typst pages all become one drawing: a frame, a rectangular or elliptical
outline in that frame's local XY plane, and an optional raster image. Other
consumers can read the original descriptions directly.

```cpp
math::Param<double> radius{0.8};
auto sphere = std::make_shared<smodel::Surface>(smodel::SphereDesc{radius});
sphere->description.materials = {smodel::Diffuse{smodel::SceneColor{0.7f, 0.2f, 0.1f}}};
auto light = std::make_shared<smodel::PointLight>(
    smodel::PointLightDesc{smodel::SceneColor{40, 40, 40}});
light->translate(-2, 2, 3);
smodel::Scene scene{{sphere, light}};
auto prepared = render::prepare(scene);
auto target = render::make_render_target(); // 1920×1080
smodel::Camera3D camera;
camera.frame.transform = smodel::Transform::translation(0, 0, 4);
radius.set(1.2);
render::render_frame(prepared, camera, target, render::stratified_pattern(4));
```

Update animation Params between frames. Prepare again after structural edits
such as adding an object, reparenting it, or replacing a captured Expr. Views
of the same prepared field share its writable coordinate Params, so calls to
`render_frame` using that field must run sequentially. At each sample time
the CPU evaluates placements, materials and lights into a `cpu::RenderScene`
that its intersection and shading functions read. Its geometry is a closed
variant of a plane (every drawing) and a field. Each kind provides
`intersect` and `local_normal` overloads in local space, and a field also
chooses its material slot, so adding a kind is a compile error until all of
them exist.

Every `render_frame` call names its antialiasing pattern. A
`render::PixelPattern` is plain data: sample offsets in [0,1)² from a pixel's
top-left corner, y down, grouped into `period × period` cells that tile the
image, so pixel (row, col) uses `pattern.at(row, col)`. `render_frame` rejects
a pattern without that many cells or with an empty cell before it evaluates the
scene. `render::stratified_pattern(n)` is a deterministic variant of correlated
multi-jittered sampling. At the default 16 rays per pixel (n = 4), each cell of
a 4×4 grid gets one ray, and all 16 rays have distinct horizontal and vertical
positions. A horizontal or vertical edge can move through the pixel in 16
coverage steps. Adjacent pixels mirror x, so the pattern is a 2×2 tile, and each
pixel keeps its sample positions across frames. [Christensen, Kensler and Kilpatrick, §2.1](https://research.pixar.com/docs/2018.Others.CKK.pdf)
Authoring builds `stratified_pattern(RenderOptions::samples_per_axis)` before
preparing the scene.

Each ray contributes scene-linear premultiplied ACEScg and alpha with equal
weight. Samples are averaged in double precision and rounded to float when the
pixel is written. For a smaller preview, construct a
`render::RenderTarget{width, height}`.
To trace just the pixel center, pass `render::stratified_pattern(1)`.

For example, `smodel::make_sdf([](auto, auto, auto z) { return z; })`
describes the local XY plane. The factory creates the three coordinate Params
once. The marcher binds local points and calls the usual `Expr::evaluate()`.
To describe an existing expression directly, pass its three coordinate Params
to `SdfRenderDesc{expr, x, y, z}`. A field may use any subset of them.

A field is negative inside, in local units, and |f| never exceeds the distance
to the surface. Only the field's author knows how far it can overstate that
distance: a field whose gradient can reach L > 1 should be written as f / L.
The marcher sphere-traces from the near end of the ray's interval, stepping by
|f|, so it cannot cross the surface from outside or from inside. It reports a
hit once |f| ≤ 1e-4 local units, and a miss after 192 steps or at the far end
of the interval; an infinite far clip needs no special case. A nonfinite sample
is an error. Shading takes the normal from a six-sample central
difference, so a field that is zero with no gradient at its hit, such as f ≡ 0,
is an error when that hit is shaded. This reverses 8293145's rule that such a
zero is a miss.

Placements must be finite and affine. A surface whose placement cannot be
inverted is skipped for that frame, so a scale may animate through zero or a
subnormal value. A drawing (rectangle, disk or Typst page) is placed by its
in-plane axes alone, so a zero scale along its normal keeps it visible; it is
skipped only when those axes span no area. A sphere or disk whose radius, or a
Typst page whose size, is zero or negative is hidden for that frame, so an
animated extent may pass through zero. A nonfinite radius or page size is an
error, and `prepare` rejects a `RectangleDesc` with negative or nonfinite
bounds. A camera whose placement has a collapsed axis is an error, checked once
per frame before any ray is traced. The intersector subtracts the
object's world origin before applying its inverse linear transform. This
preserves local detail when the object and camera are far from the world origin.
It normalizes each local SDF ray, marches in local units, and converts the hit
back to the incoming ray parameter. Drawings intersect their local XY plane
analytically; a disk tests its ellipse against half its bounds. At the closest
hit, geometry selects slot zero by default. An SDF can supply a `material_slot` expression using its local coordinate Params.
Each instance binds its slots to opaque `Diffuse` or `Emission` materials. The integrator
uses Lambertian reflection, inverse-square point lights and hard shadows.
Shadow rays start on the lit side of the surface. Their origin accounts for
the local hit tolerance and rounding along the world-space normal. [PBRT, §6.8](https://pbr-book.org/4ed/Shapes/Managing_Rounding_Error)

Emissive surfaces are visible directly. Misses write transparent black to the
scene-linear premultiplied target.

### Authoring a scene

```cpp
#include <chrono>
import math;
import render;
import smodel;

using namespace std::chrono_literals;

math::Param<double> time{0.0};
smodel::Animator anim{time};
anim.duration = 2s;

smodel::Scene scene;
auto circle = scene.add_circle(0.7);
circle->position[2] = math::sin(anim.t);
auto label = scene.add_typst("#set text(fill: white)\n$z = sin({:.2f})$", anim.t);
label->position[2] = -1.5;
label->layout.sizing = smodel::FitHeight{0.3};

smodel::Scene second;
second.add(circle);
anim.seek(0.5);
scene.render_still("out/poster.png");
render::render_frames(scene, anim, "out/frames", {.fps = 24});
```

Neither `smodel` nor `render` re-exports `math`, so code that names `math::`
types imports it itself.

`add(shared_ptr<T>)` returns the same typed handle. Adding it a second time to
the same scene is idempotent. Each scene owns its own membership, and the
object keeps its UUID, parent and expressions. `add<T>(args...)` constructs
custom objects in place. The built-in factories are `add_circle`,
`add_sphere`, `add_point_light` and `add_typst`. `scene.members` lists each
object once, as a `SceneMember{object, present}`; `add(object, present)` shows it
only while the `Expr<bool>` holds. Adding a member again with another
condition shows it while either holds, and a plain `add` shows it always.

Position components are `Expr<double>` handles in parent axes. Set one component
or assign a whole `Vec3` or `Expr<Vec3>` to `position`. A coordinate edit
replaces the previous formula for that axis, including displacements added by
`translate`. Rotation, scale and shear are retained. A supplied `Expr<Vec3>`
or `Expr<Transform>` still runs when another component needs its value. Under
perspective a translation can also affect the first three matrix columns.

Assigning a formula to a property connects it to that formula and its inputs.
The local variable can then be reused for a different formula.

```cpp
math::Param<double> height{1.0};
auto z = height * 2.0;
circle->position[2] = z;

z = height + 10.0;
height.set(3.0);          // The circle's Z is 6. The local z evaluates to 13.
circle->position[2] = z;  // The circle now uses height + 10.
```

Use a `Param` for an input you plan to change. If several properties should
switch formulas together, connect them to the same Param and call
`param.track(new_formula)`.

`Animator` accepts a shared time Param or creates one at zero. `t` reads
seconds. Frame export samples `start + i / fps` up to the authored timeline end.
Setting `duration` explicitly selects `[start, start + duration)`. With no
scheduled clips the default duration is one second. Export prepares the scene once and restores the previous
clock value or tracked expression when rendering finishes or throws.
`render::render_still(scene, file, options)` and
`render::render_frames(scene, animator, directory, options)` are the render
entry points; `scene.render_still(file)` and `scene.render_frames(animator, directory)`
forward to them. smodel declares those members, but `cxxlib_render` compiles their
definitions, so a target that calls them links `cxxlib_render`. Each checks a
destination before tracing into it. `render_frames` returns the number of EXRs
written, starting at `frame-000000.exr`. Stills use the current playhead. EXRs retain float
premultiplied ACEScg RGBA. PNG previews composite over a dark backdrop in
scene space, then apply `gfx::apply_srgb_display_view`, the OpenColorIO sRGB
display view of gfx's config.

`scene.camera` is an `Expr<Camera3D>` evaluated for each frame. It defaults to
`smodel::default_camera()`, an orthographic front view of an 8×4.5 frame from
(0, −10, 0) with world +Z up, which fills the default 16:9 output exactly. A
scene that authors no light gets `smodel::default_light()`, intensity
150 at (−3, −6, 5). Authored lights count even while presence hides them, so a
scene whose only light is present during one clip is unlit outside it.
Set `use_default_light = false` to render with authored lights alone.
Defaults are 1920×1080, four samples per axis and 24 fps. Run
`just snippet render authoring` for a complete example with a moving disk
and a Typst caption driven by the same clock.

### Embeddings and sequences

```cpp
smodel::Animator animator;
auto seq = animator.subsequence();
smodel::EmbeddedVector vec{1, 2, 3, 4};
smodel::EmbeddingSet groups{vec};
groups.use(seq);
scene.add<smodel::EmbeddingVisualiser>(groups);

auto circle = [](double u) {
  const double a = 2 * std::numbers::pi * u;
  return math::Vec3{{std::cos(a), 0, std::sin(a)}};
};
seq.anim(vec.morph(circle));
auto halves = vec.partition({{0, 1}, {2, 3}}, groups);
seq.anim(groups.push_away(1.5));
seq.anim(groups.morph_children(circle));
```

Each element starts at `(i, 0, 0)`. Assign any `Expr<Vec3>` to `vec.position(i)`.
Views share their elements like a span, so a const view edits them too.
A morph calls the supplied map once per element with `u = double(i) / n`.
Any Params in the result remain live. Pass `vec.morph(map, coordinates)` to
choose the samples yourself, including pairs such as `(u, v)` for a surface.
For an unrestricted path, `vec.morph_to(targets, from)` accepts one starting
expression per element. For example, a path `velocity * animator.t` interrupted
at two seconds can start its next clip from `velocity * 2.0`.

`seq.anim(action, 2s)` gives the action one clip. Use `clip.t` for elapsed
seconds, `clip.T` for absolute seconds, and `clip.progress` for a fraction from
zero to one. Both clocks hold at the endpoints. A sequence grows with its clips.
Starting a later sibling fixes the earlier sequence's end. A morph holds its
target expression after the clip. `scene.add(guide, clip.active)` displays any
ordinary drawable during that clip only; a sequence's `active` works the same way.

Partition indices are relative to the parent view. Lists keep the parent's
element order. `cyclic_slice(first, count)` wraps at its end and starts at
`first % size`. At the cursor, `groups.active()` switches from the parent to
its children. `groups.placed_positions()` returns position expressions in the
visualiser's frame, in the original element order. `push_away` moves each child
`distance` along the unit direction from its parent's centroid to its own. A child whose centroid lies
within 1e-9 of its parent's instead takes a direction spread around the XZ plane
by its order among its sibling groups. Explicit directions, one per group, are
used verbatim as `direction * distance`: a zero direction leaves its group in
place, and a longer one pushes further.

The visualiser uses disks by default. Supply a callable from a value to a
`SurfaceDesc` for other markers. The embeddings snippet uses numbered Typst
markers and a ring shown during the first morph only. These commands render its five-second preview.

```sh
cmake --build --preset nix-release --target snippet_cxxlib_render_embeddings
build/nix-release/snippets/snippet_cxxlib_render_embeddings build/frames/embeddings-preview --preview
```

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
frame.set(0, 0, gfx::Color<pixel_encoding>{highlight});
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
environment variable does not change the meaning of a typed color. gfx loads it
once; `gfx::apply_srgb_display_view(rgba, width, height)` maps packed ACEScg
RGBA through the same config's sRGB display view in place, leaving alpha
alone. sRGB uses OCIO's mirrored-negative curve and PQ uses its built-in
ST-2084 transforms. Processors use lossless optimization settings. OCIO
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

Indexing a framebuffer or image returns a copy of the pixel as a const `Color`,
so editing a read can never write into the buffer. `set(row, column, color)`
writes all four channels and accepts only a color in the framebuffer's
encoding; convert other colors explicitly first. Both go through the tensor's
strides, so the framebuffer needs no particular memory layout.

Color references:
[OCIO processors](https://opencolorio.readthedocs.io/en/v2.5.1/api/processors.html),
[ACEScg](https://docs.acescentral.com/encodings/acescg/),
[CSS Color](https://www.w3.org/TR/css-color-4/),
[PQ](https://www.w3.org/TR/css-color-hdr-1/).

## Object capabilities

`SObj` retains object identity, the parent link and capability lookup. Transform
state and composition belong to the optional transform capability, defined in
`:transformable`. `get_capability<Transform>()` returns an optional
`TransformFrames` containing the object's frame expressions:

| Accessor | Mapping |
| --- | --- |
| `local_transform()` | Object-local to inherited parent frame |
| `parent_world_transform()` | Inherited parent frame to world |
| `world_transform()` | Object-local to world |

Each accessor returns an `Expr<Transform>`. World is composed once as
`parent_world * local`; subsequent reads retain that same graph. Parents without
a transform capability contribute no spatial mapping: lookup walks to the nearest
ancestor that provides one and uses its world expression. If no ancestor provides
a transform, parent-world is identity and local/world share a node. Skipped
parents retain their hierarchy links and do not gain a transform capability.
The capability also supplies `to_global` and `to_local` for typed positions.
Resolve it when preparing a render/export descriptor and retain its expressions;
evaluating a frame then needs no capability lookup or cast to a particular
provider class.

`Circle`, `Group`, and `TypstObj` register the transform capability through
`CapSet` and inherit `Transformable`. Circle and Typst also provide a native
render description; a `Group` renders nothing and only places its children. These concrete types are final: the getter table dispatches to
the type named in `CapSet`, so subclassing would not replace its providers.
`CapSet` builds a shared getter table and presence bitset from
its list of core capabilities. Queries through `SObj` use this table; only the
existing destructor is virtual. An object supplies
`capability(std::type_identity<Transform>) const`, either itself or through the
default `Transformable` implementation. Every provider returns `TransformFrames`;
the contract fixes the available mappings, not how the object computes its local
expression. The free helper `transform_frames(owner, local)` in `:transformable`
applies the ancestor lookup and composes expressions while retaining parameter
dependencies.
Both default and custom providers can use it; `SObj` has no transform methods or
dependency on the spatial module.

The template belongs on concrete object declarations. `Derived` lets each getter
call that object's implementation, and the remaining template arguments name
its core capabilities. `Scene::members` holds each object as a `shared_ptr<SObj>`, so renderers
and exporters can query a mixed collection through the same `SObj` API without
knowing any object's concrete type or capability pack. Runtime extensions remain
per-object registrations and do not need a new `CapSet` instantiation. An empty
`CapSet<ConcreteType>` is valid; duplicate core slots are compile-time errors.
`CapSet::provides_capability<C>` exposes the declared capabilities to constraints.

```cpp
math::Param<double> angle{0};
auto parent = std::make_shared<smodel::Circle>();
parent->translate(4, 0, 0);
smodel::Group group;
group.set_parent(parent).translate(2, 0, 0).rotate_z(angle).scale(0.5);
auto placement = *group.get_capability<smodel::Transform>();
angle = 0.7;
auto matrix = placement.world_transform().evaluate();
```

`Transformable` stores a local-to-parent `Expr<Transform>`. Translation uses
parent axes; rotation and uniform scaling use local axes. `set_transform` replaces
the local expression. Translation accepts plain values, Exprs and Params for
x/y/z, and `set_transform` accepts an `Expr<Transform>`. The frame readers use
the same stored expression and resolve the current parent chain.

Objects using `Transformable` must register `Transform` in their `CapSet` and
inherit its capability implementation unchanged. Overriding that provider with
unrelated state while keeping the mixin's mutators is unsupported. For custom
transform logic, inherit `CapSet<ConcreteType, Transform>` directly and supply
the provider and authoring methods together. A member `Transformable` can also
be used by forwarding its `frames(owner)`, as below.

Transform expressions retain their matrix-product nodes even when both operands
are constants. CPU evaluation caches values without rewriting the graph.
Graph evaluation and ancestor lookup are recursive. Frame queries walk the
current ancestry without a persistent per-object cache, including changes made
by custom providers.

The default provider can also be an object member:

```cpp
class ImageObject : public smodel::CapSet<ImageObject, smodel::Transform> {
  smodel::Transformable placement;

public:
  smodel::TransformFrames capability(std::type_identity<smodel::Transform>) const {
    return placement.frames(*this);
  }
};
```

`SObj::set_parent` changes only the hierarchy; passing `nullptr` removes the
parent. Any scene object may be a parent or child. A child retains its parent,
and cycles are rejected even when none of the objects have transforms. For an
object with a transform, reparenting preserves its local expression, so world
placement may change. Graphs already captured by descriptors retain their old
topology after reparenting or other authoring changes: resolve the capability
again and rebuild descriptors then. Updating a captured `Param` continues to
invalidate and update its dependent expressions normally.

For a chain of transformable objects, these mappings correspond to ordinary
object parenting in Blender: its
[`matrix_local` and `matrix_world`](https://docs.blender.org/api/5.4/bpy.types.Object.html#bpy.types.Object.matrix_local)
expose parent-relative and world transforms. Blender additionally stores
[`matrix_parent_inverse`](https://developer.blender.org/docs/features/objects/transform/)
as an offset set during parenting. It is not the parent's current world matrix
or a continuously recomputed inverse. We do not yet implement that offset or
Blender's constraints and bone-parenting rules.

`capabilities()` lists names and `std::type_index` return types without calling
providers. `has_capability<Transform>()` uses the core bitset. Runtime extensions
use `provide_capability("plugin.name", callback)` and named `get_capability`,
which returns `optional<any>`. An explicit `CapabilityDescription` plus an
`any`-returning callback supports registration when the value type is known at
runtime. Providers must return that declared type, and replacement cannot change
it. Callbacks returning `std::any` require the explicit description overload;
the name-only overload infers a concrete return type. Extension listing order is
unspecified. Empty functions and null function pointers are rejected at
registration, including when replacing an existing provider. The `smodel.*`
namespace is reserved for core capabilities.

A C++ extension can specialize `CapabilityTraits<MyCapability>` with `name` and
`value_type` to use typed `get_capability<MyCapability>()`. Named extensions use
an `unordered_map`; core queries use fixed slots. Typed lookup also checks the
registered return type: a mismatch gives `false` from `has_capability` and an
empty optional from `get_capability`, without calling the provider.

## Future: object expressions (deferred)

Objects could themselves be expressions, with their properties and parent object
expression as operands. Authoring operations would derive new object expressions:
translate, change a material, or attach to a different parent. `Param` would remain
the explicit place for changing inputs or tracking a different expression.
`ObjExpr` is a working name here, not an implemented type.

The parent relation would be an actual graph dependency. A parent slot could use
`parent.track(next_parent_expr)` to replace that dependency. The existing
`ParamNode::track` already replaces operand edges, rejects cycles and invalidates
dependents; expression evaluation already caches results. If each object's parent
is an operand, hierarchy cycles are graph cycles, so this needs no separate
parent-list type or cycle/invalidation system. Non-transformable parents would
still be dependencies; only their spatial contribution would be skipped.

An `Expr<SObj*>` alone does not establish this relationship: reading mutable
fields through its pointer in a callback does not register those reads as graph
edges. The object expression must depend on the property and parent expressions
that determine its value. Whether that value is an evaluated object or an owning
object handle, and how identity is preserved across derived expressions, remains
to be decided.

Renderers and exporters would consume the evaluated descriptions and capabilities.
Keep capability inspection and numerical transform operations visible in the
graph. CPU evaluation can follow changes made through `track`; compiled callables
would retain the topology captured at compilation and need explicit recompilation
after rewiring, as with other expression graphs.

This is deferred. For now, objects retain ordinary parent links and optional
capabilities. Captured `TransformFrames` follow their parameter inputs; hierarchy
changes require querying the capability again and rebuilding descriptors.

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

Translation, uniform and per-axis scale, and axis-rotation factories accept plain values or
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
factories retain the original parameter nodes, and composition of nonconstant
expressions records `MatMul`.
Scalar trigonometry, tensor construction and representation casts remain visible
in the graph. Matrix construction uses inline storage, and each factory shares
its repeated zero/one constants. Transform descriptors expose their 4x4 double matrix, including a
borrowed buffer view for constants. Evaluated transforms are the renderer values;
parameter-dependent inputs remain unevaluated during authoring.

`LocalCoordinates` and `GlobalCoordinates` are distinct position types wrapping
`Vec3`; converting between them requires a transform. `to_global(transform, p)`
and `to_local(transform, p)` accept plain values or Expr/Param inputs, as do the
matching `Transformable` methods. Local coordinates refer to the object/frame
used for the conversion; their type does not distinguish individual objects.
Directions still use the explicit `Transform::direction` operation.

Forward coordinate expressions use casts, matrix products and the homogeneous
divide. `Transform::inverse()` delegates matrix computation to `math::inverse`.
For affine matrices it takes the inverse of the 3x3 linear block, then computes
the inverse translation as `-L^-1 * t`. Translation cannot make that linear block
singular. The exact bottom row `[0, 0, 0, 1]` selects this path; projective matrices
use the general 4x4 inverse. Singular/nonfinite matrices, unrepresentable results
and numerically unreliable solves are rejected. For expressions, taking the
inverse currently uses a CPU `apply` node, since there is
no inverse intrinsic yet. Its operand remains visible to graph inspection.

`Frame::rect` keeps the content's native coordinates; `Frame::transform` places
them in world space. A frame can be a content placement or a layout target. It
does not imply clipping, and an oriented frame is not a world-axis bounding box.

```cpp
import math;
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
`anchor_point` is also available for direct calculations. Both rectangles must be
finite with nonnegative extents, and every scale must be finite and positive, so
`FitInside` throws for a line or a point; fit a line along its length with
`FitWidth` or `FitHeight`.
`Anchor` is a `math::Vec2` alias with coordinates measured as fractions of the
bounds. `Layout` explicitly defaults both anchors to `anchors::Center`.

`front_frame` maps local right/up/normal to world +X/+Z/-Y, giving a front view
of the XZ plane. A camera with
`camera.frame = front_frame({}, math::Vec3{{0, -10, 0}})` faces the origin with
world +Z up. Default transforms remain identity until positioned explicitly.
Pixel centers map to frame coordinates with
`u = (column + 0.5) / width`, `v = 1 - (row + 0.5) / height`.

The camera clips in local viewing depth. Perspective uses the vertical
FOV and target aspect and ignores `frame.rect`. Orthographic fits the complete
`frame.rect` with square pixels, and its center shifts the view.

## Native scene content and raster resolution

The Typst API lives in the `gfx:typst` partition. `gfx::typst(code).layout()`
compiles the first page to a `TypstLayout` containing SVG and physical
measurements. The page fits its content with no margin unless the source sets
its own page size: later set rules win. This remains vector content until a
caller asks for `layout.rgba(dpi)`. Measurements use Typst points (1/72 inch);
`width_in()` and `height_in()` derive inches. The raster is a
`gfx::TypstRaster`, an `Image` with normalized, encoded premultiplied sRGB
channels, built through a `Framebuffer`.

Both calls return values and throw on failure. Typst diagnostics (each message
followed by its hints, without line numbers, since the fit rule is prepended),
invalid `TypstJson` inputs and rasters past the pixel limit throw the bridge's
`rust::Error`, a `std::exception`. Source, input or SVG text that is not UTF-8,
and a DPI that is not finite and positive, throw `std::invalid_argument`.

Raster-to-SDF helpers live in `gfx:raster_sdf`, independently of Typst:

```cpp
auto image = gfx::typst(code).layout().rgba(192);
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
colors may change. `alpha_sdf(image)` returns just the distances. The ESDT
functions return `std::expected` with a message for an empty image or coverage
outside [0, 1].

Color propagation is optional. It returns an `Image` in the input's RGB space
with straight alpha. Covered pixels keep their own colors, including translucent
pixels; only fully transparent pixels acquire RGB from covered neighbors. Alpha
is unchanged. Color association uses the common C++ color conversions, so HDR
RGB never passes through byte quantization. The morphing sample keeps colors
separate from distances and computes coverage only when producing each frame.

A `TypstObj` keeps an `Expr<gfx::TypstSource>`. `add_typst` accepts a string,
an `Expr<std::string>`, a typed source or its Expr/Param. Its `TypstDesc` also
carries the layout rectangle (`target_bounds`) and layout options. Exporters can evaluate the source and
call `layout()` to obtain the first page as SVG. Scene labels fit their
content by default. Explicit page settings in the source take precedence.

`add_typst(pattern, args...)` uses C++ format syntax. Each argument supplies
one graph operand, so the caption updates when a supplied Param or Expr changes.
Plain values become constants. The caption copies C arrays, spans, string views
and initializer lists at authoring time. Formatted text becomes Typst markup.
Double literal braces as in `std::format`. Use `gfx::typst(384, pattern, args...)`
for a compile-time checked format string at 384 DPI. For a pattern loaded at
runtime, `gfx::typst(pattern).dpi(384).format(args...)` throws
`std::invalid_argument`, quoting the source, when the caption is evaluated with
a malformed format. Errors thrown while rendering reach the caller unchanged.

To pass values as data, bind the names the document reads from `sys.inputs`.
The source stays identical across frames. Changes to an input still trigger
layout and rasterization. [Typst system inputs](https://typst.app/docs/reference/foundations/sys/)

```cpp
auto formula = scene.add_typst(
    gfx::typst("$z = sin(#sys.inputs.phase)$").with_inputs(
        gfx::typst_input("phase", anim.t)));
```

Booleans, integers, floating-point numbers and strings retain their Typst types.
Character inputs supply text. For a character spanning multiple UTF-8 bytes, pass
a UTF-8 `std::string` or a `char32_t`; `wchar_t`, `char16_t` and `char32_t`
are encoded in C++, and a lone surrogate or a value past U+10FFFF throws
`std::invalid_argument`. Signed and unsigned bytes remain integers. String views
and string literals supply text, but binding any other range (an array, span or
vector) is a compile error, since Typst would receive its formatted text.
`gfx::TypstJson` carries arrays, dictionaries and null through Typst's JSON
conversion, preserving dictionary key order. A user type can provide a
`std::formatter` for text, or a `to_typst_value(const T&)` overload
in its namespace for a native value.

For an animated label with a suffix, reserve the changing field's width in
the document, e.g. `$t = #box(width: 1.4em)[${:.1f}$]$ s` for the demo's
one-digit seconds and tenths. The unit and the centered equation retain their
positions as digits change. To pin the start of a growing whole label, use
`layout.source = layout.target = smodel::anchors::TopLeft` with the default
uniform scale. [Typst inline boxes](https://typst.app/docs/reference/layout/box/)

The CPU renderer rasterizes that page when its source expression changes.
Each SVG raster is limited to 67,108,864 pixels. That is 256 MiB of RGBA8 in
Rust, but C++ keeps two float copies, the Typst raster and the ACEScg texture,
about 2 GiB at the limit.
One inch of native page size corresponds to one scene unit before layout.
The page and filled circles lie in the object's XZ plane, with +Z up.
SVG swatches use linearized sRGB as scene colors, with white at one. Texels
are converted to premultiplied ACEScg before bilinear filtering. Page coverage
transmits the uncovered share of camera and shadow rays. Hits whose depths
along a camera ray agree to a relative 1e-9 (about 1e-8 units at scene scale)
form one layer, so drawings authored on one plane share a layer despite
transform roundoff. Within a layer the first surface added is in front, the
opposite of manim, where later objects draw on top; the embeddings snippet
relies on this order. Partial coverage lets the next layer show through. Text
defaults to white emission multiplied by the SVG colors. A Blender adapter can consume
the vector geometry directly. Blender's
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
The current renderer uses a fixed source DPI (96 by default). Use
`gfx::typst(code).dpi(384)` for a larger label. Automatic DPI selection and
mipmaps are future work.
