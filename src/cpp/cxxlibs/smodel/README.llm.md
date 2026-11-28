# smodel

The scene model: scene objects and their capabilities, transforms and typed
coordinates, layout, scenes, animation timing and embeddings. Objects describe
themselves through `math` expressions that a consumer such as `render` evaluates
for each frame. Unimplemented designs are in `DESIGN.llm.md`.

`smodel` re-exports neither `math` nor `gfx` (and `render` re-exports none of the
three), so code that names their types imports them itself.

## Authoring a scene

```cpp
#include <chrono>
import math;
import render;
import smodel;

using namespace std::chrono_literals;

int main() {
  math::Param<double> time{0.0};
  smodel::Animator anim{time};
  anim.duration = 2s;

  smodel::Scene scene;
  auto circle = scene.add_circle(0.7);
  circle->position[2] = math::sin(anim.t);
  auto label = scene.add_typst("#set text(fill: white)\n$z = sin({:.2f})$", anim.t);
  label->position[2] = -1.5;
  label->layout.sizing = smodel::FitHeight{0.3};

  anim.seek(0.5);
  scene.render_still("out/poster.png");
  scene.render_frames(anim, "out/frames", {.fps = 24});
}
```

`Scene::render_still` and `Scene::render_frames` forward to
`render::render_still` and `render::render_frames` (see
`../render/README.llm.md`). smodel declares them, but `cxxlib_render` compiles
their definitions, so a target that calls them links `cxxlib_render`.
`RenderOptions{width, height, samples_per_axis, fps, march}` configures both;
`march` is a `MarchSettings{hit_tolerance, max_steps, step_fraction}` for SDF
surfaces. `just
snippet render authoring` runs a complete example with a moving disk and a Typst
caption driven by the same clock.

### Members and presence

`add(shared_ptr<T>)` returns the same typed handle, `add(Obj<T>)` adds the object
an `Obj` handle owns, and `add<T>(args...)` constructs one in place. The
factories `add_circle(radius)`, `add_sphere(radius)`, `add_point_light(desc)` and
`add_typst(...)` cover the built-in objects. `scene.members` lists each object
once, as a `SceneMember{object, present}`. Adding an object again is idempotent;
`add(object, present)` shows it only while the `Expr<bool>` holds, a member added
again with another condition shows while either holds, and a plain `add` shows it
always. Presence gates drawing only. Each scene owns its own membership, so an
object can join several scenes and keeps its UUID, parent and expressions.

### Position and formulas

Every built-in object is `Transformable`. Its `position` holds three
`Expr<double>` coordinates in parent axes, kept apart from a basis expression for
rotation, scale and shear; the local `Expr<Transform>` is assembled from both on
demand and reused until a coordinate handle or the basis changes. Set one
component or assign a whole `Vec3` or `Expr<Vec3>` to `position`. A coordinate
edit replaces the previous formula for that axis, including displacements added
by `translate`, and drops it from the local transform; rotation, scale and shear
are retained. A supplied `Expr<Vec3>` or `Expr<Transform>` still runs while
another component needs its value.

`translate(x, y, z)` (or a `Vec3`/`Expr<Vec3>`) uses parent axes; `rotate_x/y/z`,
`scale(factor)` and `scale(x, y, z)` use local axes. Each accepts plain values,
Exprs and Params. `set_transform` replaces the local transform with a plain or
`Expr<Transform>`. An expression keeps its homogeneous origin, including points
at w = 0, and under perspective a later translation can also change the first
three matrix columns.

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
`param.track(new_formula)`. A renderer captures the expressions when it prepares
a scene, so assigning a new formula afterwards needs a new preparation, while
`track` does not.

### Camera and default light

`scene.camera` is an `Expr<Camera3D>` evaluated for each frame. It defaults to
`default_camera()`, an orthographic front view of an 8×4.5 frame from
(0, −10, 0) with world +Z up, which fills a 16:9 output exactly. A scene that
authors no light is lit by `default_light()`, intensity 150 at (−3, −6, 5).
Authored lights count even while presence hides them, so a scene whose only light
is present during one clip is unlit outside it. Set `use_default_light = false`
to render with authored lights alone. `Camera2D` holds a frame only; no renderer
consumes it yet.

### Typst labels

A `TypstObj` keeps an `Expr<gfx::TypstSource>`. Its `material` defaults to
white emission, which the renderer multiplies by the page's colors. `add_typst`
accepts a string, an `Expr<std::string>`, a `gfx::TypstSource` or its
Expr/Param, or a format pattern with arguments; `../gfx/README.llm.md` covers
formatting, `sys.inputs` bindings and DPI.
Labels fit their content by default, and explicit page settings in the source
take precedence. Before layout a page measures one scene unit per inch; `layout`
places it within `target_bounds` in the object's XZ plane, +Z up.

```cpp
auto formula = scene.add_typst(
    gfx::typst("$z = sin(#sys.inputs.phase)$").with_inputs(
        gfx::typst_input("phase", anim.t)));
```

For an animated label with a suffix, reserve the changing field's width in the
document, e.g. `$t = #box(width: 1.4em)[${:.1f}$]$ s` for one-digit seconds and
tenths; the unit and the centered equation then keep their positions as digits
change. To pin the start of a growing label, set
`layout.source = layout.target = smodel::anchors::TopLeft` with the default
uniform scale. [Typst inline boxes](https://typst.app/docs/reference/layout/box/)

## Animation and timing

`Animator` shares the caller's time Param, or creates one at zero, and exposes it
as `t`, unrestricted seconds; `seek(seconds)` moves it. `animator.timeline` is the
root `Sequence` and `animator.subsequence()` opens a child at its cursor.

`seq.anim(action, duration)` (one second by default) appends one clip at the
sequence's cursor and calls `action(clip)` at once to author it. Simultaneous
actions belong in one action: starting another clip from inside one throws. A
clip exposes `t` (elapsed seconds), `T` (absolute seconds), `progress` (zero to
one), `duration`, `before` and `active`; both clocks hold at the endpoints, and
`clip.morph(old, from, to)` holds `old` before the clip, blends during it and
holds `to` after. A sequence is a span too: it grows with its clips and its
children's. Starting a later sibling, or a clip on the parent, fixes a child's
end, after which appending to that child throws. `scene.add(guide, clip.active)`
displays any ordinary drawable during that clip only; a sequence's `active`
works the same way.

Frame export samples `start + i / fps` over `[start, start + duration)`. Without
an explicit `duration` the interval ends at the timeline's cursor, or lasts one
second when nothing is scheduled. Export restores the previous clock value, or
the clock's tracked expression, when rendering finishes or throws.

## Embeddings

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

Each element starts at `(i, 0, 0)` and has its own UUID. Assign any `Expr<Vec3>`
to `vec.position(i)`. Views share their elements like a span, so a const view
edits them too. A morph calls the supplied map once per element with
`u = double(i) / n`, and any Params in the result remain live. Pass
`vec.morph(map, coordinates)` to choose the samples yourself, including pairs
such as `(u, v)` for a surface; `vec.morph(animator, map)` schedules the morph on
the animator's timeline. For an unrestricted path, `vec.morph_to(targets, from)`
accepts one starting expression per element. For example, a path
`velocity * animator.t` interrupted at two seconds can start its next clip from
`velocity * 2.0`. A morph holds its target expression after the clip.

`partition` splits a current (not yet partitioned) group into children that
must be nonempty, disjoint and cover it. Indices are relative to the parent view,
and lists keep the parent's element order. `cyclic_slice(first, count)` starts
at `first % size` and wraps. The set must be bound to a sequence with
`use(sequence)` or `use(animator)`, or receive one as `partition`'s third
argument; at that sequence's cursor, `groups.active()` switches from the parent
to its children.
`groups.placed_positions()` returns position expressions in the visualiser's
frame, in the root's element order.

`push_away(distance)` moves each child `distance` along the unit direction from
its parent's centroid to its own. A child whose centroid lies within 1e-9 of its
parent's instead takes a direction spread around the XZ plane by its order among
its sibling groups. Explicit directions, one per current group in partition
order, are used verbatim as `direction * distance`: a zero direction leaves its
group in place, and a longer one pushes further. `morph_children(map)` morphs
every current group in one clip, sampling all targets before moving any.

`EmbeddingVisualiser` places one marker per root element, under that element's
id, at its placed position. It draws disks of radius 0.1 by default; supply a
callable from an element value to a `SurfaceDesc` for other markers. The
embeddings snippet uses numbered Typst markers and a ring shown during the first
morph only; `--preview` renders it at 640×360, 2×2 samples and 8 fps:

```sh
cmake --build --preset nix-release --target snippet_cxxlib_render_embeddings
build/nix-release/snippets/snippet_cxxlib_render_embeddings build/frames/embeddings-preview --preview
```

## Objects and render descriptions

| Object | Renders |
| --- | --- |
| `Circle` | a `DiskDesc` of its `radius`, with one `material` (Diffuse by default) |
| `Surface` | its `description`, a `SurfaceDesc` of any geometry kind |
| `PointLight` | its `PointLightDesc` at its transformed origin |
| `TypstObj` | a `TypstDesc` page of its `source`, `target_bounds` and `layout` |
| `EmbeddingVisualiser` | a list of `PlacedSurfaceDesc`, one marker per element |
| `Group` | nothing; it only places its children |

`RenderDescription`, the capability a renderer reads, is a `SurfaceDesc`
(geometry plus material slots, one `Diffuse` by default), a `PointLightDesc`
(isotropic radiant intensity in ACEScg) or a list of
`PlacedSurfaceDesc{id, placement, surface}`, each placed relative to its object.
Geometry kinds are `SdfRenderDesc`, `SphereDesc{radius}`, `RectangleDesc{rect}` in
the local XY plane, `DiskDesc{radius}` in the local XZ plane, and
`TypstDesc{source, target_bounds, layout}`. Materials are `Diffuse{reflectance}`
and `Emission{radiance}`, each an `Expr<SceneColor>`, where
`SceneColor = gfx::Color<gfx::encodings::ACEScg>`.

`smodel::make_sdf([](auto, auto, auto z) { return z; })` describes the local XY
plane. The factory creates the three coordinate Params once and calls the lambda
with them as `Expr<double>`. To describe an existing expression directly, pass
its three coordinate Params to `SdfRenderDesc{expr, x, y, z}`; a field may use any
subset of them, and an optional `material_slot` expression of the same Params
chooses the material. The renderer writes those Params for every sample, so
frames that share a field render one at a time. The distance contract is in
`../render/README.llm.md`.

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

Each accessor returns an `Expr<Transform>`. A `TransformFrames` composes world
once as `parent_world * local`, and its reads retain that graph. Parents without
a transform capability contribute no spatial mapping: lookup walks to the nearest
ancestor that provides one (`nearest_world_transform`) and uses its world
expression. If no ancestor provides a transform, parent-world is identity and
local and world share a node. Skipped parents retain their hierarchy links and do
not gain a transform capability. The frames also supply `to_global` and
`to_local` for typed positions. Resolve the capability when preparing a
render or export descriptor and retain its expressions; evaluating a frame then
needs no capability lookup or cast to a particular provider class.

The objects above register their core capabilities through `CapSet` and inherit
`Transformable`. They are final: the getter table dispatches to the type named
in `CapSet`, so subclassing would not replace its providers. `CapSet` builds a
shared getter table and presence bitset from its list of core capabilities.
Queries through `SObj` use this table; only the destructor is virtual. An object
supplies `capability(std::type_identity<C>) const` for each listed capability,
either itself or, for `Transform`, through the default `Transformable`
implementation. Every transform provider returns `TransformFrames`; the contract
fixes the available mappings, not how the object computes its local expression.
The free helper `transform_frames(owner, local)` applies the ancestor lookup and
composes expressions while retaining parameter dependencies. Both default and
custom providers can use it; `SObj` has no transform methods or dependency on the
spatial module.

The template belongs on concrete object declarations. `Derived` lets each getter
call that object's implementation, and the remaining template arguments name its
core capabilities. A `SceneMember` holds its object as a `shared_ptr<SObj>`, so
renderers and exporters can query a mixed collection through the same `SObj` API
without knowing any object's concrete type or capability pack. An empty
`CapSet<ConcreteType>` is valid; duplicate core slots are compile-time errors.
`CapSet::provides_capability<C>` exposes the declared capabilities to
constraints.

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

Objects using `Transformable` must register `Transform` in their `CapSet` and
inherit its capability implementation unchanged; overriding that provider with
unrelated state while keeping the mixin's mutators is unsupported. For custom
transform logic, inherit `CapSet<ConcreteType, Transform>` directly and supply
the provider and authoring methods together. A member `Transformable` can also
be used by forwarding its `frames(owner)`:

```cpp
class ImageObject : public smodel::CapSet<ImageObject, smodel::Transform> {
  smodel::Transformable placement;

public:
  smodel::TransformFrames capability(std::type_identity<smodel::Transform>) const {
    return placement.frames(*this);
  }
};
```

Transform expressions retain their matrix-product nodes even when both operands
are constants; CPU evaluation caches values without rewriting the graph. Graph
evaluation and ancestor lookup are recursive, and frame queries walk the current
ancestry each time, including changes made by custom providers.

`SObj::set_parent` changes only the hierarchy; passing `nullptr` removes the
parent. Any scene object may be a parent or child. A child retains its parent,
and cycles are rejected even when none of the objects have transforms. For an
object with a transform, reparenting preserves its local expression, so world
placement may change. Graphs already captured by descriptors retain their old
topology after reparenting or other authoring changes: resolve the capability
again and rebuild descriptors then. Updating a captured `Param` continues to
invalidate and update its dependent expressions normally.

### Runtime extensions

`capabilities()` lists names and `std::type_index` value types without calling
providers. `has_capability<Transform>()` uses the core bitset. Runtime extensions
are per-object registrations and need no new `CapSet` instantiation: use
`provide_capability("plugin.name", callback)` and named `get_capability`, which
returns `optional<any>`. An explicit `CapabilityDescription` plus an
`any`-returning callback supports registration when the value type is known only
at runtime. Providers must return the declared type (a mismatch throws
`std::logic_error` on lookup), and replacement cannot change it. Callbacks
returning `std::any` require the explicit description overload; the name-only
overload infers a concrete return type. Extension listing order is unspecified.
Empty functions and null function pointers are rejected at registration,
including when replacing an existing provider. The `smodel.*` namespace is
reserved for core capabilities.

A C++ extension can specialize `CapabilityTraits<MyCapability>` with `name` and
`value_type` to use typed `get_capability<MyCapability>()`. Named extensions use
an `unordered_map`; core queries use fixed slots. Typed lookup also checks the
registered value type: a mismatch gives `false` from `has_capability` and an empty
optional from `get_capability`, without calling the provider.

## Coordinates and transforms

World space is right-handed and Z-up, with XY as the ground plane. Camera-local
axes are +X right, +Y up, looking along −Z. Frames have local XY bounds and a +Z
normal. Column-vector transforms compose as `parent * local`; rotations use
radians and the right-hand rule. `Transform` stores an unrestricted homogeneous
4×4 matrix, supporting both affine placement and projective mappings.

Entries are editable through `transform[row, column]`. Construction and
composition impose no affine or finite-value checks. `point(p)` returns
`xyz / w`, following the usual
[homogeneous point transform](https://www.pbr-book.org/4ed/Geometry_and_Transformations/Applying_Transformations).
`homogeneous(v)` returns all four components for clipping and points at infinity.
At `w == 0`, `point()` follows floating-point division and yields infinities or
NaNs. `direction(v, at_point)` transforms a tangent by differentiating `xyz / w`
at `at_point`, which defaults to the origin. Affine results are independent of
that point; projective results generally are not. The result is not normalized.

Translation, uniform and per-axis scale, and axis-rotation factories accept plain
values or Expr/Param inputs:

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
factories retain the original parameter nodes, and composing expressions records
`MatMul`. Scalar trigonometry, tensor construction and representation casts
remain visible in the graph. Matrix construction uses inline storage, and each
factory shares its repeated zero and one constants. Transform descriptors expose
their 4×4 double matrix, including a borrowed buffer view for constants.

`LocalCoordinates` and `GlobalCoordinates` are distinct position types wrapping
`Vec3`; converting between them requires a transform. `to_global(transform, p)`
and `to_local(transform, p)` accept plain values or Expr/Param inputs, as do the
matching `Transformable` and `TransformFrames` methods. Local coordinates refer
to the object or frame used for the conversion; their type does not distinguish
individual objects. Directions use the explicit `Transform::direction`.

Forward coordinate expressions use casts, matrix products and the homogeneous
divide. `Transform::inverse()` delegates matrix computation to `math::inverse`.
For affine matrices, selected by the exact bottom row `[0, 0, 0, 1]`, it inverts
the 3×3 linear block and computes the inverse translation as `-L^-1 * t`, so a
translation cannot make the linear block singular; projective matrices use the
general 4×4 inverse. Singular or nonfinite matrices, unrepresentable results and
numerically unreliable solves throw `std::domain_error`. For expressions, the
inverse is a CPU `apply` node until the graph has an inverse intrinsic; its
operand remains visible to graph inspection.

## Frames and layout

`Frame::rect` keeps the content's native coordinates; `Frame::transform` places
them in world space. A frame can be a content placement or a layout target. It
does not imply clipping, and an oriented frame is not a world-axis bounding box.

```cpp
// Native bounds of a 400 x 100 image or vector document.
smodel::Rect content{math::Vec2{{200, 50}}, math::Vec2{{400, 100}}};
auto target = smodel::front_frame({math::Vec2{}, math::Vec2{{8, 6}}});
auto placed = smodel::place(content, target,
    {.sizing = smodel::FitWidth{8},
     .source = smodel::anchors::TopCenter,
     .target = smodel::anchors::TopCenter,
     .offset = math::Vec2{{0, -0.25}}});
```

`place` preserves `content` and computes a new transform. Sizing is uniform:
`UniformScale`, `FitWidth`, `FitHeight`, or `FitInside` the target. Anchors and
offsets are in target-local coordinates, so "top" rotates with the target.
`anchor_point` is also available for direct calculations. Both rectangles must be
finite with nonnegative extents, and every scale must be finite and positive, so
`FitInside` throws for a line or a point; fit a line along its length with
`FitWidth` or `FitHeight`. The anchors and offset must give a finite translation.
`Anchor` is a `math::Vec2` of fractions of the bounds, from (0, 0) at the
bottom-left to (1, 1) at the top-right. `Layout` defaults both anchors to
`anchors::Center`.

`front_frame(rect, position)` maps local right/up/normal to world +X/+Z/−Y,
giving a front view of the XZ plane. A camera with
`camera.frame = front_frame({}, math::Vec3{{0, -10, 0}})` faces the origin with
world +Z up. A default `Rect` is 2×2 around the origin, and default transforms
remain identity until positioned explicitly.
