# render

A CPU ray tracer for `smodel` scenes. It traces camera and shadow rays on one
thread into a `gfx` framebuffer and writes OpenEXR frames and sRGB PNG
previews. Scene authoring is in `../smodel/README.llm.md`, color and Typst in
`../gfx/README.llm.md`, and unimplemented designs in `DESIGN.llm.md`.

## Building and running

In the development shell, run `just preset=nix-release reconfigure` once, then
`just preset=nix-release snippet render sdf`. nix-release is an optimised
RelWithDebInfo build; the default nix-dev preset is an unoptimised Debug build.
nix-release-lto (`just release`) adds ThinLTO across every C++ target, and across
the Rust crate when rustc and clang share an LLVM major version. `just test-mod
render` runs `test_cxxlib_render`.

The sdf snippet animates a sphere above a finite floor lit by a point light. It
writes 24 1920×1080 EXRs to `build/frames/sdf-demo/`, or to the directory given
as its first argument, and sRGB PNGs to `preview/` inside it. To encode the
preview, run

```sh
ffmpeg -framerate 12 -i build/frames/sdf-demo/preview/sphere-%03d.png \
  -vf scale=out_color_matrix=bt709 -colorspace bt709 -color_primaries bt709 -color_trc iec61966-2-1 \
  -c:v libx264 -crf 15 -pix_fmt yuv420p -movflags +faststart build/frames/sdf-demo/sphere.mp4
```

The authoring and embeddings snippets render through the entry points below.

## Pipeline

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
smodel::Camera3D camera;                     // Perspective, looking along -Z.
camera.frame.transform = smodel::Transform::translation(0, 0, 4);
radius.set(1.2);
render::render_frame(prepared, camera, target, render::stratified_pattern(4));
render::write_frame("out/sphere.exr", target);
```

`prepare` asks each scene member for its `RenderDescription` and keeps the
expressions it finds: world placement, geometry, materials and presence. Each
`render_frame` evaluates them at the current Param values, so animate by setting
Params between frames. Prepare again after structural edits, such as adding a
member, reparenting an object, or assigning a new expression to a property that
was already captured.

An authored `SdfRenderDesc`'s coordinate Params are shared by every
`PreparedScene` built from it, and sampling writes them, so calls to
`render_frame` that use the same field must run sequentially. That is why
`render_frame` takes `PreparedScene &`. Evaluation also fills caches inside the
expression graph, so prepared scenes that share any graph need the external
synchronization `../math/README.llm.md` describes.

`render::render_still(scene, file, options)` and
`render::render_frames(scene, animator, directory, options)` prepare once and
trace with `stratified_pattern(options.samples_per_axis)`; `scene.render_still`
and `scene.render_frames` forward to them. Both reject a zero size or sample
count before preparing, and check each destination, an `.exr` or `.png` path
that is not a directory, before tracing into it. `render_frames` writes
`frame-000000.exr` onwards at `options.fps` over the animator's export interval
and returns the number written; the still uses the current playhead.
`RenderOptions` defaults to 1920×1080, four samples per axis and 24 fps.
`options.march` holds the marcher's settings (below); the entry points reject an
out-of-range one before preparing. Lower-level callers pass the same
`smodel::MarchSettings` as `render_frame`'s last argument.

## Sampling

A `render::PixelPattern` is plain data: sample offsets in [0, 1)² from a pixel's
top-left corner, y down, grouped into `period × period` cells that tile the
image, so pixel (row, col) uses `pattern.at(row, col)`. Samples weigh equally.
`render_frame` rejects a pattern without that many cells or with an empty cell
before it evaluates the scene. `stratified_pattern(n)` is a deterministic variant
of correlated multi-jittered sampling: each cell of an n×n grid gets one sample,
and no two samples share a horizontal or vertical strip, so an axis-aligned edge
moves through the pixel in n² coverage steps. Adjacent pixels mirror x, a 2×2
tile, and each pixel keeps its samples across frames. `stratified_pattern(1)`
traces the pixel center; zero throws.
[Christensen, Kensler and Kilpatrick, §2.1](https://research.pixar.com/docs/2018.Others.CKK.pdf)

## Output

`RenderTarget` is a float framebuffer of scene-linear ACEScg with premultiplied
alpha; construct `RenderTarget{width, height}` for a smaller preview. Each ray
contributes RGB and coverage with equal weight. Samples are averaged in double
precision and rounded to float once per pixel, so an HDR average that fits in a
float is preserved even when its samples exceed float's maximum (test "HDR
samples narrow to the framebuffer after averaging"). Misses are transparent
black.

`write_frame` chooses the format from the extension. EXR keeps float
premultiplied ACEScg RGBA, tagged with AP1 chromaticities. PNG composites over a
dark backdrop in scene space, then applies `gfx::apply_srgb_display_view`, the
OpenColorIO sRGB display view of gfx's config, and stores 8-bit sRGB.

## Camera

Camera rays clip in local viewing depth over [near, far), with
0 ≤ near < far; far may be infinite. Perspective uses `vertical_fov`, in (0, π),
and the target's aspect, and ignores `frame.rect`. Orthographic shows all of
`frame.rect` with square pixels of size `s = max(rect.width / columns,
rect.height / rows)`, so one axis may show more than the rect, and the rect's
center shifts the view: pixel (row, col) is centered at frame-local
`(cx + (col + 0.5 − columns / 2)·s, cy − (row + 0.5 − rows / 2)·s)`. A camera
whose placement is not finite and affine, or has a collapsed axis, is an error,
checked once per frame before any ray is traced.

## Geometry

`prepare` lowers each smodel geometry kind once. A `SphereDesc` becomes the exact
field `length(p) − radius`, marched like any `SdfRenderDesc`. Rectangles (local
XY), disks (local XZ) and Typst pages (placed by `front_frame(target_bounds)` and
their `Layout`, so also local XZ) all become one drawing: a frame, a rectangular
or elliptical outline in that frame's XY plane, and an optional texture,
intersected analytically.

Placements must be finite and affine. A surface whose placement cannot be
inverted is skipped for that frame, so a scale may animate through zero. A
drawing is placed by its in-plane axes alone, so a zero scale along its normal
keeps it visible; it is skipped only when those axes span no area. A sphere or
disk whose radius is zero or negative, or an empty Typst page, is hidden for that
frame. A nonfinite radius throws, and `prepare` rejects a `RectangleDesc` with
negative or nonfinite bounds.

A field is negative inside, in local units, and |f| never exceeds the distance to
the surface. Only the field's author knows how far it can overstate that
distance: a field whose gradient can reach L > 1 should be written as f / L. The
marcher sphere-traces from the near end of the ray's interval, stepping by |f|,
so it cannot cross the surface from outside or from inside. It reports a hit once
|f| ≤ `hit_tolerance` (1e-4 local units by default), and a miss after `max_steps`
(192) or at the far end of the interval. `step_fraction` (default 1) shortens
every step, for fields that may overstate the distance. The hit tolerance is also
the normal's finite-difference step and sets the shadow-ray offset. An infinite
far clip needs no special case. A nonfinite sample is an error. Shading takes the
normal from a six-sample central difference, so a field that is zero with no
gradient at its hit, such as f ≡ 0, is an error when that hit is shaded; this
reverses 8293145, where such a zero was a miss. A field's
`material_slot` expression picks its material at the hit; other geometry uses
slot zero, and a slot out of range throws.

## Shading

Each surface binds its slots to opaque `Diffuse` or `Emission` materials; a
surface without slot zero, a color whose alpha is not one, or a nonfinite color
throws. Emission is visible directly and ignores lights. Diffuse surfaces use
Lambertian reflection of isotropic, inverse-square point lights with hard
shadows. `prepare` adds `smodel::default_light()` when the scene authors no light
and `use_default_light` is set; lights hidden by presence still count as
authored. Shadow rays start on the lit side of the surface.

Hits whose depths along a ray agree to a relative 1e-9 (about 1e-8 units at
scene scale) form one layer, so drawings authored on one plane share a layer
despite transform roundoff. Within a layer the first surface added is in front,
the opposite of manim, where later objects draw on top; the embeddings snippet
relies on this order. Texture coverage transmits the uncovered share of camera
and shadow rays, so the next layer shows through.

A Typst page is rasterized at its source's DPI whenever its source expression
changes. One inch of page is one scene unit before layout. SVG colors are
decoded from sRGB to linear Rec.709 and used as scene-linear colors with white at
one, converted to premultiplied ACEScg before bilinear filtering, and multiplied
into the surface's material. Each raster is limited to 67,108,864 pixels: 256
MiB of RGBA8 in Rust, but about 2 GiB in the two float copies C++ keeps (the
Typst raster and the ACEScg texture).

## Precision

Supported coordinates are roughly ±1e4 scene units, the scale the hit, layer
and shadow tolerances are tuned for. Rays are intersected in each surface's local
space, so local detail survives when an object and the camera are far from the
world origin.

## Known limitations

- One CPU thread, and frames that share a field render sequentially. Every field
  sample re-evaluates the field's expression graph.
- Marching costs up to `max_steps` (192) field evaluations per ray, plus six per shaded hit,
  and spheres are fields too.
- Point lights, hard shadows and opaque materials only: no indirect light, area
  lights or translucency beyond texture coverage, and a box pixel filter.
- Placements must be affine; projective transforms are authoring-only. Only
  `Camera3D` renders.
- Typst pages use a fixed DPI, with no mipmaps or automatic resolution, so
  minified or oblique pages can alias.
