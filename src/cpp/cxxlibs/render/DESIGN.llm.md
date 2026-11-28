# render design notes

Nothing here is implemented. `README.llm.md` documents what exists.

## Raster resolution for vector pages

Today a Typst page is rasterized once per source change at the source's DPI (96
by default; `gfx::typst(code).dpi(384)` for a larger label), with no mipmaps.

For offline animation, the proposed policy is a stable base raster resolution per
unchanged SVG over a shot or known interval, based on maximum projected sampling
demand with a margin. Changing the base raster grid can change edge coverage even
with mipmaps. A fixed pyramid removes that source of popping; it does not replace
spatial or temporal sampling or footprint-based filtering. Oblique views may need
anisotropic filtering, as described in
[PBRT's image textures](https://pbr-book.org/4ed/Textures_and_Materials/Image_Texture).
Interactive rendering can instead use cached resolution tiers with hysteresis.
`gfx::TypstMetrics::dpi_for_fit_px` and its siblings already turn a pixel demand
into a DPI.

## Parallel rendering

Field sampling writes the `SdfRenderDesc` coordinate Params and re-evaluates the
shared graph for every march step and normal tap. As an authoring interface this
is reasonable, since Param-independent subexpressions stay cached, but it is what
makes `render_frame` take a mutable `PreparedScene &` and forces frames that share
a field to render sequentially. Parallel rendering would need a pure math entry
point, such as `expr.bind(x, y, z)` returning a `(double, double, double) ->
double` callable that reads Params but never writes them; `render_frame` could
then take a `const PreparedScene &`.
