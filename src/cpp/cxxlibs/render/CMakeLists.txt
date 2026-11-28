# src/authoring.cpp is a `module smodel;` unit: it defines Scene::render_still and
# Scene::render_frames, which smodel declares but cannot define without importing
# render. It compiles into this library, so code calling those members must link
# cxxlib_render; cxxlib_smodel alone leaves them undefined.
add_cxxlib(render DEPS cxxlib_smodel OpenColorIO::OpenColorIO OpenImageIO::OpenImageIO)
