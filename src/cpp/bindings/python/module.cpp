#include <nanobind/nanobind.h>

// Scaffold for the Python API. It links cxxlib_render, which pulls in smodel, gfx and
// math, so bindings can be added here without touching the build.
NB_MODULE(manimatio, m) { m.doc() = "manimatio scene authoring and rendering"; }
