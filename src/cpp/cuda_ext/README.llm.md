# CUDA extension

The extension shows how a backend reads `math` expression graphs and runs a
kernel compiled by NVCC. It has two halves with a C boundary between them:

- `host/` is ordinary backend code built by the main Clang/libc++ toolchain. Its
  sources are listed explicitly in its CMake file. It includes
  `math/graph_node.hpp` or imports `math`, reads node descriptors and operand
  edges, and calls the C entry points. Graph traversal and scheduling stay here.
- `project/` is a separate CMake project compiled by NVCC (`host_link/` builds it
  as an ExternalProject and imports `cuda_ext` as a shared library). Its `.cu`
  files may include the shared graph headers, but must never receive STL-based
  graph objects from the libc++ build: NVCC 13.3 supports neither modules nor
  libc++ on Linux x86.

Kernel launchers receive buffers, dimensions and operation arguments through the
`noexcept` C functions in `project/include/cuda_ext.h`; neither STL objects nor
C++ exceptions cross that boundary. On Linux the NVCC library embeds its host C++
runtime and hides its symbols, so no system library path enters the Clang/libc++
process. The project builds as C++23 with NVCC 13.3 and later, otherwise C++20;
`CMAKE_CUDA_STANDARD` can select C++20 explicitly. The shared graph headers need
C++20, and their NVCC test always uses it.

## The dot example

`host/snippets/dot.cpp` authors `matmul(left, right)` on two
`Param<Tensor<float, 3>>`, checks its `MatMul` descriptor and operand edges
without evaluating it, and selects the precompiled kernel in `project/dot.cu`.
The returned callable keeps no graph nodes: it takes the current tensor values
on each call, so changing the expression's operations or edges means lowering it
again. Only contiguous float buffers, their length and an output pointer cross
the C boundary; allocation, copies and synchronization stay inside the launcher.
The single-block reduction is a sample kernel. It prints matching CPU and CUDA
results, 32 and then 64 after a Param update.

```sh
nix develop -c just cuda-dot   # inside the dev shell, `just cuda-dot` is enough
```

The recipe reconfigures with `ENABLE_CUDA_EXT=ON` and runs the `run_cuda_dot`
target. The snippet (`snippet_cuda_ext_host_dot`) also belongs to `snippets`.

## Configuration

`ENABLE_CUDA_EXT=AUTO`, the default, enables the extension when CMake finds a CUDA
12+ toolkit with NVCC on Linux or Windows; `OFF` disables it and `ON` requires it.
A GPU is only needed to run kernels. Existing build directories keep their cached
setting; switch one back with `cmake --preset nix-dev -DENABLE_CUDA_EXT=AUTO`.
Set `CUDACXX` or `CUDAToolkit_ROOT` to choose a toolkit; NVCC on `PATH` and the
standard install locations are also found. Set `CUDAHOSTCXX` to override NVCC's
host compiler.

The Nix shell picks up an installed `/usr/local/cuda` toolkit. It uses NixOS's
managed driver directory, WSL's CUDA/DXCore directory, or, on other Linux systems,
links the NVIDIA libraries it finds through the host's library cache. General
system library directories stay out of Nix's search path. NVCC uses the system
host compiler; the main project keeps Clang/libc++.

## Tests

With the extension enabled, the `tests` target builds three CTest entries:
`cuda_graph_headers` (NVCC constructs and invalidates header-defined nodes
without launching a kernel), `cuda_dot_kernel` (argument checks, then exact sums
for lengths below, at and beyond one block) and `cuda_dot_interop` (the dot
snippet). The last two exit with 77 when no GPU is available, which CTest
reports as skipped. The host-side graph header tests live in `test_cxxlib_math`
and need no toolkit.
