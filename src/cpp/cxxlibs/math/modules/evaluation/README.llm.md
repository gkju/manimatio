`cpu/math_cpu_intrinsics.ixx` implements typed `Intrinsic<Op, R(Args...)>`
signatures. `cpu/math_tensor_ops.ixx` contains the plain-value tensor operations,
shape inference, and CPU loops used by those implementations.

The compiled LU solver is in `../../src/evaluation/cpu/linear_algebra.cpp`, behind
the plain-value `inverse` API in `../compu/math_linear_algebra.ixx`. It has no
graph dependencies or external linear algebra library requirement.

Graph nodes and expression builders stay in the parent directory; they fetch
their operands and cache results through the usual `evaluate()` path.

Backend `.cpp` code in `cuda_ext/host` uses the original nodes through
`include/math/graph_node.hpp` or `import math`. Descriptors and operand edges
remain on those nodes for compilation. A compiled callable retains the captured
topology and accepts runtime inputs; graph rewiring requires recompilation.
NVCC compiles the `cuda_ext/project` kernel launchers separately; only buffers
and operation arguments cross that boundary.
