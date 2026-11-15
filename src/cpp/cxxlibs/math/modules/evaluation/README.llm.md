`cpu/math_cpu_intrinsics.ixx` implements typed `Intrinsic<Op, R(Args...)>`
signatures. `cpu/math_tensor_ops.ixx` contains the plain-value tensor operations,
shape inference, and CPU loops used by those implementations.

Graph nodes and expression builders stay in the parent directory. They retain
the usual cached `evaluate()` path; an intrinsic's `invoke()` runs on supplied
operands without traversing the graph.

Backend `.cpp` code in `cuda_ext/host` uses the original nodes through
`include/math/graph_node.hpp` or `import math`. Descriptors and operand edges
remain on those nodes for compilation. A compiled callable retains the captured
topology and accepts runtime inputs; graph rewiring requires recompilation.
NVCC compiles the `cuda_ext/project` kernel launchers separately; only buffers
and operation arguments cross that boundary.
