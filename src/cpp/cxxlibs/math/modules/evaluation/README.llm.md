`cpu/math_cpu_intrinsics.ixx` implements typed `Intrinsic<Op, R(Args...)>`
signatures. `cpu/math_tensor_ops.ixx` contains the plain-value tensor operations,
shape inference, and CPU loops used by those implementations. Neither depends on
graph traversal; the graph nodes in the parent directory fetch operands and
cache results through `evaluate()`.
