# math design notes

Nothing here is implemented yet. These are the constraints the current graph and
tensor code are written to keep possible; `README.llm.md` documents what exists.

## Backend lowering

CPU evaluation owns host memory and its dirty-state cache. The shared graph
interface (`include/math`, see `src/cpp/cuda_ext/README.llm.md`) provides
inspection and CPU evaluation; CUDA lowering, execution and scheduling remain to
be written.

A CUDA or JIT backend will build its own DAG of backend operations, such as cuBLAS
matmul, cuTENSOR contraction and register casts. The Expr graph supplies the
operation semantics, types and dependencies at compilation. The compiled callable
retains that topology and accepts runtime input values on each call; later
`track()`/`untrack()` rewiring takes effect after explicit recompilation. Input
shape checks and specialization belong to the compiled callable, so the model
needs no backend result cache or graph revision counters. Arbitrary `apply`
callables stay `OpaqueFunc` nodes and can serve as CPU steps in a hybrid executor.

To make that lowering faithful, the CPU code keeps axis ordering, static versus
runtime checks and storage aliasing explicit rather than implied.

Keep ownership separate from the representation a backend evaluates:

- Graph operations describe tensor values, element types, shapes and axes.
  Construction has an intrinsic identity; expression-level transpose, permutation
  and indexing operations will need identities too. An arbitrary `apply()` lambda
  or `updated()` callback is opaque and is not automatically compilable.
- Lowered buffers need a pointer in the correct address space, an element offset
  (currently zero), extents and element strides. `view()` exposes the host pointer
  and layout today; a CUDA executor must manage device allocations and transfers
  separately. Do not copy the owning C++ object to a kernel.
- Shared ownership stays in the host executor, and kernels receive only buffer
  descriptors. Transpose and permutation can reorder metadata or kernel indexing;
  a backend that requires contiguous inputs may need to materialize them, as the
  dot example does for zero-stride broadcasts.
- Buffer reuse is a backend liveness and aliasing decision, not part of immutable
  tensor semantics. Immutability does not say when asynchronous work finishes: the
  executor must retain buffers until all uses complete, including uses from other
  CUDA streams.

This follows the tensor-to-buffer model of
[MLIR bufferization](https://mlir.llvm.org/docs/Bufferization/). Device buffer
lifetimes must also respect
[CUDA stream ordering](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__MEMORY__POOLS.html).

## Loops

Loop builders should pass state fields to the body as `Expr` handles by value,
even when the initial values come from Params. Local assignments rebind those
handles, and the returned tuple defines the next iteration's state. A body must not
mutate shared Params or rewrite existing expression nodes; the assignment rules in
`README.llm.md` (rebinding an `Expr` never changes a node) are what make this
safe.
