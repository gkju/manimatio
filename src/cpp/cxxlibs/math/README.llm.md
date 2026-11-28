# Math storage and values

`import math;` exports storage types, broadcasted elementwise operations,
matrix products, contractions, and their expression adapters.

- `Array<T>` is a flat, exclusively owned allocation with a runtime element
  count. It has linear indexing and `std::span` views, but no shape or strides.
  Copying it copies its elements; moving it transfers the allocation.
- `Tensor<T, Extents...>` is an immutable, dimension-aware snapshot backed by a
  shared buffer. Copies share the buffer at every size. There is no inline mode;
  use `Vec`/`Matrix` for small values that must not allocate.
- `MutableTensor<T, Extents...>` is an exclusively owned working value with the
  same indexing and shape interface. Copies are deep. It can be read and written
  directly, including through its mutable `mdspan` view.
- `Vec<T, N>` and `Matrix<T, Rows, Columns>` store their elements inline.
  Their only storage is a fixed `std::array`. `Vec2`, `Vec3`, and `Matrix4x4`
  retain the existing double-precision names. These types are not tensor handles.

## Shapes and initialization

`math::DynExtent` marks an extent whose size is supplied at runtime. The number
of axes remains static. Dimension constructors take only the dynamic sizes,
in axis order. Alternatively, pass the type's `Shape` (`std::extents`).

```cpp
math::MutableTensor<float, math::DynExtent, 3, 4> work(8); // [8, 3, 4]
work[0, 1, 2] = 5;
work[0, 1, 3] = work[0, 1, 2] + 1;
auto value = std::move(work).freeze();

math::Tensor<int, 2, 3> fixed{{1, 2, 3, 4, 5, 6}}; // row-major
```

Default construction zero-initializes elements. Dynamic extents default to zero;
a rank-zero tensor contains one scalar, accessed with `tensor[]`.
Both `Tensor<T>` and `MutableTensor<T>` implicitly convert to a copy of that
scalar, including in scalar comparisons and boolean conditions. Higher-rank
tensors do not convert to scalars. `Expr` and `Param` never implicitly evaluate
to a scalar; use `evaluate()` or `get()` first.

## Transposes and permutations

`transpose()` swaps the last two axes, so `[b, m, n]` becomes `[b, n, m]`.
It requires at least two axes. `permute<Axes...>()` accepts a compile-time
permutation of every axis, retaining any static extent information.

```cpp
auto transposed = value.transpose();       // [8, 4, 3]
auto permuted = value.permute<2, 0, 1>();   // [4, 8, 3]
```

Immutable transposes and permutations share the same buffer and change only
shape and strides. They allocate no storage, copy no elements, leave the source
unchanged, and survive its destruction. This applies to every tensor size and
also to calls on `std::move(value)`.

A mutable lvalue permutation makes an independent deep copy; permuting a mutable
rvalue moves its buffer instead. Neither creates shared writable aliases.
`Matrix::transpose()` returns a copy with inline storage.

## Updates

```cpp
auto next = value.updated([](auto &out) {
  // out is an ordinary MutableTensor; reads see earlier writes in this callback.
  out[0, 1, 2] = 10;
  out[0, 1, 3] = out[0, 1, 2] + 1;
}); // value is unchanged

auto editable = value.to_mutable();          // independent writable copy
editable[0, 1, 2] = 20;
auto snapshot = std::move(editable).freeze(); // transfer the buffer, no element copy
```

`updated()` copies into one mutable working value, batches all writes there,
then freezes it. `to_mutable()` and `updated()` always preserve their input,
including on `std::move(value)`. There are no reference-count-dependent writes
to immutable storage. `freeze()` moves the mutable buffer into a shared,
read-only owner; it allocates an ownership record, not another element buffer.

`view()` borrows storage and is lvalue-only; it does not keep the buffer alive.
Tensor views always have `const T` elements. Keep an owning tensor alive while
using a view. Transpose and permutation do not invalidate existing views.
Do not keep writable references/views after `freeze()` or let them escape an
`updated()` callback. Concurrent access to mutable values requires external
synchronization.

Store immutable tensors in expression nodes. Assign a finished snapshot to a
`Param` to invalidate dependents once; editing a separate working value does not
alter parameters, cached results, or previously evaluated snapshots. Callbacks
used by `math::apply` must depend only on their declared graph inputs. The
result type drops references and cv-qualifiers, so a callback returning
`const T &` yields an `Expr<T>` holding a copy; a void callback is rejected.
Both `p = value` and `p.set(value)` update the existing parameter node; they do
not replace the node or disconnect its dependents.

## Broadcasting and elementwise operations

`+`, `-`, `*`, `/`, and unary negation operate elementwise. Binary operations
align trailing axes; corresponding extents must match or one must be `1`.
Missing leading axes behave as singleton axes. Scalars broadcast to any shape.
An extent of `1` can also broadcast to `0`, producing an empty result.
This applies to `Vec` and `Matrix` too: `matrix * vector` scales columns and
`matrix * matrix` multiplies corresponding entries. Use `matmul` for a linear
image or matrix composition.

```cpp
auto column = math::tensor<float>({{1}, {2}}); // Tensor<float, 2, 1>
auto row = math::tensor<float>({10, 20, 30});  // Tensor<float, 3>
auto sum = column + row;                     // Tensor<float, 2, 3>
auto wave = math::sin(sum * 0.1f);
auto repeated = math::broadcast_to<4, 2, 3>(sum);
auto dynamic = math::broadcast_to<math::DynExtent, 2, 3>(sum, 8);
```

`broadcast_to` accepts either template extents plus values for the dynamic
dimensions, or one `std::extents` shape. Both forms use the same implementation
and preserve static dimensions in the result type:

```cpp
auto a = row.broadcast_to<4, 3>();
auto b = row.broadcast_to(std::extents<std::size_t, 4, 3>{});
// Both are Tensor<float, 4, 3> and share row's storage.

std::extents<int, math::DynExtent, 3> target{4};
auto c = math::broadcast_to(row, target); // Tensor<float, DynExtent, 3>
```

The free-function forms also accept tensor expressions. They capture the target
shape by value without evaluating the source; source compatibility is checked
whenever the expression evaluates after an update.

Immutable broadcast views share their source allocation. Their mapping keeps
`logical_shape_` separate from `physical_strides_`: the shape bounds valid indices
along each axis, while a stride is the buffer distance, in elements, for one
step along that logical axis. The physical offset is the sum of each index times
its stride. Broadcasting changes the logical shape and sets expanded axes to
zero stride, so their indices reuse the same stored elements.

For example, broadcasting a `[1, 3]` tensor to `[4, 3]` gives logical shape
`[4, 3]` and physical strides `[0, 1]`. Index `[row, column]` then maps to
`row * 0 + column * 1`: twelve logical elements share three stored elements.
Transposing that view swaps the shape to `[3, 4]` and the strides to `[1, 0]`
without moving the buffer.

`size()` returns the cached logical element count, which can exceed the
allocation size.
`storage_size()` counts allocated elements and bounds flat access through
`view().data_handle()`; flat storage order need not match logical axis order.
`view()` returns a const-element `mdspan` with the `math::tensor_layout` policy,
which supports zero strides and requires complete coverage of its physical
span. Construction validates this once and rejects gaps with
`std::invalid_argument`, including when converting from `std::layout_stride`.
Its mapping exposes both `stride(axis)` and `strides()`. Code consuming views
should use their actual mapping rather than
assume `std::layout_stride` or unique elements. `is_unique()` means distinct
logical indices reach distinct physical offsets. With complete coverage, this
is exactly when the logical element count equals the cached physical span.
`is_exhaustive()` means every offset in `[0, required_span_size())` is reachable,
even if some are reached more than once. Both `is_exhaustive()` and
`is_always_exhaustive()` return `true`. The broadcast example is exhaustive but
not unique. Coverage refers to the required span, not the entire allocation:
an empty broadcast can retain its source buffer while having a zero span.
Transposes and permutations preserve broadcast mappings.
`to_mutable()` and `updated()` materialize every logical
element into independent row-major storage before permitting writes.
Already dense row-major inputs use a bulk copy.

Elementwise functions include `sin`, `cos`, `tan`, `asin`, `acos`, `atan`,
`atan2`, `hypot`, `exp`, `log`, `sqrt`, `abs`, `pow`, `min`, and `max`. Element types follow
C++ scalar arithmetic/function return types, including integer division and the
promotion of integer inputs to floating point for functions such as `sqrt`.
`min` and `max` convert both operands to their common element type before
comparing. Two `short` operands therefore return `short`, while `short + short`
returns `int`. Mixed signed/unsigned inputs follow that common type's comparison
rules; cast explicitly if a different comparison type is needed.

`cast<R>(value)` converts the entire value to `R`; matching Expr/Param types
reuse their node. `astype<T>(tensor_expr)` converts tensor elements instead.
For example, casting an Expr of a rank-zero tensor to float unwraps its scalar,
whereas `astype<float>` retains the rank-zero tensor. Plain `cast` uses static_cast.

`astype<T>(value)` explicitly converts each element using `static_cast<T>`,
preserving the logical shape. `Vec`/`Matrix` results keep inline storage;
other readers produce an owning `Tensor`. `Expr`/`Param` inputs return
an `Expr` cast. This converts element types; it does not convert a `Vec` into a
`Tensor`. There is no implicit conversion between tensors of different element
types.

```cpp
math::Param<math::Tensor<float, 2>> p{math::tensor<float>({2, 4})};
auto promoted = p * 0.5;                  // Expr<Tensor<double, 2>>
auto converted = math::astype<float>(promoted); // Expr<Tensor<float, 2>>
p = math::astype<float>(p.get() * 0.5);   // update the existing node
```

Parameter compound assignments require the result to convert back to their
value type. For example, adding two `Tensor<short, ...>` values produces an
`int` tensor: use `p = astype<short>(p.get() + value)` to narrow explicitly.
`track()` requires an exact value type too: use `p.track(astype<float>(t * 2.0))`
when a `Param<float>` follows a promoted expression.

## Products and generic readers

`matmul(a, b)` supports matrix multiplication, matrix-vector and vector-matrix
products, and vector dot products. Higher-rank inputs treat their last two axes
as matrices and broadcast the leading batch axes. For example,
`[2, 1, 3, 4]` times `[1, 5, 4, 6]` produces `[2, 5, 3, 6]`.
The contracted dimensions must match exactly; scalar inputs are not accepted.

```cpp
math::Matrix<float, 2, 2> matrix{{1, 2, 3, 4}};
math::Vec<float, 2> vector{{5, 6}};
auto image = math::matmul(matrix, vector); // Vec<float, 2>
auto dot = math::matmul(vector, vector);  // float

auto result = math::contract<math::axes<1, 2>, math::axes<0, 1>>(a, b);
```

Rank-two `Tensor`, `MutableTensor`, and `Matrix` values also act as linear maps
through call syntax. Their `Expr` and `Param` forms support the same calls:

```cpp
auto image = matrix(vector); // matmul(matrix, vector)
auto composed = a(b);        // matmul(a, b): apply b first, then a
auto nested = a(b(vector));  // successive linear maps
```

Calls accept rank-one or rank-two readers and their `Expr`/`Param` forms. They
forward to `matmul`, preserving element promotion and shape checks. An
`Expr`/`Param` operand makes the result an `Expr`; plain mutable values and
borrowed readers are then copied into immutable snapshots.
Scalars, vectors, and tensors above rank two are not callable. Use `matmul`
directly for batched products or when the left operand is a foreign reader.
Indexing remains `value[i, j]`, and `*` remains elementwise.

`contract` sums over the paired compile-time axis lists. Its output keeps the
uncontracted axes of the left input followed by those of the right input, in
their original order. Empty axis lists give an outer product. Contracting every
axis returns a scalar. Empty sums return zero. Repeated, out-of-range, or unequal
axis lists are invalid.

These kernels accept `TensorLike` inputs: a compile-time `rank()`, integral
`extent(axis)`, and const multidimensional `operator[]`. They require neither
contiguous storage nor a buffer/stride interface. `std::mdspan` and custom
computed readers work directly. A `Shape` or `extents_type` alias preserves
static extent information; readers without either use dynamic extents.
The extents' index type and the return type of `rank()` need not be `size_t`.
Readers whose indexing returns a borrowing proxy must declare the owning
`value_type` (preferred) or `element_type`, as `std::mdspan` does. Snapshots
convert proxies to that type before storing them. For readers returning values
or references directly, the element type can be inferred from indexing.

Owning math values, tensor expressions, and immutable `Tensor::view()` find
operators and named functions through argument-dependent lookup: `sin(t * t)`
works directly without `.view()` or a using-directive. Plain `std::mdspan` values,
including views from `MutableTensor`, `Vec`, and `Matrix`, use only
standard-library types:
bring the desired operators into scope, such as `using math::operator+;`.
Named calls such as `math::sin(view)` and `math::matmul(a, b)` work directly.

Operations on inline `Vec`/`Matrix` operands retain inline results of rank one
or two. Mixing in a tensor or generic reader produces an owning `Tensor`;
full contractions always return scalars. Static dimensions are preserved when
determinable. Invalid static shapes fail compilation, dynamic mismatches throw
`std::invalid_argument`, and size overflow throws `std::length_error`.

## Matrix inverse

`inverse(matrix)` accepts square rank-two `TensorLike` values with `float` or
`double` elements. A `Matrix` produces another inline `Matrix`; other readers
produce an owning `Tensor`, retaining static extents where available. Strided
readers are copied by logical index, and the input is never modified.

```cpp
math::Matrix<double, 2, 2> matrix{{4, 7, 2, 6}};
auto inverted = math::inverse(matrix);
```

The API lives in `compu/math_linear_algebra.ixx`. Its CPU implementation in
`src/evaluation/cpu/linear_algebra.cpp` uses partial-pivoted LU and solves against
the identity, with no external linear algebra dependency. Intermediate values
use `long double` for extra precision and exponent range where available.
Factoring the original rows preserves small terms that row scaling could erase.
If the candidate inverse fails the identity check, the solver makes one
correction using the same LU factors and a compensated dot product for the residual.
Both `matmul(matrix, inverted)` and `matmul(inverted, matrix)` are checked
against the identity at the precision of the element type.

Known unequal extents fail the overload constraint. When either axis
is dynamic, unequal extents throw `std::invalid_argument` at the call.
Singular or nonfinite inputs, unrepresentable results and numerically
unreliable solves throw `std::domain_error`. The precision and range of the
platform's intermediates can limit which matrices it can invert. The empty
0-by-0 matrix has an empty inverse. The current API evaluates on the CPU.

## Tensor factories and Expr/Param

The `tensor<T>` factory infers every static dimension of a C++ array of any rank.
Untyped nested braces also work for vectors and matrices; these deduction
overloads share the same generic array implementation. Plain values produce
immutable tensors. Any `Param` or `Expr` entry makes the result an
`Expr<Tensor<...>>`.
Arrays of plain values are copied with a loop; their element count does not grow
the factory's template argument pack. Arrays of `Expr`/`Param` entries expand
into individual graph dependencies.
Typed-array and explicit-shape entries are converted to the requested element
type, with conversions of `Expr`/`Param` entries recorded in the graph. Bare
braces deduce homogeneous numeric source types before conversion; heterogeneous
numeric braces still follow C++ list-initialization rules. Use the explicit-shape form
when mixing runtime numeric types that would otherwise narrow.

```cpp
math::Param<float> t{0.f};
auto a = math::tensor<float>({{t, 0}, {1, 0}});
// Expr<Tensor<float, 2, 2>>
auto wave = sin(a * a); // Direct expression operations; no view needed.
auto result = math::matmul(a, a) + math::sin(a) * t;
t = 2.f;
auto snapshot = result.evaluate();

int values[2][1][2]{{{1, 2}}, {{3, 4}}};
auto literal_volume = math::tensor<float>(values); // Tensor<float, 2, 1, 2>

// A typed array supplies the rank for deeper mixed parameter/literal braces.
using Entries = math::Expr<float>[2][1][2];
auto volume_expr = math::tensor<float>(Entries{{{t, 1}}, {{2, t}}});
// Expr<Tensor<float, 2, 1, 2>>

// Runtime extents or empty shapes use an explicit std::extents and row-major
// entries. The entry count must equal the logical element count.
auto volume = math::tensor<float>(
    std::extents<std::size_t, 2, 1, 2>{}, t, 1, 2, 3);
```

Operations on plain values compute immediately. An `Expr`/`Param` operand makes
the result an `Expr`. Parameters are never evaluated during factory construction.
Updates invalidate dependent results; cached immutable snapshots remain valid.
Raw mutable values and borrowed readers passed to intrinsic builders are copied
into immutable constants, so later external edits do not silently alter the
graph. Other plain values must be copyable and follow their C++ copy semantics.
C arrays require an explicit owning value, such as `std::string(buffer)` or
`tensor<float>(array)`; builders never implicitly decay them to pointers.
Copying an explicit pointer or `std::string_view` does not copy its contents.
As with `apply`, expression values themselves must obey their ownership
and dependency contracts; a `Param` holding a borrowed view still requires its
backing storage to remain alive.

Built-in expression operations use intrinsic nodes. Scalar and tensor arguments
retain their individual types; results follow the underlying operation's
promotion rules. For example, `sin(Expr<int>)` produces `Expr<double>`, and a
float expression multiplied by a double literal produces a double expression.
Use `astype<T>(expr)` for an explicit scalar or tensor element conversion.

## Expression assignment

Assigning an `Expr<T>` rebinds that handle; it never changes the original node.
Assigning a value creates a constant node, while assigning another expression
shares that expression's node. Copies of the old handle and previously built
expressions retain their original operands.

```cpp
math::Expr<double> x{2.0};
auto saved = x;
auto y = x * 3.0;
x = 5.0;       // saved still evaluates to 2; y still evaluates to 6.
x = x + 1.0;   // A new expression using the previous x; no cyclic dependency.
```

`p.set(value)` and `p = value` update a shared `Param<T>` input. Every formula
using that input sees the new value on its next evaluation. With two Params of
the same type, `p = q` copies the handle, so `p` now names the same input as
`q`. Use `p.track(q)` when existing formulas built with `p` should follow `q`.

Future loop builders should pass state fields to the body as `Expr` handles by
value, even when the initial values come from Params. Local assignments rebind
those handles; the returned tuple defines the next iteration's state. They must
not mutate shared Params or rewrite existing expression nodes. Loop support is
not implemented yet.

## Intrinsics and runtime inspection

Typed C++ expression handles assemble graph topology at runtime. Each builder
fixes an operation signature at compile time; attributes such as contraction
axes can be runtime values. This does not require a runtime registry.

Every `GraphNode` exposes `describe()` and ordered `get_children()`. A `NodeDesc`
contains the result `TypeDesc`, node-specific metadata, and a `CapabilitySet`.
Repeated operands remain repeated edges to the same node. Parameter identity is
its shared node object; tracking changes its child edge, not its identity.
Tracking a direct or transitive cycle throws before changing the existing graph.

`TypeDesc::cpp_type` preserves exact host identity. Its semantic `value` describes
a scalar kind, tensor element type and dimensions, or an opaque custom type.
Scalars and rank-zero tensors remain distinct; inline vectors and owning tensors
can have identical logical metadata while retaining different host identities.
Numeric metadata covers boolean, signed/unsigned 8/16/32/64-bit integers and
IEEE binary32/binary64. Other representations remain opaque unless adapted.
Specialize `type_descriptor<T>()` to describe an additional host type.
Custom tensor elements remain opaque by default, even when a scalar specialization
describes them as numeric: that specialization does not define their array layout.
Place descriptor and constant-view specializations alongside the custom type,
visible before the first use in every translation unit. These function templates
support explicit specializations; partial specializations are not supported.

Inspection never evaluates dependencies. Static dimensions appear as `StaticDim`;
declared dynamic dimensions remain `DynamicDim`, even after a parameter has been
evaluated or updated. `DynamicDim` means an unknown size; equal descriptors do
not imply that two dynamic axes have equal sizes. Symbolic size relationships
would belong to graph shape analysis, where axes can be identified by node and
axis. Broadcast and construction attributes carry captured concrete sizes.
Constant descriptors expose borrowed scalar/tensor data through
`ConstantView`; retain the constant node while using a view. Custom accessors
remain opaque because their logical values may differ from their raw storage.
Tensor views report logical dimensions and physical strides, including zero
strides. Custom constants are opaque unless they specialize `constant_view<T>()`.

```cpp
auto desc = expression.get_node()->describe();
if (auto *operation = std::get_if<math::IntrinsicDesc>(&desc.node)) {
  auto opcode = operation->op;
  // operation->attributes contains axes or captured shapes.
  // desc.result_type also specifies the destination of a cast.
}
bool cpu_available = desc.capabilities.contains(math::Backend::Cpu);
```

`Backend` names `Cpu`, `Jit`, `Cuda` and `CuBlas`. A capability bit means an
implementation is available for that node. Currently only CPU evaluators are
implemented. Dependencies must also be executable for the whole graph to run.
Future backends must check the full signature, attributes and runtime layouts
before adding their capability bits; a custom `operator+` alone cannot establish
GPU support.

The customization point is `Intrinsic<IntrinsicOpType, R(Args...)>`. Defaults
invoke scalar operations or tensor CPU kernels and require the exact declared
result type. An implementation's `supported` constant indicates CPU support for
its signature. Its const call operator accepts `const Args&...`; optional
`attributes()` returns one of the `IntrinsicAttributes` variants.

```cpp
struct Angle { float radians; };
namespace math {
template <> struct Intrinsic<IntrinsicOpType::Sin, float(Angle)> {
  static constexpr bool supported = true;
  float operator()(const Angle &angle) const {
    return std::sin(angle.radians);
  }
};
}

auto result = math::make_intrinsic<math::IntrinsicOpType::Sin, float>(angle_expr);
```

`make_intrinsic<Op>(args...)` deduces the result from the default operation.
The explicit-result form above selects a custom signature. If its CPU
implementation is missing, the node remains inspectable, advertises no CPU
capability, and throws `UnsupportedIntrinsic` on evaluation. This form requires
a default-constructible implementation. Operations with required attributes,
such as contraction axes or a broadcast shape, use
`make_intrinsic(implementation, args...)` instead.
Unsupported nodes throw before evaluating their operands. Direct intrinsic calls
and `invoke()` also report `UnsupportedIntrinsic`. An `attributes()` member must
be const and return a value convertible to `IntrinsicAttributes`.

`IntrinsicNode::invoke(values...)` and `FuncNode::invoke(values...)` execute on
supplied operands without traversing dependencies or reading/writing the graph
cache. Normal `evaluate()` fetches dependencies and caches the same computation.
This separates the CPU implementation from future execution scheduling.

`ElementAt(tensor, indices...)` reads one element. `WithElement(tensor, value,
indices...)` returns a copy with that element replaced. Each index is a
`std::size_t` operand. `Select(condition, yes, no)` exposes all three graph
edges and evaluates only the branch chosen by the boolean condition.
`math::select(condition, yes, no)` builds this node; branches of different
value types leave `select` out of overload resolution. Comparing scalar
arithmetic expressions with `<` builds a `Less` intrinsic. Integers of mixed
signedness compare by value (`std::cmp_less`), so `Expr<int>{-1} < 1u` holds.

Matmul and contraction each stay one semantic intrinsic with operand edges and
inspectable attributes. Their loops run inside the CPU kernel at evaluation;
they never expand into scalar expression subgraphs. Arbitrary `apply` callables
remain `OpaqueFunc` nodes and can serve as CPU steps in a future hybrid executor.

## Implementation conventions

Keep tensor data members first so ownership and layout are visible before the
API. Use short plain `//` comments for helper contracts, shape rules, ownership,
and surprising cases; closely related overloads can share a comment.
Name `Expr`/`Param` and plain values directly in comments.

`math_tensor_traits.ixx` defines the small `TensorLike` reader protocol, which
core expressions can use without depending on the tensor kernels.
`evaluation/cpu/math_tensor_ops.ixx` contains shape inference and CPU kernels for
plain values. `evaluation/cpu/math_cpu_intrinsics.ixx` defines typed CPU
implementations independently of graph traversal. `math_intrinsic.ixx` declares
the customization point and its unsupported-operation exception, without
importing kernels. `math_exprops.ixx` builds `Expr` nodes for scalars and
tensors; `math_tensor_exprops.ixx` supplies tensor factories and shape/axis helpers.
Keep axis ordering, static versus runtime checks, and storage aliasing explicit
so future CUDA C++/JIT lowering can preserve the same semantics.

## Shared graph nodes and CUDA

`include/math/graph_node.hpp` exposes `GraphNode` and `ComputationNode<T>`.
`include/math/node_desc.hpp` defines their descriptor types and native scalar
`type_descriptor<T>()`. Tensor and custom type descriptions remain in `math`.
The `math` module re-exports the same classes. The `math_graph_headers` CMake
target supplies the headers without importing modules or CPU kernels.

CUDA backend `.cpp` code belongs in `cuda_ext/host`, with its sources listed
explicitly in that directory's CMake file and built by the main Clang/libc++
toolchain. Currently it contains the dot snippet. Backend code can include the
graph headers or import `math` for
Expr/Param authoring. Pass `expression.get_node()` directly: node identity,
ordered operand edges, descriptors, constant storage and CPU evaluation remain
available on the original graph. Retain a shared node handle while reading
borrowed constant data or using it asynchronously.

For header-defined nodes with fixed operands, `include/math/node_inputs.hpp`
provides the same `NodeInputs<T...>` member used by IntrinsicNode and FuncNode.
It retains operand handles, registers reverse edges and unregisters them on
destruction. Nodes that rewire operands must manage those edges explicitly:
validate before registration, undo partial registration on failure, and detach
before destroying or releasing operands. Reverse edges borrow the dependent
node; leaving one registered after destruction would leave a dangling pointer.
Every successful registration owns one edge, even when operands alias; each
removal releases one edge. Nodes cannot be copied or moved. Expr and Param
handles remain copyable and retain the same shared node.

```cpp
#include <math/graph_node.hpp>

void inspect(const std::shared_ptr<const math::GraphNode> &node) {
  auto description = node->describe();
  auto operands = node->get_children();
  // Inspection does not evaluate the node or change its CPU cache.
}
```

CPU evaluation retains its dirty-state cache: parameter updates invalidate
dependents, stopping at nodes that are already dirty. Mutation, evaluation and
inspection of a shared graph require external synchronization between threads.

CUDA lowering will build its own DAG of backend operations, such as cuBLAS
matmul, cuTENSOR contraction and register casts. The Expr graph supplies the
operation semantics, types and dependencies at compilation. The compiled
callable retains that topology and accepts runtime input values on each call.
Later `track()`/`untrack()` rewiring takes effect after explicit recompilation.
Input shape checks and specialization belong to the compiled callable. This
model needs no backend result cache or graph revision counters.

NVCC compiles `cuda_ext/project` separately. Its `.cu` files can include the
shared headers, but must not receive STL-based graph objects from the libc++
build: NVCC 13.3 does not support modules or libc++ on Linux x86. Kernel launchers
receive buffers, dimensions and operation arguments through C entry points.
Those entry points are `noexcept`; neither STL objects nor C++ exceptions may
cross this boundary. On Linux the NVCC library embeds and hides its host C++
runtime, avoiding system library search paths in the Clang/libc++ process.
Graph traversal and scheduling stay in the backend's
ordinary `.cpp` code. The CUDA subproject uses C++23 with NVCC 13.3 and later,
or C++20 with NVCC 12–13.2; `CMAKE_CUDA_STANDARD` can select C++20 explicitly.
The shared graph headers need C++20, and their NVCC test always uses that standard.

The math test executable includes the host graph tests, without a toolkit or
GPU. They exercise live
Expr/Param access from headers and header-defined computation nodes composed
into Expr. With CUDA enabled, `cuda_graph_headers` also checks native node
construction and invalidation under NVCC, without launching a GPU kernel.

`cuda_ext/host/snippets/dot.cpp` is a minimal interop example. It authors an Expr
dot product, reads its MatMul descriptor and operand edges, and selects the
precompiled kernel in `cuda_ext/project/dot.cu`. The callable accepts new tensor
values on each invocation. Only contiguous float buffers, their length and an
output pointer cross the C boundary; allocation, copies and synchronization
stay inside the CUDA launcher. The single-block reduction is a sample kernel.

CUDA defaults to `ENABLE_CUDA_EXT=AUTO`: CMake enables the extension when it
finds a CUDA 12+ toolkit with NVCC on Linux or Windows. A GPU is only needed to
run kernels. Use `-DENABLE_CUDA_EXT=OFF` to disable it, or `ON` to require it.
Existing build directories keep their cached setting; switch them to automatic
detection with `cmake --preset nix-dev -DENABLE_CUDA_EXT=AUTO`.

Configure, build and run the dot example with:

```sh
nix develop -c just cuda-dot
```

Inside the dev shell, `just cuda-dot` is enough. The recipe requires CUDA and
runs the `run_cuda_dot` CMake target. Set `CUDACXX` or `CUDAToolkit_ROOT` to select
a toolkit; NVCC on `PATH` and standard install locations are also discovered.
Set `CUDAHOSTCXX` to override NVCC's host compiler.

The shell picks up an installed `/usr/local/cuda` toolkit. It uses NixOS's managed
driver directory, detects WSL for its CUDA/DXCore directory, or discovers NVIDIA
libraries through the host's library cache on other Linux systems. General
system library directories stay out of Nix's search path. NVCC uses the system
host compiler; the main project continues to use Clang/libc++.

It prints matching CPU/CUDA results of 32 and 64 before and after a Param update.
The sample and `cuda_dot_kernel` test return 77 when CUDA is unavailable, which
CTest reports as skipped. Both build with the `tests` target when CUDA is
enabled and run through CTest; the sample also belongs to the `snippets` target.

## JIT/CUDA evaluation

CPU evaluation still owns host memory. The shared graph interface provides
inspection and CPU evaluation; CUDA lowering, execution and scheduling remain to
be implemented. Keep ownership separate from the representation a backend
evaluates:

- Graph operations describe tensor values, element types, shapes, and axes.
  Construction has an intrinsic identity; future expression-level transpose,
  permutation and indexing operations will need identities too. An arbitrary `apply()` lambda or `updated()` callback
  is opaque and is not automatically compilable.
- Lowered buffers need a pointer in the correct address space, an element
  offset (currently zero), extents, and element strides. `view()` exposes the
  host pointer and layout today; a CUDA executor must manage device allocations
  and transfers separately. Do not copy the owning C++ object to a kernel.
- Shared ownership stays in the host executor. Kernels receive only buffer
  descriptors. Transpose/permutation can reorder metadata or kernel indexing;
  a backend that requires contiguous inputs may need to materialize them.
- Buffer reuse is a backend liveness/aliasing decision, not part of immutable
  tensor semantics. Immutability does not determine when asynchronous work
  finishes: the executor must retain buffers until all uses complete, including
  uses from other CUDA streams.

This separation follows the tensor-to-buffer model described in
[MLIR bufferization](https://mlir.llvm.org/docs/Bufferization/). Device buffer
lifetimes must also respect
[CUDA stream ordering](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__MEMORY__POOLS.html).
