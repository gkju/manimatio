# smodel design notes

Nothing here is implemented. `README.llm.md` documents what exists.

## Object expressions

Objects could themselves be expressions, with their properties and parent object
expression as operands. Authoring operations would derive new object expressions:
translate, change a material, or attach to a different parent. `Param` would
remain the explicit place for changing inputs or tracking a different expression.
`ObjExpr` is a working name here, not an implemented type.

The parent relation would be an actual graph dependency. A parent slot could use
`parent.track(next_parent_expr)` to replace that dependency. The existing
`ParamNode::track` already replaces operand edges, rejects cycles and invalidates
dependents; expression evaluation already caches results. If each object's parent
is an operand, hierarchy cycles are graph cycles, so this needs no separate
parent-list type or cycle/invalidation system. Non-transformable parents would
still be dependencies; only their spatial contribution would be skipped.

An `Expr<SObj*>` alone does not establish this relationship: reading mutable
fields through its pointer in a callback does not register those reads as graph
edges. The object expression must depend on the property and parent expressions
that determine its value. Whether that value is an evaluated object or an owning
object handle, and how identity is preserved across derived expressions, remains
to be decided.

Renderers and exporters would consume the evaluated descriptions and
capabilities. Keep capability inspection and numerical transform operations
visible in the graph. CPU evaluation can follow changes made through `track`;
compiled callables would retain the topology captured at compilation and need
explicit recompilation after rewiring, as with other expression graphs.

For now, objects retain ordinary parent links and optional capabilities. Captured
`TransformFrames` follow their parameter inputs; hierarchy changes require
querying the capability again and rebuilding descriptors.

## Blender interop

For a chain of transformable objects, the frame mappings correspond to ordinary
object parenting in Blender: its
[`matrix_local` and `matrix_world`](https://docs.blender.org/api/5.4/bpy.types.Object.html#bpy.types.Object.matrix_local)
expose parent-relative and world transforms. Blender additionally stores
[`matrix_parent_inverse`](https://developer.blender.org/docs/features/objects/transform/)
as an offset set during parenting. It is not the parent's current world matrix or
a continuously recomputed inverse. An exporter would need that offset, and
Blender's constraints and bone-parenting rules have no counterpart here yet.

A `TypstObj` keeps its document as vector SVG, which a Blender adapter could
consume directly. Blender's
[SVG importer](https://docs.blender.org/manual/en/latest/files/import_export/svg_curve.html)
has limited support, so preserving SVG in the scene does not imply every SVG can
be imported unchanged.
