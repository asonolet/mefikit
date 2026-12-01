# `field_nodes` sidecar — design and implementation plan

## Status

Design proposal, not implemented. This document is the reference for a later
implementation. It does not change the current `VERTEX` semantics.

This plan supersedes the earlier `ElementType::NODE_SUPPORT` proposal. The
primary design is now a sidecar `field_nodes` block at the `UMesh` level. The
`NODE_SUPPORT` element-type alternative is kept in §13 for comparison and
possible future evolution.

## 1. Context

TRUST calls its node-located fields `CHAMPPOINT` / `SOM` fields. In MED terms
these are `ON_NODES` fields: one value per mesh node. The corresponding TRUST
field classes are `Champ_Fonc_P1_MED` and `Champ_Fonc_Q1_MED`.

mefikit currently has:

- `ElementType::VERTEX`, a real 0D geometric element (point);
- fields attached to element blocks, with one field per element;
- a rule that a field must cover every element type at its topological
  dimension;
- MED I/O that writes a field on a `VERTEX` block as an `ON_CELLS` field on
  `MAI.PO1`, not as an `ON_NODES` field.

Representing a SOM field as a plain `VERTEX` block in `element_blocks` has
three problems:

1. `VERTEX` is also a legitimate geometric type (1D boundaries, particles,
   isolated points).
2. A vertex-block field is not an `ON_NODES` MED field.
3. `VERTEX` and a node-support block cannot coexist in the current
   `BTreeMap<ElementType, ElementBlock>`.

A separate `node_fields` map avoids those problems but duplicates field,
selector, group and transfer machinery, and still needs a node-id set to handle
unused or midpoint coordinates.

The proposed solution is a **sidecar `ElementBlock` of type `VERTEX`**, stored
outside `element_blocks`:

```text
UMesh
├── coords
├── element_blocks          # geometric D3/D2/D1 elements
└── field_nodes             # optional VERTEX block, one cell per field node
    └── fields              # normal ElementBlock/FieldBase fields
```

The block keeps all `ElementBlock` semantics (connectivity, fields, groups) but
is deliberately excluded from geometric element iteration and MED cell output.

## 2. Decision summary

Add an optional `field_nodes: Option<ElementBlock>` to `UMeshBase` and
`UMeshView`.

- It is a `VERTEX` block with one cell per node.
- It is not in `element_blocks`.
- It is not a geometric element.
- It does not affect `topological_dimension()`, `num_elements()`,
  `elements()`, `blocks()` or `element_types()`.
- It carries node fields in the normal `ElementBlock.fields` map.
- A dedicated `NodeField` API exposes it; generic geometric field APIs ignore
  it.
- MED I/O writes its fields as `ON_NODES`, not as `MAI.PO1`.

This is a sidecar, not a new `ElementType`. It is the smallest design that
reuses element/field machinery while keeping node support out of geometry.

## 3. Why this design

### Advantages

- **No new `ElementType` variant.** No exhaustive-match audit for
  `ElementType`, no FFI/Python enum change, no MED geometry code.
- **No field-coverage exception.** Generic geometric fields remain unchanged;
  `field_nodes` fields are accessed through a separate API.
- **No collision with real `VERTEX` elements.** A mesh can have both geometric
  vertices and node support.
- **Geometry tools are safe by construction.** Since `field_nodes` is not in
  `element_blocks`, `elements()`, `descend`, `boundaries`, transfers and
  conformance do not see it unless explicitly requested.
- **MED writing is simpler.** The mesh writer naturally cannot emit the
  sidecar as `MAI.PO1`; node fields get a dedicated `ON_NODES` branch.
- **Unused/midpoint coordinates are handled explicitly.** The sidecar
  connectivity defines the field-node set instead of assuming every coordinate
  row is a node.

### Costs

- Every `UMesh` constructor, view, clone, serialization path and mesh
  transformation must explicitly carry `field_nodes`. This is the main
  robustness risk.
- Node fields are not visible to generic `fields()`, selectors or transfers;
  a dedicated `NodeField` API is required.
- A single optional slot is not a general “supports” model; future support
  kinds would require another slot or a refactor.

### Alternatives considered

| Design | Verdict |
|---|---|
| Plain `VERTEX` in `element_blocks` | Rejected: conflicts with real 0D geometry and writes `MAI.PO1`. |
| `ElementType::NODE_SUPPORT` in `element_blocks` | More integrated, but requires enum plumbing, field-coverage exception, geometry filtering and MED cell special cases. Kept as a future option. |
| Separate `node_fields` map | Pure I/O sidecar; duplicates field/group/selector APIs and needs a node mask. Not preferred. |
| `supports: BTreeMap<Support, ElementBlock>` | Most extensible; overkill for the first CHAMPPOINT implementation. A possible later refactor. |
| `field_nodes: Option<ElementBlock>` sidecar | **Recommended first implementation.** |

## 4. Data model

### 4.1 Type

`field_nodes` is an `ElementBlockBase<C, F, G>` whose `cell_type` is
`ElementType::VERTEX`.

- Regular connectivity, one node per cell.
- Fields are stored in `block.fields` as usual.
- Optional groups are node groups.

`UMeshView` has the corresponding borrowed form:

```rust
pub struct UMeshBase<N, C, F, G> {
    coords: ArrayBase<N, Ix2>,
    element_blocks: BTreeMap<ElementType, ElementBlockBase<C, F, G>>,
    field_nodes: Option<ElementBlockBase<C, F, G>>,
}
```

### 4.2 Invariants

At most one `field_nodes` block exists.

If present:

- connectivity is regular, one node per cell;
- node ids are unique;
- node ids are sorted ascending, for deterministic field order;
- every node id is a valid coordinate row;
- there are no `usize::MAX` or negative sentinels;
- field arrays have length `n_field_nodes` (or
  `n_field_nodes × n_components`).

### 4.3 Coverage

Let `G` be the set of geometric element blocks (`element_blocks` only).
Let `d_max` be the maximum topological dimension in `G`, and let

```text
R = union of node ids referenced by all blocks of dimension d_max
```

`R` is the set of nodes of the highest-dimensional geometric elements.

The construction invariant is:

```text
R ⊆ S
```

where `S` is the set of `field_nodes` ids.

Extra support nodes are allowed: they can represent nodes that carry values but
are not referenced by top-dimensional cells.

For **MED `ON_NODES` output**, a stronger invariant is required:

```text
S = set of all nodes of the mesh being written
```

If `S` does not cover all written mesh nodes, the writer must either:

- call/require `remove_unused_coords()` and compact the mesh; or
- refuse to write the node field with a clear error.

Profiles/partial node supports are not in scope for the first implementation.

### 4.4 Empty mesh / no geometric elements

If `G` is empty:

- `field_nodes` may still exist for a point cloud or a pure node-field mesh;
- the coverage rule is vacuous;
- `topological_dimension()` remains defined by geometric blocks only and may
  be `None`.

## 5. Field model

Generic geometric fields and node fields are separate:

- `UMesh::field`, `UMesh::fields`, `UMesh::field_names`, `set_field`,
  `remove_field` operate on `element_blocks` only.
- `UMesh::node_field`, `node_field_names`, `set_node_field`,
  `remove_node_field` operate on `field_nodes` only.

This preserves the existing field-coverage rule unchanged and avoids the
ambiguity of a D0 field type that is both geometric and nodal.

Suggested API:

```rust
impl UMesh {
    pub fn field_nodes(&self) -> Option<&ElementBlock>;
    pub fn field_nodes_mut(&mut self) -> Option<&mut ElementBlock>;
    pub fn field_node_ids(&self) -> Option<&[usize]>;

    pub fn set_field_nodes(&mut self, ids: Vec<usize>) -> Result<(), MeshError>;
    pub fn remove_field_nodes(&mut self);
    pub fn validate_field_nodes(&self) -> Result<(), MeshError>;

    pub fn node_field_names(&self) -> Vec<String>;
    pub fn node_field(&self, name: &str) -> Option<NodeFieldView<'_>>;
    pub fn set_node_field(
        &mut self,
        name: &str,
        values: ArcArrayD<f64>,
    ) -> Result<(), MeshError>;
    pub fn remove_node_field(&mut self, name: &str) -> Option<FieldArcD>;
}
```

`NodeFieldView` should expose both ids and values:

```rust
pub struct NodeFieldView<'a> {
    pub ids: &'a [usize],
    pub values: ArrayViewD<'a, f64>, // (n_field_nodes, n_components)
}
```

`values[i]` corresponds to `ids[i]`, not to `coords[i]`. This avoids ambiguity
when the support is a subset of coordinates. A helper may return values in
coordinate order:

```rust
impl NodeFieldView<'_> {
    pub fn to_coordinate_order(&self, n_nodes: usize) -> ArrayD<f64>;
}
```

For TRUST conversion, the field-node support is normally identity over the
domain nodes, so ids are `0..n_nodes` and values are already in coordinate
order.

### Field-node creation policy

- `set_node_field` requires `field_nodes` to exist; it should not silently
  create identity support over all coordinates, because that may not satisfy
  the coverage rule.
- `set_field_nodes(ids)` creates or replaces the block and clears existing node
  fields, or rejects replacement when fields are present; document the choice.
  Recommended: clear with a warning, or provide `replace_field_nodes` with
  explicit semantics.
- A mesh with no node fields may have no `field_nodes` block at all.

## 6. UMesh propagation

Every operation that constructs or transforms a `UMesh` must explicitly decide
what happens to `field_nodes`.

### 6.1 Must carry it

- `UMesh::new` / constructors: `None` by default.
- `UMesh::view()`: borrow the optional block.
- `clone`, `to_owned`, `to_shared`, `with_coords` and similar conversions.
- serde serialization/deserialization: optional field with
  `#[serde(default, skip_serializing_if = "Option::is_none")]`.
- `remove_unused_coords`: include `field_nodes` ids in the used-node set, remap
  connectivity, keep field values in support order.
- `merge_nodes`: merge/deduplicate support entries and define the field-value
  policy. Recommended initial policy: reject when node fields are present;
  otherwise deduplicate ids.
- `select` / `to_mesh`: carry the support, subset it to the selected node set,
  or drop it with a warning.
- affine transforms and `snap`: coordinates only; support unchanged.

### 6.2 Must drop or reject

- `split`, `refine`, `crack`, `overlay`, `stitch`, `conformize` and other
  topology-changing operations invalidate the field-node set.
  Recommended initial policy: drop `field_nodes` with a warning, or reject when
  node fields are present. A later version can regenerate/interpolate.
- `polyze`/`unpolyze`: preserve support; the top-element node set is unchanged.

### 6.3 Must ignore

- `descend`, `boundaries`, geometric subentity construction.
- `is_conform` and geometric conformance.
- generic `TransferOperator` source/target selection.
- `elements()`, `blocks()`, `element_types()`, `num_elements()`,
  `topological_dimension()`.

### 6.4 Helper

Add a single internal helper used by all UMesh transformations, e.g.:

```rust
fn copy_field_nodes_from(&mut self, other: &UMesh, remap: impl Fn(usize) -> usize);
```

This reduces the risk of silently dropping node fields in one operation.

## 7. Mesh operations

| Operation | `field_nodes` behaviour |
|---|---|
| `snap`, affine transforms | Coordinates move; support ids and values unchanged. |
| `remove_unused_coords` | Support nodes count as used; connectivity is remapped; support order and field values stay unchanged. Unused coordinates are removed. |
| `merge_nodes` | Must deduplicate support entries. Initial policy: reject when node fields are present, otherwise merge ids. |
| `select` / `to_mesh` | Include only when explicitly selected; subset ids/fields or drop with warning. |
| `split`, `refine`, `crack` | Topology changes; drop support with warning or reject if node fields exist. |
| `overlay`, `stitch`, `conformize` | Same as topology-changing operations. |
| `polyze` / `unpolyze` | Preserve support; top-element nodes are unchanged. |
| `descend`, `boundaries` | Ignore. |
| `is_conform` | Ignore. |
| Generic transfers | Ignore `field_nodes`; a dedicated cell-to-node helper may target it. |
| Groups | Node groups live on `field_nodes`; expose separately from geometric groups. |
| Serialization | Optional `field_nodes` block; fields stored normally. |

### Transfers and links

Cell-to-node sampling can be implemented explicitly:

- build a temporary view with the top-dimensional cells as source;
- use the `field_nodes` block as target;
- evaluate at node coordinates or cell locations;
- write the result with `set_node_field`.

Node-to-cell is not a generic transfer. It should be a dedicated
`NodeFieldLink` operation with explicit semantics:

- evaluate a P1/Q1 field at cell centroids or quadrature points; or
- average node values over each cell.

A P1/Q1 node field must not be silently converted to a P0 cell field: that
loses the basis. The first implementation can omit node-to-cell links and
provide only cell-to-node sampling.

## 8. MED I/O

### Reading

- `read_mesh_base` must not create `field_nodes` for geometry-only reads.
- `read_fields_named` must detect MED node fields (`ON_NODES` support), create
  a `field_nodes` block if needed, and store values through `set_node_field`.
- The support ids should be the MED mesh node ids used by the field, normally
  `0..n_nodes` (or profile ids; profiles are unsupported initially).
- `inspect`/`MedFieldInfo` should report node fields as node/D0 support rather
  than `Unknown`, once this is implemented.
- If a MED node field cannot be represented (profile/partial support), return a
  clear error or skip it with a warning; do not create an invalid support.

### Writing

- `write_mesh_named` does not see `field_nodes`, so it cannot write it as
  `MAI.PO1`.
- `write_fields_named` must branch for node fields:
  - write as `ON_NODES`/`DDA` with the mesh node support;
  - preserve field name, component count and time-step logic;
  - do not use `MAI.PO1`/`ON_CELLS`.
- Before writing, enforce the MED coverage invariant:
  - if support does not cover all mesh nodes, either call
    `remove_unused_coords` or error with a clear message;
  - do not write a field whose values cannot be mapped to the mesh node table.
- Field values are scattered from support order to coordinate order when the
  support is not identity.

### Other formats

- VTK/VTU/VTKHDF: skip the support block as a cell block; write node fields as
  point data if the format supports it.
- CGNS: skip the support block; node fields should map to vertex/flow-solution
  data; may be deferred.
- JSON/YAML: serialize `field_nodes` and node fields; use an optional key for
  backward compatibility.
- Transfer serialization: source/target block ordering must ignore or
  explicitly support `field_nodes`; document the choice.

## 9. FFI, Python and serialization

- No new `ElementType` is needed.
- Add `field_nodes`/`field_node_ids` and `node_field`/`set_node_field` methods
  to the C++ and Python APIs.
- Keep `element_types()`, `blocks()`, `elements()` and `num_elements()`
  unchanged.
- Expose `NodeFieldView` as ids + values so foreign mesh adapters can map to
  their own node ordering.
- Add stubs, docstrings and tests.
- `field_nodes` is an optional serialized block; old JSON/YAML files remain
  readable.

## 10. TRUST-facing expectations

This section is context for downstream integration; it is not part of the
mefikit implementation itself.

- `Mefikit::domaine_to_umesh()` should create `field_nodes` with identity
  connectivity over the domain nodes when a SOM field is exported.
- `Mefikit::set_node_field()` should accept a `DoubleTab` of node values.
- `Mefikit::umesh_to_domaine()` should map node fields to
  `Champ_Fonc_P1_MED`/`Champ_Fonc_Q1_MED` values.
- `Ecrire_MED` `CHAMPPOINT` and `Champ_Fonc_MED` `loc=som` are the first
  consumers.
- For TRUST meshes, support ids normally equal the TRUST domain node order; no
  scatter is needed.

## 11. Tests

Add tests for:

1. `field_nodes` block shape:
   - VERTEX, one node per cell;
   - unique sorted ids;
   - invalid ids rejected.
2. Coverage:
   - covers all top-dimensional nodes: valid;
   - misses a top node: invalid;
   - extra support nodes: valid;
   - empty mesh/empty support.
3. Fields:
   - set/get node field, component shapes, ids/values mapping;
   - generic geometric fields are unaffected;
   - `VERTEX` and `field_nodes` coexist.
4. Propagation:
   - `view`, clone, serde round trip;
   - `remove_unused_coords` with extra coordinates and subset support;
   - `merge_nodes` policy;
   - `select`/`to_mesh`;
   - transforms.
5. MED round trip:
   - write `ON_NODES` and read it back with MEDCoupling/MEDLoader;
   - ensure it is not written as `MAI.PO1`;
   - check field name, component count and time steps;
   - check output with and without unused coordinates.
6. Other I/O:
   - JSON/YAML round trip;
   - VTK point data if implemented.
7. FFI/Python:
   - `field_nodes`/`node_field` APIs;
   - no accidental change to `element_types()`/`set_field`.
8. Regression:
   - existing `VERTEX` fields and MED `PO1` round trips still work.

## 12. Implementation order

### Phase 0 — Structural audit

- Add `field_nodes` to `UMeshBase`/`UMeshView` and all constructors/views.
- Add serde defaults.
- Add propagation tests; compile errors will reveal missed constructors.
- Decide `set_field_nodes` replacement semantics.

### Phase 1 — Support and fields

- Add `field_nodes`, `field_node_ids`, `set_field_nodes`,
  `validate_field_nodes`.
- Add `NodeFieldView`, `node_field`, `set_node_field`, `remove_node_field`.
- Enforce coverage and shape invariants.

### Phase 2 — Mesh operations

- `remove_unused_coords`, `merge_nodes`, `select`/`to_mesh`.
- Drop/reject policy for topology-changing operations.
- Add tests for every operation in §7.

### Phase 3 — MED I/O

- Reader: `ON_NODES` → `field_nodes` + node field.
- Writer: `field_nodes` → `ON_NODES`, never `MAI.PO1`.
- Coverage/scatter/error handling.
- Round-trip tests against MEDCoupling.

### Phase 4 — Other I/O and bindings

- JSON/YAML, VTK point data, CGNS where relevant.
- C++/Python bindings and stubs.
- Cell-to-node sampling helper.

### Phase 5 — Documentation and downstream integration

- Update `mesh_model.md`, `element_conventions.md`, `reference.md`.
- Add TRUST conversion mapping in the TRUST repository, not here.

## 13. Alternatives and future evolution

### `ElementType::NODE_SUPPORT`

A special element type in `element_blocks` is more integrated with block
iteration and could be a D0 transfer target. It requires:

- enum and FFI/Python mirror changes;
- exhaustive-match audits;
- a field-coverage exception;
- geometry filters everywhere;
- MED cell/field special cases;
- resolution of the real `VERTEX`/`NODE_SUPPORT` coexistence issue.

It is a valid later step if node fields become first-class geometric supports,
but it is more invasive than `field_nodes`.

### `supports: BTreeMap<Support, ElementBlock>`

A general support map is the most extensible design:

```rust
enum Support {
    Nodes,
    // future: Edges, Faces, ...
}

supports: BTreeMap<Support, ElementBlock>
```

It would allow multiple field supports without new element types and keep them
out of `element_blocks`. It is overkill for the first CHAMPPOINT
implementation; `field_nodes` can later be migrated to `supports[Support::Nodes]`
without changing the external node-field API if the accessors are designed
carefully.

## 14. Open decisions

1. **Replacement semantics** for `set_field_nodes`: clear existing node fields
   or reject replacement when fields exist?
2. **Coverage check timing**: validate on every mutation, on explicit
   `validate_field_nodes`, or both?
3. **`merge_nodes` policy**: reject when node fields exist, keep-first, or
   average?
4. **Topology-changing operations**: drop support with warning or reject when
   node fields exist?
5. **`select`/`to_mesh`**: subset support nodes or drop support entirely?
6. **Serialization key**: `field_nodes` vs `node_support`; recommended
   `field_nodes` to match the user-facing API.
7. **Node-to-cell links**: out of scope initially; define P1/Q1 evaluation
   before adding.

## 15. Acceptance criteria

The feature is complete when:

- `field_nodes` can coexist with a geometric `VERTEX` block;
- node fields can be set, read and round-tripped through MED as `ON_NODES`;
- no `MAI.PO1` cell block is produced for `field_nodes`;
- support coverage is validated, including unused/midpoint coordinates;
- `field_nodes` survives all operations that should preserve it and is
  explicitly dropped/rejected by topology-changing operations;
- `element_types()`, `num_elements()`, `elements()` and generic fields are
  unchanged;
- C++/Python APIs expose node support explicitly;
- existing `VERTEX` and MED `PO1` behaviour is unchanged;
- tests cover all cases listed in §11.
