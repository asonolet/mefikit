# TODO

Remaining items from the `dev` review. None of these blocks the current
best-effort quadratic/concave policy; they are follow-ups.

## Deferred by decision

- **Epsilon behaviour** in `is_conform` and the cross-dimensional transfer is
  heavily tested but not translation/scale invariant. It is intentionally left
  untouched for now; do not change it without adding the corresponding
  translation/scale regression tests.
- **Concave input** is assumed convex and is not checked by most tools. This is
  documented globally in `docs/src/reference.md`; do not add per-tool convexity
  checks or reject concave cells.

## Correctness and edge cases

- `is_conform`: concave `PHED` volume intersections still use convex clipping;
  either decompose concave cells or document the limitation more explicitly.
- `is_conform`: 1D/0D overlaps are not checked; `NoVolumeCells` is also returned
  for empty 2D meshes. Consider renaming and a conformance-specific error type
  instead of `StitchError`.
- `slice`: an empty slice can still panic in meshless transfers (empty target).
  Guard the callers or document the requirement.
- `slice`: concave 3D/`PHED` faces are not checked; non-closed loops are
  silently dropped; annulus/hole sections are emitted as separate filled
  polygons.
- `slice`: the internal tolerance is not configurable; families/groups are not
  propagated consistently; curved quadratic cells are only linearized.
- `groups`: empty group assignment currently deletes/never creates the group.
  Decide whether empty groups are stored or whether assignment means deletion,
  then document and test it.
- `groups`: the bulk additive `add_to_groups` API was removed; provide a
  single-rebuild replacement if bulk additions are common.
- `groups`: CGNS `ZoneSubRegion_t` groups and `EdgeCenter` fields are not
  visible in ParaView; consider `Family_t`/`ZoneBC_t` or document the
  interoperability limit.
- `io`: CGNS/`.vtkhdf` writers drop mixed-dimension fields by design; document
  the read and write behaviour for third-party files.
- `io`: make saves atomic (write a temp file, then rename) and explicitly flush
  the zip writer; map `Encode`/write failures to `OSError` rather than
  `ValueError` where appropriate.
- `io`: CGNS reserved node names can still collide with generated group/field
  nodes. Surface a clear error before creating anything.
- `transfer`: the saved SciPy matrix is name-sorted by element type, while field
  arrays flatten in enum order. Document the column order and/or export a helper
  that applies the matrix to field dictionaries.
- `transfer`: `load` trusts `shape.npy` before allocating the source remap;
  cap sizes against the actual arrays and use `try_reserve`.
- `transfer`: store the space dimension in the v1 metadata; validate
  method-specific construction invariants such as ConstantPiecewise
  full-dimensionality.
- `transfer`: `ElementType::name()` is documented as the serialized name but
  serde still uses variant names. Unify the representation or fix the doc.
- `mpi`: 0D point ties are resolved in local owner-rank order, not global source
  order; preserve global order or document the distributed tie rule.
- `mpi`: fixed tags 4101-4103 can collide with other traffic on the same
  communicator; use per-operator tags or a duplicated communicator.
- `mpi`: add a distributed `PHED` regression test now that `aggregate` preserves
  the face separators and `validate_structure` accepts them.
- `aggregate`: only the PHED sentinel is special-cased; check other poly types
  if new separators are introduced.

## Tests, tooling, and docs

- Add a CI job that runs `pytest` and `mpiexec -n 4 pytest
  tests/test_transfer_mpi.py`; plain `pytest` only exercises `COMM_WORLD` size 1.
- Document/run `cargo test --all-features` (or `--workspace`): the documented
  `cargo test -p mefikit` does not compile the IO tests.
- Remove or use `tests/data/overlapping_wedges_tet.med`; move
  `tests/conformize/main.py` to an example or delete it.
- Regenerate `uv.lock` with the repository uv version; the MPI commit downgraded
  its revision (5 -> 3) and produced marker churn without version changes.
- Stubs: the remaining `_FieldInput` aliases on reductions should be checked
  against the runtime; add a docstring/final marker to `ConformanceChecks`.
- Docs: qualify “Conserves: yes” for downcast transfers (only same-dimension
  transfers conserve the source integral), and restore the `Gradient.apply_update`
  row removed from the reference table.
- `slice`: add a MedCoupling cross-check for length/area if its slicing API is
  usable from Python.

## C++ bindings for existing MED and mesh functionality

The Python layer already exposes much more than the C++ FFI. The immediate work
is to bind what mefikit already implements, not to add new MED features.

### Expected division of responsibility

TRUST will keep its own TRUST↔`UMesh` conversion: element/node permutations,
polyhedra encoding, boundary and dual mesh construction, sub-domains, joints,
and parallel file naming. mefikit should expose the generic data and MED
container operations, not TRUST-specific mapping.

The bindings should therefore:

- expose raw mesh data in a stable order: coordinates, per-element-type
  regular/poly connectivity, groups, field names and values;
- document explicitly that connectivity is returned in mefikit's internal
  (VTK-like) order and where MED permutations are applied;
- read/write MED meshes by name, preserving group names/ids and field support;
- allow a `UMesh` read from MED to be cached and reused; a field-only read API
  does not exist today, so callers use `MedSelection` to avoid loading
  unrelated fields/steps;
- report failures as C++ exceptions crossing the FFI, never `abort`/`exit`;
- not require Python at runtime.

Priority: `MedFile` I/O and `UMesh` accessors first, the transfer matrix second,
optional mesh operations last.

### Bind `MedFile` and named MED I/O

`MedFile` already supports multiple named meshes, field/step selection,
metadata inspection and `Create`/`Overwrite`/`Update`. None of this is exposed
in C++ today; `UMesh::read/write` in `ast/cxx` only handles a single mesh and
fixes the mesh name to `"mesh"`.

- Add `read_med(path, mesh_name, selection)` and
  `write_med(path, mesh_name, mode)`.
- Add `inspect_med(path)` exposing `MedFileStructure`, `MedMeshInfo` and
  `MedFieldInfo`.
- Expose `MedSelection` (per-mesh fields and step selection) so callers can
  avoid loading everything.
- Expose `MedWriteMode` and the `Update` semantics. `Update` currently unlinks
  and rewrites the mesh and all fields present in the `UMesh`; a field-only
  append API is not available, so incremental output either rewrites the mesh
  or buffers fields in the `UMesh`.
- Expose multi-mesh containers (`MedFile` keys/values) rather than forcing one
  `UMesh` per file.

### Bind mesh introspection

These are already implemented in Rust/Python and missing from the C++ API:

- `coords()`, `n_nodes()`, `space_dimension()`, `topological_dimension()`;
- `element_types()`, `n_elements_of(et)`;
- `regular_connectivity(et)`, `poly_connectivity(et)`;
- group names and per-element-type group ids, plus add/remove group;
- `field_names()`, `field_info(name, et)`, `field_values(name, et)`;
- time-series/field-step metadata if output steps are written incrementally.

`ast/cxx` already has `element_types`, `field_names`, `field_info` and
zero-copy `field_values`; the missing pieces are coordinates, connectivity,
groups and named MED I/O. Decide whether to port those bindings into
`ast/cxx_minimal` or make `ast/cxx` the base before extending it.

### Existing mesh operations (optional, not on the MED I/O critical path)

These tools are implemented and Python-visible but not bound. Bind only those
that TRUST actually uses, to avoid widening the C++ API for no reason:

- `descend` / `boundaries` for face/boundary mesh construction;
- `merge_nodes` / `snap` for coincident vertices;
- `polyze` / `unpolyze` for convert-all-to-poly workflows;
- `select` / `GroupRef::to_mesh` / `connected_components` for submesh
  extraction.

### Expose the existing transfer matrix

`TransferOperator` already builds a row-sparse representation with source
indices, raw overlap weights and target measures. Expose it read-only instead
of re-deriving intersections downstream:

- target element type/index, source element type/index, weight, target measure;
- a documented helper for normalized row weights (`weight / target_measure`);
- keep the `FieldNature::Intensive`/`Extensive` semantics documented.

This is not a new algorithm; it is exposing data that the operator already
computes.

### Out of scope for this binding pass

These are real gaps but they are not bindings of existing functionality. TRUST
must keep a fallback or schedule them as separate features:

- node fields (`UMesh` has no node-field storage; MED node supports are skipped);
- MED axis type (`REP`) and other mesh metadata;
- component names/units and other field metadata;
- profiles/partial supports, joints, `PYRA5`/`HEXGP12`;
- C++ distributed transfer;
- mesh/field merge (`Merge_MED`-style operations).

### Tests and documentation

- Add C++ round-trip tests: read named MED mesh + fields, inspect
  coords/connectivity/groups/fields, write back, compare with a
  Python/MEDCoupling reference.
- Add accessor tests for regular and poly connectivity, groups, field names and
  field values.
- Add an FFI ownership/lifetime section: borrowed slices, `UMesh` mutability,
  and error/panic behaviour.
- Reconcile the `ast/cxx` and `ast/cxx_minimal` FFI surfaces before adding more
  API, so there is a single documented C++ surface.
