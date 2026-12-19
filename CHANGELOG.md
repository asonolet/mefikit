# CHANGELOG

## [0.8.0](https://github.com/asonolet/mefikit/compare/v0.7.1...v0.8.0) - 2026-12-19

### Add

- field_nodes sidecar support and follow-up policy ([#76](https://github.com/asonolet/mefikit/pull/76))
- add C++ bindings and Spack packaging for mefikit-ffi ([#75](https://github.com/asonolet/mefikit/pull/75))
- *(ffi)* bind UMesh::reorient in C++

### Fix

- *(io)* reject node update over vertex cell field
- *(io)* ignore DDA field groups

### Performance

- *(transfer)* parallelize 2D conservative P0 with rayon ([#77](https://github.com/asonolet/mefikit/pull/77))

## [0.7.1](https://github.com/asonolet/mefikit/compare/v0.7.0...v0.7.1) - 2026-11-27

### Add

- *(io)* add multi-mesh MED file container ([#71](https://github.com/asonolet/mefikit/pull/71))

### Fix

- *(io)* restore ElementType::med_name public signature
- *(io)* honor MED interlace mode and harden MED I/O ([#73](https://github.com/asonolet/mefikit/pull/73))
- *(bench)* migrate scaling benches to 0.10 API ([#72](https://github.com/asonolet/mefikit/pull/72))

## [0.7.0](https://github.com/asonolet/mefikit/compare/v0.6.2...v0.7.0) - 2026-11-24

### Add

- IMPRINT with quadratic cutters; keep booleans first-order only
- arc-arc intersections and four quadratic-support fixes
- add UMesh.intersect_1d for 2D meshes cut by a 1D mesh
- quadratic 2d overlay
- distributed conservative transfer ([#63](https://github.com/asonolet/mefikit/pull/63))
- save and load transfer matrix
- slicing 2d/3d meshes with lines/planes ([#62](https://github.com/asonolet/mefikit/pull/62))
- trans-dimensional conservative transfer ([#61](https://github.com/asonolet/mefikit/pull/61))
- [**breaking**] stabilize groups API ([#60](https://github.com/asonolet/mefikit/pull/60))
- is_conform with butterfly cell detection ([#59](https://github.com/asonolet/mefikit/pull/59))

### Documentation

- *(conformance)* align merged-node wording with implementation
- list intersect_1d and the quadratic overlay limitation in README
- record why booleans on quadratic meshes are not supported
- a closed cutter loop strictly inside a cell is ignored

### Fix

- document MPI collectives and reject non-full-dimensional slicing ([#67](https://github.com/asonolet/mefikit/pull/67))
- *(quadratic)* handle QPOLY in conformance and slicing
- *(mesh)* preserve PHED face separators when aggregating and validating
- *(io)* validate CGNS names and surface read/write errors
- *(slice)* reject non-finite and concave input and keep empty cuts typed
- *(conformance)* diagnose quadratic surface cells without panicking
- *(overlay)* keep cutter arcs curved in quadratic IMPRINT
- make add_regular_block/add_poly_block replace existing blocks
- build quadratic cell bounds from local connectivity indices
- split pinched cells at the pinch node instead of emitting self-touching QPOLY
- correct quadratic overlay on concave arcs and outside cutter segments
- add non_exhaustive for future proof api
- *(mpi)* reject higher-order cells with a clear error

### Other

- *(deps)* upgrade Rust and Python dependencies ([#69](https://github.com/asonolet/mefikit/pull/69))
- *(windows)* build ARM64 wheels ([#68](https://github.com/asonolet/mefikit/pull/68))
- *(slice)* remove convexity checks and document concave input globally

### Test

- *(conformance)* satisfy clippy in quadratic regression tests

## [0.6.2](https://github.com/asonolet/mefikit/compare/v0.6.1...v0.6.2) - 2026-11-05

### Add

- simplexization ([#55](https://github.com/asonolet/mefikit/pull/55))

### Fix

- tolerance issue in polyhedron ([#57](https://github.com/asonolet/mefikit/pull/57))
- wedge tetrahedrize

### Other

- update dependencies

## [0.6.1](https://github.com/asonolet/mefikit/compare/v0.6.0...v0.6.1) - 2026-10-29

### Other

- update deps
- update Cargo.toml dependencies

## [0.6.0](https://github.com/asonolet/mefikit/compare/v0.5.1...v0.6.0) - 2026-10-28

### Add

- wedge support ([#52](https://github.com/asonolet/mefikit/pull/52))

### Fix

- PHED X, Y, Z computation (coords iterator skip usize::MAX)

### Performance

- do not build src_poly cache
- multithreaded conservativeP0 3D transfer

## [0.5.1](https://github.com/asonolet/mefikit/compare/v0.5.0...v0.5.1) - 2026-10-14

### Fix

- med file groups io ([#50](https://github.com/asonolet/mefikit/pull/50))

## [0.5.0](https://github.com/asonolet/mefikit/compare/v0.4.1...v0.5.0) - 2026-10-13

### Add

- stitch method (conformize3D) and 3d surface overlay ([#43](https://github.com/asonolet/mefikit/pull/43))

### Documentation

- refactor start of the docs
- improve mdbook doc ([#45](https://github.com/asonolet/mefikit/pull/45))
- update docs, change release compilation opts ([#44](https://github.com/asonolet/mefikit/pull/44))

### Other

- Ast/time fields api ([#47](https://github.com/asonolet/mefikit/pull/47))
- Ast/gradient ([#46](https://github.com/asonolet/mefikit/pull/46))
- Ast/misc coords ops ([#41](https://github.com/asonolet/mefikit/pull/41))

### Performance

- small optimization of reverse element connectivity ([#48](https://github.com/asonolet/mefikit/pull/48))

## [0.4.1](https://github.com/asonolet/mefikit/compare/v0.4.0...v0.4.1) - 2026-09-22

### Fix

- family zero is reserved, medfile family name fix
- save fields with FixedLen NOM in .med

### Other

- add module comment to describe med file

## [0.4.0](https://github.com/asonolet/mefikit/compare/v0.3.2...v0.4.0) - 2026-09-18

### Breaking

- unify the Rust `TransferOperator` as a single struct with new backend dispatch, replacing the previous per-backend operator types ([#37](https://github.com/asonolet/mefikit/pull/37))

### Add

- `from_medcoupling`: build a `UMesh` directly from MEDCoupling objects

### Documentation

- mefikit vs medcoupling comparison notebook ([#38](https://github.com/asonolet/mefikit/pull/38))

## [0.3.2](https://github.com/asonolet/mefikit/compare/v0.3.1...v0.3.2) - 2026-09-11

### Fix

- `med_io`: fix MED file reading and writing

## [0.3.1](https://github.com/asonolet/mefikit/compare/v0.3.0...v0.3.1) - 2026-09-06

### Fix

- remove faulty `publish = false` on `mefipy` (it is not published anyway)

### Other

- set up and fix the release process so all packages share one tag

## v0.3.0

### Add

- 3D cell intersection: `Polyhedron::convex_intersection_volume` computes the
  intersection volume of two convex polyhedra, robust to translation, scale and
  warped/nearly-colinear faces.
- ConservativeP0 field transfer now supports 3D source/target meshes via the
  intersection volume (2D intersection area remains supported).
- Mesh reorientation tool (`tools::reorient`, `Reorientable` trait, `mf::reorient`
  free function) exposed in Python as `UMesh.reorient()`: rewinds 2D cells
  counter-clockwise, TET4/HEX8 to positive volume and PHED faces outward, while
  preserving blocks, fields and groups (`Arc`-cheap on an owned `UMesh`).
- MED writer handles polygonal/polyhedral cells (PGON / "POG", PHED / "POE"),
  writes the MED geometry ("GEO") attribute on cell groups and round-trips
  fields.

### Fix

- Polyhedron volume computation is translation invariant and scale-aware;
  warped and nearly-colinear faces are managed, and faces are no longer clipped
  by their own plane.
- HEX8 → poly connectivity winding and the last cell of `to_mc`.

### Performance

- Element API refactor removes unused fields (3–20% gains).

## v0.2.1

### Fix

- Export med with "PFL" attribute on polyhedron element types.
- Used nodes do not return `usize::MAX` (especially not in polyhedron case),
  fixes polyhedron merge_nodes / snap

## v0.2.0

### Add

- Python bindings: mapping-style field access via `mesh.fields`
  (`mesh.fields[name]` handle, `ref[sel] = value` writes and `ref[sel]` reads
  accepting selections or per-element-type id dicts, whole-domain reductions
  `min`/`max`/`sum`/`mean`/`var`/`std`/`integral`, `values()` bulk export,
  `keys()`/`items()`, `rename(old, new)`, `del mesh.fields[name]`).
- Python bindings: mapping-style element groups via `mesh.groups`
  (`mesh.groups[name] = selection | {etype: ids}`, `add`/`remove`, `ids()`,
  `rename(old, new)`, `del mesh.groups[name]`).
- Lazy selection API: `UMesh.select(expr)` returns a lightweight
  `SelectionResult` (`ids()`, `len()`, regional reductions accepting field
  expressions, `to_mesh(with_fields=True)` to materialize a sub-mesh).
- Wildcard selector: `mf.sel.all()` / core `ElementSelection::All`, also
  reachable through `None`, `...` or `[:]` wherever a selector is expected.
- Bare field names as strings are accepted wherever a field value or
  expression is expected (`mesh.fields["copy"] = "T"`, `ref[sel] = "T"`,
  `mesh.select(sel).mean("T")`); unknown names raise a Python error.
- Core: `mf::sel::all()` factory and field view/arc types exported through the
  prelude.
- 2D boolean mesh overlay: `UMesh::overlay` / `OverlayOperation` (IMPRINT,
  UNION, INTERSECTION, DIFFERENCE, SYMMETRIC_DIFFERENCE), exposed in Python as
  `UMesh.overlay` / `OverlayOperation`.
- Field transfer module (`tools::transfer`): `ConstantPiecewiseTransfer`,
  `MovingLeastSquaresTransfer`, `InverseDistanceTransfer` and
  `ConservativeP0Transfer` (2D), plus the `DistanceWeighting` schemes. Exposed
  in Python as `mf.transfer.ConstantPiecewise`, `MovingLeastSquares`,
  `InverseDistance`, `ConservativeP0` and `DistanceWeighting`, with the
  geometry precompute separated from the reusable `apply_update` call.
- Cell splitting tool (`tools::split_cells`), exposed in Python as
  `UMesh.split()` (SEG2, TRI3, QUAD4, TET4, HEX8).
- HDF5/VTKHDF reader and writer (`io`), driven by the file extension in
  `mf::read` / `mf::write` and `UMesh.read` / `UMesh.write` (`.vtkhdf`,
  `.h5`, `.hdf5`).
- New `geometry` module (segment, polygon, polyhedron, region, convexity) and
  reworked `element_traits` (cut, measures, centroids, point-in tests).
- New `tools::centroids` (Centroidable) and `tools::spatial_index`
  (SpatiallyIndexable, BVH).
- Python bindings: top-level `Field`, `OverlayOperation` and `transfer`
  exports, `UMesh.set_field`, `UMesh.num_elements`, and PGON support in the
  `to_pyvista()` conversion.

### Change

- Removed the `UMesh`-level group methods (`select_to_group`,
  `add_to_group`, `remove_from_group`, `delete_group`, `rename_group`,
  `set_groups`, `group_names`, `has_group`); use the `mesh.groups` mapping.
- Removed the tuple-key form `mesh.fields["name", sel] = value`; use
  `mesh.fields["name"][sel] = value`.
- `FieldRef.to_dict()` renamed to `values()`.
- `UMesh.select()` now returns a lazy `SelectionResult` instead of a
  materialized `UMesh`; use `.to_mesh()` where the sub-mesh is needed.
- `intersect_2d2d` is now private; use `mesh1.overlay(mesh2,
  OverlayOperation::Imprint)` instead.
- New HEX8 node ordering (connectivity convention), breaking for meshes using
  the previous convention.
- Free functions now take `&UMeshView` instead of `UMeshView` by value.

### Fix

- Referencing an unknown field name in a selection reduction or field
  assignment now raises a Python error instead of aborting the process.
- Row ordering when writing field values through element selections: rows are
  written directly in selection order instead of being re-indexed by local
  element ids.
- out-of-bounds index in `in_polygon_stable` when the closest vertex is the
  first one
- performance issue due to allocations when computing measure/selection
- I/O by creating the data directory when writing

## Release v0.1.2

### Fix

- wheel does not use cpu-native instructions
