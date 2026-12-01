# Classical (cell) element fields — follow-up audit and plan

Status: todo. Companion to `docs/NODE_SUPPORT_PLAN.md` and
`docs/field_nodes_followup.md`. Independent evaluation of whether cell fields are
handled well across mesh tools.

## Core rule

A cell field survives an operation **iff** every output cell can be
unambiguously associated with exactly one input cell (value copied or
transformed deterministically).

- 1:1 mapping → carry the field.
- 1:many (subdivision) → replicate parent value to children (cheap, lossless-ish)
  or drop.
- many:1 or no mapping → drop.

## 1. Preserve as-is (cell set unchanged) — already OK

- `snap`, affine transforms: coords move, cells identical → preserve.
- `reorient`: winding flips, cells identical → preserve (already clones fields).
- `merge_nodes`: cells stay, connectivity rewritten to merged node ids → preserve
  (in-place).
- `remove_unused_coords`: preserve.
- `crack`: cell count/identity preserved (node duplication + connectivity
  rewrite) → preserve (already does). Add regression test.

## 2. 1:1 cell mapping — should carry, currently drops (gap)

### 2.1 `polyze` / `unpolyze` (`crates/mefikit/src/tools/polyze.rs`)
- Currently: `add_element(..., None)` drops all fields; doc says "Fields and
  groups are not transferred."
- Change: restructure to build blocks with fields, like `reorient_view` does:
  for each input block, for each field name, collect the per-element arrays in
  element order and attach to the new block. Families/groups too if desired.
- Rationale: each input cell yields exactly one output cell in the same order,
  so carrying is unambiguous.
- Tests: polyze a mesh with a cell field → field survives with identical values
  per cell; unpolyze round-trips.

### 2.2 `conformize` fast path
- Delegates to `polyze`; inherits the fix above.

## 3. 1:many subdivision — replicate or drop

### 3.1 `simplexize` (`crates/mefikit/src/tools/simplexize.rs`)
- Currently drops (passes `None`), undocumented.
- Recommendation: replicate parent cell value to each child simplex. Each
  `elem.to_simplexes()` yields (et, conn) children; attach the parent's field
  row to each. Requires switching from `add_element` to block-level field
  assembly.
- Minimum: document the drop if replication is not implemented.

### 3.2 `split` (`crates/mefikit/src/tools/split_cells.rs`)
- Currently drops (passes `None`), undocumented.
- Recommendation: replicate parent value to each sub-cell created by the split.
- Minimum: document the drop.

### 3.3 `extrude` multi-layer (`crates/mefikit/src/tools/extrude.rs`)
- Currently drops all fields (cell and node), undocumented.
- Recommendation: replicate each cell's field value to each extruded layer's
  cell. Single-layer path already preserves via `to_shared()`.
- Minimum: document the drop.

## 4. Multi-mesh combine — already handled

- `aggregate` / `concat`: aggregates cell fields by name, requires compatible
  trailing shapes. Keep.
- `duplicate`: preserves cell fields. Keep.
- `stitch`: no clean cell mapping (imprinting). Drop, documented. Keep.

## 5. Subset / selection — already handled

- `extract`, connected components: `with_fields` flag. Keep.
- `from_mesh` (type selection): carries fields for selected types, re-validates
  coverage. Keep.
- `descend` / `boundaries`: produce new lower-dim cells; drop (document).

## 6. Documentation gaps
- Add doc comments to `simplexize`, `split`, `extrude`, `descend`, `boundaries`
  stating that cell fields are dropped (and why).
- Update `polyze` doc if fields become carried.

## 7. Tests
- polyze/unpolyze preserve cell fields.
- simplexize/split/extrude drop-or-replicate behavior documented and tested.
- crack preserves cell fields (regression).

## Implementation order
1. Document drops (simplexize, split, extrude, descend, boundaries) — trivial.
2. polyze/unpolyze carry fields — moderate, highest value.
3. simplexize/split/extrude replication — optional, higher risk.
4. crack regression test.
