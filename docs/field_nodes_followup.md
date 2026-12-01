# Field nodes — follow-up implementation plan

Status: implemented (except optional extrude multi-layer replication). Companion to `docs/NODE_SUPPORT_PLAN.md`.
Agreed policy (see conversation): preserve where obvious, drop where not, aggregate
node fields by concatenation, stitch drops (no reject).

## 1. Preserve support as-is (node set unchanged)

### 1.1 `simplexize` (`crates/mefikit/src/tools/simplexize.rs`)
- Currently builds `UMesh::new(coords)` and drops `field_nodes`.
- Change: after building `new_mesh`, if `mesh.field_nodes()` is present, call
  `new_mesh.set_field_nodes_block(mesh.clone_field_nodes().unwrap())`.
- Rationale: simplexize subdivides cells but does not create or remove nodes, so
  support ids and values remain valid.
- Tests: simplexize a mesh carrying a node field, assert the field survives with
  identical ids/values and `validate_structure()` passes.

### 1.2 `reorient` (`crates/mefikit/src/tools/reorient.rs`)
- `reorient_owned` and `reorient_view` rebuild connectivity but keep nodes.
- Change: carry `field_nodes` over (clone block) into `out`, like cell fields.
  `reorient_view` already clones cell fields; add the sidecar clone.
- Tests: reorient mesh with node field, assert survival.

### 1.3 `extrude` single-layer
- Already preserves via `mesh.to_shared()`; no change. Document.

## 2. Transform support (obvious remapping)

### 2.1 `aggregate` / `concat` (`crates/mefikit/src/tools/transforms.rs`)
Current behavior: rejects any input carrying node support.
New behavior: aggregate node fields when inputs have them, analogous to cell fields.

Policy:
- If **all** inputs have node support OR **none** do: proceed.
- If mixed presence: reject with a clear error ("node support present on some but
  not all aggregated meshes").
- Node-field names: union of names across inputs that have support. For each name,
  require it to be present on every mesh that has support, with compatible trailing
  shapes (like cell fields); otherwise error.
- Remapping: cumulative node offset per input (`node_offsets`, already computed).
  For each input with support, offset its support ids by its `node_offset`, then
  concatenate the ids into the output support (inputs are disjoint node ranges
  after offset, so concatenation is already sorted). Concatenate field values
  along axis 0.
- Implementation: after building `out` cell blocks, if all inputs have support,
  build the output support block from offset ids + aggregated fields + families
  (concatenate families with the same offsets) and call `out.set_field_nodes_block`.
- Tests: aggregate two meshes each with a node field of same name → values
  concatenated with offset ids; mixed support → error; incompatible trailing
  shape → error.

### 2.2 `duplicate` (`crates/mefikit/src/tools/transforms.rs`)
Current: rejects if node support present.
New: replicate node fields per copy.

- For copy `k` (0..n), node offset = `k * n_nodes`. For each copy, offset
  support ids by the copy's node offset and duplicate field values.
- Build output support by concatenating the per-copy support blocks. Set via
  `set_field_nodes_block`.
- Tests: duplicate a mesh with a node field twice → support ids
  `[0..n, n..2n]`, values repeated.

### 2.3 `extrude` multi-layer (`crates/mefikit/src/tools/extrude.rs`)
Current: drops all fields (cell and node).
New (optional, lower priority): replicate node-field values across extruded
layers, analogous to replicating geometry. Single-layer path already preserves
via `to_shared()`.
- For `extrude_connectivity`, base layer nodes keep original values; each
  extruded layer's nodes get a copy of the corresponding base node's value.
- Keep cell-field behavior unchanged (still dropped) unless cell-field extrusion
  is also added; document that node fields are replicated but cell fields are not.
- If replication is not implemented, at minimum document the drop and keep
  current behavior. Tests if implemented.

## 3. Drop (new nodes need interpolation)

### 3.1 `crack` (`crates/mefikit/src/tools/crack.rs`)
- Bug: keeps stale support after duplicating nodes.
- Fix: call `mesh.remove_field_nodes()` at the start (or before return) so the
  result has no support. Document that crack invalidates node fields.
- Tests: crack a mesh with node field → result has no support; `validate_structure`
  passes.

### 3.2 `split` / `slice`
- Already drop; document explicitly. No change.

### 3.3 `stitch` / `conformize` (`crates/mefikit/src/tools/overlay/stitch/mod.rs`)
- Current: drops node fields (builds fresh mesh).
- Policy: **drop, not reject**. Add a doc note; no error variant needed.
- For consistency, ensure `conformize` fast path (polyze) preserving support
  does not contradict the drop policy: keep preservation in polyze (node set
  unchanged) but document that conformize's multi-part path drops support.

## 4. Cost-driven drop

### 4.1 `merge_nodes` (`crates/mefikit/src/tools/snap.rs`)
- Current: remaps support (keep-first), O(n).
- New: drop node fields by default (call `mesh.remove_field_nodes()` before
  remapping geometry, or skip the support block entirely). Remove the support
  remapping code added earlier.
- Rationale: avoids cost; user can remap manually if needed.
- Optional: add `merge_nodes_keep_node_fields(mesh, eps)` for users who want
  remapping (reuse the removed code).
- Tests: merge_nodes on mesh with node field → result has no support;
  `validate_structure` passes.

## 5. Documentation
- Update `docs/NODE_SUPPORT_PLAN.md` §7 table to reflect new policies
  (simplexize/reorient preserve; aggregate/duplicate transform; merge_nodes drops;
  crack drops; stitch drops).
- Update Rust doc comments on each affected function.

## 6. Test additions
- simplexize preserves node field.
- reorient preserves node field.
- aggregate node fields (success + mixed support error + shape error).
- duplicate node fields.
- crack drops node field and validates.
- merge_nodes drops node field.
- stitch drops node field (no error).

## Implementation order
1. simplexize + reorient (trivial, low risk).
2. crack fix (trivial).
3. merge_nodes drop (remove code).
4. aggregate + duplicate node-field support (moderate).
5. extrude multi-layer replication (optional, higher risk).
6. docs + tests.
