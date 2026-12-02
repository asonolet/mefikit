# I/O node fields — follow-up plan

Status: implemented. Extends node-field support to conversion paths.

## 1. to_pyvista point data (Python, `src/mefikit/io.py`)

Current: `to_pyvista` reads `self.fields` (cell fields) into `cell_data`.
Node fields are ignored.

Change:
- After building `res` (UnstructuredGrid), if `self.field_node_ids()` is not
  None, iterate `self.node_field_names()`. For each name, call
  `self.node_field(name)` → (ids, values). Scatter values from support order to
  coordinate order using `to_coordinate_order(n_nodes)` (NaN for unsupported
  nodes) and assign to `res.point_data[name]`.
- Multi-component: values shape (n_support, k) → point_data array (n_nodes, k).
- If support is not identity (partial), point_data will contain NaNs for
  unsupported nodes; document this.
- Respect `with_fields` filtering: if `with_fields` is a list, include node
  field only if name in list.
- Tests: to_pyvista on mesh with node field → point_data[name] present with
  correct values; filtering works.

## 2. to_meshio point data (Python, `src/mefikit/io.py`)

Current: `to_meshio` returns `meshio.Mesh(coords, cells)` with no data.

Change:
- Build `point_data` dict: for each node field name, scatter to coordinate
  order (NaN where unsupported) and add.
- Optionally build `cell_data` for cell fields for parity.
- Minimum: add `point_data` for node fields only.
- Tests: to_meshio round-trip preserves node field as point_data.

## 3. from_mc ON_NODES support (Python, `src/mefikit/io.py`)

Current: raises ValueError for non-ON_CELLS fields.

Change:
- Detect `field.getTypeOfField()`:
  - `mc.ON_CELLS`: existing path.
  - `mc.ON_NODES`: new path: get values (n_nodes, n_comp); if no field_nodes,
    create identity support; `set_node_field(name, values)`.
  - Other types: raise ValueError as before.
- Validate field mesh matches imported mesh.
- Tests: from_mc with ON_NODES field → node field present.

## 4. VTK (xml) point data (Rust, `crates/mefikit/src/io/vtk_io.rs`)

Current: writer emits no data attributes; reader builds mesh only.

Change (writer):
- If mesh has node support covering all nodes, scatter each node field to
  coordinate order and write as `PointData`.
- Reader: parse `PointData` arrays and create identity node support +
  `set_node_field`. (Optional; writer first.)
- Tests: VTK round-trip node field.

## 5. HDFVTK / CGNS (optional, lower priority)
- HDFVTK: add `PointData` group mirroring `CellData`.
- CGNS: map node fields to vertex `FlowSolution_t`.
- Defer unless needed.

## Implementation order
1. to_pyvista point_data (Python, low risk).
2. from_mc ON_NODES (Python).
3. to_meshio point_data (Python).
4. VTK xml point_data (Rust).
5. Docs update.

## Tests
- Python: to_pyvista point_data, to_meshio point_data, from_mc ON_NODES.
- Rust: VTK round-trip node field (if implemented).
