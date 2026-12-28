# API at a glance

This page is a **cheat sheet**, not the specification. It gathers the Python
API into lookup tables so you can find a name quickly. Behaviour is shown in
context by the notebooks under *Examples*, and the authoritative signatures are
the hand-written type stubs (`src/mefikit/*.pyi`) and your editor's
autocompletion. If something here disagrees with them, they win.

Meshes are `UMesh` objects. Fields and element groups live in two dict-like
mappings on the mesh, and selections are lazy views that only evaluate when
queried.

Some insights on how to use the current Python library:

- Use autocompletion with the tool you like, type hints are provided! A missing
  type hint is a bug, please report it.
- Only high level whole mesh operations are supported through python. For finer
  grain ops either reach me or implement it in rust consuming the `mefikit` rust
  crate.
- Use lazy expressions wherever possible, they are fast, reusable, expressive
  and less error prone than manual indexing. They are inspired from `polars`, a
  DataFrame python-rust lib.
- Visualize with `pyvista`. It lacks type hints and the syntax may not feel
  familiar but the overall experience is really better than anything else.

## Cell support

Unless a tool's own documentation says otherwise, mefikit algorithms assume
**first-order, convex** cells.

- Quadratic and higher-order elements are supported on a **best-effort** basis.
  Some tools use only their corner nodes (effectively linearizing the geometry),
  while others reject them. A tool that rejects a quadratic cell documents it
  and raises an error rather than returning a silent approximation.
- Concave cells are not supported by most algorithms, and convexity is **not
  checked**: these tools assume convex input and may silently return incorrect
  results for concave cells. Concave input is untested. The overlay/intersection
  family (`overlay`, `intersect_1d`) is the only intended producer of concave
  output.

## The fields mapping

`mesh.fields` behaves like a dict keyed by field name. Each entry returns a
`FieldRef`, a handle to read, reduce, or write the stored values.

| Operation | Call | Notes |
|---|---|---|
| list names | `mesh.fields.keys()` / `items()` / `len()` / `name in mesh.fields` | sorted, deterministic |
| get a handle | `ref = mesh.fields["T"]` | `KeyError` if missing |
| create / replace | `mesh.fields["T"] = value` | see accepted values below |
| delete | `del mesh.fields["T"]` | removes every instance |
| rename | `mesh.fields.rename("T", "T2")` | `KeyError` / `ValueError` on bad names |
| bulk export | `mesh.fields.to_dict()` | `{name: {etype: array}}`; `mesh.fields.values()` returns the `FieldRef` list |
| per-etype values | `ref.values()` | `{etype: array}` |
| single array | `ref.numpy()` | one array when the mesh has one element type |
| metadata | `ref.shape`, `ref.dimension()`, `len(ref)` | component shape, mesh dimension, element count |
| provenance | `ref.name`, `ref.base`, `ref.step`, `ref.time`, `ref.substep` | for a plain field `base` is the field name; `step`/`time`/`substep` are `None` unless encoded in the name |

Accepted values for creation and writes:

- a `float` — broadcast to every row
- an `np.ndarray` — full column or per-block rows
- a dict `{etype: array}` — per element type
- an expression: `mf.Field("T") * 2` or another field object
- a string naming an existing field (e.g. `"T"`) — copies it

Reductions over all elements carrying the field:
`min()`, `max()`, `sum()`, `mean()`, `var(ddof=0)`, `std(ddof=0)`,
`integral()` (measure-weighted).

### Partial reads and writes

`ref[selector]` gathers the selected rows as `{etype: array}`; assigning
through `ref[selector] = value` writes them. Selectors are:

- wildcards: `...`, `:` (full slice), or `None`
- an ids dict: `{"QUAD4": [0, 3]}`
- any selection expression: `mf.sel.rect(...)`, `mf.Field("T") > 1.0`, ...

## The node-fields mapping

Node fields (`TRUST CHAMPPOINT`, MED `ON_NODES`) live on the mesh's **used
nodes**, i.e. the node ids referenced by elements, sorted ascending. They are
kept out of the element blocks and exposed through `mesh.node_fields`, a
dict-like mapping of per-node arrays:

| Operation | Call | Notes |
|---|---|---|
| list names | `mesh.node_fields.keys()` / `len()` / `name in mesh.node_fields` | sorted |
| read | `mesh.node_fields["T"]` | a `NodeFieldRef`; call `.numpy()` for the values |
| write | `mesh.node_fields["T"] = array` | first axis must match the used-node count |
| write expression | `mesh.node_fields["T"] = mf.Field("U") * 2` | evaluated on the node support |
| delete | `del mesh.node_fields["T"]` | removing the last field drops the support |
| rename | `mesh.node_fields.rename("T", "T2")` | |
| bulk export | `mesh.node_fields.to_dict()` | `{name: array}` |

`mesh.used_nodes()` returns the sorted node ids referenced by elements and
`mesh.node_block_ids()` returns the support ids (or `None`); the two are always
equal when node fields exist. `NodeFieldRef` mirrors `FieldRef` for the simpler
single-support case: `.numpy()` returns the values, `.node_ids` the matching
node ids, `.shape` the component shape, and reductions
(`min`, `max`, `sum`, `mean`, `var`, `std`) operate over support nodes.
Node-field expressions use the ordinary `mf.Field("T")` constructor and are
evaluated on the node support by `mesh.node_fields[...] = ...` or
`mesh.eval_node(...)`; `mesh.eval(...)` remains the API for fields stored on element
blocks.
Derived meshes (selection, extraction, transforms, reorientation) keep only the
surviving used nodes. `to_pyvista` and `to_meshio` scatter the values onto the
full coordinate table (unused coordinates become `NaN`); MED writes them as
`ON_NODES` and fills unused coordinates with `NaN` without compacting the mesh.
Adding a lower-dimensional block whose nodes are already supported keeps the
fields; adding used nodes that have no values drops the support.

## The time-series mapping

Steps of a transient field are stored as ordinary fields named
`"<base>_step_<n>_time_<t>"` (optionally suffixed with `"_substep_<s>"` for a
MED order label). The `mesh.time_series` mapping groups them by base into
`TimeSeries` handles. `s.substeps()` returns the optional substep values, and
`FieldRef.substep` exposes the substep of an individual step.

Samples are ordered chronologically by `(time, step, substep)`. Three access axes
stay distinct: `s[i]` is the dense `0..len(s)-1` index in that order,
`step`/`substep` are sparse persistent identity labels stored in the field names
(never renumbered), and `time` is the physical timestamp. Timestamps must be
finite and non-decreasing; equal timestamps are allowed. The identity of a sample
is `(step, substep)`. All steps of a series must share the same field shape;
assigning or adding a step with a different shape is rejected (replace the whole
series with `init` to change its shape).

| Operation | Call | Notes |
|---|---|---|
| list bases | `mesh.time_series.keys()` / `items()` / `len()` / `name in mesh.time_series` | sorted |
| get a series | `s = mesh.time_series["T"]` | factory: creates a handle even before the series exists |
| append a step | `s.add(value, time=0.5, dim=None, step=None, substep=None)` / `s.append(...)` | non-decreasing time; auto label = max + 1; returns a `FieldRef` |
| prepend a step | `s.prepend(value, time=..., dim=None, step=None, substep=None)` | time must not exceed the first step; auto label = max + 1, or a free lower label when time equals the first step |
| insert by time | `s.insert(time, value, step=None, dim=None, substep=None)` | chronological; explicit or auto `(step, substep)`; duplicate identity rejected |
| slice to a new series | `s.slice(name, start=None, end=None)` | copies steps with `start <= time <= end`; preserves step/substep labels |
| positional access | `s[i]` / `s[-i]` / `for ref in s:` | dense chronological index; returns `FieldRef`s |
| label access | `s.at(step, substep=None)` / `s.index(step, substep=None)` | sparse persistent `(step, substep)` identity; `index` returns dense position; ambiguous step needs `substep` |
| series metadata | `s.base`, `s.dim()`, `s.steps()`, `s.times()`, `s.substeps()` | chronological columns; times are non-decreasing and may repeat |
| get by time | `s.at_time(t)` / `s.nearest(t)` / `s.latest()` | exact / closest / chronologically last step |
| re-stamp | `s.set_time(step, time, substep=None)` | must preserve neighbouring time order |
| remove by label | `s.remove(step, substep=None)` | `KeyError` if absent |
| remove by position | `del s[i]`, `s.pop(index=-1)`, `s.pop_front()`, `s.pop_back()` | returns removed values as `{etype: array}` for `pop` methods |
| evaluate at time | `s.interpolate(t, method="linear", extrapolate="error")` | lazy `Field`; methods `linear`, `nearest`, `previous`; extrapolation `error` or `clamp` |
| integrate over time | `s.integral(start=None, end=None)` | lazy `Field`; exact piecewise-linear integral, endpoints interpolated |
| average over time | `s.mean(start=None, end=None)` | lazy `Field`; time average |
| initialize/replace | `s.init(times, value, *, steps=None, start_step=0, dim=None)` | value/evaluated expression (`mf.T` allowed) at each timestamp; explicit `steps` allows sparse labels |
| rename | `s.rename("T2")` | moves every step; the handle follows |
| iterate | `list(s)` → `FieldRef`s, `s.items()` → `(step, time, FieldRef)` triples | chronological time order |
| membership | `step in s` | checks persistent step labels |

Static, non-stepped fields are unaffected and live in `mesh.fields` alongside
the encoded step names. Every `FieldRef` also exposes its provenance: `name` is
the stored field name, `base` is the series base for a step (or the field name
for a plain field), `step`/`time` are the decoded step number and timestamp,
and `substep` is the optional MED order label (all `None` for a plain field).

## The groups mapping

`mesh.groups` behaves like a dict keyed by group name. Each entry is a
`GroupRef`.

| Operation | Call |
|---|---|
| create / replace | `mesh.groups["wall"] = sel_expr` or `= {"QUAD4": [0, 1]}` |
| grow / shrink | `ref.add(source)` / `ref.remove(source)` |
| element ids | `ref.ids()` → `{etype: uint64 array}`, `len(ref)` |
| rename | `mesh.groups.rename("old", "new")` |
| delete | `del mesh.groups["wall"]` |

Groups feed back into selections through
`mf.sel.group("wall")` and `mf.sel.exclude_group("wall")`.

## Selections

Selection factories live in the `mf.sel` module:

| Factory | Elements matched by |
|---|---|
| `bbox(min, max)` / `sphere(center, r)` | centroid position (3D) |
| `rect(min, max)` / `circle(center, r)` | centroid position (2D); bounds are min-inclusive / max-exclusive |
| `nbbox` / `nsphere` / `nrect` / `ncircle(..., all)` | node positions, with all/any semantics |
| `ids({"ETYPE": [...]})` | explicit element ids |
| `types(["QUAD4", ...])` | element types |
| `group(name)` / `exclude_group(name)` | membership in a named group |
| `all()` — also `None`, `...`, `[:]` where a selector is expected | everything |

Selections compose with `&`, `|`, `^`, `-`, `~`. Field thresholds produce
selections too: `mf.Field("T") > 1.0`.

Two families of spatial selectors are available (showcased in the
[selection](./python_examples/selection.md) notebook):

- the `n*` variants (`nbbox`, `nrect`, `nsphere`, `ncircle`, `nids`) match
  **node** positions and take an `all=` flag (all vs. any node of the element
  must match);
- `bbox`, `rect`, `sphere`, `circle`, `ids` match **element centroids**.

### Lazy results

`mesh.select(expr)` does not build a mesh; it returns a lightweight
`SelectionResult` that re-evaluates on every call:

- `result.ids()` → `{etype: array}`
- `len(result)`
- reductions with any field expression: `min/max/sum/mean(expr)`,
  `var/std(expr, ddof=0)`, `integral(expr)`
- `result.to_mesh(with_fields=True)` materializes a sub-mesh when needed

```python
hot = mesh.select(mf.Field("energy") > 1e6)
print(hot.mean("energy"))
submesh = hot.to_mesh()
```

## Mesh modification

Most topological tools return a new `UMesh`; the `*_update` variants operate
in-place and return a new mesh only when the result displaced elements
(otherwise `None`).

| Operation | Call |
|---|---|
| build structured grid (SEG2/QUAD4/HEX8) | `mf.build_cmesh(*axes)` |
| descending/finer connectivity | `mesh.descend(src_dim, target_dim)` / `descend_update(...)` |
| boundaries of a dimension | `mesh.boundaries(src_dim, target_dim)` / `boundaries_update(...)` |
| connected parts | `mesh.connected_components(src_dim, link_dim, with_fields)` |
| crack / snap / merge nodes | `mesh.crack(cut)`, `mesh.snap(ref, eps)`, `mesh.merge_nodes(eps)` |
| extrude | `mesh.extrude(along)`, `extrude_parallel(...)`, `extrude_curv(...)` |
| slice by a plane (3D) or line (2D) | `mesh.slice(origin, normal)` |
| slice by a line (2D or 3D) | `mesh.slice_line(origin, direction)` |
| split / polygonize | `mesh.split()`, `mesh.polyze()` / `unpolyze()` |
| boolean overlay | `mesh.overlay(mesh2, operation=None)` |
| surface imprint in 3D | `mesh.overlay_surfaces(mesh2, tol=1e-9)` → `mf.SurfaceOverlay` |
| join meshes as-is | `mf.aggregate(meshes)`, `mf.concat(a, b)` |
| stitch volumes at shared boundaries | `mf.stitch(meshes, tol=1e-9)` → `UMesh` |

`mf.stitch` makes two or more volume meshes (`TET4`, `HEX8` or `PHED`) conformal
wherever their boundaries coincide, so that they can be used as a single mesh:

```python
import mefikit as mf

plate = mf.build_cmesh([0, 2], [0, 2], [0, 1])  # one HEX8
block = mf.build_cmesh([0, 1, 2], [0, 1, 2], [1, 2])  # four HEX8
stitched = mf.stitch([plate, block])  # one PHED mesh, 5 cells

# The interface on z = 1 is now shared: every face there belongs to two cells.
coords = stitched.coords()
```

The result is a single polyhedral mesh: interface nodes exist once, families are
relabeled per input mesh, and fields and groups are dropped. Coincident interfaces
must be piecewise planar within `tol`. This is an *imprint only* operation:
overlapping volumes are not detected, so the output may contain overlapping cells.

`mesh.slice(origin, normal)` cuts a 3D mesh with the plane through `origin` with
normal `normal`, producing a 2D `PGON` mesh embedded in 3D. On a 2D mesh the
hyperplane is the line through `origin` normal to `normal`, and the result is a
1D `SEG2` mesh. `mesh.slice_line(origin, direction)` cuts a 2D or 3D mesh with
the line through `origin` along `direction`; both produce a 1D `SEG2` mesh (in
3D the line is embedded in 3D). The input must be full-dimensional in its space
(a 2D surface embedded in 3D is rejected). Quadrangular sections are kept as `PGON` (they
are not converted to `QUAD4`). Slicing does not copy fields; remap them with a
transfer operator, for example
`sliced.fields["T"] = mf.transfer.ConstantPiecewise(src, sliced)("T")` (see the
[Slicing](./python_examples/slicing.md) notebook).

## Geometric transforms

Pure coordinate transformations, each returning a **new** `UMesh` (the source
is left untouched):

| Operation | Call |
|---|---|
| translate by a vector | `mesh.translate([x, y, z])` |
| scale per axis / uniformly | `mesh.scale([sx, sy, sz])` / `mesh.scale_uniform(s)` |
| rotate around an axis through the origin | `mesh.rotate(axis, angle)` |
| rotate around an axis through a point | `mesh.rotate_about(center, axis, angle)` |
| mirror across a plane through the origin | `mesh.mirror(normal)` |
| mirror across a plane through a point | `mesh.mirror_about(point, normal)` |
| apply an arbitrary affine transform | `mesh.transform(mf.Transform(matrix))` |
| repeat a shape with a step transform | `mesh.duplicate(step, n)` |

Angles are in radian. `mf.Transform` also offers the `identity`, `translation`,
`scaling`, `rotation`, `reflection` and `from_matrix` constructors; `transform`
also accepts a plain 4x4 numpy array.

Field expressions (notably `mf.M` for the on-the-fly measure) can be evaluated
without a stored field. The time symbol `mf.T` is only valid where a time
context exists (time-series initialization and append/insert expressions); pure
spatial evaluation rejects it explicitly:

- `mesh.eval(expr, dim=None)` → `{etype: array}`, e.g. `mf.M` or `mf.Field("T") * 2`
- `mesh.eval_update(name, expr, dim=None)` stores the result in-place
- `mesh.measure()` → per-type measures; `mesh.measure_update()` materializes a
  `"Measure"` field (usually unnecessary, prefer `mf.M`)

## Input / output

`UMesh.read` and `UMesh.write` build a mesh from — or dump it to — a file, the
format being selected by the file extension (`.json`, `.yaml`, `.vtk`, `.vtu`,
`.vtkhdf`, `.cgns`, `.med`):

| Operation | Call |
|---|---|
| read a mesh from disk | `mf.UMesh.read(path)` |
| write a mesh to disk | `mesh.write(path)` |
| in-memory PyVista object | `mesh.to_pyvista(dim=None, with_fields=True)` |
| in-memory meshio object | `mesh.to_meshio()` |
| in-memory medcoupling twin | `mesh.to_mc(lev=None)` / `mf.UMesh.from_mc(mc_mesh)` |

`to_pyvista` copies the mesh (and, by default, its fields) into a
`pyvista.UnstructuredGrid`; `to_meshio` produces a `meshio.Mesh`; the
medcoupling pair converts to / from a `MEDCouplingUMesh`. `QPOLY` maps directly
to PyVista's quadratic polygon and to MEDCoupling's `QPOLYG` cell type; meshio
has no quadratic polygon type and raises `ValueError` for it. See the
[Input/Output](./python_examples/input_output.md) notebook and the `.med`
round-trip in [mefikit vs. medcoupling](./python_examples/compare_medcoupling.md).

### Multi-mesh mesh files

`mf.MeshFile` handles a complete `.med`, `.cgns` or `.vtkhdf` file: named
meshes, the fields of each mesh, node fields, time steps and element groups.
A field belongs to one mesh and one support (cell dimension or nodes); field
names are file-global. `UMesh.read`/`write` remain the single-mesh convenience
path and expect files with exactly one mesh.

| Operation | Call |
|---|---|
| read the whole file | `container = mf.MeshFile.read(path)` |
| read one mesh directly | `mesh = mf.MeshFile.read_mesh(path, "fluid")` |
| metadata only | `structure = mf.MeshFile.inspect(path)` |
| write a new file | `container.write(path, mode="create")` |
| replace a file | `container.write(path, mode="overwrite")` |
| partial update | `container.write(path, mode="update")` |
| add / replace a mesh | `container["fluid"] = mesh` |
| list / index meshes | `container.keys()`, `container["fluid"]` |

`inspect` returns `FileStructure` without loading coordinates or field arrays.
`structure.meshes` maps mesh names to `MeshInfo` (`space_dimension`,
`num_nodes`, `num_cells`, `element_types`, `unsupported_element_types`,
`groups`); `element_types` uses canonical mefikit names (`HEX8`, `QUAD4`, ...)
for every format. `structure.fields` maps field names to `FieldInfo`
(`mesh_name`, `support`, `dimension`, `components`, `is_series`, `steps`).
Static fields have `is_series == false` and an empty `steps` list; time-series
fields list their samples in the format's canonical order, each `StepInfo`
carrying the zero-based `index`, physical `time`, and optional `substep`:
CGNS and VTKHDF list samples chronologically, while MED lists them in MED
iteration/order (`NDT`/`NOR`) order. The MED writer maps the mefikit step label
to `NDT` and an explicit substep to `NOR`; an absent substep of a time-series
step is written as `NOR=-1`. On read, negative or missing `NOR` maps to
`substep=None`, while non-negative `NOR` maps to `substep=Some(NOR)` (including
`NOR=0`). Single-step series whose `(NDT, NOR)` label matches the conventional
static labels `(0, 0)`, `(1, 0)` or `(1, 1)` carry a small `MEFIKIT_SERIES`
marker attribute so they are not confused with external static fields. CGNS and VTKHDF standard metadata
contain only the chronological timeline/time values; their optional mefikit
manifest preserves original sparse `step`/`substep` labels for exact mefikit
round-trip. Reading a standard CGNS or VTKHDF file without a manifest assigns
each field dense chronological labels `0..len-1`. Unsupported format element types are listed as opaque labels in
`unsupported_element_types`; `read` skips them with a warning instead of
failing.

The `selection` argument of `read` is a dict keyed by mesh name:

```python
container = mf.MeshFile.read(
    "case.med",
    {
        "fluid": {  # load this mesh ...
            "T": -1,  # ... only the last step of T
            "pressure": None,  # ... every step of pressure
        },
        "solid": {},  # geometry and groups only
    },
)
```

An empty outer dict loads no mesh. A mesh value of `None` loads every field and
step; an empty dict loads only the mesh geometry and groups. Step selectors
accept `None`/`...` (all steps), an integer (negative counts from the end), a
Python `slice`, or a range/sequence of step indices. `read_mesh` takes the
inner field dict directly: `mf.MeshFile.read_mesh(path, "fluid", {"T": 0})`.
Static fields accept `None`/`...` (load the field) or an empty sequence (skip
it); selecting a step index or slice on a static field is an error.

Update mode opens an existing file and replaces only the meshes/fields present
in the container; unloaded meshes, fields and steps keep their on-disk data.

### Standard CGNS and VTKHDF I/O

CGNS and VTKHDF files contain standard nodes/datasets only. Element groups are
converted explicitly at write time through format options:

```python
container = mf.MeshFile()
container["fluid"] = mesh

# CGNS: groups become standard ZoneBC_t / ZoneSubRegion_t nodes.
container.write(
    "case.cgns",
    mode="overwrite",
    options=mf.CgnsWriteOptions(
        groups={
            "wall": mf.CgnsBoundaryCondition("BCWall", location="face"),
            "inlet": mf.CgnsBoundaryCondition("BCInflow", location="vertex"),
            "source": mf.CgnsSubRegion(),
        },
        timeline=mf.TimelinePolicy.auto(),
    ),
)

# VTKHDF: groups become standard CellData 0/1 masks.
container.write(
    "case.vtkhdf",
    mode="overwrite",
    options=mf.VtkhdfWriteOptions(
        groups={"wall": mf.VtkhdfCellMask(), "source": mf.VtkhdfCellMask()},
    ),
)
```

A VTKHDF `CellData` mask has one 0/1 entry per cell, matching mefikit's
per-element group membership exactly, including top-dimensional and
mixed-dimension groups. `PointData` is reserved for node fields.

The resolved mesh timeline is the union of the time-series field steps by
default, with a warning when fields have different step lists and a documented
fallback for missing VTKHDF steps (`missing_steps="nan"`, `"previous"`, a
constant, or `"drop"`); CGNS simply omits a field at timeline steps where it has
no data. Use `mf.TimelinePolicy.require_common()`,
`from_field("T")` or `explicit([(0, 0.0), ...])` to control it explicitly.
Explicit entries accept `(step, time)` or `(step, time, substep)` so
duplicate-time substeps can be addressed.

CGNS writes `IterationValues` as contiguous timeline indices `0..N-1` and
VTKHDF writes timestamps in standard `Steps/Values`; substeps are not encoded
in standard CGNS or VTKHDF metadata. Mefikit-written files also carry a small
standard-valid manifest (CGNS `Descriptor_t`, VTKHDF top-level `/Mefikit` group
outside `/VTKHDF`) recording the conversions and original sparse step/substep
provenance; reading them inverts the conversions and restores original labels
automatically. For third-party files, reading only standard
geometry/fields/steps by default; non-standard conversions must be requested
explicitly:

```python
container = mf.MeshFile.read(
    "third_party.cgns",
    options=mf.CgnsReadOptions(bc_to_groups=True, subregions_to_groups=True),
)
container = mf.MeshFile.read(
    "third_party.vtkhdf",
    options=mf.VtkhdfReadOptions(cell_mask_fields=["group_wall"]),
)
```

The CGNS flags are independent: `bc_to_groups` and `subregions_to_groups`
convert nodes under their own names, while `families_to_groups` adds groups
named by `FamilyName` (including family-associated BCs). Manifest-restored BC
family annotations remain available through `families_to_groups`, and updating
a manifestless file preserves both family groups and the own names of
family-associated subregions.

For VTKHDF, manifest-owned cell masks keep their recorded group names even when
explicit read options also select them. When updating a file, manifest-recorded
group conversions are preserved unless explicitly overridden or skipped;
`default_group` applies only to groups not covered by the manifest or explicit
`groups` map.

## Field transfers

Remapping a field from a **source** mesh onto a **target** mesh is done with
the `mf.transfer` operators. All of them share the same prepare / apply split:
construction builds the interpolation coefficients once, and applying the
operator to any field is then a single fast sparse product:

| Operator | Kind | Conserves | Signature |
|---|---|---|---|
| `ConstantPiecewise` | cell-based, point location | no | `(src, tgt, def_val=0.0)` |
| `InverseDistance` | meshless, `k`-nearest | no | `(src, tgt, k=4, exponent=2.0, def_val=0.0)` |
| `MovingLeastSquares` | meshless, local fit | no | `(src, tgt, k=10, weighting=DistanceWeighting.Constant(), def_val=0.0)` |
| `ConservativeP0` | measure-weighted overlap (same-dim and downcast) | **yes** | `(src, tgt, def_val=0.0)` |

`MovingLeastSquares` and `InverseDistance` also accept `src_support="nodes"`
and/or `tgt_support="nodes"` to interpolate node fields. A node target receives
values in the same used-node order, so the symbolic transfer can be assigned to
the target mapping with the usual field API:

```python
tgt.node_fields["temperature"] = tr(mf.Field("temperature"))
```

The target node support is created from its used nodes if it does not exist
yet. Use `tr.eval("temperature")` when the eager per-type arrays are needed.

Weighting kernels for `MovingLeastSquares` come from
`mf.DistanceWeighting`: `Constant()`, `InverseDistance(exponent)`
and `Gaussian()`.

Once built, every operator is used the same way:

- `tr(expr, extensive=False)` → the transferred field, as a `Field` on `tgt`;
  store it with `tgt.fields[name] = tr(expr)`
- `tr.eval(expr, extensive=False)` → `{etype: array}`
- `tr.save(path)` writes the prepared sparse matrix to a SciPy-compatible
  `.npz` file; `mf.transfer.load(path, src_mesh, tgt_mesh=None)` restores it
  and validates its element-block counts against the meshes.

`extensive=True` treats the field as extensive (mass, energy): `ConservativeP0`
then keeps the raw measure-weighted sum, whereas intensive fields are
normalized by the target cell measure. Cells uncovered by any source cell keep
the transfer `def_val`. `ConservativeP0` also supports downcast transfers:
3D volume → 2D surface / 1D line / 0D point, 2D surface → 1D line / 0D point,
and 1D line → 0D point, weighted by the intersection measure in the target
dimension. See the [Field transfers](./python_examples/transfers.md) notebook
for the exact formula and assumptions; the timing and correctness comparison
with medcoupling is at the end of [mefikit vs.
medcoupling](./python_examples/compare_medcoupling.md).

When the source and target meshes are split across MPI ranks,
`mf.transfer.DistributedConservativeP0(src, tgt, comm=...)` prepares the same
conservative P0 operator on each rank's local pieces and performs the
communication through `mpi4py`. Only the Python side requires MPI (install the
optional `mpi` extra); the Rust library and its wheels stay MPI-independent.
The operator is reused across fields with the same `eval` / `apply_update`
calls, or use the one-shot `mf.transfer.distributed(src, expr, tgt, comm=...)`.
These operations are **collective**: every rank in the communicator must call
the constructor and each `eval` / `apply_update` / `distributed` call.

## Field gradients

`mf.Gradient` differentiates a **scalar** field with a moving least-squares
(MLS) fit over the `k` nearest source cell centres. Like the transfers it has a
prepare / apply split: the geometric operator is built once and can be applied
to any number of fields. The result is a **vector field** with one component
per space direction (`d` = 2 or 3).

| Constructor | Evaluated at | Signature |
|---|---|---|
| `mf.Gradient(src)` | the source mesh's own cell centroids | `(src, tgt=None, k=10, weighting=DistanceWeighting.Constant(), def_val=0.0)` |
| `mf.Gradient(src, tgt)` | the target mesh's cell centroids | same |
| `mf.Gradient.at_points(src, points)` | an explicit `(n, d)` point array | `(src, points, k=10, weighting=..., def_val=0.0)` |

`weighting` reuses the transfer kernels (`mf.DistanceWeighting`:
`Constant()`, `InverseDistance(exponent)`, `CompactSupport(exponent)`,
`Gaussian()`). A degree-1 fit reproduces affine fields exactly. The source
domain must be **full-dimensional** (a 2D region in 2D, a 3D volume in 3D);
on a lower-dimensional mesh embedded in a higher-dimensional space (a surface
in 3D) the local system is rank-deficient and the gradient is zero.

Usage mirrors the transfers:

| Call | Result |
|---|---|
| `grad(expr)` | the gradient as a lazy vector `Field` on the target; index components with `grad(expr)[0]`, … |
| `grad.eval(expr)` | `{etype: array}`, shape `(n_tgt, d)` |
| `grad.eval_points(expr)` | `(n_points, d)` array (point operators only) |

```python
grad = mf.Gradient(src, tgt, k=12)
tgt.fields["grad_T"] = grad("T")  # lazy vector field
tgt.fields["dTdx"] = grad("T")[0]  # one component
```

The [Field gradients](./python_examples/gradient.md) notebook validates the
operators against analytic gradients and compares the kernels.
