# mefikit C++ bindings

Thin C++ bindings for mefikit, generated with [`cxx`](https://cxx.rs). The
bindings only convert types and delegate to the Rust implementation; they do
not add mesh algorithms or reorder connectivity. Domain validation, invariants,
fallback rules, and algorithms live in the `mefikit` crate and are reused by
every binding. TRUST keeps its own
TRUST↔`UMesh` conversion (permutations, polyhedra encoding, boundary/dual
meshes, sub-domains, joints and parallel file naming); these bindings expose the
generic mesh, mesh-file and transfer data.

The C++ surface exposes:

- `mefikit::UMesh`: construction, generic read/write, validation,
  introspection, connectivity, groups, fields, time-series metadata and
  reorientation;
- `mefikit::MeshFile`, `FileSelection`/`MeshSelection`, and the
  `MeshFile::read_mesh`/`write_mesh`/`inspect` methods for named mesh-file I/O
  (MED, CGNS and VTKHDF);
- `mefikit::TransferOperator` with one generic `TransferMethod` interface and
  read-only access to the prepared sparse matrix.

```cpp
#include <mefikit/mefikit.hpp>

auto mesh = mefikit::UMesh::read("mesh.med");
mesh->validate_structure();

const auto coords = mesh->coords();  // zero-copy slice
const auto conn =
    mesh->regular_connectivity(mefikit::ElementType::TRI3);
const auto pressure = mesh->field_values("pressure",
                                         mefikit::ElementType::TRI3);
```

## Mesh-file I/O

`mefikit::FileSelection` builds a partial whole-file selection:

```cpp
auto selection = mefikit::FileSelection::none();
selection->add_mesh_all("fluid");              // all fields and steps
selection->add_field_step("solid", "T", -1);   // last step only
selection->add_mesh_geometry("wall");          // no fields

auto loaded = mefikit::MeshFile::read("case.med", *selection);
```

`FileSelection::all()` loads everything. `FileSelection::none()` loads nothing
unless meshes are added.

`mefikit::MeshSelection` is the per-mesh counterpart used by
`MeshFile::read_mesh`, and matches the core/Python `read_mesh` semantics:

```cpp
auto mesh_selection = mefikit::MeshSelection::none(); // geometry only
mesh_selection->add_field_step("T", -1);              // last step only

auto fluid = mefikit::MeshFile::read_mesh("case.med", "fluid", *mesh_selection);
auto all_selection = mefikit::MeshSelection::all();
auto all_fields = mefikit::MeshFile::read_mesh("case.med", "fluid", *all_selection);
```

`MeshSelection::all()` loads every field and step; `MeshSelection::none()`
loads only geometry and groups.

`mefikit::MeshFile` is a multi-mesh container:

```cpp
auto all = mefikit::FileSelection::all();
auto file = mefikit::MeshFile::read("case.med", *all);
for (const auto &name : file->keys()) {
  const mefikit::UMesh &mesh = file->mesh(name);
  // ...
}
// C++ uses keys() + mesh(name) instead of Python values()/items(): cxx cannot
// put opaque UMesh handles in a vector.

auto output = mefikit::MeshFile::empty();
output->insert("fluid", *fluid);
output->write("output.med", mefikit::WriteMode::Overwrite);
```

`WriteMode::Update` replaces only the meshes present in the container;
`Create` refuses an existing file and `Overwrite` replaces it. A field-only
append API does not exist, so incremental output either rewrites the mesh or
buffers fields in the `UMesh`.

CGNS and VTKHDF conversions use `WriteOptions`/`ReadOptions` builders together
with `MeshFile::write_with_options`, `write_mesh_with_options`,
`read_with_options`, `read_mesh_with_options` and `inspect_with_options`:

```cpp
auto options = mefikit::WriteOptions::vtkhdf_write(true);
options->set_vtkhdf_group("wall",
                          mefikit::VtkhdfGroupTargetKind::CellMask, "");
const auto warnings = mefikit::MeshFile::write_mesh_with_options(
    "case.vtkhdf", "fluid", mefikit::WriteMode::Overwrite, *mesh, *options);

auto read_options = mefikit::ReadOptions::vtkhdf_read();
read_options->add_cell_mask_field("group_inlet");
auto loaded = mefikit::MeshFile::read_mesh_with_options(
    "third_party.vtkhdf", "fluid", *mefikit::MeshSelection::all(),
    *read_options);
```

The same builders expose CGNS BC/subregion/family targets, timeline policies
and VTKHDF missing-step fills; `set_timeline_explicit` takes parallel step,
time and substep vectors (`-1` means no substep). The `write*_with_options`
methods return the write warnings as a `Vec<String>`.

`MeshFile::inspect` returns a `FileStructure` with mesh and field metadata,
including canonical mefikit element type names, opaque unsupported format
element labels and field steps. Static fields have `is_series == false` and an
empty `steps` list; time-series fields list their samples in field step order
as `StepInfo { index, time, substep, has_substep }`. `FileFieldInfo::support`
distinguishes cell and node fields (`SupportKind::Cell`/`Node`). There is no
field-only read API; use `FileSelection`/`MeshSelection` to load only the
fields and steps you need. The metadata values match the Python/Rust
structures; cxx represents maps and optional dimensions as
`Vec<ElementTypeCount>` and `OptionalDimension`.

## Mesh accessors and editing

```cpp
mesh->validate_structure();
mesh->num_nodes();
mesh->num_elements();
mesh->space_dimension();
mesh->topological_dimension();       // mefikit::Dimension
mesh->element_types();               // rust::Vec<ElementType>
mesh->num_elements_of_type(mefikit::ElementType::QUAD4);
mesh->used_nodes();                  // sorted node ids referenced by elements
mesh->node_block_ids();              // node-support ids, empty if none
mesh->coords();                      // flat (n_nodes, space_dim)
mesh->regular_connectivity(et);      // flat (n_elements, nodes_per_element)
mesh->poly_connectivity_data(et);    // flat node list
mesh->poly_connectivity_offsets(et); // cumulative end offsets
auto fixed = mesh->reorient();       // new mesh with canonical winding
```

`nodes_per_element(et)` returns the fixed node count, or 0 for poly types.
`UMesh::read` and `UMesh::write` dispatch on the file extension for the
formats supported by mefikit and operate on one mesh. Use
`MeshFile::read_mesh`/`write_mesh` or the `MeshFile` container when the mesh
name and field/step selection matter.

`reorient()` returns a new mesh whose elements follow the canonical winding
(counter-clockwise in 2D, positive signed volume in 3D). The source mesh is
unchanged, and blocks, fields, groups and node fields are preserved.

Groups are per element type:

```cpp
mesh->group_names();
mesh->group_ids("wall", mefikit::ElementType::QUAD4);
mesh->element_groups(mefikit::ElementType::QUAD4, 0);
mesh->add_group("wall", mefikit::ElementType::QUAD4, {0, 3});
mesh->remove_group("wall", mefikit::ElementType::QUAD4, {0});
mesh->delete_group("wall");
```

Field metadata and values:

```cpp
mesh->field_names();
mefikit::FieldInfo info =
    mesh->field_info("T", mefikit::ElementType::QUAD4);
const auto values =
    mesh->field_values("T", mefikit::ElementType::QUAD4);
```

`field_info` reports `n_elements` and `n_components`. `field_values` is a
zero-copy row-major `(n_elements, n_components)` slice.

Fields are edited through `set_field_uniform` for a single-block mesh, or the
`mefikit::set_field` helper for a field spanning several element types at one
dimension:

```cpp
mesh->set_field_uniform("T", mefikit::ElementType::QUAD4, 1, values);
mefikit::set_field(*mesh, "T", 1, {
    {mefikit::ElementType::QUAD4, quad_values},
    {mefikit::ElementType::TRI3, tri_values},
});
```

Time-series fields use names of the form `base_step_<n>_time_<t>`:

```cpp
mesh->time_series_bases();     // base name + dimension
mesh->time_steps("T");         // step/time/encoded field name
mesh->next_step("T", mefikit::Dimension::D2);
```

## Connectivity order

Connectivity is returned in mefikit's internal, VTK-like element order. MED
node permutations are applied while reading and writing; TRUST keeps its own
conversion to its internal element ordering. The bindings do not reorder or normalize
connectivity.

## Transfers

```cpp
auto op = mefikit::TransferOperator::prepare(
    *src, *tgt, mefikit::conservative_p0());
mefikit::apply_update(*op, *src, "T", *tgt, "T_target", 0.0,
                      mefikit::FieldNature::Intensive);
```

The method factories are `constant_piecewise(PointLocation)`,
`conservative_p0()`, `inverse_distance(k, exponent)` and
`moving_least_squares(k, weighting, exponent)`. `transfer_field` prepares and
applies in one call. The checked `mefikit::apply_update` wrapper rejects using
the same mesh as source and target with `std::invalid_argument`.

Node-supported transfers use the same methods with explicit supports:

```cpp
auto op = mefikit::TransferOperator::prepare_with_support(
    *src, *tgt,
    mefikit::moving_least_squares(4, mefikit::DistanceWeighting::Constant),
    mefikit::node_support(), mefikit::node_support());
mefikit::apply_update(*op, *src, "T", *tgt, "T", 0.0,
                      mefikit::FieldNature::Intensive);
```

`cell_support(dimension)` selects the usual cell support. The source node ids
are `used_nodes()`; `node_block_ids()` returns the current target support.

The prepared matrix is read-only accessible:

```cpp
op->source_blocks();   // element type, offset, count
op->target_blocks();   // element type, count
op->row_offsets(et);   // CSR row offsets
op->source_indices(et);// flat source cell indices
op->weights(et);       // raw weights
op->target_measure(et);// target cell measures
op->normalized_weights(et); // weights / target_measure per row
```

`source_indices` index the concatenation of `source_blocks()` in order.
`FieldNature::Intensive` conservative transfers normalize by the target
measure; `FieldNature::Extensive` keeps the raw sum. The interpolation methods
store `1.0` as every target measure, so `normalized_weights` is the same as the
raw weights there.

## Ownership and lifetimes

`coords`, regular/poly connectivity, field values and transfer matrix arrays
are zero-copy slices into the Rust object. They are invalidated by any mutable
operation on that object and by destruction. cxx cannot express this lifetime
in C++, so the caller must not keep them across mutations.

`MeshFile::mesh` and `MeshFile::mesh_mut` likewise borrow a mesh from the
container. The reference is invalidated by any mutation of the container.
`MeshFile::insert` clones the mesh (cheap for mefikit's Arc-backed arrays) and
does not take ownership of the C++ handle.

Fallible calls report failures as `rust::Error`; they do not call `exit` or
`abort`. Borrowed-slice lifetime violations and source/target aliasing are
caller errors and must be avoided; cxx cannot detect them in C++.

## Build and test

MED support builds HDF5 from source, so CMake and a C/C++ toolchain are needed
when compiling the Rust side.

The Rust side must be built first:

```console
$ cargo build -p mefikit-ffi             # or --release
$ cmake -S crates/mefikit-ffi/examples -B build/cpp \
        -DCMAKE_BUILD_TYPE=Release
$ cmake --build build/cpp
$ ctest --test-dir build/cpp --output-on-failure
```

`cargo build` publishes the shared library, cxx's generated header and the C++
glue under `target/<profile>/cxxbridge`.

For a non-CMake build:

```console
$ c++ -std=c++17 -I target/debug/cxxbridge/include \
      my_app.cpp \
      target/debug/cxxbridge/src/ffi.rs.cc \
      target/debug/cxxbridge/src/cxx.cc \
      -L target/debug -lmefikit_ffi -Wl,-rpath,$PWD/target/debug \
      -o my_app
```

The bindings do not require Python at runtime.

Optional mesh-operation tools (`descend`, `boundaries`, `merge_nodes`, `snap`,
`polyze`, `select`, ...) are intentionally not bound in this pass; add them only
when TRUST actually needs them.
