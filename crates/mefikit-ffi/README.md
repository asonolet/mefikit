# mefikit C++ bindings

Thin C++ bindings for mefikit, generated with [`cxx`](https://cxx.rs). The
bindings only convert types and delegate to the Rust implementation; they do
not add mesh algorithms or reorder connectivity. TRUST keeps its own
TRUST↔`UMesh` conversion (permutations, polyhedra encoding, boundary/dual
meshes, sub-domains, joints and parallel file naming); these bindings expose the
generic mesh, MED and transfer data.

The C++ surface exposes:

- `mefikit::UMesh`: construction, introspection, connectivity, groups, fields
  and time-series metadata;
- `mefikit::MedFile`, `mefikit::MedSelection` and the `read_med`/`write_med`
  helpers for named MED I/O;
- `mefikit::Transfer`: all four transfer methods and read-only access to the
  prepared sparse matrix.

```cpp
#include <mefikit/mefikit.hpp>

auto selection = mefikit::MedSelection::all();
auto mesh = mefikit::read_med("case.med", "fluid", *selection);

const auto coords = mesh->coords();  // zero-copy slice
const auto conn =
    mesh->regular_connectivity(mefikit::ElementType::TRI3);
const auto pressure = mesh->field_values("pressure",
                                         mefikit::ElementType::TRI3);
```

## MED I/O

`mefikit::MedSelection` builds a partial selection:

```cpp
auto selection = mefikit::MedSelection::none();
selection->add_mesh_all("fluid");              // all fields and steps
selection->add_field_step("solid", "T", -1);   // last step only
selection->add_mesh_geometry("wall");          // no fields

auto loaded = mefikit::MedFile::read("case.med", *selection);
auto fluid = mefikit::MedFile::read_mesh("case.med", "fluid", *selection);
```

`MedSelection::all()` loads everything. `MedSelection::none()` loads nothing
unless meshes are added. When reading a single mesh, a mesh that is not listed
in the selection is read as geometry and groups only; use `add_mesh_all` or
`add_field_*` to load fields.

`mefikit::MedFile` is a multi-mesh container:

```cpp
auto file = mefikit::read_med_file("case.med");
for (const auto &name : file->keys()) {
  const mefikit::UMesh &mesh = file->mesh(name);
  // ...
}

auto output = mefikit::MedFile::empty();
output->insert("fluid", *fluid);
output->write("output.med", mefikit::MedWriteMode::Overwrite);
```

`MedWriteMode::Update` replaces only the meshes present in the container;
`Create` refuses an existing file and `Overwrite` replaces it. A field-only
append API does not exist, so incremental output either rewrites the mesh or
buffers fields in the `UMesh`.

`MedFile::inspect` (or the free `inspect_med`) returns a `MedFileStructure`
with mesh and field metadata, including unsupported MED element type names and
field steps. There is no field-only read API; use `MedSelection` to load only
the fields and steps you need.

## Mesh accessors

```cpp
mesh->n_nodes();
mesh->n_elements();
mesh->space_dimension();
mesh->topological_dimension();       // mefikit::Dimension
mesh->element_types();               // rust::Vec<ElementType>
mesh->n_elements_of(mefikit::ElementType::QUAD4);
mesh->coords();                      // flat (n_nodes, space_dim)
mesh->regular_connectivity(et);      // flat (n_elements, nodes_per_element)
mesh->poly_connectivity_data(et);    // flat node list
mesh->poly_connectivity_offsets(et); // cumulative end offsets
```

`nodes_per_element(et)` returns the fixed node count, or 0 for poly types.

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
zero-copy row-major `(n_elements, n_components)` slice; use the
`mefikit::field_values` helper for an owning `std::vector<double>` copy.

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
auto transfer =
    mefikit::Transfer::prepare_conservative_p0(*src, *tgt, 0.0);
mefikit::apply_update(*transfer, *src, "T", *tgt, "T_target",
                      mefikit::FieldNature::Intensive);
```

The other constructors are `prepare_constant_piecewise`,
`prepare_inverse_distance` and `prepare_moving_least_squares`. The checked
`mefikit::apply_update` wrapper rejects using the same mesh as source and
target with `std::invalid_argument`.

The prepared matrix is read-only accessible:

```cpp
transfer->source_blocks();   // element type, offset, count
transfer->target_blocks();   // element type, count
transfer->row_offsets(et);   // CSR row offsets
transfer->source_indices(et);// flat source cell indices
transfer->weights(et);       // raw weights
transfer->target_measure(et);// target cell measures
transfer->normalized_weights(et); // weights / target_measure per row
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

`MedFile::mesh` and `MedFile::mesh_mut` likewise borrow a mesh from the
container. The reference is invalidated by any mutation of the container.
`MedFile::insert` clones the mesh (cheap for mefikit's Arc-backed arrays) and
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
