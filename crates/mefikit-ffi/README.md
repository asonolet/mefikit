# mefikit C++ bindings

Minimal C++ access to mefikit, generated with [`cxx`](https://cxx.rs).
The wrapper exposes:

- `mefikit::UMesh`: construction from coordinates and regular/poly blocks, plus
  reading and writing one element type's field values;
- `mefikit::Transfer`: preparation and application of any of mefikit's four
  transfer methods:
  - conservative P0 (`prepare_conservative_p0`),
  - piecewise-constant (`prepare_constant_piecewise`),
  - inverse-distance (`prepare_inverse_distance`),
  - moving least-squares (`prepare_moving_least_squares`).

```cpp
#include <mefikit/mefikit.hpp>

auto src = mefikit::UMesh::from_coords(coords, n_nodes, 2);
src->add_regular_block(mefikit::ElementType::QUAD4, conn, n_cells);
src->set_field("T", mefikit::ElementType::QUAD4, 1, values);

auto tgt = mefikit::UMesh::from_coords(tgt_coords, tgt_n_nodes, 2);
tgt->add_regular_block(mefikit::ElementType::QUAD4, tgt_conn, tgt_n_cells);

auto transfer = mefikit::Transfer::prepare_conservative_p0(*src, *tgt, 0.0);
mefikit::apply_update(*transfer, *src, "T", *tgt, "T_target",
                      mefikit::FieldNature::Intensive);
std::vector<double> result =
    mefikit::field_values(*tgt, "T_target", mefikit::ElementType::QUAD4);
```

`mefikit::apply_update` rejects using the same mesh as source and target (which
would alias the Rust references) with `std::invalid_argument`. The other
methods use the same `Transfer` type:

```cpp
auto cpw = mefikit::Transfer::prepare_constant_piecewise(*src, *tgt, 0.0);
auto idw = mefikit::Transfer::prepare_inverse_distance(*src, *tgt, 4, 2.0, 0.0);
auto mls = mefikit::Transfer::prepare_moving_least_squares(
    *src, *tgt, 10, mefikit::DistanceWeighting::Gaussian, 0.0, 0.0);
```

`exponent` is only used by the `InverseDistance` and `CompactSupport`
weightings. All fallible calls throw `rust::Error`; the only exception is the
source/target alias check in `mefikit::apply_update`, which throws
`std::invalid_argument`.

## Build and test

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
