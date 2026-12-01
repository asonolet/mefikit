# Spack package for `mefikit-ffi`

This repository contains the Spack recipe for the mefikit C++ bindings.

## Use

Add the repository and install a build:

```console
spack repo add /path/to/mefikit/packaging/spack_repo/mefikit
spack install mefikit-ffi@develop   # follows the dev branch
spack install mefikit-ffi@0.8.0     # example of a tagged release
```

Pinned versions are mefikit release tags: the recipe's managed block maps
`version("X.Y.Z", tag="vX.Y.Z")`. `update_release_pin.py` keeps it in sync with
the release PR, and the Spack workflow rejects a release PR that lacks the
matching pin. `2026.11.30` is a temporary pre-release snapshot (a commit pin)
until the first release tag contains the C++ bindings.

## Consume from CMake

The package installs a CMake package configuration under
`<prefix>/lib/cmake/mefikit`:

```cmake
find_package(mefikit CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE mefikit::mefikit)
```

The target provides the `UMesh` and `Transfer` C++ API from
`<mefikit/mefikit.hpp>`, plus the generated cxx glue.

In a Spack build, point CMake at the dependency prefix explicitly if the
module does not populate `CMAKE_PREFIX_PATH`:

```cmake
list(PREPEND CMAKE_PREFIX_PATH "${MEFIKIT_FFI_ROOT}")
```

or pass `-Dmefikit_DIR=<prefix>/lib/cmake/mefikit` when configuring.

A `pkg-config` file is also installed:

```console
pkg-config --cflags --libs mefikit-ffi
```

## Notes

- The recipe builds the Rust `mefikit-ffi` crate with Cargo and compiles the
  cxx bridge glue with the Spack C++ compiler. MED support builds HDF5 from
  source, so CMake and a C/C++ toolchain are build dependencies.
- Cargo fetches the locked crates.io dependencies during the build. For an
  offline site, provide a Cargo vendor/mirror or add the dependencies to the
  Spack package as needed.
- Linux and macOS are supported. Windows is currently rejected because the
  Rust cdylib/import-library layout differs.
