# SPDX-FileCopyrightText: 2026 mefikit contributors
# SPDX-License-Identifier: (Apache-2.0 OR MIT)

import json
import os

from spack.package import *
from spack_repo.builtin.build_systems.generic import Package


class MefikitFfi(Package):
    """C++ bindings for mefikit, generated with cxx."""

    homepage = "https://github.com/asonolet/mefikit"
    git = "https://github.com/asonolet/mefikit.git"

    maintainers("asonolet")
    license("MIT OR Apache-2.0")

    # Pinned versions are release tags. `update_release_pin.py` rewrites this
    # block while preparing a release PR and drops the pre-release snapshot.
    # BEGIN release pins
    # Pre-release snapshot until the first release tag contains the bindings.
    version(
        "2026.11.30",
        commit="9bf3865f5bb86c10d1d36d6e3ca26f71a1c67ae6",
    )
    # END release pins
    version("develop", branch="dev")

    depends_on("c", type="build")
    depends_on("cmake", type="build")
    depends_on("cxx", type="build")
    depends_on("rust@1.90:", type="build")

    conflicts("platform=windows", msg="mefikit-ffi currently supports Linux and macOS")

    def _cxxbridge_dir(self, release):
        """Locate the staged cxx header/glue tree.

        Newer Cargo versions changed the build-script directory layout, and a
        pinned source may predate the matching build.rs fix. Accept both known
        layouts, then fall back to searching for the umbrella header.
        """
        candidates = (
            join_path(release, "cxxbridge"),
            join_path(release, "build", "cxxbridge"),
        )
        for candidate in candidates:
            if os.path.isdir(join_path(candidate, "include")) and os.path.isdir(
                join_path(candidate, "src")
            ):
                return candidate

        headers = find(release, "mefikit.hpp", recursive=True)
        if headers:
            return os.path.dirname(os.path.dirname(os.path.dirname(headers[0])))
        raise InstallError(f"cannot find the staged cxx bridge under {release}")

    def install(self, spec, prefix):
        cargo = which("cargo", required=True)
        cxx = which("c++", required=True)
        ar = which("ar", required=True)

        source = self.stage.source_path
        release = join_path(source, "target", "release")

        with working_dir(source):
            cargo("build", "--release", "--locked", "-p", "mefikit-ffi")
            metadata = json.loads(
                cargo(
                    "metadata",
                    "--no-deps",
                    "--format-version",
                    "1",
                    output=str,
                )
            )

        crate_version = next(
            package["version"]
            for package in metadata["packages"]
            if package["name"] == "mefikit-ffi"
        )
        bridge = self._cxxbridge_dir(release)

        mkdirp(prefix.lib, prefix.include)

        suffix = ".dylib" if spec.satisfies("platform=darwin") else ".so"
        install(join_path(release, f"libmefikit_ffi{suffix}"), prefix.lib)

        # Install the umbrella header, the cxx-generated header and cxx's
        # runtime header under one include root.
        install_tree(join_path(bridge, "include"), prefix.include)

        # Compile the generated C++ half of the cxx bridge. Consumers link
        # this static glue before the Rust shared library.
        obj_dir = join_path(source, "target", "spack-cxxbridge")
        mkdirp(obj_dir)
        include = join_path(bridge, "include")
        objects = []
        for name in ("ffi.rs.cc", "cxx.cc"):
            obj = join_path(obj_dir, name.replace(".cc", ".o"))
            cxx(
                "-std=c++17",
                "-O2",
                "-DNDEBUG",
                "-fPIC",
                f"-I{include}",
                "-c",
                join_path(bridge, "src", name),
                "-o",
                obj,
            )
            objects.append(obj)

        archive = join_path(prefix.lib, "libmefikit_cxx_glue.a")
        ar("rcs", archive, *objects)

        cmake_dir = join_path(prefix.lib, "cmake", "mefikit")
        mkdirp(cmake_dir)
        install(join_path(self.package_dir, "mefikitConfig.cmake"), cmake_dir)

        pkgconfig_dir = join_path(prefix.lib, "pkgconfig")
        mkdirp(pkgconfig_dir)
        pc_file = join_path(pkgconfig_dir, "mefikit-ffi.pc")
        install(join_path(self.package_dir, "mefikit-ffi.pc"), pc_file)
        filter_file("@VERSION@", crate_version, pc_file)
