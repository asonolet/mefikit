# SPDX-FileCopyrightText: 2026 mefikit contributors
# SPDX-License-Identifier: (Apache-2.0 OR MIT)

from spack.package import *
from spack_repo.builtin.build_systems.generic import Package


class MefikitFfi(Package):
    """C++ bindings for mefikit, generated with cxx."""

    homepage = "https://github.com/asonolet/mefikit"
    git = "https://github.com/asonolet/mefikit.git"

    maintainers("asonolet")
    license("MIT")

    # The C++ bindings currently live on this branch. Replace with a release
    # tag once the branch is merged and released.
    version(
        "2026.11.28",
        commit="72614c321dfa8629436e1e8fe680818212117ff2",
    )
    version("develop", branch="ast/cxx_minimal")

    depends_on("c", type="build")
    depends_on("cxx", type="build")
    depends_on("rust@1.90:", type="build")

    conflicts("platform=windows", msg="mefikit-ffi currently supports Linux and macOS")

    def install(self, spec, prefix):
        cargo = which("cargo", required=True)
        cxx = which("c++", required=True)
        ar = which("ar", required=True)

        source = self.stage.source_path
        release = join_path(source, "target", "release")
        bridge = join_path(release, "cxxbridge")

        with working_dir(source):
            cargo("build", "--release", "--locked", "-p", "mefikit-ffi")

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
        install(join_path(self.package_dir, "mefikit-ffi.pc"), pkgconfig_dir)
