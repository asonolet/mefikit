import warnings

import numpy as np
import pytest

import mefikit as mf


def _mesh():
    coords = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [2.0, 0.0],
            [2.0, 1.0],
        ]
    )
    mesh = mf.UMesh(coords)
    mesh.add_regular_block(
        "QUAD4", np.array([[0, 1, 2, 3], [1, 4, 5, 2]], dtype=np.uintp)
    )
    mesh.add_regular_block("SEG2", np.array([[0, 1], [1, 4]], dtype=np.uintp))
    mesh.fields["pressure"] = {"QUAD4": np.array([1.0, 2.0])}
    mesh.fields["flux"] = {"SEG2": np.array([3.0, 4.0])}
    mesh.fields["velocity"] = {"QUAD4": np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])}
    mesh.node_fields["temperature"] = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
    for value, time, step in [(1.0, 0.0, 0), (2.0, 0.5, 1)]:
        mesh.time_series["T"].add(
            {"QUAD4": np.full(2, value)},
            time=time,
        )
    # Independent timeline for U (different time at step 1).
    mesh.time_series["U"].add({"QUAD4": np.full(2, 5.0)}, time=0.0)
    mesh.time_series["U"].add({"QUAD4": np.full(2, 6.0)}, time=2.0)
    mesh.groups["wall"] = {"SEG2": [0]}
    mesh.groups["hot"] = {"QUAD4": [1]}
    return mesh


def _options(ext):
    if ext == "cgns":
        return mf.CgnsWriteOptions(
            groups={
                "wall": mf.CgnsBoundaryCondition("BCWall", location="face"),
                "hot": mf.CgnsSubRegion(),
            }
        )
    return mf.VtkhdfWriteOptions(
        groups={
            "wall": mf.VtkhdfCellMask(),
            "hot": mf.VtkhdfCellMask(),
        }
    )


@pytest.mark.parametrize("ext", ["cgns", "vtkhdf"])
def test_standard_roundtrip_with_conversions_and_manifest(tmp_path, ext):
    path = str(tmp_path / f"case.{ext}")
    mesh = _mesh()
    container = mf.MeshFile()
    container["mesh"] = mesh
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        container.write(path, mode="overwrite", options=_options(ext))
    assert any("timeline" in str(w.message) for w in caught)

    loaded = mf.MeshFile.read(path)
    got = loaded["mesh"]
    assert set(got.groups) == {"wall", "hot"}
    assert sorted(got.groups["wall"].ids()["SEG2"]) == [0]
    assert sorted(got.groups["hot"].ids()["QUAD4"]) == [1]
    assert "temperature" in got.node_fields
    np.testing.assert_allclose(
        np.asarray(got.node_fields["temperature"].numpy()).ravel(),
        [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
    )
    np.testing.assert_allclose(
        np.asarray(got.fields["velocity"].values()["QUAD4"]),
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
    )
    assert got.time_series["T"].times() == [0.0, 0.5]
    assert got.time_series["U"].times() == [0.0, 2.0]


@pytest.mark.parametrize("ext", ["cgns", "vtkhdf"])
def test_inspect_and_selection(tmp_path, ext):
    path = str(tmp_path / f"case.{ext}")
    container = mf.MeshFile()
    container["mesh"] = _mesh()
    container.write(path, mode="overwrite", options=_options(ext))

    structure = mf.MeshFile.inspect(path)
    assert list(structure.meshes) == ["mesh"]
    assert structure.meshes["mesh"].num_nodes == 6
    assert structure.meshes["mesh"].element_types["QUAD4"] == 2
    assert structure.meshes["mesh"].element_types["SEG2"] == 2
    assert set(structure.meshes["mesh"].groups) == {"wall", "hot"}
    pressure = structure.fields["pressure"]
    assert pressure.support == "cells"
    assert pressure.dimension == 2
    assert pressure.is_series is False
    assert pressure.steps == []
    temperature = structure.fields["temperature"]
    assert temperature.support == "nodes"
    assert temperature.dimension is None
    assert temperature.is_series is False
    assert temperature.steps == []
    assert structure.fields["T"].is_series is True
    assert [s.time for s in structure.fields["T"].steps] == [0.0, 0.5]
    velocity = structure.fields["velocity"]
    assert velocity.components == 3
    assert velocity.is_series is False
    assert velocity.steps == []

    partial = mf.MeshFile.read(path, {"mesh": {"T": -1, "pressure": None}})
    mesh = partial["mesh"]
    assert mesh.time_series["T"].times() == [0.5]
    assert "pressure" in mesh.fields
    assert "flux" not in mesh.fields
    assert "velocity" not in mesh.fields
    assert "temperature" not in mesh.node_fields
    assert set(mesh.groups) == {"wall", "hot"}

    geometry = mf.MeshFile.read_mesh(path, "mesh", {})
    assert geometry.num_elements() == 4
    assert len(geometry.fields) == 0
    assert set(geometry.groups) == {"wall", "hot"}

    with pytest.raises(KeyError):
        mf.MeshFile.read(path, {"missing": None})
    with pytest.raises(KeyError):
        mf.MeshFile.read(path, {"mesh": {"missing": None}})
    with pytest.raises(ValueError, match="out of range"):
        mf.MeshFile.read(path, {"mesh": {"T": 9}})


@pytest.mark.parametrize("ext", ["cgns", "vtkhdf"])
def test_partial_update_preserves_unloaded_entries(tmp_path, ext):
    path = str(tmp_path / f"case.{ext}")
    container = mf.MeshFile()
    container["mesh"] = _mesh()
    container.write(path, mode="overwrite", options=_options(ext))

    partial = mf.MeshFile.read(path, {"mesh": {"pressure": None}})
    partial["mesh"].fields["pressure"] = {"QUAD4": np.array([9.0, 8.0])}
    partial.write(path, mode="update")

    full = mf.MeshFile.read(path)["mesh"]
    np.testing.assert_allclose(
        np.asarray(full.fields["pressure"].values()["QUAD4"]), [9.0, 8.0]
    )
    assert "flux" in full.fields
    assert "velocity" in full.fields
    assert "temperature" in full.node_fields
    assert full.time_series["T"].times() == [0.0, 0.5]
    assert full.time_series["U"].times() == [0.0, 2.0]
    assert set(full.groups) == {"wall", "hot"}


@pytest.mark.parametrize("ext", ["cgns", "vtkhdf"])
def test_third_party_file_requires_explicit_read_conversions(tmp_path, ext):
    path = str(tmp_path / f"third.{ext}")
    container = mf.MeshFile()
    container["mesh"] = _mesh()
    if ext == "cgns":
        opts = mf.CgnsWriteOptions(
            groups={
                "wall": mf.CgnsBoundaryCondition("BCWall", location="face"),
                "hot": mf.CgnsSubRegion(),
            },
            write_manifest=False,
        )
        read_opts = mf.CgnsReadOptions(bc_to_groups=True, subregions_to_groups=True)
    else:
        opts = mf.VtkhdfWriteOptions(
            groups={
                "wall": mf.VtkhdfCellMask(),
                "hot": mf.VtkhdfCellMask(),
            },
            write_manifest=False,
        )
        read_opts = mf.VtkhdfReadOptions(cell_mask_fields=["group_wall", "group_hot"])
    container.write(path, mode="overwrite", options=opts)

    plain = mf.MeshFile.read(path)["mesh"]
    assert len(plain.groups) == 0
    if ext == "vtkhdf":
        # Mixed-dimension CellData has no unambiguous dimension without a manifest.
        assert "group_wall" not in plain.fields

    converted = mf.MeshFile.read(path, options=read_opts)["mesh"]
    assert set(converted.groups) == {"wall", "hot"}

    inspected = mf.MeshFile.inspect(path, options=read_opts)
    assert set(inspected.meshes["mesh"].groups) == {"wall", "hot"}


@pytest.mark.parametrize("ext", ["med", "cgns", "vtkhdf"])
def test_static_field_selection_semantics(tmp_path, ext):
    path = str(tmp_path / f"static-selection.{ext}")
    container = mf.MeshFile()
    container["mesh"] = _mesh()
    options = None if ext == "med" else _options(ext)
    container.write(path, mode="overwrite", options=options)

    loaded = mf.MeshFile.read(path, {"mesh": {"pressure": None}})["mesh"]
    assert "pressure" in loaded.fields
    loaded = mf.MeshFile.read(path, {"mesh": {"pressure": ...}})["mesh"]
    assert "pressure" in loaded.fields
    skipped = mf.MeshFile.read(path, {"mesh": {"pressure": []}})["mesh"]
    assert "pressure" not in skipped.fields
    skipped = mf.MeshFile.read(path, {"mesh": {"pressure": range(0)}})["mesh"]
    assert "pressure" not in skipped.fields

    with pytest.raises(ValueError, match="static and has no time steps"):
        mf.MeshFile.read(path, {"mesh": {"pressure": 0}})
    with pytest.raises(ValueError, match="static and has no time steps"):
        mf.MeshFile.read(path, {"mesh": {"pressure": [0]}})
    with pytest.raises(ValueError, match="static and has no time steps"):
        mf.MeshFile.read(path, {"mesh": {"pressure": slice(0, 1)}})


def test_vtkhdf_is_standard_only(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = str(tmp_path / "standard.vtkhdf")
    container = mf.MeshFile()
    container["mesh"] = _mesh()
    container.write(
        path,
        mode="overwrite",
        options=mf.VtkhdfWriteOptions(
            groups={"wall": mf.VtkhdfCellMask(), "hot": mf.VtkhdfCellMask()}
        ),
    )
    with h5py.File(path, "r") as handle:
        assert "VTKHDF" in handle
        assert "Mefikit" in handle
        vtk = handle["VTKHDF"]
        assert "GroupData" not in vtk
        assert vtk.attrs["Type"] == np.bytes_("UnstructuredGrid")
        assert "Steps" in vtk
        assert "CellData" in vtk and "PointData" in vtk
        allowed = {
            "Type",
            "Version",
            "NumberOfPoints",
            "NumberOfCells",
            "NumberOfConnectivityIds",
            "Points",
            "Types",
            "Offsets",
            "Connectivity",
            "CellData",
            "PointData",
            "Steps",
        }
        assert set(vtk.keys()) <= allowed


def test_vtkhdf_multi_mesh_and_options_validation(tmp_path):
    path = str(tmp_path / "multi.vtkhdf")
    container = mf.MeshFile()
    container["fluid"] = _mesh()
    solid = mf.UMesh(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]))
    solid.add_regular_block("TRI3", np.array([[0, 1, 2]], dtype=np.uintp))
    solid.fields["density"] = {"TRI3": np.array([5.0])}
    container["solid"] = solid
    container.write(
        path,
        mode="overwrite",
        options=mf.VtkhdfWriteOptions(
            groups={"wall": mf.VtkhdfCellMask(), "hot": mf.VtkhdfCellMask()}
        ),
    )
    loaded = mf.MeshFile.read(path)
    assert set(loaded.keys()) == {"fluid", "solid"}
    np.testing.assert_allclose(
        np.asarray(loaded["solid"].fields["density"].values()["TRI3"]), [5.0]
    )
    with pytest.raises(ValueError):
        container.write(
            str(tmp_path / "bad.vtkhdf"),
            mode="overwrite",
            options=mf.CgnsWriteOptions(),
        )


@pytest.mark.parametrize("ext", ["cgns", "vtkhdf"])
def test_timeline_policies(tmp_path, ext):
    path = str(tmp_path / f"policy.{ext}")
    container = mf.MeshFile()
    container["mesh"] = _mesh()
    if ext == "cgns":
        opts = mf.CgnsWriteOptions(timeline="common")
        opts_t = mf.CgnsWriteOptions(timeline=mf.TimelinePolicy.from_field("T"))
    else:
        opts = mf.VtkhdfWriteOptions(timeline="common")
        opts_t = mf.VtkhdfWriteOptions(timeline=mf.TimelinePolicy.from_field("T"))
    with pytest.raises(ValueError, match="do not share"):
        container.write(path, mode="overwrite", options=opts)
    with pytest.warns(UserWarning, match="outside the explicit timeline"):
        container.write(path, mode="overwrite", options=opts_t)
    loaded = mf.MeshFile.read(path)["mesh"]
    assert loaded.time_series["T"].times() == [0.0, 0.5]
    assert loaded.time_series["U"].times() == [0.0]


def test_vtkhdf_vtk_temporal_compatibility(tmp_path):
    pytest.importorskip("vtkmodules.vtkIOHDF")
    from vtkmodules.vtkIOHDF import vtkHDFReader

    h5py = pytest.importorskip("h5py")
    path = str(tmp_path / "temporal.vtkhdf")
    mesh = mf.UMesh(np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]))
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    for t, v in [(0.0, 1.0), (0.5, 2.0)]:
        mesh.time_series["T"].add({"QUAD4": np.array([v])}, time=t)
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(path, mode="overwrite")

    with h5py.File(path, "r") as handle:
        vtk = handle["VTKHDF"]
        for name, expected in (
            ("NumberOfPoints", [4, 4]),
            ("NumberOfCells", [1, 1]),
            ("NumberOfConnectivityIds", [4, 4]),
        ):
            np.testing.assert_array_equal(vtk[name][()], expected)
            assert vtk[name].shape == (2,)

    import vtk

    reader = vtkHDFReader()
    reader.SetFileName(path)
    reader.UpdateInformation()
    info = reader.GetOutputInformation(0)
    assert list(info.Get(vtk.vtkStreamingDemandDrivenPipeline.TIME_STEPS())) == [
        0.0,
        0.5,
    ]
    reader.UpdateTimeStep(0.5)
    reader.Update()
    out = reader.GetOutput()
    assert out.GetNumberOfCells() == 1
    assert abs(out.GetCellData().GetArray("T").GetTuple1(0) - 2.0) < 1e-12


def test_cgns_pyvista_reads_geometry(tmp_path):
    pv = pytest.importorskip("pyvista")
    path = str(tmp_path / "standard.cgns")
    container = mf.MeshFile()
    container["mesh"] = _mesh()
    container.write(
        path,
        mode="overwrite",
        options=mf.CgnsWriteOptions(
            groups={
                "wall": mf.CgnsBoundaryCondition("BCWall", location="face"),
                "hot": mf.CgnsSubRegion(),
            }
        ),
    )
    tree = pv.get_reader(path).read()
    assert tree.n_blocks > 0


def test_cgns_vertex_bc_and_standard_structure(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = str(tmp_path / "vertex-bc.cgns")
    mesh = _mesh()
    container = mf.MeshFile()
    container["mesh"] = mesh
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        container.write(
            path,
            mode="overwrite",
            options=mf.CgnsWriteOptions(
                groups={
                    "wall": mf.CgnsBoundaryCondition("BCWall", location="vertex"),
                    "hot": mf.CgnsSubRegion(),
                }
            ),
        )
    loaded = mf.MeshFile.read(path)["mesh"]
    assert sorted(loaded.groups["wall"].ids()["SEG2"]) == [0]

    with h5py.File(path, "r") as handle:
        base = handle["mesh"]
        assert base.attrs["label"] == np.bytes_(b"CGNSBase_t")
        assert "MefikitManifest" in base
        zone = base["mesh"]
        assert zone.attrs["label"] == np.bytes_(b"Zone_t")
        assert "ZoneBC" in zone and "wall" in zone["ZoneBC"]
        bc = zone["ZoneBC"]["wall"]
        assert bc.attrs["label"] == np.bytes_(b"BC_t")
        assert bytes(bc[" data"][()]) == b"BCWall"
        assert bytes(bc["GridLocation/ data"][()]) == b"Vertex"
        sub = zone["hot"]
        assert sub.attrs["label"] == np.bytes_(b"ZoneSubRegion_t")
        assert int(sub[" data"][0]) == 2
        assert zone["Solution_Static_C"].attrs["label"] == np.bytes_(b"FlowSolution_t")
        assert zone["Solution_Static_V"].attrs["label"] == np.bytes_(b"FlowSolution_t")
        assert base["BaseIterativeData"].attrs["label"] == np.bytes_(
            b"BaseIterativeData_t"
        )
        assert zone["ZoneIterativeData"].attrs["label"] == np.bytes_(
            b"ZoneIterativeData_t"
        )
        # No old mefikit group descriptor/extension nodes.
        assert "MefikitGroup" not in sub


def test_cgns_heterogeneous_location_timelines_roundtrip(tmp_path):
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    mesh.fields["T_step_0_time_0"] = {"QUAD4": np.array([1.0])}
    mesh.node_fields["N_step_0_time_1"] = np.array([1.0, 2.0, 3.0, 4.0])
    path = str(tmp_path / "hetero.cgns")
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(path, mode="overwrite")

    structure = mf.MeshFile.inspect(path)
    assert [(s.index, s.time) for s in structure.fields["T"].steps] == [(0, 0.0)]
    assert [(s.index, s.time) for s in structure.fields["N"].steps] == [(0, 1.0)]

    loaded = mf.MeshFile.read(path)["mesh"]
    assert set(loaded.fields) == {"T_step_0_time_0"}
    assert set(loaded.node_fields) == {"N_step_0_time_1"}

    partial = mf.MeshFile.read(path, {"mesh": {"N": -1}})["mesh"]
    assert set(partial.fields) == set()
    assert set(partial.node_fields) == {"N_step_0_time_1"}
    np.testing.assert_allclose(
        np.asarray(partial.node_fields["N_step_0_time_1"].numpy()).ravel(),
        [1.0, 2.0, 3.0, 4.0],
    )


def test_vertex_bc_and_vtkhdf_cell_mask_top_dim_group_roundtrip(tmp_path):
    coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ]
    )
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("HEX8", np.array([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.uintp))
    mesh.groups["wall"] = {"HEX8": [0]}

    for ext, options in [
        (
            "cgns",
            mf.CgnsWriteOptions(
                groups={"wall": mf.CgnsBoundaryCondition("BCWall", location="vertex")}
            ),
        ),
        (
            "vtkhdf",
            mf.VtkhdfWriteOptions(groups={"wall": mf.VtkhdfCellMask()}),
        ),
    ]:
        path = str(tmp_path / f"topdim.{ext}")
        container = mf.MeshFile()
        container["mesh"] = mesh
        container.write(path, mode="overwrite", options=options)
        structure = mf.MeshFile.inspect(path)
        assert structure.meshes["mesh"].groups == ["wall"]
        loaded = mf.MeshFile.read(path)["mesh"]
        assert set(loaded.groups) == {"wall"}
        assert list(loaded.groups["wall"].ids()["HEX8"]) == [0]


def test_vtkhdf_cell_mask_groups_cover_top_and_mixed_dimensions(tmp_path):
    h5py = pytest.importorskip("h5py")
    mesh = _mesh()
    mesh.groups["top"] = {"QUAD4": [1]}
    mesh.groups["mixed"] = {"QUAD4": [0], "SEG2": [1]}

    for manifest in (True, False):
        path = str(tmp_path / f"cell-masks-{manifest}.vtkhdf")
        container = mf.MeshFile()
        container["mesh"] = mesh
        container.write(
            path,
            mode="overwrite",
            options=mf.VtkhdfWriteOptions(
                groups={
                    "top": mf.VtkhdfCellMask(),
                    "mixed": mf.VtkhdfCellMask(),
                },
                write_manifest=manifest,
            ),
        )
        read_options = (
            None
            if manifest
            else mf.VtkhdfReadOptions(cell_mask_fields=["group_top", "group_mixed"])
        )
        with h5py.File(path, "r") as handle:
            assert "group_top" in handle["VTKHDF/CellData"]
            assert "group_mixed" in handle["VTKHDF/CellData"]
            assert "group_top" not in handle["VTKHDF/PointData"]
            assert "group_mixed" not in handle["VTKHDF/PointData"]
            assert set(handle["VTKHDF/PointData"].keys()) == {"temperature"}

        structure = mf.MeshFile.inspect(path, options=read_options)
        assert set(structure.meshes["mesh"].groups) == {"top", "mixed"}
        loaded = mf.MeshFile.read(path, options=read_options)["mesh"]
        assert set(loaded.groups) == {"top", "mixed"}
        assert sorted(loaded.groups["top"].ids()["QUAD4"]) == [1]
        assert sorted(loaded.groups["mixed"].ids()["QUAD4"]) == [0]
        assert sorted(loaded.groups["mixed"].ids()["SEG2"]) == [1]


def test_vtkhdf_point_mask_api_is_removed():
    assert not hasattr(mf, "VtkhdfPointMask")
    with pytest.raises(TypeError):
        mf.VtkhdfReadOptions(point_mask_fields=["group_wall"])


def test_vtkhdf_previous_fill_before_first_step_is_nan(tmp_path):
    h5py = pytest.importorskip("h5py")
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    mesh.fields["T_step_0_time_1"] = {"QUAD4": np.array([5.0])}
    path = str(tmp_path / "previous.vtkhdf")
    container = mf.MeshFile()
    container["mesh"] = mesh
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        container.write(
            path,
            mode="overwrite",
            options=mf.VtkhdfWriteOptions(
                timeline=mf.TimelinePolicy.explicit([(0, 0.0), (0, 1.0)]),
                missing_steps="previous",
            ),
        )
    with h5py.File(path, "r") as handle:
        values = handle["VTKHDF/CellData/T"][()]
    assert np.isnan(values[0])
    np.testing.assert_allclose(values[1], 5.0)


def test_vtkhdf_mask_read_options_merge_with_manifest_and_prefix(tmp_path):
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    mesh.fields["mask_extra"] = {"QUAD4": np.array([1.0])}
    path = str(tmp_path / "mask-option.vtkhdf")
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(path, mode="overwrite")

    options = mf.VtkhdfReadOptions(cell_mask_fields=["mask_extra"])
    structure = mf.MeshFile.inspect(path, options=options)
    assert structure.meshes["mesh"].groups == ["mask_extra"]
    assert "mask_extra" not in structure.fields
    loaded = mf.MeshFile.read(path, options=options)["mesh"]
    assert set(loaded.groups) == {"mask_extra"}
    assert list(loaded.groups["mask_extra"].ids()["QUAD4"]) == [0]
    assert "mask_extra" not in loaded.fields

    mesh2 = mf.UMesh(coords)
    mesh2.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    mesh2.groups["wall"] = {"QUAD4": [0]}
    path2 = str(tmp_path / "mask-prefix.vtkhdf")
    container2 = mf.MeshFile()
    container2["mesh"] = mesh2
    container2.write(
        path2,
        mode="overwrite",
        options=mf.VtkhdfWriteOptions(
            groups={"wall": mf.VtkhdfCellMask()}, write_manifest=False
        ),
    )
    prefix_options = mf.VtkhdfReadOptions(cell_mask_prefix="group_")
    structure2 = mf.MeshFile.inspect(path2, options=prefix_options)
    assert structure2.meshes["mesh"].groups == ["wall"]
    loaded2 = mf.MeshFile.read(path2, options=prefix_options)["mesh"]
    assert set(loaded2.groups) == {"wall"}


def test_vtkhdf_manifest_cell_mask_not_reconverted_by_read_options(tmp_path):
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    mesh.fields["mask_extra"] = {"QUAD4": np.array([1.0])}
    mesh.groups["outlet"] = {"QUAD4": [0]}
    path = str(tmp_path / "mask-manifest-options.vtkhdf")
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(
        path,
        mode="overwrite",
        options=mf.VtkhdfWriteOptions(
            groups={"outlet": mf.VtkhdfCellMask(name="mask_outlet")}
        ),
    )

    for read_options in (
        mf.VtkhdfReadOptions(cell_mask_fields=["mask_outlet", "mask_extra"]),
        mf.VtkhdfReadOptions(cell_mask_prefix="mask_"),
    ):
        structure = mf.MeshFile.inspect(path, options=read_options)
        assert set(structure.meshes["mesh"].groups) == {"outlet", "mask_extra"}
        loaded = mf.MeshFile.read(path, options=read_options)["mesh"]
        assert set(loaded.groups) == {"outlet", "mask_extra"}
        assert list(loaded.groups["outlet"].ids()["QUAD4"]) == [0]
        assert list(loaded.groups["mask_extra"].ids()["QUAD4"]) == [0]
        assert "mask_outlet" not in loaded.fields
        assert "mask_extra" not in loaded.fields


def test_vtkhdf_update_preserves_manifest_groups_with_explicit_options(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = str(tmp_path / "update-groups.vtkhdf")
    container = mf.MeshFile()
    container["mesh"] = _mesh()
    container.write(
        path,
        mode="overwrite",
        options=mf.VtkhdfWriteOptions(
            groups={
                "wall": mf.VtkhdfCellMask(name="wall_mask"),
                "hot": mf.VtkhdfCellMask(name="hot_mask"),
            }
        ),
    )

    def update(options, mutate=None):
        partial = mf.MeshFile.read(path, {"mesh": {"pressure": None}})
        if mutate is not None:
            mutate(partial["mesh"])
        partial.write(path, mode="update", options=options)

    update(
        mf.VtkhdfWriteOptions(),
        lambda mesh: mesh.fields.__setitem__(
            "pressure", {"QUAD4": np.array([7.0, 8.0])}
        ),
    )
    full = mf.MeshFile.read(path)["mesh"]
    assert set(full.groups) == {"wall", "hot"}
    assert sorted(full.groups["wall"].ids()["SEG2"]) == [0]
    assert sorted(full.groups["hot"].ids()["QUAD4"]) == [1]
    np.testing.assert_allclose(full.fields["pressure"].values()["QUAD4"], [7.0, 8.0])
    with h5py.File(path, "r") as handle:
        cell_data = handle["VTKHDF/CellData"]
        assert "wall_mask" in cell_data
        assert "hot_mask" in cell_data
        assert "group_wall" not in cell_data
        assert "group_hot" not in cell_data

    update(
        mf.VtkhdfWriteOptions(
            groups={"hot": mf.VtkhdfCellMask(name="hot_renamed")},
            default_group=mf.VtkhdfCellMask(),
        ),
        lambda mesh: mesh.groups.__setitem__("new", {"QUAD4": [0]}),
    )
    full = mf.MeshFile.read(path)["mesh"]
    assert set(full.groups) == {"wall", "hot", "new"}
    assert list(full.groups["wall"].ids()["SEG2"]) == [0]
    assert list(full.groups["hot"].ids()["QUAD4"]) == [1]
    assert list(full.groups["new"].ids()["QUAD4"]) == [0]
    with h5py.File(path, "r") as handle:
        cell_data = handle["VTKHDF/CellData"]
        assert "wall_mask" in cell_data
        assert "hot_renamed" in cell_data
        assert "hot_mask" not in cell_data
        assert "group_new" in cell_data

    update(mf.VtkhdfWriteOptions(groups={"wall": "skip"}))
    full = mf.MeshFile.read(path)["mesh"]
    assert set(full.groups) == {"hot", "new"}
    with h5py.File(path, "r") as handle:
        cell_data = handle["VTKHDF/CellData"]
        assert "wall_mask" not in cell_data
        assert "group_wall" not in cell_data
        assert "hot_renamed" in cell_data
        assert "group_new" in cell_data


def test_vtkhdf_temporal_offsets_are_validated(tmp_path):
    h5py = pytest.importorskip("h5py")
    import shutil

    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    for t, value in [(0.0, 1.0), (1.0, 2.0)]:
        mesh.time_series["T"].add({"QUAD4": np.array([value])}, time=t)
    mesh.node_fields["N_step_0_time_0"] = np.full(4, 10.0)
    mesh.node_fields["N_step_1_time_1"] = np.full(4, 20.0)
    base_path = str(tmp_path / "offsets-base.vtkhdf")
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(base_path, mode="overwrite")

    cases = [
        (
            "cell-truncated",
            "VTKHDF/Steps/CellDataOffsets/T",
            "T",
            [0],
            "CellDataOffsets/T",
        ),
        (
            "point-truncated",
            "VTKHDF/Steps/PointDataOffsets/N",
            "N",
            [0],
            "PointDataOffsets/N",
        ),
        (
            "cell-out-of-range",
            "VTKHDF/Steps/CellDataOffsets/T",
            "T",
            [0, 99],
            "exceeds dataset",
        ),
        (
            "point-out-of-range",
            "VTKHDF/Steps/PointDataOffsets/N",
            "N",
            [0, 99],
            "exceeds dataset",
        ),
        (
            "cell-decreasing",
            "VTKHDF/Steps/CellDataOffsets/T",
            "T",
            [1, 0],
            "decreasing",
        ),
        (
            "point-negative",
            "VTKHDF/Steps/PointDataOffsets/N",
            "N",
            [0, -4],
            "negative",
        ),
    ]
    for name, dataset_path, field, values, match in cases:
        path = str(tmp_path / f"{name}.vtkhdf")
        shutil.copyfile(base_path, path)
        with h5py.File(path, "r+") as handle:
            del handle[dataset_path]
            handle.create_dataset(dataset_path, data=np.asarray(values, dtype=np.int64))
        with pytest.raises(ValueError, match=match):
            mf.MeshFile.inspect(path)
        with pytest.raises(ValueError, match=match):
            mf.MeshFile.read(path, {"mesh": {field: 1}})


def test_cgns_scalar_arrays_for_vector_and_tensor_fields(tmp_path):
    h5py = pytest.importorskip("h5py")
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    mesh.fields["velocity"] = {"QUAD4": np.array([[1.0, 2.0, 3.0]])}
    mesh.fields["tensor"] = {"QUAD4": np.array([[[1.0, 2.0], [3.0, 4.0]]])}
    for t, value in [(0.0, [1.0, 2.0, 3.0]), (0.5, [4.0, 5.0, 6.0])]:
        mesh.time_series["vel"].add({"QUAD4": np.array([value], dtype=float)}, time=t)
    path = str(tmp_path / "components.cgns")
    container = mf.MeshFile()
    container["mesh"] = mesh
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        container.write(path, mode="overwrite")

    with h5py.File(path, "r") as handle:
        zone = handle["mesh/mesh"]
        for solution_name in zone:
            solution = zone[solution_name]
            if solution.attrs.get("label") != np.bytes_(b"FlowSolution_t"):
                continue
            for child_name in solution:
                child = solution[child_name]
                if child.attrs.get("label") == np.bytes_(b"DataArray_t"):
                    assert child[" data"].ndim == 1

    loaded = mf.MeshFile.read(path)["mesh"]
    np.testing.assert_allclose(
        np.asarray(loaded.fields["velocity"].values()["QUAD4"]),
        [[1.0, 2.0, 3.0]],
    )
    np.testing.assert_allclose(
        np.asarray(loaded.fields["tensor"].values()["QUAD4"]),
        [[[1.0, 2.0], [3.0, 4.0]]],
    )
    assert loaded.time_series["vel"].times() == [0.0, 0.5]
    np.testing.assert_allclose(
        np.asarray(loaded.time_series["vel"].at_time(0.5).values()["QUAD4"]),
        [[4.0, 5.0, 6.0]],
    )


def test_cgns_lower_dim_fields_use_cellcenter_pointlist(tmp_path):
    h5py = pytest.importorskip("h5py")
    coords = np.array(
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [2.0, 0.0], [2.0, 1.0]]
    )
    mesh = mf.UMesh(coords)
    mesh.add_regular_block(
        "QUAD4", np.array([[0, 1, 2, 3], [1, 4, 5, 2]], dtype=np.uintp)
    )
    mesh.add_regular_block("SEG2", np.array([[0, 1], [1, 4]], dtype=np.uintp))
    mesh.fields["flux"] = {"SEG2": np.array([3.0, 4.0])}
    path = str(tmp_path / "lower-dim.cgns")
    container = mf.MeshFile()
    container["mesh"] = mesh
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        container.write(path, mode="overwrite")
    with h5py.File(path, "r") as handle:
        solutions = [
            handle["mesh/mesh"][name]
            for name in handle["mesh/mesh"]
            if handle["mesh/mesh"][name].attrs.get("label")
            == np.bytes_(b"FlowSolution_t")
            and "flux" in handle["mesh/mesh"][name]
        ]
        assert len(solutions) == 1
        solution = solutions[0]
        assert bytes(solution["GridLocation/ data"][()]).strip() == b"CellCenter"
        assert solution["PointList"].attrs["label"] == np.bytes_(b"IndexArray_t")
        assert list(solution["PointList/ data"][()].ravel()) == [1, 2]
    loaded = mf.MeshFile.read(path)["mesh"]
    np.testing.assert_allclose(
        np.asarray(loaded.fields["flux"].values()["SEG2"]), [3.0, 4.0]
    )


def _canonical_phed_faces(data, offsets):
    cells = []
    previous = 0
    for end in offsets:
        cell = data[previous:end]
        previous = end
        faces = []
        for face in np.split(cell, np.flatnonzero(cell == np.iinfo(np.uintp).max)):
            face = [int(node) for node in face if node != np.iinfo(np.uintp).max]
            if not face:
                continue
            start = face.index(min(face))
            # Keep the orientation but normalize the cyclic starting vertex.
            faces.append(tuple(face[start:] + face[:start]))
        cells.append(sorted(faces))
    return cells


def test_standard_polyhedron_roundtrip(tmp_path):
    mesh = mf.build_cmesh(
        np.linspace(0.0, 1.0, 3), np.linspace(0.0, 1.0, 3), [0.0, 1.0]
    ).polyze()
    original_data, original_offsets = mesh.blocks()["PHED"]
    expected = _canonical_phed_faces(original_data, original_offsets)
    for ext in ("cgns", "vtkhdf"):
        path = str(tmp_path / f"poly.{ext}")
        container = mf.MeshFile()
        container["mesh"] = mesh
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            container.write(path, mode="overwrite")
        structure = mf.MeshFile.inspect(path)
        assert structure.meshes["mesh"].num_cells == mesh.num_elements()
        assert structure.meshes["mesh"].element_types == {"PHED": mesh.num_elements()}
        loaded = mf.MeshFile.read(path)["mesh"]
        assert loaded.block_types() == ["PHED"]
        assert loaded.num_elements() == mesh.num_elements()
        data, offsets = loaded.blocks()["PHED"]
        np.testing.assert_array_equal(offsets, original_offsets)
        assert _canonical_phed_faces(data, offsets) == expected


def test_vtkhdf_composite_temporal_timelines_aligned(tmp_path):
    h5py = pytest.importorskip("h5py")
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])

    def make(field, times):
        mesh = mf.UMesh(coords)
        mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
        for time in times:
            mesh.time_series[field].add({"QUAD4": np.array([time])}, time=time)
        return mesh

    container = mf.MeshFile()
    container["a"] = make("TA", [0.0, 1.0])
    container["b"] = make("TB", [0.0, 2.0])
    path = str(tmp_path / "composite-temporal.vtkhdf")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        container.write(path, mode="overwrite")

    with h5py.File(path, "r") as handle:
        vtk = handle["VTKHDF"]
        assert bytes(vtk.attrs["Type"]) == b"MultiBlockDataSet"
        values_a = vtk["a/Steps/Values"][()]
        values_b = vtk["b/Steps/Values"][()]
        np.testing.assert_allclose(values_a, [0.0, 1.0, 2.0])
        np.testing.assert_allclose(values_b, values_a)

    loaded = mf.MeshFile.read(path)
    assert loaded["a"].time_series["TA"].times() == [0.0, 1.0]
    assert loaded["b"].time_series["TB"].times() == [0.0, 2.0]


def test_vtkhdf_flattens_tensor_arrays_and_restores_shape(tmp_path):
    h5py = pytest.importorskip("h5py")
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    mesh.fields["tensor"] = {"QUAD4": np.array([[[1.0, 2.0], [3.0, 4.0]]])}
    path = str(tmp_path / "tensor.vtkhdf")
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(path, mode="overwrite")
    with h5py.File(path, "r") as handle:
        assert handle["VTKHDF/CellData/tensor"].shape == (1, 4)
    loaded = mf.MeshFile.read(path)["mesh"]
    assert np.asarray(loaded.fields["tensor"].values()["QUAD4"]).shape == (1, 2, 2)
    np.testing.assert_allclose(
        np.asarray(loaded.fields["tensor"].values()["QUAD4"]),
        [[[1.0, 2.0], [3.0, 4.0]]],
    )


@pytest.mark.parametrize("ext", ["cgns", "vtkhdf"])
def test_standard_roundtrip_sparse_steps_and_substeps(tmp_path, ext):
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    mesh.fields["T_step_10_time_0_substep_1"] = {"QUAD4": np.array([1.0])}
    mesh.fields["T_step_10_time_1_substep_2"] = {"QUAD4": np.array([2.0])}

    path = str(tmp_path / f"substeps.{ext}")
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(path, mode="overwrite")

    structure = mf.MeshFile.inspect(path)
    assert [(s.time, s.substep) for s in structure.fields["T"].steps] == [
        (0.0, 1),
        (1.0, 2),
    ]

    loaded = mf.MeshFile.read(path)["mesh"]
    assert loaded.time_series["T"].steps() == [10, 10]
    assert loaded.time_series["T"].substeps() == [1, 2]
    assert loaded.time_series["T"].times() == [0.0, 1.0]
    assert set(loaded.fields) == {
        "T_step_10_time_0_substep_1",
        "T_step_10_time_1_substep_2",
    }
    np.testing.assert_array_equal(
        loaded.fields["T_step_10_time_1_substep_2"].values()["QUAD4"], [2.0]
    )


@pytest.mark.parametrize("ext", ["cgns", "vtkhdf"])
def test_standard_sparse_steps_are_chronological(tmp_path, ext):
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    mesh.fields["T_step_10_time_0"] = {"QUAD4": np.array([10.0])}
    mesh.fields["T_step_7_time_0.5"] = {"QUAD4": np.array([7.0])}
    mesh.fields["T_step_4_time_1"] = {"QUAD4": np.array([4.0])}

    path = str(tmp_path / f"chrono.{ext}")
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(path, mode="overwrite")

    structure = mf.MeshFile.inspect(path)
    assert [(s.index, s.time) for s in structure.fields["T"].steps] == [
        (0, 0.0),
        (1, 0.5),
        (2, 1.0),
    ]

    loaded = mf.MeshFile.read(path)["mesh"].time_series["T"]
    assert loaded.steps() == [10, 7, 4]
    assert loaded.times() == [0.0, 0.5, 1.0]
    np.testing.assert_allclose(
        [ref.values()["QUAD4"][0] for ref in loaded], [10.0, 7.0, 4.0]
    )

    for selection, expected_step, expected_time, expected_value in [
        (0, 10, 0.0, 10.0),
        (1, 7, 0.5, 7.0),
        (-1, 4, 1.0, 4.0),
    ]:
        partial = mf.MeshFile.read(path, {"mesh": {"T": selection}})["mesh"]
        series = partial.time_series["T"]
        assert series.steps() == [expected_step]
        assert series.times() == [expected_time]
        np.testing.assert_allclose(series[0].values()["QUAD4"][0], expected_value)


@pytest.mark.parametrize("ext", ["cgns", "vtkhdf"])
def test_standard_without_manifest_uses_dense_chronological_labels(tmp_path, ext):
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    mesh.fields["T_step_10_time_0"] = {"QUAD4": np.array([10.0])}
    mesh.fields["T_step_4_time_1"] = {"QUAD4": np.array([4.0])}

    if ext == "cgns":
        options = mf.CgnsWriteOptions(write_manifest=False)
    else:
        options = mf.VtkhdfWriteOptions(write_manifest=False)
    path = str(tmp_path / f"standard.{ext}")
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(path, mode="overwrite", options=options)

    if ext == "cgns":
        h5py = pytest.importorskip("h5py")
        with h5py.File(path, "r") as handle:
            iterations = handle["mesh"]["BaseIterativeData"]["IterationValues"][
                " data"
            ][()]
        np.testing.assert_array_equal(iterations, [0, 1])

    loaded = mf.MeshFile.read(path)["mesh"].time_series["T"]
    assert loaded.steps() == [0, 1]
    assert loaded.times() == [0.0, 1.0]
    assert loaded.substeps() == [None, None]
    np.testing.assert_allclose(
        [ref.values()["QUAD4"][0] for ref in loaded], [10.0, 4.0]
    )


@pytest.mark.parametrize("ext", ["cgns", "vtkhdf"])
def test_explicit_timeline_accepts_substeps(tmp_path, ext):
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    mesh.fields["T_step_10_time_0_substep_1"] = {"QUAD4": np.array([1.0])}
    mesh.fields["T_step_10_time_0_substep_2"] = {"QUAD4": np.array([2.0])}

    options_cls = mf.CgnsWriteOptions if ext == "cgns" else mf.VtkhdfWriteOptions
    path = str(tmp_path / f"explicit-substeps.{ext}")
    options = options_cls(
        timeline=mf.TimelinePolicy.explicit([(10, 0.0, 1), (10, 0.0, 2)])
    )
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(path, mode="overwrite", options=options)

    structure = mf.MeshFile.inspect(path)
    assert [(s.index, s.time, s.substep) for s in structure.fields["T"].steps] == [
        (0, 0.0, 1),
        (1, 0.0, 2),
    ]
    loaded = mf.MeshFile.read(path)["mesh"].time_series["T"]
    assert loaded.steps() == [10, 10]
    assert loaded.times() == [0.0, 0.0]
    assert loaded.substeps() == [1, 2]
    np.testing.assert_allclose([ref.values()["QUAD4"][0] for ref in loaded], [1.0, 2.0])

    single_path = str(tmp_path / f"explicit-single-substep.{ext}")
    single_options = options_cls(timeline=mf.TimelinePolicy.explicit([(10, 0.0, 2)]))
    with pytest.warns(UserWarning, match="outside the explicit timeline"):
        container.write(single_path, mode="overwrite", options=single_options)
    single = mf.MeshFile.read(single_path)["mesh"].time_series["T"]
    assert single.steps() == [10]
    assert single.substeps() == [2]
    assert single.times() == [0.0]
    np.testing.assert_allclose(single[0].values()["QUAD4"], [2.0])


def test_vtkhdf_read_skips_unsupported_element_codes(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = str(tmp_path / "unsupported.vtkhdf")
    with h5py.File(path, "w") as handle:
        vtk = handle.create_group("VTKHDF")
        vtk.attrs.create("Type", np.bytes_("UnstructuredGrid"))
        vtk.attrs.create("Version", np.array([2, 5], dtype=np.int64))
        vtk.create_dataset(
            "Points",
            data=np.array(
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
            ),
        )
        vtk.create_dataset("Types", data=np.array([5, 13], dtype=np.uint8))
        vtk.create_dataset("Offsets", data=np.array([0, 3, 7], dtype=np.int64))
        vtk.create_dataset(
            "Connectivity", data=np.array([0, 1, 2, 0, 1, 2, 3], dtype=np.int64)
        )

    structure = mf.MeshFile.inspect(path)
    assert structure.meshes["mesh"].element_types == {"TRI3": 1}
    assert structure.meshes["mesh"].unsupported_element_types == ["VTK_13"]

    loaded = mf.MeshFile.read(path)["mesh"]
    assert loaded.block_types() == ["TRI3"]
    assert loaded.num_elements() == 1


def test_vtkhdf_inspect_num_cells_falls_back_to_types(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = str(tmp_path / "no-count.vtkhdf")
    with h5py.File(path, "w") as handle:
        vtk = handle.create_group("VTKHDF")
        vtk.attrs.create("Type", np.bytes_("UnstructuredGrid"))
        vtk.attrs.create("Version", np.array([2, 5], dtype=np.int64))
        vtk.create_dataset(
            "Points",
            data=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        )
        vtk.create_dataset("Types", data=np.array([5], dtype=np.uint8))
        vtk.create_dataset("Offsets", data=np.array([0, 3], dtype=np.int64))
        vtk.create_dataset("Connectivity", data=np.array([0, 1, 2], dtype=np.int64))

    structure = mf.MeshFile.inspect(path)
    assert structure.meshes["mesh"].num_cells == 1
    assert mf.MeshFile.read(path)["mesh"].num_elements() == 1


def test_vtkhdf_cell_mask_and_point_field_names_are_independent(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = str(tmp_path / "mask-names.vtkhdf")
    with h5py.File(path, "w") as handle:
        vtk = handle.create_group("VTKHDF")
        vtk.attrs.create("Type", np.bytes_("UnstructuredGrid"))
        vtk.attrs.create("Version", np.array([2, 5], dtype=np.int64))
        vtk.create_dataset(
            "Points",
            data=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        )
        vtk.create_dataset("Types", data=np.array([5], dtype=np.uint8))
        vtk.create_dataset("Offsets", data=np.array([0, 3], dtype=np.int64))
        vtk.create_dataset("Connectivity", data=np.array([0, 1, 2], dtype=np.int64))
        cell_data = vtk.create_group("CellData")
        cell_data.create_dataset("group_wall", data=np.array([1.0]))
        point_data = vtk.create_group("PointData")
        point_data.create_dataset("group_wall", data=np.array([1.0, 2.0, 3.0]))

    options = mf.VtkhdfReadOptions(cell_mask_fields=["group_wall"])
    structure = mf.MeshFile.inspect(path, options=options)
    assert "group_wall" in structure.fields
    assert structure.fields["group_wall"].support == "nodes"
    assert structure.meshes["mesh"].groups == ["wall"]

    loaded = mf.MeshFile.read(path, options=options)["mesh"]
    assert "group_wall" not in loaded.fields
    assert "group_wall" in loaded.node_fields
    np.testing.assert_allclose(
        np.asarray(loaded.node_fields["group_wall"].numpy()).ravel(), [1.0, 2.0, 3.0]
    )
    assert set(loaded.groups) == {"wall"}


def test_cgns_reader_finds_iterative_and_bc_nodes_by_label(tmp_path):
    h5py = pytest.importorskip("h5py")
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    mesh.time_series["T"].add({"QUAD4": np.array([1.0])}, time=0.0)
    mesh.time_series["T"].add({"QUAD4": np.array([2.0])}, time=1.0)
    path = str(tmp_path / "relabeled-iterative.cgns")
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(path, mode="overwrite")
    with h5py.File(path, "r+") as handle:
        handle["mesh"]["mesh"].move("ZoneIterativeData", "TimeData")
    loaded = mf.MeshFile.read(path)["mesh"]
    assert loaded.time_series["T"].times() == [0.0, 1.0]
    assert loaded.time_series["T"].steps() == [0, 1]

    bc_mesh = mf.UMesh(coords)
    bc_mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    bc_mesh.groups["wall"] = {"QUAD4": [0]}
    bc_path = str(tmp_path / "relabeled-bc.cgns")
    bc_container = mf.MeshFile()
    bc_container["mesh"] = bc_mesh
    bc_container.write(
        bc_path,
        mode="overwrite",
        options=mf.CgnsWriteOptions(
            groups={"wall": mf.CgnsBoundaryCondition("BCWall", location="face")},
            write_manifest=False,
        ),
    )
    with h5py.File(bc_path, "r+") as handle:
        handle["mesh"]["mesh"].move("ZoneBC", "Patches")
    loaded_bc = mf.MeshFile.read(
        bc_path, options=mf.CgnsReadOptions(bc_to_groups=True)
    )["mesh"]
    assert set(loaded_bc.groups) == {"wall"}
    assert list(loaded_bc.groups["wall"].ids()["QUAD4"]) == [0]


def test_cgns_vertex_bc_standard_read_preserves_top_dim_group(tmp_path):
    coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ]
    )
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("HEX8", np.array([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.uintp))
    mesh.groups["wall"] = {"HEX8": [0]}
    path = str(tmp_path / "vertex-topdim.cgns")
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(
        path,
        mode="overwrite",
        options=mf.CgnsWriteOptions(
            groups={"wall": mf.CgnsBoundaryCondition("BCWall", location="vertex")},
            write_manifest=False,
        ),
    )
    loaded = mf.MeshFile.read(path, options=mf.CgnsReadOptions(bc_to_groups=True))[
        "mesh"
    ]
    assert set(loaded.groups) == {"wall"}
    assert list(loaded.groups["wall"].ids()["HEX8"]) == [0]


def test_cgns_writer_avoids_internal_name_collisions(tmp_path):
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    mesh.fields["GridLocation"] = {"QUAD4": np.array([1.0])}
    mesh.fields["PointList"] = {"QUAD4": np.array([2.0])}
    mesh.groups["QUAD4"] = {"QUAD4": [0]}
    long_name = "family_group_name_25_char"
    mesh.groups[long_name] = {"QUAD4": [0]}

    path = str(tmp_path / "collisions.cgns")
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(
        path,
        mode="overwrite",
        options=mf.CgnsWriteOptions(
            groups={
                "QUAD4": mf.CgnsSubRegion(),
                long_name: mf.CgnsFamily(bc_type="BCWall"),
            }
        ),
    )

    loaded = mf.MeshFile.read(path)["mesh"]
    np.testing.assert_allclose(loaded.fields["GridLocation"].values()["QUAD4"], [1.0])
    np.testing.assert_allclose(loaded.fields["PointList"].values()["QUAD4"], [2.0])
    assert set(loaded.groups) == {"QUAD4", long_name}
    assert list(loaded.groups["QUAD4"].ids()["QUAD4"]) == [0]
    assert list(loaded.groups[long_name].ids()["QUAD4"]) == [0]


def test_cgns_low_dimension_roundtrip(tmp_path):
    cases = [
        (
            np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]),
            "SEG2",
            np.array([[0, 1], [1, 2]], dtype=np.uintp),
        ),
        (
            np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
            "SEG2",
            np.array([[0, 1], [1, 2]], dtype=np.uintp),
        ),
        (
            np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]),
            "VERTEX",
            np.array([[0], [1], [2]], dtype=np.uintp),
        ),
    ]
    for index, (coords, etype, conn) in enumerate(cases):
        mesh = mf.UMesh(coords)
        mesh.add_regular_block(etype, conn)
        path = str(tmp_path / f"low-dim-{index}.cgns")
        container = mf.MeshFile()
        container["mesh"] = mesh
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            container.write(path, mode="overwrite")
        structure = mf.MeshFile.inspect(path)
        assert structure.meshes["mesh"].num_cells == len(conn)
        loaded = mf.MeshFile.read(path)["mesh"]
        assert loaded.coords().shape == coords.shape
        assert loaded.block_types() == [etype]
        assert loaded.num_elements() == len(conn)


def test_cgns_connectivity_node_ids_are_bounds_checked(tmp_path):
    h5py = pytest.importorskip("h5py")
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    mesh.node_fields["T"] = np.arange(4.0)
    path = str(tmp_path / "bad-node-id.cgns")
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(path, mode="overwrite")
    with h5py.File(path, "r+") as handle:
        zone = handle["mesh"]["mesh"]
        for name in zone:
            node = zone[name]
            if isinstance(node, h5py.Group) and node.attrs.get("label") == np.bytes_(
                b"Elements_t"
            ):
                node["ElementConnectivity"][" data"][...] = [1, 2, 3, 5]
                break
        else:
            raise AssertionError("Elements_t group not found")
    with pytest.raises(ValueError, match="out of bounds for 4 vertices"):
        mf.MeshFile.read(path)


def test_cgns_duplicate_zone_names_are_rejected(tmp_path):
    h5py = pytest.importorskip("h5py")
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    path = str(tmp_path / "duplicate-zone.cgns")
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(path, mode="overwrite")
    with h5py.File(path, "r+") as handle:
        handle.copy("mesh", "base2")
    with pytest.raises(ValueError, match="multiple zones"):
        mf.MeshFile.inspect(path)
    with pytest.raises(ValueError, match="multiple zones"):
        mf.MeshFile.read(path)


def test_cgns_update_explicit_empty_options_preserves_manifest_groups(tmp_path):
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    mesh.fields["pressure"] = {"QUAD4": np.array([1.0])}
    mesh.groups["wall"] = {"QUAD4": [0]}
    path = str(tmp_path / "update-explicit-options.cgns")
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(
        path,
        mode="overwrite",
        options=mf.CgnsWriteOptions(
            groups={"wall": mf.CgnsBoundaryCondition("BCWall", location="face")}
        ),
    )
    partial = mf.MeshFile.read(path, {"mesh": {"pressure": None}})
    partial["mesh"].fields["pressure"] = {"QUAD4": np.array([9.0])}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        partial.write(path, mode="update", options=mf.CgnsWriteOptions())
    assert not any("skipped" in str(w.message) for w in caught)
    loaded = mf.MeshFile.read(path)["mesh"]
    assert set(loaded.groups) == {"wall"}
    np.testing.assert_allclose(loaded.fields["pressure"].values()["QUAD4"], [9.0])


def test_cgns_manifestless_phed_vertex_group_roundtrip(tmp_path):
    mesh = mf.build_cmesh(
        np.linspace(0.0, 1.0, 3), np.linspace(0.0, 1.0, 3), [0.0, 1.0]
    ).polyze()
    mesh.groups["g"] = {"PHED": [0]}
    path = str(tmp_path / "phed-vertex.cgns")
    container = mf.MeshFile()
    container["mesh"] = mesh
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        container.write(
            path,
            mode="overwrite",
            options=mf.CgnsWriteOptions(
                groups={"g": mf.CgnsBoundaryCondition("BCWall", location="vertex")},
                write_manifest=False,
            ),
        )
    loaded = mf.MeshFile.read(path, options=mf.CgnsReadOptions(bc_to_groups=True))[
        "mesh"
    ]
    assert set(loaded.groups) == {"g"}
    assert "PHED" in loaded.groups["g"].ids()
    assert "PGON" not in loaded.groups["g"].ids()
    assert list(loaded.groups["g"].ids()["PHED"]) == [0]


def test_vtkhdf_update_preserves_groups_when_incoming_omits_them(tmp_path):
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    mesh.fields["pressure"] = {"QUAD4": np.array([1.0])}
    mesh.groups["wall"] = {"QUAD4": [0]}
    path = str(tmp_path / "update-groups-preserved.vtkhdf")
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(
        path,
        mode="overwrite",
        options=mf.VtkhdfWriteOptions(groups={"wall": mf.VtkhdfCellMask()}),
    )
    replacement_mesh = mf.UMesh(coords)
    replacement_mesh.add_regular_block(
        "QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp)
    )
    replacement_mesh.fields["pressure"] = {"QUAD4": np.array([9.0])}
    replacement = mf.MeshFile()
    replacement["mesh"] = replacement_mesh
    replacement.write(path, mode="update")
    loaded = mf.MeshFile.read(path)["mesh"]
    assert set(loaded.groups) == {"wall"}
    assert list(loaded.groups["wall"].ids()["QUAD4"]) == [0]
    np.testing.assert_allclose(loaded.fields["pressure"].values()["QUAD4"], [9.0])


def test_vtkhdf_negative_geometry_offsets_and_missing_step_values(tmp_path):
    h5py = pytest.importorskip("h5py")
    negative = str(tmp_path / "negative-offsets.vtkhdf")
    with h5py.File(negative, "w") as handle:
        vtk = handle.create_group("VTKHDF")
        vtk.attrs.create("Type", np.bytes_("UnstructuredGrid"))
        vtk.attrs.create("Version", np.array([2, 5], dtype=np.int64))
        vtk.create_dataset(
            "Points",
            data=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        )
        vtk.create_dataset("Types", data=np.array([5], dtype=np.uint8))
        vtk.create_dataset("Offsets", data=np.array([-1, 3], dtype=np.int64))
        vtk.create_dataset("Connectivity", data=np.array([0, 1, 2], dtype=np.int64))
    with pytest.raises(ValueError, match="negative"):
        mf.MeshFile.read(negative)

    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    mesh.fields["pressure"] = {"QUAD4": np.array([1.0])}
    malformed = str(tmp_path / "missing-values.vtkhdf")
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(malformed, mode="overwrite")
    with h5py.File(malformed, "r+") as handle:
        vtk = handle["VTKHDF"]
        steps = vtk.create_group("Steps")
        steps.attrs.create("NSteps", np.int64(1))
        offsets = steps.create_group("CellDataOffsets")
        offsets.create_dataset("pressure", data=np.array([0], dtype=np.int64))
    with pytest.raises(ValueError, match="Steps/Values"):
        mf.MeshFile.inspect(malformed)
    with pytest.raises(ValueError, match="Steps/Values"):
        mf.MeshFile.read(malformed)


def test_vtkhdf_inspect_reports_2d_points_space_dimension(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = str(tmp_path / "2d.vtkhdf")
    with h5py.File(path, "w") as handle:
        vtk = handle.create_group("VTKHDF")
        vtk.attrs.create("Type", np.bytes_("UnstructuredGrid"))
        vtk.attrs.create("Version", np.array([2, 5], dtype=np.int64))
        vtk.create_dataset(
            "Points", data=np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        )
        vtk.create_dataset("Types", data=np.array([5], dtype=np.uint8))
        vtk.create_dataset("Offsets", data=np.array([0, 3], dtype=np.int64))
        vtk.create_dataset("Connectivity", data=np.array([0, 1, 2], dtype=np.int64))
    structure = mf.MeshFile.inspect(path)
    assert structure.meshes["mesh"].space_dimension == 2
    loaded = mf.MeshFile.read(path)["mesh"]
    assert loaded.coords().shape == (3, 2)


def test_node_and_vertex_cell_field_names_cannot_collide(tmp_path):
    coords = np.array([[0.0, 0.0], [1.0, 0.0]])
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("VERTEX", np.array([[0], [1]], dtype=np.uintp))
    mesh.fields["p"] = {"VERTEX": np.array([1.0, 2.0])}
    mesh.node_fields["p"] = np.array([3.0, 4.0])
    for ext in ("med", "cgns", "vtkhdf"):
        path = str(tmp_path / f"collision.{ext}")
        container = mf.MeshFile()
        container["mesh"] = mesh
        with pytest.raises(ValueError, match="one support per field"):
            container.write(path, mode="overwrite")


def test_cgns_update_preserves_standard_groups_without_manifest(tmp_path):
    h5py = pytest.importorskip("h5py")
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    mesh.fields["pressure"] = {"QUAD4": np.array([1.0])}
    mesh.groups["wall"] = {"QUAD4": [0]}
    mesh.groups["hot"] = {"QUAD4": [0]}
    mesh.groups["fam"] = {"QUAD4": [0]}
    path = str(tmp_path / "standard-update.cgns")
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(
        path,
        mode="overwrite",
        options=mf.CgnsWriteOptions(
            groups={
                "wall": mf.CgnsBoundaryCondition("BCWall", location="face"),
                "hot": mf.CgnsSubRegion(),
                "fam": mf.CgnsFamily(bc_type="BCWall"),
            },
            write_manifest=False,
        ),
    )

    partial = mf.MeshFile.read(path, {"mesh": {"pressure": None}})
    partial["mesh"].fields["pressure"] = {"QUAD4": np.array([9.0])}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        partial.write(path, mode="update")
    assert not any("skipped" in str(w.message) for w in caught)

    read_options = mf.CgnsReadOptions(
        bc_to_groups=True, subregions_to_groups=True, families_to_groups=True
    )
    loaded = mf.MeshFile.read(path, options=read_options)["mesh"]
    np.testing.assert_allclose(loaded.fields["pressure"].values()["QUAD4"], [9.0])
    assert set(loaded.groups) == {"wall", "hot", "fam", "FamilyRegion_fam_0"}
    for group in ("wall", "hot", "fam", "FamilyRegion_fam_0"):
        assert list(loaded.groups[group].ids()["QUAD4"]) == [0]
    with h5py.File(path, "r") as handle:
        base = handle["mesh"]
        assert any(
            base[name].attrs.get("label") == np.bytes_(b"Family_t")
            for name in base
            if isinstance(base[name], h5py.Group)
        )
        zone = base["mesh"]
        assert any(
            zone[name].attrs.get("label") == np.bytes_(b"ZoneBC_t")
            for name in zone
            if isinstance(zone[name], h5py.Group)
        )
        family_bc = bytes(
            int(v) for v in base["fam"]["FamilyBC"][" data"][()] if v != 0
        )
        assert family_bc == b"BCWall"


def test_cgns_multiple_polyhedron_face_sections(tmp_path):
    h5py = pytest.importorskip("h5py")
    mesh = mf.build_cmesh(
        np.linspace(0.0, 1.0, 3), np.linspace(0.0, 1.0, 3), [0.0, 1.0]
    ).polyze()
    path = str(tmp_path / "multiple-face-sections.cgns")
    container = mf.MeshFile()
    container["mesh"] = mesh
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        container.write(path, mode="overwrite")

    with h5py.File(path, "r+") as handle:
        zone = handle["mesh"]["mesh"]
        handle.copy(zone["NGON_Faces"], zone, name="NGON_Faces_Extra")
        extra = zone["NGON_Faces_Extra"]
        start, end = zone["NGON_Faces"]["ElementRange"][" data"][()]
        extra["ElementRange"][" data"][:] = [end + 1, end + 1 + (end - start)]

    loaded = mf.MeshFile.read(path)["mesh"]
    assert loaded.block_types() == ["PHED"]
    assert loaded.num_elements() == mesh.num_elements()


def test_malformed_cgns_and_vtkhdf_report_errors(tmp_path):
    h5py = pytest.importorskip("h5py")
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    cgns_path = str(tmp_path / "bad-coords.cgns")
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(cgns_path, mode="overwrite")
    with h5py.File(cgns_path, "r+") as handle:
        del handle["mesh"]["mesh"]["GridCoordinates"]["CoordinateY"][" data"]
        handle["mesh"]["mesh"]["GridCoordinates"]["CoordinateY"].create_dataset(
            " data", data=np.array([0.0, 0.0, 1.0])
        )
    with pytest.raises(ValueError, match="coordinate array"):
        mf.MeshFile.read(cgns_path)

    vtkhdf_path = str(tmp_path / "bad-offsets.vtkhdf")
    with h5py.File(vtkhdf_path, "w") as handle:
        vtk = handle.create_group("VTKHDF")
        vtk.attrs.create("Type", np.bytes_("UnstructuredGrid"))
        vtk.attrs.create("Version", np.array([2, 5], dtype=np.int64))
        vtk.create_dataset(
            "Points",
            data=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        )
        vtk.create_dataset("Types", data=np.array([5], dtype=np.uint8))
        vtk.create_dataset("Offsets", data=np.array([0], dtype=np.int64))
        vtk.create_dataset("Connectivity", data=np.array([0, 1, 2], dtype=np.int64))
    with pytest.raises(ValueError, match="Offsets"):
        mf.MeshFile.read(vtkhdf_path)


def test_cgns_write_options_no_longer_expose_missing_steps():
    with pytest.raises(TypeError):
        mf.CgnsWriteOptions(missing_steps="nan")


def test_nonfinite_timeline_and_missing_step_constants_are_rejected():
    for options_cls in (mf.CgnsWriteOptions, mf.VtkhdfWriteOptions):
        with pytest.raises(ValueError, match="finite"):
            options_cls(timeline=mf.TimelinePolicy.explicit([(0, float("nan"))]))
        with pytest.raises(ValueError, match="finite"):
            options_cls(timeline=mf.TimelinePolicy.explicit([(0, float("inf"))]))
    with pytest.raises(ValueError, match="finite"):
        mf.VtkhdfWriteOptions(missing_steps=float("inf"))


def test_cgns_component_and_field_target_names_are_safe(tmp_path):
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    mesh.groups["g"] = {"QUAD4": [0]}
    path = str(tmp_path / "names.cgns")
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(
        path,
        mode="overwrite",
        options=mf.CgnsWriteOptions(groups={"g": mf.CgnsFieldTarget(" data")}),
    )
    loaded = mf.MeshFile.read(path)["mesh"]
    assert set(loaded.groups) == {"g"}
    assert list(loaded.groups["g"].ids()["QUAD4"]) == [0]

    long_field = "a" * 29 + "é"
    mesh.fields[long_field] = {"QUAD4": np.array([[1.0, 2.0]])}
    with pytest.raises(ValueError, match="valid CGNS node name"):
        container.write(path, mode="overwrite")


def test_cgns_standard_family_and_subregion_conversions_are_independent(tmp_path):
    coords = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [2.0, 0.0],
            [2.0, 1.0],
        ]
    )
    mesh = mf.UMesh(coords)
    mesh.add_regular_block(
        "QUAD4", np.array([[0, 1, 2, 3], [1, 4, 5, 2]], dtype=np.uintp)
    )
    mesh.add_regular_block("SEG2", np.array([[0, 1], [1, 4]], dtype=np.uintp))
    mesh.groups["wall"] = {"SEG2": [0]}
    mesh.groups["hot"] = {"QUAD4": [1]}
    mesh.groups["fam"] = {"QUAD4": [0]}
    path = str(tmp_path / "families.cgns")
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(
        path,
        mode="overwrite",
        options=mf.CgnsWriteOptions(
            groups={
                "wall": mf.CgnsBoundaryCondition(
                    "BCWall", location="face", family="fambc"
                ),
                "hot": mf.CgnsSubRegion(),
                "fam": mf.CgnsFamily(bc_type="BCWall"),
            },
            write_manifest=False,
        ),
    )

    families = mf.CgnsReadOptions(families_to_groups=True)
    loaded = mf.MeshFile.read(path, options=families)["mesh"]
    assert set(loaded.groups) == {"fambc", "fam"}
    assert list(loaded.groups["fambc"].ids()["SEG2"]) == [0]
    assert list(loaded.groups["fam"].ids()["QUAD4"]) == [0]
    inspected = mf.MeshFile.inspect(path, options=families)
    assert inspected.meshes["mesh"].groups == ["fam", "fambc"]

    subregions = mf.CgnsReadOptions(subregions_to_groups=True)
    loaded = mf.MeshFile.read(path, options=subregions)["mesh"]
    assert set(loaded.groups) == {"FamilyRegion_fam_0", "hot"}
    assert list(loaded.groups["hot"].ids()["QUAD4"]) == [1]

    all_options = mf.CgnsReadOptions(
        bc_to_groups=True, subregions_to_groups=True, families_to_groups=True
    )
    loaded = mf.MeshFile.read(path, options=all_options)["mesh"]
    assert set(loaded.groups) == {
        "wall",
        "hot",
        "FamilyRegion_fam_0",
        "fambc",
        "fam",
    }
    assert list(loaded.groups["wall"].ids()["SEG2"]) == [0]
    assert set(
        mf.MeshFile.inspect(path, options=all_options).meshes["mesh"].groups
    ) == {
        "wall",
        "hot",
        "FamilyRegion_fam_0",
        "fambc",
        "fam",
    }


def test_cgns_manifest_groups_are_not_duplicated_by_standard_options(tmp_path):
    coords = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [2.0, 0.0],
            [2.0, 1.0],
        ]
    )
    mesh = mf.UMesh(coords)
    mesh.add_regular_block(
        "QUAD4", np.array([[0, 1, 2, 3], [1, 4, 5, 2]], dtype=np.uintp)
    )
    mesh.add_regular_block("SEG2", np.array([[0, 1], [1, 4]], dtype=np.uintp))
    mesh.groups["wall"] = {"QUAD4": [0], "SEG2": [0]}
    path = str(tmp_path / "manifest-groups.cgns")
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(
        path,
        mode="overwrite",
        options=mf.CgnsWriteOptions(
            groups={
                "wall": mf.CgnsBoundaryCondition("BCWall", location="face"),
            }
        ),
    )

    options = mf.CgnsReadOptions(bc_to_groups=True)
    loaded = mf.MeshFile.read(path, options=options)["mesh"]
    assert set(loaded.groups) == {"wall"}
    assert sorted(loaded.groups["wall"].ids()["QUAD4"]) == [0]
    assert list(loaded.groups["wall"].ids()["SEG2"]) == [0]
    assert mf.MeshFile.inspect(path, options=options).meshes["mesh"].groups == ["wall"]


@pytest.mark.parametrize("manifest", [True, False])
def test_cgns_update_preserves_field_target_membership_array(tmp_path, manifest):
    h5py = pytest.importorskip("h5py")
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    mesh.groups["g"] = {"QUAD4": [0]}
    path = str(tmp_path / f"field-target-update-{manifest}.cgns")
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(
        path,
        mode="overwrite",
        options=mf.CgnsWriteOptions(
            groups={"g": mf.CgnsFieldTarget("membership")},
            write_manifest=manifest,
        ),
    )

    def membership_arrays():
        with h5py.File(path, "r") as handle:
            zone = handle["mesh"]["mesh"]
            found = []
            for name in zone:
                node = zone[name]
                if isinstance(node, h5py.Group) and node.attrs.get(
                    "label"
                ) == np.bytes_(b"ZoneSubRegion_t"):
                    found.extend(
                        child
                        for child in node
                        if isinstance(node[child], h5py.Group)
                        and node[child].attrs.get("label") == np.bytes_(b"DataArray_t")
                    )
            return found

    assert membership_arrays() == ["membership"]
    partial = mf.MeshFile.read(path, {"mesh": {}})
    partial.write(path, mode="update")
    assert membership_arrays() == ["membership"]
    read_options = mf.CgnsReadOptions(subregions_to_groups=True)
    loaded = mf.MeshFile.read(path, options=read_options)["mesh"]
    assert set(loaded.groups) == {"g"}
    assert list(loaded.groups["g"].ids()["QUAD4"]) == [0]


@pytest.mark.parametrize("ext", ["cgns", "vtkhdf"])
def test_standard_failed_overwrite_preserves_target(tmp_path, ext):
    path = tmp_path / f"atomic.{ext}"
    container = mf.MeshFile()
    container["mesh"] = _mesh()
    container.write(str(path), mode="overwrite", options=_options(ext))
    before = path.read_bytes()

    bad_mesh = mf.UMesh(np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]))
    bad_mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    if ext == "cgns":
        bad = mf.MeshFile()
        bad["a/b"] = bad_mesh
    else:
        bad_mesh.fields["a/b"] = {"QUAD4": np.array([1.0])}
        bad = mf.MeshFile()
        bad["mesh"] = bad_mesh
    with pytest.raises(ValueError):
        bad.write(str(path), mode="overwrite", options=_options(ext))
    assert path.read_bytes() == before
    assert mf.MeshFile.read(str(path))["mesh"].num_elements() == 4

    failed_create = tmp_path / f"failed-create.{ext}"
    with pytest.raises(ValueError):
        bad.write(str(failed_create), mode="create", options=_options(ext))
    assert not failed_create.exists()


@pytest.mark.parametrize("ext", ["cgns", "vtkhdf"])
def test_update_rejects_geometry_change(tmp_path, ext):
    coords = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [2.0, 0.0],
            [2.0, 1.0],
        ]
    )
    mesh = mf.UMesh(coords)
    mesh.add_regular_block(
        "QUAD4", np.array([[0, 1, 2, 3], [1, 4, 5, 2]], dtype=np.uintp)
    )
    mesh.fields["pressure"] = {"QUAD4": np.array([1.0, 2.0])}
    mesh.node_fields["temperature"] = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
    mesh.groups["wall"] = {"QUAD4": [1]}
    path = str(tmp_path / f"update-geometry.{ext}")
    options = (
        mf.CgnsWriteOptions(groups={"wall": mf.CgnsSubRegion()})
        if ext == "cgns"
        else mf.VtkhdfWriteOptions(groups={"wall": mf.VtkhdfCellMask()})
    )
    original = mf.MeshFile()
    original["mesh"] = mesh
    original.write(path, mode="overwrite", options=options)

    changed_coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    changed = mf.UMesh(changed_coords)
    changed.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    replacement = mf.MeshFile()
    replacement["mesh"] = changed
    with pytest.raises(ValueError, match="geometry"):
        replacement.write(path, mode="update")

    loaded = mf.MeshFile.read(path)["mesh"]
    np.testing.assert_allclose(loaded.fields["pressure"].values()["QUAD4"], [1.0, 2.0])
    np.testing.assert_allclose(
        np.asarray(loaded.node_fields["temperature"].numpy()).ravel(),
        [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
    )
    assert list(loaded.groups["wall"].ids()["QUAD4"]) == [1]


@pytest.mark.parametrize("ext", ["med", "cgns", "vtkhdf"])
def test_time_symbol_writes_normal_per_element_fields(tmp_path, ext):
    coords = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [2.0, 0.0],
            [2.0, 1.0],
        ]
    )
    mesh = mf.UMesh(coords)
    mesh.add_regular_block(
        "QUAD4", np.array([[0, 1, 2, 3], [1, 4, 5, 2]], dtype=np.uintp)
    )
    series = mesh.time_series["T"]
    series.init([0.0, 1.5], mf.T)
    for ref, expected in zip(series, [0.0, 1.5], strict=True):
        assert ref.values()["QUAD4"].shape == (2,)
        np.testing.assert_allclose(ref.values()["QUAD4"], [expected, expected])

    path = str(tmp_path / f"time-field.{ext}")
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(path, mode="overwrite")

    loaded = mf.MeshFile.read(path)["mesh"].time_series["T"]
    assert loaded.times() == [0.0, 1.5]
    assert loaded.substeps() == [None, None]
    for ref, expected in zip(loaded, [0.0, 1.5], strict=True):
        np.testing.assert_allclose(ref.values()["QUAD4"], [expected, expected])


def test_cgns_manifest_bc_family_group_conversion(tmp_path):
    coords = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [2.0, 0.0],
            [2.0, 1.0],
        ]
    )
    mesh = mf.UMesh(coords)
    mesh.add_regular_block(
        "QUAD4", np.array([[0, 1, 2, 3], [1, 4, 5, 2]], dtype=np.uintp)
    )
    mesh.groups["wall"] = {"QUAD4": [0]}
    mesh.groups["outlet"] = {"QUAD4": [1]}
    path = str(tmp_path / "bc-family-manifest.cgns")
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(
        path,
        mode="overwrite",
        options=mf.CgnsWriteOptions(
            groups={
                "wall": mf.CgnsBoundaryCondition(
                    "BCWall", location="face", family="fambc"
                ),
                "outlet": mf.CgnsBoundaryCondition(
                    "BCInflow", location="face", family="fambc"
                ),
            }
        ),
    )

    for read_options in (
        mf.CgnsReadOptions(families_to_groups=True),
        mf.CgnsReadOptions(bc_to_groups=True, families_to_groups=True),
    ):
        loaded = mf.MeshFile.read(path, options=read_options)["mesh"]
        assert set(loaded.groups) == {"wall", "outlet", "fambc"}
        assert sorted(loaded.groups["fambc"].ids()["QUAD4"]) == [0, 1]
        inspected = mf.MeshFile.inspect(path, options=read_options)
        assert set(inspected.meshes["mesh"].groups) == {"wall", "outlet", "fambc"}


def test_cgns_update_preserves_bc_family_group_without_manifest(tmp_path):
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    mesh.groups["wall"] = {"QUAD4": [0]}
    path = str(tmp_path / "standard-bc-family-update.cgns")
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(
        path,
        mode="overwrite",
        options=mf.CgnsWriteOptions(
            groups={
                "wall": mf.CgnsBoundaryCondition(
                    "BCWall", location="face", family="fambc"
                ),
            },
            write_manifest=False,
        ),
    )

    partial = mf.MeshFile.read(path, {"mesh": {}})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        partial.write(path, mode="update")
    assert not any("skipped" in str(w.message) for w in caught)

    read_options = mf.CgnsReadOptions(families_to_groups=True)
    loaded = mf.MeshFile.read(path, options=read_options)["mesh"]
    assert set(loaded.groups) == {"wall", "fambc"}
    assert list(loaded.groups["wall"].ids()["QUAD4"]) == [0]
    assert list(loaded.groups["fambc"].ids()["QUAD4"]) == [0]
    assert set(
        mf.MeshFile.inspect(path, options=read_options).meshes["mesh"].groups
    ) == {
        "wall",
        "fambc",
    }


def test_vtkhdf_inspect_validates_manifest_timeline_and_values(tmp_path):
    h5py = pytest.importorskip("h5py")
    import shutil

    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    for time, value in [(0.0, 1.0), (1.0, 2.0)]:
        mesh.time_series["T"].add({"QUAD4": np.array([value])}, time=time)
    base_path = str(tmp_path / "manifest-timeline-base.vtkhdf")
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(base_path, mode="overwrite")

    missing_path = str(tmp_path / "manifest-missing-values.vtkhdf")
    shutil.copyfile(base_path, missing_path)
    with h5py.File(missing_path, "r+") as handle:
        del handle["VTKHDF/Steps/Values"]
    with pytest.raises(ValueError, match="Steps/Values"):
        mf.MeshFile.inspect(missing_path)
    with pytest.raises(ValueError, match="Steps/Values"):
        mf.MeshFile.read(missing_path)

    for name, values in [
        ("mismatched-times", [0.0, 9.0]),
        ("mismatched-length", [0.0]),
    ]:
        path = str(tmp_path / f"manifest-{name}.vtkhdf")
        shutil.copyfile(base_path, path)
        with h5py.File(path, "r+") as handle:
            del handle["VTKHDF/Steps/Values"]
            handle["VTKHDF/Steps"].create_dataset(
                "Values", data=np.asarray(values, dtype=np.float64)
            )
        with pytest.raises(ValueError, match=r"manifest|timeline|Steps/Values"):
            mf.MeshFile.inspect(path)
        with pytest.raises(ValueError, match=r"manifest|timeline|Steps/Values"):
            mf.MeshFile.read(path)


def test_cgns_manifestless_phed_hides_helper_faces(tmp_path):
    h5py = pytest.importorskip("h5py")
    mesh = mf.build_cmesh(
        np.linspace(0.0, 1.0, 3), np.linspace(0.0, 1.0, 3), [0.0, 1.0]
    ).polyze()
    path = str(tmp_path / "pheed-manifestless.cgns")
    container = mf.MeshFile()
    container["mesh"] = mesh
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        container.write(
            path,
            mode="overwrite",
            options=mf.CgnsWriteOptions(write_manifest=False),
        )
    with h5py.File(path, "r+") as handle:
        zone = handle["mesh/mesh"]
        zone.move("NGON_Faces", "Faces")
        zone["Faces"].attrs["name"] = np.bytes_("Faces")
    structure = mf.MeshFile.inspect(path)
    assert structure.meshes["mesh"].element_types == {"PHED": mesh.num_elements()}
    loaded = mf.MeshFile.read(path)["mesh"]
    assert loaded.block_types() == ["PHED"]
    assert loaded.num_elements() == mesh.num_elements()


def test_vtkhdf_update_manifestless_cell_mask_with_explicit_options(tmp_path):
    coords = np.array(
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [2.0, 0.0], [2.0, 1.0]]
    )
    mesh = mf.UMesh(coords)
    mesh.add_regular_block(
        "QUAD4", np.array([[0, 1, 2, 3], [1, 4, 5, 2]], dtype=np.uintp)
    )
    mesh.fields["pressure"] = {"QUAD4": np.array([1.0, 2.0])}
    mesh.groups["wall"] = {"QUAD4": [0]}
    path = str(tmp_path / "manifestless-mask-update.vtkhdf")
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(
        path,
        mode="overwrite",
        options=mf.VtkhdfWriteOptions(
            groups={"wall": mf.VtkhdfCellMask()}, write_manifest=False
        ),
    )

    partial = mf.MeshFile.read(path, {"mesh": {"pressure": None}})
    partial["mesh"].fields["pressure"] = {"QUAD4": np.array([7.0, 8.0])}
    partial.write(
        path,
        mode="update",
        options=mf.VtkhdfWriteOptions(groups={"wall": mf.VtkhdfCellMask()}),
    )
    full = mf.MeshFile.read(path)["mesh"]
    assert set(full.groups) == {"wall"}
    assert list(full.groups["wall"].ids()["QUAD4"]) == [0]
    assert "group_wall" not in full.fields
    np.testing.assert_allclose(full.fields["pressure"].values()["QUAD4"], [7.0, 8.0])


def test_vtkhdf_dotted_dataset_names_roundtrip(tmp_path):
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    mesh.fields["pressure.field"] = {"QUAD4": np.array([4.0])}
    mesh.groups["wall.side"] = {"QUAD4": [0]}
    path = str(tmp_path / "dotted.vtkhdf")
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(
        path,
        mode="overwrite",
        options=mf.VtkhdfWriteOptions(
            groups={"wall.side": mf.VtkhdfCellMask(name="wall.mask")}
        ),
    )
    loaded = mf.MeshFile.read(path)["mesh"]
    np.testing.assert_allclose(loaded.fields["pressure.field"].values()["QUAD4"], [4.0])
    assert set(loaded.groups) == {"wall.side"}
    assert list(loaded.groups["wall.side"].ids()["QUAD4"]) == [0]


@pytest.mark.parametrize("ext", ["cgns", "vtkhdf"])
def test_standard_timeline_from_missing_field_on_static_mesh_is_rejected(tmp_path, ext):
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    mesh.fields["pressure"] = {"QUAD4": np.array([1.0])}
    path = str(tmp_path / f"static-from-field.{ext}")
    container = mf.MeshFile()
    container["mesh"] = mesh
    options_cls = mf.CgnsWriteOptions if ext == "cgns" else mf.VtkhdfWriteOptions
    with pytest.raises(ValueError, match="not a time series"):
        container.write(
            path,
            mode="overwrite",
            options=options_cls(timeline=mf.TimelinePolicy.from_field("missing")),
        )


def test_vtkhdf_empty_cell_mask_prefix_does_not_convert_fields(tmp_path):
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    mesh.fields["pressure"] = {"QUAD4": np.array([4.0])}
    path = str(tmp_path / "empty-prefix.vtkhdf")
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(path, mode="overwrite")
    options = mf.VtkhdfReadOptions(cell_mask_prefix="")
    structure = mf.MeshFile.inspect(path, options=options)
    assert structure.meshes["mesh"].groups == []
    assert "pressure" in structure.fields
    loaded = mf.MeshFile.read(path, options=options)["mesh"]
    assert set(loaded.groups) == set()
    assert "pressure" in loaded.fields
    np.testing.assert_allclose(loaded.fields["pressure"].values()["QUAD4"], [4.0])


def test_empty_optional_target_strings_and_nan_missing_steps():
    assert mf.CgnsBoundaryCondition("BCWall", family="").family is None
    assert mf.CgnsFamily(bc_type="").bc_type is None
    assert mf.CgnsFieldTarget("").name is None
    assert mf.VtkhdfCellMask(name="").name is None
    with pytest.raises(ValueError, match="finite"):
        mf.VtkhdfWriteOptions(missing_steps=float("nan"))


@pytest.mark.parametrize("ext", ["cgns", "vtkhdf"])
def test_standard_update_rejects_unsupported_geometry(tmp_path, ext):
    h5py = pytest.importorskip("h5py")
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    path = str(tmp_path / f"unsupported-{ext}.{ext}")
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(path, mode="overwrite")

    if ext == "vtkhdf":
        with h5py.File(path, "r+") as handle:
            vtk = handle["VTKHDF"]
            types = vtk["Types"][()]
            connectivity = vtk["Connectivity"][()]
            offsets = vtk["Offsets"][()]
            new_connectivity = np.concatenate([connectivity, connectivity])
            new_offsets = np.concatenate(
                [offsets, np.array([len(new_connectivity)], dtype=offsets.dtype)]
            )
            del vtk["Types"]
            vtk.create_dataset(
                "Types",
                data=np.concatenate([types, np.array([255], dtype=types.dtype)]),
            )
            del vtk["Offsets"]
            vtk.create_dataset("Offsets", data=new_offsets)
            del vtk["Connectivity"]
            vtk.create_dataset("Connectivity", data=new_connectivity)
            del vtk["NumberOfCells"]
            vtk.create_dataset("NumberOfCells", data=np.array([2], dtype=np.int64))
            del vtk["NumberOfConnectivityIds"]
            vtk.create_dataset(
                "NumberOfConnectivityIds",
                data=np.array([len(new_connectivity)], dtype=np.int64),
            )
    else:
        with h5py.File(path, "r+") as handle:
            zone = handle["mesh/mesh"]
            handle.copy(zone["QUAD4"], zone, name="Unsupported")
            zone["Unsupported"][" data"][:] = [999, 0]
            zone["Unsupported"]["ElementRange"][" data"][:] = [2, 2]
    structure = mf.MeshFile.inspect(path)
    assert structure.meshes["mesh"].unsupported_element_types

    replacement_mesh = mf.UMesh(coords)
    replacement_mesh.add_regular_block(
        "QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp)
    )
    replacement = mf.MeshFile()
    replacement["mesh"] = replacement_mesh
    with pytest.raises(ValueError, match="unsupported"):
        replacement.write(path, mode="update")
    assert mf.MeshFile.inspect(path).meshes["mesh"].unsupported_element_types
