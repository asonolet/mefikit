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

    path = str(tmp_path / "temporal.vtkhdf")
    mesh = mf.UMesh(np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]))
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    for t, v in [(0.0, 1.0), (0.5, 2.0)]:
        mesh.time_series["T"].add({"QUAD4": np.array([v])}, time=t)
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(path, mode="overwrite")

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
