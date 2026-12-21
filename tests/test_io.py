import numpy as np
import pytest
import pyvista as pv

import mefikit as mf


def phed_mesh():
    mesh = mf.build_cmesh(
        np.linspace(0.0, 1.0, 3), np.linspace(0.0, 1.0, 3), [0.0, 1.0]
    )
    return mesh.polyze()


def test_to_pv_phed():
    ph = phed_mesh()
    ug = ph.to_pyvista()
    assert ug.n_cells == ph.num_elements()
    assert np.all(ug.celltypes == int(pv.CellType.POLYHEDRON))
    for i in range(ug.n_cells):
        cell = ug.get_cell(i)
        assert cell.type == pv.CellType.POLYHEDRON
        assert cell.n_faces == 6
        assert cell.n_points == 8


def test_to_pv_phed_roundtrip():
    ph = phed_mesh()
    data, offsets = ph.blocks()["PHED"]
    ug = ph.to_pyvista()

    max_id = np.iinfo(np.uintp).max
    rebuilt = []
    rebuilt_offsets = []
    for i in range(ug.n_cells):
        cell = ug.get_cell(i)
        for j, face in enumerate(cell.faces):
            rebuilt.extend(face.point_ids)
            if j < cell.n_faces - 1:
                rebuilt.append(max_id)
        rebuilt_offsets.append(len(rebuilt))

    assert np.array_equal(np.array(rebuilt_offsets, dtype=np.uintp), offsets)
    assert np.array_equal(np.array(rebuilt, dtype=np.uintp), data)


def test_to_pv_phed_fields():
    ph = phed_mesh()
    ph.set_field("Heat", {"PHED": np.linspace(0.0, 1.0, ph.num_elements())})
    ug = ph.to_pyvista()
    assert np.allclose(ug.cell_data["Heat"], np.linspace(0.0, 1.0, ph.num_elements()))


def qpoly_mesh():
    """A single QPOLY square: four vertices followed by their four mid-side nodes."""
    coords = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [0.5, 0.0],
            [1.0, 0.5],
            [0.5, 1.0],
            [0.0, 0.5],
        ]
    )
    mesh = mf.UMesh(coords)
    mesh.add_poly_block(
        "QPOLY", np.arange(8, dtype=np.uintp), np.array([8], dtype=np.uintp)
    )
    return mesh


def test_to_pv_qpoly_keeps_quadratic_polygon():
    mesh = qpoly_mesh()
    mesh.set_field("T", {"QPOLY": np.array([7.0])})
    ug = mesh.to_pyvista()

    assert ug.n_cells == 1
    assert np.all(ug.celltypes == int(pv.CellType.QUADRATIC_POLYGON))
    assert ug.get_cell(0).n_points == 8
    assert np.array_equal(ug.cells, [8, 0, 1, 2, 3, 4, 5, 6, 7])
    assert np.allclose(ug.cell_data["T"], [7.0])


def test_to_meshio_rejects_qpoly():
    mesh = qpoly_mesh()
    with pytest.raises(ValueError, match="quadratic polygon"):
        mesh.to_meshio()


def test_to_mc_qpoly_keeps_quadratic_polygon():
    mesh = qpoly_mesh()
    converted = mesh.to_mc()

    assert converted.getNumberOfCells() == 1
    assert converted.getNodalConnectivity().toNumPyArray().tolist() == [
        32,
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
    ]
    assert converted.getNodalConnectivityIndex().toNumPyArray().tolist() == [0, 9]


def test_to_pv_pgon():
    m = mf.build_cmesh(np.linspace(0.0, 1.0, 3), np.linspace(0.0, 1.0, 3)).polyze()
    ug = m.to_pyvista()
    assert ug.n_cells == m.num_elements()
    assert np.all(ug.celltypes == int(pv.CellType.POLYGON))
    for i in range(ug.n_cells):
        cell = ug.get_cell(i)
        assert cell.n_points == 4


def test_to_pv_pgon_roundtrip():
    m = mf.build_cmesh(np.linspace(0.0, 1.0, 4), np.linspace(0.0, 1.0, 4)).polyze()
    data, offsets = m.blocks()["PGON"]
    ug = m.to_pyvista()

    pos = 0
    rebuilt = []
    rebuilt_offsets = []
    while pos < ug.cells.size:
        n = int(ug.cells[pos])
        rebuilt.extend(ug.cells[pos + 1 : pos + 1 + n])
        rebuilt_offsets.append(len(rebuilt))
        pos += 1 + n

    assert np.array_equal(np.array(rebuilt, dtype=np.uintp), data)
    assert np.array_equal(np.array(rebuilt_offsets, dtype=np.uintp), offsets)


def test_to_mc_umesh3(umesh3):
    assert umesh3.to_mc()


def test_to_mc_umesh2(umesh2):
    assert umesh2.to_mc()


def test_to_pv_umesh3(umesh3):
    assert umesh3.to_pyvista()


def test_to_pv_umesh2(umesh2):
    assert umesh2.to_pyvista()


def test_to_mc_keeps_every_cell():
    m2 = mf.build_cmesh(np.linspace(0.0, 1.0, 5), np.linspace(0.0, 1.0, 5))
    mm2 = m2.to_mc()
    assert mm2.getNumberOfCells() == 16
    assert mm2.getNumberOfNodes() == m2.coords().shape[0]

    m3 = mf.build_cmesh(*(np.linspace(0.0, 1.0, 5),) * 3)
    mm3 = m3.to_mc()
    assert mm3.getNumberOfCells() == 64
    assert mm3.getNumberOfNodes() == m3.coords().shape[0]


def _field_group_mesh():
    m = mf.UMesh(np.arange(30.0).reshape(10, 3))
    m.add_regular_block(
        "QUAD4",
        np.array(
            [[0, 1, 2, 3], [1, 2, 3, 4], [4, 5, 6, 7], [5, 6, 7, 8]], dtype=np.uintp
        ),
        fields={"T": np.array([1.0, 2.0, 3.0, 4.0])},
    )
    m.groups["left"] = {"QUAD4": np.array([0, 2])}
    return m


@pytest.mark.parametrize("ext", ["vtkhdf", "cgns"])
def test_fields_groups_roundtrip(tmp_path, ext):
    m = _field_group_mesh()
    path = str(tmp_path / f"mesh.{ext}")
    container = mf.MeshFile()
    container["mesh"] = m
    if ext == "cgns":
        opts = mf.CgnsWriteOptions(groups={"left": mf.CgnsSubRegion()})
    else:
        opts = mf.VtkhdfWriteOptions(groups={"left": mf.VtkhdfCellMask()})
    container.write(path, mode="overwrite", options=opts)

    m2 = mf.UMesh.read(path)
    assert np.array_equal(
        np.asarray(m2.fields["T"].values()["QUAD4"]), [1.0, 2.0, 3.0, 4.0]
    )
    assert set(m2.groups) == {"left"}
    assert sorted(m2.groups["left"].ids()["QUAD4"]) == [0, 2]


def test_read_vtk_float32_node_field(tmp_path):
    mesh = mf.build_cmesh(np.linspace(0.0, 1.0, 3), np.linspace(0.0, 1.0, 3))
    grid = mesh.to_pyvista()
    values = np.arange(grid.n_points, dtype=np.float32)
    grid.point_data["T32"] = values
    path = str(tmp_path / "float32.vtu")
    grid.save(path)

    loaded = mf.UMesh.read(path)
    assert "T32" in loaded.node_fields
    np.testing.assert_allclose(loaded.node_fields["T32"].numpy(), values)


def test_med_node_field_roundtrip_with_unused_coords(tmp_path):
    path = str(tmp_path / "node_field.med")
    m = mf.UMesh(
        np.array(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [1.0, 1.0],
                [10.0, 10.0],
                [20.0, 20.0],
            ]
        )
    )
    m.add_regular_block("TRI3", np.array([[0, 1, 2]], dtype=np.uintp))
    m.node_fields["temperature"] = np.array([1.5, 2.5, 3.5])
    m.write(path)

    m2 = mf.UMesh.read(path)
    # Unused coordinates survive the round-trip instead of being compacted.
    assert m2.coords().shape == (5, 2)
    assert np.array_equal(m2.node_block_ids(), [0, 1, 2])
    assert np.allclose(
        np.asarray(m2.node_fields["temperature"].numpy()).ravel(), [1.5, 2.5, 3.5]
    )


def test_cgns_vector_field_roundtrip(tmp_path):
    path = str(tmp_path / "vector.cgns")
    m = mf.UMesh(np.arange(30.0).reshape(10, 3))
    values = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    m.add_regular_block(
        "QUAD4",
        np.array([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=np.uintp),
        fields={"V": values},
    )
    m.write(path)
    m2 = mf.UMesh.read(path)
    assert np.allclose(np.asarray(m2.fields["V"].values()["QUAD4"]), values)


def test_vtkhdf_vector_field_roundtrip(tmp_path):
    path = str(tmp_path / "vector.vtkhdf")
    m = _field_group_mesh()
    values = np.array(
        [[0.0, 0.5, 1.0], [1.0, 1.5, 2.0], [2.0, 2.5, 3.0], [3.0, 3.5, 4.0]]
    )
    m.fields["velocity"] = {"QUAD4": values}
    m.write(path)

    m2 = mf.UMesh.read(path)
    assert np.allclose(np.asarray(m2.fields["velocity"].values()["QUAD4"]), values)


def test_cgns_rejects_unrepresentable_group_name(tmp_path):
    path = str(tmp_path / "bad-name.cgns")
    m = _field_group_mesh()
    m.groups["paroi_échauffée"] = {"QUAD4": np.array([0])}
    container = mf.MeshFile()
    container["mesh"] = m
    opts = mf.CgnsWriteOptions(groups={"paroi_échauffée": mf.CgnsSubRegion()})

    with pytest.raises(ValueError, match="CGNS node name"):
        container.write(path, mode="overwrite", options=opts)


def test_write_rejects_partially_defined_field(tmp_path):
    path = str(tmp_path / "partial.vtkhdf")
    m = mf.UMesh(np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]))
    m.add_regular_block(
        "TRI3",
        np.array([[0, 1, 2]], dtype=np.uintp),
        fields={"T": np.array([1.0])},
    )
    m.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))

    with pytest.raises(ValueError, match="field"):
        m.write(path)


def test_cgns_boundary_field_and_group_roundtrip(tmp_path):
    path = str(tmp_path / "boundary.cgns")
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
    m = mf.UMesh(coords)
    m.add_regular_block(
        "HEX8",
        np.array([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.uintp),
        fields={"T": np.array([1.0])},
    )
    m.add_regular_block(
        "QUAD4",
        np.array([[0, 1, 2, 3]], dtype=np.uintp),
        fields={"wall_flux": np.array([42.0])},
    )
    m.groups["bottom"] = {"QUAD4": np.array([0], dtype=np.uintp)}
    container = mf.MeshFile()
    container["mesh"] = m
    container.write(
        path,
        mode="overwrite",
        options=mf.CgnsWriteOptions(groups={"bottom": mf.CgnsSubRegion()}),
    )

    m2 = mf.UMesh.read(path)
    assert np.array_equal(np.asarray(m2.fields["wall_flux"].values()["QUAD4"]), [42.0])
    assert np.array_equal(np.asarray(m2.fields["T"].values()["HEX8"]), [1.0])
    assert sorted(m2.groups["bottom"].ids()["QUAD4"]) == [0]
