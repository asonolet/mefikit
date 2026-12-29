import numpy as np
import pytest

import mefikit as mf


def _make_fluid():
    mesh = mf.build_cmesh([0.0, 1.0], [0.0, 1.0], [0.0, 1.0])
    mesh.fields["pressure"] = np.array([3.0])
    mesh.fields["velocity"] = np.array([[1.0, 2.0, 3.0]])
    for value, time in [(1.0, 0.0), (2.0, 0.25), (4.0, 1.0)]:
        mesh.time_series["T"].add(np.array([value]), time=time)
    mesh.groups["wall"] = {"HEX8": [0]}
    return mesh


def _make_solid():
    mesh = mf.UMesh(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]))
    mesh.add_regular_block("TRI3", np.array([[0, 1, 2]], dtype=np.uintp))
    mesh.fields["density"] = np.array([5.0])
    mesh.groups["boundary"] = {"TRI3": [0]}
    return mesh


def _make_container():
    container = mf.MeshFile()
    container["fluid"] = _make_fluid()
    container["solid"] = _make_solid()
    return container


def _write_container(tmp_path, name="container.med"):
    path = tmp_path / name
    _make_container().write(str(path))
    return path


def test_inspect_reports_structure_without_arrays(tmp_path):
    path = _write_container(tmp_path)
    structure = mf.MeshFile.inspect(str(path))

    assert len(structure) == 2
    assert set(structure.meshes) == {"fluid", "solid"}
    assert set(structure.fields) == {"T", "pressure", "velocity", "density"}

    fluid = structure.meshes["fluid"]
    assert fluid.name == "fluid"
    assert fluid.space_dimension == 3
    assert fluid.num_nodes == 8
    assert fluid.num_cells == 1
    assert fluid.element_types == {"HEX8": 1}
    assert fluid.unsupported_element_types == []
    assert fluid.groups == ["wall"]

    solid = structure.meshes["solid"]
    assert solid.space_dimension == 2
    assert solid.num_nodes == 3
    assert solid.element_types == {"TRI3": 1}
    assert solid.groups == ["boundary"]

    temperature = structure.fields["T"]
    assert temperature.mesh_name == "fluid"
    assert temperature.dimension == 3
    assert temperature.components == 1
    assert temperature.is_series is True
    assert [step.index for step in temperature.steps] == [0, 1, 2]
    assert [step.time for step in temperature.steps] == [0.0, 0.25, 1.0]

    velocity = structure.fields["velocity"]
    assert velocity.components == 3
    assert velocity.is_series is False
    assert velocity.steps == []

    density = structure.fields["density"]
    assert density.mesh_name == "solid"
    assert density.dimension == 2
    assert density.is_series is False
    assert density.steps == []


def test_umesh_read_rejects_multi_mesh_file(tmp_path):
    path = _write_container(tmp_path)
    with pytest.raises(ValueError, match=r"use MeshFile\.read"):
        mf.UMesh.read(str(path))


def test_padded_fixed_width_mai_is_trimmed(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = _write_container(tmp_path)

    with h5py.File(path, "r+") as handle:
        attrs = handle["CHA/T"].attrs
        del attrs["MAI"]
        attrs.create("MAI", np.bytes_(b"fluid".ljust(64)), dtype="S64")

    structure = mf.MeshFile.inspect(str(path))
    assert structure.fields["T"].mesh_name == "fluid"

    container = mf.MeshFile.read(str(path), {"fluid": {"T": None}})
    assert container.keys() == ["fluid"]
    np.testing.assert_array_equal(
        [
            ref.values()["HEX8"]
            for _step, _time, ref in container["fluid"].time_series["T"].items()
        ],
        [[1.0], [2.0], [4.0]],
    )


def test_roundtrip_multi_mesh_container(tmp_path):
    path = _write_container(tmp_path)
    container = mf.MeshFile.read(str(path))

    assert container.keys() == ["fluid", "solid"]
    assert len(container) == 2
    assert "fluid" in container
    assert set(container) == {"fluid", "solid"}
    assert [pair[0] for pair in container.items()] == ["fluid", "solid"]

    fluid = container["fluid"]
    np.testing.assert_array_equal(
        fluid.fields["pressure"].values()["HEX8"], np.array([3.0])
    )
    np.testing.assert_array_equal(
        fluid.fields["velocity"].values()["HEX8"], np.array([[1.0, 2.0, 3.0]])
    )
    assert fluid.time_series["T"].times() == [0.0, 0.25, 1.0]
    assert set(fluid.groups) == {"wall"}
    assert sorted(fluid.groups["wall"].ids()["HEX8"]) == [0]

    solid = container["solid"]
    np.testing.assert_array_equal(
        solid.fields["density"].values()["TRI3"], np.array([5.0])
    )
    assert set(solid.groups) == {"boundary"}


@pytest.mark.parametrize(
    ("step_selection", "expected_times"),
    [
        (None, [0.0, 0.25, 1.0]),
        (1, [0.25]),
        (-1, [1.0]),
        (slice(0, 2), [0.0, 0.25]),
        (slice(2, 0, -1), [0.25, 1.0]),
        (range(0, 3, 2), [0.0, 1.0]),
        ([2, 0], [0.0, 1.0]),
    ],
)
def test_selection_loads_only_selected_steps(tmp_path, step_selection, expected_times):
    path = _write_container(tmp_path)
    container = mf.MeshFile.read(str(path), {"fluid": {"T": step_selection}})

    assert container.keys() == ["fluid"]
    fluid = container["fluid"]
    assert set(fluid.time_series) == {"T"}
    assert fluid.time_series["T"].times() == expected_times
    assert "pressure" not in fluid.fields
    assert "velocity" not in fluid.fields


def test_empty_step_sequence_loads_no_field(tmp_path):
    path = _write_container(tmp_path)
    container = mf.MeshFile.read(str(path), {"fluid": {"T": []}})

    fluid = container["fluid"]
    assert len(fluid.fields) == 0
    assert "T" not in fluid.time_series


def test_empty_selections_load_nothing_or_geometry_only(tmp_path):
    path = _write_container(tmp_path)

    empty = mf.MeshFile.read(str(path), {})
    assert len(empty) == 0

    mesh_only = mf.MeshFile.read(str(path), {"solid": {}})
    assert mesh_only.keys() == ["solid"]
    solid = mesh_only["solid"]
    assert solid.num_elements() == 1
    assert len(solid.fields) == 0
    assert set(solid.groups) == {"boundary"}


def test_static_field_selection_semantics(tmp_path):
    path = _write_container(tmp_path)

    loaded = mf.MeshFile.read(str(path), {"fluid": {"pressure": None}})["fluid"]
    assert "pressure" in loaded.fields

    skipped = mf.MeshFile.read(str(path), {"fluid": {"pressure": []}})["fluid"]
    assert "pressure" not in skipped.fields

    with pytest.raises(ValueError, match="static and has no time steps"):
        mf.MeshFile.read(str(path), {"fluid": {"pressure": 0}})
    with pytest.raises(ValueError, match="static and has no time steps"):
        mf.MeshFile.read(str(path), {"fluid": {"pressure": [0]}})
    with pytest.raises(ValueError, match="static and has no time steps"):
        mf.MeshFile.read(str(path), {"fluid": {"pressure": slice(0, 1)}})


def test_read_mesh_returns_one_loaded_mesh(tmp_path):
    path = _write_container(tmp_path)

    fluid = mf.MeshFile.read_mesh(str(path), "fluid")
    assert fluid.num_elements() == 1
    assert "pressure" in fluid.fields
    assert fluid.time_series["T"].times() == [0.0, 0.25, 1.0]
    assert set(fluid.groups) == {"wall"}

    partial = mf.MeshFile.read_mesh(
        str(path), "fluid", {"T": slice(1, None), "pressure": None}
    )
    assert partial.time_series["T"].times() == [0.25, 1.0]
    assert "pressure" in partial.fields
    assert "velocity" not in partial.fields

    geometry = mf.MeshFile.read_mesh(str(path), "fluid", {})
    assert geometry.num_elements() == 1
    assert len(geometry.fields) == 0
    assert set(geometry.groups) == {"wall"}


def test_partial_update_keeps_unloaded_entries(tmp_path):
    path = _write_container(tmp_path)

    partial = mf.MeshFile.read(str(path), {"solid": {"density": None}})
    partial["solid"].fields["density"] = np.array([9.0])
    partial.write(str(path), mode="update")

    full = mf.MeshFile.read(str(path))
    np.testing.assert_array_equal(
        full["solid"].fields["density"].values()["TRI3"], np.array([9.0])
    )
    fluid = full["fluid"]
    np.testing.assert_array_equal(
        fluid.fields["pressure"].values()["HEX8"], np.array([3.0])
    )
    assert fluid.time_series["T"].times() == [0.0, 0.25, 1.0]


def test_write_modes(tmp_path):
    path = tmp_path / "modes.med"
    container = mf.MeshFile()
    container["mesh"] = _make_solid()

    container.write(str(path))
    assert path.exists()
    with pytest.raises(OSError):
        container.write(str(path), mode="create")

    container.write(str(path), mode="overwrite")
    assert mf.MeshFile.read(str(path)).keys() == ["mesh"]

    with pytest.raises(ValueError, match="unknown write mode"):
        container.write(str(path), mode="bogus")


def test_update_rejects_field_owned_by_another_mesh(tmp_path):
    def mesh_with(value):
        mesh = mf.build_cmesh([0.0, 1.0], [0.0, 1.0], [0.0, 1.0])
        mesh.fields["shared"] = np.array([value])
        return mesh

    path = tmp_path / "update_collision.med"
    first = mf.MeshFile()
    first["mesh_a"] = mesh_with(1.0)
    first.write(str(path))

    second = mf.MeshFile()
    second["mesh_b"] = mesh_with(2.0)
    with pytest.raises(ValueError, match="file-global"):
        second.write(str(path), mode="update")

    loaded = mf.MeshFile.read(str(path))
    assert loaded.keys() == ["mesh_a"]
    np.testing.assert_array_equal(
        loaded["mesh_a"].fields["shared"].values()["HEX8"], [1.0]
    )


def test_duplicate_field_names_are_rejected(tmp_path):
    fluid = _make_fluid()
    solid = _make_solid()
    solid.fields["pressure"] = np.array([7.0])

    container = mf.MeshFile()
    container["fluid"] = fluid
    container["solid"] = solid

    with pytest.raises(ValueError, match="file-global"):
        container.write(str(tmp_path / "duplicate.med"))


def test_static_field_and_time_series_cannot_share_a_name(tmp_path):
    fluid = _make_fluid()
    fluid.fields["T"] = np.array([7.0])

    container = mf.MeshFile()
    container["fluid"] = fluid

    with pytest.raises(ValueError, match="both a static field and a time series"):
        container.write(str(tmp_path / "conflict.med"))


def test_invalid_selections_raise(tmp_path):
    path = _write_container(tmp_path)

    with pytest.raises(KeyError):
        mf.MeshFile.read(str(path), {"missing": None})
    with pytest.raises(KeyError):
        mf.MeshFile.read(str(path), {"fluid": {"missing": None}})
    with pytest.raises(ValueError, match="belongs to mesh"):
        mf.MeshFile.read(str(path), {"fluid": {"density": None}})
    with pytest.raises(ValueError, match="out of range"):
        mf.MeshFile.read(str(path), {"fluid": {"T": 3}})
    with pytest.raises(TypeError):
        mf.MeshFile.read(str(path), {"fluid": 3})
    with pytest.raises(TypeError):
        mf.MeshFile.read(str(path), {"fluid": {"T": True}})
    with pytest.raises(TypeError):
        mf.MeshFile.read(str(path), {"fluid": {"T": b"\x00"}})
    with pytest.raises(TypeError):
        mf.MeshFile.read(str(path), {"fluid": {"T": [True]}})
    with pytest.raises(KeyError):
        mf.MeshFile.read_mesh(str(path), "missing")


def test_unsupported_element_types_are_reported_and_skipped(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = _write_container(tmp_path)

    with h5py.File(path, "r+") as handle:
        med_mesh = handle["ENS_MAA/fluid"]
        step_name = next(iter(med_mesh))
        mai = med_mesh[step_name]["MAI"]
        pyramid = mai.create_group("PY5")
        pyramid.attrs["CGT"] = 1
        pyramid.attrs["CGS"] = 1
        pyramid.attrs["GEO"] = 205
        pyramid.attrs["PFL"] = np.bytes_(b"MED_NO_PROFILE_INTERNAL")
        nod = pyramid.create_dataset(
            "NOD", data=np.array([[1, 2, 3, 4, 5]], dtype=np.int64).ravel()
        )
        nod.attrs["CGT"] = 1
        nod.attrs["NBR"] = 1

    structure = mf.MeshFile.inspect(str(path))
    fluid = structure.meshes["fluid"]
    assert fluid.unsupported_element_types == ["PY5"]
    assert fluid.num_cells == 2

    loaded = mf.MeshFile.read(str(path))
    assert loaded["fluid"].block_types() == ["HEX8"]
    assert loaded["fluid"].num_elements() == 1


def test_medcoupling_reads_multi_mesh_container(tmp_path):
    mc = pytest.importorskip("medcoupling")
    path = _write_container(tmp_path)

    meshes = mc.MEDFileMeshes(str(path))
    assert set(meshes.getMeshesNames()) == {"fluid", "solid"}

    fields = mc.MEDFileFields(str(path))
    assert set(fields.getFieldsNames()) == {"T", "pressure", "velocity", "density"}

    fluid_mesh = mc.MEDFileUMesh(str(path), "fluid")
    pressure = fields.getFieldWithName("pressure").field(1, 0, fluid_mesh)
    np.testing.assert_array_equal(pressure.getArray().toNumPyArray(), [3.0])
    velocity = fields.getFieldWithName("velocity").field(1, 0, fluid_mesh)
    np.testing.assert_array_equal(
        velocity.getArray().toNumPyArray().ravel(), [1.0, 2.0, 3.0]
    )

    solid_mesh = mc.MEDFileUMesh(str(path), "solid")
    density = fields.getFieldWithName("density").field(1, 0, solid_mesh)
    np.testing.assert_array_equal(density.getArray().toNumPyArray(), [5.0])

    temperature = fields.getFieldWithName("T")
    assert temperature.getTimeSteps() == [(0, -1, 0.0), (1, -1, 0.25), (2, -1, 1.0)]
    values = [
        temperature.field(iteration, order, fluid_mesh).getArray().toNumPyArray()[0]
        for iteration, order, _time in temperature.getTimeSteps()
    ]
    np.testing.assert_array_equal(values, [1.0, 2.0, 4.0])


def test_med_sparse_iterations_and_substeps(tmp_path):
    h5py = pytest.importorskip("h5py")
    mesh = mf.build_cmesh([0.0, 1.0], [0.0, 1.0], [0.0, 1.0])
    mesh.fields["T_step_10_time_0_substep_1"] = {"HEX8": np.array([1.0])}
    mesh.fields["T_step_10_time_1_substep_2"] = {"HEX8": np.array([2.0])}
    mesh.fields["U_step_7_time_0"] = {"HEX8": np.array([3.0])}
    mesh.fields["U_step_9_time_0.5"] = {"HEX8": np.array([4.0])}

    path = tmp_path / "substeps.med"
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(str(path))

    structure = mf.MeshFile.inspect(str(path))
    assert [(s.time, s.substep) for s in structure.fields["T"].steps] == [
        (0.0, 1),
        (1.0, 2),
    ]
    assert [(s.time, s.substep) for s in structure.fields["U"].steps] == [
        (0.0, None),
        (0.5, None),
    ]

    loaded = mf.MeshFile.read(str(path))["mesh"]
    assert loaded.time_series["T"].steps() == [10, 10]
    assert loaded.time_series["T"].substeps() == [1, 2]
    assert loaded.time_series["T"].times() == [0.0, 1.0]
    assert loaded.time_series["U"].steps() == [7, 9]
    assert loaded.time_series["U"].substeps() == [None, None]
    np.testing.assert_array_equal(
        loaded.fields["T_step_10_time_0_substep_1"].values()["HEX8"], [1.0]
    )

    # A non-negative MED order is preserved as the substep, even when uniform.
    with h5py.File(path, "r+") as handle:
        u = handle["CHA/U"]
        for name in u:
            if name == "NOM":
                continue
            del u[name].attrs["NOR"]
            u[name].attrs.create("NOR", np.int64(4))

    uniform = mf.MeshFile.read(str(path))["mesh"]
    assert uniform.time_series["U"].substeps() == [4, 4]
    assert uniform.time_series["U"].steps() == [7, 9]
    assert "U_step_7_time_0_substep_4" in uniform.fields

    out = tmp_path / "uniform.med"
    uniform_container = mf.MeshFile()
    uniform_container["mesh"] = uniform
    uniform_container.write(str(out))
    with h5py.File(out, "r") as handle:
        u = handle["CHA/U"]
        assert [int(u[name].attrs["NOR"]) for name in u if name != "NOM"] == [4, 4]


def test_med_inspect_and_selection_follow_med_step_order(tmp_path):
    mesh = mf.build_cmesh([0.0, 1.0], [0.0, 1.0], [0.0, 1.0])
    mesh.fields["T_step_10_time_0"] = {"HEX8": np.array([10.0])}
    mesh.fields["T_step_4_time_1"] = {"HEX8": np.array([4.0])}

    path = tmp_path / "order.med"
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(str(path))

    structure = mf.MeshFile.inspect(str(path))
    assert [(s.index, s.time) for s in structure.fields["T"].steps] == [
        (0, 1.0),
        (1, 0.0),
    ]

    loaded = mf.MeshFile.read(str(path))["mesh"].time_series["T"]
    assert loaded.steps() == [10, 4]
    assert loaded.times() == [0.0, 1.0]

    first = mf.MeshFile.read(str(path), {"mesh": {"T": 0}})["mesh"].time_series["T"]
    assert first.steps() == [4]
    assert first.times() == [1.0]
    np.testing.assert_allclose(first[0].values()["HEX8"], [4.0])

    second = mf.MeshFile.read(str(path), {"mesh": {"T": 1}})["mesh"].time_series["T"]
    assert second.steps() == [10]
    assert second.times() == [0.0]
    np.testing.assert_allclose(second[0].values()["HEX8"], [10.0])


def test_med_rejects_step_or_substep_above_i64(tmp_path):
    mesh = mf.build_cmesh([0.0, 1.0], [0.0, 1.0], [0.0, 1.0])
    mesh.fields["T_step_9223372036854775808_time_0"] = {"HEX8": np.array([1.0])}
    mesh.fields["T_step_1_time_1"] = {"HEX8": np.array([2.0])}
    container = mf.MeshFile()
    container["mesh"] = mesh
    with pytest.raises(ValueError, match="signed 64-bit"):
        container.write(str(tmp_path / "huge-step.med"))

    substep_mesh = mf.build_cmesh([0.0, 1.0], [0.0, 1.0], [0.0, 1.0])
    substep_mesh.fields["T_step_0_time_0_substep_9223372036854775808"] = {
        "HEX8": np.array([1.0])
    }
    substep_mesh.fields["T_step_1_time_1"] = {"HEX8": np.array([2.0])}
    substep_container = mf.MeshFile()
    substep_container["mesh"] = substep_mesh
    with pytest.raises(ValueError, match="signed 64-bit"):
        substep_container.write(str(tmp_path / "huge-substep.med"))


def test_med_distinguishes_absent_substep_from_zero_substep(tmp_path):
    h5py = pytest.importorskip("h5py")
    mesh = mf.build_cmesh([0.0, 1.0], [0.0, 1.0], [0.0, 1.0])
    series = mesh.time_series["T"]
    series.insert(0.0, 1.0, step=0)
    series.insert(1.0, 2.0, step=0, substep=0)

    path = tmp_path / "none-vs-zero-substep.med"
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(str(path))

    structure = mf.MeshFile.inspect(str(path))
    assert [(s.time, s.substep) for s in structure.fields["T"].steps] == [
        (0.0, None),
        (1.0, 0),
    ]
    loaded = mf.MeshFile.read(str(path))["mesh"].time_series["T"]
    assert loaded.times() == [0.0, 1.0]
    assert loaded.substeps() == [None, 0]
    np.testing.assert_allclose([ref.values()["HEX8"][0] for ref in loaded], [1.0, 2.0])

    with h5py.File(path, "r") as handle:
        steps = [name for name in handle["CHA/T"] if name != "NOM"]
        assert sorted(int(handle["CHA/T"][name].attrs["NOR"]) for name in steps) == [
            -1,
            0,
        ]
        assert sorted(handle.keys()) == ["CHA", "ENS_MAA", "FAS", "INFOS_GENERALES"]


def test_med_preserves_uniform_explicit_substeps(tmp_path):
    mesh = mf.build_cmesh([0.0, 1.0], [0.0, 1.0], [0.0, 1.0])
    series = mesh.time_series["T"]
    for step, value in [(0, 1.0), (1, 2.0)]:
        series.insert(float(step), value, step=step, substep=0)

    path = tmp_path / "uniform-zero-substeps.med"
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(str(path))

    structure = mf.MeshFile.inspect(str(path))
    assert [s.substep for s in structure.fields["T"].steps] == [0, 0]
    loaded = mf.MeshFile.read(str(path))["mesh"].time_series["T"]
    assert loaded.substeps() == [0, 0]
    assert loaded.steps() == [0, 1]
    np.testing.assert_allclose([ref.values()["HEX8"][0] for ref in loaded], [1.0, 2.0])


def test_med_update_rejects_geometry_change(tmp_path):
    coords = np.array(
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [2.0, 0.0], [2.0, 1.0]]
    )
    mesh = mf.UMesh(coords)
    mesh.add_regular_block(
        "QUAD4", np.array([[0, 1, 2, 3], [1, 4, 5, 2]], dtype=np.uintp)
    )
    mesh.fields["pressure"] = {"QUAD4": np.array([1.0, 2.0])}
    path = tmp_path / "update-geometry.med"
    original = mf.MeshFile()
    original["mesh"] = mesh
    original.write(str(path))

    small = mf.UMesh(np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]))
    small.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    replacement = mf.MeshFile()
    replacement["mesh"] = small
    with pytest.raises(ValueError, match="geometry"):
        replacement.write(str(path), mode="update")

    loaded = mf.MeshFile.read(str(path))["mesh"]
    assert loaded.num_elements() == 2
    np.testing.assert_allclose(loaded.fields["pressure"].values()["QUAD4"], [1.0, 2.0])


def test_med_failed_update_and_overwrite_preserve_target(tmp_path):
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    mesh.fields["pressure"] = {"QUAD4": np.array([1.0])}
    path = tmp_path / "atomic.med"
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(str(path))

    bad_update_mesh = mf.UMesh(coords)
    bad_update_mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    bad_update_mesh.fields["pressure"] = {"QUAD4": np.array([[2.0, 3.0]])}
    bad_update = mf.MeshFile()
    bad_update["mesh"] = bad_update_mesh
    with pytest.raises(ValueError, match="components"):
        bad_update.write(str(path), mode="update")
    loaded = mf.MeshFile.read(str(path))["mesh"]
    np.testing.assert_allclose(loaded.fields["pressure"].values()["QUAD4"], [1.0])

    bad_overwrite_mesh = mf.UMesh(coords)
    bad_overwrite_mesh.add_regular_block(
        "QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp)
    )
    bad_overwrite_mesh.fields["T_step_1_time_0"] = {"QUAD4": np.array([1.0])}
    bad_overwrite_mesh.fields["T_step_1_time_1"] = {"QUAD4": np.array([2.0])}
    bad_overwrite = mf.MeshFile()
    bad_overwrite["mesh"] = bad_overwrite_mesh
    with pytest.raises(ValueError, match="multiple steps"):
        bad_overwrite.write(str(path), mode="overwrite")
    loaded = mf.MeshFile.read(str(path))["mesh"]
    np.testing.assert_allclose(loaded.fields["pressure"].values()["QUAD4"], [1.0])


def test_med_update_replaces_stale_step_groups(tmp_path):
    h5py = pytest.importorskip("h5py")
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    mesh.fields["pressure"] = {"QUAD4": np.array([1.0])}
    path = tmp_path / "stale-steps.med"
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(str(path))

    stale_key = f"{1:020}{1:020}"
    with h5py.File(path, "r+") as handle:
        field = handle["CHA/pressure"]
        old_key = next(iter(field))
        field.move(old_key, stale_key)
        field[stale_key].attrs["NOR"] = np.int64(1)
    structure = mf.MeshFile.inspect(str(path))
    assert structure.fields["pressure"].is_series is False

    partial = mf.MeshFile.read(str(path), {"mesh": {"pressure": None}})
    partial["mesh"].fields["pressure"] = {"QUAD4": np.array([5.0])}
    partial.write(str(path), mode="update")

    with h5py.File(path, "r") as handle:
        steps = list(handle["CHA/pressure"])
        assert len(steps) == 1
        assert int(handle["CHA/pressure"][steps[0]].attrs["NOR"]) == 0
    loaded = mf.MeshFile.read(str(path))["mesh"]
    assert set(loaded.fields) == {"pressure"}
    np.testing.assert_allclose(loaded.fields["pressure"].values()["QUAD4"], [5.0])


def test_med_single_step_time_series_roundtrip(tmp_path):
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    mesh.time_series["T"].add({"QUAD4": np.array([3.0])}, time=0.0)
    path = tmp_path / "single-step.med"
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(str(path))

    structure = mf.MeshFile.inspect(str(path))
    assert structure.fields["T"].is_series is True
    assert len(structure.fields["T"].steps) == 1
    assert structure.fields["T"].steps[0].time == pytest.approx(0.0)

    loaded = mf.MeshFile.read(str(path))["mesh"]
    assert loaded.time_series["T"].times() == [0.0]
    np.testing.assert_allclose(loaded.time_series["T"][0].values()["QUAD4"], [3.0])
    selected = mf.MeshFile.read(str(path), {"mesh": {"T": 0}})["mesh"]
    assert selected.time_series["T"].times() == [0.0]


def test_med_rejects_invalid_names_before_touching_file(tmp_path):
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    path = tmp_path / "names.med"

    bad_mesh = mf.MeshFile()
    bad_mesh["a/b"] = mesh
    with pytest.raises(ValueError, match="HDF5 group name"):
        bad_mesh.write(str(path))
    assert not path.exists()

    valid = mf.MeshFile()
    valid["mesh"] = mesh
    valid.write(str(path))
    bad_field_mesh = mf.UMesh(coords)
    bad_field_mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    bad_field_mesh.fields["a/b"] = {"QUAD4": np.array([1.0])}
    bad_field = mf.MeshFile()
    bad_field["mesh"] = bad_field_mesh
    with pytest.raises(ValueError, match="HDF5 group name"):
        bad_field.write(str(path), mode="overwrite")
    assert mf.MeshFile.read(str(path)).keys() == ["mesh"]


def test_med_update_preserves_groups_when_incoming_omits_them(tmp_path):
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    mesh.fields["pressure"] = {"QUAD4": np.array([1.0])}
    mesh.groups["wall"] = {"QUAD4": [0]}
    path = tmp_path / "update-groups.med"
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(str(path))

    replacement_mesh = mf.UMesh(coords)
    replacement_mesh.add_regular_block(
        "QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp)
    )
    replacement_mesh.fields["pressure"] = {"QUAD4": np.array([5.0])}
    replacement = mf.MeshFile()
    replacement["mesh"] = replacement_mesh
    replacement.write(str(path), mode="update")

    loaded = mf.MeshFile.read(str(path))["mesh"]
    assert set(loaded.groups) == {"wall"}
    assert list(loaded.groups["wall"].ids()["QUAD4"]) == [0]
    np.testing.assert_allclose(loaded.fields["pressure"].values()["QUAD4"], [5.0])


def test_med_external_static_zero_iteration_is_not_series(tmp_path):
    h5py = pytest.importorskip("h5py")
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    mesh.fields["uP0"] = {"QUAD4": np.array([7.0])}
    mesh.node_fields["n"] = np.array([1.0, 2.0, 3.0, 4.0])
    path = tmp_path / "external-static.med"
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(str(path))

    with h5py.File(path, "r+") as handle:
        for field_name in ("uP0", "n"):
            field = handle["CHA"][field_name]
            step_name = next(iter(field))
            step = field[step_name]
            step.attrs.create("NDT", np.int64(0))
            step.attrs.create("NOR", np.int64(0))
            step.attrs.create("PDT", np.float64(0.0))

    structure = mf.MeshFile.inspect(str(path))
    assert structure.fields["uP0"].is_series is False
    assert structure.fields["uP0"].steps == []
    assert structure.fields["n"].is_series is False
    assert structure.fields["n"].steps == []

    loaded = mf.MeshFile.read(str(path))["mesh"]
    assert set(loaded.fields) == {"uP0"}
    assert set(loaded.node_fields) == {"n"}
    assert list(loaded.time_series) == []
    np.testing.assert_allclose(loaded.fields["uP0"].values()["QUAD4"], [7.0])
    np.testing.assert_allclose(
        np.asarray(loaded.node_fields["n"].numpy()).ravel(), [1.0, 2.0, 3.0, 4.0]
    )


def test_med_update_rejects_node_to_cell_field_change(tmp_path):
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    mesh.node_fields["p"] = np.array([1.0, 2.0, 3.0, 4.0])
    path = tmp_path / "node-to-cell.med"
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(str(path))

    cell_mesh = mf.UMesh(coords)
    cell_mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    cell_mesh.fields["p"] = {"QUAD4": np.array([5.0])}
    replacement = mf.MeshFile()
    replacement["mesh"] = cell_mesh
    with pytest.raises(ValueError, match="support"):
        replacement.write(str(path), mode="update")
    loaded = mf.MeshFile.read(str(path))["mesh"]
    np.testing.assert_allclose(
        np.asarray(loaded.node_fields["p"].numpy()).ravel(), [1.0, 2.0, 3.0, 4.0]
    )


def test_med_partial_update_preserves_unloaded_series_steps(tmp_path):
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    series = mesh.time_series["T"]
    for step, time, value in [(0, 0.0, 1.0), (1, 0.5, 2.0), (2, 1.0, 4.0)]:
        series.insert(time, value, step=step)
    for step, time, value in [(0, 0, 10.0), (1, 1, 20.0), (2, 2, 40.0)]:
        mesh.node_fields[f"N_step_{step}_time_{time}"] = np.full(4, value)
    path = tmp_path / "partial-series-update.med"
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(str(path))

    partial = mf.MeshFile.read(str(path), {"mesh": {"T": 1, "N": 1}})
    partial["mesh"].fields["T_step_1_time_0.5"] = {"QUAD4": np.array([20.0])}
    partial["mesh"].node_fields["N_step_1_time_1"] = np.full(4, 200.0)
    partial.write(str(path), mode="update")

    loaded = mf.MeshFile.read(str(path))["mesh"]
    assert loaded.time_series["T"].times() == [0.0, 0.5, 1.0]
    np.testing.assert_allclose(
        [ref.values()["QUAD4"][0] for ref in loaded.time_series["T"]],
        [1.0, 20.0, 4.0],
    )
    node_names = {name for name in loaded.node_fields if name.startswith("N_step_")}
    assert node_names == {
        "N_step_0_time_0",
        "N_step_1_time_1",
        "N_step_2_time_2",
    }
    np.testing.assert_allclose(
        [
            np.asarray(loaded.node_fields[name].numpy()).ravel()[0]
            for name in [
                "N_step_0_time_0",
                "N_step_1_time_1",
                "N_step_2_time_2",
            ]
        ],
        [10.0, 200.0, 40.0],
    )


def test_med_update_static_field_to_series_replaces_static_step(tmp_path):
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    mesh.fields["T"] = {"QUAD4": np.array([1.0])}
    mesh.node_fields["N"] = np.full(4, 1.0)
    path = tmp_path / "static-to-series.med"
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(str(path))

    loaded = mf.MeshFile.read(str(path))
    m = loaded["mesh"]
    del m.fields["T"]
    del m.node_fields["N"]
    m.time_series["T"].add({"QUAD4": np.array([2.0])}, time=0.5)
    m.time_series["T"].add({"QUAD4": np.array([3.0])}, time=1.5)
    m.node_fields["N_step_0_time_0.5"] = np.full(4, 2.0)
    m.node_fields["N_step_1_time_1.5"] = np.full(4, 3.0)
    loaded.write(str(path), mode="update")

    reread = mf.MeshFile.read(str(path))["mesh"]
    assert reread.time_series["T"].times() == [0.5, 1.5]
    assert reread.time_series["T"].substeps() == [None, None]
    assert set(reread.fields) == {
        "T_step_0_time_0.5",
        "T_step_1_time_1.5",
    }
    np.testing.assert_allclose(
        [ref.values()["QUAD4"][0] for ref in reread.time_series["T"]],
        [2.0, 3.0],
    )
    assert set(reread.node_fields) == {
        "N_step_0_time_0.5",
        "N_step_1_time_1.5",
    }
    for name, expected in [
        ("N_step_0_time_0.5", 2.0),
        ("N_step_1_time_1.5", 3.0),
    ]:
        np.testing.assert_allclose(
            np.asarray(reread.node_fields[name].numpy()).ravel(),
            np.full(4, expected),
        )


def test_med_single_step_series_with_explicit_substep_roundtrip(tmp_path):
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    mesh.fields["T_step_0_time_0_substep_2"] = {"QUAD4": np.array([3.0])}
    path = tmp_path / "single-step-substep.med"
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(str(path))

    structure = mf.MeshFile.inspect(str(path))
    field = structure.fields["T"]
    assert field.is_series is True
    assert len(field.steps) == 1
    assert field.steps[0].time == pytest.approx(0.0)
    assert field.steps[0].substep == 2
    loaded = mf.MeshFile.read(str(path))["mesh"]
    assert loaded.time_series["T"].steps() == [0]
    assert loaded.time_series["T"].substeps() == [2]
    np.testing.assert_allclose(loaded.time_series["T"][0].values()["QUAD4"], [3.0])


def test_med_update_rejects_unsupported_geometry(tmp_path):
    h5py = pytest.importorskip("h5py")
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    mesh.fields["pressure"] = {"QUAD4": np.array([1.0])}
    path = tmp_path / "unsupported-update.med"
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(str(path))
    with h5py.File(path, "r+") as handle:
        med_mesh = handle["ENS_MAA/mesh"]
        step = med_mesh[next(iter(med_mesh))]
        pyramid = step["MAI"].create_group("PY5")
        pyramid.attrs["CGT"] = 1
        pyramid.attrs["CGS"] = 1
        pyramid.attrs["GEO"] = 205
        pyramid.attrs["PFL"] = np.bytes_(b"MED_NO_PROFILE_INTERNAL")
        nod = pyramid.create_dataset(
            "NOD", data=np.array([[1, 2, 3, 4, 5]], dtype=np.int64).ravel()
        )
        nod.attrs["CGT"] = 1
        nod.attrs["NBR"] = 1
    assert mf.MeshFile.inspect(str(path)).meshes["mesh"].unsupported_element_types == [
        "PY5"
    ]

    replacement_mesh = mf.UMesh(coords)
    replacement_mesh.add_regular_block(
        "QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp)
    )
    replacement_mesh.fields["pressure"] = {"QUAD4": np.array([5.0])}
    replacement = mf.MeshFile()
    replacement["mesh"] = replacement_mesh
    with pytest.raises(ValueError, match="unsupported"):
        replacement.write(str(path), mode="update")
    assert mf.MeshFile.inspect(str(path)).meshes["mesh"].unsupported_element_types == [
        "PY5"
    ]
    np.testing.assert_allclose(
        mf.MeshFile.read(str(path))["mesh"].fields["pressure"].values()["QUAD4"], [1.0]
    )


def test_med_fixed_width_names_are_rejected(tmp_path):
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))

    long_mesh_path = tmp_path / "long-mesh.med"
    long_mesh = mf.MeshFile()
    long_mesh["m" * 65] = mesh
    with pytest.raises(ValueError, match="64"):
        long_mesh.write(str(long_mesh_path))
    assert not long_mesh_path.exists()

    long_group_mesh = mf.UMesh(coords)
    long_group_mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    long_group_mesh.groups["g" * 81] = {"QUAD4": [0]}
    long_group = mf.MeshFile()
    long_group["mesh"] = long_group_mesh
    long_group_path = tmp_path / "long-group.med"
    with pytest.raises(ValueError, match="80"):
        long_group.write(str(long_group_path))
    assert not long_group_path.exists()


def test_med_malformed_esp_zero_is_rejected(tmp_path):
    h5py = pytest.importorskip("h5py")
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    path = tmp_path / "esp-zero.med"
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(str(path))
    with h5py.File(path, "r+") as handle:
        handle["ENS_MAA/mesh"].attrs["ESP"] = np.int64(0)
    with pytest.raises(ValueError, match=r"ESP|dimension"):
        mf.MeshFile.inspect(str(path))
    with pytest.raises(ValueError, match=r"ESP|dimension"):
        mf.MeshFile.read(str(path))


def test_med_missing_fas_family_does_not_panic_on_rewrite(tmp_path):
    h5py = pytest.importorskip("h5py")
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    mesh.groups["wall"] = {"QUAD4": [0]}
    path = tmp_path / "missing-fas.med"
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(str(path))
    with h5py.File(path, "r+") as handle:
        del handle["FAS/mesh"]

    loaded = mf.MeshFile.read(str(path))
    output = tmp_path / "rewritten.med"
    with pytest.raises(ValueError, match=r"family|FAS"):
        loaded.write(str(output), mode="overwrite")
    assert not output.exists()


@pytest.mark.parametrize("bad_node", [0, 5])
def test_med_connectivity_node_ids_are_bounds_checked(tmp_path, bad_node):
    h5py = pytest.importorskip("h5py")
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    path = tmp_path / f"bad-connectivity-{bad_node}.med"
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(str(path))
    with h5py.File(path, "r+") as handle:
        med_mesh = handle["ENS_MAA/mesh"]
        step = med_mesh[next(iter(med_mesh))]
        nod = step["MAI/QU4/NOD"]
        values = nod[...].copy()
        values[0] = bad_node
        nod[...] = values
    with pytest.raises(ValueError, match=r"node|connectivity|bounds"):
        mf.MeshFile.read(str(path))


@pytest.mark.parametrize(
    ("field_name", "step", "time", "substep"),
    [
        ("T_step_0_time_0_substep_0", 0, 0.0, 0),
        ("T_step_0_time_0_substep_1", 0, 0.0, 1),
        ("T_step_1_time_0_substep_0", 1, 0.0, 0),
        ("T_step_1_time_0_substep_1", 1, 0.0, 1),
    ],
)
def test_med_single_step_series_ambiguous_labels_roundtrip(
    tmp_path, field_name, step, time, substep
):
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    mesh.fields[field_name] = {"QUAD4": np.array([3.0])}
    path = tmp_path / f"{field_name}.med"
    container = mf.MeshFile()
    container["mesh"] = mesh
    container.write(str(path))

    structure = mf.MeshFile.inspect(str(path))
    field = structure.fields["T"]
    assert field.is_series is True
    assert len(field.steps) == 1
    assert field.steps[0].time == pytest.approx(time)
    assert field.steps[0].substep == substep
    loaded = mf.MeshFile.read(str(path))["mesh"]
    assert loaded.time_series["T"].steps() == [step]
    assert loaded.time_series["T"].substeps() == [substep]
    assert loaded.time_series["T"].times() == [time]
    np.testing.assert_allclose(loaded.time_series["T"][0].values()["QUAD4"], [3.0])


def test_med_rejects_non_ascii_names(tmp_path):
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    mesh.groups["café"] = {"QUAD4": [0]}
    path = tmp_path / "non-ascii-group.med"
    container = mf.MeshFile()
    container["mesh"] = mesh
    with pytest.raises(ValueError, match="ASCII"):
        container.write(str(path))
    assert not path.exists()

    ascii_mesh = mf.UMesh(coords)
    ascii_mesh.add_regular_block("QUAD4", np.array([[0, 1, 2, 3]], dtype=np.uintp))
    ascii_mesh.fields["température"] = {"QUAD4": np.array([1.0])}
    field_container = mf.MeshFile()
    field_container["mesh"] = ascii_mesh
    field_path = tmp_path / "non-ascii-field.med"
    with pytest.raises(ValueError, match="ASCII"):
        field_container.write(str(field_path))
    assert not field_path.exists()

    mesh_container = mf.MeshFile()
    mesh_container["mësh"] = ascii_mesh
    mesh_path = tmp_path / "non-ascii-mesh.med"
    with pytest.raises(ValueError, match="ASCII"):
        mesh_container.write(str(mesh_path))
    assert not mesh_path.exists()
