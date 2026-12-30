import numpy as np
import pytest

import mefikit as mf

COORDS = np.array(
    [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [2.0, 0.0], [2.0, 1.0]]
)
BLOCK = np.array([[0, 1, 2, 3], [1, 4, 5, 2]], dtype=np.uint)


@pytest.fixture()
def quad2():
    mesh = mf.UMesh(COORDS.copy())
    mesh.add_regular_block("QUAD4", BLOCK.copy())
    mesh.set_field("T", {"QUAD4": np.array([[10.0], [20.0]])})
    return mesh


@pytest.fixture()
def quad3():
    coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
        ]
    )
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("QUAD4", np.array([[0, 1, 3, 2]], dtype=np.uint))
    return mesh


# --- creation ---


def test_create_field_from_float(quad2):
    quad2.fields["Z"] = 0.5
    vals = quad2.fields["Z"].values()["QUAD4"]
    assert vals.shape == (2,)
    assert np.allclose(vals, 0.5)


def test_create_field_from_array_1d(quad2):
    quad2.fields["Z"] = np.array([1.0, 2.0])
    assert np.allclose(quad2.fields["Z"].values()["QUAD4"], [1.0, 2.0])


def test_create_field_from_array_2d(quad2):
    quad2.fields["Z"] = np.array([[1.0], [2.0]])
    assert np.allclose(quad2.fields["Z"].values()["QUAD4"], [[1.0], [2.0]])


def test_create_field_from_per_block_dict(quad2):
    quad2.fields["Z"] = {"QUAD4": np.array([[3.0], [4.0]])}
    assert np.allclose(quad2.fields["Z"].values()["QUAD4"], [[3.0], [4.0]])


def test_create_field_from_field_expr(quad2):
    quad2.fields["T2"] = mf.Field("T") * 2
    assert np.allclose(quad2.fields["T2"].values()["QUAD4"].ravel(), [20.0, 40.0])


def test_create_field_from_field_name(quad2):
    quad2.fields["copy"] = "T"
    assert np.allclose(quad2.fields["copy"].values()["QUAD4"].ravel(), [10.0, 20.0])


def test_create_field_from_unknown_name_raises(quad2):
    with pytest.raises(ValueError):
        quad2.fields["X"] = "nope"


# --- mapping protocol ---


def test_fields_mapping_protocol(quad2):
    assert quad2.fields.keys() == ["T"]
    assert list(quad2.fields.keys()) == ["T"]
    assert list(iter(quad2.fields)) == ["T"]
    assert len(quad2.fields) == 1
    assert "T" in quad2.fields
    assert "nope" not in quad2.fields


def test_fields_to_dict_matches_values(quad2):
    exported = quad2.fields.to_dict()
    assert set(exported) == {"T"}
    ref = quad2.fields["T"]
    for etype, arr in ref.values().items():
        assert np.array_equal(exported["T"][etype], arr)


def test_rename_missing_raises(quad2):
    with pytest.raises(KeyError):
        quad2.fields.rename("nope", "X")


def test_rename_collision_raises(quad2):
    with pytest.raises(ValueError):
        quad2.fields.rename("T", "T")


def test_delete_missing_raises(quad2):
    with pytest.raises(KeyError):
        del quad2.fields["nope"]


# --- field handle ---


def test_ref_metadata(quad2):
    ref = quad2.fields["T"]
    assert tuple(ref.shape) == (1,)
    assert ref.dimension() == 2
    assert len(ref) == 2


def test_ref_values_and_numpy_agree(quad2):
    ref = quad2.fields["T"]
    assert np.array_equal(np.asarray(ref.numpy()), ref.values()["QUAD4"])


def test_getitem_gathers_rows(quad2):
    got = quad2.fields["T"][{"QUAD4": [1]}]
    assert np.allclose(got["QUAD4"], [[20.0]])


def test_setitem_wildcards(quad2):
    quad2.fields["T"][...] = 7.0
    assert np.allclose(quad2.fields["T"].values()["QUAD4"], [[7.0], [7.0]])
    quad2.fields["T"][:] = 9.0
    assert np.allclose(quad2.fields["T"].values()["QUAD4"], [[9.0], [9.0]])


def test_setitem_with_selection(quad2):
    quad2.fields["T"][mf.sel.ids({"QUAD4": [0]})] = 42.0
    assert np.allclose(quad2.fields["T"].values()["QUAD4"].ravel(), [42.0, 20.0])


def test_setitem_with_field_expr_rhs(quad2):
    quad2.fields["T"][...] = mf.Field("T") + 1
    assert np.allclose(quad2.fields["T"].values()["QUAD4"].ravel(), [11.0, 21.0])


def test_setitem_with_field_name_rhs(quad2):
    quad2.fields["T"][...] = "T"
    assert np.allclose(quad2.fields["T"].values()["QUAD4"].ravel(), [10.0, 20.0])
    quad2.fields["T"][{"QUAD4": [0]}] = "T"
    assert np.allclose(quad2.fields["T"].values()["QUAD4"].ravel(), [10.0, 20.0])


def test_setitem_unknown_name_raises(quad2):
    with pytest.raises(ValueError):
        quad2.fields["T"][...] = "nope"


def test_setitem_row_order_regression(quad2):
    quad2.fields["T"][{"QUAD4": [1, 0]}] = np.array([[30.0], [40.0]])
    assert np.allclose(quad2.fields["T"].values()["QUAD4"].ravel(), [40.0, 30.0])


def test_setitem_per_block_rhs(quad2):
    quad2.fields["T"][{"QUAD4": [0]}] = {"QUAD4": np.array([[5.0]])}
    assert np.allclose(quad2.fields["T"].values()["QUAD4"].ravel(), [5.0, 20.0])


def test_ref_reductions(quad2):
    ref = quad2.fields["T"]
    v = np.array([10.0, 20.0])
    assert np.allclose(ref.min(), v.min())
    assert np.allclose(ref.max(), v.max())
    assert np.allclose(ref.sum(), v.sum())
    assert np.allclose(ref.mean(), v.mean())
    assert np.allclose(ref.var(), v.var())
    assert np.allclose(ref.var(ddof=1), v.var(ddof=1))
    assert np.allclose(ref.std(ddof=1), v.std(ddof=1))


def test_ref_integral(quad2):
    # both quads have measure 1.0 -> integral(T) = 10 * 1 + 20 * 1
    assert np.allclose(quad2.fields["T"].integral(), 30.0)


# --- lazy selections ---


def test_select_ids_len_repr(quad2):
    result = quad2.select(mf.sel.rect([0.5, -1.0], [3.0, 2.0]))
    ids = dict(result.ids())
    assert ids["QUAD4"].tolist() == [0, 1]
    assert len(result) == 2
    assert repr(result)


def test_select_reductions(quad2):
    result = quad2.select(mf.sel.rect([0.5, -1.0], [3.0, 2.0]))
    assert np.allclose(result.min("T"), [10.0])
    assert np.allclose(result.mean(mf.Field("T") * 2), [30.0])
    assert np.allclose(result.sum("T"), [30.0])
    assert np.allclose(result.var(mf.Field("T"), 1), [50.0])
    assert np.allclose(result.std(mf.Field("T"), 1), [np.sqrt(50.0)])


def test_select_unknown_field_raises(quad2):
    result = quad2.select(mf.sel.all())
    with pytest.raises(ValueError):
        result.mean("nope")
    with pytest.raises(ValueError):
        result.integral("nope")


def test_select_integral(quad2):
    result = quad2.select(mf.sel.ids({"QUAD4": [1]}))
    assert np.allclose(result.integral("T"), 20.0)


def test_select_to_mesh_fields(quad2):
    result = quad2.select(mf.sel.rect([0.5, -1.0], [3.0, 2.0]))
    bare = result.to_mesh(with_fields=False)
    assert bare.num_elements() == 2
    assert bare.fields.keys() == []
    carried = result.to_mesh()
    assert carried.fields.keys() == ["T"]
    assert np.allclose(carried.fields["T"].values()["QUAD4"].ravel(), [10.0, 20.0])


def test_sel_all(quad2):
    assert len(quad2.select(mf.sel.all())) == 2


def test_select_reductions_on_polyhedra():
    # PHED connectivity contains usize::MAX face separators: reductions must ignore them
    # instead of indexing the coordinate array with them.
    mesh = mf.build_cmesh([0.0, 1.0, 2.0], [0.0, 1.0], [0.0, 1.0]).polyze()
    assert set(mesh.block_types()) == {"PHED"}
    result = mesh.select(mf.sel.all())
    assert np.allclose(result.mean(mf.X), 1.0)
    assert np.allclose(result.mean(mf.Y), 0.5)
    assert np.allclose(result.mean(mf.Z), 0.5)


def test_select_reductions_on_mixed_poly_mesh():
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
            [2.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
        ]
    )
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("HEX8", np.array([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.uintp))
    mesh.add_regular_block("QUAD4", np.array([[1, 8, 9, 2]], dtype=np.uintp))
    mesh.add_regular_block("SEG2", np.array([[8, 9]], dtype=np.uintp))
    poly = mesh.polyze()
    assert set(poly.block_types()) == {"PLINE", "PGON", "PHED"}
    # Reductions use the topological dimension (3D here), i.e. the PHED block.
    assert np.allclose(poly.select(mf.sel.all()).mean(mf.X), 0.5)


# --- expressions: pow / index ---


def test_field_pow_eval(quad2):
    quad2.fields["P"] = mf.Field("T") ** 2
    assert np.allclose(quad2.fields["P"].values()["QUAD4"].ravel(), [100.0, 400.0])


def test_field_getitem_selects_component(quad2):
    # T is a [n, 1] field; selecting component 0 yields a [n] field.
    quad2.set_field("V", {"QUAD4": np.array([[1.0, 2.0], [3.0, 4.0]])})
    quad2.fields["v0"] = mf.Field("V")[0]
    assert np.allclose(quad2.fields["v0"].values()["QUAD4"].ravel(), [1.0, 3.0])


def test_constant_vector_broadcast_is_right_aligned_with_matching_element_count():
    mesh = mf.build_cmesh([0.0, 1.0, 2.0, 3.0], [0.0, 1.0])
    values = np.arange(9.0).reshape(3, 3)
    mesh.fields["V"] = {"QUAD4": values}
    result = mesh.eval(mf.Field("V") + np.array([10.0, 20.0, 30.0]))["QUAD4"]
    assert result.shape == (3, 3)
    np.testing.assert_allclose(result, values + np.array([10.0, 20.0, 30.0]))


# --- expressions: matmul / dot ---


def test_field_matmul_vector_dot(quad2):
    # [n, 3] @ [3] -> [n, 1]
    quad2.set_field("W", {"QUAD4": np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])})
    quad2.fields["d"] = mf.Field("W").dot([1.0, 2.0, 3.0])
    assert np.allclose(quad2.fields["d"].values()["QUAD4"].ravel(), [14.0, 32.0])


def test_field_matmul_matrix_times_matrix(quad2):
    ident = np.eye(3)
    quad2.set_field("M", {"QUAD4": np.tile(ident, (2, 1, 1))})
    quad2.fields["prod"] = mf.Field("M") @ mf.Field("M")
    out = quad2.fields["prod"].values()["QUAD4"]
    assert out.shape == (2, 3, 3)
    assert np.allclose(out, np.tile(ident, (2, 1, 1)))


# --- surface normals ---


def test_normal_module_fields(quad3):
    quad3.fields["n"] = mf.Normal
    n = quad3.fields["n"].values()["QUAD4"]
    assert n.shape == (1, 3)
    assert np.allclose(n, [[0.0, 0.0, 1.0]])

    quad3.fields["nz"] = mf.Nz
    assert np.allclose(quad3.fields["nz"].values()["QUAD4"].ravel(), [1.0])


def test_normal_component_expression(quad3):
    quad3.fields["nx"] = mf.Nx
    quad3.fields["ny"] = mf.Ny
    assert np.allclose(quad3.fields["nx"].values()["QUAD4"].ravel(), [0.0])
    assert np.allclose(quad3.fields["ny"].values()["QUAD4"].ravel(), [0.0])


def test_normal_on_boundary_not_volume():
    # A mesh holding both a HEX8 volume and a QUAD4 boundary face must yield normals
    # on the QUAD4 (space_dim - 1) block, never on the HEX8 volume.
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
    mesh.add_regular_block("HEX8", np.array([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.uint))
    mesh.add_regular_block("QUAD4", np.array([[4, 5, 6, 7]], dtype=np.uint))

    mesh.fields["n"] = mf.Normal
    values = mesh.fields["n"].values()
    assert "HEX8" not in values
    assert np.allclose(values["QUAD4"], [[0.0, 0.0, 1.0]])

    mesh.fields["nz"] = mf.Nz
    assert "HEX8" not in mesh.fields["nz"].values()
    assert np.allclose(mesh.fields["nz"].values()["QUAD4"].ravel(), [1.0])


def hex_quad_mesh():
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
            [0.0, 0.0, 2.0],
        ]
    )
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("HEX8", np.array([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.uint))
    mesh.add_regular_block("QUAD4", np.array([[4, 5, 6, 7]], dtype=np.uint))
    return mesh


def test_normal_times_boundary_field_infers_dim():
    # Normal combined with a field stored on the QUAD4 boundary must infer the
    # hypersurface dimension (space_dim - 1) and evaluate both on QUAD4.
    mesh = hex_quad_mesh()
    mesh.fields["quad_val"] = {"QUAD4": np.array([2.0])}
    mesh.fields["flux"] = mf.Normal * mf.Field("quad_val")
    values = mesh.fields["flux"].values()
    assert "HEX8" not in values
    assert np.allclose(values["QUAD4"], [[0.0, 0.0, 2.0]])


def test_normal_times_volume_field_mixed_dim_errors():
    # Normal (hypersurface) combined with a volume field cannot be evaluated at a single
    # dimension, so assigning must raise.
    mesh = hex_quad_mesh()
    mesh.fields["vol_val"] = {"HEX8": np.array([3.0])}
    with pytest.raises(BaseException, match="cannot infer a single target dimension"):
        mesh.fields["flux"] = mf.Normal * mf.Field("vol_val")


def test_eval_explicit_dim_is_strict():
    # An explicit dim=2 targets the QUAD4 block strictly.
    mesh = hex_quad_mesh()
    mesh.fields["quad_val"] = {"QUAD4": np.array([2.0])}
    res = mesh.eval(mf.Nz * mf.Field("quad_val"), dim=2)
    assert "QUAD4" in res and "HEX8" not in res
    assert np.allclose(res["QUAD4"].ravel(), [2.0])


def test_select_normal_infers_hypersurface_dim():
    # `mesh.select(mf.Nz > 0.9)` infers the hypersurface dim (space_dim - 1 = 2)
    # and selects the QUAD4 boundary face only, not the HEX8 volume.
    mesh = hex_quad_mesh()
    result = mesh.select(mf.Nz > 0.9)
    ids = dict(result.ids())
    assert "QUAD4" in ids and "HEX8" not in ids
    assert np.allclose(ids["QUAD4"].ravel(), [0])


def test_select_normal_explicit_dim_is_strict():
    # An explicit dim=2 selects strictly on the QUAD4 block.
    mesh = hex_quad_mesh()
    result = mesh.select(mf.Nz > 0.9, dim=2)
    ids = dict(result.ids())
    assert "QUAD4" in ids and "HEX8" not in ids
    assert np.allclose(ids["QUAD4"].ravel(), [0])


def test_select_volume_field_stays_on_hex8():
    # A volume-field comparison (no normal) keeps the top-dim element scope.
    mesh = hex_quad_mesh()
    mesh.fields["vol_val"] = {"HEX8": np.array([1.0])}
    result = mesh.select(mf.Field("vol_val") > 0.5)
    ids = dict(result.ids())
    assert "HEX8" in ids and "QUAD4" not in ids
    assert np.allclose(ids["HEX8"].ravel(), [0])


def test_group_to_mesh_carries_fields(quad2):
    quad2.groups["g"] = mf.sel.all()
    submesh = quad2.groups["g"].to_mesh()
    assert submesh.fields.keys() == ["T"]
    assert np.allclose(submesh.fields["T"].values()["QUAD4"].ravel(), [10.0, 20.0])
    bare = quad2.groups["g"].to_mesh(with_fields=False)
    assert bare.fields.keys() == []
    assert bare.num_elements() == 2


# --- node fields ---


def _unused_coords_mesh():
    mesh = mf.UMesh(
        np.array(
            [
                [10.0, 10.0],
                [0.0, 0.0],
                [20.0, 20.0],
                [1.0, 0.0],
                [1.0, 1.0],
                [0.0, 1.0],
            ]
        )
    )
    mesh.add_regular_block("TRI3", np.array([[1, 3, 4]], dtype=np.uint))
    return mesh


def test_node_support_is_used_nodes():
    mesh = _unused_coords_mesh()
    mesh.node_fields["T"] = np.array([2.0, 4.0, 5.0])

    assert np.array_equal(mesh.used_nodes(), [1, 3, 4])
    assert np.array_equal(mesh.node_block_ids(), [1, 3, 4])
    assert np.array_equal(mesh.node_fields["T"].numpy(), [2.0, 4.0, 5.0])

    del mesh.node_fields["T"]
    assert mesh.node_block_ids() is None
    assert mesh.node_fields.keys() == []


def test_node_fields_are_scattered_for_pyvista():
    mesh = _unused_coords_mesh()
    mesh.node_fields["T"] = np.array([2.0, 4.0, 5.0])

    ug = mesh.to_pyvista()
    values = np.asarray(ug.point_data["T"])
    assert np.isnan(values[[0, 2, 5]]).all()
    assert np.allclose(values[[1, 3, 4]], [2.0, 4.0, 5.0])


def test_node_fields_are_not_element_selectors():
    mesh = _unused_coords_mesh()
    mesh.node_fields["T"] = np.array([2.0, 4.0, 5.0])

    with pytest.raises(ValueError, match="node field"):
        mesh.select(mf.Field("T") > 1.0)
    with pytest.raises(ValueError, match="node field"):
        mesh.groups["g"] = mf.Field("T") > 1.0


def test_node_field_rename_rejects_empty_name_without_dropping_field():
    mesh = _unused_coords_mesh()
    mesh.node_fields["T"] = np.array([2.0, 4.0, 5.0])

    with pytest.raises(ValueError):
        mesh.node_fields.rename("T", "")

    assert "T" in mesh.node_fields
    assert np.allclose(mesh.node_fields["T"].numpy(), [2.0, 4.0, 5.0])


def test_topology_mutation_keeps_or_drops_node_support():
    mesh = _unused_coords_mesh()
    mesh.node_fields["T"] = np.array([2.0, 4.0, 5.0])

    # A lower-dimensional block using supported nodes keeps the fields.
    mesh.add_regular_block("SEG2", np.array([[1, 3]], dtype=np.uint))
    assert np.array_equal(mesh.node_block_ids(), [1, 3, 4])
    assert np.allclose(mesh.node_fields["T"].numpy(), [2.0, 4.0, 5.0])

    # A block using a new node has no value for it: support is dropped.
    mesh.add_regular_block("SEG2", np.array([[0, 5]], dtype=np.uint))
    assert mesh.node_block_ids() is None


def test_extract_filters_node_support():
    mesh = mf.UMesh(
        np.array(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [1.0, 1.0],
                [0.0, 1.0],
                [2.0, 0.0],
                [2.0, 1.0],
            ]
        )
    )
    mesh.add_regular_block(
        "QUAD4", np.array([[0, 1, 2, 3], [1, 4, 5, 2]], dtype=np.uint)
    )
    mesh.node_fields["T"] = np.arange(6.0)
    mesh.groups["second"] = {"QUAD4": np.array([1], dtype=np.uint)}

    extracted = mesh.groups["second"].to_mesh()
    assert np.array_equal(extracted.node_block_ids(), [1, 2, 4, 5])
    assert np.array_equal(extracted.node_fields["T"].numpy(), [1.0, 2.0, 4.0, 5.0])

    bare = mesh.groups["second"].to_mesh(with_fields=False)
    assert bare.node_block_ids() is None


def test_node_field_reference_and_expression_api():
    mesh = _unused_coords_mesh()
    mesh.node_fields["T"] = np.array([2.0, 4.0, 5.0])

    ref = mesh.node_fields["T"]
    assert np.allclose(ref.numpy(), [2.0, 4.0, 5.0])
    assert np.array_equal(ref.node_ids, [1, 3, 4])
    assert ref.shape == (1,)
    assert len(ref) == 3
    assert ref.mean() == pytest.approx(11.0 / 3.0)

    # `mesh.eval` stays element-only; node fields must use `eval_node`.
    with pytest.raises(ValueError, match="node field"):
        mesh.eval(mf.Field("T"))
    with pytest.raises(ValueError, match="node field"):
        mesh.eval_update("bad", mf.Field("T"))

    # Ordinary mf.Field expressions are evaluated on the node support.
    mesh.node_fields["doubled"] = mf.Field("T") * 2.0
    mesh.node_fields["shifted"] = mf.Field("T") + mf.X
    mesh.node_fields["norm"] = mf.Field("T").abs()
    assert np.allclose(mesh.node_fields["doubled"].numpy(), [4.0, 8.0, 10.0])
    assert np.allclose(mesh.node_fields["shifted"].numpy(), [2.0, 5.0, 6.0])
    assert np.allclose(mesh.node_fields["norm"].numpy(), [2.0, 4.0, 5.0])

    assert np.allclose(mesh.eval_node(mf.Field("T") * 2.0), [4.0, 8.0, 10.0])
    mesh.eval_update_node("squared", mf.Field("T").square())
    assert np.allclose(mesh.node_fields["squared"].numpy(), [4.0, 16.0, 25.0])

    mesh.node_fields["copy_ref"] = mesh.node_fields["T"]
    mesh.node_fields["copy_name"] = "T"
    mesh.node_fields["constant"] = 7.0
    mesh.node_fields["int_list"] = [2, 4, 5]
    mesh.node_fields["float32"] = np.array([2.0, 4.0, 5.0], dtype=np.float32)
    assert np.allclose(mesh.node_fields["copy_ref"].numpy(), [2.0, 4.0, 5.0])
    assert np.allclose(mesh.node_fields["copy_name"].numpy(), [2.0, 4.0, 5.0])
    assert np.allclose(mesh.node_fields["constant"].numpy(), [7.0, 7.0, 7.0])
    assert np.allclose(mesh.node_fields["int_list"].numpy(), [2.0, 4.0, 5.0])
    assert np.allclose(mesh.node_fields["float32"].numpy(), [2.0, 4.0, 5.0])

    other = _unused_coords_mesh()
    other.node_fields["T"] = np.array([20.0, 40.0, 50.0])
    mesh.node_fields["copied"] = other.node_fields["T"]
    assert np.allclose(mesh.node_fields["copied"].numpy(), [20.0, 40.0, 50.0])

    different_support = mf.build_cmesh(
        np.linspace(0.0, 1.0, 2), np.linspace(0.0, 1.0, 2)
    )
    different_support.node_fields["T"] = np.ones(different_support.num_nodes())
    with pytest.raises(ValueError, match="another mesh"):
        mesh.node_fields["bad"] = different_support.node_fields["T"]

    values = mesh.node_fields.values()
    assert all(isinstance(value, mf.NodeFieldRef) for value in values)
    exported = mesh.node_fields.to_dict()
    assert np.allclose(exported["T"], [2.0, 4.0, 5.0])


def test_node_fields_rename_validates_time_series_shape(quad2):
    quad2.node_fields["N_step_0_time_0"] = np.ones(6)
    quad2.node_fields["P"] = np.ones((6, 2))
    with pytest.raises(ValueError, match="shape"):
        quad2.node_fields.rename("P", "N_step_1_time_1")
    assert "P" in quad2.node_fields
    assert "N_step_1_time_1" not in quad2.node_fields


def test_node_field_cross_mesh_copy_validates_time_series_shape():
    source = mf.UMesh(COORDS.copy())
    source.add_regular_block("QUAD4", BLOCK.copy())
    source.node_fields["P"] = np.ones((6, 2))

    target = mf.UMesh(COORDS.copy())
    target.add_regular_block("QUAD4", BLOCK.copy())
    target.node_fields["N_step_0_time_0"] = np.ones(6)

    with pytest.raises(ValueError, match="shape"):
        target.node_fields["N_step_1_time_1"] = source.node_fields["P"]
    assert "N_step_1_time_1" not in target.node_fields


def test_field_aware_broadcast_between_element_fields(quad2):
    scalar = np.array([2.0, 3.0])
    vector = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    quad2.fields["S"] = {"QUAD4": scalar}
    quad2.fields["V"] = {"QUAD4": vector}
    result = quad2.eval(mf.Field("S") * mf.Field("V"))["QUAD4"]
    assert result.shape == (2, 3)
    np.testing.assert_allclose(result, scalar[:, None] * vector)

    column = np.array([[2.5], [4.5]])
    quad2.fields["C"] = {"QUAD4": column}
    x = quad2.eval(mf.X)["QUAD4"]
    moved = quad2.eval(mf.Field("C") + mf.X)["QUAD4"]
    assert moved.shape == (2, 1)
    np.testing.assert_allclose(moved, column + x[:, None])


def test_time_series_materializes_constant_array_results(quad2):
    ref = quad2.time_series["T"].add(mf.T * np.array([1.0, 2.0, 3.0]), time=2.0)
    values = ref.values()["QUAD4"]
    assert values.shape == (2, 3)
    np.testing.assert_allclose(values, [[2.0, 4.0, 6.0], [2.0, 4.0, 6.0]])


def test_invalid_field_expressions_raise_value_error(quad2):
    quad2.fields["A"] = {"QUAD4": np.ones((2, 2))}
    quad2.fields["B"] = {"QUAD4": np.ones((2, 3))}
    with pytest.raises(ValueError, match="incompatible shapes"):
        quad2.eval(mf.Field("A") + mf.Field("B"))
    with pytest.raises(ValueError, match="incompatible shapes"):
        quad2.select(mf.Field("A") > mf.Field("B")).ids()
    with pytest.raises(ValueError, match="out of bounds"):
        quad2.eval(mf.Field("A")[5])


def test_index_rejects_scalar_fields_and_scalar_time_expressions(quad2):
    quad2.fields["S"] = {"QUAD4": np.array([2.0, 3.0])}
    with pytest.raises(BaseException, match=r"scalar|component"):
        quad2.eval(mf.Field("S")[0])
    with pytest.raises(BaseException, match=r"scalar|index"):
        quad2.time_series["T"].add(mf.T[99], time=1.0)


def test_per_block_assignment_rejects_unknown_element_type(quad2):
    with pytest.raises(ValueError, match=r"TRI3|no .* block"):
        quad2.fields["bad"] = {
            "QUAD4": np.array([1.0, 2.0]),
            "TRI3": np.array([1.0]),
        }
    assert "bad" not in quad2.fields


def test_field_setitem_per_block_validates_shape_and_coverage(quad2):
    with pytest.raises(ValueError, match=r"shape|trailing|component"):
        quad2.fields["T"][{"QUAD4": [0]}] = {"QUAD4": np.array([[5.0, 6.0]])}
    np.testing.assert_allclose(quad2.fields["T"].values()["QUAD4"], [[10.0], [20.0]])

    mesh = mf.UMesh(COORDS.copy())
    mesh.add_regular_block("QUAD4", BLOCK.copy())
    mesh.add_regular_block("TRI3", np.array([[0, 1, 4]], dtype=np.uintp))
    mesh.fields["T"] = {
        "QUAD4": np.array([1.0, 2.0]),
        "TRI3": np.array([3.0]),
    }
    selector = mf.sel.ids({"QUAD4": [0], "TRI3": [0]})
    with pytest.raises(ValueError, match=r"TRI3|cover|missing"):
        mesh.fields["T"][selector] = {"QUAD4": np.array([5.0])}
    np.testing.assert_allclose(mesh.fields["T"].values()["QUAD4"], [1.0, 2.0])
    np.testing.assert_allclose(mesh.fields["T"].values()["TRI3"], [3.0])


def test_eval_update_validates_time_series_shape(quad2):
    quad2.time_series["S"].add(1.0, time=0.0)
    quad2.fields["V"] = {"QUAD4": np.array([[1.0, 2.0], [3.0, 4.0]])}
    with pytest.raises(ValueError, match="shape"):
        quad2.eval_update("S_step_1_time_1", mf.Field("V"))
    assert quad2.time_series["S"].times() == [0.0]
    assert "S_step_1_time_1" not in quad2.fields


def test_umesh_set_field_validates_time_series_shape(quad2):
    quad2.time_series["S"].add(1.0, time=0.0)
    with pytest.raises(ValueError, match="shape"):
        quad2.set_field(
            "S_step_1_time_1",
            {"QUAD4": np.array([[1.0, 2.0], [3.0, 4.0]])},
        )
    assert quad2.time_series["S"].times() == [0.0]
    assert "S_step_1_time_1" not in quad2.fields
