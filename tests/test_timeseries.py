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
    return mesh


@pytest.fixture()
def ts(quad2):
    for t in (0.0, 0.5, 1.0):
        quad2.time_series["T"].add(10.0 + t, time=t)
    return quad2.time_series["T"]


# --- mapping / series creation ---


def test_mapping_empty(quad2):
    assert len(quad2.time_series) == 0
    assert quad2.time_series.keys() == []


def test_add_returns_fieldref(quad2):
    ref = quad2.time_series["T"].add(1.0, time=0.0)
    assert isinstance(ref, mf.FieldRef)
    assert np.allclose(ref.numpy(), 1.0)


def test_step_names_are_encoded(quad2):
    quad2.time_series["T"].add(1.0, time=0.0)
    assert list(quad2.fields.keys()) == ["T_step_0_time_0"]


def test_steps_are_sequential(quad2):
    for i, t in enumerate((0.0, 0.25, 0.5)):
        quad2.time_series["T"].add(i, time=t)
    assert quad2.time_series["T"].steps() == [0, 1, 2]


def test_mapping_iteration(quad2):
    quad2.time_series["T"].add(1.0, time=0.0)
    quad2.time_series["U"].add(2.0, time=0.0)
    ts = quad2.time_series
    assert ts.keys() == ["T", "U"]
    assert set(ts) == {"T", "U"}
    assert "T" in ts and "Z" not in ts
    assert len(ts) == 2
    assert [s.base for s in ts.values()] == ["T", "U"]
    assert [pair[0] for pair in ts.items()] == ["T", "U"]
    assert isinstance(ts["T"], mf.TimeSeries)


def test_missing_series_is_factory(quad2):
    s = quad2.time_series["T"]
    assert isinstance(s, mf.TimeSeries)
    assert len(s) == 0
    assert s.steps() == []
    assert "T" not in quad2.time_series
    s.add(1.0, time=0.0)
    assert "T" in quad2.time_series
    assert np.allclose(s.at(0).numpy().ravel(), 1.0)


def test_static_fields_coexist(quad2):
    quad2.fields["steady"] = 7.0
    quad2.time_series["T"].add(1.0, time=0.0)
    quad2.fields["other"] = 3.0
    assert set(quad2.fields.keys()) == {"steady", "other", "T_step_0_time_0"}
    assert len(quad2.time_series) == 1


# --- accessors ---


def test_base_and_dim(ts):
    assert ts.base == "T"
    assert ts.dim() == 2


def test_times_roundtrip(quad2):
    times = (-1e-5, 1.0 / 3, 0.5)
    for t in times:
        quad2.time_series["T"].add(1.0, time=t)
    assert quad2.time_series["T"].times() == list(times)


def test_add_rejects_decreasing_time(quad2):
    s = quad2.time_series["T"]
    s.add(1.0, time=1.0)
    with pytest.raises(ValueError, match="non-decreasing"):
        s.add(2.0, time=0.5)
    assert s.times() == [1.0]


def test_add_accepts_constant_time(quad2):
    s = quad2.time_series["T"]
    s.add(1.0, time=0.5)
    s.add(2.0, time=0.5)
    assert s.times() == [0.5, 0.5]
    assert s.steps() == [0, 1]


def test_at(ts):
    assert np.allclose(ts.at(0).numpy().ravel(), 10.0)
    assert np.allclose(ts.at(2).numpy().ravel(), 11.0)


def test_at_missing_step_raises(ts):
    with pytest.raises(KeyError):
        ts.at(5)


def test_at_time(ts):
    assert np.allclose(ts.at_time(0.5).numpy().ravel(), 10.5)


def test_at_time_duplicate_returns_lowest_step(quad2):
    quad2.time_series["T"].add(1.0, time=0.5)
    quad2.time_series["T"].add(2.0, time=0.5)
    s = quad2.time_series["T"]
    assert np.allclose(s.at_time(0.5).numpy().ravel(), [1.0, 1.0])


def test_at_time_missing_raises(ts):
    with pytest.raises(KeyError):
        ts.at_time(3.25)


def test_nearest(ts):
    assert np.allclose(ts.nearest(0.4).numpy().ravel(), 10.5)
    assert np.allclose(ts.nearest(-0.2).numpy().ravel(), 10.0)
    assert np.allclose(ts.nearest(3.0).numpy().ravel(), 11.0)


def test_nearest_tie_prefers_lower_step(quad2):
    quad2.time_series["T"].add(1.0, time=0.0)
    quad2.time_series["T"].add(2.0, time=0.4)
    quad2.time_series["T"].add(3.0, time=0.5)
    assert np.allclose(quad2.time_series["T"].nearest(0.45).numpy().ravel(), [2.0, 2.0])


def test_latest(ts):
    assert np.allclose(ts.latest().numpy().ravel(), 11.0)


def test_getitem_int(ts):
    assert np.allclose(ts[1].numpy().ravel(), 10.5)


def test_getitem_float_raises(ts):
    with pytest.raises(TypeError):
        ts[0.8]


def test_getitem_other_type_raises(ts):
    with pytest.raises(TypeError):
        ts["1"]


def test_len_and_contains(ts):
    assert len(ts) == 3
    assert 1 in ts
    assert 7 not in ts


def test_items(ts):
    items = ts.items()
    assert len(items) == 3
    assert items[0][:2] == (0, 0.0)
    assert np.allclose(items[0][2].numpy().ravel(), 10.0)
    assert items[1][:2] == (1, 0.5)
    assert items[2][:2] == (2, 1.0)


def test_iteration(ts):
    refs = list(ts)
    assert len(refs) == 3
    assert refs[0].time == pytest.approx(0.0)
    assert np.allclose(refs[0].numpy().ravel(), 10.0)
    assert [ref.step for ref in refs] == [0, 1, 2]


# --- field metadata ---


def test_fieldref_metadata_plain_field(quad2):
    quad2.fields["temperature"] = 42.0
    ref = quad2.fields["temperature"]
    assert ref.name == "temperature"
    assert ref.base == "temperature"
    assert ref.step is None
    assert ref.time is None
    assert ref.substep is None


def test_fieldref_metadata_step(ts):
    ref = ts.at(1)
    assert ref.name == "T_step_1_time_0.5"
    assert ref.base == "T"
    assert ref.step == 1
    assert ref.time == pytest.approx(0.5)
    assert ref.substep is None


def test_fieldref_metadata_all_access_paths(ts):
    refs = [
        ts.at(1),
        ts.at_time(0.5),
        ts.nearest(0.4),
        ts[1],
    ]
    for ref in refs:
        assert (ref.name, ref.base, ref.step, ref.time) == (
            "T_step_1_time_0.5",
            "T",
            1,
            0.5,
        )

    item = ts.items()[1]
    assert item[:2] == (1, pytest.approx(0.5))
    assert item[2].step == 1
    assert item[2].time == pytest.approx(0.5)

    ref = list(ts)[1]
    assert ref.time == pytest.approx(0.5)
    assert ref.step == 1

    latest = ts.latest()
    assert (latest.name, latest.base, latest.step, latest.time) == (
        "T_step_2_time_1",
        "T",
        2,
        1.0,
    )


def test_fieldref_metadata_from_raw_field_name(quad2):
    for t in (-1e-5, 0.0, 1.0 / 3.0):
        ref = quad2.time_series["T"].add(1.0, time=t)
        raw = quad2.fields[ref.name]
        assert raw.name == ref.name
        assert raw.base == "T"
        assert raw.step == ref.step
        assert raw.time == pytest.approx(t, rel=0.0, abs=0.0)


def test_fieldref_metadata_duplicate_time_steps(quad2):
    a = quad2.time_series["T"].add(1.0, time=0.5)
    b = quad2.time_series["T"].add(2.0, time=0.5)
    assert (a.step, a.time) == (0, 0.5)
    assert (b.step, b.time) == (1, 0.5)


def test_fieldref_metadata_legacy_and_malformed(quad2):
    quad2.fields["T_iter_3_time_0.01"] = 1.0
    legacy = quad2.fields["T_iter_3_time_0.01"]
    assert (legacy.base, legacy.step, legacy.time) == ("T", 3, 0.01)

    quad2.fields["foo_step_x_time_y"] = 1.0
    malformed = quad2.fields["foo_step_x_time_y"]
    assert malformed.base == "foo_step_x_time_y"
    assert malformed.step is None
    assert malformed.time is None


def test_fieldref_metadata_is_name_bound(quad2):
    ref = quad2.time_series["T"].add(1.0, time=0.0)
    quad2.time_series["T"].set_time(0, 2.5)
    assert ref.name == "T_step_0_time_0"
    assert ref.time == pytest.approx(0.0)
    with pytest.raises(KeyError):
        ref.numpy()


def test_fieldref_metadata_substep(quad2):
    ref = quad2.time_series["T"].add(1.0, time=0.0, substep=3)
    assert ref.name == "T_step_0_time_0_substep_3"
    assert ref.base == "T"
    assert ref.step == 0
    assert ref.time == pytest.approx(0.0)
    assert ref.substep == 3
    assert quad2.time_series["T"].substeps() == [3]

    raw = quad2.fields[ref.name]
    assert raw.substep == 3

    quad2.time_series["T"].set_time(0, 0.5)
    assert quad2.time_series["T"].at(0).name == "T_step_0_time_0.5_substep_3"
    assert quad2.time_series["T"].at(0).substep == 3

    quad2.time_series["T"].rename("Q")
    assert quad2.time_series["Q"].at(0).substep == 3
    assert quad2.time_series["Q"].at(0).name == "Q_step_0_time_0.5_substep_3"


def test_append_prepend_insert_and_pop(quad2):
    s = quad2.time_series["T"]
    a = s.append(1.0, time=0.0)
    b = s.append(2.0, time=1.0)
    c = s.prepend(3.0, time=-1.0)
    d = s.insert(0.5, 4.0)
    assert (a.step, b.step, c.step, d.step) == (0, 1, 2, 3)
    assert s.times() == [-1.0, 0.0, 0.5, 1.0]
    assert s.steps() == [2, 0, 3, 1]
    assert np.allclose(s.at(2).numpy().ravel(), 3.0)

    popped = s.pop_back()
    assert np.allclose(popped["QUAD4"], 2.0)
    assert s.times() == [-1.0, 0.0, 0.5]
    popped = s.pop_front()
    assert np.allclose(popped["QUAD4"], 3.0)
    assert s.times() == [0.0, 0.5]
    assert s.steps() == [0, 3]


def test_insert_with_explicit_step_and_substep(quad2):
    s = quad2.time_series["T"]
    ref = s.insert(0.0, 1.0, step=10, substep=1)
    assert (ref.step, ref.substep) == (10, 1)
    ref = s.insert(1.0, 2.0, step=10, substep=2)
    assert (ref.step, ref.substep) == (10, 2)
    assert s.steps() == [10, 10]
    assert s.substeps() == [1, 2]
    with pytest.raises(ValueError, match="already exists"):
        s.insert(2.0, 3.0, step=10, substep=2)


def test_insert_rejects_decreasing_append_and_slice(quad2):
    s = quad2.time_series["T"]
    s.append(1.0, time=0.0)
    s.append(2.0, time=1.0)
    with pytest.raises(ValueError, match="non-decreasing"):
        s.append(3.0, time=0.5)
    with pytest.raises(ValueError, match="non-increasing"):
        s.prepend(3.0, time=0.5)
    with pytest.raises(ValueError, match="finite"):
        s.append(3.0, time=float("nan"))


def test_slice_creates_time_subseries(quad2):
    s = quad2.time_series["T"]
    s.append(1.0, time=0.0, substep=1)
    s.append(2.0, time=0.5, substep=2)
    s.append(3.0, time=1.0, substep=3)

    sub = s.slice("early", 0.0, 0.5)
    assert sub.base == "early"
    assert sub.times() == [0.0, 0.5]
    assert sub.steps() == [0, 1]
    assert sub.substeps() == [1, 2]
    assert np.allclose(sub.at(0).numpy().ravel(), 1.0)
    assert s.times() == [0.0, 0.5, 1.0]

    with pytest.raises(ValueError, match="no steps"):
        s.slice("empty", 2.0, 3.0)
    with pytest.raises(ValueError, match="already exists"):
        s.slice("early", 0.0, 1.0)
    with pytest.raises(ValueError, match="greater"):
        s.slice("bad", 1.0, 0.0)


def test_positional_index_and_label_lookup_are_distinct(quad2):
    s = quad2.time_series["T"]
    s.insert(0.0, 10.0, step=10)
    s.insert(1.0, 20.0, step=20)
    s.insert(0.5, 15.0, step=30)

    assert len(s) == 3
    assert s[0].step == 10
    assert s[1].step == 30
    assert s[2].step == 20
    assert s[-1].step == 20
    assert s[2].time == pytest.approx(1.0)
    assert s.at(20).time == pytest.approx(1.0)
    assert s.index(30) == 1
    assert [ref.step for ref in s] == [10, 30, 20]
    assert [step for step, _, _ in s.items()] == [10, 30, 20]
    with pytest.raises(KeyError):
        s.index(99)
    with pytest.raises(IndexError):
        s[3]
    with pytest.raises(IndexError):
        s[-4]


def test_remove_and_substep_lookup(quad2):
    s = quad2.time_series["T"]
    s.insert(0.0, 1.0, step=10, substep=1)
    s.insert(0.5, 2.0, step=10, substep=2)
    assert s.at(10, substep=2).time == pytest.approx(0.5)
    with pytest.raises(ValueError, match="ambiguous"):
        s.at(10)
    with pytest.raises(ValueError, match="ambiguous"):
        s.index(10)
    assert s.index(10, substep=1) == 0
    with pytest.raises(KeyError):
        s.at(10, substep=3)
    with pytest.raises(ValueError, match="ambiguous"):
        s.set_time(10, 0.25)
    s.set_time(10, 0.25, substep=2)
    assert s.at(10, substep=2).time == pytest.approx(0.25)

    s.remove(10, substep=1)
    assert len(s) == 1
    assert s[0].substep == 2


def test_positional_delitem_and_pop(quad2):
    s = quad2.time_series["T"]
    s.insert(0.0, 1.0, step=10)
    s.insert(1.0, 2.0, step=20)
    s.insert(2.0, 3.0, step=30)

    del s[1]
    assert [ref.step for ref in s] == [10, 30]
    removed = s.pop(0)
    assert np.allclose(removed["QUAD4"], 1.0)
    assert [ref.step for ref in s] == [30]
    with pytest.raises(IndexError):
        del s[2]


def test_prepend_auto_step_never_collides(quad2):
    s = quad2.time_series["T"]
    s.insert(0.0, 1.0, step=10)
    s.insert(1.0, 2.0, step=9)
    ref = s.prepend(3.0, time=-1.0)
    assert ref.step == 11
    assert [(r.step, r.time) for r in s] == [(11, -1.0), (10, 0.0), (9, 1.0)]


def test_prepend_auto_step_at_equal_time_sorts_first(quad2):
    s = quad2.time_series["T"]
    s.insert(0.0, 1.0, step=10)
    s.insert(1.0, 2.0, step=20)
    ref = s.prepend(3.0, time=0.0)
    assert ref.step == 9
    assert [(r.step, r.time) for r in s] == [(9, 0.0), (10, 0.0), (20, 1.0)]
    np.testing.assert_allclose([r.values()["QUAD4"][0] for r in s], [3.0, 1.0, 2.0])


def test_prepend_equal_time_without_free_lower_step_raises(quad2):
    s = quad2.time_series["T"]
    s.insert(0.0, 1.0, step=0)
    with pytest.raises(ValueError, match="no free step label"):
        s.prepend(2.0, time=0.0)


def test_init_with_explicit_step_labels(quad2):
    s = quad2.time_series["T"]
    s.init([0.0, 0.5, 1.0], 2.0, steps=[0, 3, 6])
    assert s.steps() == [0, 3, 6]
    assert s.times() == [0.0, 0.5, 1.0]
    assert s[0].step == 0 and s[2].step == 6
    with pytest.raises(ValueError, match="different number"):
        s.init([0.0, 1.0], 1.0, steps=[0])
    with pytest.raises(ValueError, match="duplicate step"):
        s.init([0.0, 1.0], 1.0, steps=[2, 2])


def test_append_accepts_explicit_step(quad2):
    s = quad2.time_series["T"]
    ref = s.append(1.0, time=0.0, step=7)
    assert ref.step == 7
    with pytest.raises(ValueError, match="already exists"):
        s.append(2.0, time=1.0, step=7)


def test_explicit_steps_must_match_placement_order(quad2):
    s = quad2.time_series["T"]
    s.insert(0.0, 1.0, step=10)
    with pytest.raises(ValueError, match="sort before"):
        s.append(2.0, time=0.0, step=5)
    with pytest.raises(ValueError, match="sort after"):
        s.prepend(2.0, time=0.0, step=20)
    with pytest.raises(ValueError, match="sort after"):
        s.insert(0.0, 2.0, step=5)
    assert s.steps() == [10]


def test_empty_time_series_names_are_rejected(quad2):
    s = quad2.time_series["T"]
    s.add(1.0, time=0.0)
    with pytest.raises(ValueError, match="empty"):
        quad2.time_series[""].add(2.0, time=0.0)
    with pytest.raises(ValueError, match="empty"):
        quad2.time_series[""].init([0.0], 1.0)
    with pytest.raises(ValueError, match="empty"):
        s.slice("")
    with pytest.raises(ValueError, match="empty"):
        s.rename("")
    assert set(quad2.fields.keys()) == {"T_step_0_time_0"}
    assert s.base == "T"


def test_field_rename_preserves_series_shape(quad2):
    quad2.time_series["U"].add({"QUAD4": np.array([[1.0, 2.0], [3.0, 4.0]])}, time=0.0)
    quad2.fields["T_step_0_time_0"] = 1.0
    with pytest.raises(ValueError, match="shape"):
        quad2.fields.rename("T_step_0_time_0", "U_step_1_time_1")
    assert "T_step_0_time_0" in quad2.fields
    assert "U_step_1_time_1" not in quad2.fields


# --- mutation ---


def test_add_appends_new_step(ts):
    ts.add(12.0, time=1.5)
    assert ts.steps() == [0, 1, 2, 3]
    assert ts.times() == [0.0, 0.5, 1.0, 1.5]
    assert np.allclose(ts.latest().numpy().ravel(), 12.0)


def test_add_from_expression(quad2):
    quad2.fields["x"] = 1.0
    quad2.time_series["T"].add(mf.Field("x") * 2, time=0.0)
    assert np.allclose(quad2.time_series["T"].at(0).numpy().ravel(), 2.0)


def test_set_time(ts):
    ts.set_time(1, 0.75)
    assert ts.times() == [0.0, 0.75, 1.0]
    assert np.allclose(ts.at(1).numpy().ravel(), [10.5, 10.5])


def test_set_time_to_existing_collision_raises(quad2):
    quad2.time_series["T"].add(1.0, time=0.5)
    quad2.fields["T_step_0_time_1"] = 5.0
    with pytest.raises(ValueError):
        quad2.time_series["T"].set_time(0, 1.0)


def test_set_time_on_missing_step_raises(ts):
    with pytest.raises(KeyError):
        ts.set_time(9, 0.0)


def test_remove(ts):
    ts.remove(1)
    assert ts.steps() == [0, 2]
    assert ts.times() == [0.0, 1.0]


def test_delitem(ts):
    del ts[0]
    assert ts.steps() == [1, 2]


def test_remove_missing_step_raises(ts):
    with pytest.raises(KeyError):
        ts.remove(7)


def test_rename(ts, quad2):
    ts.rename("Q")
    assert ts.base == "Q"
    assert np.allclose(ts.at(0).numpy().ravel(), 10.0)
    assert sorted(quad2.fields.keys()) == [
        "Q_step_0_time_0",
        "Q_step_1_time_0.5",
        "Q_step_2_time_1",
    ]
    assert "T" not in quad2.fields


def test_rename_updates_mapping(ts, quad2):
    ts.rename("Q")
    assert "Q" in quad2.time_series
    assert "T" not in quad2.time_series
    assert quad2.time_series["Q"].base == ts.base == "Q"


def test_rename_to_existing_series_raises(quad2):
    quad2.time_series["T"].add(1.0, time=0.0)
    quad2.time_series["U"].add(9.0, time=0.0)
    with pytest.raises(ValueError):
        quad2.time_series["T"].rename("U")


def test_rename_to_existing_field_raises(quad2):
    quad2.time_series["T"].add(1.0, time=0.0)
    quad2.fields["U_step_0_time_1"] = 5.0
    with pytest.raises(ValueError):
        quad2.time_series["T"].rename("U")


# --- dimensions and errors ---


def test_dim_conflict_raises(quad2):
    quad2.add_regular_block("SEG2", np.array([[0, 1]], dtype=np.uint))
    quad2.time_series["T"].add(1.0, time=0.0, dim=1)
    with pytest.raises(ValueError):
        quad2.time_series["T"].add(1.0, time=1.0, dim=2)


def test_lower_dim_series(quad2):
    quad2.add_regular_block("SEG2", np.array([[0, 1]], dtype=np.uint))
    quad2.time_series["edge"].add(5.0, time=0.0, dim=1)
    s = quad2.time_series["edge"]
    assert s.dim() == 1
    assert np.allclose(s.at(0).numpy().ravel(), [5.0])
    quad2.time_series["edge"].add(6.0, time=1.0, dim=1)
    assert s.times() == [0.0, 1.0]
    # a full-dimension series can coexist
    quad2.time_series["T"].add(1.0, time=0.0)
    assert quad2.time_series["T"].dim() == 2


def test_dim_on_empty_dimension_raises(quad2):
    with pytest.raises(ValueError):
        quad2.time_series["T"].add(1.0, time=0.0, dim=1)


def test_unknown_expr_field_raises(quad2):
    with pytest.raises(ValueError):
        quad2.time_series["T"].add(mf.Field("nope"), time=0.0)


# --- temporal evaluation ---


def test_interpolate_linear_previous_nearest_and_clamp(quad2):
    s = quad2.time_series["T"]
    s.append(10.0, time=0.0)
    s.append(30.0, time=1.0)

    quad2.fields["mid"] = s.interpolate(0.25)
    assert np.allclose(quad2.fields["mid"].numpy(), 15.0)
    assert np.allclose(quad2.eval(s.interpolate(0.5))["QUAD4"], 20.0)
    assert np.allclose(quad2.eval(s.interpolate(1.0, method="previous"))["QUAD4"], 30.0)
    assert np.allclose(quad2.eval(s.interpolate(0.5, method="previous"))["QUAD4"], 10.0)
    assert np.allclose(quad2.eval(s.interpolate(0.5, method="nearest"))["QUAD4"], 10.0)
    assert np.allclose(quad2.eval(s.interpolate(0.6, method="nearest"))["QUAD4"], 30.0)
    assert np.allclose(
        quad2.eval(s.interpolate(2.0, extrapolate="clamp"))["QUAD4"], 30.0
    )
    with pytest.raises(ValueError, match="outside"):
        s.interpolate(2.0)
    with pytest.raises(ValueError, match="unknown interpolation"):
        s.interpolate(0.5, method="cubic")
    with pytest.raises(ValueError, match="unknown extrapolation"):
        s.interpolate(0.5, extrapolate="zero")


def test_interpolate_method_and_extrapolate_are_keyword_only(quad2):
    s = quad2.time_series["T"]
    s.append(1.0, time=0.0)
    s.append(2.0, time=1.0)
    with pytest.raises(TypeError):
        s.interpolate(0.5, "linear")
    with pytest.raises(TypeError):
        s.interpolate(0.5, "linear", "clamp")


def test_interpolate_rejects_ambiguous_duplicate_time(quad2):
    s = quad2.time_series["T"]
    s.append(1.0, time=0.5)
    s.append(2.0, time=0.5)
    with pytest.raises(ValueError, match="multiple steps"):
        s.interpolate(0.5)


def test_integral_and_mean_over_time(quad2):
    s = quad2.time_series["T"]
    s.append(10.0, time=0.0)
    s.append(30.0, time=1.0)

    assert np.allclose(quad2.eval(s.integral())["QUAD4"], 20.0)
    assert np.allclose(quad2.eval(s.integral(0.25, 0.75))["QUAD4"], 10.0)
    assert np.allclose(quad2.eval(s.mean())["QUAD4"], 20.0)
    assert np.allclose(quad2.eval(s.mean(0.25, 0.75))["QUAD4"], 20.0)
    quad2.fields["T_int"] = s.integral(0.0, 0.5)
    assert np.allclose(quad2.fields["T_int"].numpy(), 7.5)

    with pytest.raises(ValueError, match="zero duration"):
        s.integral(0.5, 0.5)
    with pytest.raises(ValueError, match="greater"):
        s.integral(1.0, 0.0)
    with pytest.raises(ValueError, match="outside"):
        s.integral(0.0, 2.0)


def test_integral_handles_constant_time_substeps(quad2):
    s = quad2.time_series["T"]
    s.append(0.0, time=0.0)
    s.append(2.0, time=0.0, substep=1)
    s.append(4.0, time=1.0)
    # The zero-duration jump is ignored; the segment from the last t=0 sample
    # (2) to the t=1 sample (4) integrates to 3.
    assert np.allclose(quad2.eval(s.integral())["QUAD4"], 3.0)


def test_init_with_expression_and_mf_t(quad2):
    s = quad2.time_series["T"]
    s.append(99.0, time=99.0)
    x = quad2.eval(mf.X)["QUAD4"].ravel()

    s.init([0.0, 1.0, 2.0], mf.T * 10.0 + mf.X, start_step=5)
    assert s.steps() == [5, 6, 7]
    assert s.times() == [0.0, 1.0, 2.0]
    assert s.substeps() == [None, None, None]
    assert "T_step_0_time_99" not in quad2.fields
    assert np.allclose(s.at(5).numpy(), x)
    assert np.allclose(s.at(6).numpy(), 10.0 + x)
    assert np.allclose(s.at(7).numpy(), 20.0 + x)

    s.init([0.0, 0.5], 7.0)
    assert s.steps() == [0, 1]
    assert s.times() == [0.0, 0.5]
    assert np.allclose(s.at(0).numpy(), 7.0)
    assert np.allclose(s.at(1).numpy(), 7.0)

    with pytest.raises(ValueError, match="non-decreasing"):
        s.init([1.0, 0.5], 1.0)
    with pytest.raises(ValueError, match="at least one"):
        s.init([], 1.0)


def test_add_binds_time_symbol(quad2):
    s = quad2.time_series["T"]
    x = quad2.eval(mf.X)["QUAD4"].ravel()
    ref = s.append(mf.T * 10.0 + mf.X, time=3.0)
    assert np.allclose(ref.numpy(), 30.0 + x)
    ref = s.insert(4.0, mf.T * 2.0 + mf.X)
    assert np.allclose(ref.numpy(), 8.0 + x)


def test_mf_t_broadcasts_over_multi_component_fields(quad2):
    values = np.arange(6.0).reshape(2, 3)
    quad2.fields["V"] = {"QUAD4": values}
    s = quad2.time_series["S"]
    s.init([0.0, 1.0], mf.T * mf.Field("V"))
    np.testing.assert_allclose(s.at(0).values()["QUAD4"], np.zeros((2, 3)))
    np.testing.assert_allclose(s.at(1).values()["QUAD4"], values)


def test_mf_t_is_scalar_with_vector_and_scalar_fields(quad2):
    values = np.arange(4.0).reshape(2, 2)
    scalar_values = np.array([2.0, 3.0])
    quad2.fields["V"] = {"QUAD4": values}
    quad2.fields["S"] = {"QUAD4": scalar_values}

    vec = quad2.time_series["A"].add(mf.T * mf.Field("V"), time=2.0)
    assert vec.values()["QUAD4"].shape == (2, 2)
    np.testing.assert_allclose(vec.values()["QUAD4"], 2.0 * values)

    vec_add = quad2.time_series["B"].add(mf.T + mf.Field("V"), time=3.0)
    assert vec_add.values()["QUAD4"].shape == (2, 2)
    np.testing.assert_allclose(vec_add.values()["QUAD4"], 3.0 + values)

    scalar = quad2.time_series["C"].add(mf.T * mf.Field("S"), time=4.0)
    assert scalar.values()["QUAD4"].shape == (2,)
    np.testing.assert_allclose(scalar.values()["QUAD4"], 4.0 * scalar_values)

    alone = quad2.time_series["D"].add(mf.T, time=5.0)
    assert alone.values()["QUAD4"].shape == (2,)
    np.testing.assert_allclose(alone.values()["QUAD4"], [5.0, 5.0])

    quad2.time_series["E"].init([0.0, 1.0], mf.T * mf.Field("V"))
    for ref, factor in zip(quad2.time_series["E"], [0.0, 1.0], strict=True):
        assert ref.values()["QUAD4"].shape == (2, 2)
        np.testing.assert_allclose(ref.values()["QUAD4"], factor * values)


def test_mf_t_requires_time_context(quad2):
    quad2.fields["T"] = 1.0
    with pytest.raises(ValueError, match=r"mf\.T"):
        quad2.eval(mf.T)
    with pytest.raises(ValueError, match=r"mf\.T"):
        quad2.fields["bad"] = mf.T
    with pytest.raises(ValueError, match=r"mf\.T"):
        quad2.select(mf.T > 1.0)
    with pytest.raises(ValueError, match=r"mf\.T"):
        quad2.fields["T"][mf.T > 1.0]


def test_time_series_rejects_shape_changes_on_part_of_steps(quad2):
    s = quad2.time_series["T"]
    s.add(1.0, time=0.0)
    with pytest.raises(ValueError, match="shape"):
        s.add(np.array([[1.0, 2.0], [3.0, 4.0]]), time=1.0)
    with pytest.raises(ValueError, match="shape"):
        s.insert(1.0, {"QUAD4": np.array([[1.0, 2.0], [3.0, 4.0]])})
    with pytest.raises(ValueError, match="shape"):
        quad2.fields["T_step_1_time_1"] = {"QUAD4": np.array([[1.0, 2.0], [3.0, 4.0]])}
    assert s.steps() == [0]
    assert set(quad2.fields.keys()) == {"T_step_0_time_0"}

    # Replacing the whole series via init may change the common shape.
    s.init([0.0, 1.0], np.array([[1.0, 2.0], [3.0, 4.0]]))
    assert all(ref.values()["QUAD4"].shape == (2, 2) for ref in s)
    with pytest.raises(ValueError, match="shape"):
        s.add(7.0, time=2.0)


@pytest.mark.parametrize("query", [float("nan"), float("inf"), float("-inf")])
def test_nearest_rejects_nonfinite_queries(quad2, query):
    quad2.time_series["T"].add(1.0, time=0.0)
    with pytest.raises(ValueError, match="finite"):
        quad2.time_series["T"].nearest(query)


def test_signed_zero_times_keep_append_and_prepend_order(quad2):
    s = quad2.time_series["T"]
    s.append(1.0, time=0.0)
    s.append(2.0, time=-0.0)
    assert [ref.step for ref in s] == [0, 1]
    assert s.steps() == [0, 1]
    np.testing.assert_allclose([ref.numpy()[0] for ref in s], [1.0, 2.0])

    u = quad2.time_series["U"]
    u.insert(-0.0, 1.0, step=10)
    added = u.prepend(2.0, time=0.0)
    assert added.step == 9
    assert [ref.step for ref in u] == [9, 10]
    np.testing.assert_allclose([ref.numpy()[0] for ref in u], [2.0, 1.0])
