"""Composite-boxel geometry with body labels (format version 2, N phases) and its checks.

A body is a geometric region (a ply) and carries a phase (its material card) through
``body_phase``; there are ``n_phases = max(body_phase) + 1`` phases, any number up to
``MAX_PHASES``. The pair table holds the phase pairs that occur (same-phase pairs included),
sorted; runtime ids follow from it: pure phase ``p`` is ``p``, multiphase ``n_phases``, pair code
``k`` is ``n_phases + 1 + k``. Every pair element records its two bodies. Two bodies touching on
an element face with no pair element between them are refused unless ``allow_face_bonds``.
"""

from __future__ import annotations

import numpy as np
import pytest

from tiprpo.pre.microstructure.composite_boxel_bundle import (
    KIND_MULTIPHASE,
    KIND_PAIR,
    KIND_PURE,
    PAIR_RUNTIME,
)
from tiprpo.pre.microstructure.composite_boxel_mesh import (
    BODY_GEOMETRY_SCHEMA_VERSION,
    GEOMETRY_SCHEMA_VERSION,
    MAX_BODY_ID,
    MAX_PHASES,
    composite_boxel_geometry,
    composite_boxel_hex8_mesh,
    load_composite_boxel_geometry,
    write_composite_boxel_geometry,
)

torch = pytest.importorskip("torch")

B = 4


def _stack(bounds, n_elem, block=B):
    """Labels of an ``n_elem x 1 x 1`` column: body ``k`` from fine x ``bounds[k]`` on."""
    labels = np.zeros((n_elem * block, block, block), dtype=np.int64)
    for body, lo in enumerate(bounds):
        labels[lo:] = body
    return labels


def _plies(n_plies, per=2, block=B):
    """``n_plies`` bodies, ``per`` elements thick, each boundary half way into an element."""
    return _stack([0] + [k * per * block - block // 2 for k in range(1, n_plies)], n_plies * per)


def test_limits_are_stated_as_integer_widths():
    assert np.iinfo(np.int16).max == MAX_PHASES
    assert np.iinfo(np.int32).max - 1 == MAX_BODY_ID
    # The full pair table of MAX_PHASES phases still numbers its regions in int32.
    full_table = MAX_PHASES * (MAX_PHASES + 1) // 2
    assert MAX_PHASES + 1 + full_table - 1 <= np.iinfo(np.int32).max


def test_two_like_plies_meet_at_a_same_phase_pair_element():
    """[0/0]: two bodies of phase 0, the boundary at fine x = 11 inside element 2 (c = 3/4)."""
    labels = _stack((0, 11), 6)
    geom = composite_boxel_geometry(labels, B, 1.0e-3, body_phase=[0, 0])
    assert geom.schema_version == BODY_GEOMETRY_SCHEMA_VERSION
    assert geom.n_phases == 1
    np.testing.assert_array_equal(geom.kind, [KIND_PURE, KIND_PURE, KIND_PAIR] + [KIND_PURE] * 3)
    # One phase: multiphase is region 1, the one pair (0, 0) is code 0, region 2.
    np.testing.assert_array_equal(geom.mat_id, [0, 0, 2, 0, 0, 0])
    np.testing.assert_array_equal(geom.pair_code, [-1, -1, 0, -1, -1, -1])
    assert geom.pair_code.dtype == np.int32
    np.testing.assert_array_equal(geom.pair_plus_phase, [0])
    np.testing.assert_array_equal(geom.pair_minus_phase, [0])
    assert (geom.multiphase_region, geom.pair_regions()) == (1, (2,))
    assert geom.phase_pair(0) == (0, 0) and geom.pair_code_of_region(2) == 0
    np.testing.assert_array_equal(geom.body, [0, 0, -1, 1, 1, 1])
    np.testing.assert_array_equal(geom.body_plus, [-1, -1, 0, -1, -1, -1])
    np.testing.assert_array_equal(geom.body_minus, [-1, -1, 1, -1, -1, -1])
    assert geom.c_plus[2] == 0.75
    np.testing.assert_allclose(geom.normal[2], [1.0, 0.0, 0.0], atol=1e-12)
    assert geom.a_gamma[2] == pytest.approx(1.0e3, rel=1e-12)
    # Phase fractions are per phase: every element is all phase 0, one stored entry each.
    assert geom.phase_fractions is None
    np.testing.assert_array_equal(geom.fraction_offsets, np.arange(7))
    np.testing.assert_array_equal(geom.phase_fraction_matrix(), np.ones((6, 1)))
    assert geom.body_pairs() == ((0, 1),)
    assert geom.face_bonds.shape == (0, 2)


def test_twelve_plies_of_eight_materials_number_their_pairs_from_the_table():
    """[0/45/-45/90/30/-30/60/resin/90/-45/45/0]: 8 phases, 11 interfaces, 8 distinct pairs."""
    body_phase = [0, 1, 2, 3, 4, 5, 6, 7, 3, 2, 1, 0]
    geom = composite_boxel_geometry(_plies(12), B, 1.0, body_phase=body_phase)
    assert geom.n_phases == 8 and geom.multiphase_region == 8
    pairs = [geom.phase_pair(k) for k in range(geom.n_pair_codes)]
    assert pairs == [(0, 1), (1, 2), (2, 3), (3, 4), (3, 7), (4, 5), (5, 6), (6, 7)]
    assert geom.pair_regions() == tuple(range(9, 17))
    pair = np.flatnonzero(geom.kind == KIND_PAIR)
    np.testing.assert_array_equal(pair, np.arange(1, 22, 2))
    # The plus body is the body of the lower phase: from the resin on the stack descends.
    np.testing.assert_array_equal(geom.body_plus[pair], [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11])
    np.testing.assert_array_equal(geom.body_minus[pair], [1, 2, 3, 4, 5, 6, 7, 7, 8, 9, 10])
    np.testing.assert_allclose(geom.normal[pair, 0], [1.0] * 7 + [-1.0] * 4, atol=1e-12)
    np.testing.assert_array_equal(geom.c_plus[pair], np.full(11, 0.5))
    expected_code = [0, 1, 2, 3, 5, 6, 7, 4, 2, 1, 0]  # (3, 7) twice is the resin interface
    np.testing.assert_array_equal(geom.pair_code[pair], expected_code)
    np.testing.assert_array_equal(geom.mat_id[pair], 9 + np.asarray(expected_code))
    pure = geom.kind == KIND_PURE
    np.testing.assert_array_equal(geom.mat_id[pure], np.asarray(body_phase)[geom.body[pure]])
    # Sparse fractions: one entry per pure element, two per pair element, half each.
    np.testing.assert_array_equal(np.diff(geom.fraction_offsets), np.where(pure, 1, 2))
    dense = geom.phase_fraction_matrix()
    assert dense.shape == (24, 8)
    np.testing.assert_array_equal(dense.sum(axis=1), np.ones(24))
    np.testing.assert_array_equal(dense[1, :2], [0.5, 0.5])
    assert geom.body_pairs() == tuple((k, k + 1) for k in range(11))


def test_a_mixed_laminate_keys_each_interface_by_its_bodies():
    """[0/0/90/90]: bodies 0..3 with phases (0, 0, 1, 1); three interfaces, two same-phase."""
    labels = _stack((0, 6, 11, 17), 6)  # boundaries in elements 1, 2 and 4
    geom = composite_boxel_geometry(labels, B, 1.0, body_phase=[0, 0, 1, 1])
    assert [geom.phase_pair(k) for k in range(3)] == [(0, 0), (0, 1), (1, 1)]
    pair = np.flatnonzero(geom.kind == KIND_PAIR)
    np.testing.assert_array_equal(pair, [1, 2, 4])
    np.testing.assert_array_equal(geom.mat_id[pair], [3, 4, 5])
    np.testing.assert_array_equal(geom.body_plus[pair], [0, 1, 2])
    np.testing.assert_array_equal(geom.body_minus[pair], [1, 2, 3])
    np.testing.assert_array_equal(geom.c_plus[pair], [0.5, 0.75, 0.25])
    np.testing.assert_allclose(geom.normal[pair], np.tile([1.0, 0.0, 0.0], (3, 1)), atol=1e-12)
    # The plus body of a two-phase pair is the body of the pair's plus phase.
    flipped = composite_boxel_geometry(labels, B, 1.0, body_phase=[0, 0, 1, 1], pairs=[(1, 0)])
    assert (flipped.body_plus[2], flipped.body_minus[2]) == (2, 1)
    assert flipped.c_plus[2] == 0.25
    np.testing.assert_allclose(flipped.normal[2], [-1.0, 0.0, 0.0], atol=1e-12)
    assert (flipped.pair_plus_phase[1], flipped.pair_minus_phase[1]) == (1, 0)
    with pytest.raises(ValueError, match=r"pair \(1, 2\) must name two distinct phases in 0\.\.1"):
        composite_boxel_geometry(labels, B, 1.0, body_phase=[0, 0, 1, 1], pairs=[(1, 2)])


def test_identity_body_map_reproduces_the_version_one_cut_geometry():
    """Bodies = phases: the cut planes, kinds and fractions equal version 1's, bit for bit."""
    axes = [(np.arange(8) + 0.5) / 8 for _ in range(3)]
    X, Y, Z = np.meshgrid(*axes, indexing="ij")
    oblique = np.where(X + 0.5 * Y + 0.25 * Z < 0.95, 0, 1).astype(np.int64)
    labels = np.concatenate([oblique, np.full((8, 8, 8), 2, np.int64)], axis=0)
    v1 = composite_boxel_geometry(labels, 8, 1.0e-3, pairs=[(1, 0)])
    # Phase 1 meets phase 2 on the face between the two elements: a perfect bond, allowed here.
    v2 = composite_boxel_geometry(
        labels, 8, 1.0e-3, pairs=[(1, 0)], body_phase=[0, 1, 2], allow_face_bonds=True
    )
    for name in ("elem_id", "kind", "c_plus", "normal", "a_gamma"):
        np.testing.assert_array_equal(getattr(v1, name), getattr(v2, name), err_msg=name)
    np.testing.assert_array_equal(v1.phase_fractions[:, :3], v2.phase_fraction_matrix())
    assert v2.face_bonds.tolist() == [[1, 2]]
    assert v1.pair_region(0) == PAIR_RUNTIME[(0, 1)] and v1.multiphase_region == 10
    assert v1.schema_version == GEOMETRY_SCHEMA_VERSION
    assert v1.body_phase is None and v1.body_pairs() == ()
    np.testing.assert_array_equal(v1.phase_fraction_matrix(), v1.phase_fractions)


def test_three_bodies_in_one_element_are_multiphase():
    labels = _stack((0, 5, 7), 3)  # bodies 0, 1, 2 all inside element 1
    geom = composite_boxel_geometry(labels, B, 1.0, body_phase=[0, 0, 0])
    assert int(geom.kind[1]) == KIND_MULTIPHASE
    assert int(geom.mat_id[1]) == geom.multiphase_region == 1
    assert geom.n_pair_codes == 0 and geom.pair_regions() == ()


@pytest.mark.parametrize("body_phase", [None, [0, 1]])
def test_an_element_crossed_by_two_boundaries_is_refused(body_phase):
    """0|1|0 in one element: two labels, but the plus side is two separate slabs."""
    labels = np.zeros((3 * B, B, B), dtype=np.int64)
    labels[5:7] = 1  # a two-voxel layer of label 1 inside element 1
    with pytest.raises(ValueError, match="more than one boundary") as info:
        composite_boxel_geometry(labels, B, 1.0, body_phase=body_phase)
    assert "block xyz (1, 0, 0)" in str(info.value)


def test_one_curved_boundary_passes_the_check():
    """A quarter-cylinder corner: one connected region on each side, one boundary."""
    axes = [np.arange(8) + 0.5 for _ in range(3)]
    X, Y, _Z = np.meshgrid(*axes, indexing="ij")
    labels = np.where(X**2 + Y**2 < 30.0, 1, 0).astype(np.int64)
    geom = composite_boxel_geometry(labels, 8, 1.0)
    assert int(geom.kind[0]) == KIND_PAIR


def test_body_map_and_limits_are_validated():
    labels = _stack((0, 11), 6)
    with pytest.raises(ValueError, match="body_phase"):
        composite_boxel_geometry(labels, B, 1.0, body_phase=[0])  # body 1 has no phase
    with pytest.raises(ValueError, match="body_phase"):
        composite_boxel_geometry(labels, B, 1.0, body_phase=[[0, 1]])
    with pytest.raises(ValueError, match="MAX_PHASES = 32767"):
        composite_boxel_geometry(labels, B, 1.0, body_phase=[0, MAX_PHASES])
    composite_boxel_geometry(labels, B, 1.0, body_phase=[0, MAX_PHASES - 1])  # the last id
    with pytest.raises(ValueError, match="MAX_BODY_ID"):
        composite_boxel_geometry(labels * (MAX_BODY_ID + 1), B, 1.0, body_phase=[0, 0])
    # Phase labels beyond 0..3 need body_phase (version 2).
    with pytest.raises(ValueError, match="pass body_phase"):
        composite_boxel_geometry(labels * 4, B, 1.0)
    with pytest.raises(ValueError, match="allow_face_bonds needs body labels"):
        composite_boxel_geometry(labels, B, 1.0, allow_face_bonds=True)


def test_more_than_four_phase_labels_go_through_body_phase():
    """Phase labels 0..5: ``body_phase=range(6)`` makes them a version-2 geometry."""
    geom = composite_boxel_geometry(_plies(6), B, 1.0, body_phase=range(6))
    assert geom.n_phases == 6 and geom.n_pair_codes == 5
    assert geom.pair_regions() == (7, 8, 9, 10, 11)


def test_a_boundary_on_an_element_face_is_refused_by_name():
    """Plies exactly two elements thick: each boundary lies on a face, no pair element."""
    labels = _stack((0, 8, 16), 6)
    with pytest.raises(ValueError, match="allow_face_bonds") as info:
        composite_boxel_geometry(labels, B, 1.0, body_phase=[0, 1, 0])
    text = str(info.value)
    assert "bodies 0 and 1 (phases 0, 1) touch on 1 element face(s)" in text
    assert "block xyz (1, 0, 0) and (2, 0, 0)" in text
    assert "1 other body pair(s) [(1, 2)]" in text


def test_face_bonds_are_allowed_by_opt_in_and_recorded(tmp_path):
    labels = _stack((0, 8, 16), 6)
    every = composite_boxel_geometry(labels, B, 1.0, body_phase=[0, 1, 0], allow_face_bonds=True)
    assert every.face_bonds.tolist() == [[0, 1], [1, 2]]
    assert every.n_pair_codes == 0
    listed = composite_boxel_geometry(
        labels, B, 1.0, body_phase=[0, 1, 0], allow_face_bonds=[(1, 0), (2, 1)]
    )
    assert listed.face_bonds.tolist() == [[0, 1], [1, 2]]
    with pytest.raises(ValueError, match="bodies 1 and 2"):
        composite_boxel_geometry(labels, B, 1.0, body_phase=[0, 1, 0], allow_face_bonds=[(0, 1)])
    with pytest.raises(ValueError, match=r"\[\(0, 2\)\] that do not touch on an element face"):
        composite_boxel_geometry(
            labels, B, 1.0, body_phase=[0, 1, 0], allow_face_bonds=[(0, 1), (1, 2), (0, 2)]
        )
    path = write_composite_boxel_geometry(tmp_path / "g.npz", every)
    assert load_composite_boxel_geometry(path).face_bonds.tolist() == [[0, 1], [1, 2]]


def test_a_face_boundary_across_the_periodic_wrap_is_checked():
    """With periodic normals the last and first elements are neighbours too."""
    labels = _plies(3)  # body 2 ends on the wrap face, body 0 starts there
    composite_boxel_geometry(labels, B, 1.0, body_phase=[0, 1, 2])
    with pytest.raises(ValueError, match=r"bodies 0 and 2 .* \(5, 0, 0\) and \(0, 0, 0\)"):
        composite_boxel_geometry(labels, B, 1.0, body_phase=[0, 1, 2], periodic_normals=True)


def test_version_two_round_trips_and_meshes_the_table_regions(tmp_path):
    body_phase = [0, 1, 2, 3, 4, 5, 6, 7, 3, 2, 1, 0]
    mesh, geom = composite_boxel_hex8_mesh(_plies(12), B, 1.0, body_phase=body_phase)
    path = write_composite_boxel_geometry(tmp_path / "g.npz", geom)
    with np.load(path) as data:
        assert int(data["schema_version"]) == 2 and int(data["n_phases"]) == 8
        assert "phase_fractions" not in data.files
        assert data["pair_code"].dtype == np.int32 and data["pair_plus_phase"].shape == (8,)
    back = load_composite_boxel_geometry(path)
    assert back.schema_version == 2 and back.n_phases == 8
    for name in (
        "mat_id",
        "kind",
        "pair_code",
        "c_plus",
        "normal",
        "a_gamma",
        "body",
        "body_plus",
        "body_minus",
        "body_phase",
        "pair_plus_phase",
        "pair_minus_phase",
        "fraction_offsets",
        "fraction_phase",
        "fraction_value",
        "face_bonds",
    ):
        np.testing.assert_array_equal(getattr(back, name), getattr(geom, name), err_msg=name)
    assert back.body_pairs() == geom.body_pairs()
    np.testing.assert_array_equal(mesh.mat_id, geom.mat_id)  # mesh regions 0..7 and 9..16


def test_loader_refuses_inconsistent_version_two_rows(tmp_path):
    geom = composite_boxel_geometry(_stack((0, 6, 11, 17), 6), B, 1.0, body_phase=[0, 0, 1, 1])
    path = write_composite_boxel_geometry(tmp_path / "g.npz", geom)
    with np.load(path) as data:
        arrays = {k: np.array(data[k]) for k in data.files}

    def load(**changes):
        bad = tmp_path / "bad.npz"
        np.savez(bad, **{k: v for k, v in dict(arrays, **changes).items() if v is not None})
        return load_composite_boxel_geometry(bad)

    def edited(key, index, value):
        out = arrays[key].copy()
        out[index] = value
        return out

    with pytest.raises(ValueError, match="two different bodies"):
        load(body_minus=edited("body_minus", 1, 0))
    with pytest.raises(ValueError, match="not of its pair's phases"):
        load(body_phase=np.array([0, 1, 1, 1], dtype=np.int32))
    with pytest.raises(ValueError, match="body_plus"):
        load(body_plus=None)
    with pytest.raises(ValueError, match="runtime id does not match"):
        load(mat_id=edited("mat_id", 1, 4))
    with pytest.raises(ValueError, match="outside the pair table"):
        load(pair_code=edited("pair_code", 1, 3))
    with pytest.raises(ValueError, match="no element holds"):
        load(
            n_phases=np.int64(3),
            pair_plus_phase=np.array([0, 0, 1, 1], np.int32),
            pair_minus_phase=np.array([0, 1, 1, 2], np.int32),
        )
    with pytest.raises(ValueError, match="sorted order"):
        load(
            pair_plus_phase=arrays["pair_plus_phase"][::-1].copy(),
            pair_minus_phase=arrays["pair_minus_phase"][::-1].copy(),
        )
    with pytest.raises(ValueError, match="MAX_PHASES"):
        load(n_phases=np.int64(MAX_PHASES + 1))
    with pytest.raises(ValueError, match="sum to 1"):
        load(phase_fraction_value=edited("phase_fraction_value", 0, 0.5))
    with pytest.raises(ValueError, match="face_bonds"):
        load(face_bonds=np.array([[1, 0]], np.int32))
    with pytest.raises(ValueError, match="phase_fractions"):
        load(schema_version=np.int64(1))
