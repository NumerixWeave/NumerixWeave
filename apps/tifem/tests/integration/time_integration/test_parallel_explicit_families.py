"""Distributed explicit dynamics on HEX8, HEX20, TET4 and TET10 against the serial run.

The deck is the cut test's (``parallel_explicit``) on the meshes of ``parallel_family``: two
bricks cut at ``x = 1`` (the mid-side nodes of the quadratic elements on the cut are shared),
and three bricks whose common edge every rank holds, the last rank owning few nodes. The
oracle is the serial run of the same deck on one rank. Every rank must reproduce its rows of
every field at each step (rtol 1e-10, atol 1e-10 of the field's largest serial magnitude) and
the time-step controls bit for bit, and the copies of a shared node must agree to the round-off
of their updates (``ghost_copies``). A run whose assemblies sum into the owners without publishing the sums must miss the serial run by more
than 10^3 times that tolerance.

The large case runs every family on three ranks of a distorted mesh (two unequal elements per
rank for the hexahedra, twelve tetrahedra for the tets; the thinnest elements on the last
rank, the common edge on every rank, the load on its mid-side node for the quadratic
families) with an automatic time step for more than ten steps, so the deformed-mesh CFL
refresh is crossed. Each step's dt is the same bits on every rank and within rtol 1e-10 of the
serial one: it follows from element lengths and damage tangents, which carry the rounding of
the fields. Elastic runs every family. The spall run,
with a viscosity small enough that the damage reaction limit splits sweeps, runs HEX8 and
TET10 (a split asserted) and HEX20 (parity only; its deck does not split).
"""

import json

import numpy as np
import pytest
import taichi as ti
from _helpers.ghost_copies import assert_copies_agree
from _helpers.parallel_family import (
    FAMILIES,
    LARGE,
    LARGE_STEPS,
    distorted_mesh,
    family_program,
    shortest_edge,
)

from tidist.testing import run_ranks

RTOL = 1e-10


def _ranks(count, directory, family, size, damage, broken=False, decomposition=None):
    return run_ranks(
        count,
        family_program,
        directory,
        family,
        size,
        damage,
        broken,
        decomposition,
        ti_init_kwargs={"default_fp": ti.f64},
        timeout=900,
    )


def _worst(reference, pieces):
    """The largest ``|d - s| / (rtol |s| + rtol max|s|)`` over every rank, field and step.

    A field whose serial values are all zero must be exactly zero on every rank (it has no
    scale for a relative bound), and a nonfinite value or ratio fails.
    """
    worst = 0.0
    for nodes, elements, fields, _, _ in pieces:
        assert fields.keys() == reference.keys()
        for name, value in fields.items():
            if name.endswith("/dt") or name.startswith("control/"):
                continue
            ids = elements if name.endswith(("/Stress", "/Strain")) else nodes
            serial = reference[name][ids]
            assert np.all(np.isfinite(value)), name
            scale = float(np.max(np.abs(reference[name])))
            if scale == 0.0:
                if not np.array_equal(value, serial):
                    return np.inf
                continue
            ratio = np.abs(value - serial) / (RTOL * np.abs(serial) + RTOL * scale)
            assert np.all(np.isfinite(ratio)), name
            worst = max(worst, float(ratio.max()))
    return worst


@pytest.mark.parametrize(("size", "damage"), [(2, False), (3, False), (2, True)])
@pytest.mark.parametrize("family", FAMILIES)
def test_each_family_matches_serial(tmp_path, family, size, damage):
    ((reference, serial_controls, loaded),) = _ranks(1, tmp_path, family, size, damage)
    assert np.linalg.norm(reference["1/Acceleration"][loaded]) > 0
    pieces = _ranks(size, tmp_path, family, size, damage)
    assert_copies_agree(reference, pieces)
    for _, _, fields, _, controls in pieces:
        assert controls == serial_controls
        for step in range(1, serial_controls[-1] + 1):
            assert fields[f"{step}/dt"][0] == reference[f"{step}/dt"][0]
    held = [set(nodes.tolist()) for nodes, *_ in pieces]
    assert set.intersection(*held), "no node is held by every rank"
    assert _worst(reference, pieces) <= 1.0


@pytest.mark.parametrize(("family", "size"), [("hex8", 2), ("tet10", 3)])
def test_recursive_bisection_matches_serial(tmp_path, family, size):
    ((reference, serial_controls, _),) = _ranks(1, tmp_path, family, size, False)
    pieces = _ranks(size, tmp_path, family, size, False, decomposition="recursive_bisection")
    assert_copies_agree(reference, pieces)
    for *_, controls in pieces:
        assert controls == serial_controls
    if size == 3:
        # The two bricks at x < 0.5 are cut across y, where slabs along x would mix them.
        assert [elements.tolist() for _, elements, *_ in pieces] == [
            list(range(6)),
            list(range(12, 18)),
            list(range(6, 12)),
        ]
    assert _worst(reference, pieces) <= 1.0
    for name in ("parallel.json", "shards_index.json"):
        record = json.loads((tmp_path / "out" / name).read_text())
        assert record["decomposition"] == "recursive_bisection" and record["axis"] is None
    # The ranks build their meshes from the pieces, not from mesh files of their own.
    assert not list((tmp_path / "out").rglob("*.inp"))
    assert len(list((tmp_path / "out").rglob("piece.npz"))) == size


@pytest.mark.parametrize("decomposition", ["centroid_slab", "recursive_bisection"])
def test_a_decomposed_run_on_one_rank_has_the_bits_of_the_serial_run(tmp_path, decomposition):
    ((reference, serial_controls, _),) = _ranks(1, tmp_path, "hex8", 3, False)
    ((nodes, elements, fields, _, controls),) = _ranks(
        1, tmp_path, "hex8", 3, False, decomposition=decomposition
    )
    assert np.array_equal(nodes, np.arange(len(nodes))) and elements.tolist() == [0, 1, 2]
    assert controls == serial_controls and fields.keys() == reference.keys()
    for name, value in fields.items():
        np.testing.assert_array_equal(value, reference[name], err_msg=name)


@pytest.mark.parametrize("family", ["hex20", "tet10"])
def test_unpublished_sums_miss_the_serial_run(tmp_path, family):
    ((reference, _, _),) = _ranks(1, tmp_path, family, 2, False)
    pieces = _ranks(2, tmp_path, family, 2, False, broken=True)
    assert _worst(reference, pieces) > 1e3


def _check_large(tmp_path, family, damage):
    points, conn, loaded, _ = distorted_mesh(family)
    ((reference, serial_controls, _),) = _ranks(1, tmp_path, family, LARGE, damage)
    assert serial_controls[-1] == LARGE_STEPS > 10
    assert np.linalg.norm(reference["1/Acceleration"][loaded]) > 0
    pieces = _ranks(3, tmp_path, family, LARGE, damage)
    assert_copies_agree(reference, pieces)
    for _, _, fields, _, controls in pieces:
        # The base step may have been cut to the deformed mesh; the rest is set at the start.
        np.testing.assert_allclose(controls[0], serial_controls[0], rtol=RTOL, atol=0.0)
        assert controls[0] == pieces[0][4][0] and controls[1:] == serial_controls[1:]
        np.testing.assert_array_equal(fields["control/sweeps"], reference["control/sweeps"])
        for step in range(1, LARGE_STEPS + 1):
            dt = fields[f"{step}/dt"]
            assert dt[0] == pieces[0][2][f"{step}/dt"][0]
            np.testing.assert_allclose(dt, reference[f"{step}/dt"], rtol=RTOL, atol=0.0)
    elements = [set(e.tolist()) for _, e, *_ in pieces]
    assert all(len(e) >= 2 for e in elements)
    assert int(np.argmin(shortest_edge(points, conn, family))) not in elements[0]
    assert all(loaded in set(nodes.tolist()) for nodes, *_ in pieces)
    assert _worst(reference, pieces) <= 1.0
    return reference["control/sweeps"]


@pytest.mark.slow
@pytest.mark.parametrize("family", FAMILIES)
def test_large_distorted_case_matches_serial_on_three_ranks(tmp_path, family):
    _check_large(tmp_path, family, False)


@pytest.mark.slow
@pytest.mark.parametrize("family", ["hex8", "tet10"])
def test_large_spall_case_with_split_sweeps_matches_serial(tmp_path, family):
    sweeps = _check_large(tmp_path, family, True)
    assert sweeps.max() > 1, sweeps


@pytest.mark.slow
def test_large_hex20_spall_case_matches_serial(tmp_path):
    # This deck never splits a sweep on HEX20. The split acts on the global maximum
    # tangent, whatever the element, and is covered on HEX8 and TET10.
    _check_large(tmp_path, "hex20", True)
