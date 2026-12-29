"""Yarns with crack planes and fiber-rupture channels on x slabs, against the serial run.

The ranks are loopback processes on the CPU; 5 x planes give slabs of 3 and 2, or 2, 2 and 1. One
serial run is the reference of all solvers, because each has to find the same damage.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pytest
import tifft_slab_fiber_programs as prog
from tifft_restart_programs import launch, launch_each

from tifft.parallel.export import export_shards

FIELDS = ("strain", "stress", "damage", *prog.FIBERS)
TOLERANCE = 1e-6
"""Of the largest value of a field. The phase solves stop at 1e-8 a0 and CG at 1e-10; a pass of the
stagger loop damps an error by about a tenth, so it can grow tenfold over the passes of a step."""


NEWTON = {
    "solver": "fista, power",
    "pff_lhs_mode": "newton",
    "newton_inner_maxiter": 60,
    "newton_inner_tol": 1e-7,  # above what a solve to 1e-8 a0 can move the damage by
    "cohesive_phase_mass": "frozen",
}
"""The re-linearisation inside a pass settles at this load with the frozen mass only: with the reduced
one it alternates between two states, also in the serial run."""
CERTIFIED = {"kkt_tol": 1e-4, "kkt_rms_tol": 5e-5}
FLOORED = {"tangent_floor_over_a0": 0.5, "enable_energy_diagnostics": True}
BARE = {"steps": 2, "elastic_matrix": True}
"""Only the first slab has a phase-field voxel."""

SERIAL = {
    "path": {},
    "bare": BARE,
    "bare, newton": {**BARE, **NEWTON},
    "certified": {**BARE, "solver": "fista, diagonal", **CERTIFIED, "line_search": "armijo"},
    "floored": {**BARE, "solver": "pdas_cg", **CERTIFIED, **FLOORED},
    "minimised": {**BARE, "solver": "lbfgs_b", **CERTIFIED},
}
"""The options of the reference decks."""
SOLVERS = ("fista", "pdas_vi", "pdas_vi, minres", "pdas_vi, gmres", "hybrid")
RANKED = {
    # number of ranks, the reference, what differs from its options
    "path": (2, "path", {}),
    "path on three": (3, "path", {"steps": 2}),
    **{name: (2, "path", {"solver": name, "steps": 1}) for name in SOLVERS},
    "pdas_vi on one": (1, "path", {"solver": "pdas_vi", "steps": 1}),
    "green": (2, "path", {"preconditioner": "reference_green", "steps": 1}),
    "bare": (2, "bare", {}),
    "bare on three": (3, "bare", {}),
    "bare, newton": (2, "bare, newton", {}),
    "certified": (2, "certified", {}),
    "floored": (3, "floored", {}),
    "minimised": (2, "minimised", {}),
}


class Runs(NamedTuple):
    folder: Path
    serial: dict[str, list]
    """The steps of each reference."""
    ranked: dict[str, list]
    """The steps of every rank."""


@pytest.fixture(scope="module")
def runs(kernels, tmp_path_factory):
    """All runs that are compared with a serial one. Those with one number of ranks share a launch,
    because starting a process takes as long as many of them."""
    folder = tmp_path_factory.mktemp("yarns")
    decks = [
        (prog.yarn_deck(folder, f"serial {name}", ranks=False, **options),)
        for name, options in SERIAL.items()
    ]
    found = launch_each(kernels, 1, prog.yarn_run, decks)
    serial = {name: history for name, [history] in zip(SERIAL, found, strict=True)}
    ranked = {}
    for size in (1, 2, 3):
        names = [name for name, (ranks, _, _) in RANKED.items() if ranks == size]
        decks = [
            (prog.yarn_deck(folder, name, **{**SERIAL[RANKED[name][1]], **RANKED[name][2]}),)
            for name in names
        ]
        ranked.update(zip(names, launch_each(kernels, size, prog.yarn_run, decks), strict=True))
    return Runs(folder, serial, ranked)


def _compare(by_rank, serial):
    for k in range(len(by_rank[0])):
        want, first = serial[k], by_rank[0][k]
        for name in FIELDS:
            got = np.concatenate([history[k][name] for history in by_rank])
            scale = np.abs(want[name]).max() or 1.0
            assert np.isfinite(got).all()
            assert np.abs(got - want[name]).max() <= TOLERANCE * scale, (k, name)
        assert first["phase"]["stagger_converged"]
        assert first["phase"]["stagger_iterations"] == want["phase"]["stagger_iterations"]
        for history in by_rank:
            # The ranks decide on these alone, so they must not differ in one bit.
            for key in ("phase", "channels", "certificate"):
                assert history[k][key] == first[key], (k, key)
        for name, channel in first["channels"].items():
            assert channel["converged"]
            assert channel["n_active"] == want["channels"][name]["n_active"]


def test_the_serial_run_breaks_fibers_and_unloads(runs):
    history = runs.serial["path"]
    first, second, third = history
    along, across = prog.FIBERS
    assert first[along].max() > 0.05 and first[across].max() < 1e-3
    assert second[along].max() > first[along].max() + 0.05 and second[across].max() > 0.02
    assert np.ptp(second[along][prog.tows() == 1]) > 1e-3  # it varies from voxel to voxel
    for name in prog.FIBERS:
        assert (second[name] >= first[name] - 1e-12).all()
        np.testing.assert_allclose(third[name], second[name], rtol=0.0, atol=1e-9)
        assert not history[-1][name][prog.tows() == 0].any()


@pytest.mark.parametrize("case", RANKED)
def test_the_ranks_reproduce_the_serial_run(runs, case):
    _compare(runs.ranked[case], runs.serial[RANKED[case][1]])


@pytest.mark.parametrize("name", ["bare", "bare, newton"])
def test_only_the_first_slab_has_a_phase_field_voxel(runs, name):
    reference = runs.serial[name]
    # The phase field of the yarns moves over several passes, and the matrix stays intact.
    assert reference[0]["phase"]["stagger_iterations"] > 1
    assert reference[-1]["damage"].max() > 0.01
    assert not reference[-1]["damage"][prog.short_tows() == 0].any()
    for case, (ranks, wanted, _) in RANKED.items():
        if wanted == name:
            voxels = [history[0]["phase_field_voxels"] for history in runs.ranked[case]]
            assert voxels == [16, 0, 0][:ranks]


def test_the_yarns_are_cut_or_lie_on_one_rank_and_the_export_joins_them(runs):
    pair, three = runs.ranked["path"], runs.ranked["path on three"]
    assert [history[0]["voxels"] for history in pair] == [[12, 8], [8, 0]]
    assert [history[0]["voxels"] for history in three] == [[8, 8], [8, 0], [4, 0]]
    slabs = runs.folder / "path on three"
    export_shards(slabs)
    with (
        np.load(runs.folder / "serial path" / "tows_t000001.npz") as want,
        np.load(slabs / "tows_t000001.npz") as got,
    ):
        assert set(got.files) == set(want.files) >= set(prog.FIBERS)
        for field in prog.FIBERS:
            np.testing.assert_allclose(got[field], want[field], rtol=0.0, atol=TOLERANCE)
    options = json.loads((slabs / "manifest.json").read_text())["experimental_options"]
    assert "parallel.decomposition" in options
    assert "materials[1].PF_model.params.yarn_cohesive.fiber_rupture" in options


def test_the_reference_medium_preconditions_every_rank(runs):
    green = runs.ranked["green"]
    assert runs.serial["path"][0]["preconditioned"] == 0
    assert green[0][0]["preconditioned"] == green[1][0]["preconditioned"] > 0


@pytest.mark.parametrize("case", ["certified", "floored", "minimised"])
def test_the_options_of_a_bounded_solve_act_on_the_yarns_of_the_whole_grid(runs, case):
    reference, by_rank = runs.serial[case], runs.ranked[case]
    assert reference[-1]["damage"].max() > 0.1
    for k, want in enumerate(reference):
        first = by_rank[0][k]
        for history in by_rank:
            assert history[k]["coupled"] == first["coupled"]
            assert history[k]["damage_kkt"] == first["damage_kkt"] < SERIAL[case]["kkt_tol"]
            assert history[k]["energy"] == want["energy"]
        # Every plane is in the counts, also those of a yarn that lies on another rank.
        got, expected = first["coupled"], want["coupled"]
        for key in ("contact_flips", "a1_changes", "gc_scale_changes", "n_records"):
            assert got[key] == expected[key], key
        assert [f["family"] for f in got["families"]] == [f["family"] for f in expected["families"]]
        assert [f["n_records"] for f in got["families"]] == [8, 8, 8, 8]
        assert got["consistent"] and expected["a1_changes"] > 0


def test_a_certified_run_on_tensors_has_the_bits_of_the_loopback_run(kernels, runs):
    pytest.importorskip("torch.distributed")
    deck = prog.yarn_deck(runs.folder, "tensors", **SERIAL["certified"])
    got = launch(kernels, 2, prog.yarn_run_on_tensors, deck, str(runs.folder / "store"))
    for (history, schedules, solves), expected in zip(got, runs.ranked["certified"], strict=True):
        for own, want in zip(history, expected, strict=True):
            for name in FIELDS:
                np.testing.assert_array_equal(own[name], want[name])
            for key in ("phase", "channels", "certificate", "coupled", "damage_kkt"):
                assert own[key] == want[key]
        assert schedules == [("rows", "cpu")] * 2  # one per yarn, in tensors of the transport
        # Over the host go the agreements of the ranks, on the options of each bounded solve and once on
        # the space of each solver, and the residual scale: once for a channel, in every pass for the
        # phase field, because it moves with the mode mix of a yarn. Nothing that a kernel sums or
        # maximises in an iteration does.
        assert len(solves) % 3 == 0 and len(solves) > 20
        phase, *fibers = (
            [over_host - bounded for bounded, over_host in solves[k::3]] for k in range(3)
        )
        assert max(phase[1:]) <= 1
        assert max(sum(extra) for extra in fibers) <= 2


def test_a_failed_fiber_solve_is_raised_and_rolled_back_on_every_rank(kernels, runs):
    pair = runs.ranked["path"]
    deck = prog.yarn_deck(runs.folder, "rejected", steps=2)
    results = launch(kernels, 2, prog.yarn_rejected, deck)
    for ((kind, message), left), history in zip(results, pair, strict=True):
        assert kind == "RuntimeError"
        assert "at step 1" in message and "fiber channel fiber_m2" in message
        assert message == results[0][0][1]
        assert len(left) == 9
        for got, accepted in zip(left, history[0]["kept"], strict=True):
            np.testing.assert_array_equal(got, accepted)
