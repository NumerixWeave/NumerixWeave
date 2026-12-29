"""Load steps that fail in the staggered loop of an x-slab run, and the energy diagnostics.

A step fails alike on every rank, leaves the last accepted state and can be taken again in
smaller increments, as in the serial run.
"""

from __future__ import annotations

import numpy as np
import pytest
import tifft_bounded_damage_programs as prog
from tifft_bounded_damage_programs import CASES
from tifft_restart_programs import launch

DIMS = (7, 5, 4)
LOOSE = {
    "mechanical": {"rtol": 1e-6},
    "stagger": {"stagger_phi_tol": 1e-4, "stagger_strain_tol": 1e-4},
}
"""The ranks take the iterations of the serial solves, so the two runs agree to round-off however early
the solves stop."""
FEW_PASSES = {**CASES["pdas-cg"], "law": "at2", "stagger": {"kkt_tol": 4e-4, "max_stagger": 6}}
"""Too few passes for the second step, enough for its quarters. The damage residual at the sixth pass
is 6.9e-4 in the whole step and at most 2.6e-4 in a quarter."""
FIXED_STEP = {
    **LOOSE,
    "law": "at2",
    "phi_solver": {
        **CASES["fista-power"]["phi_solver"],
        "lipschitz_mode": "fixed",
        "lipschitz_value": 60.0,
        "atol_state": 1e-6,
    },
}
"""The Lipschitz constant is about 2 Gc ell / c_alpha times the largest squared wavenumber of the grid,
0.16 x 211, and the local curvature of about one."""
HISTORY = {
    **LOOSE,
    "law": "at2",
    "phi_solver": {"type": "cg", "rtol": 1e-6, "preconditioner": "history_spectral"},
}
"""The linear route with the retained history and the spectral inverse."""


def _runs(folder, name, *, ranks):
    decks = {
        "nonfinite-bounds": (FIXED_STEP, "nonfinite"),
        "nonfinite-history": (HISTORY, "nonfinite"),
        "stagger": (FEW_PASSES, "stagger"),
    }
    return [
        (prog.deck(folder, f"{name}_{key}", DIMS, case, ranks=ranks), fault)
        for key, (case, fault) in decks.items()
    ]


@pytest.fixture(scope="module")
def serial(kernels, tmp_path_factory):
    folder = tmp_path_factory.mktemp("serial")
    [found] = launch(kernels, 1, prog.failures, *_runs(folder, "serial", ranks=False))
    return found


@pytest.mark.parametrize("ranks", [1, 2, 3])
def test_a_failed_step_is_rolled_back_on_every_rank_and_succeeds_in_parts(
    kernels, tmp_path, serial, ranks
):
    launched = launch(kernels, ranks, prog.failures, *_runs(tmp_path, "slabs", ranks=True))
    words = ("Phase-field solve did not converge at step 1",) * 2 + ("coupled step 1 did not",)
    for k, (outcome, changed, steps) in enumerate(serial):
        assert outcome[0] == "RuntimeError" and words[k] in outcome[1]
        assert changed == []
        by_rank = [rank[k] for rank in launched]
        for own, left, accepted in by_rank:
            assert own == by_rank[0][0]
            assert own[0] == "RuntimeError" and words[k] in own[1]
            assert left == []
            assert [step["phase"] for step in accepted] == [s["phase"] for s in by_rank[0][2]]
        assert len(steps) == len(by_rank[0][2]) == (4 if k < 2 else 6)
        for step, want in enumerate(steps):
            for name in ("strain", "damage"):
                got = np.concatenate([accepted[step][name] for _, _, accepted in by_rank])
                # Equal passes from equal states, with equal iterations.
                assert np.abs(got - want[name]).max() <= 1e-8 * np.abs(want[name]).max()
            passes = by_rank[0][2][step]["phase"]["stagger_iterations"]
            assert passes == want["phase"]["stagger_iterations"]
        assert steps[-1]["damage"].max() > 0.05


def test_no_rank_commits_a_step_on_which_the_ranks_disagree(kernels, tmp_path):
    """The last rank reads one bit more in an increment: too little to change its own decision."""
    raw = prog.deck(tmp_path, "slabs", DIMS, HISTORY, ranks=True)
    [(outcome, changed, accepted)], *others = launch(kernels, 3, prog.failures, (raw, "verdict"))
    assert outcome[0] == "SlabStateError"
    assert "the decision on load step 1: the input of ranks [2] differs" in outcome[1]
    assert changed == [] and len(accepted) == 1
    for [(own, left, steps)] in others:
        assert own == outcome and left == [] and len(steps) == 1


def test_a_run_reports_the_energies_and_the_work_of_the_serial_run(kernels, tmp_path):
    """With a bounded solver, and with CG and a floor of the tangent. The cell stays uniform."""
    option = {"enable_energy_diagnostics": True}
    bounded = {**CASES["pdas-cg"], "law": "at2", "homogeneous": True}
    floored = {**HISTORY, "homogeneous": True, "stagger": {**option, "tangent_floor_over_a0": 4.0}}
    cases = {
        "bounded": {**bounded, "stagger": {**bounded["stagger"], **option}},
        "floored": floored,
    }
    plain = {**floored, "stagger": option}
    serial_decks = [
        prog.deck(tmp_path, f"serial_{name}", DIMS, case, ranks=False)
        for name, case in {**cases, "plain": plain}.items()
    ]
    slab_decks = [prog.deck(tmp_path, n, DIMS, case, ranks=True) for n, case in cases.items()]
    [(*serial, unfloored)] = launch(kernels, 1, prog.energy_diagnostics, *serial_decks)
    # The floor is above the tangent of the law: other steps to the same solution.
    assert serial[1][0][1] > unfloored[0][1]
    launched = launch(kernels, 3, prog.energy_diagnostics, *slab_decks)
    for k, steps in enumerate(serial):
        assert len(steps) == 3
        for step, (want, passes) in enumerate(steps):
            assert want["available"] and want["fracture_energy"] > 0.0
            assert want["external_work"] > 0.0 and want["external_work_increment"] != 0.0
            first = launched[0][k][step]
            assert all(repr(rank[k][step]) == repr(first) for rank in launched)
            got, own_passes = first
            assert own_passes == passes and got["available"]
            for name in ("elastic_energy", "fracture_energy", "total_energy", "external_work",
                         "external_work_increment"):  # fmt: skip
                # The phase solves stop at 1e-10, and the energies are first order in the damage.
                assert got[name] == pytest.approx(want[name], rel=1e-8)
        assert steps[2][0]["external_work_increment"] < 0.0  # the last step unloads the volume


def test_the_energy_diagnostics_cover_the_whole_grid(kernels, tmp_path):
    """At random fields, which the gradient of the damage needs."""
    case = {"law": "at1", "phi_solver": {"type": "pdas_cg"}, "homogeneous": True,
            "stagger": {"enable_energy_diagnostics": True}}  # fmt: skip
    serial_deck = prog.deck(tmp_path, "serial", DIMS, case, ranks=False)
    slab_deck = prog.deck(tmp_path, "slabs", DIMS, case, ranks=True)
    [want] = launch(kernels, 1, prog.energies_of, serial_deck)
    assert want["available"] and want["elastic_energy"] > 0.0 and want["fracture_energy"] > 0.0
    for ranks in (1, 2, 3):
        by_rank = launch(kernels, ranks, prog.energies_of, slab_deck)
        for got in by_rank:
            assert repr(got) == repr(by_rank[0])
            assert got["volume"] == want["volume"] and got["model"] == want["model"]
            # Sums of 140 voxels in another order, and another transform for the gradient.
            for name in ("elastic_energy", "fracture_energy", "total_energy"):
                assert got[name] == pytest.approx(want[name], rel=1e-12)
            np.testing.assert_allclose(got["macro_stress"], want["macro_stress"], rtol=1e-10)
