"""x-slab KKS ``implicit_fd`` against the serial run, through the manager.

Every scenario starts from a perturbed three-phase state and takes three backward-Euler steps:

- on R = 2 and 3 ranks every field a step leaves behind, stacked along x, equals the serial
  one to the tolerance of the Newton solve, the ranks report the same solve, and the Newton
  count stays within one of the serial one;
- the global species inventory matches the serial one, and keeps its start value when all
  concentration faces are closed; the simplex error is round-off;
- a step runs a fixed number of exchanges beside those of the residual evaluations;
- on one rank every field and count equals the serial ones bit for bit;
- an exchange of the concentration's intermediates left out after the first step is seen.

The R = 3 cases carry the ``slow`` marker.
"""

from __future__ import annotations

import numpy as np
import pytest
from tipf_kks_implicit_programs import (
    KKS_IMPLICIT_CLOSED,
    KKS_IMPLICIT_SCENARIOS,
    QUANTITIES,
    rank_kks_implicit_compare,
    rank_kks_implicit_faulty_exchange,
    rank_kks_stale_diffusivity,
)
from tipf_kks_slab_programs import violation
from tipf_slab_programs import ti_init_kwargs

from tidist.testing import run_ranks

#: ``||F|| <= 1e-8`` per step; the fields the comparison covers follow phis within it.
RTOL = 1.0e-6
#: ``phis_rates`` holds the increment over ``dt``, which divides the solve's error by ``dt``.
COMPARED = tuple(q for q in QUANTITIES if q != "phis_rates")
CASES = {
    "explicit": [
        *((name, "explicit", "gmres") for name in KKS_IMPLICIT_SCENARIOS),
        ("neumann_2d", "explicit", "fgmres"),
    ],
    "subcycled": [
        *((name, "subcycled", "gmres") for name in KKS_IMPLICIT_SCENARIOS),
        ("neumann_2d", "subcycled", "fgmres"),
    ],
    "linearly_implicit": [
        *((name, "linearly_implicit", "gmres") for name in KKS_IMPLICIT_SCENARIOS),
        ("neumann_2d", "linearly_implicit", "fgmres"),
    ],
}
#: Exchanges per step beside the residual evaluations: phis for the gate, phis for the accepted
#: state, and the three fields the concentration update reads. Each of the nine later sub-steps
#: refreshes the two fields the re-partition rewrote. The exchanges of the concentration
#: operator (its operand and D_eff) are its own and not counted here.
FIXED_EXCHANGES = {"explicit": 5, "subcycled": 5 + 2 * 9, "linearly_implicit": 5}


def _stack(results: list[dict], key: str, step: int, quantity: str) -> np.ndarray:
    return np.concatenate([r["slab"][key]["states"][step][quantity] for r in results], axis=0)


def _compare(ranks: int, cases: list[tuple[str, str, str]], root: str) -> list[dict]:
    return run_ranks(
        ranks,
        rank_kks_implicit_compare,
        cases,
        root,
        ti_init_kwargs=ti_init_kwargs("f64"),
        timeout=1800,
    )


@pytest.mark.parametrize("ranks", [2, pytest.param(3, marks=pytest.mark.slow)])
@pytest.mark.parametrize("update", list(CASES))
def test_x_slab_matches_serial(update: str, ranks: int, tmp_path) -> None:
    results = _compare(ranks, CASES[update], str(tmp_path))
    failures, report = [], []
    for case in CASES[update]:
        name, key = case[0], "/".join(case)
        serial = results[0]["serial"][key]
        runs = [r["slab"][key] for r in results]
        for step, reference in enumerate(serial["solve"]):
            label = f"{key}[{step}]"
            solve = runs[0]["solve"][step]
            assert all(r["solve"][step] == solve for r in runs), label
            assert solve["status"] == reference["status"] == "converged", label
            assert solve["c_substeps"] == reference["c_substeps"], label
            assert {r["exchanges"][step] for r in runs} == {FIXED_EXCHANGES[update]}, label
            if abs(solve["newton"] - reference["newton"]) > 1:
                failures.append(f"{label}: Newton {solve['newton']} vs {reference['newton']}")
            if update == "linearly_implicit":
                iters, serial_iters = solve["c_linear_iters"], reference["c_linear_iters"]
                if abs(iters - serial_iters) > 2:
                    failures.append(f"{label}: CG {iters} vs {serial_iters}")
            for quantity in COMPARED:
                ref = serial["states"][step][quantity]
                dist = _stack(results, key, step, quantity)
                ratio = violation(dist, ref, RTOL)
                report.append(f"{label}/{quantity}: max|d-s|={np.abs(dist - ref).max():.2e}")
                if not ratio <= 1.0:
                    failures.append(f"{label}/{quantity}: {ratio:.2e} x tolerance")
        # Global reductions give the same bits on every rank.
        history = runs[0]["diagnostics"]
        assert all(r["diagnostics"] == history for r in runs), key
        inventory = np.array([d["inventory"][0] for d in history])
        reference = np.array([d["inventory"][0] for d in serial["diagnostics"]])
        if name in KKS_IMPLICIT_CLOSED:
            assert np.abs(inventory - inventory[0]).max() <= 1.0e-11 * inventory[0], key
            assert np.abs(inventory - reference).max() <= 1.0e-11 * inventory[0], key
        else:
            assert np.abs(inventory - reference).max() <= RTOL * inventory[0], key
            # The reservoir moves the inventory by far more than the tolerance.
            assert abs(reference[-1] - reference[0]) > 1.0e2 * RTOL * reference[0], key
        assert max(d["simplex_error"] for d in history[1:]) <= 1.0e-12, key
        moved = np.abs(serial["states"][-1]["phis"] - serial["start"]["phis"]).max()
        assert moved > 1.0e1 * RTOL, key
    assert not failures, "\n".join(failures + report)
    print(f"\nR={ranks}: " + "; ".join(report))


@pytest.mark.parametrize("update", list(CASES))
def test_one_rank_equals_the_serial_run_bit_for_bit(update, tmp_path, bit_identity_env) -> None:
    cases = [("neumann_2d", update, "gmres"), ("reservoir_2d", update, "gmres")]
    (result,) = _compare(1, cases, str(tmp_path))
    for case in cases:
        key = "/".join(case)
        slab, serial = result["slab"][key], result["serial"][key]
        assert slab["solve"] == serial["solve"], key
        for step, reference in enumerate(serial["states"]):
            for quantity in QUANTITIES:
                np.testing.assert_array_equal(
                    slab["states"][step][quantity],
                    reference[quantity],
                    err_msg=f"{key}[{step}]/{quantity}",
                )


@pytest.mark.parametrize(
    ("update", "skipped"),
    [
        ("explicit", ("D_phi_i", "c_i")),
        ("subcycled", ("antitrapping_current",)),
    ],
)
def test_an_exchange_left_out_after_the_first_step_is_seen(update, skipped, tmp_path) -> None:
    ratio = _faulty_ratios(update, skipped, False, tmp_path)
    assert ratio[0] <= 1.0
    assert ratio[-1] >= 10.0, ratio


@pytest.mark.parametrize("skipped", ["D_phi_i", "c_i"])
def test_a_refresh_left_out_between_substeps_is_seen(skipped, tmp_path) -> None:
    ratio = _faulty_ratios("subcycled", (skipped,), True, tmp_path)
    assert ratio[0] >= 10.0, ratio


def test_a_diffusivity_without_its_exchange_breaks_the_inventory(tmp_path) -> None:
    results = run_ranks(
        2,
        rank_kks_stale_diffusivity,
        str(tmp_path),
        ti_init_kwargs=ti_init_kwargs("f64"),
        timeout=900,
    )
    inventory = [d["inventory"][0] for d in results[0]]
    # The comparison above allows 1e-11 on the same scenario.
    assert max(abs(v - inventory[0]) for v in inventory) >= 1.0e-8 * inventory[0]


def _faulty_ratios(update, skipped, between_substeps, tmp_path) -> list[float]:
    """Per step, the error of c over the tolerance of the comparison."""
    results = run_ranks(
        2,
        rank_kks_implicit_faulty_exchange,
        "neumann_2d",
        update,
        str(tmp_path),
        skipped,
        between_substeps,
        ti_init_kwargs=ti_init_kwargs("f64"),
        timeout=900,
    )
    serial = results[0]["serial"]

    return [
        violation(
            np.concatenate([r["slab"]["states"][step]["c"] for r in results], axis=0),
            reference["c"],
            RTOL,
        )
        for step, reference in enumerate(serial["states"])
    ]
