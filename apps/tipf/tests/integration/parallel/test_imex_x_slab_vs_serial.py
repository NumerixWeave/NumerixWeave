"""x-slab binary Allen-Cahn ``imex_fd`` (MINRES) against the serial run, through the manager.

Each rank runs the x_slab manager; rank 0 also runs the serial manager in the same process.
Every scenario starts from the tanh front plus a globally indexed perturbation crossing the
slab seams and the periodic edges, and takes several IMEX steps:

- with a tight linear tolerance (f64 1e-13), the owned ``phis`` blocks stacked along x match
  the serial ones within the acceptance tolerance (rtol 1e-10 f64, 1e-5 f32, atol = rtol ·
  max|serial|), on R = 1, 2 and 3 ranks; the f32 scenario runs at its reachable default
  tolerance (1e-5). Iteration counts are recorded: reduction order may move a count by one
  near the threshold, which the test allows and reports rather than loosening a tolerance.
  On one rank the slab step keeps the serial arithmetic, so ``phis`` and every solve
  outcome equal the serial ones bit for bit;
- at the production tolerance (f64 1e-8) the true residuals meet the stopping rule on both
  runs and the iteration counts agree within one;
- a stale operand halo fails the comparison by more than 1e3 times the tolerance;
- a solve that cannot converge raises the same ``RuntimeError`` on every rank at the step
  boundary and leaves ``phis`` at the previous step;
- a failure on one rank while the IMEX strategy is built is raised on every rank;
- dumps and the handoff, written after ``state_sync``, match the serial files, and the rank
  records list the IMEX allocations (212 bytes per point for 3-D f64 without a lift).

The R = 3 parametrisations carry the ``slow`` marker; R = 1 and R = 2 stay in the default run.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from tipf_imex_slab_programs import (
    IMEX_SCENARIOS,
    IMEX_STEPS,
    imex_precision,
    rank_imex_build_failure,
    rank_imex_compare,
    rank_imex_failure,
    rank_imex_lift_failure,
    rank_imex_run,
    rank_imex_stale_operand,
)
from tipf_slab_programs import run_ranks_by_precision, ti_init_kwargs, tolerance, violation

from tidist.testing import run_ranks


def _report(
    results: list[dict], names: list[str], *, bitwise: bool = False
) -> tuple[list[str], list[str], list[str]]:
    failures, report, iteration_moves = [], [], []
    for name in names:
        serial = results[0]["serial"][name]
        for k in range(IMEX_STEPS):
            dist = np.concatenate([r["slab"][name]["phis"][k] for r in results], axis=0)
            ref = serial["phis"][k]
            assert dist.dtype == ref.dtype
            rtol = tolerance(ref.dtype)
            ratio = violation(dist, ref, rtol)
            diff = float(np.max(np.abs(dist.astype(np.float64) - ref.astype(np.float64))))
            solves = [r["slab"][name]["solve"][k] for r in results]
            # Every rank reports the same solve outcome.
            assert all(s == solves[0] for s in solves), (name, k, solves)
            if bitwise:
                if not np.array_equal(dist, ref):
                    failures.append(f"{name}[{k}]: not bitwise equal (max|d-s| {diff:.3e})")
                if solves[0] != serial["solve"][k]:
                    failures.append(f"{name}[{k}]: solve {solves[0]} vs {serial['solve'][k]}")
            slab_iters, serial_iters = solves[0]["iters"], serial["solve"][k]["iters"]
            report.append(f"{name}[{k}]: max|d-s|={diff:.2e}, iters {slab_iters}/{serial_iters}")
            if slab_iters != serial_iters:
                iteration_moves.append(f"{name}[{k}]: {slab_iters} vs serial {serial_iters}")
            if abs(slab_iters - serial_iters) > 1:
                failures.append(f"{name}[{k}]: iterations {slab_iters} vs {serial_iters}")
            if not ratio <= 1.0:
                failures.append(f"{name}[{k}]: {ratio:.3e} x tolerance (max|d-s| {diff:.3e})")
    return failures, report, iteration_moves


@pytest.mark.parametrize("ranks", [1, 2, pytest.param(3, marks=pytest.mark.slow)])
def test_x_slab_imex_matches_serial(ranks: int, tmp_path, request) -> None:
    if ranks == 1:
        request.getfixturevalue("bit_identity_env")
    names = list(IMEX_SCENARIOS)
    results = run_ranks_by_precision(
        ranks, rank_imex_compare, names, str(tmp_path), precision=imex_precision, timeout=600
    )
    failures, report, moves = _report(results, names, bitwise=ranks == 1)
    for name in names:
        exchanges = {r["exchanges"][name] for r in results}
        assert len(exchanges) == 1, (name, exchanges)  # every rank exchanges together
        lifted = "dirichlet" in json.dumps(IMEX_SCENARIOS[name][1])
        assert {r["lift_refreshes"][name] for r in results} == {1 if lifted else 0}
    assert not failures, "\n".join(failures + report)
    print(f"\nR={ranks}: " + "; ".join(report))
    if moves:
        print("iteration counts moved by reduction order: " + "; ".join(moves))


@pytest.mark.parametrize("ranks", [2, pytest.param(3, marks=pytest.mark.slow)])
def test_production_tolerance_meets_the_stopping_rule(ranks: int, tmp_path) -> None:
    names = [n for n in IMEX_SCENARIOS if imex_precision(n) == "f64"]
    results = run_ranks(
        ranks,
        rank_imex_compare,
        names,
        str(tmp_path),
        None,
        ti_init_kwargs=ti_init_kwargs("f64"),
        timeout=600,
    )
    report = []
    for name in names:
        serial = results[0]["serial"][name]["solve"]
        slab = results[0]["slab"][name]["solve"]
        for k in range(IMEX_STEPS):
            for run in (slab[k], serial[k]):
                assert run["status"] == 0
                assert run["residual"] <= max(1e-14, 1e-8 * run["rhs_norm"])
            assert slab[k]["rhs_norm"] == pytest.approx(serial[k]["rhs_norm"], rel=1e-12)
            assert abs(slab[k]["iters"] - serial[k]["iters"]) <= 1
            report.append(
                f"{name}[{k}]: iters {slab[k]['iters']}/{serial[k]['iters']}, "
                f"|r| {slab[k]['residual']:.2e}/{serial[k]['residual']:.2e}"
            )
    print(f"\nR={ranks}: " + "; ".join(report))


def test_stale_operand_halo_fails_by_far(tmp_path) -> None:
    name = "imex_2d_periodic_f64"
    results = run_ranks(
        2, rank_imex_stale_operand, name, str(tmp_path), ti_init_kwargs=ti_init_kwargs("f64")
    )
    serial = results[0]["serial"]["phis"][-1]
    dist = np.concatenate([r["slab"]["phis"][-1] for r in results], axis=0)
    assert violation(dist, serial, tolerance(serial.dtype)) > 1.0e3


@pytest.mark.parametrize("ranks", [2, pytest.param(3, marks=pytest.mark.slow)])
def test_nonconvergence_raises_the_same_error_on_every_rank(ranks: int, tmp_path) -> None:
    results = run_ranks(
        ranks,
        rank_imex_failure,
        "imex_2d_dirichlet_x_f64",
        str(tmp_path),
        ti_init_kwargs=ti_init_kwargs("f64"),
        timeout=600,
    )
    assert {r["type"] for r in results} == {"RuntimeError"}
    assert len({r["message"] for r in results}) == 1
    assert "IMEX implicit substep did not converge" in results[0]["message"]
    assert all(r["unchanged"] for r in results)
    outcomes = {(r["result"]["linear_status"], r["result"]["linear_iters"]) for r in results}
    assert outcomes == {(1, 3)}  # maxiter reached, on every rank
    assert "status=1, iters=3" in results[0]["message"]


@pytest.mark.parametrize("ranks", [2, pytest.param(3, marks=pytest.mark.slow)])
def test_strategy_build_failure_on_one_rank_raises_on_every_rank(ranks: int, tmp_path) -> None:
    results = run_ranks(
        ranks,
        rank_imex_build_failure,
        str(tmp_path),
        ti_init_kwargs=ti_init_kwargs("f64"),
        timeout=600,
    )
    # MemoryError has no closer setup failure type than RuntimeError.
    assert {r["type"] for r in results} == {"RuntimeError"}
    assert len({r["message"] for r in results}) == 1
    assert results[0]["message"].startswith("rank 1: ")
    assert "injected IMEX strategy allocation failure" in results[0]["message"]
    assert [r["cause"] for r in results] == [None, "MemoryError"] + [None] * (ranks - 2)


@pytest.mark.parametrize("ranks", [2, pytest.param(3, marks=pytest.mark.slow)])
def test_lift_state_failure_on_one_rank_raises_on_every_rank(ranks: int, tmp_path) -> None:
    results = run_ranks(
        ranks,
        rank_imex_lift_failure,
        str(tmp_path),
        ti_init_kwargs=ti_init_kwargs("f64"),
        timeout=600,
    )
    assert {r["type"] for r in results} == {"RuntimeError"}
    assert len({r["message"] for r in results}) == 1
    assert results[0]["message"].startswith("rank 1: ")
    assert "injected lift state allocation failure" in results[0]["message"]
    assert [r["cause"] for r in results] == [None, "MemoryError"] + [None] * (ranks - 2)


def _load(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


@pytest.mark.parametrize(
    ("name", "ranks", "per_point"),
    [
        pytest.param("imex_2d_dirichlet_x_f64", 3, 220, marks=pytest.mark.slow),
        ("imex_3d_neumann_f64", 2, 212),
    ],
)
def test_outputs_after_state_sync_and_rank_records(
    name: str, ranks: int, per_point: int, tmp_path
) -> None:
    from tipf.parallel.export import export_field_dumps

    results = run_ranks(
        ranks,
        rank_imex_run,
        name,
        str(tmp_path),
        ti_init_kwargs=ti_init_kwargs("f64"),
        timeout=600,
    )
    assert {r["checks"] for r in results} == {5}  # one collective status check per step
    rtol = tolerance(np.float64)
    final = np.concatenate([r["phis"] for r in results], axis=0)
    assert violation(final, results[0]["serial_phis"], rtol) <= 1.0

    out = tmp_path / "x_slab" / name
    serial_out = tmp_path / "serial" / name
    (tmp_path / "export").mkdir()
    exported = export_field_dumps(out, out_dir=tmp_path / "export")
    assert sorted(int(s) for s in exported.paths) == [0, 2, 4]
    for step in (0, 2, 4):
        dumped = _load(tmp_path / "export" / f"{name}_t{step:06d}.npz")
        reference = _load(serial_out / f"{name}_t{step:06d}.npz")
        assert sorted(dumped) == sorted(reference)
        assert violation(dumped["phis"], reference["phis"], rtol) <= 1.0
    # The step-0 dump holds the state after the first step's sync, not the initial front.
    first = _load(tmp_path / "export" / f"{name}_t000000.npz")["phis"][..., 0]
    assert np.max(np.abs(first - results[0]["serial_ic"])) > 1e-6
    for archive in ("handoff_continuous.npz", "handoff_label.npz"):
        dist, ref = _load(out / archive), _load(serial_out / archive)
        assert sorted(dist) == sorted(ref)
        for key in ref:
            if np.issubdtype(ref[key].dtype, np.floating) and ref[key].ndim > 1:
                assert violation(dist[key], ref[key], rtol) <= 1.0, key
            else:
                np.testing.assert_array_equal(dist[key], ref[key], err_msg=key)

    # Rank records: the IMEX buffers and the operand exchange.
    for rank in range(ranks):
        record = json.loads((out / f"parallel_rank{rank:04d}.json").read_text())
        assert set(record["exchange_bytes_per_refresh"]) == {"imex_operand"}
        fields = {a["field"]: a for a in record["allocations"] if a["kind"] == "field"}
        for expected in ("imex.b", "imex.x", "imex.operand", "imex.helmholtz_scratch"):
            assert expected in fields
        assert {"imex_phi", "imex_rate"} <= set(fields)
        minres = [f for f in fields if f.startswith("imex.minres.")]
        assert len(minres) == 13, minres  # 11 MINRES vectors plus the base's tmp and tmp2
        assert all(fields[f]["int32_ok"] for f in fields)
        per_point_bytes = sum(
            a["components"] * np.dtype(a["dtype"]).itemsize for a in fields.values()
        )
        assert per_point_bytes == per_point, per_point_bytes
