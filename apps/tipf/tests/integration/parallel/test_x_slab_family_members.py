"""x-slab family members outside the scenario tables of the KKS and IMEX comparisons.

- KKS with ``phis`` bounded along the cut axis and ``c`` periodic: the slab partition is
  bounded, the c-topology intermediates wrap. Every stage quantity after one and several
  steps against the serial run; the same run with the antitrapping exchange skipped after
  the first step, and with only the periodic wrap dropped, must each fail by far.
- KKS in 2-D single precision.
- KKS with Dirichlet faces on ``phis`` (three-component values): on x_max of a 4-plane grid,
  whose last rank owns one plane at R = 3, and on both x faces with different values; the
  face values hold exactly on the owned planes after every step.
- Binary IMEX in 3-D single precision with Dirichlet faces on the cut axis, against the
  serial run with the same solve outcome on every rank.

Tolerances: rtol 1e-10 (f64) and 1e-5 (f32), atol = rtol·max|serial|.
"""

from __future__ import annotations

import numpy as np
import pytest
from tipf_family_programs import (
    IMEX_EXTRA,
    KKS_EXTRA,
    PHIS_DIRICHLET,
    precision,
    rank_imex_compare,
    rank_kks_compare,
    rank_kks_faulty_exchange,
    rank_kks_without_wrap,
)
from tipf_kks_slab_programs import QUANTITIES, STEPS, tolerance, violation
from tipf_slab_programs import run_ranks_by_precision, ti_init_kwargs

from tidist.testing import run_ranks

MARGIN = 1.0e3


@pytest.mark.parametrize("ranks", [2, 3])
def test_kks_family_members_match_serial(ranks: int, tmp_path) -> None:
    names = list(KKS_EXTRA)
    results = run_ranks_by_precision(
        ranks, rank_kks_compare, names, str(tmp_path), precision=precision, timeout=900
    )
    failures, report = [], []
    for name in names:
        serial = results[0]["serial"][name]
        for r in results:
            assert r["exchanges"][name] == 4 + 4 * STEPS
        for key in ("one_step", "steps"):
            for quantity in QUANTITIES:
                dist = np.concatenate([r["slab"][name][key][quantity] for r in results], axis=0)
                ref = serial[key][quantity]
                ratio = violation(dist, ref, tolerance(ref.dtype))
                diff = np.abs(dist.astype(np.float64) - ref.astype(np.float64)).max()
                report.append(f"{name}/{key}/{quantity}: max|d-s|={diff:.3e}")
                if not ratio <= 1.0:
                    failures.append(f"{name}/{key}/{quantity}: {ratio:.3e} x tolerance")
        if name in PHIS_DIRICHLET:
            phis = np.concatenate([r["slab"][name]["steps"]["phis"] for r in results], axis=0)
            for face, value in PHIS_DIRICHLET[name].items():
                plane = phis[0] if face == "x_min" else phis[-1]
                assert np.array_equal(plane, np.broadcast_to(value, plane.shape)), (name, face)
    starts = [r["start"]["phis_dirichlet_width1_2d"] for r in results]
    if ranks == 3:
        assert starts == [0, 2, 3]  # the x_max rank owns one plane
    assert not failures, "\n".join(failures + report)
    print(f"\nR={ranks}: " + "; ".join(report))


def test_kks_mirrored_topology_without_the_wrap_fails_by_far(tmp_path) -> None:
    name = "phis_bounded_c_periodic_2d"
    results = run_ranks(
        3, rank_kks_without_wrap, name, str(tmp_path), ti_init_kwargs=ti_init_kwargs("f64")
    )
    serial = results[0]["serial"]
    rtol = tolerance(np.dtype(np.float64))
    c = np.concatenate([r["slab"]["steps"]["c"] for r in results], axis=0)
    assert violation(c, serial["steps"]["c"], rtol) >= MARGIN


def test_kks_mirrored_topology_detects_a_missing_exchange(tmp_path) -> None:
    name = "phis_bounded_c_periodic_2d"
    results = run_ranks(
        3,
        rank_kks_faulty_exchange,
        name,
        str(tmp_path),
        ("antitrapping_current",),
        ti_init_kwargs=ti_init_kwargs("f64"),
    )
    serial = results[0]["serial"]
    rtol = tolerance(np.dtype(np.float64))

    def gathered(key: str) -> np.ndarray:
        return np.concatenate([r["slab"][key]["c"] for r in results], axis=0)

    assert violation(gathered("one_step"), serial["one_step"]["c"], rtol) <= 1.0
    assert violation(gathered("steps"), serial["steps"]["c"], rtol) >= MARGIN


@pytest.mark.parametrize("ranks", [2, 3])
def test_imex_family_members_match_serial(ranks: int, tmp_path) -> None:
    names = list(IMEX_EXTRA)
    results = run_ranks_by_precision(
        ranks, rank_imex_compare, names, str(tmp_path), precision=precision, timeout=600
    )
    failures, report = [], []
    for name in names:
        serial = results[0]["serial"][name]
        assert len({r["exchanges"][name] for r in results}) == 1
        assert {r["lift_refreshes"][name] for r in results} == {1}
        for k in range(len(serial["phis"])):
            dist = np.concatenate([r["slab"][name]["phis"][k] for r in results], axis=0)
            ref = serial["phis"][k]
            solves = [r["slab"][name]["solve"][k] for r in results]
            assert all(s == solves[0] for s in solves), (name, k, solves)
            assert dist.dtype == ref.dtype, (name, k)
            slab_iters, serial_iters = solves[0]["iters"], serial["solve"][k]["iters"]
            assert slab_iters > 0, (name, k)
            if abs(slab_iters - serial_iters) > 1:
                failures.append(f"{name}[{k}]: iterations {slab_iters} vs {serial_iters}")
            ratio = violation(dist, ref, tolerance(ref.dtype))
            diff = np.abs(dist.astype(np.float64) - ref.astype(np.float64)).max()
            report.append(f"{name}[{k}]: max|d-s|={diff:.2e}, iters {slab_iters}/{serial_iters}")
            if not ratio <= 1.0:
                failures.append(f"{name}[{k}]: {ratio:.3e} x tolerance")
    assert not failures, "\n".join(failures + report)
    print(f"\nR={ranks}: " + "; ".join(report))
