"""x-slab KKS with cubic anisotropy against the serial run, over loopback ranks.

After one step and after several, every stage output must match the serial run within rtol
1e-10 (f64) or 1e-5 (f32), atol = rtol * max|serial|: the pair fields of stage 1, the rates,
mobility and antitrapping current of stage 2, ``phis`` and ``c``. The ghost planes of the pair
fields must hold the neighbour's values of the same step under the phis topology.

A pair field exchanged in the first step only must fail the comparison by at least 1e3 times
the tolerance. Check mode would not see it: it fills ghost planes with NaN only inside an
exchange, so a skipped one leaves finite, old values.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from tipf_cubic_programs import (
    PAIR_FIELDS,
    SCENARIOS,
    precision_of,
    rank_compare,
    rank_run,
    rank_stale_field,
)
from tipf_kks_slab_programs import QUANTITIES, STEPS, seam_planes, tolerance, violation
from tipf_slab_programs import run_ranks_by_precision, ti_init_kwargs

from tidist.testing import run_ranks

MARGIN = 1.0e3


@pytest.mark.parametrize("ranks", [1, 2, pytest.param(3, marks=pytest.mark.slow)])
def test_cubic_x_slab_matches_serial_after_every_stage(ranks: int, tmp_path) -> None:
    names = list(SCENARIOS)
    results = run_ranks_by_precision(
        ranks, rank_compare, names, str(tmp_path), precision=precision_of, timeout=1200
    )
    failures, report = [], []
    for name in names:
        serial = results[0]["serial"][name]
        starts = [r["start"][name] for r in results]
        n = SCENARIOS[name][0][0]
        seam = seam_planes(starts, n) or list(range(n))
        for r in results:
            # Six exchanged fields: once at setup, then once per step.
            assert r["exchanges"][name] == 6 + 6 * STEPS
        for key in ("one_step", "steps"):
            for quantity in (*QUANTITIES, *PAIR_FIELDS):
                dist = np.concatenate([r["slab"][name][key][quantity] for r in results], axis=0)
                ref = serial[key][quantity]
                assert dist.dtype == ref.dtype, (name, quantity)
                ratio = violation(dist, ref, tolerance(ref.dtype))
                diff = np.abs(dist.astype(np.float64) - ref.astype(np.float64))
                report.append(
                    f"{name}/{key}/{quantity}: max|d-s|={diff.max():.3e} "
                    f"(seam {diff[seam].max():.3e})"
                )
                if not ratio <= 1.0:
                    failures.append(f"{name}/{key}/{quantity}: {ratio:.3e} x tolerance")
        for rank, r in enumerate(results):
            for quantity in PAIR_FIELDS:
                for plane, values in r["slab"][name]["ghosts"][quantity].items():
                    ref = serial["one_step"][quantity][plane]
                    if not violation(values, ref, tolerance(ref.dtype)) <= 1.0:
                        failures.append(f"{name}: rank {rank} ghost {quantity}[{plane}]")
        # The compared run is not the isotropic one, on the planes next to the cuts either.
        isotropic = results[0]["isotropic"][name]["one_step"]["phis_rates"]
        change = np.abs(serial["one_step"]["phis_rates"] - isotropic)[seam].max()
        assert change > 1.0e-2 * np.abs(isotropic[seam]).max(), name
    if ranks == 3:
        assert [r["start"]["cubic_dirichlet_width1_2d"] for r in results] == [0, 2, 3]
        assert [r["start"]["cubic_square_2d"] for r in results] == [0, 11, 21]
    assert not failures, "\n".join(failures + report)
    print(f"\nR={ranks}: " + "; ".join(report))


@pytest.mark.parametrize("skipped", PAIR_FIELDS)
def test_a_stale_pair_field_fails_the_comparison(skipped: str, tmp_path) -> None:
    results = run_ranks(
        3,
        rank_stale_field,
        "cubic_square_2d",
        str(tmp_path),
        skipped,
        ti_init_kwargs=ti_init_kwargs("f64"),
        timeout=900,
    )
    serial = results[0]["serial"]
    rtol = tolerance(np.dtype(np.float64))

    def ratio(key: str) -> float:
        phis = np.concatenate([r["slab"][key]["phis"] for r in results], axis=0)
        return violation(phis, serial[key]["phis"], rtol)

    assert ratio("one_step") <= 1.0
    assert ratio("steps") >= MARGIN, ratio("steps")


def test_run_entry_point_records_the_pair_fields_and_exports_the_state(tmp_path) -> None:
    name = "cubic_case5_2d"
    results = run_ranks(
        2, rank_run, name, str(tmp_path), ti_init_kwargs=ti_init_kwargs("f64"), timeout=900
    )
    assert [r["steps"] for r in results] == [2, 2]
    out = tmp_path / "x_slab" / name
    metadata = json.loads((out / "run_metadata.json").read_text())
    assert metadata["experimental_options"] == [
        "physics.anisotropy.kind='cubic'",
        "parallel.decomposition",
    ]
    for rank, r in enumerate(results):
        record = json.loads((out / f"parallel_rank{rank:04d}.json").read_text())
        allocations = {entry["field"]: entry for entry in record["allocations"]}
        assert allocations["anisotropy"]["components"] == 6
        assert allocations["anisotropy_term"]["components"] == 12
        # One neighbour each; a plane of f64 values with 6 and 12 components.
        plane = r["storage"][1] * 8
        exchanged = record["exchange_bytes_per_refresh"]
        assert exchanged["anisotropy"]["sent"] == 6 * plane
        assert exchanged["anisotropy_term"]["sent"] == 12 * plane
    with (
        np.load(out / "handoff_continuous.npz") as got,
        np.load(tmp_path / "serial" / name / "handoff_continuous.npz") as want,
    ):
        for field in ("phis", "c", "c_i", "T"):
            assert violation(got[field], want[field], tolerance(want[field].dtype)) <= 1.0, field
