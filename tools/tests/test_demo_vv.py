"""tools/demo_vv.py: lane coverage, the output digest, the two-host comparison.

No demo and no Taichi kernel runs here: the digest and compare tests build synthetic
outputs in the FastDump / tifft-chunk / npz / csv / json layouts the demos write.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

TOOLS_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = TOOLS_DIR.parent


@pytest.fixture(scope="module")
def vv():
    spec = importlib.util.spec_from_file_location("demo_vv", TOOLS_DIR / "demo_vv.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _fastdump_step(root: Path, step: int, **fields: np.ndarray) -> None:
    d = root / f"step_{step:06d}"
    d.mkdir(parents=True)
    meta = {"step": step, "fields": {}}
    for name, arr in fields.items():
        arr.tofile(d / f"{name}.bin")
        meta["fields"][name] = {"shape": list(arr.shape), "dtype": str(arr.dtype)}
    (d / "meta.json").write_text(json.dumps(meta))


def _demo_outputs(root: Path, scale: float = 1.0) -> list[Path]:
    rng = np.random.default_rng(7)
    res = root / "results" / "sim"
    for step in range(0, 70, 10):  # 7 steps: subsampled to 4
        stress = (scale * rng.standard_normal((5, 8, 6))).astype(np.float32)
        phi = np.clip(rng.random(9), 0, 1).astype(np.float32)
        _fastdump_step(res, step, stress=stress, phase_field=phi)
    (res / "manifest.json").write_text(json.dumps({"steps": list(range(0, 70, 10))}))
    np.savez(res / "summary.npz", phis=np.full((4, 3), 1 / 3), label=np.array([0, 1, 1, 2]))
    (res / "diag.csv").write_text("step,time,iterations,vz_max\n0,0.0,3,1.5\n1,0.1,4,2.5\n")
    (root / "results" / "summary.json").write_text(
        json.dumps({"stress_error_inf": 1e-15, "force_error_inf": 2e-15, "accepted": True})
    )
    return sorted(p for p in root.rglob("*") if p.is_file())


def test_every_active_demo_is_in_a_lane_and_no_retired_one_is(vv):
    active = vv.active_demos()
    covered = {r.demo_id for _, r in vv.all_runs()}
    assert covered == set(active)
    retired = set(vv.run_all_demos.retired_demos())
    assert not covered & retired
    # every active demo is compared on both hosts at least once (a full run or a window)
    both = {r.demo_id for _, r in vv.all_runs() if set(r.hosts) == set(vv.HOSTS)}
    assert both == set(active)
    ids = [r.run_id for _, r in vv.all_runs()]
    assert len(ids) == len(set(ids))


def test_derived_runs_name_existing_configs_and_shorten_the_load_path(vv, tmp_path):
    active = vv.active_demos()
    for _, run in vv.all_runs():
        if not run.derived:
            continue
        src = active[run.demo_id].run_py.parent / run.config
        assert src.is_file(), src
        (tmp_path / run.config).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
        out = vv.derive_config(run, tmp_path)
        full = yaml.safe_load(src.read_text(encoding="utf-8"))
        got = yaml.safe_load(out.read_text(encoding="utf-8"))
        assert got["output"]["directory"].startswith(full["output"]["directory"] + "_vv")
        if run.window is not None:
            assert got["solver"]["time"]["total"] < full["solver"]["time"]["total"]
            # the BC ramps keep their absolute t_end: a window is a prefix of the full run
            assert got["boundary_conditions"] == full["boundary_conditions"]
        # debug CSVs move with the output directory: the window never writes the full run's
        for key, value in (got.get("debug") or {}).items():
            if key.endswith("_csv") and value:
                assert value != full["debug"][key]
                assert "_vv" in Path(value).parent.as_posix()
        out.unlink()


def test_digest_reads_every_layout_and_subsamples_step_series(vv, tmp_path):
    files = _demo_outputs(tmp_path)
    dig = vv.digest_outputs(tmp_path, files)
    steps = sorted({k.split("/")[2] for k in dig["arrays"] if k.startswith("results/sim/step_")})
    assert steps == ["step_000000", "step_000020", "step_000040", "step_000060"]
    stress = dig["arrays"]["results/sim/step_000060/stress"]
    assert stress["shape"] == [5, 8, 6] and stress["dtype"] == "float32"
    assert len(stress["comp_mean"]) == 6 and stress["nonfinite"] == 0
    phis = dig["arrays"]["results/sim/summary.npz::phis"]
    assert phis["simplex_err"] < 1e-15
    assert dig["arrays"]["results/sim/summary.npz::label"]["counts"] == {"0": 1, "1": 2, "2": 1}
    assert dig["scalars"]["results/sim/diag.csv:vz_max.final"] == 2.5
    assert dig["scalars"]["results/summary.json.accepted"] == 1.0
    assert dig["scalars"]["results/sim/manifest.json.steps[6]"] == 60.0
    # the .bin files belong to their meta.json and are not listed as loose files
    assert not [k for k in dig["files"] if k.endswith(".bin")]


def test_stats_are_order_independent_and_hash_is_bitwise(vv):
    a = np.arange(12.0).reshape(4, 3)
    b = a[::-1].copy()
    sa, sb = vv.array_stats(a), vv.array_stats(b)
    for key in ("min", "max", "mean", "absmax", "l2"):
        assert sa[key] == pytest.approx(sb[key], rel=1e-15)
    assert sa["sha256"] != sb["sha256"]
    tensors = vv.array_stats(np.ones((2, 2, 3, 3)))
    assert tensors["comp_mean"] == [1.0] * 9


def _entry(vv, root: Path, tol: str = "linear", status: str = "ok") -> dict:
    e = {"tol": tol, "status": status, "returncode": 0}
    e.update(vv.digest_outputs(root, sorted(p for p in root.rglob("*") if p.is_file())))
    e["checks"] = vv.demo_checks("fem/24_anisotropic_plasticity", e)
    return e


def test_compare_passes_identical_and_fails_beyond_tolerance(vv, tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "c").mkdir()
    _demo_outputs(tmp_path / "a")
    _demo_outputs(tmp_path / "b")
    _demo_outputs(tmp_path / "c", scale=1.01)
    a, b, c = (_entry(vv, tmp_path / x) for x in "abc")
    assert all(ch["passed"] for ch in a["checks"]), a["checks"]
    same = vv.compare_runs(a, b)
    assert same["verdict"] == "PASS" and same["n_bitwise"] == same["n_arrays"] > 0
    off = vv.compare_runs(a, c)
    assert off["verdict"] == "FAIL"
    assert any("stress" in p for p in off["problems"])
    # 1 % is inside the explicit-dynamics field band (5e-2)
    a["tol"] = "explicit"
    assert vv.compare_runs(a, c)["verdict"] == "PASS"
    c["status"] = "timeout"
    assert vv.compare_runs(a, c)["verdict"] == "FAIL"


def test_f32_dumps_get_an_ulp_floor_not_a_false_fail(vv):
    x = np.linspace(1.0, 2.0, 50, dtype=np.float32)
    y = x.copy()
    y[3] = np.nextafter(y[3], np.float32(3))  # one ulp
    ok, worst, _ = vv.compare_arrays(vv.array_stats(x), vv.array_stats(y), 1e-10)
    assert ok and worst <= 1.0


def test_checks_catch_out_of_bounds_damage_and_nonfinite(vv, tmp_path):
    res = tmp_path / "results" / "sim"
    _fastdump_step(
        res,
        0,
        phase_field=np.array([0.0, 1.2], dtype=np.float32),
        stress=np.array([[np.nan, 0.0]], dtype=np.float32),
    )
    e = vv.digest_outputs(tmp_path, sorted(p for p in tmp_path.rglob("*") if p.is_file()))
    got = {c["name"]: c["passed"] for c in vv.demo_checks("fem/00_elastic_smoke", e)}
    assert got["finite"] is False and got["damage_in_[0,1]"] is False


def test_goose_check_reads_the_committed_golden(vv):
    gold = np.load(
        REPO_ROOT / "apps/tifft/tests/regression/data/goose_linear_elasticity_summary.npz"
    )
    stress = np.broadcast_to(gold["sig_hom"], (4, 4, 4, 3, 3)).copy()
    entry = {
        "arrays": {"results/x/_chunks/step_000000/stress": vv.array_stats(stress, "stress")},
        "scalars": {},
    }
    checks = {
        c["name"]: c for c in vv.demo_checks("fft/03_linear_elasticity_homogenization", entry)
    }
    assert checks["goose:goose_linear_elasticity_summary.npz"]["passed"]
    entry["arrays"]["results/x/_chunks/step_000000/stress"] = vv.array_stats(
        1.01 * stress, "stress"
    )
    checks = {
        c["name"]: c for c in vv.demo_checks("fft/03_linear_elasticity_homogenization", entry)
    }
    assert not checks["goose:goose_linear_elasticity_summary.npz"]["passed"]


def test_compare_cli_reports_one_sided_runs(vv, tmp_path):
    (tmp_path / "a").mkdir()
    _demo_outputs(tmp_path / "a")
    e = _entry(vv, tmp_path / "a")
    head = {"schema": vv.SCHEMA, "lane": "x", "tree_fingerprint": "f", "host": {"label": "cuda"}}
    da = dict(head, runs={"fem/24_anisotropic_plasticity": e, "fem/02_plate_with_hole": e})
    db = dict(head, runs={"fem/24_anisotropic_plasticity": e}, host={"label": "arm64"})
    (tmp_path / "a.json").write_text(json.dumps(da))
    (tmp_path / "b.json").write_text(json.dumps(db))
    rc = vv.main(
        [
            "compare",
            "--a",
            str(tmp_path / "a.json"),
            "--b",
            str(tmp_path / "b.json"),
            "--out",
            str(tmp_path / "r.json"),
        ]
    )
    report = json.loads((tmp_path / "r.json").read_text())
    assert rc == 0
    assert report["runs"]["fem/24_anisotropic_plasticity"]["verdict"] == "PASS"
    assert report["runs"]["fem/02_plate_with_hole"]["verdict"] == "A_ONLY_OK"


def _scalar_run(tol: str, **scalars: float) -> dict:
    return {"tol": tol, "status": "ok", "returncode": 0, "arrays": {}, "scalars": scalars}


def test_near_zero_statistic_is_held_to_its_field_scale_not_to_zero(vv):
    # 294092: fem/19 and fem/21 von_mises_min.min = 2.6e-9 / 7.5e-9 Pa on CUDA against 0.0
    # on arm64, with the von Mises field at ~1e9 Pa; a relative tolerance against 0 failed.
    f = "results/sim/step_diagnostics.csv:"
    base = {
        f + "von_mises_max.max": 1.280115559939e9,
        f + "von_mises_max.final": 1.273532765111e9,
        f + "von_mises_min.max": 5.1091511911e7,
        f + "von_mises_min.n": 683.0,
    }
    cuda = _scalar_run("explicit", **base, **{f + "von_mises_min.min": 2.644715608309037e-09})
    arm = _scalar_run("explicit", **base, **{f + "von_mises_min.min": 0.0})
    assert vv.compare_runs(cuda, arm)["verdict"] == "PASS"
    # the floor is the field scale times the class tolerance, not a free pass: a minimum
    # that moves by 1e-1 x von_mises_max still fails under the explicit field_rtol = 5e-2
    arm["scalars"][f + "von_mises_min.min"] = 1.28e8
    res = vv.compare_runs(cuda, arm)
    assert res["verdict"] == "FAIL" and "von_mises_min.min" in res["problems"][0]
    # a quantity with no sibling scale keeps its own relative tolerance
    lone_a = _scalar_run("linear", **{"r/summary.json.offset": 0.0})
    lone_b = _scalar_run("linear", **{"r/summary.json.offset": 1e-6})
    assert vv.compare_runs(lone_a, lone_b)["verdict"] == "FAIL"
    assert vv._scale_group(f + "von_mises_min.min") == vv._scale_group(f + "von_mises_max.final")
    assert vv._scale_group(f + "vz_min.final") != vv._scale_group(f + "von_mises_min.final")


def test_solver_diagnostics_are_reported_not_judged(vv):
    # 294092: fem/10 window failed only on linear_norm.final 1.460e-4 vs 1.474e-4
    f = "results/sim_vvwin/solver_iteration_diagnostics.csv:"
    s = "results/sim_vvwin/step_diagnostics.csv:"
    a = _scalar_run(
        "implicit",
        **{
            f + "linear_norm.final": 1.4601492410446312e-4,
            f + "nk_initial_norm.max": 2.3381238642299094,
            f + "linear_iters.final": 41.0,
            f + "newton_iter.n": 64.0,
            f + "ls_alpha.min": 0.5,
            f + "peeq_max.max": 0.31,
            f + "peeq_max.final": 0.0123,
            s + "residual_norm.final": 3.1e-9,
            "r/summary.json.force_norm": 12.5,
        },
    )
    b = copy.deepcopy(a)
    b["scalars"].update(
        {
            f + "linear_norm.final": 1.474e-4,
            f + "nk_initial_norm.max": 2.40,
            f + "linear_iters.final": 44.0,
            f + "newton_iter.n": 66.0,  # two more iterations: more rows in the log
            f + "ls_alpha.min": 0.25,
            f + "peeq_max.max": 0.35,  # max over unconverged iterates
            s + "residual_norm.final": 7.0e-9,
        }
    )
    res = vv.compare_runs(a, b)
    assert res["verdict"] == "PASS", res["problems"]
    reported = " ".join(res["diagnostics"])
    for key in ("linear_norm.final", "nk_initial_norm.max", "linear_iters.final"):
        assert key in reported
    assert "newton_iter.n" in reported and "residual_norm.final" in reported
    # the state of the iteration log (its final row) and a state norm are still judged
    b["scalars"][f + "peeq_max.final"] = 0.0124
    b["scalars"]["r/summary.json.force_norm"] = 12.6
    res = vv.compare_runs(a, b)
    assert res["verdict"] == "FAIL"
    assert any("peeq_max.final" in p for p in res["problems"])
    assert any("force_norm" in p for p in res["problems"])
    for name in ("linear_norm", "nk_initial_norm", "residual_norm", "stagger_iter", "nk_exit_flag"):
        assert vv.is_solver_diagnostic(name), name
    for name in ("force_norm", "normal", "von_mises_max", "converged", "peeq_max"):
        assert not vv.is_solver_diagnostic(name), name
    # an array of residuals is a diagnostic too
    arr = {"results/x.npz::residual_history": vv.array_stats(np.array([1.0, 1e-3, 1e-8]))}
    arr2 = {"results/x.npz::residual_history": vv.array_stats(np.array([1.0, 2e-3, 3e-8]))}
    ra = dict(_scalar_run("linear"), arrays=arr)
    rb = dict(_scalar_run("linear"), arrays=arr2)
    res = vv.compare_runs(ra, rb)
    assert res["verdict"] == "PASS" and "residual_history" in res["diagnostics"][0]


def _label_run(vv, tol: str, labels: np.ndarray, cells: bool = True) -> dict:
    stats = vv.array_stats(labels, "phase")
    if not cells:
        stats.pop("cells")  # a digest written before per-cell labels
    return dict(_scalar_run(tol), arrays={"r/handoff_label.npz::phase": stats})


def test_label_arrays_are_judged_by_changed_cells_not_l2(vv):
    # 294092 pf/01a: 9 of 1891 cells of handoff_label.npz::phase flip on an argmax tie
    # (a mirror-symmetric row); l2 against the pf rtol read 4.9e5 x tol
    base = np.zeros((61, 31), dtype=np.int32)
    base[:, 16:] = 1
    flipped = base.copy()
    flipped[30, 7:16] = 2  # 9 tie cells resolved the other way
    for cells in (True, False):
        res = vv.compare_runs(
            _label_run(vv, "pf", base, cells), _label_run(vv, "pf", flipped, cells)
        )
        assert res["verdict"] == "PASS", res["problems"]
        assert "9/1891" in res["worst_key"] and "label mismatch" in res["worst_key"]
    # a moved phase region (a whole band of columns) is beyond the 1e-2 budget
    moved = base.copy()
    moved[:, 12:16] = 1
    res = vv.compare_runs(_label_run(vv, "pf", base), _label_run(vv, "pf", moved))
    assert res["verdict"] == "FAIL"
    assert "label mismatch 0.129 of cells (244/1891, cells" in res["problems"][0]
    # swaps cancel in the counts (a lower bound) but not cell by cell
    swapped = base.copy()
    swapped[:, 14:18] = 1 - swapped[:, 14:18]
    res = vv.compare_runs(_label_run(vv, "pf", base), _label_run(vv, "pf", swapped))
    assert res["verdict"] == "FAIL" and "244/1891" in res["problems"][0]
    # the NumPy class is bitwise: one flipped cell fails
    one = base.copy()
    one[0, 0] = 1
    assert (
        vv.compare_runs(_label_run(vv, "numpy", base), _label_run(vv, "numpy", one))["verdict"]
        == "FAIL"
    )


def test_energy_ledger_round_off_is_held_to_the_ledger_energy_scale(vv):
    # E_kin_other, W_loads and balance are round-off residuals (~1e-14 of the largest term)
    # that the two hosts round differently; real energy terms are still compared.
    f = "results/sim/erosion_log.csv:"
    base = {
        f + "W_R.min": -26421.127744453,
        f + "KE.final": 173.0,
        f + "E_int_live.final": 6.4,
        f + "n_eroded.final": 100.0,
        f + "balance_rel.final": -1.2e-14,
    }
    cuda = _scalar_run(
        "explicit",
        **base,
        **{
            f + "E_kin_other.final": 2.8e-14,
            f + "W_loads.final": 4.1e-14,
            f + "balance.final": -3.42e-10,
        },
    )
    arm = _scalar_run(
        "explicit",
        **base,
        **{
            f + "E_kin_other.final": 0.0,
            f + "W_loads.final": 5.3e-15,
            f + "balance.final": -2.62e-10,
        },
    )
    assert vv.compare_runs(cuda, arm)["verdict"] == "PASS"
    # a physical term that moves still fails
    moved = copy.deepcopy(arm)
    moved["scalars"][f + "KE.final"] = 175.0
    res = vv.compare_runs(cuda, moved)
    assert res["verdict"] == "FAIL" and "KE.final" in res["problems"][0]
    # a balance residual of 1e-3 on a 2.6e4 ledger is a real imbalance
    moved = copy.deepcopy(arm)
    moved["scalars"][f + "balance.final"] = 1e-3
    res = vv.compare_runs(cuda, moved)
    assert res["verdict"] == "FAIL" and "balance.final" in res["problems"][0]
    # the dimensionless residual is held to the constant itself
    moved = copy.deepcopy(arm)
    moved["scalars"][f + "balance_rel.final"] = 1e-6
    assert vv.compare_runs(cuda, moved)["verdict"] == "FAIL"
    # a CSV without a balance column is not a ledger: its zero keeps the relative rule
    g = "results/sim/other_log.csv:"
    a = _scalar_run("explicit", **{g + "W_R.min": -2.6e4, g + "W_loads.final": 4.1e-14})
    b = _scalar_run("explicit", **{g + "W_R.min": -2.6e4, g + "W_loads.final": 5.3e-15})
    assert vv.compare_runs(a, b)["verdict"] == "FAIL"


def test_field_statistics_in_csv_use_the_field_tolerance(vv):
    # explicit: a CSV vz_max / von_mises_max is a statistic of the dumped field and gets
    # field_rtol (5e-2) like the array; an energy or a reaction force keeps scalar_rtol 1e-3
    f = "results/sim/step_diagnostics.csv:"
    a = _scalar_run(
        "explicit",
        **{f + "vz_max.final": 100.0, f + "von_mises_max.max": 4.1e3, f + "energy.final": 2.0},
    )
    b = copy.deepcopy(a)
    b["scalars"].update({f + "vz_max.final": 101.0, f + "von_mises_max.max": 4.2e3})
    assert vv.compare_runs(a, b)["verdict"] == "PASS"
    b["scalars"][f + "energy.final"] = 2.02  # 1 % on a genuine scalar
    res = vv.compare_runs(a, b)
    assert res["verdict"] == "FAIL" and "energy.final" in res["problems"][0]
    b["scalars"][f + "energy.final"] = 2.0
    b["scalars"][f + "vz_max.final"] = 110.0  # 10 % on the statistic: beyond field_rtol
    assert vv.compare_runs(a, b)["verdict"] == "FAIL"
    assert vv.is_field_statistic("r/summary.json.max_damage")
    assert vv.is_field_statistic(f + "von_mises_min.min")
    assert not vv.is_field_statistic(f + "energy.max") and not vv.is_field_statistic(
        "r/x.json.wave_speed"
    )


def _timed_run(root: Path, times: list[float], dt: float) -> None:
    """A FastDump series dumped at ``times`` plus a per-step log at step ``dt``."""
    res = root / "results" / "sim"
    for t in times:
        step = round(t / dt)
        d = res / f"step_{step:06d}"
        d.mkdir(parents=True)
        u = np.full(8, 1.0 + t)
        u.tofile(d / "u.bin")
        meta = {"step": step, "time": t, "fields": {"u": {"shape": [8], "dtype": "float64"}}}
        (d / "meta.json").write_text(json.dumps(meta))
    n = round(times[-1] / dt)
    rows = [f"{k},{k * dt},{dt},{1.0 + k * dt}" for k in range(1, n + 1)]
    (res / "step_diagnostics.csv").write_text("step,time,dt,vz_max\n" + "\n".join(rows) + "\n")


def test_series_align_by_time_and_a_short_run_fails(vv, tmp_path):
    # CFL-adaptive dt: host a dumps every 0.1 s at dt 0.01, host b every 1/12 s at dt 1/120;
    # same horizon, different step indices, frame and row counts
    _timed_run(tmp_path / "a", [k / 10 for k in range(11)], 0.01)
    _timed_run(tmp_path / "b", [k / 12 for k in range(13)], 1 / 120)
    _timed_run(tmp_path / "c", [k / 12 for k in range(7)], 1 / 120)  # stops at t = 0.5
    a, b, c = (dict(_entry(vv, tmp_path / x, tol="explicit"), checks=[]) for x in "abc")
    assert len(a["frames"]["results/sim/step_#"]) == 11
    res = vv.compare_runs(a, b)
    assert res["verdict"] == "PASS", res["problems"]
    assert res["n_arrays"] == 4  # first, ~1/3, ~2/3, last paired by time
    diag = " ".join(res["diagnostics"])
    assert "vz_max.n" in diag and "frames results/sim/step_#: a 11, b 13" in diag
    res = vv.compare_runs(a, c)
    assert res["verdict"] == "FAIL"
    assert any("run length" in p and "b ends early" in p for p in res["problems"])
    # a digest without frame times (294092) still pairs equal step indices
    old_a, old_b = dict(a), dict(a)
    old_a.pop("frames")
    old_b.pop("frames")
    assert vv.compare_runs(old_a, old_b)["verdict"] == "PASS"
    pairs, notes = vv.align_frames([0, 10], [0, 9], {}, {})
    assert pairs == [(0, 0)] and len(notes) == 2


def test_a_logged_nonconvergence_fails_the_run(vv, tmp_path):
    good = "step 1 ok\nStagger convergence [u]: ||delta||=1e-3, tol=1e-6, NOT converged\n"
    bad = good + "Step 0 did not converge (residual=2.138861e+00, iterations=128)\n"
    assert vv.log_convergence_check(good)["passed"]
    chk = vv.log_convergence_check(bad)
    assert not chk["passed"] and "did not converge" in chk["detail"]
    assert not vv.log_convergence_check("Diverged at iteration 4")["passed"]
    # an old digest (no solver_converged check stored) is re-checked from its log
    (tmp_path / "a").mkdir()
    _demo_outputs(tmp_path / "a")
    e = dict(_entry(vv, tmp_path / "a"), log="logs/x.log")
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "x.log").write_text(bad)
    head = {"schema": vv.SCHEMA, "lane": "x", "tree_fingerprint": "f", "host": {"label": "cuda"}}
    (tmp_path / "d.json").write_text(
        json.dumps(dict(head, runs={"fem/24_anisotropic_plasticity": e}))
    )
    runs, _ = vv._load_runs([str(tmp_path / "d.json")])
    res = vv.compare_runs(runs["fem/24_anisotropic_plasticity"], _entry(vv, tmp_path / "a"))
    assert res["verdict"] == "FAIL"
    assert any("did not converge" in p for p in res["problems"])


def test_accept_best_stagger_passes_within_its_share_and_reports_it(vv):
    # the lines fem/12 prints (explicit_dynamic_pff.py): one per accepted step, one summary
    step = (
        "WARNING Step 79 (t=3.899363e-06): PF stagger did not converge in 3 iterations "
        "(stagger_tol=1.000e-04; max|dphi| per iterate: 1.000e+00, 1.000e+00, 1.000e+00); "
        "accept_best: accepting iterate 3 (max|dphi| = 1.000e+00)\n"
    )

    def summary(n, total):
        return (
            f"WARNING PF stagger: {n} of {total} steps hit max_stagger=3 (accept_best); "
            "largest accepted max|dphi| = 1.000e+00\n"
        )

    chk = vv.log_convergence_check(step * 60 + summary(60, 2836))
    assert chk["passed"], chk
    assert "60 of 2836 steps (2.1%" in chk["detail"] and "accept_best" in chk["detail"]
    # a share past the limit fails, and so does an accepted step with no step total
    assert not vv.log_convergence_check(step * 300 + summary(300, 2836))["passed"]
    assert not vv.log_convergence_check(step)["passed"]
    # accept_last, the quasi-static warning and a real solver failure still fail
    last = step.replace("accept_best", "accept_last")
    assert not vv.log_convergence_check(last + summary(1, 408))["passed"]
    quasi = "Step 4: PF stagger did not converge in 3 iterations (max|dphi| = 1.000e+00)\n"
    assert not vv.log_convergence_check(quasi)["passed"]
    newton = "Step 0 did not converge (residual=2.138861e+00, iterations=128)\n"
    chk = vv.log_convergence_check(step + summary(1, 408) + newton)
    assert not chk["passed"] and "Step 0 did not converge" in chk["detail"]


def test_newton_solved_demo_uses_the_newton_class(vv):
    # fem/02: identical arm64 runs differ by up to 1.6e-5 relative with both converged
    rid = "fem/02_plate_with_hole@win"
    assert vv.tol_class(rid, {"tol": "implicit"}) == "implicit_newton"  # old digest says implicit
    assert vv.TOLERANCES["implicit_newton"]["field_rtol"] == 1e-4
    x = np.linspace(1.0, 2.0, 64)
    a = dict(_scalar_run("implicit"), arrays={"r/step_000001/stress": vv.array_stats(x)})
    b = dict(
        _scalar_run("implicit"), arrays={"r/step_000001/stress": vv.array_stats(x * (1 + 2e-5))}
    )
    assert vv.compare_runs(a, b, rid)["verdict"] == "PASS"
    assert vv.compare_runs(a, b, "fem/23_oriented_fibre_hgo")["verdict"] == "FAIL"  # implicit
    b["arrays"]["r/step_000001/stress"] = vv.array_stats(x * (1 + 5e-4))
    assert vv.compare_runs(a, b, rid)["verdict"] == "FAIL"
    assert {r.tol for _, r in vv.all_runs() if r.demo_id == "fem/02_plate_with_hole"} == {
        "implicit_newton"
    }


SEEDING = REPO_ROOT / "examples" / "damage_seeding"


def _seed_field(demo: str) -> np.ndarray:
    """The demo's analytic seed cap on its grid, as float32 (what the demo would write)."""
    sys.path.insert(0, str(SEEDING))
    try:
        from _demo_common import grid_geometry, load_config, make_point_grid
    finally:
        sys.path.remove(str(SEEDING))
    from tiprpo.pre.damage_seeding.patterns import DamagePatterns3D

    _, run, pc = load_config(SEEDING / demo / "config.yaml")
    grid, h, _ = grid_geometry(run, pc)
    args = {k: v for k, v in pc.items() if k != "type"}
    make = {
        "penny": DamagePatterns3D.penny_shaped_crack,
        "curved_band": DamagePatterns3D.curved_band_ring,
    }[pc["type"]]
    return (float(run["d0"]) * make(**args).eval(make_point_grid(grid, h))).astype(np.float32)


@pytest.mark.parametrize("demo", ["02_pf_czm_penny_crack", "03_pf_czm_curved_band"])
def test_seeding_check_holds_the_relaxed_field_to_its_seed_cap(vv, demo):
    pytest.importorskip("tiprpo")
    seed_field = _seed_field(demo)
    seed = vv.seed_cap_stats(f"damage_seeding/{demo}", [])
    assert seed["peak"] == float(seed_field.max())
    assert seed["frac_gt_0.5"] == float((seed_field > 0.5).mean())
    assert seed["seed_limited"] and seed["keep_core"] and seed["core_min"] > 0.5
    # relaxed fractions of a CUDA run of the d0-scaled seeds: peak = seed peak, and the
    # relaxed fraction below the seed's, which an older check took for the relaxed field's
    relaxed = {"02_pf_czm_penny_crack": 0.005624276620370371}.get(demo, 0.0020616319444444445)
    good = {"max": seed["peak"], "frac_gt": {"0.5": relaxed}}
    assert vv.seed_cap_check(seed, good)["passed"]
    # the seed itself passes (no relaxation at all); each broken contract fails
    assert vv.seed_cap_check(seed, {"max": seed["peak"], "frac_gt": {"0.5": seed["frac_gt_0.5"]}})[
        "passed"
    ]
    over = {"max": seed["peak"], "frac_gt": {"0.5": seed["frac_gt_0.5"] * 1.01}}
    lost_core = {"max": seed["peak"], "frac_gt": {"0.5": 0.9 * seed["core_frac"]}}
    lost_peak = {"max": seed["peak"] - 1e-5, "frac_gt": {"0.5": relaxed}}
    for bad in (over, lost_core, lost_peak):
        assert not vv.seed_cap_check(seed, bad)["passed"], bad


def test_penny_seed_peak_is_the_closed_form_with_the_rim_softening(vv):
    # The nearest cell centres to the disc centre sit at z = h/2, rho = h/sqrt(2)
    # (h = ell0/3, the centre on a cell corner). penny_shaped_crack measures the rim
    # distance through smooth_max0(rho - R, 0.2 ell0), which is ~eps^2 / (4 (R - rho)),
    # not 0, inside the disc, so the unit-peak profile sits ~3e-6 below exp(-1/36), the
    # value an older check required to 1e-6. The seeder scales the profile by run.d0.
    pytest.importorskip("tiprpo")
    seed = vv.seed_cap_stats("damage_seeding/02_pf_czm_penny_crack", [])
    d0, ell0, h = 0.98, 0.5e-3, 0.5e-3 / 3.0
    x, eps = h / np.sqrt(2.0) - 3.0e-3, 0.2 * ell0
    dr = 0.5 * eps * eps / (np.sqrt(x * x + eps * eps) - x)
    closed = np.float32(d0 * np.exp(-((0.5 * h / ell0) ** 2 + (dr / ell0) ** 2)))
    assert seed["peak"] == float(closed)
    assert d0 * np.exp(-1 / 36) - seed["peak"] > 2e-6 * d0


def test_compare_reevaluates_stored_checks_with_the_current_tool(vv, tmp_path):
    (tmp_path / "a").mkdir()
    _demo_outputs(tmp_path / "a")
    e = _entry(vv, tmp_path / "a")
    stale = dict(e, checks=[*e["checks"], {"name": "oracle_stress_force", "passed": False}])
    stale["checks"].append({"name": "taichi_arch", "passed": True, "detail": "cuda"})
    fresh = vv.recheck("fem/24_anisotropic_plasticity", stale)
    names = [c["name"] for c in fresh]
    assert all(c["passed"] for c in fresh) and names.count("oracle_stress_force") == 1
    assert "taichi_arch" in names
    # a status-only entry (missing demo) keeps what it had
    assert vv.recheck("x", {"status": "missing", "checks": []}) == []


RMT_CONFIGS = {
    "vv_rmt_a": ("config_thermal.yaml", "config_thermal_short.yaml"),
    "vv_rmt_b": ("config_thermal_mcv.yaml", "config_thermal_60us.yaml"),
}


def test_rmt_lanes_run_every_thermal_config_with_windows_for_the_long_ones(vv):
    demo_dir = vv.active_demos()["fem/demo_RMT"].run_py.parent
    for lane, configs in RMT_CONFIGS.items():
        runs = vv.LANES[lane]
        assert {r.demo_id for r in runs} == {"fem/demo_RMT"}
        named = {r.config or r.args[0] for r in runs}
        assert named == set(configs)
        for cfg in configs:
            assert (demo_dir / cfg).is_file(), cfg
            mine = [r for r in runs if cfg in (r.config, *r.args)]
            total = yaml.safe_load((demo_dir / cfg).read_text(encoding="utf-8"))["solver"]["time"][
                "total"
            ]
            if float(total) > 2.0e-5:
                # long: CUDA-only full run plus a window on both hosts
                full = [r for r in mine if not r.derived]
                win = [r for r in mine if r.window is not None]
                assert len(full) == 1 and full[0].hosts == ("cuda",), cfg
                assert len(win) == 1 and set(win[0].hosts) == set(vv.HOSTS), cfg
                assert win[0].run_id.endswith("@win")
            else:
                assert len(mine) == 1 and set(mine[0].hosts) == set(vv.HOSTS), cfg
            assert all(r.timeout_s >= 1.5 * 3600 for r in mine)
            assert all(r.timeout_s == 5 * 3600 for r in mine if not r.derived)


def test_staged_meshes_cover_every_lane_config_and_all_demo_meshes_cover_them(vv):
    lane = set(vv.mesh_files())
    rmt = vv.active_demos()["fem/demo_RMT"].run_py.parent
    for cfg in RMT_CONFIGS["vv_rmt_a"] + RMT_CONFIGS["vv_rmt_b"]:
        mesh = yaml.safe_load((rmt / cfg).read_text(encoding="utf-8"))["mesh"]["file"]
        assert Path(os.path.normpath(rmt / mesh)) in lane, cfg
    every = set(vv.all_demo_mesh_files())
    assert lane <= every
    # the tifem suite reads the retired fem/05 mesh, which no lane runs
    fem05 = REPO_ROOT / "examples/fem/demos/05_quench_block/meshes/block_eighth.inp"
    assert fem05 in every and fem05 not in lane
    # demos whose meshes directory links to another demo's are listed under their own name
    demos = REPO_ROOT / "examples/fem/demos"
    for prefix, name in (("16_*", "notched_bar.inp"), ("18_*", "cube_n32.inp")):
        (demo_dir,) = demos.glob(prefix)
        path = demo_dir / "meshes" / name
        assert path.parent.is_symlink() and path in every, path
