"""tools/demo_vv.py: lane coverage, the output digest, the two-host comparison.

No demo and no Taichi kernel runs here: the digest and compare tests build synthetic
outputs in the FastDump / tifft-chunk / npz / csv / json layouts the demos write, and the
run tests start a stand-in ``run.py``.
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
    # every active demo runs at least once on all the hosts it supports (both hosts unless
    # HOST_SUPPORT declares fewer, with a reason) and never on a host it does not support
    assert vv.host_support_problems(demos=sorted(active)) == []
    both = {r.demo_id for _, r in vv.all_runs() if set(r.hosts) == set(vv.HOSTS)}
    assert both == set(active) - set(vv.HOST_SUPPORT)
    assert set(vv.HOST_SUPPORT) <= set(active)
    ids = [r.run_id for _, r in vv.all_runs()]
    assert len(ids) == len(set(ids))


def test_a_demo_on_fewer_hosts_needs_a_declared_reason_and_a_lane_on_those_hosts(vv):
    run, support = vv.VVRun, vv.HostSupport
    arm = ("arm64",)
    # undeclared and on one host only: refused, naming the hosts it lacks
    problems = vv.host_support_problems([run("fem/x", "linear", hosts=arm)], {})
    assert problems == [
        "fem/x: no run on all of its hosts (no declaration) ['arm64', 'cuda']; runs cover ['arm64']"
    ]
    # declared without a reason: refused even with a matching lane
    problems = vv.host_support_problems(
        [run("fem/x", "linear", hosts=arm)], {"fem/x": support(arm, "  ")}
    )
    assert problems == ["fem/x: declares hosts ['arm64'] without a reason"]
    # declared with a reason and a lane on exactly those hosts: accepted
    ok = {"fem/x": support(arm, "CPU-only solver")}
    assert vv.host_support_problems([run("fem/x", "linear", hosts=arm)], ok) == []
    # declared, but a run also goes to a host it does not support, or none to its hosts
    problems = vv.host_support_problems([run("fem/x", "linear")], ok)
    assert problems[0].startswith("fem/x: runs on ['cuda']")
    problems = vv.host_support_problems([run("fem/x", "linear", hosts=("cuda",))], ok)
    assert any("no run on all of its declared hosts ['arm64']" in p for p in problems)
    # declaring every host, or a host that does not exist, is not a declaration of fewer
    for hosts in (vv.HOSTS, ("arm64", "rocm"), ()):
        problems = vv.host_support_problems([], {"fem/x": support(hosts, "why")})
        assert any("not a proper subset" in p for p in problems), hosts
    # no shipped declaration: every demo runs on both hosts
    assert vv.HOST_SUPPORT == {}


DIRECT_DEMOS = ("fem/29_ilss_short_beam", "fem/30_curved_beam_four_point")


def test_the_direct_solver_demos_run_on_both_hosts_and_require_cuDSS_on_cuda(vv):
    runs = [r for _, r in vv.all_runs() if r.demo_id in DIRECT_DEMOS]
    assert {r.run_id for r in runs} == {*DIRECT_DEMOS, vv.PRECRACK_DEMO}
    assert {r.run_id for r in vv.LANES["vv_direct"]} == {r.run_id for r in runs}
    for r in runs:
        assert set(r.hosts) == set(vv.HOSTS), r.run_id
        assert r.requires == ("cuda_direct_solver",), r.run_id
        assert r.tol == "implicit" and r.est_cuda_min >= 10, r.run_id
    assert set(vv.REQUIREMENTS) == {"cuda_direct_solver"}
    assert vv.REQUIREMENTS["cuda_direct_solver"][0] == ("cuda",)
    # only the pre-cracked path is judged by its checks alone
    assert [r.run_id for r in runs if r.checks_only] == [vv.PRECRACK_DEMO]
    every = {n for _, r in vv.all_runs() for n in r.requires}
    assert every <= set(vv.REQUIREMENTS)


class _FakeNW:
    def __init__(self, version=49, ops=("sparse.direct_solver",), solver=True):
        self.CAPABILITIES_VERSION = version
        self._ops = set(ops)
        self.sparse = type("sparse", (), {"DirectSolver": object})() if solver else object()

    def supports(self, operation, dtype=None, arch=None):
        return operation in self._ops and (dtype, arch) == ("f64", "cuda")


def test_the_cuda_direct_requirement_names_what_is_missing(vv, monkeypatch, tmp_path):
    import taichi

    lib = tmp_path / "libcudss.so.1"
    lib.write_bytes(b"")
    monkeypatch.setenv("TI_CUDSS_LIBRARY", str(lib))

    def probe(nw):
        if nw is None:
            monkeypatch.delattr(taichi, "nw", raising=False)
        else:
            monkeypatch.setattr(taichi, "nw", nw, raising=False)
        return vv.cuda_direct_solver_requirements()

    ok = probe(_FakeNW())
    assert ok["problem"] is None and ok["field_operands"] and not ok["device_assembly"]
    full = probe(_FakeNW(ops=("sparse.direct_solver", "sparse.assemble_csr_values_into")))
    assert full["problem"] is None and full["device_assembly"]
    # capability 49 and the device assembly are reported, not required
    old = probe(_FakeNW(version=40))
    assert old["problem"] is None and not old["field_operands"]
    assert "not NW_Engine" in probe(None)["problem"]
    no_op = probe(_FakeNW(ops=()))["problem"]
    assert "does not provide sparse.direct_solver for f64 on cuda" in no_op
    assert "ti.nw.sparse.DirectSolver" in probe(_FakeNW(solver=False))["problem"]
    monkeypatch.setenv("TI_CUDSS_LIBRARY", str(tmp_path / "absent.so"))
    assert "is not a file" in probe(_FakeNW())["problem"]
    monkeypatch.delenv("TI_CUDSS_LIBRARY")
    assert "TI_CUDSS_LIBRARY is not set" in probe(_FakeNW())["problem"]


def test_a_run_with_an_unmet_requirement_is_blocked_with_its_reason(vv, monkeypatch, tmp_path):
    import argparse

    reason = "NW_Engine (capabilities version 20) does not provide sparse.direct_solver"
    probe = {"problem": reason, "capabilities_version": 20}
    monkeypatch.setitem(vv.REQUIREMENTS, "cuda_direct_solver", (("cuda",), lambda: probe))

    def never(*_a, **_k):
        raise AssertionError("a blocked run must not start")

    monkeypatch.setattr(vv, "execute", never)
    ns = argparse.Namespace(
        lane="vv_direct",
        host="cuda",
        out=str(tmp_path / "cuda"),
        only=[],
        native=False,
        dry=False,
        prune_over_gb=0.0,
    )
    assert vv.cmd_run(ns) == 1
    digest = json.loads((tmp_path / "cuda" / "digest.json").read_text())
    assert digest["requirements"] == {"cuda_direct_solver": probe}
    assert set(digest["runs"]) == {r.run_id for r in vv.LANES["vv_direct"]}
    for entry in digest["runs"].values():
        assert entry["status"] == "blocked"
        assert entry["reason"] == f"cuda_direct_solver: {reason}"
    # the comparison reports the reason; a blocked side never passes
    entry = digest["runs"]["fem/29_ilss_short_beam"]
    res = vv.compare_runs(entry, entry, "fem/29_ilss_short_beam")
    assert res["verdict"] == "FAIL" and f"a: cuda_direct_solver: {reason}" in res["problems"]


def test_the_precrack_run_is_judged_by_its_checks_on_each_host(vv, tmp_path):
    ok = [{"name": "reference:plateau_N", "passed": True, "detail": ""}]

    def entry(p, checks=ok):
        return {
            "status": "ok",
            "returncode": 0,
            "checks": checks,
            "arrays": {},
            "scalars": {"precrack.json.plateau_N": p},
        }

    gpu, mac = entry(137.04), entry(136.97)
    assert vv.compare_runs(gpu, mac, "fem/29_ilss_short_beam")["verdict"] == "FAIL"
    res = vv.compare_runs(gpu, mac, vv.PRECRACK_DEMO)
    assert res["verdict"] == "PASS" and res["checks_only"]
    assert any("plateau_N" in d for d in res["diagnostics"])
    bad = entry(137.04, [{"name": "reference:plateau_N", "passed": False, "detail": ""}])
    assert vv.compare_runs(bad, mac, vv.PRECRACK_DEMO)["verdict"] == "FAIL"


def _path_entry(vv, tmp_path, demo_id, scale=1.0, failed=False):
    ref = vv.PATH_DEMO_REFERENCES[demo_id]
    root = tmp_path / demo_id.replace("/", "_")
    res = root / "results"
    res.mkdir(parents=True)
    cols = ("step", "lam", "P", "constraint", "work_total", "dissipation_total")
    rows = [",".join(cols)]
    n = int(ref["steps"])
    for i in range(n):
        f = (i + 1) / n
        p = ref["P.max"] * (0.5 - abs(f - 0.6)) * scale  # below the peak row
        rows.append(
            f"{i},{f},{p if i != int(0.6 * n) else ref['P.max'] * scale},linear,"
            f"{ref['work_total.final'] * f * scale},"
            f"{ref['dissipation_total.final'] * f * scale}"
        )
    (res / "roller_history.csv").write_text("\n".join(rows) + "\n")
    (res / "run_info.json").write_text(json.dumps({"completed": True, "steps": n}))
    checks = [{"name": "onset", "passed": not failed}, {"name": "peak", "passed": None}]
    (res / "checks.json").write_text(json.dumps(checks))
    files = sorted(p for p in root.rglob("*") if p.is_file())
    return vv.digest_outputs(root, files)


def test_the_short_beam_is_held_to_its_recorded_states(vv, tmp_path):
    demo_id = "fem/29_ilss_short_beam"

    def verdicts(entry):
        return {c["name"]: c["passed"] for c in vv.demo_checks(demo_id, entry)}

    good = verdicts(_path_entry(vv, tmp_path / "a", demo_id))
    names = (
        "postprocess_checks",
        "path_completed",
        "reference:P.max",
        "reference:work_total.final",
        "reference:dissipation_total.final",
    )
    assert all(good[n] for n in names), good
    off = verdicts(_path_entry(vv, tmp_path / "b", demo_id, scale=1.0 + 1e-5))
    assert not off["reference:P.max"] and not off["reference:work_total.final"]
    bad = verdicts(_path_entry(vv, tmp_path / "c", demo_id, failed=True))
    assert not bad["postprocess_checks"]


CURVED_BEAM = "fem/30_curved_beam_four_point"
# (lam, P, work_total, dissipation_total) of the accepted states of the intact demo 30, one CPU
# thread: the states 39 to 48 that every run shares, then the two continuations on record.
CURVED_BEAM_PATH = {
    "shared": [
        (0.1994134659457, 295.0993069934, 0.1347867604945, 0),
        (0.2001335556682, 295.6988293297, 0.1358503296596, 0.0001457848435037),
        (0.1978299347981, 292.4012511146, 0.1324634306121, 0.0002915696870074),
        (0.1955078586219, 289.0527607787, 0.1290879793407, 0.0004373545305111),
        (0.1919990164496, 283.9446124602, 0.124061585971, 0.0006560317957668),
        (0.188467092992, 278.7424651045, 0.1190931667498, 0.0008747090610224),
        (0.1849183230695, 273.4529947505, 0.1141941301515, 0.001093386326278),
        (0.1813570889829, 268.0807373075, 0.1093728091874, 0.001312063591534),
        (0.177786578043, 262.6288514317, 0.1046355482062, 0.001530740856789),
        (0.1742091692705, 257.0995641917, 0.09998734572273, 0.001749418122045),
    ],
    52: [
        (0.1706266743016, 251.4944469747, 0.09543225700723, 0.001968095387307),
        (0.1652466742609, 242.9473651815, 0.0887820145834, 0.002296111285192),
        (0.1598617884061, 234.2342641232, 0.08235809306882, 0.002624127183076),
    ],
    53: [
        (0.170626673185, 251.4944453802, 0.09543225560173, 0.0019680953873),
        (0.1670404884887, 245.8145856531, 0.09097365051066, 0.002186772652556),
        (0.1634517092788, 240.0607180601, 0.08661440253921, 0.002405449917812),
        (0.158065784317, 231.2925382953, 0.08026771936614, 0.002733465815695),
    ],
}


def _curved_beam_checks(vv, root, steps=52, *, edit=None, info=None):
    """Verdicts by name for a recorded path, its rows changed by ``edit``."""
    rows = np.array(CURVED_BEAM_PATH["shared"] + CURVED_BEAM_PATH[steps])
    if edit is not None:
        rows = edit(rows)
    root.mkdir(parents=True)
    lines = [",".join(str(float(x)) for x in row) for row in rows]
    (root / "roller_history.csv").write_text(
        "\n".join(["lam,P,work_total,dissipation_total", *lines]) + "\n"
    )
    (root / "run_info.json").write_text(
        json.dumps({"completed": True, "steps": steps, **(info or {})})
    )
    (root / "checks.json").write_text(json.dumps([{"passed": True}]))
    entry = vv.digest_outputs(root, sorted(root.iterdir()))
    return {c["name"]: c["passed"] for c in vv.demo_checks(CURVED_BEAM, entry)}


@pytest.mark.parametrize("steps", [52, 53])
def test_the_curved_beam_passes_on_either_round_off_branch_of_its_path(vv, tmp_path, steps):
    """The two recorded runs part at state 49, where the constraint test of an energy step is
    met to within rounding. Their last states differ by 4 % in dissipation; the path does not."""
    run = next(r for r in vv.lane_runs("all", "arm64") if r.run_id == CURVED_BEAM)
    assert run.cpu_threads == 1
    ends = [CURVED_BEAM_PATH[n][-1][3] for n in (52, 53)]
    assert abs(ends[1] / ends[0] - 1.0) > 0.04
    got = _curved_beam_checks(vv, tmp_path / "run", steps)
    assert set(vv.PATH_DROP_REFERENCES[CURVED_BEAM]) <= {n.partition(":")[2] for n in got}
    assert all(got.values()), got


def _scaled(column, factor, first=0):
    def edit(rows):
        rows[first:, column] *= factor
        return rows

    return edit


@pytest.mark.parametrize("steps", [52, 53])
@pytest.mark.parametrize(
    ("edit", "failing"),
    [
        (_scaled(1, 1.0 + 1e-5), {"P.max"}),
        (_scaled(0, 1.0 + 1e-5), {"lam.at_0.90_peak", "lam.at_0.80_peak"}),
        (_scaled(2, 1.0 + 1e-4), {"work_total.at_0.90_peak", "work_total.at_0.80_peak"}),
        (
            _scaled(3, 1.0 + 1e-4),
            {"dissipation_total.at_0.90_peak", "dissipation_total.at_0.80_peak"},
        ),
        # The load after the states both runs share: only the end of the drop sees it.
        (_scaled(1, 1.0 + 1e-4, first=10), {"lam.at_0.80_peak"}),
    ],
    ids=["load", "travel", "work", "dissipation", "late_load"],
)
def test_the_curved_beam_check_still_sees_a_changed_path(vv, tmp_path, steps, edit, failing):
    got = _curved_beam_checks(vv, tmp_path / "run", steps, edit=edit)
    assert failing <= {name.partition(":")[2] for name, ok in got.items() if not ok}, got


def test_the_curved_beam_must_stop_at_its_load_drop_in_about_the_recorded_steps(vv, tmp_path):
    early = _curved_beam_checks(vv, tmp_path / "early", 53, edit=lambda rows: rows[:-1])
    assert not early["path_completed"] and not early["reference:lam.at_0.80_peak"]
    assert early["reference:lam.at_0.90_peak"]
    for name, info in (
        ("many", {"steps": 80}),
        ("few", {"steps": 30}),
        ("no", {"completed": False}),
    ):
        assert not _curved_beam_checks(vv, tmp_path / name, info=info)["path_completed"], name


def test_a_load_that_rises_again_in_the_drop_gives_no_path_value(vv, tmp_path):
    def bump(rows):
        rows[-2, 1] = rows[-3, 1] + 1.0
        return rows

    got = _curved_beam_checks(vv, tmp_path / "run", edit=bump)
    assert not got["reference:lam.at_0.80_peak"] and got["reference:lam.at_0.90_peak"]


def test_precrack_requires_onset_plateau_energy_and_refined_contact(vv, tmp_path):
    run = next(r for r in vv.lane_runs("all", "arm64") if r.run_id == vv.PRECRACK_DEMO)
    assert run.args == ("config_precrack.yaml",)
    assert run.cpu_threads == 2
    metrics = {
        "onset_N": None,
        "first_point_N": 39.0,
        "front_failed_by_stop": False,
        "max_energy_travel_mm": 0.01,
        "plateau_N": 136.993,
        "max_relative_error": 0.005,
        "max_secant_error": 0.4,  # The secant estimate has no acceptance threshold.
        "support_changed": True,
        "support_pitch_mm": 0.25,
        "track_ok": True,
    }
    (tmp_path / "run_info.json").write_text(json.dumps({"completed": True, "steps": 60}))
    (tmp_path / "checks.json").write_text(json.dumps([{"passed": True}]))

    def verdicts(values):
        (tmp_path / "precrack.json").write_text(json.dumps(values))
        entry = vv.digest_outputs(tmp_path, sorted(tmp_path.iterdir()))
        return {c["name"]: c["passed"] for c in vv.demo_checks(run.run_id, entry)}

    history = tmp_path / "roller_history.csv"
    history.write_text("step,lam,P\n0,0.129,130\n")
    assert not verdicts(metrics)["path_completed"]
    history.write_text("step,lam,P\n0,0.13,130\n")
    good = verdicts(metrics)
    assert all(good.values()) and "reference:P.max" not in good
    for key, value in {
        "front_failed_by_stop": True,
        "max_energy_travel_mm": 0.011,
        "plateau_N": 116.09,
        "max_relative_error": 0.006,
        "support_pitch_mm": 1.0,
        "track_ok": False,
    }.items():
        assert not verdicts({**metrics, key: value})[f"reference:{key}"]
        assert not verdicts({k: v for k, v in metrics.items() if k != key})[f"reference:{key}"]


def test_precrack_postprocessing_integrates_energy_and_samples_first_crossings():
    script = REPO_ROOT / "examples/fem/demos/30_curved_beam_four_point/postprocess.py"
    spec = importlib.util.spec_from_file_location("postprocess_30", script)
    assert spec is not None and spec.loader is not None
    beam = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = beam
    spec.loader.exec_module(beam)
    travel = np.array([0.59, 0.61, 0.60, 0.62])
    load = np.array([100.0, 120.0, 116.0, 125.0])
    assert beam.plateau_load(travel, load) == pytest.approx((110 + 120 + 125) / 3)
    assert beam.plateau_load(travel[:-1], load[:-1]) is None

    history = {
        "cohesive_connectivity": np.array([[0, 1, 2, 3], [2, 3, 4, 5], [4, 5, 6, 7]]),
        "start_damage": np.array([[1.0, 1.0], [0.0, 0.0], [0.0, 0.0]]),
        "damage": np.array(
            [
                [[1.0, 1.0], [1.0, 0.1], [1.0, 1.0]],
                [[1.0, 1.0], [1.0, 1.0 - 1e-10], [1.0, 1.0]],
                [[1.0, 1.0], [1.0, 1.0 - 1e-13], [1.0, 1.0]],
            ]
        ),
    }
    assert beam.front_onset(history)[0] == 2
    history["damage"] = history["damage"][:2]
    assert beam.front_onset(history)[0] is None
    history["cohesive_connectivity"][1] = [0, 4, 2, 5]
    with pytest.raises(ValueError, match="shares an edge"):
        beam.front_onset(history)

    # One side-two cube stretches in z with an opening and then closing top interface.
    points = np.vstack([beam._XI, beam._XI[4:]])
    displacement = np.zeros((2, len(points), 3))
    displacement[..., 2] = 0.1 * points[:, 2]
    displacement[:, 8:, 2] += np.array([[0.02], [-0.02]])
    raw = yaml.safe_load(script.with_name("config_precrack.yaml").read_text())
    raw["contact"]["rollers"] = [
        {"name": "support", "axis": [0, 1, 0], "radius": 1.0, "region": "bottom", "penalty": 10.0}
    ]
    run = {
        "raw": raw,
        "meta": {
            "points": points,
            "cells": np.arange(8)[None],
            "region": [1],
            "region_ids": [1],
            "region_angle_rad": [0.0],
            "set_bottom": np.arange(4),
        },
        "history": {
            "displacement": displacement,
            "damage": np.full((2, 1, 4), 0.75),
            "cohesive_connectivity": np.arange(4, 12)[None],
            "lam": np.array([0.0, 1.0]),
        },
        "rollers": [
            {
                "lam": i,
                "support_cx": cx,
                "support_cy": 0,
                "support_cz": -1.6,
                "support_Fx": 0,
                "support_Fy": 0,
                "support_Fz": 0,
            }
            for i, cx in enumerate([-1, 1])
        ],
    }
    stiffness, law = beam.material_cards(raw)
    bulk, interface, contact, changed = beam.stored_energy(run)
    np.testing.assert_allclose(bulk, 8 * 0.5 * stiffness[2, 2] * ((1.1**2 - 1) / 2) ** 2)
    np.testing.assert_allclose(interface, 4 * 0.5 * law["K_n"] * 0.02**2 * np.array([0.25, 1.0]))
    np.testing.assert_allclose(contact, 2 * 0.5 * 10 * 0.5**2)
    np.testing.assert_array_equal(changed, [False, True])

    # Test an interior row and then move the boundary onto the row.
    run["meta"].update(
        leg_element_m=1.0, support_element_m=0.25, half_angle_rad=0.0, support_track_m=[0.5, 1.5]
    )
    raw["contact"]["rollers"][0]["center"] = [-1.3, 0, -1.6]
    seating, track = beam.roller_checks(run)
    assert not seating.passed and track.passed
    run["meta"]["support_track_m"] = [0.5, 1.0]
    assert not beam.roller_checks(run)[1].passed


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
    # Seen: fem/19 and fem/21 von_mises_min.min = 2.6e-9 / 7.5e-9 Pa on CUDA against 0.0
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
    # Seen: fem/10 window failed only on linear_norm.final 1.460e-4 vs 1.474e-4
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
    # Seen in pf/01a: 9 of 1891 cells of handoff_label.npz::phase flip on an argmax tie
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
    # a digest without frame times (an older format) still pairs equal step indices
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
    # the tifem suite reads fem/05's coarse mesh, which no lane runs
    fem05 = REPO_ROOT / "examples/fem/demos/05_quench_block/meshes/block_eighth.inp"
    assert fem05 in every and fem05 not in lane
    # demos whose meshes directory links to another demo's are listed under their own name
    demos = REPO_ROOT / "examples/fem/demos"
    for prefix, name in (("16_*", "notched_bar.inp"), ("18_*", "cube_n32.inp")):
        (demo_dir,) = demos.glob(prefix)
        path = demo_dir / "meshes" / name
        assert path.parent.is_symlink() and path in every, path


def test_native_adapters_are_the_installed_nw_engine_modules(vv):
    shipped = {
        f"{p.parent.name}._nw_engine"
        for p in REPO_ROOT.glob("libs/*/src/*/_nw_engine.py")
        if "def set_path_override(" in p.read_text()
    }
    assert shipped
    assert shipped <= set(vv.native_adapters())


def _fake_adapter(root: Path) -> str:
    pkg = root / "nwfake"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "_nw_engine.py").write_text(
        "_override = None\n\n\n"
        "def set_path_override(path):\n"
        "    global _override\n"
        "    previous, _override = _override, path\n"
        "    return previous\n"
    )
    return "nwfake._nw_engine"


def test_native_twin_forces_the_adapters_in_the_demo_process(vv, tmp_path, monkeypatch):
    from datetime import datetime

    site = tmp_path / "site"
    site.mkdir()
    adapter = _fake_adapter(site)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(site), os.environ.get("PYTHONPATH", "")]))

    demo_dir = tmp_path / "demo"
    demo_dir.mkdir()
    script = demo_dir / "run.py"
    script.write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "import nwfake._nw_engine as nw\n"
        "assert __name__ == '__main__'\n"
        "assert sys.argv == ['run.py', 'case.yaml', '--flag'], sys.argv\n"
        "Path('path.txt').write_text(str(nw._override))\n"
    )
    run = vv.VVRun("fem/example", "linear", args=("case.yaml", "--flag"))
    demo = vv.run_all_demos.Demo(run.demo_id, script)
    shipped, native = vv.with_native([run], [adapter])
    assert shipped is run and native.run_id == "fem/example@native"
    assert native.native == (adapter,) and not native.derived

    entry = vv.execute(shipped, demo, "arm64", tmp_path / "out", 0)
    assert entry["status"] == "ok" and entry["native_paths"] == []
    assert (demo_dir / "path.txt").read_text() == "None"

    entry = vv.execute(native, demo, "arm64", tmp_path / "out", 0)
    assert entry["status"] == "ok", (tmp_path / "out" / entry["log"]).read_text()
    assert (demo_dir / "path.txt").read_text() == "native"
    assert entry["native_paths"] == [adapter]
    assert entry["args"] == ["case.yaml", "--flag"]
    assert entry["wall_s"] > 0
    assert datetime.fromisoformat(entry["ended"]) >= datetime.fromisoformat(entry["started"])


def test_native_twin_keeps_the_demo_exit_code(vv, tmp_path, monkeypatch):
    site = tmp_path / "site"
    site.mkdir()
    adapter = _fake_adapter(site)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(site), os.environ.get("PYTHONPATH", "")]))
    demo_dir = tmp_path / "demo"
    demo_dir.mkdir()
    script = demo_dir / "run.py"
    script.write_text("raise SystemExit(3)\n")
    (twin,) = vv.with_native([vv.VVRun("fem/example", "linear")], [adapter])[1:]
    demo = vv.run_all_demos.Demo(twin.demo_id, script, expected_returncodes=(3,))
    entry = vv.execute(twin, demo, "arm64", tmp_path / "out", 0)
    assert entry["returncode"] == 3 and entry["status"] == "ok"


def test_without_adapters_there_is_no_native_twin(vv):
    run = vv.VVRun("fem/example", "linear")
    assert vv.with_native([run], []) == [run]
    assert vv.native_engine_problem([]) is not None


def test_list_native_counts_a_twin_per_run(vv, capsys, monkeypatch):
    monkeypatch.setattr(vv, "native_adapters", lambda: ["nwfake._nw_engine"])
    vv.main(["list"])
    plain = capsys.readouterr().out.splitlines()
    vv.main(["list", "--native"])
    native = capsys.readouterr().out.splitlines()
    assert native[0] == "native twins force: nwfake._nw_engine"
    lane, host = plain[0].split()[:2]
    runs = int(plain[0].split("runs=")[1].split()[0])
    row = next(line for line in native if line.split()[:2] == [lane, host])
    assert int(row.split("runs=")[1].split()[0]) == 2 * runs


def test_summary_pairs_within_each_digest(vv, tmp_path, capsys):
    paths = []
    for host, shipped in [("cuda", 8), ("arm64", 2)]:
        path = tmp_path / f"{host}.json"
        path.write_text(
            json.dumps(
                {
                    "host": {"label": host},
                    "runs": {
                        "probe@win@native": {"status": "ok", "wall_s": 4},
                        "probe@win": {"status": "ok", "wall_s": shipped},
                        "lost@native": {"status": "fail", "wall_s": 1},
                        "lost": {"status": "ok", "wall_s": 1},
                        "absent": {"status": "missing"},
                    },
                }
            )
        )
        paths.append(str(path))
    assert vv.main(["summary", *paths]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert "probe@win@native\tcuda\tok\t4\t0.500" in lines
    assert "probe@win@native\tarm64\tok\t4\t2.000" in lines
    assert "lost@native\tcuda\tfail\t1\t-" in lines
    assert "absent\tcuda\tmissing\t-\t-" in lines
