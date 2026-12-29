"""Forward-Euler damage subcycling on a plate-impact spall column (demo fem/25 at h = 8 um).

The column's spall viscosity is raised tenfold (``_helpers/forward_euler_subcycling``) so the
unsubcycled run takes ~1.2e3 steps to 0.45 us; the mechanical limit (~1e-9 s) is then about 7
times the forward-Euler damage limit while the spall band forms (onset ~0.31 us). Checks:

* switch off: a ``damage_subcycling`` block with ``enabled: false`` runs bit-identically to no
  block (every recorded step and the final state);
* ``max_substeps: 1`` (one sub-sweep per step, no increment cap): bit-identical to the
  unsubcycled run. The step is the same minimum of the same bounds and the single sub-sweep
  runs the same kernels on the same state; it would differ only on a step whose tangent jumps
  past the step's bound, where the unsubcycled sweep splits per field and the subcycled one
  redoes both fields together (none occurs here);
* subcycled against unsubcycled: damage onset, damage maximum, crack surface energy and the
  free-surface velocity history agree within stated tolerances, and the difference shrinks
  when the mechanical step is refined (both runs at the same capped ``solver.time.dt``);
* the damage-increment cap shortens the step after a step that exceeded it;
* a restart from a checkpoint taken while the cap is active reproduces the uninterrupted run,
  and so does one of the unsubcycled run while the damage reaction limits its step;
* a checkpoint without the reaction tangent, as earlier versions wrote it, loads with a warning:
  the first step is sized by the tangent of the restored state, far below the mechanical limit.
"""

from __future__ import annotations

import json
import logging
import math
import shutil
from contextlib import contextmanager
from functools import partial

import numpy as np
import pytest
from _helpers.forward_euler_subcycling import (
    onset_time,
    run_recorded,
    spall_column_raw,
    velocity_difference,
)

pytestmark = [pytest.mark.slow, pytest.mark.usefixtures("fresh_taichi_cpu_runtime")]

_PURE = {"enabled": True, "max_substeps": 1000, "max_damage_increment": 1.0}
_FINE_DT = 2.5e-10  # [s] a quarter of the mechanical limit
_CAP_LIMIT = 0.003  # below the ~0.01 peak nodal rise per step of the uncapped run
_CHECKPOINT_EVERY = 10
_OFF_CHECKPOINT_EVERY = 100


@pytest.fixture(scope="module")
def runs(tmp_path_factory, bit_identity_init_kwargs):
    run = partial(run_recorded, **bit_identity_init_kwargs)
    tmp = tmp_path_factory.mktemp("subcycled_column")
    off_block = {"enabled": False, "max_substeps": 3, "max_damage_increment": 0.2}
    capped = spall_column_raw(
        tmp / "capped",
        subcycling={"enabled": True, "max_substeps": 1000, "max_damage_increment": _CAP_LIMIT},
    )
    off = spall_column_raw(tmp / "off")
    off["restart"] = {
        "checkpoint_frequency": _OFF_CHECKPOINT_EVERY,
        "checkpoint_directory": str(tmp / "off" / "checkpoints"),
    }
    checkpoints = tmp / "capped" / "checkpoints"
    capped["restart"] = {
        "checkpoint_frequency": _CHECKPOINT_EVERY,
        "checkpoint_directory": str(checkpoints),
        "keep_last": 100000,
    }
    out = {
        "off": run(off),
        "off_block": run(spall_column_raw(tmp / "off_block", subcycling=off_block)),
        "one_sweep": run(
            spall_column_raw(
                tmp / "one_sweep",
                subcycling={"enabled": True, "max_substeps": 1, "max_damage_increment": 1.0},
            )
        ),
        "subcycled": run(spall_column_raw(tmp / "subcycled", subcycling=_PURE)),
        "off_fine": run(spall_column_raw(tmp / "off_fine", dt=_FINE_DT)),
        "subcycled_fine": run(
            spall_column_raw(tmp / "subcycled_fine", dt=_FINE_DT, subcycling=_PURE)
        ),
        "capped": run(capped),
    }
    # Restart from the first checkpoint whose step left the increment cap active. The
    # checkpoint of loop step k holds the state after record k (records count from 0).
    cap = out["capped"]["cap"]
    active = [
        k for k in range(_CHECKPOINT_EVERY, len(cap), _CHECKPOINT_EVERY) if cap[k] is not None
    ]
    assert active, "the increment cap never was active at a checkpoint"
    restart_step = active[0]
    restarted = spall_column_raw(
        tmp / "restarted",
        subcycling={"enabled": True, "max_substeps": 1000, "max_damage_increment": _CAP_LIMIT},
    )
    restarted["restart"] = {"restart_from": str(checkpoints), "restart_step": restart_step}
    out["restarted"] = run(restarted)
    out["restart_step"] = restart_step
    # The last checkpoint of the unsubcycled run, as it is and without the reaction tangent.
    last = sorted((tmp / "off" / "checkpoints").glob("step_*"))[-1]
    out["off_restart_step"] = int(last.name.removeprefix("step_"))
    old = tmp / "old_checkpoint" / last.name
    shutil.copytree(last, old)
    metadata = json.loads((old / "metadata.json").read_text())
    assert metadata["controls"].pop("_reaction_k2_spall") > 0.0
    del metadata["control_names"]
    (old / "metadata.json").write_text(json.dumps(metadata))
    for name, folder in (("off_restarted", last.parent), ("off_old", old.parent)):
        raw = spall_column_raw(tmp / name)
        raw["restart"] = {"restart_from": str(folder)}
        with _warnings_of("tifem.Sim_managers.strategies.explicit_forward_euler_pff") as warned:
            out[name] = run(raw)
        out[name]["warned"] = [text for text in warned if "reaction tangent" in text]
    return out


@contextmanager
def _warnings_of(name):
    """The warnings logged under ``name``; ``caplog`` is not there for a module fixture."""
    texts = []
    handler = logging.Handler(logging.WARNING)
    handler.emit = lambda record: texts.append(record.getMessage())
    logger = logging.getLogger(name)
    logger.addHandler(handler)
    try:
        yield texts
    finally:
        logger.removeHandler(handler)


_STATE = ("Phi", "Displacement", "Velocity", "Stress")
_RECORD = ("t", "dt", "v", "phi")


def _assert_bitwise(a, b):
    for key in _RECORD + _STATE:
        np.testing.assert_array_equal(a[key], b[key], err_msg=key)


def test_switch_off_is_bit_identical_to_no_block(runs):
    _assert_bitwise(runs["off"], runs["off_block"])
    assert np.all(runs["off_block"]["n_sub"] == 1)


def test_one_sweep_per_step_is_bit_identical_to_the_unsubcycled_route(runs):
    one = runs["one_sweep"]
    assert one["redos"] == 0
    assert np.all(one["n_sub"] == 1)
    _assert_bitwise(runs["off"], one)


def _difference(ref, run):
    return {
        "onset_01": abs(onset_time(run, 0.1) - onset_time(ref, 0.1)),
        "onset_05": abs(onset_time(run, 0.5) - onset_time(ref, 0.5)),
        "phi_max": abs(run["phi"][-1] - ref["phi"][-1]),
        "crack_energy": abs(run["crack_energy"] / ref["crack_energy"] - 1.0),
        "phi_l2": float(np.linalg.norm(run["Phi"] - ref["Phi"]) / np.linalg.norm(ref["Phi"])),
        "v_rms": velocity_difference(ref, run)[0],
        "v_max": velocity_difference(ref, run)[1],
    }


def test_subcycled_run_matches_the_unsubcycled_one(runs):
    off, sub = runs["off"], runs["subcycled"]
    # Fewer mechanical steps, several damage sub-sweeps per step during spall.
    assert len(sub["dt"]) < 0.5 * len(off["dt"])
    assert sub["n_sub"].max() >= 4
    assert onset_time(off, 0.5) == pytest.approx(0.377e-6, rel=0.02)
    assert off["phi"][-1] > 0.8
    diff = _difference(off, sub)
    print("subcycled vs unsubcycled:", diff)
    # Reference machine: onsets 1.2 and 2.8 ns apart, max damage 3.2e-3, crack energy 3.4 %,
    # free-surface velocity 2.2 m/s RMS and 9.1 m/s max of ~250 m/s.
    assert diff["onset_01"] < 3.0e-9, diff
    assert diff["onset_05"] < 6.0e-9, diff
    assert diff["phi_max"] < 0.01, diff
    assert diff["crack_energy"] < 0.06, diff
    assert diff["v_rms"] < 4.0, diff
    assert diff["v_max"] < 20.0, diff


def test_difference_shrinks_when_the_mechanical_step_is_refined(runs):
    coarse = _difference(runs["off"], runs["subcycled"])
    fine = _difference(runs["off_fine"], runs["subcycled_fine"])
    print("mechanical step ~1e-9 s:", coarse, "\n2.5e-10 s:", fine)
    assert runs["subcycled_fine"]["n_sub"].max() >= 2
    for key in ("phi_l2", "v_rms", "phi_max", "crack_energy"):
        assert fine[key] < 0.5 * coarse[key], (key, coarse, fine)
    assert fine["onset_05"] <= coarse["onset_05"], (coarse, fine)


def test_damage_increment_cap_shortens_the_next_step(runs):
    capped, free = runs["capped"], runs["subcycled"]
    increase, dt, cap = capped["increase"], capped["dt"], capped["cap"]
    triggered = np.flatnonzero(increase > _CAP_LIMIT)
    assert triggered.size > 0
    for k in triggered[triggered < len(dt) - 1]:
        expected = dt[k] * _CAP_LIMIT / increase[k]
        assert cap[k] == pytest.approx(expected, rel=1e-12)
        # The next step takes the cap unless another bound or the end time is smaller.
        assert dt[k + 1] <= expected * (1.0 + 1e-9)
    # The increase per step settles near the limit (no rollback: the triggering step keeps it).
    assert len(dt) > len(free["dt"])
    late = increase[triggered[0] + 5 :]
    assert np.median(late[late > 0]) <= 2.0 * _CAP_LIMIT


def test_restart_with_an_active_cap_reproduces_the_uninterrupted_run(runs):
    full, restarted, k = runs["capped"], runs["restarted"], runs["restart_step"]
    assert restarted["start_step"] == k + 1
    assert full["cap"][k] is not None
    np.testing.assert_array_equal(restarted["dt"], full["dt"][k + 1 :])
    np.testing.assert_array_equal(restarted["t"], full["t"][k + 1 :])
    np.testing.assert_array_equal(restarted["n_sub"], full["n_sub"][k + 1 :])
    for key in _STATE:
        np.testing.assert_array_equal(restarted[key], full[key], err_msg=key)


def test_restart_under_the_reaction_limit_reproduces_the_uninterrupted_run(runs):
    full, restarted, k = runs["off"], runs["off_restarted"], runs["off_restart_step"]
    # The damage limits the step here: the mechanical limit, the first step, is far above it.
    assert full["dt"][k + 1] < 0.5 * full["dt"][0]
    assert restarted["start_step"] == k + 1 and not restarted["warned"]
    for key in _RECORD:
        np.testing.assert_array_equal(restarted[key], full[key][k + 1 :], err_msg=key)
    for key in _STATE:
        np.testing.assert_array_equal(restarted[key], full[key], err_msg=key)


def test_a_checkpoint_without_the_reaction_tangent_restarts_near_the_same_step(runs):
    full, old, k = runs["off"], runs["off_old"], runs["off_restart_step"]
    assert len(old["warned"]) == 1
    assert old["dt"][0] == pytest.approx(full["dt"][k + 1], rel=0.05)
    assert old["phi"][-1] == pytest.approx(full["phi"][-1], rel=0.01)


def test_progress_line_reports_the_sub_sweeps_and_the_governing_bound(runs):
    line = runs["subcycled"]["bounds_line"]
    assert "damage sub-sweeps" in line and "set by" in line and "Phi: reference diffusion" in line
    assert "sub-sweeps" not in runs["off"]["bounds_line"]
    assert math.isfinite(runs["subcycled"]["crack_energy"])
