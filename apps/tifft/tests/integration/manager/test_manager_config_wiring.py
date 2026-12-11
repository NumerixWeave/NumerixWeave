"""Config keys reach the solve through ``UnifiedSimManager`` (small 4^3 decks).

Loading value types drive the macro strain of a real run, ``solver.mechanical.type`` selects the
outer loop, and the ``debug`` block writes its CSVs, prints, and scans for NaN/Inf.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tifft.Sim_managers.config.schema import SimConfig
from tifft.Sim_managers.run_diagnostics import ITERATION_COLUMNS, STEP_COLUMNS
from tifft.Sim_managers.unified_manager import UnifiedSimManager

_VOIGT = ("eps_xx", "eps_yy", "eps_zz", "eps_xy", "eps_yz", "eps_zx")
_K, _G = 17.3e3, 8.0e3
_LAM = _K - 2.0 * _G / 3.0


def _deck(out: Path, *, n_steps: int, dt: float, damage: bool = False) -> dict[str, Any]:
    """Two-phase sphere deck whose phases share moduli, so the response is closed form."""
    material: dict[str, Any] = {"type": "Elastic", "Elastic": {"K": _K, "G": _G}}
    if damage:
        material["PF_model"] = {
            "pf_type": "spall",
            "params": {"Gc": 1.0, "ell": 0.5, "xi": 1.0, "a1": 1.0, "a2": 0.0},
        }
    deck: dict[str, Any] = {
        "name": "config_wiring",
        # canonical default a1 = 1 is below the AT1 onset floor m + a2 = 2
        "allow_pfczm_nonconvex_onset": True,
        "grid": {"dims": (4, 4, 4), "spacing": 0.25},
        "physics": {"damage": {"enabled": damage, "model": "phase_field" if damage else "none"}},
        "materials": [{"id": i, **material} for i in (0, 1)],
        "microstructure": {
            "type": "random_spheres",
            "params": {
                "nphases": 2,
                "volume_fraction": 0.1,
                "r_min": 1.0,
                "r_max": 2.0,
                "seed": 3,
            },
        },
        "loading": {
            "control": "strain",
            "components": [{"field": f, "value": 0.0} for f in _VOIGT],
        },
        "solver": {
            "time": {"total": n_steps * dt, "n_steps": n_steps, "dt": dt},
            "mechanical": {"linear_solver": "cg", "rtol": 1e-10},
        },
        "output": {"directory": str(out), "format": "npz", "fields": ["stress"]},
    }
    if damage:
        deck["solver"]["damage"] = {"max_stagger": 2, "phi_solver": {"type": "pdas_cg"}}
    return deck


def _set(deck: dict, field: str, value: Any) -> None:
    deck["loading"]["components"][_VOIGT.index(field)] = {"field": field, "value": value}


def _record_macro_history(manager: UnifiedSimManager) -> list[tuple[np.ndarray, np.ndarray]]:
    """Wrap ``mech_step`` to record the volume-mean strain and stress after every solve."""
    history: list[tuple[np.ndarray, np.ndarray]] = []
    real_step = manager.strategy.mech_step
    sd = manager._bridge.sim_data

    def step(*args, **kwargs):
        out = real_step(*args, **kwargs)
        history.append(
            (sd.strain.to_numpy().mean(axis=(0, 1, 2)), sd.stress.to_numpy().mean(axis=(0, 1, 2)))
        )
        return out

    manager.strategy.mech_step = step
    return history


def _hooke(eps: np.ndarray) -> np.ndarray:
    return _LAM * np.trace(eps) * np.eye(3) + 2.0 * _G * eps


def test_cyclic_macro_strain_drives_an_alternating_elastic_stress(tmp_path: Path) -> None:
    n_steps, dt, amp, freq = 8, 0.25, 1e-3, 0.5
    deck = _deck(tmp_path / "out", n_steps=n_steps, dt=dt)
    _set(deck, "eps_xx", {"type": "cyclic", "frequency": freq, "amplitude": amp})
    manager = UnifiedSimManager(config=SimConfig.model_validate(deck))
    history = _record_macro_history(manager)
    results = manager.run()

    assert len(history) == n_steps
    for k, (eps, sig) in enumerate(history):
        target = amp * math.sin(2.0 * math.pi * freq * (k + 1) * dt)
        assert eps[0, 0] == pytest.approx(target, abs=1e-14)
        np.testing.assert_allclose(sig, _hooke(eps), rtol=0, atol=1e-8 * _K * amp)
    signs = np.sign([round(sig[0, 0], 6) for _, sig in history])
    assert {1.0, -1.0} <= set(signs)
    # implicit_stag + auto on a stateless elastic deck takes the single linear solve
    assert {r.diagnostics["mech"]["mechanical_mode"] for r in results} == {"linear"}


def test_tabular_non_proportional_path_and_newton_krylov_type(tmp_path: Path) -> None:
    n_steps, dt = 6, 0.5
    xx = [[0.0, 0.0], [1.0, 1e-3], [3.0, 1e-3]]
    xy = [[0.0, 0.0], [1.0, 0.0], [2.0, 5e-4], [3.0, -5e-4]]
    deck = _deck(tmp_path / "out", n_steps=n_steps, dt=dt)
    _set(deck, "eps_xx", {"type": "tabular", "table": xx})
    _set(deck, "eps_xy", {"type": "tabular", "table": xy})
    deck["solver"]["mechanical"]["type"] = "newton_krylov"
    manager = UnifiedSimManager(config=SimConfig.model_validate(deck))
    history = _record_macro_history(manager)
    results = manager.run()

    for k, (eps, sig) in enumerate(history):
        t = (k + 1) * dt
        want_xx = np.interp(t, *zip(*xx, strict=True))
        want_xy = np.interp(t, *zip(*xy, strict=True))
        assert eps[0, 0] == pytest.approx(want_xx, abs=1e-14)
        assert eps[0, 1] == pytest.approx(want_xy, abs=1e-14)
        np.testing.assert_allclose(sig, _hooke(eps), rtol=0, atol=1e-5)
    # the direction turns: shear starts only after the normal component has stopped growing
    assert history[1][0][0, 1] == pytest.approx(0.0, abs=1e-14)
    assert abs(history[3][0][0, 1]) > 0.0
    assert {r.diagnostics["mech"]["mechanical_mode"] for r in results} == {"newton"}


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def test_debug_csvs_and_printed_diagnostics_on_a_damage_run(tmp_path: Path, capsys) -> None:
    deck = _deck(tmp_path / "out", n_steps=2, dt=0.5, damage=True)
    _set(deck, "eps_xx", {"type": "ramp", "end": 2e-3, "t_end": 1.0})
    deck["debug"] = {
        "print_solver_diagnostics": True,
        "check_nan_inf": True,
        "solver_iteration_csv": str(tmp_path / "diag" / "iterations.csv"),
        "step_diagnostics_csv": str(tmp_path / "diag" / "steps.csv"),
    }
    manager = UnifiedSimManager(config=SimConfig.model_validate(deck))
    results = manager.run()

    steps = _read_csv(tmp_path / "diag" / "steps.csv")
    assert [int(r["step"]) for r in steps] == [0, 1]
    assert tuple(steps[0]) == STEP_COLUMNS
    passes = sum(int(r.diagnostics["pff"]["stagger_iterations"]) for r in results)
    iterations = _read_csv(tmp_path / "diag" / "iterations.csv")
    assert tuple(iterations[0]) == ITERATION_COLUMNS
    assert len(iterations) == passes
    assert {r["step"] for r in iterations} == {"0", "1"}
    printed = capsys.readouterr().out
    assert printed.count("[tifft] step 0 pass") >= 1
    assert "[tifft] step 1 t=" in printed


def _poison_stress_after_step(manager: UnifiedSimManager, step_to_poison: int) -> None:
    real_step = manager.strategy.mech_step
    sd = manager._bridge.sim_data
    calls = {"n": 0}

    def step(*args, **kwargs):
        out = real_step(*args, **kwargs)
        if calls["n"] == step_to_poison:
            sd.stress[1, 2, 3] = np.full((3, 3), np.nan)
            sd.stress[0, 0, 0] = np.full((3, 3), np.inf)
        calls["n"] += 1
        return out

    manager.strategy.mech_step = step


def test_check_nan_inf_raises_on_a_non_finite_stress(tmp_path: Path) -> None:
    deck = _deck(tmp_path / "out", n_steps=3, dt=1.0)
    deck["debug"] = {"check_nan_inf": True}
    manager = UnifiedSimManager(config=SimConfig.model_validate(deck))
    _poison_stress_after_step(manager, 1)
    with pytest.raises(FloatingPointError, match=r"after step 1 .*'stress': 18"):
        manager.run()


def test_check_nan_inf_warns_when_raise_is_off(tmp_path: Path) -> None:
    deck = _deck(tmp_path / "out", n_steps=2, dt=1.0)
    deck["debug"] = {"check_nan_inf": True, "nan_inf_raise": False}
    manager = UnifiedSimManager(config=SimConfig.model_validate(deck))
    _poison_stress_after_step(manager, 0)
    with pytest.warns(RuntimeWarning, match="after step 0"):
        results = manager.run()
    assert len(results) == 2


def test_check_nan_inf_off_leaves_non_finite_values_alone(tmp_path: Path) -> None:
    deck = _deck(tmp_path / "out", n_steps=1, dt=1.0)
    manager = UnifiedSimManager(config=SimConfig.model_validate(deck))
    _poison_stress_after_step(manager, 0)
    assert len(manager.run()) == 1
