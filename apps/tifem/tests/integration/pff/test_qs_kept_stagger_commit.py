"""Quasi-static steps kept after an exhausted phase-field stagger are committed.

A tiny TL bar is pulled at one edge of its top face, so the strain, and with it the crack
drive, depends on where the damage is. ``stagger_tol`` lies far below what two passes reach,
so every damaging step ends with the stagger exhausted under ``on_stagger_failure:
accept_best`` (or is a single pass with ``max_stagger: 1``). The step is reported unconverged,
the run goes on, and the step is committed: every old-state archive (``Phi0``, ``History0``,
the plastic state) equals the kept state, and the phase field never decreases when the bar is
unloaded afterwards.
"""

from __future__ import annotations

import gc
import itertools
import os
from typing import Any

import numpy as np
import pytest
from _helpers.tiny_hex8_mesh import hex8_box

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

_LENGTH_M = 1.0e-3
_PULL_M = 1.0e-5  # 1 % nominal strain at the pulled edge


def _bar() -> Any:
    """2 x 1 x 2 HEX8 bar; ``pull`` is the edge x = 0 of the top face."""
    mesh = hex8_box(
        (2, 1, 2),
        (1.0e-3, 0.5e-3, _LENGTH_M),
        {"zmin": "z-", "zmax": "z+", "xmin": "x-", "ymin": "y-"},
    )
    top = mesh.point_sets["zmax"]
    mesh.point_sets["pull"] = top[mesh.XYZnp[top, 0] < 1.0e-12].astype(np.int32)
    return mesh


def _config(*, plastic: bool, max_stagger: int, tmp_path) -> dict[str, Any]:
    material: dict[str, Any] = {
        "id": 0,
        "regions": [0],
        "type": "JohnsonCook" if plastic else "Elastic",
        "Physical": {"rho": 7850.0, "cp": 450.0, "taylor_quinney": 0.9},
        "Elastic": {"E": 210.0e9, "nu": 0.30},
        "PF_model": {
            "pf_type": "spall",
            "params": {"model": "at2_miehe", "Gc": 500.0, "ell": 5.0e-4},
        },
    }
    if plastic:
        material["Plastic"] = {
            "A": 400.0e6,
            "B": 510.0e6,
            "n": 0.26,
            "C": 0.0,
            "m": 1.03,
            "edot0": 1.0,
            "T_ref": 293.0,
            "T_melt": 1793.0,
        }
    # Elastic: the pull falls from 0.75 to 0 of _PULL_M over four steps (damage at the first
    # step, unloading after it). Plastic: a monotone pull to half of _PULL_M, so every step yields.
    start, end = (_PULL_M, 0.0) if not plastic else (0.0, 0.5 * _PULL_M)
    return {
        "name": "qs_kept_stagger_commit",
        "mesh": {"file": "unused.inp", "element_type": "hex8", "dim": 3},
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "total_lagrangian",
                "analysis_type": "quasi_static",
            },
            "damage": {
                "enabled": True,
                "model": "phase_field",
                "pf_type": "spall",
                "solver_approach": "history",
            },
        },
        "materials": [material],
        "boundary_conditions": {
            "dirichlet": [
                {"field": "displacement", "region": "zmin", "components": ["z"], "value": 0.0},
                {"field": "displacement", "region": "xmin", "components": ["x"], "value": 0.0},
                {"field": "displacement", "region": "ymin", "components": ["y"], "value": 0.0},
                {
                    "field": "displacement",
                    "region": "pull",
                    "components": ["z"],
                    "value": {
                        "type": "ramp",
                        "start": start,
                        "end": end,
                        "t_start": 0.0,
                        "t_end": 1.0,
                    },
                },
            ]
        },
        "solver": {
            "time": {"total": 1.0, "dt": 0.25, "n_steps": 4},
            "mechanical": {
                "type": "newton_krylov",
                "linear_solver": "cg",
                "preconditioner": "diagonal",
                "rtol": 1.0e-10,
            },
            "damage": {
                "type": "staggered_iteration",
                "max_stagger": max_stagger,
                "stagger_tol": 1.0e-14,
                "on_stagger_failure": "accept_best",
            },
        },
        "output": {"directory": str(tmp_path / "out"), "mode": "step_count", "frequency": 1000},
        "optimization": {"ti_type": "f64"},
    }


def _run(raw: dict[str, Any], monkeypatch) -> tuple[list[Any], list[dict[str, np.ndarray]]]:
    """Run the bar; return each step's ``StepResult`` and its fields right after the step."""
    import taichi as ti

    from tifem.Sim_managers.allocation.field_registry import get_old_state_pairs
    from tifem.Sim_managers.config.predicates import (
        has_finite_strain_plasticity,
        has_plasticity,
        pf_drive_field_names,
    )
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.factories.mesh_factory import MeshFactory
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    # Free the previous program's cyclic garbage before the reset (see lesson L507).
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)
    config = SimConfig(**raw)
    monkeypatch.setattr(
        MeshFactory,
        "create",
        staticmethod(lambda _c: _bar()),
    )
    manager = UnifiedSimManager(config=config)
    strategy = manager.strategy
    pairs = get_old_state_pairs(
        config.physics,
        has_plasticity=has_plasticity(config),
        has_finite_strain_plasticity=has_finite_strain_plasticity(config),
        pf_drive_fields=pf_drive_field_names(config),
    )
    names = sorted({name for pair in pairs for name in pair})
    results: list[Any] = []
    states: list[dict[str, np.ndarray]] = []
    step = strategy._step

    def recording_step():
        result = step()
        sim = strategy._sim
        results.append(result)
        states.append(
            {
                n: np.array(getattr(sim, n).to_numpy(), copy=True)
                for n in names
                if hasattr(getattr(sim, n, None), "to_numpy")
            }
        )
        return result

    monkeypatch.setattr(strategy, "_step", recording_step)
    manager.run()
    return results, states


def _assert_committed(state: dict[str, np.ndarray], pairs: list[tuple[str, str]]) -> None:
    for current, old in pairs:
        np.testing.assert_array_equal(state[old], state[current], err_msg=f"{old} != {current}")


@pytest.mark.parametrize("max_stagger", [2, 1])
def test_kept_stagger_step_commits_phase_field_and_history(max_stagger, tmp_path, monkeypatch):
    raw = _config(plastic=False, max_stagger=max_stagger, tmp_path=tmp_path)
    results, states = _run(raw, monkeypatch)

    assert len(results) == 4, "the run must go on after the kept steps"
    assert results[0].converged is False, "the first step must exhaust the stagger"
    assert not any(r.solver_failed for r in results)
    assert states[0]["Phi"].max() > 0.05, "the first step must damage the bar"
    for result, state in zip(results, states, strict=True):
        if not result.converged:
            _assert_committed(state, [("Phi", "Phi0"), ("History", "History0")])
    for before, after in itertools.pairwise(states):
        assert np.all(after["Phi"] >= before["Phi"]), (
            f"phi decreased by up to {np.max(before['Phi'] - after['Phi']):.3e}"
        )


def test_kept_stagger_step_commits_plastic_state(tmp_path, monkeypatch):
    results, states = _run(_config(plastic=True, max_stagger=2, tmp_path=tmp_path), monkeypatch)

    assert len(results) == 4
    kept = [i for i, r in enumerate(results) if not r.converged and not r.solver_failed]
    assert kept, "at least one step must exhaust the stagger"
    plastic = [n for n in ("ep_t", "PEEQ") if n in states[-1] and f"{n}0" in states[-1]]
    assert plastic, f"no plastic old-state pair among {sorted(states[-1])}"
    assert max(states[kept[-1]][n].max() for n in plastic) > 0.0, "the pull must yield the bar"
    for i in kept:
        _assert_committed(states[i], [(n, f"{n}0") for n in plastic])
    for i in kept:
        _assert_committed(states[i], [("Phi", "Phi0"), ("History", "History0")])


@pytest.mark.parametrize("status", ["stagnated", "failed"])
def test_stagnated_newton_step_is_committed_and_a_failed_one_is_not(status, tmp_path, monkeypatch):
    """The first Newton solve of the run is reported ``status`` (the real solve converged).

    ``stagnated`` is kept without a cut-back, so the step must be committed: every old-state
    archive equals the kept state, and the next step starts from it. ``failed`` is cut back:
    that attempt must leave the archives untouched.
    """
    from tifem.Sim_managers.strategies.quasi_static import QuasiStaticStrategy

    real_newton = QuasiStaticStrategy._newton_solve
    calls = [0]

    def newton(self, r_ref=None):
        converged, iters, r_norm = real_newton(self, r_ref=r_ref)
        if calls[0] == 0:
            self._last_newton_diagnostics["status"] = status
            self._last_newton_diagnostics["reason"] = f"{status} (forced by the test)"
            converged = False
        calls[0] += 1
        return converged, iters, r_norm

    monkeypatch.setattr(QuasiStaticStrategy, "_newton_solve", newton)
    raw = _config(plastic=False, max_stagger=1, tmp_path=tmp_path)
    results, states = _run(raw, monkeypatch)

    first, state = results[0], states[0]
    assert first.metadata["newton"]["status"] == status
    assert state["Phi"].max() > 0.05, "the first attempt must damage the bar"
    if status == "stagnated":
        assert first.converged is False and first.solver_failed is False
        assert len(results) == 4
        _assert_committed(
            state, [("Phi", "Phi0"), ("History", "History0"), ("Displacement", "Displacement0")]
        )
        # The next step starts from the committed state: its phase field never falls below it.
        assert np.all(states[1]["Phi0"] >= state["Phi"])
    else:
        assert first.solver_failed is True
        assert not np.any(state["Phi0"]), "a failed attempt must not commit the phase field"
        assert not np.any(state["History0"]), "a failed attempt must not commit the history"
        assert len(results) > 4, "the failed attempt is cut back and retried"
