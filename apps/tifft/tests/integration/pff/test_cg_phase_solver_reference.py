"""The unbounded ``cg`` phase solve against independent references, on the family it accepts.

For AT2 with ``omega = (1-d)^2`` (``model='at2_miehe'``: ``xi = 0``, ``c_alpha = 2``) the local
energy ``Gc/(2 ell) d^2 + (1-kappa) H (1-d)^2`` is quadratic and convex, so one linear solve per
stagger is the exact phase update:

* mass ``K = alpha'' Gc/(c_alpha ell) + (1-kappa) omega'' H = Gc/ell + 2 H'`` with
  ``H' = (1-kappa) H`` (``UniPF_Frac.phase_tangent_coeffs_local_raw``),
* right-hand side ``b = K d - (a0 + s0) = 2 H'`` (``SimDataBridge._compute_b_pf_domain``, with
  ``a0 = Gc/ell d`` and ``s0 = -2 H' (1-d)`` from ``UniPF_Frac.phase_coeffs_local``),

so on a uniform drive the gradient term vanishes and ``d = H' / (H' + Gc/(2 ell))``. On a
heterogeneous grid the reference is the bound-constrained ``pdas_cg`` solve of the same steps:
while the unbounded solution stays inside ``[d_n, 1]`` the box is inactive and both solvers must
return the same field.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import taichi as ti
import yaml

from tifft.Sim_managers.config.schema import SimConfig
from tifft.Sim_managers.unified_manager import UnifiedSimManager

REPO_ROOT = Path(__file__).resolve().parents[5]
DEMO01 = REPO_ROOT / "examples" / "fft" / "demos" / "01_elastic_pff_random_spheres" / "config.yaml"

KAPPA = 1.0e-3  # demo 01 residual stiffness


def _at2_deck(out_dir: Path, phi_solver: dict, *, dims, steps: int, end_strain: float) -> dict:
    """Demo 01 without the seeded crack, AT2/Miehe in both phases, ``eps_xx`` ramped to ``end``."""
    raw = copy.deepcopy(yaml.safe_load(DEMO01.read_text(encoding="utf-8")))
    raw["grid"]["dims"] = list(dims)
    raw["grid"]["spacing"] = 2.0 / dims[0]
    raw["physics"]["damage"].pop("initial_damage")
    raw["physics"]["damage"]["frozen"] = False  # the demo's crack is frozen; this deck evolves
    raw["solver"]["damage"] = {
        "type": "staggered_iteration",
        "max_stagger": 1,
        "stagger_tol": 1.0e-4,
    }
    raw["output"] = {"directory": str(out_dir), "format": "npz", "fields": ["damage"]}
    raw["solver"]["time"] = {"total": 1.0, "n_steps": steps, "dt": 1.0 / steps}
    raw["loading"]["components"][0]["value"]["end"] = end_strain
    for material in raw["materials"]:
        params = material["PF_model"]["params"]
        for key in ("xi", "m", "a1", "a2", "a3"):  # the preset derives them
            params.pop(key, None)
        params["model"] = "at2_miehe"
    raw["solver"]["damage"]["phi_solver"] = phi_solver
    return raw


def _run(raw: dict) -> list[dict]:
    """Run every step on a fresh Taichi runtime; return per-step damage, History and diagnostics."""
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    manager = UnifiedSimManager(config=SimConfig.model_validate(raw))
    sim = manager._bridge.sim_data
    voxel_to_dof = sim.domain_manager.pff_dof_map.voxel_to_dof.to_numpy()
    steps = []
    for result in manager.strategy.execute():
        damage = sim.damage.to_numpy()
        if damage.ndim == 1:  # compact PFF storage
            damage = damage[voxel_to_dof]
        steps.append(
            {
                "damage": damage.copy(),
                "history": sim.History.to_numpy()[voxel_to_dof],
                "pff": result.diagnostics["pff"],
            }
        )
    return steps


def test_homogeneous_at2_cg_matches_closed_form(tmp_path: Path) -> None:
    raw = _at2_deck(
        tmp_path / "out",
        {"type": "cg", "rtol": 1e-12, "maxiter": 200},
        dims=(8, 8, 8),
        steps=3,
        end_strain=0.04,
    )
    # Identical phases: uniform strain, uniform drive, no gradient term.
    raw["materials"][1]["Elastic"] = dict(raw["materials"][0]["Elastic"])
    raw["materials"][1]["PF_model"] = copy.deepcopy(raw["materials"][0]["PF_model"])
    params = raw["materials"][0]["PF_model"]["params"]
    gc, ell = float(params["Gc"]), float(params["ell"])

    steps = _run(raw)

    for step in steps:
        h_eff = (1.0 - KAPPA) * step["history"]
        assert np.ptp(h_eff) <= 1e-12 * h_eff.max()
        expected = h_eff / (h_eff + gc / (2.0 * ell))
        assert step["pff"]["solver_converged"]
        np.testing.assert_allclose(step["damage"], expected, rtol=1e-10, atol=0.0)
    # The ramp must produce real damage, not a trivially small field.
    assert steps[-1]["damage"].max() > 0.3


def test_two_phase_at2_cg_matches_bound_constrained_solve(tmp_path: Path) -> None:
    common = {"dims": (16, 16, 16), "steps": 3, "end_strain": 0.02}
    cg = _run(_at2_deck(tmp_path / "cg", {"type": "cg", "rtol": 1e-12, "maxiter": 2000}, **common))
    # The PDAS outer test compares the free-set CG residual, which the inner CG leaves near
    # inner_rtol * ||r0|| (about 4e-9 here), so the outer tolerance sits above that; a tighter
    # one would stop every reference solve at maxiter, which fails the stagger pass.
    bounded = _run(
        _at2_deck(
            tmp_path / "pdas",
            {"type": "pdas_cg", "rtol": 1e-8, "maxiter": 50, "inner_rtol": 1e-12},
            **common,
        )
    )

    previous = np.zeros_like(cg[0]["damage"])
    for step_cg, step_bounded in zip(cg, bounded, strict=True):
        d_cg = step_cg["damage"]
        # The box [d_n, 1] is inactive for the unbounded solution, so the bounded solver has the
        # same minimiser.
        assert step_cg["pff"]["solver_converged"]
        assert d_cg.min() >= previous.min() and np.all(d_cg >= previous - 1e-12)
        assert d_cg.max() < 1.0
        np.testing.assert_allclose(d_cg, step_bounded["damage"], rtol=0.0, atol=1e-9)
        previous = d_cg
    assert cg[-1]["damage"].max() > 0.3
    assert np.ptp(cg[-1]["damage"]) > 0.1  # heterogeneous: the two phases damage differently
