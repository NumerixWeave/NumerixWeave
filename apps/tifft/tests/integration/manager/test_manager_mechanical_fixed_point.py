"""``solver.mechanical.nonlinear_mode: anderson_fixed_point`` through ``UnifiedSimManager``.

The reference is the same deck on the default Krylov route (single linear CG solve, tight
``rtol``): on stateless elastic mechanics both routes solve the same equilibrium, so the
strain, stress and damage fields agree to the solver tolerances. The phase-field solve is
bounded FISTA in every test here.

The same Krylov deck with AT1 coefficients covers damage onset on the default route: the
quadratic law (``m, a1, a2 = 2, 2, -0.5``) nucleates continuously and every solve converges;
``a1 = 1, a2 = 0`` is below the AT1 onset-convexity floor and is refused, and with the override
the first pass past ``H_c`` has a clipped phase tangent mass, FISTA stops at its cap far from a
solution, and ``solver.damage.on_stagger_failure`` decides: ``raise`` (default) stops the run
at that pass; ``accept_last`` keeps the iterate (a large patch at ``d = 1``) and the next CG
solve, facing the ``1/kappa`` stiffness contrast, fails instead.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from nw_capabilities.experimental import ExperimentalOptionWarning
from tifft.Sim_managers.config.schema import SimConfig
from tifft.Sim_managers.unified_manager import UnifiedSimManager

_VOIGT = ("eps_xx", "eps_yy", "eps_zz", "eps_xy", "eps_yz", "eps_zx")


def _deck(
    out: Path,
    *,
    fixed_point: bool,
    damage: bool,
    eps_xx: float,
    n_steps: int,
    tolerance: float = 1e-10,
) -> dict:
    # AT2 damages gradually from zero load; the AT1 threshold snaps a voxel to full damage.
    pf = [
        {"Gc": 1.0, "ell": 0.25, "model": "at2_miehe"},
        {"Gc": 0.5, "ell": 0.25, "model": "at2_miehe"},
    ]
    mechanical: dict[str, Any] = {"linear_solver": "cg", "rtol": 1e-11, "krylov_maxiter": 4000}
    if fixed_point:
        mechanical = {
            "nonlinear_mode": "anderson_fixed_point",
            "fixed_point": {
                "tolerance": tolerance,
                "anderson": {"max_iterations": 1000, "max_evaluations": 3000},
            },
        }
    deck: dict[str, Any] = {
        "name": "mechanical_fixed_point",
        "allow_experimental": fixed_point,
        "grid": {"dims": (8, 8, 8), "spacing": 0.125},
        "physics": {"damage": {"enabled": damage, "model": "phase_field" if damage else "none"}},
        "materials": [
            {
                "id": i,
                "type": "Elastic",
                "Elastic": {"K": (17.3e3, 5.8e3)[i], "G": (8.0e3, 1.0e3)[i]},
                **({"PF_model": {"pf_type": "spall", "params": pf[i]}} if damage else {}),
            }
            for i in (0, 1)
        ],
        "microstructure": {
            "type": "random_spheres",
            "params": {
                "nphases": 2,
                "volume_fraction": 0.2,
                "r_min": 1.0,
                "r_max": 2.0,
                "seed": 7,
            },
        },
        "loading": {
            "control": "strain",
            "components": [
                {
                    "field": f,
                    "value": (
                        {
                            "type": "ramp",
                            "start": 0.0,
                            "end": eps_xx,
                            "t_start": 0.0,
                            "t_end": float(n_steps),
                        }
                        if f == "eps_xx"
                        else 0.0
                    ),
                }
                for f in _VOIGT
            ],
        },
        "solver": {
            "time": {"total": float(n_steps), "n_steps": n_steps, "dt": 1.0},
            "mechanical": mechanical,
        },
        "output": {"directory": str(out), "format": "npz", "fields": ["stress"]},
    }
    if damage:
        deck["solver"]["damage"] = {
            "max_stagger": 8,
            "stagger_tol": 1e-8,
            "phi_solver": {"type": "fista", "rtol": 1e-10, "maxiter": 2000},
        }
    return deck


def _run(deck: dict) -> tuple[UnifiedSimManager, list]:
    manager = UnifiedSimManager(config=SimConfig.model_validate(deck))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalOptionWarning)
        results = manager.run()
    return manager, results


def _fields(manager: UnifiedSimManager) -> dict[str, np.ndarray]:
    sd = manager._bridge.sim_data
    out = {"strain": sd.strain.to_numpy(), "stress": sd.stress.to_numpy()}
    if manager._bridge.damage_full is not None:
        out["damage"] = np.asarray(manager._bridge.damage_full.to_numpy())
    return out


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b)) / max(float(np.max(np.abs(b))), 1e-300))


def test_elastic_fixed_point_reaches_the_krylov_root(tmp_path: Path) -> None:
    kw = {"damage": False, "eps_xx": 1e-3, "n_steps": 2}
    ref, _ = _run(_deck(tmp_path / "ref", fixed_point=False, **kw))
    fp, results = _run(_deck(tmp_path / "fp", fixed_point=True, **kw))
    for res in results:
        mech = res.diagnostics["mech"]
        assert mech["converged"]
        assert mech["mechanical_mode"] == "anderson_reference_fixed_point"
    assert fp._bridge.sim_manager.mechanical_mode == "fixed_point"
    a, b = _fields(fp), _fields(ref)
    assert _rel(a["strain"], b["strain"]) < 1e-8
    assert _rel(a["stress"], b["stress"]) < 1e-8
    manifest = json.loads((tmp_path / "fp" / "manifest.json").read_text())
    record = manifest["mechanical_fixed_point"]
    assert record["tolerance"] == pytest.approx(1e-10)
    assert record["work"]["subproblems"] >= 2
    assert record["work"]["residual_evaluations"] > record["work"]["subproblems"]
    assert "solver.mechanical.nonlinear_mode" in json.dumps(manifest["experimental_options"])


def test_damaged_fixed_point_run_matches_the_krylov_run(tmp_path: Path) -> None:
    kw = {"damage": True, "eps_xx": 8e-3, "n_steps": 3}
    ref, ref_results = _run(_deck(tmp_path / "ref", fixed_point=False, **kw))
    fp, results = _run(_deck(tmp_path / "fp", fixed_point=True, tolerance=1e-9, **kw))
    a, b = _fields(fp), _fields(ref)
    assert float(np.max(b["damage"])) > 0.1, "the reference deck must damage"
    assert _rel(a["damage"], b["damage"]) < 1e-7
    assert _rel(a["stress"], b["stress"]) < 1e-7
    assert [r.diagnostics["mech"]["converged"] for r in results] == [
        r.diagnostics["mech"]["converged"] for r in ref_results
    ]


def test_fixed_point_needs_the_opt_in_and_its_own_mode(tmp_path: Path) -> None:
    deck = _deck(tmp_path / "x", fixed_point=True, damage=False, eps_xx=1e-3, n_steps=1)
    deck["allow_experimental"] = False
    with pytest.raises(ValidationError, match="allow_experimental"):
        SimConfig.model_validate(deck)
    deck = _deck(tmp_path / "x", fixed_point=True, damage=False, eps_xx=1e-3, n_steps=1)
    deck["solver"]["mechanical"]["nonlinear_mode"] = "auto"
    with pytest.raises(ValidationError, match="applies only to"):
        SimConfig.model_validate(deck)
    deck = _deck(tmp_path / "x", fixed_point=True, damage=False, eps_xx=1e-3, n_steps=1)
    deck["solver"]["mechanical"]["preconditioner"] = "reference_green"
    with pytest.raises(ValidationError, match="runs no Krylov solve"):
        SimConfig.model_validate(deck)
    deck = _deck(tmp_path / "x", fixed_point=True, damage=False, eps_xx=1e-3, n_steps=1)
    deck["physics"]["mechanics"] = {"formulation": "finite_strain"}
    with pytest.raises(ValidationError, match="small_strain"):
        SimConfig.model_validate(deck)


@pytest.mark.gpu
@pytest.mark.parametrize("damage", [False, True])
def test_fixed_point_green_and_residual_use_field_cufft(
    require_cufft, tmp_path, monkeypatch, damage
):
    import taichi as ti

    ti.reset()
    ti.init(arch=ti.cuda, default_fp=ti.f64, enable_fallback=False, fast_math=False)
    kw = {
        "fixed_point": True,
        "damage": damage,
        "eps_xx": 8e-3 if damage else 1e-3,
        "n_steps": 3 if damage else 2,
        "tolerance": 1e-9 if damage else 1e-10,
    }
    baseline_deck = _deck(tmp_path / "torch", **kw)
    baseline_deck["solver"]["fft"] = {"backend": "pytorch"}
    baseline, baseline_results = _run(baseline_deck)
    expected = _fields(baseline)

    deck = _deck(tmp_path / "cufft", **kw)
    deck["solver"]["fft"] = {"backend": "cufft", "mechanical_backend": "cufft_fields"}
    if damage:
        deck["solver"]["fft"]["phase_backend"] = "cufft_fields"
    manager = UnifiedSimManager(config=SimConfig.model_validate(deck))
    sd = manager._bridge.sim_data

    def refuse(*args, **kwargs):
        pytest.fail("field-native Anderson hot loop called tensor FFT or staging")

    for method in ("fft3d", "fft_tensor", "ifft_tensor"):
        monkeypatch.setattr(sd.fft, method, refuse)
    for method in ("Calc_Stress", "Copy_PF", "project_stress_perturbation"):
        monkeypatch.setattr(sd, method, refuse)
    results = manager.run()
    assert len(results) == len(baseline_results) == kw["n_steps"]
    assert all(row.diagnostics["mech"]["converged"] for row in results)
    fp = manager._bridge.mechanical_fixed_point
    assert fp.gamma0.field_apply_calls == fp.work["reference_actions"] > 0
    assert sd.mechanical_cufft_calls >= 2 * fp.work["residual_evaluations"]
    if damage:
        assert sd.phase_cufft_calls > 0
        assert float(np.max(expected["damage"])) > 0.1
    for key, field in _fields(manager).items():
        assert _rel(field, expected[key]) < 1e-7, key


@pytest.mark.gpu
def test_strain_diagonal_and_block_probe_and_project_without_staging(
    require_cufft, tmp_path, monkeypatch
):
    import taichi as ti

    from tifft.Sim_managers.wiring.strain_block import StrainBlockAssembly
    from tifft.Sim_managers.wiring.strain_diagonal import StrainDiagonalAssembly

    ti.reset()
    ti.init(arch=ti.cuda, default_fp=ti.f64, enable_fallback=False, fast_math=False)
    deck = _deck(tmp_path / "probe", fixed_point=False, damage=False, eps_xx=1e-3, n_steps=1)
    deck["solver"]["fft"] = {"backend": "pytorch"}
    deck["grid"]["dims"] = (5, 5, 7)
    manager = UnifiedSimManager(config=SimConfig.model_validate(deck))
    sd = manager._bridge.sim_data
    x, y = (ti.Matrix.field(3, 3, ti.f64, shape=sd.dims) for _ in range(2))
    x.from_numpy(np.random.default_rng(58).normal(size=(*sd.dims, 3, 3)))
    assemblies = (StrainDiagonalAssembly(sd), StrainBlockAssembly(sd))

    def values():
        return (assemblies[0].diagonal.to_numpy(), assemblies[1].blocks.to_numpy())

    for assembly in assemblies:
        assembly.assemble()
    expected = values()
    assemblies[0].project(y, x)
    expected_projection = y.to_numpy()

    def refuse(*args, **kwargs):
        pytest.fail("native diagonal/block used tensor probe or projection staging")

    monkeypatch.setattr(sd, "Apply_mechanical_operator", refuse)
    monkeypatch.setattr(sd.fft, "fft_tensor", refuse)
    monkeypatch.setattr(sd.fft, "ifft_tensor", refuse)
    sd.enable_mechanical_field_fft()
    try:
        for assembly in assemblies:
            assembly.assemble()
            assembly.project(y, x)
            np.testing.assert_allclose(y.to_numpy(), expected_projection, rtol=1e-11, atol=1e-12)
        for got, want in zip(values(), expected, strict=True):
            np.testing.assert_allclose(got, want, rtol=1e-11, atol=1e-12)
        assert sd.mechanical_cufft_calls == 4
    finally:
        sd.close_mechanical_field_fft()


# AT1 damage onset on the Krylov deck


def _at1_deck(
    out: Path,
    *,
    a1: float,
    a2: float,
    eps_xx: float,
    allow_nonconvex: bool = False,
    policy: str | None = None,
) -> dict:
    deck = _deck(out, fixed_point=False, damage=True, eps_xx=eps_xx, n_steps=3)
    for material, gc in zip(deck["materials"], (1.0, 0.5), strict=True):
        material["PF_model"]["params"] = {
            "model": "canonical",
            "Gc": gc,
            "ell": 0.25,
            "xi": 1.0,
            "a1": a1,
            "a2": a2,
        }
    deck["allow_pfczm_nonconvex_onset"] = allow_nonconvex
    if policy is not None:
        deck["solver"]["damage"]["on_stagger_failure"] = policy
    return deck


def test_at1_below_the_onset_floor_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="below m \\+ a2 = 2"):
        SimConfig.model_validate(_at1_deck(tmp_path, a1=1.0, a2=0.0, eps_xx=8.5e-3))


def test_quadratic_at1_onset_keeps_every_mechanical_solve_converged(tmp_path: Path) -> None:
    manager, results = _run(_at1_deck(tmp_path, a1=2.0, a2=-0.5, eps_xx=8.5e-3))

    assert len(results) == 3
    damage = np.asarray(manager._bridge.damage_full.to_numpy())
    # Past the threshold, but continuous onset: no voxel snaps to the upper bound.
    assert 1e-3 < float(damage.max()) < 0.5
    sim_manager = manager._bridge._sim_manager
    assert sim_manager._converged
    assert sim_manager._last_krylov_info == 0


def _at1_below_floor_manager(tmp_path: Path, **kwargs: Any) -> UnifiedSimManager:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        deck = _at1_deck(tmp_path, a1=1.0, a2=0.0, eps_xx=8.5e-3, allow_nonconvex=True, **kwargs)
        return UnifiedSimManager(config=SimConfig.model_validate(deck))


def test_below_the_floor_the_first_unconverged_phase_solve_stops_the_run(tmp_path: Path) -> None:
    manager = _at1_below_floor_manager(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(RuntimeError) as err:
            manager.run()
    message = str(err.value)
    assert message.startswith(
        "Phase-field solve did not converge at step 2 (macro strain eps_xx=8.5000e-03) in "
        "stagger pass 1: phase field: fista stopped after 2000 iterations (maxiter 2000, maxiter)"
    )
    assert "solver.damage.on_stagger_failure: raise" in message
    # Steps 0 and 1 stay undamaged and committed; nothing of step 2 is kept.
    assert float(np.asarray(manager._bridge.damage_full.to_numpy()).max()) == 0.0


def test_accept_last_keeps_the_snapped_iterate_and_the_mechanics_fails(tmp_path: Path) -> None:
    manager = _at1_below_floor_manager(tmp_path, policy="accept_last")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(
            RuntimeError, match="mechanical step 2 did not converge during stagger 2"
        ):
            manager.run()
    assert any("unconverged iterate is kept" in str(w.message) for w in caught)
