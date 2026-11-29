"""Live registered finite-strain anisotropic behaviours: references, orientation, history and rollback."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import taichi as ti
import torch

from tifft.domains import MaterialDomainManager
from tifft.Operators.GOps import GOps
from tifft.Sim_managers.config.schema import (
    BehaviourConfig,
    BulkShearElasticParams,
    CriterionConfig,
    J2PlasticParams,
    LogStrainHillParams,
    MaterialConfig,
    MechanicalSolverConfig,
    OrientationConfig,
)
from tifft.Sim_managers.factories.grid_factory import GridMetadata
from tifft.Sim_managers.factories.material_factory import MaterialFactory
from tifft.Sim_managers.factories.solver_factory import SolverFactory
from tifft.Sim_managers.wiring.sim_data_bridge import SimDataBridge
from tifft.SimManager.SimData import SimData
from tifft.SimManager.SimManager import SimManager
from tisolvers.utils.layout import Layout

_REPO = Path(__file__).resolve().parents[5]

_K = 10_000.0
_MU = 5_000.0
_H = 200.0
_TAUY0 = 100.0
_POWER = {"sigma0": _TAUY0, "K": _H, "n": 1.0, "p0": 1.0e-3}
_HILL = {"F": 0.7, "G": 0.45, "H": 0.6, "L": 1.4, "M": 1.2, "N": 1.6}
_YLD = {
    "yld2004_18p": {
        "exponent": 8.0,
        "coefficients": [
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.3,
            0.7,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.2,
            0.8,
        ],
    },
    "yld2011_27p": {
        "exponent": 12.0,
        "coefficients": [
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.3,
            0.7,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.2,
            0.8,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.25,
            0.75,
        ],
    },
}


def _orientation(R: np.ndarray | None) -> OrientationConfig | None:
    if R is None:
        return None
    return OrientationConfig(palette=[{"input_form": "explicit_R", "R": np.asarray(R).tolist()}])


def _j2_config(mat_id: int = 0) -> MaterialConfig:
    return MaterialConfig(
        id=mat_id,
        type="J2FiniteStrain",
        Plastic=J2PlasticParams(K=_K, mu=_MU, H=_H, tauy0=_TAUY0),
    )


def _hill_config(mat_id: int = 0, R: np.ndarray | None = None) -> MaterialConfig:
    return MaterialConfig(
        id=mat_id,
        type="LogStrainHill",
        Hill=LogStrainHillParams(
            model="log_strain_hill",
            K=_K,
            mu=_MU,
            H=_H,
            tauy0=_TAUY0,
            F=_HILL["F"],
            G=_HILL["G"],
            Hc=_HILL["H"],
            L=_HILL["L"],
            M=_HILL["M"],
            N=_HILL["N"],
        ),
        orientation=_orientation(R),
    )


def _registered_config(
    criterion: str | None,
    mat_id: int = 0,
    R: np.ndarray | None = None,
    behaviour: BehaviourConfig | None = None,
) -> MaterialConfig:
    params = None
    if criterion == "hill48":
        params = _HILL
    elif criterion not in (None, "j2"):
        params = _YLD[criterion]
    return MaterialConfig(
        id=mat_id,
        type="PowerLawSimp",
        Elastic=BulkShearElasticParams(K=_K, G=_MU),
        Plastic=_POWER,
        Criterion=(
            CriterionConfig(model=criterion, params=params) if criterion is not None else None
        ),
        Behaviour=behaviour,
        orientation=_orientation(R),
    )


def _build_simdata(configs: list[MaterialConfig], phases: np.ndarray | None = None) -> SimData:
    if phases is None:
        phases = np.zeros((1, 1, 1), dtype=np.int32)
    dims = tuple(int(v) for v in phases.shape)
    domains = MaterialDomainManager(phases=phases, materials=configs, ti_type=ti.f64)
    domains.build_domains()
    domains.build_pff_dof_map()
    domains.build_plastic_dof_map()
    materials = MaterialFactory.create(configs, ti_type=ti.f64, formulation="finite_strain")
    return SimData(
        steps=2,
        dx=1.0,
        ndim=3,
        dims=dims,
        Solver="Basic",
        domain_manager=domains,
        materials=materials,
        GOps=GOps(
            dims,
            len(configs),
            1.0,
            freq="Standard",
            ndim=3,
            default_fp=ti.f64,
            formulation="finite_strain",
        ),
        default_fp=ti.f64,
        torch_device="cpu",
    )


def _set_F(sd: SimData, values: np.ndarray) -> None:
    values = np.asarray(values, dtype=np.float64)
    if values.shape == (3, 3):
        values = np.broadcast_to(values, (*sd.dims, 3, 3)).copy()
    sd.strain.from_numpy(values)


def _evaluate(sd: SimData, F: np.ndarray) -> np.ndarray:
    _set_F(sd, F)
    sd.Calc_Stress(sd.res1, sd.res2)
    ti.sync()
    return sd.res1.detach().cpu().numpy().copy()


def _K4(sd: SimData, index=(0, 0, 0)) -> np.ndarray:
    return sd.K4_cache.to_numpy()[index].reshape(3, 3, 3, 3)


def _build_bridge(config: MaterialConfig) -> SimDataBridge:
    dims = (1, 1, 1)
    phases = np.zeros(dims, dtype=np.int32)
    grid = GridMetadata(dims=dims, spacing=(1.0, 1.0, 1.0), periodic=True)
    materials = MaterialFactory.create([config], ti_type=ti.f64, formulation="finite_strain")
    gops = GOps(
        dims,
        1,
        1.0,
        freq="Standard",
        ndim=3,
        default_fp=ti.f64,
        formulation="finite_strain",
    )
    mech_cfg = MechanicalSolverConfig(
        type="newton_krylov",
        linear_solver="cg",
        preconditioner="none",
        rtol=1.0e-8,
        maxiter=10,
    )
    layout = Layout(ndim=3, dims=dims, kind="matrix", mat_dim=3)
    bundle = SolverFactory.build_mechanical(mech_cfg, layout, dtype=ti.f64)
    return SimDataBridge(
        grid=grid,
        materials=materials,
        material_configs=[config],
        microstructure_phases=phases,
        gops=gops,
        mech_solver_bundle=bundle,
        fft_backend=None,
        ti_type=ti.f64,
        mech_solver_cfg=mech_cfg,
        damage_enabled=False,
        sim_name="finite_strain_rejected_local_update",
        output_folder="/tmp/tifft_finite_strain_rejected_local_update",
        loading_fn=lambda _i: np.zeros((3, 3), dtype=np.float64),
        output_field_names=["F", "P"],
        torch_device="cpu",
        formulation="finite_strain",
    )


@pytest.mark.parametrize("kind", ["j2", "hill"])
def test_live_legacy_models_match_their_constitutive_numpy(kind: str) -> None:
    """PURPOSE: certify J2/Hill live P, K4, and candidate history.

    DESCRIPTION: drive MaterialFactory -> SimData and compare the one cached
    update to each shipping model's independent numpy twin.
    VERIFICATION: stress/tangent/history are from one identical trial state.
    """
    cfg = _j2_config() if kind == "j2" else _hill_config()
    sd = _build_simdata([cfg])
    F = np.eye(3) + np.array([[0.055, 0.08, 0.02], [0.015, -0.035, 0.045], [0.01, 0.025, 0.015]])
    P = _evaluate(sd, F)[0, 0, 0]
    model = sd.materials[0]
    expected = model.constitutive_numpy(F, np.eye(3), np.eye(3), 0.0)
    np.testing.assert_allclose(P, expected[0], rtol=2.0e-9, atol=2.0e-9)
    np.testing.assert_allclose(_K4(sd), expected[1], rtol=3.0e-6, atol=3.0e-6)
    np.testing.assert_allclose(sd.be_new.to_numpy()[0, 0, 0], expected[2], rtol=2.0e-9, atol=2.0e-9)
    assert sd.ep_new.to_numpy()[0, 0, 0] == pytest.approx(expected[3], rel=2.0e-9)
    assert expected[3] > 0.0


@pytest.mark.parametrize("criterion", [None, "j2", "hill48"])
def test_registered_j2_and_hill_match_trusted_numpy_reference(
    criterion: str | None,
) -> None:
    """PURPOSE: certify ordinary registered J2/Hill48 through the new seam.

    DESCRIPTION: drive the ordinary PowerLawSimp configuration through
    MaterialFactory, domains, and live SimData, using n=1 so its hardening is
    exactly the linear law in the independent legacy constitutive_numpy oracle.
    VERIFICATION: live P/K4/candidate history match the trusted numpy update.
    """
    sd = _build_simdata([_registered_config(criterion)])
    F = np.eye(3) + np.array([[0.055, 0.08, 0.02], [0.015, -0.035, 0.045], [0.01, 0.025, 0.015]])
    P = _evaluate(sd, F)[0, 0, 0]
    if criterion == "hill48":
        reference = MaterialFactory.create(
            [_hill_config()], ti_type=ti.f64, formulation="finite_strain"
        )[0]
    else:
        reference = MaterialFactory.create(
            [_j2_config()], ti_type=ti.f64, formulation="finite_strain"
        )[0]
    expected = reference.constitutive_numpy(F, np.eye(3), np.eye(3), 0.0)
    np.testing.assert_allclose(P, expected[0], rtol=2.0e-9, atol=2.0e-9)
    np.testing.assert_allclose(_K4(sd), expected[1], rtol=3.0e-6, atol=3.0e-6)
    np.testing.assert_allclose(sd.be_new.to_numpy()[0, 0, 0], expected[2], rtol=2.0e-9, atol=2.0e-9)
    assert sd.ep_new.to_numpy()[0, 0, 0] == pytest.approx(expected[3], rel=2.0e-9)
    assert sd.local_constitutive_failed[None] == 0


def test_registered_hill_orientation_matches_rotated_numpy_reference() -> None:
    """PURPOSE: prove registered-Hill orientation uses the new seam exactly once."""
    angle = 0.37
    c, s = np.cos(angle), np.sin(angle)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    sd = _build_simdata([_registered_config("hill48", R=R)])
    F = np.eye(3) + np.array([[0.055, 0.08, 0.02], [0.015, -0.035, 0.045], [0.01, 0.025, 0.015]])
    P = _evaluate(sd, F)[0, 0, 0]
    reference = MaterialFactory.create(
        [_hill_config()], ti_type=ti.f64, formulation="finite_strain"
    )[0]
    expected = reference.constitutive_numpy(R.T @ F @ R, np.eye(3), np.eye(3), 0.0)
    np.testing.assert_allclose(P, R @ expected[0] @ R.T, rtol=5e-9, atol=5e-9)
    np.testing.assert_allclose(sd.be_new.to_numpy()[0, 0, 0], expected[2], rtol=5e-9, atol=5e-9)
    assert sd.ep_new.to_numpy()[0, 0, 0] == pytest.approx(expected[3], rel=5e-9)


def test_two_step_history_and_orientation_match_rotated_hill_reference() -> None:
    """PURPOSE: prove transactional two-step material-frame history and orientation.

    DESCRIPTION: commit step one, evaluate an oriented second step, and compare
    with LogStrainHill.constitutive_numpy after the same single kinematic rotation.
    VERIFICATION: F_t/be_t/ep_t persist and orientation is applied exactly once.
    """
    angle = 0.37
    c, s = np.cos(angle), np.sin(angle)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    sd = _build_simdata([_hill_config(R=R)])
    F1 = np.eye(3) + np.array([[0.035, 0.05, 0.0], [0.01, -0.02, 0.025], [0.0, 0.015, 0.005]])
    _evaluate(sd, F1)
    sd.rollover_history()
    F_t = sd.F_t.to_numpy()[0, 0, 0].copy()
    be_t = sd.be_t.to_numpy()[0, 0, 0].copy()
    ep_t = float(sd.ep_t.to_numpy()[0, 0, 0])
    np.testing.assert_array_equal(F_t, F1)
    assert ep_t > 0.0

    F2 = F1 + np.array([[0.018, -0.025, 0.01], [0.005, -0.008, 0.018], [0.0, 0.006, 0.004]])
    P_global = _evaluate(sd, F2)[0, 0, 0]
    expected = sd.materials[0].constitutive_numpy(R.T @ F2 @ R, R.T @ F_t @ R, be_t, ep_t)
    np.testing.assert_allclose(P_global, R @ expected[0] @ R.T, rtol=5.0e-9, atol=5.0e-9)
    np.testing.assert_allclose(sd.be_new.to_numpy()[0, 0, 0], expected[2], rtol=5.0e-9, atol=5.0e-9)
    assert sd.ep_new.to_numpy()[0, 0, 0] == pytest.approx(expected[3], rel=5.0e-9)


@pytest.mark.slow
@pytest.mark.parametrize("criterion", ["yld2004_18p", "yld2011_27p"])
def test_registered_yld_runs_live_plastic_path(criterion: str) -> None:
    """PURPOSE: exercise both registered Yld criteria through live SimData.

    DESCRIPTION: MaterialFactory projects a normal tifft plastic config into
    ticonstit's registered finite-strain bridge before the per-domain kernel runs.
    VERIFICATION: the concrete criterion, plastic candidate, P, and K4 are live.
    """
    sd = _build_simdata([_registered_config(criterion)])
    F = np.eye(3) + np.array([[0.06, 0.09, -0.025], [0.02, -0.035, 0.05], [0.01, 0.035, 0.012]])
    P = _evaluate(sd, F)[0, 0, 0]
    model = sd.materials[0]
    assert model.criterion.name == criterion
    assert model.requires_history is True
    assert float(sd.ep_new.to_numpy()[0, 0, 0]) > 0.0
    assert np.all(np.isfinite(P)) and np.linalg.norm(P) > 1.0
    assert np.all(np.isfinite(_K4(sd))) and np.linalg.norm(_K4(sd)) > 1.0


@pytest.mark.slow
def test_live_yld_k4_action_matches_central_difference_and_stays_cached() -> None:
    """PURPOSE: verify TL dP/dF last-pair action without a Krylov return-map call.

    DESCRIPTION: central-difference live cached P with history fixed, restore the
    base cache, then call Apply_C_deps twice on the same direction.
    VERIFICATION: both actions equal and match dP/dF_ijkl dF_kl.
    """
    sd = _build_simdata([_registered_config("yld2004_18p")])
    F = np.eye(3) + np.array([[0.055, 0.08, -0.02], [0.015, -0.03, 0.04], [0.008, 0.025, 0.012]])
    direction = np.array([[0.3, -0.2, 0.12], [0.08, -0.15, 0.1], [-0.05, 0.07, -0.12]])
    h = 2.0e-7
    plus = _evaluate(sd, F + h * direction)[0, 0, 0]
    minus = _evaluate(sd, F - h * direction)[0, 0, 0]
    _evaluate(sd, F)
    cache = sd.K4_cache.to_numpy().copy()

    x = torch.zeros((*sd.dims, 3, 3), dtype=torch.float64)
    y = torch.zeros_like(x)
    yi = torch.zeros_like(x)
    x[0, 0, 0] = torch.from_numpy(direction)
    sd.Apply_C_deps(x, y, yi)
    action_one = y.numpy()[0, 0, 0].copy()
    y.zero_()
    sd.Apply_C_deps(x, y, yi)
    action_two = y.numpy()[0, 0, 0].copy()
    fd = (plus - minus) / (2.0 * h)
    relative_error = np.linalg.norm(action_one - fd) / np.linalg.norm(fd)
    np.testing.assert_array_equal(action_two, action_one)
    np.testing.assert_array_equal(sd.K4_cache.to_numpy(), cache)
    assert relative_error < 3.0e-3


@pytest.mark.slow
def test_two_domains_use_distinct_registered_criteria() -> None:
    """PURPOSE: prove concrete-object routing for two material domains.

    DESCRIPTION: one Yld2004 voxel and one Yld2011 voxel share F but each domain
    kernel receives its own registered material object.
    VERIFICATION: criterion identities and live plastic responses stay distinct.
    """
    phases = np.array([[[0]], [[1]]], dtype=np.int32)
    configs = [
        _registered_config("yld2004_18p", mat_id=0),
        _registered_config("yld2011_27p", mat_id=1),
    ]
    sd = _build_simdata(configs, phases)
    F = np.eye(3) + np.array([[0.06, 0.09, -0.025], [0.02, -0.035, 0.05], [0.01, 0.035, 0.012]])
    P = _evaluate(sd, F)
    assert sd.materials[0].criterion.name == "yld2004_18p"
    assert sd.materials[1].criterion.name == "yld2011_27p"
    assert np.all(sd.ep_new.to_numpy() > 0.0)
    assert not np.allclose(P[0, 0, 0], P[1, 0, 0], rtol=1.0e-6, atol=1.0e-6)


def test_critical_factory_seam_preserves_legacy_and_stateless_routes() -> None:
    """PURPOSE: compatibility regression for the CRITICAL MaterialFactory seam.

    DESCRIPTION: build legacy J2/Hill and stateless StVK in one factory call.
    VERIFICATION: established concrete types/interfaces remain unchanged.
    """
    configs = [
        _j2_config(0),
        _hill_config(1),
        MaterialConfig(id=2, type="Elastic", Elastic=BulkShearElasticParams(K=_K, G=_MU)),
    ]
    models = MaterialFactory.create(configs, formulation="finite_strain")
    assert type(models[0]).__name__ == "LogStrainJ2"
    assert type(models[1]).__name__ == "LogStrainHill"
    assert type(models[2]).__name__ == "StVenantKirchhoff"
    assert models[0].requires_history and models[1].requires_history
    assert not models[2].requires_history


def test_finite_strain_behaviour_options_are_projected_and_validated() -> None:
    """PURPOSE: prevent silent loss or cross-contract reuse of Behaviour config."""
    options = {
        "max_iter": 17,
        "line_search_steps": 5,
        "rel_tol": 2.0e-10,
        "abs_tol": 3.0e-11,
    }
    cfg = _registered_config(
        "j2",
        behaviour=BehaviourConfig(model="HenckyAssociativePlasticity", options=options),
    )
    model = MaterialFactory.create([cfg], formulation="finite_strain")[0]
    for name, value in options.items():
        assert getattr(model, name) == pytest.approx(value)

    for behaviour, match in [
        (
            BehaviourConfig(model="AssociativeAnisotropicPlasticity"),
            "Small-strain EVP behaviour names",
        ),
        (
            BehaviourConfig(
                model="HenckyAssociativePlasticity",
                options={"derivative_mode": "analytic"},
            ),
            "unsupported finite-strain Behaviour option",
        ),
    ]:
        with pytest.raises(ValueError, match=match):
            MaterialFactory.create(
                [_registered_config("j2", behaviour=behaviour)],
                formulation="finite_strain",
            )


@pytest.mark.slow
def test_rejected_registered_update_rolls_back_before_bridge_snapshot() -> None:
    """PURPOSE: reject an inverted registered Yld trial transactionally.

    DESCRIPTION: a fake globally-converged Newton result leaves the live trial
    at F=diag(-1,1,1); the real registered diagnostic must override that status.
    VERIFICATION: SimManager restores F and the bridge skips snapshot/rollover,
    leaving F/F_t/be_t/ep_t (and bridge F/P) byte-identical to pre-step state.
    """
    bridge = _build_bridge(_registered_config("yld2004_18p"))
    sd = bridge.sim_data
    manager = bridge._sim_manager
    assert isinstance(manager, SimManager)

    class _FalseConvergence:
        def solve(self, *_args, **_kwargs):
            sd.Calc_Stress(sd.res1, sd.res2)
            assert sd.local_constitutive_failed[None] == 1
            assert np.linalg.det(sd.strain.to_numpy()[0, 0, 0]) < 0.0
            return {"status": "converged", "iters": 1, "F_norm": 0.0}

    manager._nk = _FalseConvergence()
    manager._nk_F = None  # fake Newton: no residual normalisation
    committed = {
        "F": sd.strain.to_numpy().copy(),
        "F_t": sd.F_t.to_numpy().copy(),
        "be_t": sd.be_t.to_numpy().copy(),
        "ep_t": sd.ep_t.to_numpy().copy(),
        "bridge_F": bridge.deformation_gradient.to_numpy().copy(),
        "bridge_P": bridge.piola_stress.to_numpy().copy(),
    }
    with pytest.warns(RuntimeWarning, match="local_constitutive_failed"):
        result = bridge.mech_step(0, np.diag([-2.0, 0.0, 0.0]), 1.0)
    assert result["converged"] is False
    np.testing.assert_array_equal(sd.strain.to_numpy(), committed["F"])
    np.testing.assert_array_equal(sd.F_t.to_numpy(), committed["F_t"])
    np.testing.assert_array_equal(sd.be_t.to_numpy(), committed["be_t"])
    np.testing.assert_array_equal(sd.ep_t.to_numpy(), committed["ep_t"])
    np.testing.assert_array_equal(bridge.deformation_gradient.to_numpy(), committed["bridge_F"])
    np.testing.assert_array_equal(bridge.piola_stress.to_numpy(), committed["bridge_P"])


def test_first_registered_zero_increment_is_a_byte_stable_noop() -> None:
    """A first finite-plastic zero increment must not snapshot or commit state."""
    bridge = _build_bridge(_registered_config("j2"))
    sd = bridge.sim_data
    before = {
        "strain": sd.strain.to_numpy().copy(),
        "F_t": sd.F_t.to_numpy().copy(),
        "be_t": sd.be_t.to_numpy().copy(),
        "ep_t": sd.ep_t.to_numpy().copy(),
        "be_new": sd.be_new.to_numpy().copy(),
        "ep_new": sd.ep_new.to_numpy().copy(),
        "P_cache": sd.P_cache.to_numpy().copy(),
        "K4_cache": sd.K4_cache.to_numpy().copy(),
        "bridge_F": bridge.deformation_gradient.to_numpy().copy(),
        "bridge_P": bridge.piola_stress.to_numpy().copy(),
    }

    result = bridge.mech_step(0, np.zeros((3, 3)), 1.0)

    # the result also carries the solver diagnostics (7e77a13fd); pin the outcome keys
    outcome = {
        "converged": True,
        "newton_iterations": 0,
        "residual": 0.0,
        "applied_strain_norm": 0.0,
    }
    assert {key: result[key] for key in outcome} == outcome
    for name, expected in before.items():
        if name == "bridge_F":
            actual = bridge.deformation_gradient.to_numpy()
        elif name == "bridge_P":
            actual = bridge.piola_stress.to_numpy()
        else:
            actual = getattr(sd, name).to_numpy()
        np.testing.assert_array_equal(actual, expected, err_msg=name)


def test_registered_zero_after_failed_step_cannot_commit_stale_candidate() -> None:
    """A zero no-op after rejection must preserve stale candidates uncommitted."""
    bridge = _build_bridge(_registered_config("j2"))
    sd = bridge.sim_data
    manager = bridge._sim_manager
    assert isinstance(manager, SimManager)

    class _RejectedPlasticTrial:
        def solve(self, *_args, **_kwargs):
            sd.Calc_Stress(sd.res1, sd.res2)
            ti.sync()
            assert sd.local_constitutive_failed[None] == 0
            assert float(sd.ep_new.to_numpy()[0, 0, 0]) > 0.0
            return {"status": "max_iters", "iters": 1, "F_norm": 1.0}

    manager._nk = _RejectedPlasticTrial()
    manager._nk_F = None  # fake Newton: no residual normalisation
    committed_before_failure = {
        "strain": sd.strain.to_numpy().copy(),
        "F_t": sd.F_t.to_numpy().copy(),
        "be_t": sd.be_t.to_numpy().copy(),
        "ep_t": sd.ep_t.to_numpy().copy(),
        "bridge_F": bridge.deformation_gradient.to_numpy().copy(),
        "bridge_P": bridge.piola_stress.to_numpy().copy(),
    }
    trial_increment = np.array([[0.055, 0.08, 0.02], [0.015, -0.035, 0.045], [0.01, 0.025, 0.015]])
    with pytest.warns(RuntimeWarning, match="max_iters"):
        failed = bridge.mech_step(0, trial_increment, 1.0)
    assert failed["converged"] is False
    assert float(sd.ep_new.to_numpy()[0, 0, 0]) > float(sd.ep_t.to_numpy()[0, 0, 0])

    before_zero = {
        **committed_before_failure,
        "be_new": sd.be_new.to_numpy().copy(),
        "ep_new": sd.ep_new.to_numpy().copy(),
        "P_cache": sd.P_cache.to_numpy().copy(),
        "K4_cache": sd.K4_cache.to_numpy().copy(),
    }
    result = bridge.mech_step(1, np.zeros((3, 3)), 1.0)

    assert result["converged"] is True
    assert result["newton_iterations"] == 0
    assert result["residual"] == 0.0
    for name, expected in before_zero.items():
        if name == "bridge_F":
            actual = bridge.deformation_gradient.to_numpy()
        elif name == "bridge_P":
            actual = bridge.piola_stress.to_numpy()
        else:
            actual = getattr(sd, name).to_numpy()
        np.testing.assert_array_equal(actual, expected, err_msg=name)


# --- default-CFG canary child -------------------------------------------------
# Executed in a SUBPROCESS because the Taichi optimizer configuration is frozen
# at ``ti.init`` and this directory deliberately initialises with
# ``TI_CFG_OPTIMIZATION=0`` (conftest). The child re-imports THIS module,
# initialises Taichi itself (``ti.init`` honours the inherited environment),
# builds a log_strain_associative + yld2004_18p material through MaterialFactory
# and tries to construct the SimData that would inline it. No kernel of that
# route is ever compiled: the host-side guard decides before any JIT. Same
# canary as tifem's test_tl_finite_strain_behaviour_assembly.
_CFG_CANARY = """
import importlib.util, json, sys

spec = importlib.util.spec_from_file_location("fft_fs_cfg_canary", {test_file!r})
mod = importlib.util.module_from_spec(spec)
sys.modules["fft_fs_cfg_canary"] = mod
spec.loader.exec_module(mod)

import taichi as ti
from taichi.lang import impl

ti.init(arch=ti.cpu, default_fp=ti.f64, log_level=ti.WARN)

cfg = impl.current_cfg()
out = {{
    "cfg": [bool(cfg.cfg_optimization), bool(cfg.advanced_optimization), int(cfg.opt_level)],
    "armed": False,
    "error": "",
    "error_type": "",
}}
try:
    mod._build_simdata([mod._registered_config("yld2004_18p")])
    out["armed"] = True
except Exception as exc:
    out["error"] = str(exc)
    out["error_type"] = type(exc).__name__
print("FFT_FS_CANARY " + json.dumps(out))
"""


def _run_cfg_canary(ti_cfg_optimization: str) -> dict:
    """Run the arming canary in a child process with an explicit CFG setting."""
    env = dict(os.environ)
    # The child must see Taichi's own defaults for the other optimizer knobs: the fast
    # cluster lane exports TI_ADVANCED_OPTIMIZATION=0, under which cfg=1 is a SAFE lane
    # (_require_safe_cfg_optimization refuses only cfg=1 AND adv=1 AND opt_level>=1).
    for knob in ("TI_ADVANCED_OPTIMIZATION", "TI_OPT_LEVEL"):
        env.pop(knob, None)
    env["TI_CFG_OPTIMIZATION"] = ti_cfg_optimization
    proc = subprocess.run(
        [sys.executable, "-c", _CFG_CANARY.format(test_file=str(Path(__file__).resolve()))],
        capture_output=True,
        text=True,
        cwd=_REPO,
        env=env,
        check=False,
    )
    marker = [ln for ln in proc.stdout.splitlines() if ln.startswith("FFT_FS_CANARY ")]
    if not marker:
        pytest.fail(
            "CFG canary child produced no result "
            f"(rc={proc.returncode})\nstdout:\n{proc.stdout[-2000:]}\n"
            f"stderr:\n{proc.stderr[-2000:]}"
        )
    return json.loads(marker[-1][len("FFT_FS_CANARY ") :])


def test_route_refuses_default_cfg_optimization_for_a_yld_criterion() -> None:
    """The registered finite-strain route cannot be armed under the Taichi optimizer configuration in which the fused anisotropic ``dP/dF`` is silently wrong — enforced from SOURCE (``SimData``), for a yld criterion reached through MaterialFactory, and proven in a DEFAULT-CFG subprocess."""
    ok_default = _run_cfg_canary("1")
    assert ok_default["cfg"][0] is True, f"child was not on default CFG: {ok_default}"
    assert ok_default["armed"] is False, "route armed under default CFG optimization"
    assert "cfg_optimization" in ok_default["error"]
    assert ok_default["error_type"] == "RuntimeError"
    # Positive control: same material, same construction, only the CFG setting
    # differs — so the refusal above is attributable to it alone.
    ok_off = _run_cfg_canary("0")
    assert ok_off["cfg"][0] is False
    assert ok_off["armed"] is True, f"route refused with CFG off: {ok_off}"
