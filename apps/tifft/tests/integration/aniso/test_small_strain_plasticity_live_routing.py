"""Live small-strain anisotropic plasticity routing against independent material-point references."""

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
    MaterialConfig,
    MechanicalSolverConfig,
    OrientationConfig,
)
from tifft.Sim_managers.factories.grid_factory import GridMetadata
from tifft.Sim_managers.factories.material_factory import MaterialFactory
from tifft.Sim_managers.factories.solver_factory import SolverFactory
from tifft.Sim_managers.strategies.macro_strain import MacroStrainStrategy
from tifft.Sim_managers.wiring.sim_data_bridge import SimDataBridge
from tifft.SimManager.SimData import SimData
from tifft.SimManager.SimManager import SimManager
from tisolvers.utils.layout import Layout

_K = 10_000.0
_G = 5_000.0
_PLASTIC = {"sigma0": 100.0, "K": 200.0, "n": 0.2, "p0": 0.001}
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


@ti.kernel
def _anisotropic_point_update(
    behaviour: ti.template(),
    sigma_n: ti.types.ndarray(dtype=ti.f64, ndim=1),
    deps: ti.types.ndarray(dtype=ti.f64, ndim=1),
    state: ti.types.ndarray(dtype=ti.f64, ndim=1),
    stress_out: ti.types.ndarray(dtype=ti.f64, ndim=1),
    state_out: ti.types.ndarray(dtype=ti.f64, ndim=1),
):
    """Independent material-point call through the registered device API."""
    sigma = ti.Vector([sigma_n[i] for i in ti.static(range(6))], dt=ti.f64)
    delta = ti.Vector([deps[i] for i in ti.static(range(6))], dt=ti.f64)
    result = behaviour.update_with_tangent(
        sigma, delta, state[0], state[1], state[2], 1.0, behaviour.criterion_params[None]
    )
    for i in ti.static(range(6)):
        stress_out[i] = result[0][i]
    state_out[0] = result[1]
    state_out[1] = ti.cast(result[9], ti.f64)


def _voigt(tensor: np.ndarray) -> np.ndarray:
    return tensor[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]


def _tensor(voigt: np.ndarray) -> np.ndarray:
    return np.array(
        [
            [voigt[0], voigt[3], voigt[4]],
            [voigt[3], voigt[1], voigt[5]],
            [voigt[4], voigt[5], voigt[2]],
        ]
    )


def _config(
    *,
    criterion: str | None = None,
    rotation: np.ndarray | None = None,
    behaviour: BehaviourConfig | None = None,
) -> MaterialConfig:
    orientation = None
    if rotation is not None:
        orientation = OrientationConfig(
            palette=[{"input_form": "explicit_R", "R": rotation.tolist()}]
        )
    return MaterialConfig(
        id=0,
        type="PowerLawSimp",
        Elastic=BulkShearElasticParams(K=_K, G=_G),
        Plastic=_PLASTIC,
        Criterion=(
            CriterionConfig(
                model=criterion,
                params=_HILL if criterion == "hill48" else _YLD[criterion],
            )
            if criterion is not None
            else None
        ),
        Behaviour=behaviour,
        orientation=orientation,
    )


def _make_sim_data(cfg: MaterialConfig, solver: str = "Basic") -> SimData:
    dims = (1, 1, 1)
    phases = np.zeros(dims, dtype=np.int32)
    manager = MaterialDomainManager(phases=phases, materials=[cfg])
    manager.build_domains()
    manager.build_pff_dof_map()
    manager.build_plastic_dof_map()
    materials = MaterialFactory.create([cfg], ti_type=ti.f64)
    return SimData(
        steps=2,
        dx=1.0,
        ndim=3,
        dims=dims,
        Solver=solver,
        domain_manager=manager,
        materials=materials,
        GOps=GOps(dims, 1, 1.0, freq="Standard", ndim=3, default_fp=ti.f64),
        default_fp=ti.f64,
        torch_device="cpu",
    )


def _make_real_solver_bridge() -> SimDataBridge:
    """Two-phase bridge whose nonuniform response exercises real Newton/CG."""
    dims = (2, 2, 2)
    phases = np.zeros(dims, dtype=np.int32)
    phases[1, :, :] = 1
    configs = [
        _config(),
        MaterialConfig(
            id=1,
            type="Elastic",
            Elastic=BulkShearElasticParams(K=_K, G=_G),
        ),
    ]
    grid = GridMetadata(dims=dims, spacing=(0.5, 0.5, 0.5), periodic=True)
    materials = MaterialFactory.create(configs, ti_type=ti.f64)
    gops = GOps(dims, 2, 0.5, freq="Standard", ndim=3, default_fp=ti.f64)
    mech_cfg = MechanicalSolverConfig(
        type="newton_krylov",
        linear_solver="cg",
        preconditioner="none",
        rtol=1.0e-8,
        maxiter=200,
    )
    layout = Layout(ndim=3, dims=dims, kind="matrix", mat_dim=3)
    bundle = SolverFactory.build_mechanical(mech_cfg, layout, dtype=ti.f64)
    return SimDataBridge(
        grid=grid,
        materials=materials,
        material_configs=configs,
        microstructure_phases=phases,
        gops=gops,
        mech_solver_bundle=bundle,
        fft_backend=None,
        ti_type=ti.f64,
        mech_solver_cfg=mech_cfg,
        damage_enabled=False,
        sim_name="small_strain_live_plastic_newton",
        output_folder="/tmp/tifft_small_strain_live_plastic_newton",
        loading_fn=lambda _i: np.zeros((3, 3), dtype=np.float64),
        output_field_names=["stress"],
        torch_device="cpu",
    )


def _set_strain(sd: SimData, value: np.ndarray) -> None:
    field = np.zeros((1, 1, 1, 3, 3), dtype=np.float64)
    field[0, 0, 0] = value
    sd.strain.from_numpy(field)


def _candidate(sd: SimData, strain: np.ndarray, dt: float = 0.25) -> np.ndarray:
    sd.set_time_increment(dt)
    _set_strain(sd, strain)
    sd.Calc_Stress(sd.res1, sd.res2)
    assert sd.local_constitutive_failed[None] == 0
    return sd.res1.detach().cpu().numpy()[0, 0, 0].copy()


def _j2_oracle(sigma_n: np.ndarray, deps: np.ndarray, peeq_n: float) -> tuple[np.ndarray, float]:
    """Independent bisection radial return for PowerLawSimp."""
    lame = _K - 2.0 * _G / 3.0
    C = np.zeros((6, 6))
    C[:3, :3] = lame
    C[np.arange(3), np.arange(3)] += 2.0 * _G
    C[3:, 3:] = np.eye(3) * 2.0 * _G
    trial = sigma_n + C @ deps
    mean = np.mean(trial[:3])
    deviator = trial.copy()
    deviator[:3] -= mean
    seq = np.sqrt(
        1.5 * (np.dot(deviator[:3], deviator[:3]) + 2.0 * np.dot(deviator[3:], deviator[3:]))
    )

    def resistance(p: float) -> float:
        return _PLASTIC["sigma0"] + _PLASTIC["K"] * (
            (p + _PLASTIC["p0"]) ** _PLASTIC["n"] - _PLASTIC["p0"] ** _PLASTIC["n"]
        )

    if seq <= resistance(peeq_n):
        return trial, peeq_n
    lo, hi = 0.0, seq / (3.0 * _G)
    for _ in range(160):
        mid = 0.5 * (lo + hi)
        residual = seq - 3.0 * _G * mid - resistance(peeq_n + mid)
        if residual > 0.0:
            lo = mid
        else:
            hi = mid
    dlam = 0.5 * (lo + hi)
    normal = 1.5 * deviator / seq
    return trial - dlam * (C @ normal), peeq_n + dlam


def _material_point(behaviour, deps: np.ndarray) -> tuple[np.ndarray, float]:
    sigma_n = np.zeros(6, dtype=np.float64)
    state = np.array([0.0, 0.25, 293.0], dtype=np.float64)
    stress = np.zeros(6, dtype=np.float64)
    state_out = np.zeros(2, dtype=np.float64)
    _anisotropic_point_update(behaviour, sigma_n, deps, state, stress, state_out)
    assert state_out[1] == 1.0
    return stress, state_out[0]


def test_live_j2_matches_independent_material_point_oracle():
    sd = _make_sim_data(_config())
    strain = np.diag([0.02, -0.004, 0.0])
    stress = _candidate(sd, strain)
    expected, peeq = _j2_oracle(np.zeros(6), _voigt(strain), 0.0)
    np.testing.assert_allclose(_voigt(stress), expected, rtol=2e-7, atol=3e-5)
    assert sd.peeq_new[0] == pytest.approx(peeq, rel=1e-6)


def test_live_hill_shear_normal_path_matches_registered_material_point():
    sd = _make_sim_data(_config(criterion="hill48"))
    strain = np.array([[0.02, 0.01, 0.0], [0.01, -0.004, 0.0], [0.0, 0.0, 0.0]])
    stress = _candidate(sd, strain)
    expected, peeq = _material_point(sd.materials[0], _voigt(strain))
    np.testing.assert_allclose(_voigt(stress), expected, rtol=2e-10, atol=2e-10)
    assert abs(stress[0, 1]) > 1.0
    assert sd.peeq_new[0] == pytest.approx(peeq, rel=2e-10)


def test_two_increment_history_is_committed_and_reused():
    sd = _make_sim_data(_config())
    first = np.diag([0.012, -0.002, 0.0])
    sigma_1 = _candidate(sd, first)
    sd.commit_small_strain_state()
    peeq_1 = float(sd.peeq_t[0])

    second_increment = np.array([[0.005, 0.002, 0.0], [0.002, -0.001, 0.0], [0.0, 0.0, 0.0]])
    sigma_2 = _candidate(sd, first + second_increment)
    expected, peeq_2 = _j2_oracle(_voigt(sigma_1), _voigt(second_increment), peeq_1)
    np.testing.assert_allclose(_voigt(sigma_2), expected, rtol=2e-7, atol=3e-5)
    assert sd.peeq_new[0] == pytest.approx(peeq_2, rel=1e-6)
    assert peeq_2 > peeq_1 > 0.0


def test_nonidentity_orientation_matches_rotated_material_point_reference():
    theta = 0.37
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    sd = _make_sim_data(_config(criterion="hill48", rotation=R))
    strain_global = np.array([[0.018, 0.007, 0.0], [0.007, -0.003, 0.0], [0.0, 0.0, 0.001]])
    stress_global = _candidate(sd, strain_global)
    stress_material, _ = _material_point(sd.materials[0], _voigt(R.T @ strain_global @ R))
    expected_global = R @ _tensor(stress_material) @ R.T
    np.testing.assert_allclose(stress_global, expected_global, rtol=3e-9, atol=3e-9)


def test_cached_tangent_action_matches_central_difference():
    sd = _make_sim_data(_config())
    base = np.array([[0.02, 0.006, 0.0], [0.006, -0.003, 0.0], [0.0, 0.0, 0.0]])
    direction = np.array([[0.4, -0.3, 0.2], [-0.3, -0.1, 0.15], [0.2, 0.15, -0.2]])
    h = 1.0e-7
    plus = _candidate(sd, base + h * direction)
    minus = _candidate(sd, base - h * direction)
    _candidate(sd, base)  # restore the cache at the unperturbed trial state

    x = torch.zeros((1, 1, 1, 3, 3), dtype=torch.float64)
    y = torch.zeros_like(x)
    yi = torch.zeros_like(x)
    x[0, 0, 0] = torch.from_numpy(direction)
    sd.Apply_C_deps(x, y, yi)
    action = y.numpy()[0, 0, 0]
    fd = (plus - minus) / (2.0 * h)
    relative_error = np.linalg.norm(action - fd) / np.linalg.norm(fd)
    assert relative_error < 2.0e-5


@pytest.mark.parametrize("criterion", ["yld2004_18p", "yld2011_27p"])
def test_live_yld_residual_and_cached_tangent_match_central_difference(criterion):
    sd = _make_sim_data(_config(criterion=criterion))
    base = np.array([[0.019, 0.005, -0.002], [0.005, -0.003, 0.003], [-0.002, 0.003, 0.001]])
    direction = np.array([[0.4, -0.2, 0.1], [-0.2, -0.1, 0.15], [0.1, 0.15, -0.3]])
    h = 1.0e-7
    plus = _candidate(sd, base + h * direction)
    minus = _candidate(sd, base - h * direction)
    stress = _candidate(sd, base)
    cache_before = sd.Cep_cache.to_numpy().copy()

    x = torch.zeros((1, 1, 1, 3, 3), dtype=torch.float64)
    y = torch.zeros_like(x)
    yi = torch.zeros_like(x)
    x[0, 0, 0] = torch.from_numpy(direction)
    sd.Apply_C_deps(x, y, yi)
    action = y.numpy()[0, 0, 0]
    fd = (plus - minus) / (2.0 * h)
    relative_error = np.linalg.norm(action - fd) / np.linalg.norm(fd)

    assert np.all(np.isfinite(stress))
    assert np.linalg.norm(stress) > 1.0
    assert np.all(np.isfinite(action))
    assert np.linalg.norm(action) > 1.0
    np.testing.assert_array_equal(sd.Cep_cache.to_numpy(), cache_before)
    assert relative_error < 2.0e-3


def test_local_failure_latch_clears_for_valid_retry_and_commit():
    sd = _make_sim_data(
        _config(behaviour=BehaviourConfig(model="J2RadialReturn", options={"max_iter": 0}))
    )
    sd.set_time_increment(0.25)
    _set_strain(sd, np.diag([0.02, -0.004, 0.0]))
    sd.Calc_Stress(sd.res1, sd.res2)
    assert sd.local_constitutive_failed[None] == 1

    valid = np.diag([1.0e-6, -2.0e-7, 0.0])
    _set_strain(sd, valid)
    sd.Calc_Stress(sd.res1, sd.res2)
    assert sd.local_constitutive_failed[None] == 0
    sd.commit_small_strain_state()
    np.testing.assert_allclose(sd.strain_t.to_numpy()[0], valid, atol=0.0, rtol=0.0)
    assert np.linalg.norm(sd.stress_t.to_numpy()[0]) > 0.0


def test_real_fft_newton_solver_converges_and_commits_plastic_state():
    bridge = _make_real_solver_bridge()
    increment = np.diag([0.02, -0.004, 0.0])
    result = bridge.mech_step(0, increment, 0.25)
    sd = bridge.sim_data

    assert result["converged"] is True
    assert result["newton_iterations"] >= 1
    assert result["residual"] < 1.0e-8
    assert np.max(sd.peeq_t.to_numpy()) > 0.0
    assert np.linalg.norm(sd.stress_t.to_numpy()) > 0.0
    assert sd.constitutive_dt[None] == pytest.approx(0.25)


def test_failed_newton_rolls_back_strain_and_committed_history():
    sd = _make_sim_data(_config())
    manager = SimManager(sd, solver=object(), max_newton=2)

    class _FailingNewton:
        def solve(self, *_args, **_kwargs):
            sd.Calc_Stress(sd.res1, sd.res2)
            return {"status": "max_iters", "iters": 2, "F_norm": 1.0}

    manager._nk = _FailingNewton()
    manager._nk_F = None  # fake Newton: no residual normalisation
    committed = {
        "strain": sd.strain.to_numpy().copy(),
        "strain_t": sd.strain_t.to_numpy().copy(),
        "stress_t": sd.stress_t.to_numpy().copy(),
        "peeq_t": sd.peeq_t.to_numpy().copy(),
        "temperature_t": sd.temperature_t.to_numpy().copy(),
    }
    with pytest.warns(RuntimeWarning, match="did not converge"):
        converged = manager.step(np.diag([0.02, -0.004, 0.0]), 0.125)
    assert not converged
    np.testing.assert_array_equal(sd.strain.to_numpy(), committed["strain"])
    np.testing.assert_array_equal(sd.strain_t.to_numpy(), committed["strain_t"])
    np.testing.assert_array_equal(sd.stress_t.to_numpy(), committed["stress_t"])
    np.testing.assert_array_equal(sd.peeq_t.to_numpy(), committed["peeq_t"])
    np.testing.assert_array_equal(sd.temperature_t.to_numpy(), committed["temperature_t"])
    assert sd.constitutive_dt[None] == pytest.approx(0.125)


def test_failed_staggered_newton_restores_both_active_strain_fields_and_history():
    sd = _make_sim_data(_config(), solver="Implicit_Stag")
    manager = SimManager(sd, solver=object(), max_newton=2)
    strain = np.zeros((1, 1, 1, 3, 3), dtype=np.float64)
    strain[0, 0, 0] = np.diag([0.003, -0.001, 0.0])
    strain_nr = np.zeros_like(strain)
    strain_nr[0, 0, 0] = np.array([[0.002, 0.0004, 0.0], [0.0004, -0.0005, 0.0], [0.0, 0.0, 0.0]])
    sd.strain.from_numpy(strain)
    sd.strain_nr.from_numpy(strain_nr)

    class _FailingStaggeredNewton:
        def solve(self, *_args, **_kwargs):
            sd.strain_nr.fill(9.0)
            sd.Calc_Stress(sd.res1, sd.res2)
            return {"status": "max_iters", "iters": 2, "F_norm": 1.0}

    manager._nk = _FailingStaggeredNewton()
    manager._nk_F = None  # fake Newton: no residual normalisation
    committed = {
        "strain_t": sd.strain_t.to_numpy().copy(),
        "stress_t": sd.stress_t.to_numpy().copy(),
        "peeq_t": sd.peeq_t.to_numpy().copy(),
        "temperature_t": sd.temperature_t.to_numpy().copy(),
    }
    with pytest.warns(RuntimeWarning, match="did not converge"):
        converged = manager.step(np.diag([0.02, -0.004, 0.0]), 0.125)

    assert not converged
    np.testing.assert_array_equal(sd.strain.to_numpy(), strain)
    np.testing.assert_array_equal(sd.strain_nr.to_numpy(), strain_nr)
    np.testing.assert_array_equal(sd.strain_t.to_numpy(), committed["strain_t"])
    np.testing.assert_array_equal(sd.stress_t.to_numpy(), committed["stress_t"])
    np.testing.assert_array_equal(sd.peeq_t.to_numpy(), committed["peeq_t"])
    np.testing.assert_array_equal(sd.temperature_t.to_numpy(), committed["temperature_t"])


def test_strategy_supplies_configured_physical_dt():
    calls: list[float] = []
    strategy = MacroStrainStrategy(
        damage_model="none",
        n_steps=1,
        loading_fn=lambda _i: np.zeros((3, 3)),
        mech_step=lambda _i, _eps, dt: calls.append(dt) or {"converged": True},
        dt=0.0375,
    )
    list(strategy.execute())
    assert calls == [0.0375]
