"""Representative live-manager workflows: homogeneous small/finite strain and mixed oriented."""

from pathlib import Path

import numpy as np
import pytest
import taichi as ti

from tifft.Sim_managers.config.schema import SimConfig
from tifft.Sim_managers.factories.material_factory import MaterialFactory
from tifft.Sim_managers.unified_manager import UnifiedSimManager

_K = 10_000.0
_G = 5_000.0
_PLASTIC = {"sigma0": 100.0, "K": 200.0, "n": 0.2, "p0": 0.001}
_HILL = {"F": 0.7, "G": 0.45, "H": 0.6, "L": 1.4, "M": 1.2, "N": 1.6}
_MATERIAL_1_ELASTIC = {"K": 8_000.0, "G": 3_000.0}
_MATERIAL_1_PLASTIC = {"sigma0": 75.0, "K": 120.0, "n": 0.3, "p0": 0.002}
_MATERIAL_1_HILL = {"F": 0.9, "G": 0.55, "H": 0.75, "L": 1.1, "M": 1.5, "N": 1.25}
_ANGLE = 0.37
_C = np.cos(_ANGLE)
_S = np.sin(_ANGLE)
_R = np.array([[_C, -_S, 0.0], [_S, _C, 0.0], [0.0, 0.0, 1.0]])
_SMALL_TARGET = np.array([[0.02, 0.0, 0.0], [0.0, -0.004, 0.0], [0.0, 0.0, 0.0]])
_MIXED_TARGET = np.array([[0.018, 0.007, 0.0], [0.007, -0.003, 0.0], [0.0, 0.0, 0.001]])
_FINITE_TARGET = np.array([[1.06, 0.04, 0.0], [0.01, 0.97, 0.0], [0.0, 0.0, 1.0]])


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


def _j2_reference(strain: np.ndarray) -> tuple[np.ndarray, float]:
    """Independent radial-return oracle for the homogeneous J2 manager case."""
    lame = _K - 2.0 * _G / 3.0
    elastic = np.zeros((6, 6))
    elastic[:3, :3] = lame
    elastic[np.arange(3), np.arange(3)] += 2.0 * _G
    elastic[3:, 3:] = np.eye(3) * 2.0 * _G
    trial = elastic @ _voigt(strain)
    mean = np.mean(trial[:3])
    deviator = trial.copy()
    deviator[:3] -= mean
    equivalent = np.sqrt(
        1.5 * (np.dot(deviator[:3], deviator[:3]) + 2.0 * np.dot(deviator[3:], deviator[3:]))
    )

    def resistance(peeq: float) -> float:
        return _PLASTIC["sigma0"] + _PLASTIC["K"] * (
            (peeq + _PLASTIC["p0"]) ** _PLASTIC["n"] - _PLASTIC["p0"] ** _PLASTIC["n"]
        )

    if equivalent <= resistance(0.0):
        return trial, 0.0
    lo, hi = 0.0, equivalent / (3.0 * _G)
    for _ in range(160):
        dlam = 0.5 * (lo + hi)
        residual = equivalent - 3.0 * _G * dlam - resistance(dlam)
        if residual > 0.0:
            lo = dlam
        else:
            hi = dlam
    dlam = 0.5 * (lo + hi)
    flow = 1.5 * deviator / equivalent
    return trial - dlam * (elastic @ flow), dlam


@ti.kernel
def _material_point_update(
    behaviour: ti.template(),
    strain: ti.types.ndarray(dtype=ti.f64, ndim=1),
    stress_out: ti.types.ndarray(dtype=ti.f64, ndim=1),
    state_out: ti.types.ndarray(dtype=ti.f64, ndim=1),
):
    """Call one configured behavior directly, independently of SimData routing."""
    zero = ti.Vector.zero(ti.f64, 6)
    increment = ti.Vector([strain[i] for i in ti.static(range(6))], dt=ti.f64)
    result = behaviour.update_with_tangent(
        zero, increment, 0.0, 0.25, 293.0, 1.0, behaviour.criterion_params[None]
    )
    for i in ti.static(range(6)):
        stress_out[i] = result[0][i]
    state_out[0] = result[1]
    state_out[1] = ti.cast(result[9], ti.f64)


def _material_point(behaviour, strain: np.ndarray) -> tuple[np.ndarray, float]:
    stress = np.zeros(6, dtype=np.float64)
    state = np.zeros(2, dtype=np.float64)
    _material_point_update(behaviour, _voigt(strain), stress, state)
    assert state[1] == 1.0
    return _tensor(stress), state[0]


def test_homogeneous_small_strain_manager_solve(tmp_path: Path) -> None:
    """PURPOSE: run one short homogeneous small-strain plastic manager solve.

    DESCRIPTION: a one-voxel PowerLawSimp/J2 configuration goes through the
    complete UnifiedSimManager strategy, bridge, FFT/Newton, and state commit.
    VERIFICATION: the step converges and its committed stress/PEEQ are live.
    """
    phase_path = tmp_path / "small_homogeneous.npz"
    np.savez(phase_path, phase=np.zeros((1, 1, 1), dtype=np.int32))
    config = SimConfig.model_validate(
        {
            "version": "1.0",
            "name": "aniso_small_homogeneous",
            "grid": {
                "dims": [1, 1, 1],
                "spacing": 1.0,
                "dim": 3,
                "periodic": True,
            },
            "physics": {
                "mechanics": {
                    "enabled": True,
                    "formulation": "small_strain",
                    "analysis_type": "quasi_static",
                },
                "damage": {"enabled": False, "model": "none"},
            },
            "materials": [
                {
                    "id": 0,
                    "type": "PowerLawSimp",
                    "Elastic": {"K": _K, "G": _G},
                    "Plastic": _PLASTIC,
                }
            ],
            "microstructure": {
                "type": "voxel_file",
                "params": {"path": str(phase_path)},
            },
            "loading": {
                "control": "strain",
                "components": [
                    {"field": "eps_xx", "value": 0.02},
                    {"field": "eps_yy", "value": -0.004},
                    {"field": "eps_zz", "value": 0.0},
                    {"field": "eps_xy", "value": 0.0},
                    {"field": "eps_yz", "value": 0.0},
                    {"field": "eps_zx", "value": 0.0},
                ],
            },
            "solver": {
                "time": {"total": 0.25, "n_steps": 1, "dt": 0.25},
                "fft": {"backend": "pytorch", "scheme": "standard"},
                "mechanical": {
                    "type": "newton_krylov",
                    "linear_solver": "cg",
                    "preconditioner": "none",
                    "rtol": 1.0e-8,
                    "atol": 1.0e-10,
                    "maxiter": 50,
                },
            },
            "output": {
                "directory": str(tmp_path / "small_output"),
                "format": "npz",
                "fields": ["stress", "strain"],
                "frequency": 1,
            },
            "optimization": {"ti_type": "f64", "torch_device": "cpu"},
        }
    )

    manager = UnifiedSimManager(config=config)
    results = manager.run()
    sim_data = manager._bridge.sim_data
    mech = results[0].diagnostics["mech"]

    assert mech["converged"] is True
    assert mech["newton_iterations"] >= 1
    assert mech["residual"] < 1.0e-8
    achieved_strain = sim_data.strain.to_numpy()[0, 0, 0]
    expected_stress, expected_peeq = _j2_reference(_SMALL_TARGET)
    actual_stress = sim_data.stress_t.to_numpy()[0]
    actual_peeq = sim_data.peeq_t.to_numpy()[0]
    print(
        "ANISO_MANAGER_SMALL_METRICS",
        {
            "target_max_abs": float(np.max(np.abs(achieved_strain - _SMALL_TARGET))),
            "stress_max_abs": float(np.max(np.abs(actual_stress - _tensor(expected_stress)))),
            "stress_max_rel": float(
                np.max(
                    np.abs(actual_stress - _tensor(expected_stress))
                    / np.maximum(np.abs(_tensor(expected_stress)), 1.0e-300)
                )
            ),
            "peeq_abs": float(abs(actual_peeq - expected_peeq)),
            "peeq_rel": float(abs(actual_peeq - expected_peeq) / expected_peeq),
        },
    )
    np.testing.assert_allclose(achieved_strain, _SMALL_TARGET, rtol=0.0, atol=1.0e-12)
    np.testing.assert_allclose(
        sim_data.stress_t.to_numpy()[0],
        _tensor(expected_stress),
        rtol=2.0e-7,
        atol=3.0e-5,
    )
    assert sim_data.peeq_t.to_numpy()[0] == pytest.approx(expected_peeq, rel=1.0e-6)
    assert sim_data.constitutive_dt[None] == pytest.approx(0.25)


def test_homogeneous_finite_strain_manager_solve(tmp_path: Path) -> None:
    """PURPOSE: run one short homogeneous finite-strain plastic manager solve.

    DESCRIPTION: a one-voxel LogStrainJ2 material goes through F-control,
    finite-strain Green projection, Newton/MINRES, P snapshot, and rollover.
    VERIFICATION: the step converges and commits finite P, F, and plastic state.
    """
    phase_path = tmp_path / "finite_homogeneous.npz"
    np.savez(phase_path, phase=np.zeros((1, 1, 1), dtype=np.int32))
    config = SimConfig.model_validate(
        {
            "version": "1.0",
            "name": "aniso_finite_homogeneous",
            "grid": {
                "dims": [1, 1, 1],
                "spacing": 1.0,
                "dim": 3,
                "periodic": True,
            },
            "physics": {
                "mechanics": {
                    "enabled": True,
                    "formulation": "finite_strain",
                    "analysis_type": "quasi_static",
                },
                "damage": {"enabled": False, "model": "none"},
            },
            "materials": [
                {
                    "id": 0,
                    "type": "J2FiniteStrain",
                    "Plastic": {"K": 0.833, "mu": 0.386, "H": 0.1, "tauy0": 0.01},
                }
            ],
            "microstructure": {
                "type": "voxel_file",
                "params": {"path": str(phase_path)},
            },
            "loading": {
                "control": "deformation_gradient",
                "components": [
                    {"field": "F_xx", "value": 1.06},
                    {"field": "F_xy", "value": 0.04},
                    {"field": "F_xz", "value": 0.0},
                    {"field": "F_yx", "value": 0.01},
                    {"field": "F_yy", "value": 0.97},
                    {"field": "F_yz", "value": 0.0},
                    {"field": "F_zx", "value": 0.0},
                    {"field": "F_zy", "value": 0.0},
                    {"field": "F_zz", "value": 1.0},
                ],
            },
            "solver": {
                "time": {"total": 1.0, "n_steps": 1, "dt": 1.0},
                "fft": {"backend": "pytorch", "scheme": "standard"},
                "mechanical": {
                    "type": "newton_krylov",
                    "linear_solver": "minres",
                    "preconditioner": "none",
                    "rtol": 1.0e-8,
                    "atol": 1.0e-10,
                    "maxiter": 50,
                },
            },
            "output": {
                "directory": str(tmp_path / "finite_output"),
                "format": "npz",
                "fields": ["P", "F"],
                "frequency": 1,
            },
            "optimization": {"ti_type": "f64", "torch_device": "cpu"},
        }
    )

    reference_material = MaterialFactory.create(
        [config.materials[0]], ti_type=ti.f64, formulation="finite_strain"
    )[0]
    expected_P, _expected_K4, expected_be, expected_ep = reference_material.constitutive_numpy(
        _FINITE_TARGET, np.eye(3), np.eye(3), 0.0
    )
    manager = UnifiedSimManager(config=config)
    results = manager.run()
    bridge = manager._bridge
    sim_data = bridge.sim_data
    mech = results[0].diagnostics["mech"]
    actual_F = sim_data.strain.to_numpy()[0, 0, 0]
    actual_F_t = sim_data.F_t.to_numpy()[0, 0, 0]
    actual_P = bridge.piola_stress.to_numpy()[0, 0, 0]
    actual_be = sim_data.be_t.to_numpy()[0, 0, 0]
    actual_ep = sim_data.ep_t.to_numpy()[0, 0, 0]
    print(
        "ANISO_MANAGER_FINITE_METRICS",
        {
            "F_target_max_abs": float(np.max(np.abs(actual_F - _FINITE_TARGET))),
            "F_t_target_max_abs": float(np.max(np.abs(actual_F_t - _FINITE_TARGET))),
            "P_max_abs": float(np.max(np.abs(actual_P - expected_P))),
            "P_max_rel": float(
                np.max(np.abs(actual_P - expected_P) / np.maximum(np.abs(expected_P), 1.0e-300))
            ),
            "be_max_abs": float(np.max(np.abs(actual_be - expected_be))),
            "be_max_rel": float(
                np.max(np.abs(actual_be - expected_be) / np.maximum(np.abs(expected_be), 1.0e-300))
            ),
            "ep_abs": float(abs(actual_ep - expected_ep)),
            "ep_rel": float(abs(actual_ep - expected_ep) / expected_ep),
        },
    )

    assert mech["converged"] is True
    assert mech["newton_iterations"] >= 1
    assert mech["residual"] < 1.0e-8
    np.testing.assert_allclose(
        sim_data.strain.to_numpy()[0, 0, 0],
        _FINITE_TARGET,
        rtol=0.0,
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        sim_data.F_t.to_numpy()[0, 0, 0],
        _FINITE_TARGET,
        rtol=0.0,
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        bridge.piola_stress.to_numpy()[0, 0, 0],
        expected_P,
        rtol=2.0e-9,
        atol=2.0e-9,
    )
    np.testing.assert_allclose(
        sim_data.be_t.to_numpy()[0, 0, 0],
        expected_be,
        rtol=2.0e-9,
        atol=2.0e-9,
    )
    assert sim_data.ep_t.to_numpy()[0, 0, 0] == pytest.approx(expected_ep, rel=2.0e-9)


def test_mixed_oriented_manager_uses_domain_objects_and_live_local_response(
    tmp_path: Path,
) -> None:
    """PURPOSE: certify the ordinary mixed-material oriented workflow.

    DESCRIPTION: two physically distinct PowerLawSimp/Hill materials also have
    different orientations on an exact two-phase voxel map.
    The live SimData residual is inspected before the full manager solve.
    VERIFICATION: domains retain distinct objects, local responses separate by
    orientation, and the same mixed configuration converges through run().
    """
    phases = np.zeros((2, 2, 2), dtype=np.int32)
    phases.reshape(-1)[1::2] = 1
    phase_path = tmp_path / "mixed_oriented.npz"
    np.savez(phase_path, phase=phases)
    config = SimConfig.model_validate(
        {
            "version": "1.0",
            "name": "aniso_mixed_oriented",
            "grid": {
                "dims": [2, 2, 2],
                "spacing": 0.5,
                "dim": 3,
                "periodic": True,
            },
            "physics": {
                "mechanics": {
                    "enabled": True,
                    "formulation": "small_strain",
                    "analysis_type": "quasi_static",
                },
                "damage": {"enabled": False, "model": "none"},
            },
            "materials": [
                {
                    "id": 0,
                    "type": "PowerLawSimp",
                    "Elastic": {"K": _K, "G": _G},
                    "Plastic": _PLASTIC,
                    "Criterion": {"model": "hill48", "params": _HILL},
                },
                {
                    "id": 1,
                    "type": "PowerLawSimp",
                    "Elastic": _MATERIAL_1_ELASTIC,
                    "Plastic": _MATERIAL_1_PLASTIC,
                    "Criterion": {"model": "hill48", "params": _MATERIAL_1_HILL},
                    "orientation": {"palette": [{"input_form": "explicit_R", "R": _R.tolist()}]},
                },
            ],
            "microstructure": {
                "type": "voxel_file",
                "params": {"path": str(phase_path)},
            },
            "loading": {
                "control": "strain",
                "components": [
                    {"field": "eps_xx", "value": 0.018},
                    {"field": "eps_yy", "value": -0.003},
                    {"field": "eps_zz", "value": 0.001},
                    {"field": "eps_xy", "value": 0.007},
                    {"field": "eps_yz", "value": 0.0},
                    {"field": "eps_zx", "value": 0.0},
                ],
            },
            "solver": {
                "time": {"total": 0.25, "n_steps": 1, "dt": 0.25},
                "fft": {"backend": "pytorch", "scheme": "standard"},
                "mechanical": {
                    "type": "newton_krylov",
                    "linear_solver": "cg",
                    "preconditioner": "none",
                    "rtol": 1.0e-8,
                    "atol": 1.0e-10,
                    "maxiter": 100,
                },
            },
            "output": {
                "directory": str(tmp_path / "mixed_output"),
                "format": "npz",
                "fields": ["stress", "strain"],
                "frequency": 1,
            },
            "optimization": {"ti_type": "f64", "torch_device": "cpu"},
        }
    )

    probe_manager = UnifiedSimManager(config=config)
    bridge = probe_manager._bridge
    sim_data = bridge.sim_data
    domain_manager = bridge.domain_manager

    assert sim_data.materials[0] is probe_manager.materials[0]
    assert sim_data.materials[1] is probe_manager.materials[1]
    assert sim_data.materials[0] is not sim_data.materials[1]
    assert [domain.mat_id for domain in domain_manager.domains] == [0, 1]

    sim_data.set_time_increment(0.25)
    sim_data.strain.from_numpy(np.broadcast_to(_MIXED_TARGET, (2, 2, 2, 3, 3)).copy())
    sim_data.Calc_Stress(sim_data.res1, sim_data.res2)
    ti.sync()
    local_stress = sim_data.res1.detach().cpu().numpy()
    response_matrix = np.stack(
        [local_stress[phases == 0].mean(axis=0), local_stress[phases == 1].mean(axis=0)]
    )
    material_0_expected, _ = _material_point(probe_manager.materials[0], _MIXED_TARGET)
    material_1_expected_frame, _ = _material_point(
        probe_manager.materials[1], _R.T @ _MIXED_TARGET @ _R
    )
    expected_matrix = np.stack([material_0_expected, _R @ material_1_expected_frame @ _R.T])
    material_1_wrong_for_phase_0, _ = _material_point(probe_manager.materials[1], _MIXED_TARGET)
    material_0_wrong_frame, _ = _material_point(
        probe_manager.materials[0], _R.T @ _MIXED_TARGET @ _R
    )
    wrong_object_matrix = np.stack(
        [material_1_wrong_for_phase_0, _R @ material_0_wrong_frame @ _R.T]
    )

    np.testing.assert_allclose(response_matrix, expected_matrix, rtol=2.0e-10, atol=2.0e-10)
    wrong_object_separation = np.linalg.norm(response_matrix - wrong_object_matrix, axis=(1, 2))
    response_delta = np.abs(response_matrix - expected_matrix)
    print(
        "ANISO_MANAGER_MIXED_LOCAL_METRICS",
        {
            "reference_max_abs": float(np.max(response_delta)),
            "reference_max_rel": float(
                np.max(response_delta / np.maximum(np.abs(expected_matrix), 1.0e-300))
            ),
            "wrong_object_separation": wrong_object_separation.tolist(),
        },
    )
    assert np.all(wrong_object_separation > 1.0)

    solve_manager = UnifiedSimManager(config=config)
    solve_data = solve_manager._bridge.sim_data
    assert np.all(solve_data.strain.to_numpy() == 0.0)
    assert np.all(solve_data.stress_t.to_numpy() == 0.0)
    assert np.all(solve_data.peeq_t.to_numpy() == 0.0)
    results = solve_manager.run()
    mech = results[0].diagnostics["mech"]
    assert mech["converged"] is True
    assert mech["newton_iterations"] >= 1
    assert mech["residual"] < 1.0e-8
    final_macro = solve_data.strain.to_numpy().mean(axis=(0, 1, 2))
    print(
        "ANISO_MANAGER_MIXED_SOLVE_METRICS",
        {
            "macro_target_max_abs": float(np.max(np.abs(final_macro - _MIXED_TARGET))),
            "residual": float(mech["residual"]),
        },
    )
    np.testing.assert_allclose(
        solve_data.strain.to_numpy().mean(axis=(0, 1, 2)),
        _MIXED_TARGET,
        rtol=0.0,
        atol=1.0e-10,
    )
    assert float(np.max(solve_data.peeq_t.to_numpy())) > 0.0
