"""Production SimData material dispatch: each domain keeps its concrete material
(small and finite strain), and a spectral (Miehe) material routes stress, tangent,
the bridge stress snapshot and the energy diagnostics through its ticonstit capability.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti
import torch

from tifft.domains import MaterialDomainManager
from tifft.Operators.GOps import GOps
from tifft.Sim_managers.config.schema import (
    BulkShearElasticParams,
    FFTSolverConfig,
    MaterialConfig,
    PFModelParams,
    PFParams,
)
from tifft.Sim_managers.factories.grid_factory import GridMetadata
from tifft.Sim_managers.factories.material_factory import MaterialFactory
from tifft.Sim_managers.factories.operator_factory import OperatorFactory
from tifft.Sim_managers.wiring.sim_data_bridge import SimDataBridge
from tifft.SimManager.SimData import SimData

DIMS = (2, 2, 2)
DX = 0.5


# ---------------------------------------------------------------------------
# material id -> domain -> concrete material object
# ---------------------------------------------------------------------------
def _two_elastic_configs() -> list[MaterialConfig]:
    return [
        MaterialConfig(
            id=0,
            type="Elastic",
            Elastic=BulkShearElasticParams(K=10.0, G=4.0),
            Criterion={"model": "j2"},
        ),
        MaterialConfig(
            id=1,
            type="Elastic",
            Elastic=BulkShearElasticParams(K=30.0, G=7.0),
            Criterion={"model": "hill48"},
        ),
    ]


def _build_live_path(formulation: str, output_folder: str):
    cfgs = _two_elastic_configs()
    phases = np.zeros(DIMS, dtype=np.int32)
    phases.reshape(-1)[1::2] = 1
    materials = MaterialFactory.create(cfgs, formulation=formulation)
    domain_manager = MaterialDomainManager(phases=phases, materials=cfgs)
    domain_manager.build_domains()
    domain_manager.build_pff_dof_map()
    domain_manager.build_plastic_dof_map()
    grid = GridMetadata(dims=list(DIMS), spacing=[DX, DX, DX], periodic=True)
    gops = OperatorFactory.build(
        FFTSolverConfig(),
        grid,
        nphases=len(materials),
        formulation=formulation,
    )
    sim_data = SimData(
        steps=1,
        dx=DX,
        ndim=3,
        dims=DIMS,
        Solver="Basic",
        domain_manager=domain_manager,
        materials=materials,
        GOps=gops,
        output_folder=output_folder,
        sim_name=f"material_domain_routing_{formulation}",
        delete_files=True,
    )
    return phases, materials, domain_manager, sim_data


def _assert_exact_object_mapping(materials, domain_manager, sim_data) -> None:
    assert {domain.mat_id for domain in domain_manager.domains} == set(materials)
    assert materials[0] is not materials[1]
    for domain in domain_manager.domains:
        assert sim_data.materials[domain.mat_id] is materials[domain.mat_id]


def _small_strain_stress(eps: np.ndarray, K: float, mu: float) -> np.ndarray:
    lame = K - 2.0 * mu / 3.0
    return lame * np.trace(eps) * np.eye(3) + 2.0 * mu * 0.5 * (eps + eps.T)


def _stvk_pk1(F: np.ndarray, K: float, mu: float) -> np.ndarray:
    lame = K - 2.0 * mu / 3.0
    green = 0.5 * (F.T @ F - np.eye(3))
    second_pk = lame * np.trace(green) * np.eye(3) + 2.0 * mu * green
    return F @ second_pk


def test_small_strain_domains_keep_their_concrete_material(tmp_path) -> None:
    phases, materials, domain_manager, sim_data = _build_live_path(
        "small_strain", str(tmp_path / "small")
    )
    _assert_exact_object_mapping(materials, domain_manager, sim_data)
    eps = np.array([[1.0e-3, 2.0e-4, 0.0], [2.0e-4, -3.0e-4, 0.0], [0.0, 0.0, 4.0e-4]])
    sim_data.strain.from_numpy(np.broadcast_to(eps, (*DIMS, 3, 3)).copy())
    sim_data.Calc_Stress(sim_data.res1, sim_data.res2)
    ti.sync()
    actual = sim_data.res1.cpu().numpy()
    expected = {
        0: _small_strain_stress(eps, 10.0, 4.0),
        1: _small_strain_stress(eps, 30.0, 7.0),
    }
    for mat_id, stress in expected.items():
        assert np.allclose(actual[phases == mat_id], stress, rtol=0.0, atol=1e-12)


def test_finite_strain_domains_keep_their_concrete_material(tmp_path) -> None:
    phases, materials, domain_manager, sim_data = _build_live_path(
        "finite_strain", str(tmp_path / "finite")
    )
    _assert_exact_object_mapping(materials, domain_manager, sim_data)
    F = np.array([[1.04, 0.08, 0.0], [0.01, 0.97, 0.02], [0.0, 0.03, 1.02]])
    sim_data.strain.from_numpy(np.broadcast_to(F, (*DIMS, 3, 3)).copy())
    sim_data.Calc_Stress(sim_data.res1, sim_data.res2)
    ti.sync()
    actual = sim_data.res1.cpu().numpy()
    expected = {0: _stvk_pk1(F, 10.0, 4.0), 1: _stvk_pk1(F, 30.0, 7.0)}
    for mat_id, stress in expected.items():
        assert np.allclose(actual[phases == mat_id], stress, rtol=0.0, atol=1e-12)


# ---------------------------------------------------------------------------
# spectral (Miehe) material capability
# ---------------------------------------------------------------------------
@pytest.fixture
def dispatch_env():
    config = MaterialConfig(
        id=0,
        type="Elastic",
        Elastic=BulkShearElasticParams(K=17.3e3, G=8.0e3),
        PF_model=PFModelParams(
            pf_type="spectral",
            mechanical_degradation="spectral",
            params=PFParams(model="at2_miehe", Gc=4.7, ell=0.125, kappa=1.0e-6),
        ),
    )
    materials = MaterialFactory.create([config], ti_type=ti.f64)
    phases = np.zeros(DIMS, dtype=np.int32)
    manager = MaterialDomainManager(phases=phases, materials=[config])
    manager.build_domains()
    manager.build_pff_dof_map()
    manager.build_plastic_dof_map()
    gops = GOps(DIMS, 1, DX, freq="Standard", ndim=3, default_fp=ti.f64)
    sim_data = SimData(
        steps=1,
        dx=DX,
        ndim=3,
        dims=DIMS,
        Solver="Implicit_Stag",
        domain_manager=manager,
        materials=materials,
        GOps=gops,
        output_folder="/tmp/tifft_spectral_dispatch",
        sim_name="spectral_dispatch",
        delete_files=True,
        default_fp=ti.f64,
    )
    return config, materials[0], manager, sim_data


def _torch_pair():
    shape = (*DIMS, 3, 3)
    return torch.zeros(shape, dtype=torch.float64), torch.zeros(shape, dtype=torch.float64)


def _fill_strain_nr(sd, eps: np.ndarray) -> None:
    sd.strain_nr.from_numpy(np.broadcast_to(eps, (*DIMS, 3, 3)).copy())


def test_simdata_dispatch_matches_material_capability(dispatch_env):
    """Stress and tangent actions route through the production ticonstit object."""
    _, material, _, sd = dispatch_env
    eps = np.diag([8.0e-4, -3.0e-4, 1.0e-4])
    deps = np.array([[0.2, 0.1, 0.0], [0.1, -0.3, 0.05], [0.0, 0.05, 0.1]])
    _fill_strain_nr(sd, eps)
    sd.damage.fill(0.41)

    stress_out, scratch = _torch_pair()
    sd.Calc_Stress(stress_out, scratch)
    tangent_out, scratch2 = _torch_pair()
    x = torch.from_numpy(np.broadcast_to(deps, (*DIMS, 3, 3)).copy())
    sd.Apply_C_deps(x, tangent_out, scratch2)
    ti.sync()

    eps_field = ti.Matrix.field(3, 3, dtype=ti.f64, shape=())
    deps_field = ti.Matrix.field(3, 3, dtype=ti.f64, shape=())
    sigma_ref = ti.Matrix.field(3, 3, dtype=ti.f64, shape=())
    action_ref = ti.Matrix.field(3, 3, dtype=ti.f64, shape=())
    eps_field[None] = eps
    deps_field[None] = deps

    @ti.kernel
    def evaluate_direct():
        sigma, _tangent, _psi_plus, _psi_minus = material.eval_spectral_pf(eps_field[None], 0.41)
        sigma_ref[None] = sigma
        action_ref[None] = material.apply_spectral_pf_tangent(
            eps_field[None], 0.41, deps_field[None]
        )

    evaluate_direct()
    expected_sigma = np.broadcast_to(sigma_ref[None].to_numpy(), (*DIMS, 3, 3))
    expected_action = np.broadcast_to(action_ref[None].to_numpy(), (*DIMS, 3, 3))
    np.testing.assert_allclose(stress_out.numpy(), expected_sigma, rtol=2.0e-12)
    np.testing.assert_allclose(tangent_out.numpy(), expected_action, rtol=2.0e-12)
    assert np.allclose(scratch.numpy(), 0.0)
    assert np.allclose(scratch2.numpy(), 0.0)


@pytest.mark.parametrize(
    ("policy", "floor"),
    [("exact", None), ("floor", 0.1), ("undamaged", None)],
)
def test_spectral_operator_equals_tangent_under_all_policies(dispatch_env, policy, floor):
    """A surrogate Jacobian policy must not touch a pure-voxel spectral tangent."""
    _, _, _, sd = dispatch_env
    sd.composite_jacobian_policy = policy
    sd.composite_jacobian_floor = floor
    deps = np.array([[0.2, 0.1, 0.0], [0.1, -0.3, 0.05], [0.0, 0.05, 0.1]])
    x = torch.from_numpy(np.broadcast_to(deps, (*DIMS, 3, 3)).copy())
    sd.damage.fill(0.41)

    tangent_out, scratch = _torch_pair()
    sd.Apply_C_deps(x, tangent_out, scratch)
    operator_out, scratch2 = _torch_pair()
    sd.Apply_mechanical_operator(x, operator_out, scratch2)
    np.testing.assert_allclose(operator_out.numpy(), tangent_out.numpy(), rtol=2.0e-12)
    assert np.allclose(scratch.numpy(), 0.0)
    assert np.allclose(scratch2.numpy(), 0.0)


def test_explicit_capability_forces_newton_and_linear_fails_closed(dispatch_env):
    """Mechanical-mode eligibility consumes the real material capability."""
    config, material, manager, _ = dispatch_env

    def resolve(requested: str) -> str:
        bridge = object.__new__(SimDataBridge)
        bridge._formulation = "small_strain"
        bridge._mech_solver_cfg = SimpleNamespace(nonlinear_mode=requested)
        bridge._material_configs = [config]
        bridge._materials = {0: material}
        bridge._dm = SimpleNamespace(domains=manager.domains)
        return bridge._resolve_mechanical_mode()

    assert resolve("auto") == "newton"
    assert resolve("newton") == "newton"
    with pytest.raises(ValueError, match="nonlinear_mode='linear' is ineligible"):
        resolve("linear")


def test_bridge_stress_snapshot_uses_spectral_capability(dispatch_env):
    """The post-Newton stress snapshot must not scalar-degrade a spectral material:
    ``sim_data.stress`` (read by ASB and the output) has to be the stress the FFT
    residual saw, so the spectral snapshot kernel is the one dispatched.
    """
    _, material, manager, sd = dispatch_env
    eps = np.diag([8.0e-4, -3.0e-4, 1.0e-4])
    d = 0.41
    _fill_strain_nr(sd, eps)
    sd.damage.fill(d)

    domain = manager.domains[0]
    bridge = object.__new__(SimDataBridge)
    bridge._snapshot_stress_domain_spectral(domain.voxel_indices, material.eval_spectral_pf, sd)

    eps_field = ti.Matrix.field(3, 3, dtype=ti.f64, shape=())
    sigma_ref = ti.Matrix.field(3, 3, dtype=ti.f64, shape=())
    eps_field[None] = eps

    @ti.kernel
    def evaluate_direct():
        sigma, _tangent, _psi_plus, _psi_minus = material.eval_spectral_pf(eps_field[None], d)
        sigma_ref[None] = sigma

    evaluate_direct()
    expected_sigma = np.broadcast_to(sigma_ref[None].to_numpy(), (*DIMS, 3, 3))
    np.testing.assert_allclose(sd.stress.to_numpy(), expected_sigma, rtol=2.0e-12)


def test_energy_diagnostics_fail_closed_for_spectral_material(dispatch_env):
    """Energy diagnostics refuse a spectral material with a clear reason rather
    than reporting a wrong value."""
    _, material, manager, sd = dispatch_env

    bridge = object.__new__(SimDataBridge)
    bridge._sim_data = sd
    bridge._dm = SimpleNamespace(domains=manager.domains)
    bridge._damage_full = sd.damage
    bridge._formulation = "small_strain"
    bridge._gops = SimpleNamespace(laplacian_scheme="Standard")
    bridge._grid = SimpleNamespace(dims=DIMS)
    bridge._materials = {0: material}

    result = bridge.pff_energy_diagnostics_provider(0)
    assert result["available"] is False
    assert "spectral" in result["reason"].lower()
