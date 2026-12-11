"""``PureMaterialResponseProvider``: stress, tangent and damage-token contract against live
SimData dispatch, for pure elastic, split-degradation and scalar-drive cohorts.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pytest
import taichi as ti
import torch

from ticonstit.bricks.damage_coupling import PFDamageCoupling
from ticonstit.PFF.normalize_pf_params import QUADRATIC_AT1_PROFILE
from ticonstit.utils.math_utils import from_voigt, to_voigt
from tifft.domains import MaterialDomainManager
from tifft.domains.mechanical_response import PureMaterialResponseProvider
from tifft.Operators.DisplacementMechanics import DisplacementMechanics
from tifft.Operators.GOps import GOps
from tifft.Operators.mechanical_discretization import MechanicalDiscretization
from tifft.Sim_managers.config.schema import (
    BulkShearElasticParams,
    CoupledPFParams,
    ElasticAnisotropicParams,
    MaterialConfig,
    OrientationConfig,
    PFModelParams,
    PFParams,
)
from tifft.Sim_managers.factories.material_factory import MaterialFactory
from tifft.SimManager.SimData import SimData

DIMS = (4, 4, 4)


@pytest.fixture(scope="module", autouse=True)
def _cpu_taichi_arch():
    """Keep Taichi on the CPU arch for this module.

    Every tensor here is a CPU Torch tensor and the provider's zero-copy guard requires Torch and
    Taichi on the same device. Taichi lets ``TI_ARCH`` override the ``ti.init(arch=ti.cpu)`` of the
    suite's per-test fixture, so on a lane that exports ``TI_ARCH=cuda`` the guard would reject
    every call. Dropping the variable for the module (before the function-scoped init) pins CPU.
    """
    previous = os.environ.pop("TI_ARCH", None)
    yield
    if previous is not None:
        os.environ["TI_ARCH"] = previous


DX = 1.0 / DIMS[0]
SEED = 1729


def _stiffness(scale: float) -> list[list[float]]:
    C = np.array(
        [
            [16.0, 6.0, 5.5, 0.0, 0.0, 0.0],
            [6.0, 15.0, 5.8, 0.0, 0.0, 0.0],
            [5.5, 5.8, 14.5, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 4.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 4.2, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 4.4],
        ]
    )
    return (scale * C).tolist()


def _orientation(theta: float) -> OrientationConfig:
    return OrientationConfig(
        palette=[
            {
                "input_form": "axis_angle",
                "axis": [0.0, 0.0, 1.0],
                "angle": theta,
            }
        ]
    )


def _pf(params: PFParams) -> PFModelParams:
    return PFModelParams(pf_type="spall", params=params)


def _materials() -> list[MaterialConfig]:
    return [
        MaterialConfig(
            id=0,
            type="Elastic",
            Elastic=BulkShearElasticParams(K=12.0, G=4.5),
            PF_model=_pf(PFParams(Gc=1.0, ell=0.10, model="canonical", **QUADRATIC_AT1_PROFILE)),
        ),
        MaterialConfig(
            id=1,
            type="Elastic",
            Elastic=ElasticAnisotropicParams(model="anisotropic", C_voigt=_stiffness(1.0)),
            PF_model=_pf(PFParams(Gc=1.2, ell=0.12, model="at2_miehe")),
            orientation=_orientation(0.37),
        ),
        MaterialConfig(
            id=2,
            type="Elastic",
            Elastic=ElasticAnisotropicParams(model="anisotropic", C_voigt=_stiffness(1.4)),
            PF_model=_pf(
                PFParams(
                    Gc=1.4,
                    ell=0.14,
                    xi=1.0,
                    model="canonical",
                    m=2.3,
                    a1=2.7,
                    a2=0.45,
                    a3=0.12,
                )
            ),
            orientation=_orientation(-0.61),
        ),
    ]


def _phases(nmaterials: int = 3) -> np.ndarray:
    phases = np.empty(DIMS, dtype=np.int32)
    for k in range(DIMS[2]):
        phases[:, :, k] = min(k * nmaterials // DIMS[2], nmaterials - 1)
    return phases


def _build_sim_data(configs: list[MaterialConfig], phases: np.ndarray, name: str) -> SimData:
    manager = MaterialDomainManager(phases, configs, ti_type=ti.f64)
    manager.build_domains()
    manager.build_pff_dof_map()
    manager.build_plastic_dof_map()
    models = MaterialFactory.create(configs, ti_type=ti.f64)
    gops = GOps(
        DIMS,
        len(configs),
        DX,
        freq="Standard",
        ndim=3,
        default_fp=ti.f64,
    )
    return SimData(
        steps=1,
        dx=DX,
        ndim=3,
        dims=DIMS,
        Solver="Basic",
        domain_manager=manager,
        materials=models,
        GOps=gops,
        output_folder=f"/tmp/{name}",
        sim_name=name,
        delete_files=True,
        default_fp=ti.f64,
    )


@dataclass
class _LiveCase:
    sim_data: SimData
    provider: PureMaterialResponseProvider
    damage: torch.Tensor


@pytest.fixture
def live_cases() -> dict[str, _LiveCase]:
    main = _build_sim_data(_materials(), _phases(), "provider_main")
    main_damage = np.choose(_phases(), [0.83, 0.91, 0.96]).astype(np.float64)
    main.damage.from_numpy(main_damage.reshape(-1))
    main_provider = PureMaterialResponseProvider.from_sim_data(main)
    main_damage_t = torch.empty(DIMS, dtype=torch.float64)
    main_provider.copy_damage_from_sim_data(main_damage_t)

    # A separate all-AT1 heterogeneous fixture exercises the authoritative
    # anisotropic-ell field and generation counter before any solve launches.
    ell_configs = [
        MaterialConfig(
            id=i,
            type="Elastic",
            Elastic=BulkShearElasticParams(K=10.0 + i, G=4.0 + i),
            PF_model=_pf(
                PFParams(
                    Gc=1.0 + i,
                    ell=0.1 + 0.05 * i,
                    model="canonical",
                    **QUADRATIC_AT1_PROFILE,
                )
            ),
        )
        for i in range(2)
    ]
    ell = _build_sim_data(ell_configs, _phases(2), "provider_ell")
    ell.enable_anisotropic_pf_ell(ell_axes=(0.5, 1.0, 2.0), ell_ref=1.0)
    ell.set_pf_ell_ratio(np.linspace(0.7, 1.4, np.prod(DIMS)).reshape(DIMS))
    ell.damage.from_numpy(np.linspace(0.2, 0.9, np.prod(DIMS)))
    ell_provider = PureMaterialResponseProvider.from_sim_data(ell)
    ell_damage_t = torch.empty(DIMS, dtype=torch.float64)
    ell_provider.copy_damage_from_sim_data(ell_damage_t)

    return {
        "main": _LiveCase(main, main_provider, main_damage_t),
        "ell": _LiveCase(ell, ell_provider, ell_damage_t),
    }


def _live_stress(sim_data: SimData, strain: torch.Tensor) -> torch.Tensor:
    sim_data.strain.from_numpy(strain.numpy())
    out = torch.empty((*DIMS, 3, 3), dtype=torch.float64)
    imag = torch.empty_like(out)
    sim_data.Calc_Stress(out, imag)
    ti.sync()
    return out


def _live_tangent(sim_data: SimData, direction: torch.Tensor) -> torch.Tensor:
    out = torch.empty((*DIMS, 3, 3), dtype=torch.float64)
    imag = torch.empty_like(out)
    sim_data.Apply_C_deps(direction, out, imag)
    ti.sync()
    return out


def _independent_oriented_elastic(sim_data: SimData, strain: torch.Tensor) -> torch.Tensor:
    """NumPy oracle independent of the shared Taichi orientation helper."""
    strain_np = strain.numpy()
    phases = _phases()
    orient_id = sim_data.domain_manager.orient_id.to_numpy()
    palette = sim_data.domain_manager.R_palette.to_numpy()
    expected = np.empty_like(strain_np)
    for index in np.ndindex(DIMS):
        elastic = sim_data.materials[int(phases[index])].StressModel.elastic
        R = palette[int(orient_id[index])]
        local = R.T @ strain_np[index] @ R
        local_sym = 0.5 * (local + local.T)
        if hasattr(elastic, "C4_tensor_np"):
            local_stress = np.einsum("ijkl,kl->ij", elastic.C4_tensor_np, local_sym)
        else:
            local_stress = elastic.Lame * np.trace(local) * np.eye(3) + 2.0 * elastic.mu * local_sym
        expected[index] = R @ local_stress @ R.T
    return torch.from_numpy(expected)


def test_provider_matches_actual_simdata_stress_and_tangent_at_high_damage(
    live_cases,
) -> None:
    """AT1, AT2, nonquadratic canonical, and both orientations match live dispatch."""
    case = live_cases["main"]
    rng = np.random.default_rng(SEED)
    strain = torch.from_numpy(rng.normal(size=(*DIMS, 3, 3))).contiguous()
    direction = torch.from_numpy(rng.normal(size=(*DIMS, 3, 3))).contiguous()
    stress_expected = _live_stress(case.sim_data, strain)
    tangent_expected = _live_tangent(case.sim_data, direction)

    stress = torch.empty_like(strain)
    imag = torch.empty_like(strain)
    token = case.provider.stress(strain, case.damage, stress, imag)
    tangent = torch.empty_like(strain)
    tangent_imag = torch.empty_like(strain)
    case.provider.apply_jv(token, direction, case.damage, tangent, tangent_imag)

    torch.testing.assert_close(stress, stress_expected, rtol=2.0e-13, atol=2.0e-13)
    torch.testing.assert_close(tangent, tangent_expected, rtol=2.0e-13, atol=2.0e-13)

    # At d=0, g(0)=1 for all three normalized laws.  This independent NumPy
    # oracle prevents provider/legacy parity from hiding a shared rotation bug.
    zero_damage = torch.zeros_like(case.damage)
    intact = torch.empty_like(strain)
    intact_imag = torch.empty_like(strain)
    case.provider.stress(strain, zero_damage, intact, intact_imag)
    torch.testing.assert_close(
        intact,
        _independent_oriented_elastic(case.sim_data, strain),
        rtol=2.0e-13,
        atol=2.0e-13,
    )


def test_anisotropic_ell_ratio_matches_and_generation_invalidates(live_cases) -> None:
    case = live_cases["ell"]
    rng = np.random.default_rng(SEED + 1)
    strain = torch.from_numpy(rng.normal(size=(*DIMS, 3, 3))).contiguous()
    expected = _live_stress(case.sim_data, strain)
    got = torch.empty_like(strain)
    imag = torch.empty_like(strain)
    token = case.provider.stress(strain, case.damage, got, imag)
    torch.testing.assert_close(got, expected, rtol=2.0e-13, atol=2.0e-13)

    case.sim_data.set_pf_ell_ratio(np.full(DIMS, 1.1))
    with pytest.raises(RuntimeError, match="ell_ratio changed"):
        case.provider.apply_jv(token, strain, case.damage, got, imag)


def test_token_requires_residual_and_rejects_stale_or_mutated_damage(live_cases) -> None:
    source = live_cases["main"]
    provider = PureMaterialResponseProvider.from_sim_data(source.sim_data)
    damage = source.damage.clone()
    tensor = torch.zeros((*DIMS, 3, 3), dtype=torch.float64)
    out = torch.empty_like(tensor)
    imag = torch.empty_like(tensor)

    with pytest.raises(RuntimeError, match="preceding stress"):
        provider.apply_jv(None, tensor, damage, out, imag)  # type: ignore[arg-type]

    token = provider.stress(tensor, damage, out, imag)
    assert provider.apply_jv(token, tensor, damage, out, imag) is token
    assert provider.apply_jv(token, tensor, damage, out, imag) is token

    damage[0, 0, 0] += 0.01
    with pytest.raises(RuntimeError, match="damage changed"):
        provider.apply_jv(token, tensor, damage, out, imag)
    new_token = provider.stress(tensor, damage, out, imag)
    with pytest.raises(RuntimeError, match="stale"):
        provider.apply_jv(token, tensor, damage, out, imag)
    assert new_token is provider.token


def test_operator_reuses_workspaces_and_rejects_jv_before_residual(live_cases) -> None:
    case = live_cases["main"]
    disc = MechanicalDiscretization(DIMS, (DX, DX, DX), "rotated")
    op = DisplacementMechanics(disc, case.provider, case.damage)
    v = torch.zeros((*DIMS, 3), dtype=torch.float64)
    out = torch.empty_like(v)
    with pytest.raises(RuntimeError, match="preceding residual"):
        op.apply_jv_torch(out, v)

    u = torch.zeros_like(v)
    op.residual_torch(out, u, np.zeros((3, 3)))
    ids_before = tuple(
        id(value) for value in (op._h, op._s, op._s_imag, op._solver_in, op._solver_out)
    )
    op.apply_jv_torch(out, v)
    op.apply_jv_torch(out, v)
    ids_after = tuple(
        id(value) for value in (op._h, op._s, op._s_imag, op._solver_in, op._solver_out)
    )
    assert ids_after == ids_before
    assert op.stats()["solver_adapter_full_grid_allocations_per_apply"] == 0


def test_zero_copy_guards_preserve_storage_and_reject_noncontiguous(live_cases) -> None:
    case = live_cases["main"]
    tensor = torch.zeros((*DIMS, 3, 3), dtype=torch.float64)
    out = torch.empty_like(tensor)
    imag = torch.empty_like(tensor)
    pointers = (tensor.data_ptr(), case.damage.data_ptr(), out.data_ptr(), imag.data_ptr())
    case.provider.stress(tensor, case.damage, out, imag)
    assert pointers == (
        tensor.data_ptr(),
        case.damage.data_ptr(),
        out.data_ptr(),
        imag.data_ptr(),
    )
    noncontiguous = tensor.transpose(0, 1)
    assert not noncontiguous.is_contiguous()
    with pytest.raises(ValueError, match="must be contiguous"):
        case.provider.stress(noncontiguous, case.damage, out, imag)


def test_provider_external_buffers_support_f32_without_hidden_conversion(live_cases) -> None:
    case = live_cases["main"]
    rng = np.random.default_rng(SEED + 3)
    strain64 = torch.from_numpy(rng.normal(size=(*DIMS, 3, 3))).contiguous()
    stress64 = torch.empty_like(strain64)
    imag64 = torch.empty_like(strain64)
    case.provider.stress(strain64, case.damage, stress64, imag64)

    strain32 = strain64.float().contiguous()
    damage32 = case.damage.float().contiguous()
    stress32 = torch.empty_like(strain32)
    imag32 = torch.empty_like(strain32)
    pointers = (strain32.data_ptr(), damage32.data_ptr(), stress32.data_ptr(), imag32.data_ptr())
    case.provider.stress(strain32, damage32, stress32, imag32)
    assert pointers == (
        strain32.data_ptr(),
        damage32.data_ptr(),
        stress32.data_ptr(),
        imag32.data_ptr(),
    )
    torch.testing.assert_close(stress32, stress64.float(), rtol=2.0e-5, atol=2.0e-6)


def test_domain_coverage_and_allocation_inventory_fail_closed(live_cases) -> None:
    provider = live_cases["main"].provider
    report = provider.field_allocation_report()
    assert report["materializes_dense_C6_field"] is False
    assert report["uses_authoritative_orientation_palette"] is True
    assert report["host_full_field_transfers_per_jv"] == 0
    assert report["compact_index_list_bytes"] < report["dense_stiffness_bytes_avoided"]

    with pytest.raises(ValueError, match="cover every voxel exactly once"):
        PureMaterialResponseProvider(
            DIMS,
            provider.domains[:-1],
            R_palette=provider.R_palette,
            orient_id=provider.orient_id,
            has_orientation=provider.has_orientation,
        )


def test_operator_jv_matches_residual_directional_difference(live_cases) -> None:
    case = live_cases["main"]
    disc = MechanicalDiscretization(DIMS, (DX, DX, DX), "rotated")
    op = DisplacementMechanics(disc, case.provider, case.damage)
    rng = np.random.default_rng(SEED + 2)
    u = torch.from_numpy(rng.normal(size=(*DIMS, 3))).contiguous()
    v = torch.from_numpy(rng.normal(size=(*DIMS, 3))).contiguous() * 1.0e-3
    macro = np.zeros((3, 3))
    residual = torch.empty_like(u)
    op.residual_torch(residual, u, macro)
    jv = torch.empty_like(u)
    op.apply_jv_torch(jv, v)

    step = 1.0e-6
    plus = torch.empty_like(u)
    minus = torch.empty_like(u)
    op.residual_torch(plus, u + step * v, macro)
    op.residual_torch(minus, u - step * v, macro)
    finite_difference = (plus - minus) / (2.0 * step)
    torch.testing.assert_close(jv, finite_difference, rtol=2.0e-6, atol=1.0e-7)


# --------------------------------------------------------------------------
# split-degradation and scalar-drive cohorts on a single-material 2^3 grid
# --------------------------------------------------------------------------
COHORT_DIMS = (2, 2, 2)
COHORT_DX = 0.5


def _pf_params(**kwargs) -> PFParams:
    values = {"model": "at2_miehe", "Gc": 4.7, "ell": 0.125, "kappa": 1.0e-6}
    values.update(kwargs)
    return PFParams(**values)


def _config(kind: str) -> MaterialConfig:
    if kind == "modal_amor":
        elastic = ElasticAnisotropicParams(
            model="anisotropic",
            C_voigt=np.diag([30.0, 23.0, 17.0, 9.0, 7.0, 5.0]).tolist(),
        )
        pf = PFModelParams(
            pf_type="modal_amor",
            mechanical_degradation="modal_amor",
            params=_pf_params(),
        )
    elif kind == "coupled":
        elastic = BulkShearElasticParams(K=17.3, G=8.0)
        pf = PFModelParams(
            pf_type="coupled",
            params=CoupledPFParams(
                asb=_pf_params(Gc=3.9),
                spall=_pf_params(Gc=5.1),
            ),
        )
    elif kind == "modal_drive_scalar_mismatch":
        elastic = BulkShearElasticParams(K=17.3, G=8.0)
        pf = PFModelParams(
            pf_type="modal_amor",
            mechanical_degradation="isotropic",
            allow_split_mismatch=True,
            params=_pf_params(),
        )
    elif kind == "spectral_drive_scalar":
        elastic = BulkShearElasticParams(K=17.3, G=8.0)
        pf = PFModelParams(
            pf_type="spectral",
            mechanical_degradation="isotropic",
            params=_pf_params(),
        )
    elif kind == "asb_spectral_mismatch":
        elastic = BulkShearElasticParams(K=17.3, G=8.0)
        pf = PFModelParams(
            pf_type="asb",
            mechanical_degradation="spectral",
            params=_pf_params(),
        )
    elif kind == "modal_mechanics_spectral_drive_mismatch":
        elastic = BulkShearElasticParams(K=17.3, G=8.0)
        pf = PFModelParams(
            pf_type="spectral",
            mechanical_degradation="modal_amor",
            allow_split_mismatch=True,
            params=_pf_params(),
        )
    else:
        elastic = BulkShearElasticParams(K=17.3, G=8.0)
        pf = PFModelParams(
            pf_type=kind,
            mechanical_degradation="spectral" if kind == "spectral" else "isotropic",
            params=_pf_params(),
        )
    return MaterialConfig(id=0, type="Elastic", Elastic=elastic, PF_model=pf)


def _build_cohort_sim_data(kind: str) -> tuple[object, SimData]:
    config = _config(kind)
    materials = MaterialFactory.create([config], ti_type=ti.f64)
    manager = MaterialDomainManager(np.zeros(COHORT_DIMS, dtype=np.int32), [config], ti_type=ti.f64)
    manager.build_domains()
    manager.build_pff_dof_map()
    manager.build_plastic_dof_map()
    sim_data = SimData(
        steps=1,
        dx=COHORT_DX,
        ndim=3,
        dims=COHORT_DIMS,
        Solver="Basic",
        domain_manager=manager,
        materials=materials,
        GOps=GOps(COHORT_DIMS, 1, COHORT_DX, freq="Standard", ndim=3, default_fp=ti.f64),
        output_folder=f"/tmp/cohort_{kind}",
        sim_name=f"cohort_{kind}",
        delete_files=True,
        default_fp=ti.f64,
    )
    return materials[0], sim_data


def _build_cohort(kind: str) -> tuple[object, PureMaterialResponseProvider]:
    model, sim_data = _build_cohort_sim_data(kind)
    return model, PureMaterialResponseProvider.from_sim_data(sim_data)


def _tensor(value: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.broadcast_to(value, (*COHORT_DIMS, 3, 3)).copy())


def _point_split_response(model, eps: np.ndarray, d: float, deps: np.ndarray):
    eps_f = ti.Matrix.field(3, 3, ti.f64, shape=())
    deps_f = ti.Matrix.field(3, 3, ti.f64, shape=())
    stress_f = ti.Matrix.field(3, 3, ti.f64, shape=())
    action_f = ti.Matrix.field(3, 3, ti.f64, shape=())
    eps_f[None] = eps
    deps_f[None] = deps

    @ti.kernel
    def evaluate():
        sigma, _tangent, _psi_plus, _psi_minus = model.eval_spectral_pf(eps_f[None], d)
        stress_f[None] = sigma
        action_f[None] = model.apply_spectral_pf_tangent(eps_f[None], d, deps_f[None])

    evaluate()
    return stress_f[None].to_numpy(), action_f[None].to_numpy()


@pytest.mark.parametrize("kind", ["spectral", "modal_amor"])
def test_split_cohorts_use_factory_stress_tangent_and_frozen_branch(kind: str) -> None:
    model, provider = _build_cohort(kind)
    eps = np.array([[0.020, 0.004, 0.0], [0.004, -0.006, 0.002], [0.0, 0.002, 0.003]])
    deps = np.array([[0.30, 0.08, 0.0], [0.08, -0.12, 0.03], [0.0, 0.03, 0.07]])
    strain = _tensor(eps)
    direction = _tensor(deps)
    damage = torch.full(COHORT_DIMS, 0.61, dtype=torch.float64)
    stress = torch.empty_like(strain)
    scratch = torch.empty_like(strain)
    token = provider.stress(strain, damage, stress, scratch)

    expected_stress, expected_action = _point_split_response(model, eps, 0.61, deps)
    torch.testing.assert_close(stress[0, 0, 0], torch.from_numpy(expected_stress))

    # The operator is allowed to reuse/overwrite its B(u) workspace after the
    # residual; Jv must still read the provider's persistent device snapshot.
    strain.fill_(9.0)
    action = torch.empty_like(direction)
    provider.apply_jv(token, direction, damage, action, scratch)
    torch.testing.assert_close(action[0, 0, 0], torch.from_numpy(expected_action))

    step = 1.0e-7
    plus = torch.empty_like(stress)
    minus = torch.empty_like(stress)
    provider.stress(_tensor(eps + step * deps), damage, plus, scratch)
    provider.stress(_tensor(eps - step * deps), damage, minus, scratch)
    torch.testing.assert_close(
        action,
        (plus - minus) / (2.0 * step),
        rtol=2.0e-7,
        atol=2.0e-8,
    )

    caps = provider.capabilities()["cohorts"][0]
    assert caps["source_law"] == kind
    assert caps["experimental"] is (kind == "modal_amor")
    assert caps["drive_matches_mechanical_potential"] is True
    assert provider.capabilities()["energy_is_potential"] is True


def test_spectral_compression_is_not_scalar_degradation_fallback() -> None:
    model, provider = _build_cohort("spectral")
    eps = -0.02 * np.eye(3)
    strain = _tensor(eps)
    damage = torch.full(COHORT_DIMS, 0.83, dtype=torch.float64)
    stress = torch.empty_like(strain)
    scratch = torch.empty_like(strain)
    provider.stress(strain, damage, stress, scratch)

    intact_f = ti.Matrix.field(3, 3, ti.f64, shape=())
    scalar_f = ti.Matrix.field(3, 3, ti.f64, shape=())
    eps_f = ti.Matrix.field(3, 3, ti.f64, shape=())
    eps_f[None] = eps

    @ti.kernel
    def scalar_fallback():
        intact_f[None] = model.StressModel.elastic.apply_C(eps_f[None])
        scalar_f[None] = model.PF_Spall.degradation(0.83) * intact_f[None]

    scalar_fallback()
    torch.testing.assert_close(stress[0, 0, 0], torch.from_numpy(intact_f[None].to_numpy()))
    assert not torch.allclose(stress[0, 0, 0], torch.from_numpy(scalar_f[None].to_numpy()))


@pytest.mark.parametrize(
    "kind",
    [
        "modal_drive_scalar_mismatch",
        "modal_mechanics_spectral_drive_mismatch",
        "spectral_drive_scalar",
    ],
)
def test_modal_split_mismatch_preserves_experimental_nonpotential_policy(kind: str) -> None:
    _, provider = _build_cohort(kind)
    cohort = provider.capabilities()["cohorts"][0]
    assert cohort["experimental"] is (kind != "spectral_drive_scalar")
    assert cohort["drive_matches_mechanical_potential"] is False
    assert provider.capabilities()["energy_is_potential"] is False


@pytest.mark.parametrize("kind", ["asb", "spall"])
def test_scalar_drives_use_factory_closures_without_extra_degradation(kind: str) -> None:
    model, provider = _build_cohort(kind)
    eps = np.array([[0.02, 0.04, 0.0], [0.04, -0.005, 0.0], [0.0, 0.0, 0.01]])
    strain = _tensor(eps)
    damage = torch.full(COHORT_DIMS, 0.79, dtype=torch.float64)
    stress = torch.empty_like(strain)
    scratch = torch.empty_like(strain)
    token = provider.stress(strain, damage, stress, scratch)
    drive = torch.empty(COHORT_DIMS, dtype=torch.float64)
    provider.recover_drives(token, damage, {kind: drive}, [kind])
    assert provider.capabilities()["energy_is_potential"] is False
    with pytest.raises(RuntimeError, match="damage changed"):
        provider.recover_drives(
            token,
            damage,
            {kind: drive},
            [kind],
            damage_generation=1,
        )

    eps_f = ti.Matrix.field(3, 3, ti.f64, shape=())
    expected_f = ti.field(ti.f64, shape=())
    wrong_f = ti.field(ti.f64, shape=())
    eps_f[None] = eps

    @ti.kernel
    def evaluate():
        eps6 = to_voigt(eps_f[None])
        if ti.static(kind == "asb"):
            g = model.PF_ASB.degradation(0.79)
            sigma_d = g * model.StressModel.elastic.apply_C(eps_f[None])
            sigma6 = to_voigt(sigma_d)
            expected_f[None] = model.PF_ASB.psi_drive_instant_effective(
                model.StressModel.elastic.K,
                model.StressModel.elastic.mu,
                sigma6,
                1.0,
                g,
            )
            wrong_f[None] = model.PF_ASB.psi_drive_instant(
                model.StressModel.elastic.K,
                model.StressModel.elastic.mu,
                sigma6,
                1.0,
            )
        else:
            expected_f[None] = model.PF_Spall.psi_drive_instant(
                model.StressModel.elastic.K,
                model.StressModel.elastic.mu,
                eps6,
                1.0,
            )
            wrong_f[None] = expected_f[None]

    evaluate()
    torch.testing.assert_close(drive, torch.full_like(drive, float(expected_f[None])))
    if kind == "asb":
        assert float(wrong_f[None]) < 0.1 * float(expected_f[None])


def test_asb_drive_over_spectral_mechanics_uses_factory_effective_stress() -> None:
    """Qualify the legal ASB/spectral mismatch without scalar inversion."""
    model, provider = _build_cohort("asb_spectral_mismatch")
    eps = np.array([[0.02, 0.04, 0.0], [0.04, -0.005, 0.0], [0.0, 0.0, 0.01]])
    strain = _tensor(eps)
    damage = torch.full(COHORT_DIMS, 0.79, dtype=torch.float64)
    stress = torch.empty_like(strain)
    scratch = torch.empty_like(strain)
    token = provider.stress(strain, damage, stress, scratch)
    drive = torch.empty(COHORT_DIMS, dtype=torch.float64)
    provider.recover_drives(token, damage, {"asb": drive})

    eps_f = ti.Matrix.field(3, 3, ti.f64, shape=())
    expected_f = ti.field(ti.f64, shape=())
    eps_f[None] = eps

    @ti.kernel
    def evaluate():
        sigma_effective = model.StressModel.elastic.apply_C(eps_f[None])
        expected_f[None] = model.PF_ASB.psi_drive_instant(
            model.StressModel.elastic.K,
            model.StressModel.elastic.mu,
            to_voigt(sigma_effective),
            1.0,
        )

    evaluate()
    torch.testing.assert_close(drive, torch.full_like(drive, float(expected_f[None])))
    cohort = provider.capabilities()["cohorts"][0]
    assert cohort["source_law"] == "spectral"
    assert cohort["drives"] == ["asb"]
    assert cohort["drive_matches_mechanical_potential"] is False


def test_coupled_requires_two_fields_and_matches_source_split_finite_difference() -> None:
    model, provider = _build_cohort("coupled")
    eps = np.array([[0.025, 0.035, 0.0], [0.035, -0.004, 0.0], [0.0, 0.0, 0.008]])
    deps = np.array([[0.08, 0.03, 0.0], [0.03, -0.02, 0.0], [0.0, 0.0, 0.01]])
    strain = _tensor(eps)
    direction = _tensor(deps)
    d_asb = torch.full(COHORT_DIMS, 0.72, dtype=torch.float64)
    d_spall = torch.full(COHORT_DIMS, 0.31, dtype=torch.float64)
    damage = {"asb": d_asb, "spall": d_spall}
    stress = torch.empty_like(strain)
    scratch = torch.empty_like(strain)
    with pytest.raises(ValueError, match=r"explicit.*asb.*spall"):
        provider.stress(strain, d_asb, stress, scratch)

    token = provider.stress(strain, damage, stress, scratch)
    assert provider.capabilities()["energy_is_potential"] is True
    action = torch.empty_like(strain)
    provider.apply_jv(token, direction, damage, action, scratch)
    step = 1.0e-7
    plus = torch.empty_like(stress)
    minus = torch.empty_like(stress)
    provider.stress(_tensor(eps + step * deps), damage, plus, scratch)
    provider.stress(_tensor(eps - step * deps), damage, minus, scratch)
    torch.testing.assert_close(action, (plus - minus) / (2.0 * step), rtol=2.0e-7, atol=2.0e-8)

    coupling = PFDamageCoupling.from_constitutive(model)
    eps_f = ti.Matrix.field(3, 3, ti.f64, shape=())
    source_f = ti.Matrix.field(3, 3, ti.f64, shape=())
    asb_drive_f = ti.field(ti.f64, shape=())
    wrong_asb_drive_f = ti.field(ti.f64, shape=())
    spall_drive_f = ti.field(ti.f64, shape=())
    eps_f[None] = eps

    @ti.kernel
    def source_stress():
        intact = model.StressModel.elastic.apply_C(eps_f[None])
        sigma_degraded = coupling.degrade_stress(to_voigt(intact), 0.72, 0.31)
        ws, _ = coupling.degradation_pair(0.72, 0.31)
        source_f[None] = from_voigt(sigma_degraded)
        asb_drive_f[None] = model.PF_ASB.psi_drive_instant_effective(
            model.StressModel.elastic.K,
            model.StressModel.elastic.mu,
            sigma_degraded,
            1.0,
            ws,
        )
        wrong_asb_drive_f[None] = model.PF_ASB.psi_drive_instant(
            model.StressModel.elastic.K,
            model.StressModel.elastic.mu,
            sigma_degraded,
            1.0,
        )
        spall_drive_f[None] = model.PF_Spall.psi_drive_instant(
            model.StressModel.elastic.K,
            model.StressModel.elastic.mu,
            to_voigt(eps_f[None]),
            1.0,
        )

    source_stress()
    torch.testing.assert_close(stress[0, 0, 0], torch.from_numpy(source_f[None].to_numpy()))

    drives = {
        "asb": torch.empty(COHORT_DIMS, dtype=torch.float64),
        "spall": torch.empty(COHORT_DIMS, dtype=torch.float64),
    }
    final_token = provider.stress(strain, damage, stress, scratch)
    provider.recover_drives(final_token, damage, drives)
    torch.testing.assert_close(
        drives["asb"], torch.full_like(drives["asb"], float(asb_drive_f[None]))
    )
    torch.testing.assert_close(
        drives["spall"], torch.full_like(drives["spall"], float(spall_drive_f[None]))
    )
    assert float(wrong_asb_drive_f[None]) < 0.1 * float(asb_drive_f[None])


def test_pure_provider_refuses_fiber_modal_tow_instead_of_routing_it_as_modal_amor() -> None:
    """An all-pure-domain deck whose tow carries the fiber-modal law is refused, not served as modal Amor.

    The live SimData evaluates such a material through ``fiber_modal`` (second damage field), so the
    provider falling back to ``eval_spectral_pf`` would return a different stress, tangent and drive.
    """
    model, sim_data = _build_cohort_sim_data("modal_amor")
    # Control: the same all-pure modal-Amor domain builds without the law attached.
    assert PureMaterialResponseProvider.from_sim_data(sim_data) is not None

    model.fiber_modal = object()  # stands in for FiberModalAmorDamage; only its presence is read
    with pytest.raises(NotImplementedError, match="fiber-modal tow law"):
        PureMaterialResponseProvider.from_sim_data(sim_data)
