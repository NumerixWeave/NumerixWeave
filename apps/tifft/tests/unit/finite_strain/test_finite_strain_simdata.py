"""Finite-strain SimData: g(d)-degraded PK1 stress/tangent, P/F snapshot and output, plastic history fields.

The F/P path applies one scalar g(d) to the full PK1 and ∂P/∂F (kl last pair),
damage-free laws stay bit-identical under the damage field, ``<P>`` is the
voxel average of ``eval_pk1(F)``, and only J2FiniteStrain voxels allocate the
be/ep history that ``rollover_history`` advances.
"""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import taichi as ti
import torch

_DIMS = (4, 4, 4)
_DX = 0.25

# Non-symmetric F and δF so a transposed last-pair contraction would diverge.
_F_TEST = np.array([[1.05, 0.30, -0.02], [0.04, 0.98, 0.06], [-0.03, 0.07, 1.02]])
_DF_TEST = np.array([[0.011, -0.023, 0.005], [0.017, 0.009, -0.013], [-0.007, 0.015, 0.021]])

_K_STVK, _MU_STVK = 0.833, 0.386

# Two GooseFFT-style phases: soft matrix + stiff inclusion.
_PHASES = {0: {"K": 0.833, "G": 0.386}, 1: {"K": 8.33, "G": 3.86}}


def _stvk_P(F: np.ndarray, K: float, mu: float) -> np.ndarray:
    """Independent StVK oracle: P = F·(C4:E), E = ½(FᵀF − I)."""
    i = np.eye(3)
    I4s = 0.5 * (np.einsum("il,jk->ijkl", i, i) + np.einsum("ik,jl->ijkl", i, i))
    II = np.einsum("ij,kl->ijkl", i, i)
    C4 = K * II + 2.0 * mu * (I4s - II / 3.0)
    E = 0.5 * (F.T @ F - i)
    return F @ np.einsum("ijkl,kl->ij", C4, E)


# ---------------------------------------------------------------------------
# Construction helpers
# ---------------------------------------------------------------------------


def _manager_config(out_dir: Path, formulation: str, fields: list[str], fmt: str = "npz"):
    """Two-phase 4³ elastic config, damage off. Loading is inert (F is set directly)."""
    return {
        "version": "1.0",
        "name": f"finite_strain_simdata_{formulation}",
        "grid": {"dims": list(_DIMS), "spacing": _DX, "dim": 3, "periodic": True},
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": formulation,
                "analysis_type": "quasi_static",
            },
            "damage": {"enabled": False, "model": "none", "coupling": "staggered"},
        },
        "materials": [
            {
                "id": mat_id,
                "phase": "matrix" if mat_id == 0 else "inclusion",
                "type": "Elastic",
                "Elastic": dict(props),
            }
            for mat_id, props in _PHASES.items()
        ],
        "microstructure": {
            "type": "random_spheres",
            "params": {
                "nphases": 2,
                "volume_fraction": 0.25,
                "r_min": 1.0,
                "r_max": 1.0,
                "seed": 7,
            },
        },
        "loading": {
            "control": "strain",
            "components": [
                {"field": f, "value": 0.0}
                for f in ("eps_xx", "eps_yy", "eps_zz", "eps_xy", "eps_yz", "eps_zx")
            ],
        },
        "solver": {
            "time": {"total": 1.0, "n_steps": 1, "dt": 1.0},
            "fft": {"backend": "pytorch", "scheme": "standard", "laplacian_scheme": "standard"},
            "mechanical": {
                "type": "newton_krylov",
                "linear_solver": "cg",
                "preconditioner": "none",
                "rtol": 1.0e-6,
                "atol": 1.0e-7,
                "maxiter": 50,
            },
        },
        "output": {"directory": str(out_dir), "frequency": 1, "format": fmt, "fields": fields},
        "optimization": {"ti_type": "f64"},
        "debug": {"print_solver_diagnostics": False},
    }


def _build_manager(out_dir: Path, formulation: str = "finite_strain", fmt: str = "npz"):
    """A UnifiedSimManager (constructed, not run) with the live bridge."""
    from tifft.Sim_managers.config.schema import SimConfig
    from tifft.Sim_managers.unified_manager import UnifiedSimManager

    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    ti.set_logging_level("critical")
    fields = ["P", "F"] if formulation == "finite_strain" else ["stress", "strain"]
    cfg: dict[str, Any] = _manager_config(out_dir, formulation, fields, fmt=fmt)
    return UnifiedSimManager(config=SimConfig(**cfg))


def _build_simdata(materials_cfg, phases: np.ndarray, *, live_materials: bool = True):
    """SimData on a finite-strain GOps built directly from a domain manager."""
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    ti.set_logging_level("critical")

    from tifft.domains.material_domain_manager import MaterialDomainManager
    from tifft.Sim_managers.config.schema import FFTSolverConfig
    from tifft.Sim_managers.factories.grid_factory import GridMetadata
    from tifft.Sim_managers.factories.material_factory import MaterialFactory
    from tifft.Sim_managers.factories.operator_factory import OperatorFactory
    from tifft.SimManager.SimData import SimData

    dm = MaterialDomainManager(phases=phases, materials=materials_cfg, ti_type=ti.f64)
    dm.build_domains()
    dm.build_pff_dof_map()
    dm.build_plastic_dof_map()

    gops = OperatorFactory.build(
        cfg=FFTSolverConfig(backend="pytorch", scheme="standard", laplacian_scheme="standard"),
        grid=GridMetadata(dims=list(_DIMS), spacing=[_DX] * 3, periodic=True),
        nphases=len(materials_cfg),
        default_fp=ti.f64,
        formulation="finite_strain",
    )
    if live_materials:
        materials = MaterialFactory.create(materials_cfg, formulation="finite_strain")
    else:
        # SimData reads materials only for T_ref, which is None-safe.
        materials = {m.id: None for m in materials_cfg}
    sd = SimData(
        steps=1,
        dx=_DX,
        ndim=3,
        dims=_DIMS,
        Solver="Basic",
        domain_manager=dm,
        materials=materials,
        GOps=gops,
        default_fp=ti.f64,
    )
    return sd, materials, dm


def _spall_material_cfg():
    from tifft.Sim_managers.config.schema import (
        BulkShearElasticParams,
        MaterialConfig,
        PFModelParams,
        PFParams,
    )

    return MaterialConfig(
        id=0,
        phase="matrix",
        type="Elastic",
        Elastic=BulkShearElasticParams(K=_K_STVK, G=_MU_STVK),
        PF_model=PFModelParams(
            pf_type="spall", params=PFParams(Gc=1.0, ell=0.5, xi=1.0, a1=1.0, a2=0.0)
        ),
    )


def _build_finite_strain_spall_simdata():
    """Finite-strain SimData whose StVK carries PFF dofs but no degradation (g ≡ 1)."""
    sd, materials, dm = _build_simdata([_spall_material_cfg()], np.zeros(_DIMS, dtype=np.int32))
    assert dm.pff_dof_map.ndof == int(np.prod(_DIMS))
    assert sd.finite_strain is True
    return sd, materials[0], dm


def _small_strain_spall_degradation():
    """The small-strain spall material and its ``PF_Spall.degradation`` @ti.func."""
    from tifft.Sim_managers.factories.material_factory import MaterialFactory

    cm_ss = MaterialFactory.create([_spall_material_cfg()])[0]
    assert getattr(cm_ss, "has_spall", False)
    return cm_ss, cm_ss.PF_Spall.degradation


def _set_strain(sd, F: np.ndarray) -> None:
    sd.strain.from_numpy(np.broadcast_to(np.asarray(F, float), (*_DIMS, 3, 3)).copy())


def _set_damage_uniform(sd, val: float) -> None:
    sd.damage.from_numpy(np.full(sd.damage.shape, float(val), dtype=np.float64))


def _x_increment(sd, dF: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.broadcast_to(np.asarray(dF, float), (*_DIMS, 3, 3)).copy()).to(
        sd.res1.device
    )


def _stvk_dPdF(F: np.ndarray) -> np.ndarray:
    from ticonstit.HyperElastic import StVenantKirchhoff

    return StVenantKirchhoff(K=_K_STVK, mu=_MU_STVK).dP_dF(F)


def _finite_stress(sd, dm, degr) -> np.ndarray:
    sd.res1.zero_()
    sd.res2.zero_()
    for domain in dm.domains:
        sd._calc_stress_domain_finite(
            domain.voxel_indices, sd.materials[domain.mat_id], degr, sd.res1, sd.res2
        )
    ti.sync()
    return sd.res1.detach().cpu().numpy().copy()


def _scalar_projection(got: np.ndarray, ref: np.ndarray) -> float:
    return float(np.vdot(got, ref) / np.vdot(ref, ref))


# ---------------------------------------------------------------------------
# Degradation of the finite-strain stress / tangent
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("bit_identity_env")
def test_damage_free_finite_strain_is_bit_identical_under_damage():
    sd, cm, _dm = _build_finite_strain_spall_simdata()
    # ``==`` not ``is``: a bound @ti.func is a fresh wrapper per attribute access.
    assert sd._select_degradation_func(cm) == sd._identity_degradation

    _set_strain(sd, _F_TEST)
    x = _x_increment(sd, _DF_TEST)

    def _run(apply_tangent: bool) -> np.ndarray:
        sd.res1.zero_()
        sd.res2.zero_()
        if apply_tangent:
            sd.Apply_C_deps(x, sd.res1, sd.res2)
        else:
            sd.Calc_Stress(sd.res1, sd.res2)
        ti.sync()
        return sd.res1.detach().cpu().numpy().copy()

    _set_damage_uniform(sd, 0.0)
    P_d0, T_d0 = _run(False), _run(True)
    _set_damage_uniform(sd, 1.0)
    P_d1, T_d1 = _run(False), _run(True)

    np.testing.assert_array_equal(P_d1, P_d0)
    np.testing.assert_array_equal(T_d1, T_d0)
    np.testing.assert_array_equal(sd.res2.detach().cpu().numpy(), 0.0)

    P_ref = np.broadcast_to(_stvk_P(_F_TEST, _K_STVK, _MU_STVK), (*_DIMS, 3, 3))
    T_ref = np.broadcast_to(np.einsum("ijkl,kl->ij", _stvk_dPdF(_F_TEST), _DF_TEST), (*_DIMS, 3, 3))
    np.testing.assert_allclose(P_d0, P_ref, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(T_d0, T_ref, rtol=1e-12, atol=1e-14)


def test_finite_strain_stress_is_g_of_d_times_pk1():
    sd, _cm, dm = _build_finite_strain_spall_simdata()
    _cm_ss, degr = _small_strain_spall_degradation()
    _set_strain(sd, _F_TEST)
    P_undeg = _stvk_P(_F_TEST, _K_STVK, _MU_STVK)

    for d in (0.0, 0.25, 0.6, 1.0):
        _set_damage_uniform(sd, d)
        P_got = _finite_stress(sd, dm, degr)
        g = _scalar_projection(P_got[0, 0, 0], P_undeg)
        err = np.linalg.norm(P_got - np.broadcast_to(g * P_undeg, P_got.shape)) / np.linalg.norm(
            P_undeg
        )
        assert err < 1e-12, f"d={d}: stress is not a scalar multiple of P (rel err {err:e})"
        if d == 0.0:
            assert g == pytest.approx(1.0, abs=1e-12)
        else:
            assert 0.0 < g < 1.0


def test_finite_strain_tangent_is_g_of_d_times_dpdf_on_kl():
    sd, _cm, dm = _build_finite_strain_spall_simdata()
    _cm_ss, degr = _small_strain_spall_degradation()
    _set_strain(sd, _F_TEST)
    A = _stvk_dPdF(_F_TEST)
    T_kl = np.einsum("ijkl,kl->ij", A, _DF_TEST)
    T_lk = np.einsum("ijkl,lk->ij", A, _DF_TEST)
    assert not np.allclose(T_kl, T_lk, rtol=1e-6, atol=1e-9)
    x = _x_increment(sd, _DF_TEST)

    for d in (0.0, 0.4, 0.85, 1.0):
        _set_damage_uniform(sd, d)
        sd.res1.zero_()
        sd.res2.zero_()
        for domain in dm.domains:
            sd._apply_C_deps_domain_finite(
                domain.voxel_indices, sd.materials[domain.mat_id], degr, x, sd.res1, sd.res2
            )
        ti.sync()
        T_got = sd.res1.detach().cpu().numpy().copy()

        g = _scalar_projection(T_got[0, 0, 0], T_kl)
        err = np.linalg.norm(T_got - np.broadcast_to(g * T_kl, T_got.shape)) / np.linalg.norm(T_kl)
        assert err < 1e-12, f"d={d}: tangent is not g(d)·(∂P/∂F:δF) on kl (rel err {err:e})"
        # Normalised by the degraded output so the kl/lk gap is g-independent.
        err_lk = np.linalg.norm(T_got - np.broadcast_to(g * T_lk, T_got.shape)) / np.linalg.norm(
            T_got
        )
        assert err_lk > 1e-6, f"d={d}: tangent matched the transposed last pair"
        if d == 0.0:
            assert g == pytest.approx(1.0, abs=1e-12)
        else:
            assert 0.0 < g < 1.0


def test_small_and_finite_strain_share_the_degradation_selector_and_factor():
    sd, cm_fs, dm = _build_finite_strain_spall_simdata()
    cm_ss, degr = _small_strain_spall_degradation()
    assert sd._select_degradation_func(cm_fs) == sd._identity_degradation
    assert sd._select_degradation_func(cm_ss) == cm_ss.PF_Spall.degradation

    _set_strain(sd, _F_TEST)
    _set_damage_uniform(sd, 0.5)
    P_undeg = _stvk_P(_F_TEST, _K_STVK, _MU_STVK)
    g_fs = _scalar_projection(_finite_stress(sd, dm, degr)[0, 0, 0], P_undeg)

    eps = 0.5 * (_F_TEST + _F_TEST.T) - np.eye(3)
    lame = _K_STVK - 2.0 / 3.0 * _MU_STVK
    sigma_undeg = lame * np.trace(eps) * np.eye(3) + 2.0 * _MU_STVK * eps
    _set_strain(sd, eps)
    sd.res1.zero_()
    sd.res2.zero_()
    for domain in dm.domains:
        sd._calc_stress_domain_elastic(
            domain.voxel_indices, cm_ss.StressModel.elastic, degr, sd.res1, sd.res2
        )
    ti.sync()
    g_ss = _scalar_projection(sd.res1.detach().cpu().numpy()[0, 0, 0], sigma_undeg)

    assert g_fs == pytest.approx(g_ss, abs=1e-12)
    assert 0.0 < g_fs < 1.0


# ---------------------------------------------------------------------------
# P / F snapshot and output
# ---------------------------------------------------------------------------


def test_homogenized_p_is_the_voxel_average_of_per_phase_pk1(tmp_path: Path):
    mgr = _build_manager(tmp_path)
    bridge = mgr._bridge
    assert bridge is not None and bridge._formulation == "finite_strain"
    phase_ids = bridge.domain_manager.mat_id_ti.to_numpy()
    assert set(np.unique(phase_ids).tolist()) == {0, 1}

    F = np.eye(3)
    F[0, 1] = 0.3
    bridge.set_deformation_gradient(F)
    bridge.snapshot_P_all_domains()

    np.testing.assert_allclose(bridge.homogenize_F(), F, atol=1e-12, rtol=0.0)
    P_expected = sum(
        (phase_ids == mat_id).mean() * _stvk_P(F, props["K"], props["G"])
        for mat_id, props in _PHASES.items()
    )
    P_hom = bridge.homogenize_P()
    np.testing.assert_allclose(P_hom, P_expected, atol=1e-10, rtol=1e-10)
    assert abs(P_hom[0, 1] - P_hom[1, 0]) > 1e-6, "PK1 of a shear F is not symmetric"


def test_per_voxel_f_snapshots_per_voxel_p_and_rejects_bad_shape(tmp_path: Path):
    mgr = _build_manager(tmp_path)
    bridge = mgr._bridge
    phase_ids = bridge.domain_manager.mat_id_ti.to_numpy()

    F_pv = np.tile(np.eye(3), (*_DIMS, 1, 1))
    for ix in range(_DIMS[0]):
        F_pv[ix, :, :, 0, 1] = 0.1 * (ix + 1)
    bridge.set_deformation_gradient(F_pv)
    bridge.snapshot_P_all_domains()

    P_pv = bridge.piola_stress.to_numpy()
    for idx in np.ndindex(*_DIMS):
        props = _PHASES[int(phase_ids[idx])]
        np.testing.assert_allclose(
            P_pv[idx], _stvk_P(F_pv[idx], props["K"], props["G"]), atol=1e-10, rtol=1e-10
        )

    with pytest.raises(ValueError, match="must have shape"):
        bridge.set_deformation_gradient(np.zeros(4))


def test_npz_and_vti_round_trip_p_and_f(tmp_path: Path):
    F = np.eye(3)
    F[0, 1] = 1.0
    F[2, 0] = 0.2

    mgr = _build_manager(tmp_path / "npz_out", fmt="npz")
    bridge = mgr._bridge
    bridge.set_deformation_gradient(F)
    bridge.snapshot_P_all_domains()
    snap = bridge.field_provider(0)
    assert set(snap.keys()) == {"P", "F"}
    F_ref, P_ref = snap["F"].to_numpy(), snap["P"].to_numpy()
    assert F_ref.shape == P_ref.shape == (*_DIMS, 3, 3)

    loaded = np.load(mgr.output_manager.dump(0, snap, grid=mgr.grid, time=0.0))
    np.testing.assert_allclose(loaded["F"], F_ref, atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(loaded["P"], P_ref, atol=1e-12, rtol=0.0)

    vtk = pytest.importorskip("vtk")
    from vtk.util import numpy_support as vtk_np

    vti_dir = tmp_path / "vti_out"
    mgr2 = _build_manager(vti_dir, fmt="vti")
    bridge2 = mgr2._bridge
    bridge2.set_deformation_gradient(F)
    bridge2.snapshot_P_all_domains()
    snap2 = bridge2.field_provider(0)
    refs = {"P": snap2["P"].to_numpy(), "F": snap2["F"].to_numpy()}
    mgr2.output_manager.dump(0, snap2, grid=mgr2.grid, time=0.0)
    mgr2.output_manager.finalize()

    vti_files = sorted(vti_dir.glob("*.vti"))
    assert len(vti_files) == 1
    reader = vtk.vtkXMLImageDataReader()
    reader.SetFileName(str(vti_files[0]))
    reader.Update()
    cell_data = reader.GetOutput().GetCellData()
    nvox = int(np.prod(_DIMS))
    for name, ref in refs.items():
        arr = cell_data.GetArray(name)
        assert arr is not None, f"missing {name} in .vti"
        # Non-symmetric 3×3 → 9 components (not the 6-component symmetric σ).
        assert (arr.GetNumberOfTuples(), arr.GetNumberOfComponents()) == (nvox, 9)
        flat = vtk_np.vtk_to_numpy(arr)
        recon = np.empty((*_DIMS, 3, 3))
        for c in range(9):
            i, j = divmod(c, 3)
            recon[..., i, j] = flat[:, c].reshape(_DIMS, order="F")
        np.testing.assert_allclose(recon, ref, atol=1e-12, rtol=0.0)


def test_small_strain_bridge_has_no_p_f_or_history_fields(tmp_path: Path):
    mgr = _build_manager(tmp_path, formulation="small_strain")
    bridge = mgr._bridge
    assert bridge._formulation == "small_strain"
    assert bridge._F is None and bridge._P is None
    assert bridge._sim_data.has_plastic_finite_strain is False
    for name in ("be_t", "ep_t", "be_new", "ep_new"):
        assert getattr(bridge._sim_data, name) is None

    bridge._output_field_names = ["P"]
    with pytest.raises(KeyError, match="P"):
        bridge.field_provider(0)
    with pytest.raises(RuntimeError, match="finite_strain"):
        bridge.snapshot_P_all_domains()
    with pytest.raises(RuntimeError, match="finite_strain"):
        bridge.homogenize_P()
    with pytest.raises(RuntimeError, match="finite_strain"):
        bridge.set_deformation_gradient(np.eye(3))


# ---------------------------------------------------------------------------
# Plastic history state (be 3×3, ep scalar)
# ---------------------------------------------------------------------------


def _build_plastic_simdata():
    """Half Elastic (x<2), half J2FiniteStrain (x≥2) voxels; materials stubbed."""
    from tifft.Sim_managers.config.schema import MaterialConfig

    mats = [
        MaterialConfig(id=0, phase="matrix", type="Elastic", Elastic={"K": 0.833, "G": 0.386}),
        MaterialConfig(
            id=1,
            phase="inclusion",
            type="J2FiniteStrain",
            Plastic={"K": 0.833, "mu": 0.386, "H": 0.004, "tauy0": 0.003},
        ),
    ]
    phases = np.zeros(_DIMS, dtype=np.int32)
    phases[2:, :, :] = 1
    sd, _materials, dm = _build_simdata(mats, phases, live_materials=False)
    assert dm.plastic_dof_map.ndof == 32
    return sd


def test_plastic_history_fields_allocated_and_initialised():
    sd = _build_plastic_simdata()
    assert sd.has_plastic_finite_strain is True
    np.testing.assert_allclose(
        sd.be_t.to_numpy(), np.broadcast_to(np.eye(3), (*_DIMS, 3, 3)), atol=1e-14, rtol=0.0
    )
    assert sd.be_new.to_numpy().shape == (*_DIMS, 3, 3)
    np.testing.assert_allclose(sd.be_new.to_numpy(), 0.0, atol=1e-14)
    for name in ("ep_t", "ep_new"):
        ep = getattr(sd, name).to_numpy()
        assert ep.shape == _DIMS
        np.testing.assert_allclose(ep, 0.0, atol=1e-14)


def test_finite_strain_elastic_allocates_no_plastic_history(tmp_path: Path):
    sd = _build_manager(tmp_path)._bridge._sim_data
    assert sd.has_plastic_finite_strain is False
    for name in ("be_t", "ep_t", "be_new", "ep_new"):
        assert getattr(sd, name) is None


def test_rollover_history_advances_be_ep_and_f_over_two_increments():
    sd = _build_plastic_simdata()
    for F, be, ep in (
        (
            np.array([[1.05, 0.02, 0.0], [0.01, 0.97, 0.0], [0.0, 0.0, 1.0]]),
            np.array([[1.30, 0.05, 0.0], [0.05, 0.80, 0.0], [0.0, 0.0, 1.10]]),
            0.011,
        ),
        (
            np.array([[1.09, 0.03, 0.0], [0.02, 0.94, 0.0], [0.0, 0.0, 1.0]]),
            np.array([[1.55, 0.07, 0.0], [0.07, 0.70, 0.0], [0.0, 0.0, 1.20]]),
            0.024,
        ),
    ):
        _set_strain(sd, F)
        sd.be_new.from_numpy(np.broadcast_to(be, (*_DIMS, 3, 3)).copy())
        sd.ep_new.from_numpy(np.full(_DIMS, ep, dtype=np.float64))
        sd.rollover_history()
        ti.sync()
        # Each rollover fully overwrites the previous start-of-increment state.
        np.testing.assert_allclose(
            sd.be_t.to_numpy(), np.broadcast_to(be, (*_DIMS, 3, 3)), atol=1e-14
        )
        np.testing.assert_allclose(sd.ep_t.to_numpy(), ep, atol=1e-14)
        np.testing.assert_allclose(
            sd.F_t.to_numpy(), np.broadcast_to(F, (*_DIMS, 3, 3)), atol=1e-14
        )
