"""Composite-linear ``Calc_Stress`` / ``Apply_C_deps`` / snapshot dispatch on live lattices.

Every pair and fallback voxel returns ``C_eff_p2[k] @ voigt(sym(eps))`` from its
own compact slot (reversed or transposed storage is detectable), standard voxels
stay Hooke, and the dispatch is keyed on ``constitutive_kind``, never on the id.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import combo_fixtures
import numpy as np
import pytest
import taichi as ti
import torch
from combo_builders import (
    ATOL,
    RTOL,
    combo_output_bridge,
)
from combo_builders import (
    build_combo as _build_combo,
)
from combo_builders import (
    domain as _domain,
)
from combo_builders import (
    elastic_config as _elastic,
)
from combo_builders import (
    four_elastic as _four_elastic,
)
from combo_builders import (
    voigt6 as _voigt6,
)

from tifft.domains import PHYS_PFF, MaterialDomainManager
from tifft.domains.composite_boxel_fields import (
    attach_composite_compact_fields,
    descriptors_from_models,
    pad_material_configs_for_composite,
    physical_c4s_from_models,
    unravel_flat_indices,
)
from tifft.domains.material_domain_manager import CompositePairDomainData
from tifft.Operators.GOps import GOps
from tifft.Sim_managers.config.schema import MechanicalSolverConfig
from tifft.Sim_managers.factories.grid_factory import GridMetadata
from tifft.Sim_managers.factories.material_factory import (
    MaterialFactory,
    generate_composite_boxel_runtime_configs,
)
from tifft.Sim_managers.factories.solver_factory import SolverFactory
from tifft.Sim_managers.wiring.sim_data_bridge import SimDataBridge
from tifft.SimManager.SimData import SimData
from tiprpo.pre.microstructure.composite_boxel_bundle import (
    MULTIPHASE_RUNTIME,
    PAIR_RUNTIME,
)
from tisolvers.utils.layout import Layout


def _simdata_from_combo(name: str) -> tuple[SimData, object, dict]:
    manager, bundle, models = _build_combo(name)
    manager.build_pff_dof_map()
    manager.build_plastic_dof_map()
    dims = tuple(int(s) for s in manager._shape)
    gops = GOps(dims, len(manager._materials), 1.0, freq="Standard", ndim=3, default_fp=ti.f64)
    sd = SimData(
        steps=1,
        dx=1.0,
        ndim=3,
        dims=dims,
        Solver="Basic",
        domain_manager=manager,
        materials=models,
        GOps=gops,
        output_folder="/tmp/tifft_test_composite_linear",
        sim_name="composite_linear",
        delete_files=True,
        default_fp=ti.f64,
    )
    return sd, bundle, models


def _fill_strain(sd: SimData, eps: np.ndarray) -> None:
    sd.strain.from_numpy(np.ascontiguousarray(eps, dtype=np.float64))


def _torch_like_res(sd: SimData) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero res1; prefill res2 with ones so omitted ``res2[I]=0`` fails."""
    res1 = torch.zeros_like(sd.res1)
    res2 = torch.ones_like(sd.res2)
    return res1, res2


def _tilted_multi_voxel_simdata() -> tuple[SimData, object]:
    """Eight pair voxels, unique ``c_plus``, interface normal ``(1,1,0)/√2``."""
    shape = (2, 2, 2)
    phases = np.full(shape, 4, dtype=np.int32)
    c_plus = np.array([0.30, 0.11, 0.22, 0.37, 0.44, 0.58, 0.67, 0.81], dtype=np.float64).reshape(
        shape
    )
    normal = np.array([1.0, 1.0, 0.0], dtype=np.float64)
    normal /= np.linalg.norm(normal)
    normals = np.broadcast_to(normal, (*shape, 3)).copy()
    physical = _four_elastic()
    models = MaterialFactory.create(
        physical, composite_materials=generate_composite_boxel_runtime_configs()
    )
    padded = pad_material_configs_for_composite(physical, phases)
    manager = MaterialDomainManager(phases=phases, materials=padded, ti_type=ti.f64)
    manager.build_domains()
    pairs, mixture = descriptors_from_models(models)
    attach_composite_compact_fields(
        manager,
        SimpleNamespace(c_plus=c_plus, normal_xyz=normals),
        physical_c4s_from_models(models),
        pairs,
        ti.f64,
        mixture_descriptor=mixture,
    )
    manager.build_pff_dof_map()
    manager.build_plastic_dof_map()
    gops = GOps(shape, len(manager._materials), 1.0, freq="Standard", ndim=3, default_fp=ti.f64)
    sd = SimData(
        steps=1,
        dx=1.0,
        ndim=3,
        dims=shape,
        Solver="Basic",
        domain_manager=manager,
        materials=models,
        GOps=gops,
        output_folder="/tmp/tifft_test_composite_linear",
        sim_name="composite_linear_tilted",
        delete_files=True,
        default_fp=ti.f64,
    )
    return sd, manager


def _upload_rank3(values: np.ndarray) -> ti.Field:
    field = ti.field(ti.f64)
    builder = ti.FieldsBuilder()
    builder.dense(ti.ijk, tuple(int(s) for s in values.shape)).place(field)
    builder.finalize()
    field.from_numpy(np.ascontiguousarray(values, dtype=np.float64))
    return field


def _upload_scalar(values: np.ndarray) -> ti.Field:
    field = ti.field(ti.f64)
    builder = ti.FieldsBuilder()
    builder.dense(ti.i, int(values.shape[0])).place(field)
    builder.finalize()
    field.from_numpy(np.ascontiguousarray(values, dtype=np.float64))
    return field


def _upload_rank2(values: np.ndarray) -> ti.Field:
    field = ti.field(ti.f64)
    builder = ti.FieldsBuilder()
    builder.dense(ti.ij, tuple(int(s) for s in values.shape)).place(field)
    builder.finalize()
    field.from_numpy(np.ascontiguousarray(values, dtype=np.float64))
    return field


def _sheared_varying_strain(dims: tuple[int, int, int], seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    eps = rng.standard_normal((*dims, 3, 3))
    eps[..., 0, 1] += 1.0e-2
    eps[..., 1, 0] += 1.0e-2
    return eps


def _analytic_hooke(eps: np.ndarray, model) -> np.ndarray:
    elastic = model.StressModel.elastic
    lame = float(elastic.Lame)
    mu = float(elastic.mu)
    eps_sym = 0.5 * (eps + eps.T)
    return lame * np.trace(eps_sym) * np.eye(3) + 2.0 * mu * eps_sym


def test_reserved_ids_without_kind_stay_standard() -> None:
    combo_fixtures.requires("reserved_id_as_standard", "kind_not_id")
    phases = np.zeros((4, 4, 4), dtype=np.int32)
    phases.reshape(-1)[::5] = 4
    cfgs = [_elastic(i, 10.0 + i, 0.25) for i in range(5)]
    manager = MaterialDomainManager(phases=phases, materials=cfgs)
    manager.build_domains()
    manager.build_pff_dof_map()
    manager.build_plastic_dof_map()
    present = {d.mat_id: d for d in manager.domains}
    assert 4 in present
    assert present[4].constitutive_kind == "standard"
    assert present[4].composite_data is None
    models = MaterialFactory.create(cfgs)
    gops = GOps((4, 4, 4), 5, 1.0, freq="Standard", ndim=3, default_fp=ti.f64)
    sd = SimData(
        steps=1,
        dx=1.0,
        ndim=3,
        dims=(4, 4, 4),
        Solver="Basic",
        domain_manager=manager,
        materials=models,
        GOps=gops,
        output_folder="/tmp/tifft_test_composite_linear",
        sim_name="composite_linear_reserved_ids",
        delete_files=True,
        default_fp=ti.f64,
    )
    used_compact = []
    orig = SimData._composite_linear_c_eff

    def wrap(self, domain):
        c_eff = orig(self, domain)
        used_compact.append(c_eff is not None)
        return c_eff

    SimData._composite_linear_c_eff = wrap
    try:
        eps = np.zeros((4, 4, 4, 3, 3), dtype=np.float64)
        eps[..., 1, 1] = 2.0e-3
        _fill_strain(sd, eps)
        res1, res2 = _torch_like_res(sd)
        sd.Calc_Stress(res1, res2)
    finally:
        SimData._composite_linear_c_eff = orig
    assert used_compact
    assert not any(used_compact)
    sig = res1.cpu().numpy()
    assert np.all(np.isfinite(sig))
    ref4 = _analytic_hooke(eps[0, 0, 0], models[4])
    idx = present[4].voxel_indices.to_numpy()
    i, j, k = unravel_flat_indices(idx, (4, 4, 4))
    loc = (int(i[0]), int(j[0]), int(k[0]))
    np.testing.assert_allclose(sig[loc], ref4, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("fixture_name", ["four_phase_slabs", "multiphase_junction"])
def test_apply_c_deps_matches_calc_stress_every_kind(fixture_name: str) -> None:
    if fixture_name == "four_phase_slabs":
        combo_fixtures.requires("four_phase_slabs", "all_six_pairs")
    else:
        combo_fixtures.requires("multiphase_junction", "voigt_fallback")
    sd, _bundle, models = _simdata_from_combo(fixture_name)
    dims = tuple(int(s) for s in sd.dims)
    rng = np.random.default_rng(20260818)
    eps = rng.standard_normal((*dims, 3, 3))
    _fill_strain(sd, eps)
    res_stress, res2_s = _torch_like_res(sd)
    sd.Calc_Stress(res_stress, res2_s)
    x = torch.as_tensor(eps, dtype=sd.res1.dtype, device=sd.res1.device)
    res_tang, res2_t = _torch_like_res(sd)
    sd.Apply_C_deps(x, res_tang, res2_t)
    stress = res_stress.cpu().numpy()
    tang = res_tang.cpu().numpy()
    np.testing.assert_allclose(stress, tang, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(res2_s.cpu().numpy(), 0.0, atol=ATOL)
    np.testing.assert_allclose(res2_t.cpu().numpy(), 0.0, atol=ATOL)

    kinds_seen: set[str] = set()
    for domain in sd.domain_manager.domains:
        kinds_seen.add(domain.constitutive_kind)
        idx = domain.voxel_indices.to_numpy()
        i, j, k = unravel_flat_indices(idx, dims)
        for slot in range(domain.n_voxels):
            loc = (int(i[slot]), int(j[slot]), int(k[slot]))
            sig = stress[loc]
            np.testing.assert_allclose(sig, sig.T, rtol=RTOL, atol=ATOL)
            if domain.constitutive_kind == "standard":
                ref = _analytic_hooke(eps[loc], models[domain.mat_id])
                np.testing.assert_allclose(sig, ref, rtol=RTOL, atol=ATOL)
            else:
                stored = domain.composite_data.C_eff_p2.to_numpy()[slot]
                eps6 = _voigt6(0.5 * (eps[loc] + eps[loc].T))
                np.testing.assert_allclose(_voigt6(sig), stored @ eps6, rtol=RTOL, atol=ATOL)
    assert "standard" in kinds_seen
    assert "composite_pair" in kinds_seen
    if fixture_name == "multiphase_junction":
        assert "composite_multiphase" in kinds_seen
        _domain(sd.domain_manager, MULTIPHASE_RUNTIME)
    else:
        for runtime_id in PAIR_RUNTIME.values():
            _domain(sd.domain_manager, runtime_id)


@pytest.mark.parametrize("fixture_name", ["four_phase_slabs", "multiphase_junction"])
def test_snapshot_stress_uses_c_eff_not_zero_k_mu(fixture_name: str) -> None:
    """sd.stress after mech_step must be C_eff:ε, not the K=μ=0 Hooke zero."""
    if fixture_name == "four_phase_slabs":
        combo_fixtures.requires("four_phase_slabs", "all_six_pairs")
    else:
        combo_fixtures.requires("multiphase_junction", "voigt_fallback")
    bridge = combo_output_bridge(fixture_name, rtol=1e-8)
    K = bridge.domain_manager.K_by_mat.to_numpy()
    mu = bridge.domain_manager.mu_by_mat.to_numpy()
    for domain in bridge.domain_manager.domains:
        if domain.constitutive_kind == "standard":
            continue
        assert float(K[domain.mat_id]) == 0.0
        assert float(mu[domain.mat_id]) == 0.0
        assert not (domain.phys_flags & PHYS_PFF)

    applied = np.zeros((3, 3), dtype=np.float64)
    applied[0, 0] = 1.0e-3
    result = bridge.mech_step(0, applied, 1.0)
    assert result["converged"] is True, result

    sd = bridge.sim_data
    stress = sd.stress.to_numpy()
    strain = sd.strain.to_numpy()
    models = sd.materials
    dims = tuple(int(s) for s in sd.dims)
    composite_seen = 0
    for domain in bridge.domain_manager.domains:
        idx = domain.voxel_indices.to_numpy()
        i, j, k = unravel_flat_indices(idx, dims)
        for slot in range(domain.n_voxels):
            loc = (int(i[slot]), int(j[slot]), int(k[slot]))
            sig = stress[loc]
            np.testing.assert_allclose(sig, sig.T, rtol=RTOL, atol=ATOL)
            if domain.constitutive_kind == "standard":
                ref = _analytic_hooke(strain[loc], models[domain.mat_id])
                np.testing.assert_allclose(sig, ref, rtol=RTOL, atol=ATOL)
            else:
                composite_seen += 1
                stored = domain.composite_data.C_eff_p2.to_numpy()[slot]
                eps6 = _voigt6(0.5 * (strain[loc] + strain[loc].T))
                ref6 = stored @ eps6
                np.testing.assert_allclose(_voigt6(sig), ref6, rtol=RTOL, atol=ATOL)
                assert np.linalg.norm(ref6) > 0.0
                assert np.linalg.norm(sig) > 0.0
    assert composite_seen > 0


def test_multi_voxel_tilted_pair_detects_transpose_and_reversed_k() -> None:
    """Unique per-slot C_eff with a tilted normal: reversed ``k`` and a transposed C both show.

    ``res2`` is prefilled with ones so a dropped ``res2`` zeroing shows too.
    """
    sd, manager = _tilted_multi_voxel_simdata()
    domain = _domain(manager, 4)
    assert domain.n_voxels > 1
    assert domain.constitutive_kind == "composite_pair"
    stored = domain.composite_data.C_eff_p2.to_numpy()
    assert stored.shape[0] == domain.n_voxels
    assert not np.allclose(stored[0], stored[-1], rtol=RTOL, atol=ATOL)
    assert not np.allclose(stored[0], stored[0].T, rtol=RTOL, atol=ATOL)
    n_hat = domain.composite_data.normal_xyz.to_numpy()
    assert abs(float(n_hat[0, 0]) - float(n_hat[0, 1])) < 1e-12
    assert abs(float(n_hat[0, 2])) < 1e-12

    dims = tuple(int(s) for s in sd.dims)
    eps = _sheared_varying_strain(dims)
    _fill_strain(sd, eps)
    res1, res2 = _torch_like_res(sd)
    assert float(res2[0, 0, 0, 0, 0]) == 1.0
    sd.Calc_Stress(res1, res2)
    x = torch.as_tensor(eps, dtype=sd.res1.dtype, device=sd.res1.device)
    res1_t, res2_t = _torch_like_res(sd)
    sd.Apply_C_deps(x, res1_t, res2_t)

    stress = res1.cpu().numpy()
    tang = res1_t.cpu().numpy()
    np.testing.assert_allclose(stress, tang, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(res2.cpu().numpy(), 0.0, atol=ATOL)
    np.testing.assert_allclose(res2_t.cpu().numpy(), 0.0, atol=ATOL)

    idx = domain.voxel_indices.to_numpy()
    i, j, k = unravel_flat_indices(idx, dims)
    n = domain.n_voxels
    rev_mismatch = 0
    tr_mismatch = 0
    for slot in range(n):
        loc = (int(i[slot]), int(j[slot]), int(k[slot]))
        eps6 = _voigt6(0.5 * (eps[loc] + eps[loc].T))
        got = _voigt6(stress[loc])
        np.testing.assert_allclose(got, stored[slot] @ eps6, rtol=RTOL, atol=ATOL)
        if not np.allclose(got, stored[n - 1 - slot] @ eps6, rtol=RTOL, atol=ATOL):
            rev_mismatch += 1
        if not np.allclose(got, stored[slot].T @ eps6, rtol=RTOL, atol=ATOL):
            tr_mismatch += 1
    assert rev_mismatch == n, "reversed compact k must be detectable"
    assert tr_mismatch == n, "transposed Pattern-2 C must be detectable"


def test_snapshot_id_4_standard_stays_hooke_beside_composite_pair() -> None:
    """Runtime id 4 can be ordinary elastic; kind, not ``mat_id >= 4``, selects.

    A snapshot branch rewritten as ``if domain.mat_id >= 4`` either raises
    (no compact data on the standard id-4 domain) or writes C_eff there
    instead of Hooke.
    """
    combo_fixtures.requires("reserved_id_as_standard", "kind_not_id")
    dims = (2, 2, 2)
    phases = np.zeros(dims, dtype=np.int32)
    flat = phases.reshape(-1)
    flat[0::2] = 4
    flat[1::2] = 5
    cfgs = [_elastic(i, 10.0 + float(i), 0.25) for i in range(6)]
    models = MaterialFactory.create(cfgs)
    grid = GridMetadata(dims=dims, spacing=(1.0, 1.0, 1.0), periodic=True)
    gops = GOps(dims, 6, 1.0, freq="Standard", ndim=3, default_fp=ti.f64)
    mech_cfg = MechanicalSolverConfig(
        type="implicit_stag",
        linear_solver="cg",
        preconditioner="none",
        rtol=1e-8,
        maxiter=50,
    )
    layout = Layout(ndim=3, dims=dims, kind="matrix", mat_dim=3)
    solver_bundle = SolverFactory.build_mechanical(mech_cfg, layout, dtype=ti.f64)
    bridge = SimDataBridge(
        grid=grid,
        materials=models,
        material_configs=cfgs,
        microstructure_phases=phases,
        gops=gops,
        mech_solver_bundle=solver_bundle,
        fft_backend=None,
        ti_type=ti.f64,
        mech_solver_cfg=mech_cfg,
        damage_enabled=False,
        sim_name="composite_linear_kind_vs_id",
        output_folder="/tmp/tifft_test_composite_linear",
        loading_fn=lambda _step: np.zeros((3, 3), dtype=np.float64),
    )
    dm = bridge.domain_manager
    d4 = _domain(dm, 4)
    d5 = _domain(dm, 5)
    assert d4.constitutive_kind == "standard"
    assert d4.composite_data is None
    assert d5.constitutive_kind == "standard"
    assert float(dm.K_by_mat.to_numpy()[4]) != 0.0
    assert float(dm.mu_by_mat.to_numpy()[4]) != 0.0

    n5 = d5.n_voxels
    C = np.zeros((n5, 6, 6), dtype=np.float64)
    for slot in range(n5):
        C[slot] = (20.0 + slot) * np.eye(6)
        C[slot, 0, 3] = 3.0 + slot
        C[slot, 3, 0] = 0.4
    dummy_n = np.zeros((n5, 3), dtype=np.float64)
    dummy_n[:, 0] = 1.0
    data = CompositePairDomainData(
        c_plus=_upload_scalar(np.linspace(0.2, 0.8, n5)),
        normal_xyz=_upload_rank2(dummy_n),
        C_eff_p2=_upload_rank3(C),
    )
    dm.domains = [
        replace(d, constitutive_kind="composite_pair", composite_data=data) if d.mat_id == 5 else d
        for d in dm.domains
    ]
    assert _domain(dm, 4).constitutive_kind == "standard"
    assert _domain(dm, 5).constitutive_kind == "composite_pair"

    eps = _sheared_varying_strain(dims, seed=11)
    _fill_strain(bridge.sim_data, eps)
    bridge.snapshot_stress_all_domains()
    stress = bridge.sim_data.stress.to_numpy()

    idx4 = d4.voxel_indices.to_numpy()
    i4, j4, k4 = unravel_flat_indices(idx4, dims)
    loc4 = (int(i4[0]), int(j4[0]), int(k4[0]))
    hooke4 = _analytic_hooke(eps[loc4], models[4])
    np.testing.assert_allclose(stress[loc4], hooke4, rtol=RTOL, atol=ATOL)
    assert np.linalg.norm(stress[loc4]) > 0.0

    idx5 = _domain(dm, 5).voxel_indices.to_numpy()
    i5, j5, k5 = unravel_flat_indices(idx5, dims)
    for slot in range(n5):
        loc = (int(i5[slot]), int(j5[slot]), int(k5[slot]))
        eps6 = _voigt6(0.5 * (eps[loc] + eps[loc].T))
        np.testing.assert_allclose(_voigt6(stress[loc]), C[slot] @ eps6, rtol=RTOL, atol=ATOL)
        hooke5 = _analytic_hooke(eps[loc], models[5])
        assert not np.allclose(stress[loc], hooke5, rtol=1e-5, atol=1e-7)
        assert not np.allclose(stress[loc], hooke4, rtol=1e-5, atol=1e-7)
