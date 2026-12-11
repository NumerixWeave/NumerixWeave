"""Local CZM pair records next to the homogenized-boxel PF carrier on one bridge.

On the coupled route the carrier degrades the multiphase boxels by ``g(d)``
while pair boxels keep the record's own mixture, and a load-step rollback
restores the record bit-exactly.
"""

import combo_builders
import numpy as np
import pytest
import taichi as ti

from tifft.domains.composite_boxel_fields import unravel_flat_indices
from tifft.Operators.GOps import GOps
from tifft.Sim_managers.config.schema import (
    CompositeBoxelInterfaceConfig,
    MechanicalSolverConfig,
)
from tifft.Sim_managers.factories import MaterialFactory
from tifft.Sim_managers.factories.grid_factory import GridMetadata
from tifft.Sim_managers.factories.material_factory import (
    generate_composite_boxel_runtime_configs,
)
from tifft.Sim_managers.factories.solver_factory import SolverFactory
from tifft.Sim_managers.wiring.sim_data_bridge import SimDataBridge
from tiprpo.pre.microstructure.composite_boxel_bundle import (
    assemble_composite_boxel_bundle,
)
from tisolvers.utils.layout import Layout

pytest.importorskip("yaml")

FIXTURE = "multiphase_junction"
CARRIER_PF = {"Gc": 1.0e-2, "ell": 2.5, "xi": 1.0, "a1": 1.0, "a2": 0.0}
# A stiff, tough interface: the pins below are about who serves which boxel,
# not about interface damage, so the local CZM solve stays comfortably convergent.
INTERFACE = {
    "t0n": 5.0,
    "t0t": 5.0,
    "GIc": 10.0,
    "GIIc": 10.0,
    "eta_shape": 0.99,
    "residual": "nonlinear",
}
RECORD_FIELDS = (
    "stress_cache",
    "C_alg_p2",
    "q_cache",
    "z",
    "s",
    "traction",
    "trace_yarn",
    "trace_matrix",
    "psi_plus_yarn",
    "psi_minus_yarn",
    "psi_plus_matrix",
    "psi_minus_matrix",
    "closed_yarn",
    "closed_matrix",
    "g_yarn",
    "g_matrix",
)


def build_bridge(*, composite_pf, bulk_coupling, damage_enabled=True):
    params = combo_builders.params_for_fixture(FIXTURE)
    bundle = assemble_composite_boxel_bundle(params)
    physical = combo_builders.four_elastic()
    models = MaterialFactory.create(
        physical,
        composite_materials=generate_composite_boxel_runtime_configs(params.pair_results),
    )
    dims = tuple(int(s) for s in bundle.coarse_shape_xyz)
    grid = GridMetadata(dims=dims, spacing=(1.0, 1.0, 1.0), periodic=True)
    gops = GOps(dims, max(models.keys()) + 1, 1.0, freq="Standard", ndim=3, default_fp=ti.f64)
    mech_cfg = MechanicalSolverConfig(
        type="implicit_stag", linear_solver="cg", preconditioner="none", rtol=1e-10, maxiter=50
    )
    layout = Layout(ndim=3, dims=dims, kind="matrix", mat_dim=3)
    solver_bundle = SolverFactory.build_mechanical(mech_cfg, layout, dtype=ti.f64)
    interface = CompositeBoxelInterfaceConfig(**INTERFACE, bulk_coupling=bulk_coupling)
    bridge = SimDataBridge(
        grid=grid,
        materials=models,
        material_configs=physical,
        microstructure_phases=bundle.runtime_material_id,
        gops=gops,
        mech_solver_bundle=solver_bundle,
        fft_backend=None,
        ti_type=ti.f64,
        mech_solver_cfg=mech_cfg,
        damage_enabled=damage_enabled,
        sim_name="combo_local_czm_with_carrier",
        output_folder="/tmp/tifft_combo_local_czm_carrier",
        loading_fn=lambda _step: np.zeros((3, 3), dtype=np.float64),
        composite_bundle=bundle,
        composite_interface=interface,
        composite_pf=composite_pf,
        output_field_names=["stress", "strain", "damage_full"],
    )
    return bridge, dims


def _records(bridge):
    return [d for d in bridge._dm.domains if getattr(d, "local_czm", None) is not None]


def _voxels(domain, dims):
    return unravel_flat_indices(np.asarray(domain.voxel_indices.to_numpy(), dtype=np.int32), dims)


def _res(buffer):
    if hasattr(buffer, "to_numpy"):
        return np.asarray(buffer.to_numpy(), dtype=np.float64).copy()
    return np.asarray(buffer.cpu().numpy() if hasattr(buffer, "cpu") else buffer).copy()


def _degradation(bridge, phi: float) -> float:
    out = ti.field(ti.f64, shape=())
    degr = bridge._composite_pf_model.PF_Spall.degradation

    @ti.kernel
    def _run(val: ti.f64):
        out[None] = degr(val)

    _run(float(phi))
    return float(out[None])


def _set_strain(sd, dims, seed, scale=1.0e-3):
    rng = np.random.default_rng(seed)
    raw = rng.normal(scale=scale, size=(*dims, 3, 3))
    sym = np.ascontiguousarray(0.5 * (raw + np.swapaxes(raw, -1, -2)))
    sd.strain.from_numpy(sym)
    if sd.staggered:
        sd.strain_nr.from_numpy(sym)
    return sym


def _install(bridge, dims, phi: float) -> float:
    """Uniform bulk damage on the lattice AND on every pair record's constituents."""
    sd = bridge._sim_data
    sd.damage.fill(float(phi))
    g = _degradation(bridge, phi)
    bridge.apply_bulk_degradation_by_phase_to_local_czm(
        {phase: np.full(dims, g) for phase in range(4)}
    )
    return g


def test_the_carrier_next_to_the_interface_is_admitted_only_on_the_coupled_route():
    with pytest.raises(ValueError, match="composite_pf alongside composite_interface"):
        build_bridge(composite_pf=CARRIER_PF, bulk_coupling="none", damage_enabled=False)
    bridge, _dims = build_bridge(composite_pf=CARRIER_PF, bulk_coupling="constituent_degradation")
    kinds = {}
    for domain in bridge._dm.domains:
        kind = getattr(domain, "constitutive_kind", "standard")
        kinds.setdefault(kind, []).append(domain)
    assert kinds["composite_multiphase"] and kinds["composite_pair"]
    for domain in kinds["composite_multiphase"]:
        assert domain.composite_pf is not None
        assert getattr(domain, "local_czm", None) is None
    for domain in kinds["composite_pair"]:
        assert domain.local_czm is not None
        assert domain.composite_pf is not None, (
            "one shared carrier is hung on every composite domain"
        )


def test_multiphase_boxels_degrade_by_the_carrier_and_pair_boxels_by_the_record():
    bridge, dims = build_bridge(composite_pf=CARRIER_PF, bulk_coupling="constituent_degradation")
    sd = bridge._sim_data
    _set_strain(sd, dims, seed=20260977)
    _install(bridge, dims, 0.0)
    sd.Calc_Stress(sd.res1, sd.res2)
    sig0 = _res(sd.res1)
    g = _install(bridge, dims, 0.5)
    assert 0.0 < g < 1.0
    sd.Calc_Stress(sd.res1, sd.res2)
    sig_d = _res(sd.res1)
    scale = float(np.max(np.abs(sig0)))
    for domain in bridge._dm.domains:
        if getattr(domain, "constitutive_kind", "") != "composite_multiphase":
            continue
        i, j, k = _voxels(domain, dims)
        assert np.max(np.abs(sig_d[i, j, k] - g * sig0[i, j, k])) <= 1.0e-12 * scale
        assert np.max(np.abs(sig_d[i, j, k] - sig0[i, j, k])) > 1.0e-3 * scale, "d must bite"
    for domain in _records(bridge):
        i, j, k = _voxels(domain, dims)
        np.testing.assert_array_equal(sig_d[i, j, k], domain.local_czm.stress_cache.to_numpy())
        np.testing.assert_array_equal(domain.local_czm.g_yarn.to_numpy(), g)
        np.testing.assert_array_equal(domain.local_czm.g_matrix.to_numpy(), g)


def test_rollback_restores_the_record_bit_exactly():
    bridge, dims = build_bridge(composite_pf=CARRIER_PF, bulk_coupling="constituent_degradation")
    sd = bridge._sim_data
    _set_strain(sd, dims, seed=20260978)
    _install(bridge, dims, 0.2)
    sd.Calc_Stress(sd.res1, sd.res2)
    records = [d.local_czm for d in _records(bridge)]
    captured = [{n: getattr(r, n).to_numpy().copy() for n in RECORD_FIELDS} for r in records]
    assert all(np.any(cap["psi_plus_yarn"] > 0.0) for cap in captured)
    bridge.begin_load_step_transaction()
    _set_strain(sd, dims, seed=20260979, scale=3.0e-3)
    _install(bridge, dims, 0.6)
    sd.Calc_Stress(sd.res1, sd.res2)
    for r, cap in zip(records, captured, strict=True):
        moved = [n for n in RECORD_FIELDS if not np.array_equal(getattr(r, n).to_numpy(), cap[n])]
        assert {"stress_cache", "psi_plus_yarn", "g_yarn"} <= set(moved), moved
    bridge.rollback_load_step_transaction()
    for r, cap in zip(records, captured, strict=True):
        for n in RECORD_FIELDS:
            np.testing.assert_array_equal(getattr(r, n).to_numpy(), cap[n], err_msg=n)
