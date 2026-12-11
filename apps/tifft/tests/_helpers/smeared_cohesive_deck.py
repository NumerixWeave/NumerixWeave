"""Smeared-cohesive composite deck on the ``multiphase_junction`` ComBo lattice.

Builders and host references shared by the composite-pair cohesive, a1-latch,
damage-channel and fiber-rupture integration tests.
"""

# NOTE: no ``from __future__ import annotations`` -- Taichi kernels below.

import combo_builders
import numpy as np
import taichi as ti

from ticonstit.CompositeBoxel import linear_laminate_operators
from ticonstit.CompositeCohesive import cohesive_penalty_stiffness
from tifft.domains import PHYS_PFF
from tifft.domains.composite_boxel_fields import (
    descriptors_from_models,
    physical_c4s_from_models,
    unravel_flat_indices,
)
from tifft.Operators.GOps import GOps
from tifft.Sim_managers.config.schema import MaterialConfig, MechanicalSolverConfig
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
from tiprpo.pre.microstructure.interface_area import interface_area_density
from tisolvers.utils.layout import Layout

FIXTURE = "multiphase_junction"
SPACING = (1.0, 1.0, 1.0)

PURE_PF = {"Gc": 1.0e-3, "ell": 0.5, "xi": 1.0, "a1": 1.0, "a2": 0.0, "kappa": 1.0e-8}
COMBO_SMEARED = {
    "model": "smeared_cohesive",
    "Gc": 1.0e-2,
    "ell": 2.5,
    "sigma_n": 5.0,
    "E": 5.0e3,
    "kappa": 1.0e-4,
}
COMBO_WU = {
    "model": "wu_pfczm",
    "Gc": COMBO_SMEARED["Gc"],
    "ell": COMBO_SMEARED["ell"],
    "ft": COMBO_SMEARED["sigma_n"],
    "E": COMBO_SMEARED["E"],
    "kappa": COMBO_SMEARED["kappa"],
}
COMBO_AT1 = {
    "Gc": COMBO_SMEARED["Gc"],
    "ell": COMBO_SMEARED["ell"],
    "xi": 1.0,
    "a1": 1.0,
    "a2": 0.0,
    "kappa": 1.0e-8,
}
COMBO_CAMPAIGN = {
    **COMBO_SMEARED,
    "Gc": 0.019,
    "sigma_n": 299.81,
    "sigma_s": 299.81,
    "G_IIc": 0.019,
    "beta": 100.0,
}


def build_bridge(
    composite_pf: dict,
    *,
    pure_pf: dict | None = None,
    a1_latch: str = "live",
    snapback_fence: str = "warn",
    cohesive_phase_mass: str = "frozen",
):
    params = combo_builders.params_for_fixture(FIXTURE)
    bundle = assemble_composite_boxel_bundle(params)
    physical = combo_builders.four_elastic()
    pf_block = dict(PURE_PF if pure_pf is None else pure_pf)
    physical = [
        MaterialConfig.model_validate(
            {
                **cfg.model_dump(exclude_none=True),
                "PF_model": {"pf_type": "spall", "params": pf_block},
            }
        )
        for cfg in physical
    ]
    models = MaterialFactory.create(
        physical,
        composite_materials=generate_composite_boxel_runtime_configs(params.pair_results),
    )
    dims = tuple(int(s) for s in bundle.coarse_shape_xyz)
    grid = GridMetadata(dims=dims, spacing=SPACING, periodic=True)
    gops = GOps(dims, max(models.keys()) + 1, 1.0, freq="Standard", ndim=3, default_fp=ti.f64)
    mech_cfg = MechanicalSolverConfig(
        type="implicit_stag", linear_solver="cg", preconditioner="none", rtol=1e-10, maxiter=50
    )
    layout = Layout(ndim=3, dims=dims, kind="matrix", mat_dim=3)
    solver_bundle = SolverFactory.build_mechanical(mech_cfg, layout, dtype=ti.f64)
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
        damage_enabled=True,
        sim_name="combo_smeared",
        output_folder="/tmp/tifft_combo_smeared",
        loading_fn=lambda _step: np.zeros((3, 3), dtype=np.float64),
        composite_bundle=bundle,
        output_field_names=["stress", "strain", "damage_full"],
        composite_pf=composite_pf,
        # Smeared-cohesive a1 latch policy; "live" is the shipped default
        # and every existing caller leaves it there.
        a1_latch=a1_latch,
        snapback_fence=snapback_fence,
        cohesive_phase_mass=cohesive_phase_mass,
    )
    return bridge, bundle


def split_domains(bridge):
    pure, pairs, multi = [], [], []
    for domain in bridge._dm.domains:
        if not (domain.phys_flags & PHYS_PFF):
            continue
        if domain.constitutive_kind == "composite_pair":
            pairs.append(domain)
        elif domain.constitutive_kind == "composite_multiphase":
            multi.append(domain)
        else:
            pure.append(domain)
    return pure, pairs, multi


def set_uniform_strain(sd, dims, eps: np.ndarray) -> None:
    field = np.zeros((*tuple(dims), 3, 3), dtype=np.float64)
    field[...] = eps
    sd.strain.from_numpy(field)
    if sd.staggered:
        sd.strain_nr.from_numpy(field)


def as_numpy(res) -> np.ndarray:
    return np.asarray(res.cpu().numpy() if hasattr(res, "cpu") else res).copy()


def fill_like(sd, array: np.ndarray):
    import torch

    buf = torch.zeros_like(sd.res1)
    buf.copy_(torch.from_numpy(np.ascontiguousarray(array)).to(buf.dtype))
    return buf


def host_boxel(bridge, bundle, domain, k: int):
    """Host-side laminate operators, geometry and penalty of pair boxel ``k``."""
    pairs, _mix = descriptors_from_models(bridge._materials)
    desc = pairs[domain.mat_id]
    C4s = physical_c4s_from_models(bridge._materials)
    idx = np.asarray(domain.voxel_indices.to_numpy(), dtype=np.int32)
    i, j, kk = unravel_flat_indices(idx[k : k + 1], tuple(bridge._sim_data.dims))
    c_plus = float(bundle.c_plus[i, j, kk][0])
    normal = np.asarray(bundle.normal_xyz[i, j, kk][0], dtype=np.float64)
    ops = linear_laminate_operators(
        C4s[int(desc.phase_plus_id)], C4s[int(desc.phase_minus_id)], c_plus, normal
    )
    eta = float(interface_area_density(c_plus, normal, SPACING)[0])
    coh = domain.composite_cohesive
    K_n, K_s = cohesive_penalty_stiffness(ops.acoustic_eff, ops.normal, eta, coh.params["beta"])
    return ops, eta, K_n, K_s, (int(i[0]), int(j[0]), int(kk[0]))


def mixed_mode_strain(bridge, bundle, pairs, mix_normal: bool, level: float) -> np.ndarray:
    """Strain loading pair boxel 0 of ``pairs[0]`` along its normal (mode I) or obliquely."""
    ops, _eta, _K_n, _K_s, _ijk = host_boxel(bridge, bundle, pairs[0], 0)
    n = ops.normal
    # a tangent that is never degenerate: cross with the least-aligned axis
    axis = np.eye(3)[int(np.argmin(np.abs(n)))]
    t = np.cross(n, axis)
    t /= np.linalg.norm(t)
    eps = np.outer(n, n)
    if mix_normal:
        eps = eps + 1.5 * 0.5 * (np.outer(n, t) + np.outer(t, n))
    return level * eps
