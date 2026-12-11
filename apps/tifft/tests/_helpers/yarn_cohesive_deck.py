"""Yarn transverse-cohesive deck: WARP/WEFT tows next to an isotropic matrix.

Builders and host references shared by the yarn-plane, damage-channel and
fiber-rupture integration tests.
"""

# NOTE: no ``from __future__ import annotations`` -- Taichi objects below.

import numpy as np
import taichi as ti

from ticonstit.CompositeBoxel import pure_voxel_operators
from ticonstit.CompositeCohesive import cohesive_penalty_stiffness
from ticonstit.utils.elastic_tensor import mandel_to_tensor4, tensor4_to_voigt_pattern1
from tifft.domains.composite_boxel_fields import unravel_flat_indices
from tifft.domains.yarn_cohesive_fields import stiffness_tensor_of
from tifft.Operators.GOps import GOps
from tifft.Sim_managers.config.schema import MaterialConfig, MechanicalSolverConfig
from tifft.Sim_managers.factories import MaterialFactory
from tifft.Sim_managers.factories.grid_factory import GridMetadata
from tifft.Sim_managers.factories.solver_factory import SolverFactory
from tifft.Sim_managers.wiring.sim_data_bridge import SimDataBridge
from tisolvers.utils.layout import Layout

DIMS = (4, 4, 4)
SPACING = (1.0, 0.5, 2.0)  # deliberately anisotropic: eta = 1/h_n differs per yarn
MATRIX_PF = {"Gc": 1.0e-3, "ell": 0.5, "xi": 1.0, "a1": 1.0, "a2": 0.0, "kappa": 1.0e-8}
YARN_PF = {"model": "smeared_cohesive", "Gc": 2.0e-2, "ell": 2.5, "kappa": 1.0e-4}
YARN = {"E_L": 2.3e5, "E_T": 1.5e4, "nu_LT": 0.2, "nu_TT": 0.4, "G_LT": 1.5e4}
SIGMA_N = 5.0
I3 = np.eye(3)


def transversely_isotropic_C4(a, *, E_L, E_T, nu_LT, nu_TT, G_LT) -> np.ndarray:
    """Transversely isotropic stiffness with fiber axis ``a`` (engineering constants)."""
    a = np.asarray(a, dtype=np.float64)
    a = a / np.linalg.norm(a)
    G_TT = E_T / (2.0 * (1.0 + nu_TT))
    S = np.zeros((6, 6))
    S[0, 0] = 1.0 / E_L
    S[1, 1] = S[2, 2] = 1.0 / E_T
    S[0, 1] = S[0, 2] = S[1, 0] = S[2, 0] = -nu_LT / E_L
    S[1, 2] = S[2, 1] = -nu_TT / E_T
    S[3, 3] = S[4, 4] = 1.0 / G_LT
    S[5, 5] = 1.0 / G_TT
    scale = np.array([1.0, 1.0, 1.0, 0.5, 0.5, 0.5])
    S_mandel = S * np.outer(scale, scale) * 2.0
    S_mandel[:3, :3] = S[:3, :3]
    C_mat = mandel_to_tensor4(np.linalg.inv(S_mandel))
    e_x = np.array([1.0, 0.0, 0.0])
    v = np.cross(e_x, a)
    s = np.linalg.norm(v)
    c = float(e_x @ a)
    if s < 1e-14:
        R = I3 if c > 0 else np.diag([-1.0, -1.0, 1.0])
    else:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R = I3 + vx + vx @ vx * ((1.0 - c) / s**2)
    return np.einsum("ia,jb,kc,ld,abcd->ijkl", R, R, R, R, C_mat)


def phases() -> np.ndarray:
    """Matrix slab at k == 0, WARP for j < 2, WEFT elsewhere."""
    p = np.full(DIMS, 2, dtype=np.int32)
    p[:, :2, :] = 1
    p[:, :, 0] = 0
    return p


def matrix_material(pf: dict) -> MaterialConfig:
    return MaterialConfig.model_validate(
        {
            "id": 0,
            "type": "Elastic",
            "Elastic": {"E": 5.0e3, "nu": 0.3, "rho": 1.0},
            "PF_model": {"pf_type": "spall", "params": dict(pf)},
        }
    )


def yarn_material(mid: int, fiber_axis, normal, pf: dict, knobs: dict | None = None):
    C4 = transversely_isotropic_C4(np.asarray(fiber_axis, dtype=np.float64), **YARN)
    block = {"normal": list(normal), "sigma_n": SIGMA_N, **(knobs or {})}
    return MaterialConfig.model_validate(
        {
            "id": mid,
            "type": "Elastic",
            "Elastic": {
                "model": "anisotropic",
                "C_voigt": tensor4_to_voigt_pattern1(C4).tolist(),
                "rho": 1.0,
            },
            "PF_model": {
                "pf_type": "spall",
                "params": {**pf, "yarn_cohesive": block},
            },
        }
    )


def yarn_configs(knobs: dict | None = None, *, yarn_pf=YARN_PF, matrix_pf=MATRIX_PF):
    return [
        matrix_material(matrix_pf),
        yarn_material(1, (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), yarn_pf, knobs),
        yarn_material(2, (0.0, 1.0, 0.0), (1.0, 0.0, 0.0), yarn_pf, knobs),
    ]


def build_bridge(
    configs=None,
    *,
    spacing=SPACING,
    a1_latch="live",
    cohesive_phase_mass="frozen",
    snapback_fence="warn",
    ti_type=ti.f64,
):
    configs = yarn_configs() if configs is None else configs
    models = MaterialFactory.create(configs, ti_type=ti_type)
    grid = GridMetadata(dims=DIMS, spacing=spacing, periodic=True)
    dx = spacing[0] if len(set(spacing)) == 1 else spacing
    gops = GOps(DIMS, len(configs), dx, freq="Standard", ndim=3, default_fp=ti_type)
    mech_cfg = MechanicalSolverConfig(
        type="implicit_stag", linear_solver="cg", preconditioner="none", rtol=1e-10, maxiter=50
    )
    layout = Layout(ndim=3, dims=DIMS, kind="matrix", mat_dim=3)
    solver_bundle = SolverFactory.build_mechanical(mech_cfg, layout, dtype=ti_type)
    bridge = SimDataBridge(
        grid=grid,
        materials=models,
        material_configs=configs,
        microstructure_phases=phases(),
        gops=gops,
        mech_solver_bundle=solver_bundle,
        fft_backend=None,
        ti_type=ti_type,
        mech_solver_cfg=mech_cfg,
        damage_enabled=True,
        sim_name="yarn_cohesive",
        output_folder="/tmp/tifft_yarn_cohesive",
        loading_fn=lambda _step: np.zeros(
            (3, 3), dtype=np.float64 if ti_type == ti.f64 else np.float32
        ),
        output_field_names=["stress", "strain", "damage_full"],
        # Smeared-cohesive a1 latch policy; "live" is the shipped default
        # and every existing caller leaves it there.
        a1_latch=a1_latch,
        cohesive_phase_mass=cohesive_phase_mass,
        # These fixtures intentionally use non-admissible cards; the production
        # default rejection is pinned by its own tests.
        snapback_fence=snapback_fence,
    )
    return bridge


def yarn_domains(bridge):
    return [d for d in bridge._dm.domains if getattr(d, "yarn_cohesive", None) is not None]


def matrix_domain(bridge):
    return next(d for d in bridge._dm.domains if d.mat_id == 0)


def host_ref(bridge, domain):
    """Host operators, density and penalties of one yarn domain (fixed normal)."""
    cm = bridge._materials[domain.mat_id]
    coh = domain.yarn_cohesive
    ops = pure_voxel_operators(stiffness_tensor_of(cm.StressModel.elastic), coh.normal_unit)
    eta = coh.eta_Gamma
    K_n, K_s = cohesive_penalty_stiffness(ops.acoustic_eff, ops.normal, eta, coh.beta)
    return ops, eta, K_n, K_s


def voxel_mask(sd, domains):
    dims = tuple(sd.dims)
    mask = np.zeros(dims, dtype=bool)
    for d in domains:
        idx = np.asarray(d.voxel_indices.to_numpy(), dtype=np.int32)
        i, j, k = unravel_flat_indices(idx, dims)
        mask[i, j, k] = True
    return mask


def first_ijk(sd, domain):
    idx = np.asarray(domain.voxel_indices.to_numpy(), dtype=np.int32)
    i, j, k = unravel_flat_indices(idx[:1], tuple(sd.dims))
    return int(i[0]), int(j[0]), int(k[0])


def set_uniform_strain(sd, eps: np.ndarray) -> None:
    field = np.zeros((*tuple(sd.dims), 3, 3), dtype=np.float64)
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
