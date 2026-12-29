"""Implicit Newmark and explicit central-difference dynamics at finite strain (TL).

Grouped and ungrouped lumped mass, Newmark ``K_eff`` JVP consistency, committed history,
CFL step, momentum/energy balance, phase-field composition, Hill non-collapse and the
fail-loud mass guard. Managers are cached per module because the TL kernels dominate cost.
"""

from __future__ import annotations

import gc
import os
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import meshio
import numpy as np
import pytest
import taichi as ti

pytestmark = pytest.mark.slow


# --------------------------------------------------------------------------- #
# Taichi lifecycle - MODULE scoped (see "Execution notes" above).
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module", autouse=True)
def _module_taichi():
    """One f64 CPU runtime per module, in the accepted CFG lane.

    TI_CFG_OPTIMIZATION=0 is the lane every recorded number of the oriented
    finite-strain routes was certified in (see lesson L126).
    The pin keeps this file in that lane; runs with the default CFG optimizer and
    with CFG off gave identical numbers here, so it is not a correctness
    guard for this file. Taichi reads the variable at ``ti.init``, so it is set
    before the init and restored afterwards.
    """
    prev = os.environ.get("TI_CFG_OPTIMIZATION")
    os.environ["TI_CFG_OPTIMIZATION"] = "0"
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, log_level=ti.WARN)
    assert ti.lang.impl.current_cfg().cfg_optimization is False, (
        "TI_CFG_OPTIMIZATION=0 did not take effect on the live Taichi config"
    )
    yield
    _RIGS.clear()
    if prev is None:
        os.environ.pop("TI_CFG_OPTIMIZATION", None)
    else:
        os.environ["TI_CFG_OPTIMIZATION"] = prev
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, log_level=ti.WARN)


# --------------------------------------------------------------------------- #
# Worst-error bookkeeping (printed at module teardown).
# --------------------------------------------------------------------------- #
_WORST: dict[str, float] = {}


def _record(metric: str, value: float) -> float:
    value = float(value)
    _WORST[metric] = max(_WORST.get(metric, 0.0), value)
    return value


@pytest.fixture(scope="module", autouse=True)
def _report_worst_errors():
    yield
    if _WORST:
        print("\nworst measured error by metric:")
        for name in sorted(_WORST):
            print(f"  {name:<60s} {_WORST[name]:.3e}")


def _rel_err(a: Any, b: Any) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    scale = max(float(np.abs(b).max()), 1e-300)
    return float(np.abs(a - b).max() / scale)


# --------------------------------------------------------------------------- #
# Two DISTINCT Young moduli AND densities so the per-element stress and
# lumped-mass oracles discriminate which block drove which group.
# --------------------------------------------------------------------------- #
E_A = 200.0e9
E_B = 120.0e9
NU = 0.29
RHO_A = 7850.0  # steel
RHO_B = 2700.0  # aluminium - clearly != RHO_A so density is discriminating
SIGMA0 = 250.0e6
K_HARD = 500.0e6
N_HARD = 0.25
L = 0.025  # hex edge (m)
EPS_PLASTIC_1 = 5.0e-3  # well past yield (eps_y ~ sigma0/E ~ 1.25e-3)
EPS_PLASTIC_2 = 9.0e-3
EPS_ELASTIC = 4.0e-4  # safely below yield - used for the FD tangent check

# Finite-strain hyperelastic cards (oriented finite-strain history route).
HE_K = 175.0e9
HE_MU = 80.0e9
HE_H = 1.0e9
HE_TAUY = 250.0e6
#: Genuinely anisotropic Hill metric.
HILL_ANISO = {"F": 0.6, "G": 0.45, "Hc": 0.55, "L": 1.7, "M": 1.35, "N": 1.6}
#: The (F, G, H, L, M, N) = (1/2, 1/2, 1/2, 3/2, 3/2, 3/2) von-Mises limit.
HILL_J2_RECOVERY = {"F": 0.5, "G": 0.5, "Hc": 0.5, "L": 1.5, "M": 1.5, "N": 1.5}


def _hill_lerp(t: float) -> dict[str, float]:
    """Hill card interpolated from the von-Mises limit (t=0) to HILL_ANISO (t=1)."""
    return {k: HILL_J2_RECOVERY[k] + t * (HILL_ANISO[k] - HILL_J2_RECOVERY[k]) for k in HILL_ANISO}


#: A card 1e-6 of the way from von Mises toward HILL_ANISO. Used as the
#: continuous-limit control for exact-to-near continuity (equality-dispatch
#: mutant) and for a noise-floor bound on the anisotropy gate.
HILL_NEAR_J2 = _hill_lerp(1.0e-6)
#: Finite-strain force/stress non-collapse gate, measured against the
#: exact-J2 plastic control on the off-axis F of
#: ``test_anisotropic_finite_strain_dynamics_does_not_collapse_to_j2``.
#: Derived as max(1e3 * exact/near floor, 0.5 * measured aniso/exact signal):
#:   exact-vs-near force continuity floor  ~ 2.4e-9
#:   anisotropic-vs-exact force signal     ~ 2.1e-3
#:   gate = max(2.4e-6, 1.05e-3)          -> 1.0e-3
#: This is intentionally NOT the small-strain 0.79% value.
ANISO_MARGIN_GATE = 1.0e-3


# --------------------------------------------------------------------------- #
# Two-hex conforming mesh (2 x 1 x 1 along x). Element 0 spans x in [0, L],
# element 1 spans x in [L, 2L]. Exclusive nodes: {0,3,6,9} touch ONLY element 0
# and {2,5,8,11} touch ONLY element 1 - the per-element mass probes.
# --------------------------------------------------------------------------- #
HEX2_NODES = np.array(
    [
        [0.0, 0.0, 0.0],  # 0
        [L, 0.0, 0.0],  # 1
        [2 * L, 0.0, 0.0],  # 2
        [0.0, L, 0.0],  # 3
        [L, L, 0.0],  # 4
        [2 * L, L, 0.0],  # 5
        [0.0, 0.0, L],  # 6
        [L, 0.0, L],  # 7
        [2 * L, 0.0, L],  # 8
        [0.0, L, L],  # 9
        [L, L, L],  # 10
        [2 * L, L, L],  # 11
    ],
    dtype=np.float64,
)

HEX2_CONN = np.array(
    [
        [0, 1, 4, 3, 6, 7, 10, 9],  # element 0 : x in [0, L]
        [1, 2, 5, 4, 7, 8, 11, 10],  # element 1 : x in [L, 2L]
    ],
    dtype=np.int32,
)

POINT_SETS = {
    "sym_x": np.array([0, 3, 6, 9], dtype=np.int32),
    "sym_y": np.array([0, 1, 2, 6, 7, 8], dtype=np.int32),
    "bottom": np.array([0, 1, 2, 3, 4, 5], dtype=np.int32),
}

ELEM0_ONLY_NODES = np.array([0, 3, 6, 9], dtype=np.int32)
ELEM1_ONLY_NODES = np.array([2, 5, 8, 11], dtype=np.int32)
SHARED_NODES = np.array([1, 4, 7, 10], dtype=np.int32)


def _write_two_hex_mesh(path: Path) -> Path:
    if path.suffix != ".inp":
        path = path.with_suffix(".inp")
    mesh = meshio.Mesh(
        points=HEX2_NODES.copy(),
        cells=[meshio.CellBlock("hexahedron", HEX2_CONN.copy())],
        point_sets={k: v.copy() for k, v in POINT_SETS.items()},
        cell_sets={"0": [np.array([0, 1], dtype=np.int32)]},
    )
    mesh.write(str(path))
    return path


# --------------------------------------------------------------------------- #
# Material cards.
# --------------------------------------------------------------------------- #
def _powerlaw_simp_material(mid: int, region: int, E: float, rho: float) -> dict[str, Any]:
    return {
        "id": mid,
        "regions": [region],
        "type": "PowerLawSimp",
        "Elastic": {"E": E, "nu": NU, "rho": rho},
        "Plastic": {"sigma0": SIGMA0, "K": K_HARD, "n": N_HARD},
        "Thermal": {
            "thermal_expansion": 12.0e-6,
            "specific_heat": 460.0,
            "QT_factor": 0.0,
            "conductivity": 45.0,
        },
    }


def _powerlaw_model_material(mid: int, region: int, E: float, rho: float) -> dict[str, Any]:
    return {
        "id": mid,
        "regions": [region],
        "type": "PowerLawModel",
        "Elastic": {"E": E, "nu": NU, "rho": rho},
        "Plastic": {
            "sigma0": SIGMA0,
            "eps0": SIGMA0 / E,
            "n": N_HARD,
            "edot0": 1.0,
            "m": 0.0,
            "k": 0.0,
            "T_melt": 1700.0,
        },
        "Thermal": {
            "thermal_expansion": 12.0e-6,
            "specific_heat": 460.0,
            "QT_factor": 0.0,
            "conductivity": 45.0,
        },
    }


def _log_strain_hill_material(coeffs: dict[str, float]) -> dict[str, Any]:
    """Oriented finite-strain HISTORY route card (``_oriented_eval_pk1_hist``)."""
    return {
        "id": 0,
        "regions": [0],
        "type": "HyperElastic",
        "HyperElastic": {
            "model": "log_strain_hill",
            "K": HE_K,
            "mu": HE_MU,
            "H": HE_H,
            "tauy0": HE_TAUY,
            **coeffs,
        },
        "Elastic": {"E": E_A, "nu": NU, "rho": RHO_A},
    }


def _pf_material() -> dict[str, Any]:
    """EVP + spall phase field (the demo-14 PF card, shrunk to this mesh)."""
    mat = _powerlaw_simp_material(0, 0, E_A, RHO_A)
    mat["PF_model"] = {
        "pf_type": "spall",
        "params": {
            "model": "zhang_spall_pfczm",
            "Gf": 2.7e3,
            "ft": 1.0e9,
            "b": 5.0e-4,
            "volumetric_tangent": "elastic_bulk",
            "kappa": 1.0e-8,
            "eta_d": 1.0e-6,
        },
    }
    return mat


# --------------------------------------------------------------------------- #
# Config builders.
# --------------------------------------------------------------------------- #
def _solver_block(analysis_type: str, *, explicit_total: float = 1.0e-6) -> dict[str, Any]:
    if analysis_type == "explicit_dynamic":
        return {
            "time": {"total": explicit_total, "dt": 1.0e-9, "cfl_factor": 0.6},
            "mechanical": {"type": "explicit_central_diff"},
        }
    return {
        "time": {"total": 2.0, "n_steps": 2, "dt": 1.0},
        "mechanical": {
            "type": "newton_krylov",
            "linear_solver": "cg",
            "preconditioner": "diagonal",
            "rtol": 1.0e-8,
            "atol": 1.0e-10,
            "maxiter": 50,
        },
    }


def _build_config(
    mesh_path: Path,
    materials: list[dict[str, Any]],
    results_dir: Path,
    *,
    analysis_type: str,
    formulation: str = "total_lagrangian",
    damage: dict[str, Any] | None = None,
    dirichlet: bool = True,
    explicit_total: float = 1.0e-6,
) -> Any:
    """SimConfig on the two-hex mesh at the requested formulation/analysis."""
    from tifem.Sim_managers.config.schema import SimConfig

    physics: dict[str, Any] = {
        "mechanics": {
            "enabled": True,
            "formulation": formulation,
            "analysis_type": analysis_type,
        }
    }
    if damage is not None:
        physics["damage"] = damage

    bcs: dict[str, Any] = {}
    if dirichlet:
        bcs["dirichlet"] = [
            {"field": "displacement", "region": "sym_x", "components": ["x"], "value": 0.0},
            {"field": "displacement", "region": "sym_y", "components": ["y"], "value": 0.0},
            {"field": "displacement", "region": "bottom", "components": ["z"], "value": 0.0},
        ]

    raw = {
        "name": "fs_dyn_two_hex",
        # the spall card is below the PF-CZM onset-convexity floor for its l_ch
        "allow_pfczm_nonconvex_onset": True,
        "mesh": {
            "file": str(mesh_path),
            "element_type": "hex8",
            "dim": 3,
            "scale_factor": 1.0,
        },
        "physics": physics,
        "materials": materials,
        "boundary_conditions": bcs,
        "solver": _solver_block(analysis_type, explicit_total=explicit_total),
        "output": {
            "directory": str(results_dir),
            "frequency": 1,
            "format": "vtu",
            "fields": ["displacement", "stress", "strain", "peeq"],
        },
        "optimization": {"ti_type": "f64"},
    }
    return SimConfig(**raw)


# --------------------------------------------------------------------------- #
# Manager / rig cache. Total-Lagrangian JIT is the dominant cost, so every
# distinct kernel configuration is built at most ONCE per module.
# --------------------------------------------------------------------------- #
_RIGS: dict[str, Any] = {}
_MESH_DIR: Path | None = None


@pytest.fixture(scope="module", autouse=True)
def _mesh_dir(tmp_path_factory):
    global _MESH_DIR
    _MESH_DIR = Path(tmp_path_factory.mktemp("fs_dyn"))
    _write_two_hex_mesh(_MESH_DIR / "two_hex.inp")
    (_MESH_DIR / "results").mkdir(exist_ok=True)
    yield _MESH_DIR
    shutil.rmtree(_MESH_DIR / "results", ignore_errors=True)


def _manager(key: str, materials: list[dict[str, Any]], **cfg_kwargs):
    """Build (or reuse) ``(manager, config, sim)`` for a cached config key."""
    if key in _RIGS:
        return _RIGS[key]
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    assert _MESH_DIR is not None
    cfg = _build_config(
        _MESH_DIR / "two_hex.inp",
        materials,
        _MESH_DIR / "results",
        **cfg_kwargs,
    )
    mgr = UnifiedSimManager(config=cfg)
    sim = mgr.components.fe_operators["mechanical"].sim
    _RIGS[key] = (mgr, cfg, sim)
    return _RIGS[key]


def _tl_implicit():
    """Ungrouped corotational-TL implicit-dynamic rig (plastic archive present)."""
    return _manager(
        "tl_implicit",
        [_powerlaw_simp_material(0, 0, E_A, RHO_A)],
        analysis_type="implicit_dynamic",
    )


def _tl_explicit():
    """Ungrouped corotational-TL explicit-dynamic rig (no plastic archive)."""
    return _manager(
        "tl_explicit",
        [_powerlaw_simp_material(0, 0, E_A, RHO_A)],
        analysis_type="explicit_dynamic",
    )


# --------------------------------------------------------------------------- #
# Field-level drivers.
# --------------------------------------------------------------------------- #
def _eps_to_grad(eps_voigt: np.ndarray) -> np.ndarray:
    e = eps_voigt
    return np.array(
        [
            [e[0], 0.5 * e[3], 0.5 * e[4]],
            [0.5 * e[3], e[1], 0.5 * e[5]],
            [0.5 * e[4], 0.5 * e[5], e[2]],
        ],
        dtype=np.float64,
    )


def _uniaxial_z(ezz: float) -> np.ndarray:
    return np.array([0.0, 0.0, ezz, 0.0, 0.0, 0.0], dtype=np.float64)


def _set_uniform_strain(sim, eps_voigt: np.ndarray) -> None:
    H = _eps_to_grad(eps_voigt)
    X = np.asarray(sim.position.to_numpy(), dtype=np.float64)
    sim.Displacement.from_numpy((X @ H.T).astype(np.float64))


def _set_displacement(sim, u: np.ndarray) -> None:
    sim.Displacement.from_numpy(np.ascontiguousarray(u, dtype=np.float64))


def _ktangent_state(sim) -> np.ndarray | None:
    """``Ktangent`` contents, or ``None`` where the route allocates no element tangent.

    Explicit dynamics allocates none (``predicates.allocation_route``): it cannot assemble one.
    """
    return sim.Ktangent.to_numpy().copy() if hasattr(sim, "Ktangent") else None


def _assert_ktangent_equal(actual: np.ndarray | None, expected: np.ndarray | None, **kw) -> None:
    if expected is None:
        assert actual is None, kw.get("err_msg", "Ktangent appeared on a tangent-free route")
    else:
        np.testing.assert_array_equal(actual, expected, **kw)


def _reset_state(sim) -> None:
    for name in (
        "Stress",
        "Stress0",
        "Strain",
        "Strain0",
        "PEEQ",
        "PEEQ0",
        "EPrate",
        "El_Temp",
        "El_Temp0",
        "Velocity",
        # ``Velocity0`` is what the explicit corrector integrates from
        # (``_update_acceleration_velocity`` reads v^n from it, not from
        # ``Velocity``), so leaving it stale carries the previous leg's velocity
        # into the next one.
        "Velocity0",
        "Acceleration",
    ):
        field = getattr(sim, name, None)
        if field is not None and hasattr(field, "fill"):
            field.fill(0.0)
    sim.Force.fill(0.0)
    if hasattr(sim, "Ktangent"):
        sim.Ktangent.fill(0.0)
    _set_displacement(sim, np.zeros((int(sim.Displacement.shape[0]), 3)))
    # ``Displacement0`` is NOT optional bookkeeping: the TL corotational rate
    # form reads it through ``getU0`` to build ``dUdt = (D2 - D1)/dt``, so a
    # stale value silently changes every probe's strain increment (measured:
    # the energy-balance residual moves 1.65e-3 -> 5.55e-2 for a stale
    # ``|D0| = 1.06e-5``). Reset it explicitly.
    d0 = getattr(sim, "Displacement0", None)
    if d0 is not None and hasattr(d0, "from_numpy"):
        d0.from_numpy(np.zeros((int(sim.Displacement.shape[0]), 3), dtype=np.float64))


def _commit(sim) -> None:
    """Archive live -> committed exactly like ``MechanicalSubSolver.swap_state``."""
    for cur, old in (
        ("Stress", "Stress0"),
        ("Strain", "Strain0"),
        ("PEEQ", "PEEQ0"),
        ("El_Temp", "El_Temp0"),
    ):
        if getattr(sim, old, None) is not None:
            getattr(sim, old).from_numpy(getattr(sim, cur).to_numpy())


def _build_block(material: dict[str, Any]):
    """Build ONE constitutive block from a raw material dict (ticonstit)."""
    from tifem.Sim_managers.config.schema import MaterialConfig
    from tifem.Sim_managers.factories.material_factory import MaterialFactory

    cfg = MaterialConfig(**material)
    return MaterialFactory.create([cfg], ti_type=ti.f64)[material["id"]]


def _two_groups(mat_a: dict[str, Any], mat_b: dict[str, Any], block_a, block_b):
    """Two host-side groups (block_a on element 0, block_b on element 1)."""
    from tifem.Sim_managers.config.schema import MaterialConfig
    from tifem.Sim_managers.factories.material_factory import build_constitutive_groups

    groups, _cpid = build_constitutive_groups(
        [MaterialConfig(**mat_a), MaterialConfig(**mat_b)],
        np.array([0, 1], dtype=np.int64),
        strain_formulation="small_strain",
        prebuilt={mat_a["id"]: block_a, mat_b["id"]: block_b},
    )
    assert len(groups) == 2, "distinct hardening classes must form two groups"
    groups = sorted(groups, key=lambda g: int(np.min(g.element_ids)))
    np.testing.assert_array_equal(groups[0].element_ids, [0])
    np.testing.assert_array_equal(groups[1].element_ids, [1])
    return groups


def _same_block_groups(block):
    """Two groups over the SAME block - the 'grouping is a numeric no-op' control."""
    from tifem.Sim_managers.factories.material_factory import ConstitutiveGroup

    return [
        ConstitutiveGroup(None, block, np.array([0], dtype=np.int64), (), np.array([0])),
        ConstitutiveGroup(None, block, np.array([1], dtype=np.int64), (), np.array([0])),
    ]


def _make_scratch(sim):
    n = int(sim.Displacement.shape[0])
    return ti.Vector.field(3, dtype=ti.f64, shape=(n,))


def _seed_velocity(sim, v: np.ndarray) -> None:
    """Seed BOTH ``Velocity`` and ``Velocity0``.

    ``ExplicitDynamicStrategy._update_acceleration_velocity`` integrates from
    ``sim.Velocity0`` (v^n), not from ``sim.Velocity``, so writing only the
    latter silently discards the initial condition at the first corrector and
    makes any trajectory assertion vacuous. Seeding both is what
    ``_apply_initial_velocity`` does for a config-provided initial velocity.
    """
    v = np.ascontiguousarray(v, dtype=np.float64)
    sim.Velocity.from_numpy(v)
    sim.Velocity0.from_numpy(v.copy())
    if hasattr(sim, "Acceleration"):
        sim.Acceleration.from_numpy(np.zeros_like(v))


def _ungrouped_tl_op(sim, block=None, *, geometric_stiffness: bool = True):
    """Ungrouped corotational-TL mechanical operator over the full mesh.

    ``_grouped`` stays False; ``_formulation`` / ``_geometric_stiffness`` are
    threaded PRE-JIT exactly as ``FEOperatorFactory.create`` does.
    ``geometric_stiffness=False`` builds the K_geo-free control operator used to
    show that the geometric term is not a no-op.
    """
    from tifem.FE_integrators.FE_integrator_Disp_Plastic import (
        MechanicalIntegrator as PlasticMechanicalIntegrator,
    )
    from tifem.fe_operators.adapters import MechanicalOperatorPartial

    integ = PlasticMechanicalIntegrator(sim)
    integ._formulation = "total_lagrangian"
    integ._geometric_stiffness = bool(geometric_stiffness)
    if block is not None:
        integ._constit = block
    return MechanicalOperatorPartial(sim, integ, formulation="total_lagrangian")


def _grouped_tl_op(sim, groups):
    """Grouped corotational-TL operator over hand-built groups.

    The groups here are not the rig's material domains (one card split in two, or blocks of
    other cards), so the builder is called without the domain bindings and takes its unbound
    path, which checks only that the original element IDs are valid, disjoint and complete.
    """
    from tifem.Sim_managers.factories.operator_factory import (
        build_grouped_mechanical_operator,
    )

    bindings = sim.domain_bindings
    sim.domain_bindings = None
    try:
        op = build_grouped_mechanical_operator(
            sim,
            groups,
            formulation="total_lagrangian",
            geometric_stiffness=True,
        )
    finally:
        sim.domain_bindings = bindings
    for sub in op.group_operators:
        assert sub.integrator._formulation == "total_lagrangian", (
            "the composite must thread the finite-strain formulation onto EVERY "
            "group integrator pre-JIT"
        )
    return op


def _fan_lumped_mass(op, sim) -> np.ndarray:
    """Production grouped mass via ``GroupedMechanicalOperator.compute_lumped_mass``.

    Calls the composite method (per-DOF diagonal), asserts every displacement
    component at a node carries the same scalar mass, and returns one component
    as the nodal mass for the existing analytical / conservation assertions.
    """
    mass_dof = np.asarray(op.compute_lumped_mass(), dtype=np.float64).reshape(-1)
    nnodes = int(sim.Mass.to_numpy().reshape(-1).shape[0])
    assert mass_dof.size % nnodes == 0
    dim = mass_dof.size // nnodes
    mass = mass_dof.reshape(nnodes, dim)
    for d in range(1, dim):
        np.testing.assert_array_equal(mass[:, d], mass[:, 0])
    return mass[:, 0].copy()


def _drive_implicit(op, sim, scratch, *, force_tangent: bool = True):
    """Implicit-dynamic assembly seam: converged tangent + residual + K.u."""
    sim.dt = 1.0
    if force_tangent:
        op.update_operator(state=None, policy={"force": True})
    op.assemble_residual(x=None, state=None, out_r=None)
    stress = sim.Stress.to_numpy().copy()
    f_int = sim.Force.to_numpy().copy()
    scratch.fill(0.0)
    op.apply_A(sim.Displacement, None, scratch)
    return stress, f_int, scratch.to_numpy().copy()


def _drive_explicit_residual(op, sim):
    """Explicit-dynamic seam: local material update + internal force ONLY.

    Mirrors ``ExplicitDynamicStrategy._assemble_internal_forces``: no
    ``update_operator`` and no ``apply_A`` is issued anywhere in this helper.
    """
    sim.dt = 1.0
    op.assemble_residual(x=None, state=None, out_r=None)
    return sim.Stress.to_numpy().copy(), sim.Force.to_numpy().copy()


def _sub_solver(op, mgr, cfg, sim):
    from tifem.Sim_managers.strategies.sub_solvers.mechanical import MechanicalSubSolver

    return MechanicalSubSolver(operator=op, solver_set=mgr.components.solvers, config=cfg, sim=sim)


def _lame(E: float, nu: float) -> tuple[float, float]:
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    return lam, mu


class _RaisingSubOp:
    """A group sub-operator whose constitutive update fails, on every seam."""

    def __init__(self, ndof: int, message: str = "ticonstit constitutive failure"):
        self._ndof = int(ndof)
        self._message = message

    def ndof(self):
        return self._ndof

    def update_operator(self, state, policy=None):
        raise RuntimeError(self._message + " (tangent seam)")

    def assemble_residual(self, x, state, out_r):
        raise RuntimeError(self._message + " (residual seam)")

    def apply_A(self, v, state, out_y):
        raise RuntimeError(self._message + " (matvec seam)")

    def apply_precond(self, r, state, out_z):
        raise RuntimeError(self._message + " (precond seam)")


class TestFiniteStrainDynamics:
    """Implicit and explicit dynamic paths at finite strain (total Lagrangian)."""

    # ------------------------------------------------------------------ #
    # Grouped lumped-mass fan-out.
    # ------------------------------------------------------------------ #
    def test_grouped_lumped_mass_fanout_conserves_total_mass_finite_strain(self):
        """Production ``GroupedMechanicalOperator.compute_lumped_mass`` at finite strain yields the SAME total nodal mass as the ungrouped single-integrator path."""
        from tifem.Sim_managers.factories.operator_factory import GroupedMechanicalOperator

        _mgr, _cfg, sim = _tl_implicit()
        block = sim.Constit
        _reset_state(sim)

        op_grouped = _grouped_tl_op(sim, _same_block_groups(block))
        assert callable(getattr(GroupedMechanicalOperator, "compute_lumped_mass", None))
        assert callable(op_grouped.compute_lumped_mass)
        mass_grouped = _fan_lumped_mass(op_grouped, sim)

        op_ungrouped = _ungrouped_tl_op(sim)
        sim.Mass.fill(0.0)
        op_ungrouped.integrator.lumped_mass_matrix()
        mass_ungrouped = sim.Mass.to_numpy().copy().reshape(-1)

        assert np.all(mass_grouped > 0.0), "every nodal mass must be strictly positive"
        assert np.all(mass_ungrouped > 0.0)
        np.testing.assert_allclose(mass_grouped, mass_ungrouped, rtol=1e-10, atol=0.0)
        _record(
            "grouped-vs-ungrouped nodal lumped mass (rel)",
            _rel_err(mass_grouped, mass_ungrouped),
        )
        np.testing.assert_allclose(mass_grouped.sum(), mass_ungrouped.sum(), rtol=1e-10, atol=0.0)
        # ...and both reproduce the analytic mass of the two-hex block.
        analytic_total = 2.0 * L**3 * RHO_A
        _record(
            "total mass vs analytic rho0*V0 (rel)",
            _rel_err(mass_grouped.sum(), analytic_total),
        )
        np.testing.assert_allclose(mass_grouped.sum(), analytic_total, rtol=1e-12)

        # Total-Lagrangian mass conservation: the lumped mass is rho0*dV0 over
        # the REFERENCE configuration, so it must be invariant to the deformed
        # state. A push-forward bug (integrating over the current configuration)
        # would show up as a J-dependent drift here.
        _set_uniform_strain(sim, _uniaxial_z(0.05))
        mass_deformed = _fan_lumped_mass(op_grouped, sim)
        np.testing.assert_array_equal(
            mass_deformed,
            mass_grouped,
            err_msg=(
                "finite-strain lumped mass must be assembled over the REFERENCE "
                "configuration (rho0 dV0) and therefore be bitwise invariant to "
                "the deformed state"
            ),
        )
        _reset_state(sim)

        # Composite owns mass via compute_lumped_mass; no private .integrator.
        assert not hasattr(op_grouped, "integrator"), (
            "GroupedMechanicalOperator must not expose .integrator; consumers "
            "must use compute_lumped_mass(), not private integrator reach-through."
        )

    def test_grouped_lumped_mass_equals_sum_over_disjoint_groups(self):
        """The fanned nodal mass equals the element-wise sum over the DISJOINT constitutive groups, each contributing with its OWN block density, with the composite owning the single up-front sim.Mass zero."""
        _mgr, _cfg, sim = _tl_implicit()
        _reset_state(sim)

        mat_a = _powerlaw_simp_material(0, 0, E_A, RHO_A)
        mat_b = _powerlaw_model_material(1, 1, E_B, RHO_B)
        block_a = _build_block(mat_a)
        block_b = _build_block(mat_b)
        groups = _two_groups(mat_a, mat_b, block_a, block_b)

        # Force the per-block density fallback (``self._constit``) by removing
        # the per-element density map: a wrong impl binding sim.Constit (the
        # first bulk block) would apply ONE density to every group.
        saved = {}
        for attr in ("rho_by_mat", "mat_id_ti"):
            if hasattr(sim, attr):
                saved[attr] = getattr(sim, attr)
                delattr(sim, attr)
        try:
            op = _grouped_tl_op(sim, groups)
            for sub in op.group_operators:
                assert sub.integrator.has_rho_by_mat is False
            mass = _fan_lumped_mass(op, sim)

            # Analytic HRZ oracle on a regular hex: each element's mass rho*L^3
            # is shared equally by its eight nodes, and the groups are disjoint,
            # so a node's mass is the SUM over the elements that own it.
            m_a = RHO_A * L**3 / 8.0
            m_b = RHO_B * L**3 / 8.0
            expected = np.zeros_like(mass)
            expected[ELEM0_ONLY_NODES] = m_a
            expected[ELEM1_ONLY_NODES] = m_b
            expected[SHARED_NODES] = m_a + m_b
            _record("per-group disjoint mass oracle (rel)", _rel_err(mass, expected))
            np.testing.assert_allclose(mass, expected, rtol=1e-10, atol=0.0)

            # Each group used ITS OWN density (a shared-density bug gives 1.0).
            ratio = float(mass[ELEM0_ONLY_NODES[0]] / mass[ELEM1_ONLY_NODES[0]])
            assert abs(ratio - RHO_A / RHO_B) < 1e-9, (
                f"group lumped mass must use each block's OWN density: {ratio} != {RHO_A / RHO_B}"
            )
            assert abs(ratio - 1.0) > 0.1

            # Shared-buffer ownership: the group kernels ACCUMULATE and never
            # self-zero, so fanning twice without the composite's up-front zero
            # must give exactly 2x. If a group kernel re-zeroed sim.Mass it would
            # instead wipe its siblings and this would not be a clean doubling.
            for sub in op.group_operators:
                sub.integrator.lumped_mass_matrix()
            doubled = sim.Mass.to_numpy().copy().reshape(-1)
            np.testing.assert_allclose(doubled, 2.0 * mass, rtol=1e-12, atol=0.0)
        finally:
            for attr, value in saved.items():
                setattr(sim, attr, value)
        _reset_state(sim)

    def test_implicit_dynamic_accepts_grouped_operator_mass_contract(self):
        """Ungrouped and grouped finite-strain operators both supply physical mass."""
        mgr, cfg, sim = _tl_implicit()
        _reset_state(sim)

        # --- ungrouped finite-strain operator. ---
        op_ungrouped = _ungrouped_tl_op(sim)
        sub = _sub_solver(op_ungrouped, mgr, cfg, sim)
        sub._analysis_type = "implicit_dynamic"
        sub._initialize_implicit()
        physical = np.asarray(sub._lumped_mass, dtype=np.float64)
        n_disp = int(np.asarray(sim.Displacement.to_numpy()).size)
        assert physical.size == n_disp
        assert np.all(physical > 0.0)
        assert not np.allclose(physical, 1.0), (
            "the ungrouped finite-strain implicit path must consume the PHYSICAL "
            "lumped mass, never the np.ones fallback"
        )
        sim.Mass.fill(0.0)
        op_ungrouped.integrator.lumped_mass_matrix()
        nodal = sim.Mass.to_numpy().reshape(-1)
        np.testing.assert_allclose(physical, np.repeat(nodal, 3), rtol=1e-12, atol=0.0)

        # --- grouped finite-strain: production mass contract succeeds. ---
        op_grouped = _grouped_tl_op(sim, _same_block_groups(sim.Constit))
        assert callable(op_grouped.compute_lumped_mass)

        stress_before = sim.Stress.to_numpy().copy()
        peeq_before = sim.PEEQ.to_numpy().copy() if hasattr(sim, "PEEQ") else None

        expected_dof = np.asarray(op_grouped.compute_lumped_mass(), dtype=np.float64).reshape(-1)
        sub_grouped = _sub_solver(op_grouped, mgr, cfg, sim)
        sub_grouped._analysis_type = "implicit_dynamic"
        sub_grouped._initialize_implicit()

        physical_g = np.asarray(sub_grouped._lumped_mass, dtype=np.float64).reshape(-1)
        np.testing.assert_allclose(physical_g, expected_dof, rtol=1e-12, atol=0.0)
        assert physical_g.size == n_disp
        assert np.all(physical_g > 0.0)
        assert not np.allclose(physical_g, 1.0)

        nnodes = int(sim.Mass.to_numpy().reshape(-1).shape[0])
        dim = physical_g.size // nnodes
        nodal_g = physical_g.reshape(nnodes, dim)[:, 0]
        analytic_total = 2.0 * L**3 * RHO_A
        np.testing.assert_allclose(nodal_g.sum(), analytic_total, rtol=1e-12)
        np.testing.assert_allclose(sim.Mass.to_numpy().reshape(-1), nodal_g, rtol=1e-12, atol=0.0)

        if getattr(sub_grouped, "_lumped_mass_ti", None) is not None:
            ti_mass = np.asarray(sub_grouped._lumped_mass_ti.to_numpy(), dtype=np.float64)
            np.testing.assert_allclose(ti_mass.reshape(-1), physical_g, rtol=1e-12, atol=0.0)

        # Mass assembly must not mutate constitutive state.
        np.testing.assert_array_equal(sim.Stress.to_numpy(), stress_before)
        if peeq_before is not None:
            np.testing.assert_array_equal(sim.PEEQ.to_numpy(), peeq_before)
        _reset_state(sim)

    def test_explicit_dynamic_accepts_grouped_operator_mass_contract(self):
        """Explicit strategy accepts grouped finite-strain mass; no tangent work."""
        mgr, _cfg, sim = _tl_explicit()
        _reset_state(sim)
        strategy = mgr.strategy
        strategy.initialize()

        mass = sim.Mass.to_numpy().reshape(-1)
        assert np.all(mass > 0.0), (
            "the real explicit-dynamic strategy must populate a strictly positive "
            "lumped mass on the finite-strain path"
        )
        np.testing.assert_allclose(mass.sum(), 2.0 * L**3 * RHO_A, rtol=1e-12)
        assert callable(strategy._mech_op.compute_lumped_mass)

        # Grouped composite: production mass contract succeeds; no tangent work.
        op_grouped = _grouped_tl_op(sim, _same_block_groups(sim.Constit))
        assert callable(op_grouped.compute_lumped_mass)
        expected_dof = np.asarray(op_grouped.compute_lumped_mass(), dtype=np.float64).reshape(-1)
        analytic_total = 2.0 * L**3 * RHO_A
        nnodes = int(sim.Mass.to_numpy().reshape(-1).shape[0])
        dim = expected_dof.size // nnodes
        expected_nodal = expected_dof.reshape(nnodes, dim)[:, 0]
        np.testing.assert_allclose(expected_nodal.sum(), analytic_total, rtol=1e-12)

        saved_op = strategy._mech_op
        ktangent_before = _ktangent_state(sim)
        counters_before = [dict(sub.stats()) for sub in op_grouped.group_operators]
        strategy._mech_op = op_grouped
        try:
            strategy._compute_lumped_mass()
            mass_dof = np.asarray(strategy._lumped_mass, dtype=np.float64).reshape(-1)
            np.testing.assert_allclose(mass_dof, expected_dof, rtol=1e-12, atol=0.0)
            np.testing.assert_allclose(
                sim.Mass.to_numpy().reshape(-1), expected_nodal, rtol=1e-12, atol=0.0
            )
            _assert_ktangent_equal(_ktangent_state(sim), ktangent_before)
            for sub, before in zip(op_grouped.group_operators, counters_before):
                st = dict(sub.stats())
                assert st["n_operator_updates"] == before["n_operator_updates"]
                assert st["n_matvec_evals"] == before["n_matvec_evals"]

            # Residual-only explicit work through the grouped operator (no Hessian).
            _set_uniform_strain(sim, _uniaxial_z(EPS_PLASTIC_1))
            _drive_explicit_residual(op_grouped, sim)
            _assert_ktangent_equal(_ktangent_state(sim), ktangent_before)
            for sub, before in zip(op_grouped.group_operators, counters_before):
                st = dict(sub.stats())
                assert st["n_operator_updates"] == before["n_operator_updates"]
                assert st["n_matvec_evals"] == before["n_matvec_evals"]
                assert st["n_residual_evals"] > before["n_residual_evals"]
        finally:
            strategy._mech_op = saved_op
        _reset_state(sim)

    # ------------------------------------------------------------------ #
    # Implicit-dynamic finite strain.
    # ------------------------------------------------------------------ #
    def test_newmark_implicit_tangent_jvp_verified_finite_strain(self):
        """The Newmark effective-tangent action K + M/(beta*dt^2) is JVP-consistent with a finite-difference directional derivative of the finite-strain residual, driven through the real ``_implicit_dynamic_projected_jvp`` seam."""
        mgr, cfg, sim = _tl_implicit()
        _reset_state(sim)
        op = _ungrouped_tl_op(sim)
        scratch = _make_scratch(sim)
        rng = np.random.default_rng(8110)
        direction = rng.normal(size=(int(sim.Displacement.shape[0]), 3)) * 1.0e-3 * L
        v = _make_scratch(sim)
        v.from_numpy(np.ascontiguousarray(direction))

        def _fd_gap(ezz: float, h: float, dvec=None, op_=None) -> tuple[float, np.ndarray]:
            op_ = op if op_ is None else op_
            dvec = direction if dvec is None else dvec
            u0 = (
                np.asarray(sim.position.to_numpy(), dtype=np.float64)
                @ _eps_to_grad(_uniaxial_z(ezz)).T
            )
            _reset_state(sim)
            _set_displacement(sim, u0)
            sim.dt = 1.0
            # LIVE-STRESS INVARIANT. Without this residual pass Sim.Stress is
            # still zero from _reset_state, _tl_store_cmat_kernel writes an
            # all-zero _tl_Spk2, and K_geo drops out of apply_A entirely.
            op_.assemble_residual(x=None, state=None, out_r=None)
            op_.update_operator(state=None, policy={"force": True})
            v.from_numpy(np.ascontiguousarray(dvec))
            scratch.fill(0.0)
            op_.apply_A(v, None, scratch)
            kv = scratch.to_numpy().copy()

            def _res(u):
                _set_displacement(sim, u)
                sim.dt = 1.0
                op_.assemble_residual(x=None, state=None, out_r=None)
                return sim.Force.to_numpy().copy()

            fd = (_res(u0 + h * dvec) - _res(u0 - h * dvec)) / (2.0 * h)
            return _rel_err(kv, fd), kv

        # (a) EXACT at the reference configuration.
        gap0, kv0 = _fd_gap(0.0, 1.0e-6)
        _record("TL tangent vs FD at the reference configuration (rel)", gap0)
        assert gap0 < 1.0e-13, (
            f"the finite-strain tangent must be the EXACT linearisation of the "
            f"residual at the reference configuration; got {gap0:.3e}"
        )
        assert np.linalg.norm(kv0) > 0.0

        # (a2) NON-DEGENERACY of the live arm. A probe with |K_geo.v| identically
        #      zero would test the material tangent alone, so this measures that
        #      quantity DIRECTLY (not merely the stress that feeds it):
        #      K_full.v - K_nogeo.v. Since #929 (0be661cf3) geometric_stiffness
        #      also gates the pull-back stress modulus, so the difference is
        #      K_geo plus that modulus (72.96 N on the rig's 2x2x2 HEX8).
        op_nogeo = _ungrouped_tl_op(sim, geometric_stiffness=False)

        def _kv_at(ezz: float, op_):
            _reset_state(sim)
            _set_displacement(
                sim,
                np.asarray(sim.position.to_numpy(), dtype=np.float64)
                @ _eps_to_grad(_uniaxial_z(ezz)).T,
            )
            sim.dt = 1.0
            op_.assemble_residual(x=None, state=None, out_r=None)
            sig_max = float(np.abs(sim.Stress.to_numpy()).max())
            op_.update_operator(state=None, policy={"force": True})
            v.from_numpy(np.ascontiguousarray(direction))
            scratch.fill(0.0)
            op_.apply_A(v, None, scratch)
            return scratch.to_numpy().copy(), sig_max

        kv_full, sig_ref = _kv_at(4.0e-4, op)
        kv_nogeo, _ = _kv_at(4.0e-4, op_nogeo)
        kgeo_v = float(np.abs(kv_full - kv_nogeo).max())
        _record("live |K_geo.v| (N)", kgeo_v)
        _record("|K_geo.v| / |K.v| on the random direction", kgeo_v / np.abs(kv_full).max())
        assert kgeo_v > 0.0, (
            "the geometric-stiffness term must be LIVE: |K_geo.v| = "
            f"|K_full.v - K_nogeo.v| = {kgeo_v:.3e} N. Zero here means the probe "
            "is testing the material tangent alone"
        )
        assert sig_ref > 1.0e6, (
            f"the geometric term must be fed a non-zero stress; |Stress|max = {sig_ref:.3e} Pa"
        )

        # (b) FIRST-ORDER decay in the strain magnitude, over a full decade sweep.
        strains = (4.0e-4, 4.0e-5, 4.0e-6)
        gaps = [_fd_gap(e, 1.0e-6)[0] for e in strains]
        for e, g in zip(strains, gaps, strict=True):
            _record(f"TL tangent vs FD gap at e_zz={e:.0e} (rel)", g)
        constants = [g / e for e, g in zip(strains, gaps, strict=True)]
        spread = max(constants) / min(constants) - 1.0
        _record("TL tangent first-order constant C spread over a decade", spread)
        assert spread < 1.0e-3, (
            "the finite-strain tangent gap must decay cleanly at FIRST order in "
            f"the strain (C = gap/||eps|| constant); C = {constants}, spread "
            f"{spread:.3e}"
        )
        _record("TL tangent first-order constant C (live K_geo)", constants[0])
        # The rig's HEX8 uses the default 2x2x2 rule. With K_geo and the symmetric
        # pull-back stress modulus of #929 (L493) live, C = 0.1685 on that rule, the
        # midpoint rate reaching the return map unrotated (lesson L20261114-0qf7).
        assert 0.165 < constants[0] < 0.172, (
            f"the first-order constant of the 2x2x2 HEX8 with K_geo and the symmetric "
            f"pull-back stress modulus live is C = 0.1685; got {constants[0]:.4f}. A "
            "value far outside the band means the pull-back modulus or K_geo is missing "
            "or the exact unsymmetric pull-back is assembled (_tl_tangent_symmetric=False)"
        )

        # (c) The gap is INDEPENDENT of the FD step, proving it is linearisation
        #     truncation and not finite-difference noise.
        h_gaps = [_fd_gap(4.0e-4, h)[0] for h in (1.0e-5, 1.0e-6, 1.0e-7)]
        h_spread = max(h_gaps) / min(h_gaps) - 1.0
        _record("TL tangent FD-step independence spread", h_spread)
        assert h_spread < 1.0e-4, f"the tangent/FD gap must not depend on the FD step; got {h_gaps}"

        # (c2) WHAT THE RESIDUAL GAP SCALES WITH. The gap is not merely
        #      proportional to strain - it tracks ||sigma||/E, the magnitude of
        #      what the assembly still leaves out: the symmetrisation of the
        #      pull-back stress modulus (#929) plus the DELIBERATELY omitted spin
        #      and midpoint-commutator terms (issue #333;
        #      tests/unit/elements/test_tl_corotational_implicit_plastic_route.py
        #      documents "an FD mismatch of order ||sigma||/E is expected").
        #      On the rig's 2x2x2 HEX8 the ratio gap / (||sigma||/E) is 0.1286,
        #      constant across a two-decade sweep.
        ratios = []
        for e in strains:
            _kv, sig_e = _kv_at(e, op)
            ratios.append(_fd_gap(e, 1.0e-6)[0] / (sig_e / E_A))
        ratio_spread = max(ratios) / min(ratios) - 1.0
        _record("gap / (||sigma||/E) ratio", ratios[0])
        _record("gap / (||sigma||/E) spread over a decade", ratio_spread)
        assert ratio_spread < 1.0e-3, (
            "the FD gap must track ||sigma||/E with a constant of proportionality "
            f"(the documented K_spin-omission magnitude); ratios {ratios}, spread "
            f"{ratio_spread:.3e}"
        )
        assert 0.123 < ratios[0] < 0.135, (
            f"the gap/(||sigma||/E) ratio of the 2x2x2 HEX8 is 0.1286; got {ratios[0]:.4f}"
        )

        # (d) K_geo CONTROL #1 - the geometric term (with the pull-back modulus it
        #     gates) measurably changes the first-order constant. A
        #     geometric_stiffness=False assembly lands on C = 1.172 on the 2x2x2
        #     HEX8.
        c_nogeo = _fd_gap(4.0e-4, 1.0e-6, op_=op_nogeo)[0] / 4.0e-4
        _record("TL first-order constant C without K_geo", c_nogeo)
        assert 1.13 < c_nogeo < 1.21, (
            f"the K_geo-free control must land on C = 1.172; got {c_nogeo:.4f}"
        )
        assert abs(constants[0] - c_nogeo) / c_nogeo > 0.4, (
            "the geometric-stiffness term must measurably change the tangent; "
            f"C_geo={constants[0]:.4f} vs C_nogeo={c_nogeo:.4f}"
        )

        # (e) K_geo CONTROL #2 - on a PURE-ROTATION direction (an infinitesimal
        #     rigid-rotation field, the mode K_geo exists to represent) the
        #     geometric term is the whole FD agreement: gap 2.5e-7 with it, 1.2 without.
        omega = np.array([0.3, -0.5, 0.8], dtype=np.float64)
        omega = omega / np.linalg.norm(omega) * 1.0e-3
        X_ref = np.asarray(sim.position.to_numpy(), dtype=np.float64)
        dir_rot = np.cross(np.tile(omega, (X_ref.shape[0], 1)), X_ref)
        rot_geo = _fd_gap(4.0e-4, 1.0e-6, dvec=dir_rot)[0]
        rot_nogeo = _fd_gap(4.0e-4, 1.0e-6, dvec=dir_rot, op_=op_nogeo)[0]
        _record("pure-rotation FD gap, K_geo live (rel)", rot_geo)
        _record("pure-rotation FD gap, K_geo deleted (rel)", rot_nogeo)
        assert rot_nogeo / rot_geo > 4.0, (
            "on a pure-rotation direction the geometric term must dominate the "
            f"FD agreement; got K_geo-live {rot_geo:.3e} vs K_geo-free "
            f"{rot_nogeo:.3e} (ratio {rot_nogeo / rot_geo:.2f})"
        )

        _reset_state(sim)
        u0 = (
            np.asarray(sim.position.to_numpy(), dtype=np.float64)
            @ _eps_to_grad(_uniaxial_z(EPS_ELASTIC)).T
        )

        # (f) The Newmark effective action really is K.v + M.v/(beta dt^2),
        #     computed through the production JVP seam. ``v`` is re-seeded because
        #     the K_geo controls above reuse it for the pure-rotation direction.
        v.from_numpy(np.ascontiguousarray(direction))
        _set_displacement(sim, u0)
        sim.dt = 1.0
        op.assemble_residual(x=None, state=None, out_r=None)
        op.update_operator(state=None, policy={"force": True})
        sim.Mass.fill(0.0)
        op.integrator.lumped_mass_matrix()
        nodal_mass = sim.Mass.to_numpy().copy().reshape(-1)
        assert np.all(nodal_mass > 0.0)

        sub = _sub_solver(op, mgr, cfg, sim)
        sub._set_lumped_mass(np.repeat(nodal_mass, 3))
        # dt of the order of the CFL step for this mesh (2.6e-6 s), so the
        # inertia term genuinely dominates and the comparison discriminates.
        beta, dt = 0.25, 1.0e-6
        inv_beta_dt2 = 1.0 / (beta * dt * dt)
        out = _make_scratch(sim)
        out.fill(0.0)
        sub._implicit_dynamic_projected_jvp(
            out, v, inv_beta_dt2=inv_beta_dt2, mass=sub._lumped_mass_ti, constraints=None
        )
        scratch.fill(0.0)
        op.apply_A(v, None, scratch)
        kv_ref = scratch.to_numpy().copy()
        expected = kv_ref + inv_beta_dt2 * nodal_mass[:, None] * v.to_numpy()
        jvp_err = _rel_err(out.to_numpy(), expected)
        _record("Newmark K_eff.v vs K.v + M.v/(beta dt^2) (rel)", jvp_err)
        assert jvp_err < 1.0e-12, (
            f"K_eff.v must equal K.v + M.v/(beta dt^2) exactly; got {jvp_err:.3e}"
        )
        # The inertia term is non-trivial at this dt (so the check discriminates).
        assert np.linalg.norm(out.to_numpy() - kv_ref) / np.linalg.norm(kv_ref) > 1.0

        # (c) Frame indifference / momentum consistency: a rigid translation is a
        #     zero-energy mode of the finite-strain assembly, so K.v vanishes and
        #     the whole effective action is pure inertia - the property the
        #     momentum balance in this suite relies on.
        rigid = _make_scratch(sim)
        rigid.from_numpy(np.tile(np.array([1.0e-6, -2.0e-6, 3.0e-6]), (u0.shape[0], 1)))
        scratch.fill(0.0)
        op.apply_A(rigid, None, scratch)
        k_rigid = scratch.to_numpy()
        rigid_err = float(np.abs(k_rigid).max() / max(np.abs(kv_ref).max(), 1e-300))
        _record("rigid-translation K.v residual (rel to K.v scale)", rigid_err)
        assert rigid_err < 1.0e-9, (
            "a rigid translation must be a zero-energy mode of the finite-strain "
            f"tangent; got {rigid_err:.3e}"
        )
        _reset_state(sim)

    def test_implicit_dynamic_finite_strain_uses_committed_history(self):
        """The finite-strain implicit tangent is reassembled from the COMMITTED archive (Stress0/Strain0/PEEQ0 plus the finite-strain deformation history), never the live in-iteration fields, and that the archive advances across an accepted step."""
        _mgr, _cfg, sim = _tl_implicit()
        _reset_state(sim)
        op = _ungrouped_tl_op(sim)
        scratch = _make_scratch(sim)
        assert sim.PEEQ0 is not None and sim.Stress0 is not None
        eps = _uniaxial_z(EPS_PLASTIC_1)

        def _poison(live_stress: float, live_peeq: float) -> None:
            _reset_state(sim)
            sim.Stress0.from_numpy(np.full(sim.Stress0.to_numpy().shape, 3.0e7))
            sim.PEEQ0.from_numpy(np.full(sim.PEEQ0.to_numpy().shape, 1.0e-3))
            sim.Stress.from_numpy(np.full(sim.Stress.to_numpy().shape, live_stress))
            sim.PEEQ.from_numpy(np.full(sim.PEEQ.to_numpy().shape, live_peeq))
            _set_uniform_strain(sim, eps)
            sim.dt = 1.0

        def _assemble_with_live(live_stress: float, live_peeq: float):
            _poison(live_stress, live_peeq)
            op.assemble_residual(x=None, state=None, out_r=None)
            stress = sim.Stress.to_numpy().copy()
            f_int = sim.Force.to_numpy().copy()
            op.update_operator(state=None, policy={"force": True})
            scratch.fill(0.0)
            op.apply_A(sim.Displacement, None, scratch)
            return stress, f_int, scratch.to_numpy().copy()

        stress_clean, f_clean, ku_clean = _assemble_with_live(0.0, 0.0)
        stress_poison, f_poison, ku_poison = _assemble_with_live(1.0e12, 0.5)
        np.testing.assert_array_equal(
            stress_clean,
            stress_poison,
            err_msg=(
                "the finite-strain converged stress must be INVARIANT to the live "
                "Stress/PEEQ fields - reading them as the return-map base is the "
                "live-vs-committed history bug this pins"
            ),
        )
        np.testing.assert_array_equal(f_clean, f_poison)
        np.testing.assert_array_equal(ku_clean, ku_poison)

        # ...and it IS a function of the committed archive (same drive order).
        _poison(0.0, 0.0)
        sim.Stress0.from_numpy(np.full(sim.Stress0.to_numpy().shape, 9.0e7))
        op.assemble_residual(x=None, state=None, out_r=None)
        stress_other = sim.Stress.to_numpy().copy()
        op.update_operator(state=None, policy={"force": True})
        scratch.fill(0.0)
        op.apply_A(sim.Displacement, None, scratch)
        ku_other = scratch.to_numpy().copy()
        sens_stress = _rel_err(stress_other, stress_clean)
        sens_tangent = _rel_err(ku_other, ku_clean)
        _record("committed-archive sensitivity, stress (rel)", sens_stress)
        _record("committed-archive sensitivity, tangent action (rel)", sens_tangent)
        assert sens_stress > 1.0e-3, (
            "the converged finite-strain stress must depend on the committed Stress0 archive"
        )
        assert sens_tangent > 1.0e-6, (
            "the finite-strain tangent action must depend on the committed archive"
        )

        # --- the invariance above is NOT vacuous: the total-Lagrangian tangent
        #     really does consume the current stress state, through the geometric
        #     stiffness. Poison Stress AFTER the residual has produced the
        #     converged value and BEFORE update_operator, and K changes. This is
        #     why the live-stress invariant is load bearing. NOTE this is exactly
        #     the state production leaves K_geo in: it refreshes the tangent
        #     BEFORE the residual, so K_geo is linearised about the previous
        #     iterate's stress (see the ordering note in this docstring).
        _poison(0.0, 0.0)
        op.assemble_residual(x=None, state=None, out_r=None)
        sim.Stress.from_numpy(np.full(sim.Stress.to_numpy().shape, 5.0e11))
        op.update_operator(state=None, policy={"force": True})
        scratch.fill(0.0)
        op.apply_A(sim.Displacement, None, scratch)
        ku_geo = scratch.to_numpy().copy()
        geo_sens = _rel_err(ku_geo, ku_clean)
        _record("TL geometric-stiffness sensitivity to the stress state (rel)", geo_sens)
        assert geo_sens > 1.0e-3, (
            "the finite-strain tangent must depend on the CURRENT converged stress "
            "through the geometric-stiffness term; if it does not, the live-field "
            "invariance asserted above is vacuous"
        )

        # --- persistent history: commit step 1, drive a larger step 2. ---
        _reset_state(sim)
        _set_uniform_strain(sim, eps)
        _drive_implicit(op, sim, scratch)
        peeq_1 = float(sim.PEEQ.to_numpy().max())
        _commit(sim)
        stress0_committed = sim.Stress0.to_numpy().copy()
        _set_uniform_strain(sim, _uniaxial_z(EPS_PLASTIC_2))
        _drive_implicit(op, sim, scratch)
        peeq_2 = float(sim.PEEQ.to_numpy().max())
        assert peeq_2 > peeq_1 > 0.0, (
            "PEEQ must grow monotonically across accepted implicit-dynamic finite-strain steps"
        )
        assert np.linalg.norm(stress0_committed) > 1e-12
        _reset_state(sim)

    # ------------------------------------------------------------------ #
    # Explicit-dynamic finite strain.
    # ------------------------------------------------------------------ #
    def test_explicit_central_difference_stable_at_cfl_respecting_step(self):
        """The explicit central-difference update is stable over a multi-step finite-strain trajectory at a CFL-respecting dt."""
        mgr, _cfg, sim = _manager(
            "tl_explicit_longtotal",
            [_powerlaw_simp_material(0, 0, E_A, RHO_A)],
            analysis_type="explicit_dynamic",
            explicit_total=1.0,
        )
        _reset_state(sim)
        strategy = mgr.strategy
        strategy.initialize()
        dt_crit = strategy._compute_cfl_dt()
        assert dt_crit > 0.0

        mass = sim.Mass.to_numpy().reshape(-1).copy()
        v0 = np.zeros((int(sim.Velocity.shape[0]), 3))
        v0[:, 2] = -40.0
        v0[:, 0] = 12.0
        _seed_velocity(sim, v0)
        strategy._dt_base = 0.5 * dt_crit

        def _kinetic() -> float:
            vel = sim.Velocity.to_numpy()
            return 0.5 * float(np.sum(mass[:, None] * vel * vel))

        ke0 = _kinetic()
        history = []
        n_steps = 200
        for _ in range(n_steps):
            result = strategy._step()
            assert result.converged
            assert 0.0 < result.dt <= dt_crit, (
                f"the strategy took dt={result.dt:.3e} above the CFL limit {dt_crit:.3e}"
            )
            u = sim.Displacement.to_numpy()
            vel = sim.Velocity.to_numpy()
            assert np.isfinite(u).all() and np.isfinite(vel).all(), (
                "explicit finite-strain trajectory produced a non-finite state"
            )
            history.append((float(np.abs(u).max()), _kinetic()))

        u_max = max(h[0] for h in history)
        ke_max = max(h[1] for h in history)
        # The trajectory really did develop: the wave crosses the two-element
        # bar many times over 200 * 0.5 * dt_crit, so this is not a quiet run.
        lam, mu = _lame(E_A, NU)
        c_p = float(np.sqrt((lam + 2.0 * mu) / RHO_A))
        transits = n_steps * (0.5 * dt_crit) * c_p / (2.0 * L)
        assert transits > 1.0, (
            f"the stability probe must span at least one wave transit of the bar; "
            f"got {transits:.2f}"
        )
        assert u_max > 1.0e-9, "the stability probe produced no motion at all"
        # Bounded: a constrained bar started at 40 m/s cannot travel further than
        # one element edge, and the kinetic energy of a conservative
        # central-difference update cannot amplify above its initial value.
        assert u_max < L, f"displacement grew to {u_max:.3e} m (> one element edge)"
        growth = ke_max / max(ke0, 1e-300)
        _record("explicit CFL-respecting kinetic-energy growth factor", growth)
        assert growth < 1.05, (
            f"kinetic energy amplified by {growth:.4f}x at a CFL-respecting dt - "
            "the central-difference update is not stable"
        )
        _reset_state(sim)

    def test_critical_timestep_from_finite_strain_wave_speed(self):
        """The critical timestep is computed from the FINITE-STRAIN wave speed (dt_crit = cfl_factor * h_min / c_max with c_max from the current configuration), not from a small-strain-only estimate."""
        mgr, _cfg, sim = _tl_explicit()
        _reset_state(sim)
        strategy = mgr.strategy
        strategy.initialize()

        lam, mu = _lame(E_A, NU)
        c_p = np.sqrt((lam + 2.0 * mu) / RHO_A)
        h_min = strategy._estimate_min_element_length(sim)
        np.testing.assert_allclose(h_min, L, rtol=1e-12)
        # The CFL factor is pinned to the CONFIG literal, not read back off the
        # strategy: sourcing it from ``strategy._cfl_factor`` on both sides makes
        # that leg of the oracle self-referential, and a strategy that silently
        # fell back to its hardcoded 0.8 default (a 33% larger dt, a real
        # stability regression) would survive.
        cfl_cfg = float(_cfg.solver.time.cfl_factor)
        assert cfl_cfg == 0.6, "this rig's config declares cfl_factor: 0.6"
        assert strategy._cfl_factor == cfl_cfg, (
            f"the strategy must consume the CONFIG cfl_factor {cfl_cfg}; got "
            f"{strategy._cfl_factor} (a fallback to the hardcoded default would "
            "silently enlarge every explicit time step)"
        )
        dt_oracle = cfl_cfg * h_min / c_p
        dt_crit = strategy._compute_cfl_dt()
        err = _rel_err(dt_crit, dt_oracle)
        _record("dt_crit vs independent wave-speed oracle (rel)", err)
        np.testing.assert_allclose(dt_crit, dt_oracle, rtol=1e-12)

        # Scaling: c ~ sqrt((lam + 2 mu)/rho), so dt ~ sqrt(rho) and ~ 1/sqrt(E).
        def _c(E, rho):
            return strategy._estimate_material_wave_speed(SimpleNamespace(E=E, nu=NU, rho=rho))

        np.testing.assert_allclose(_c(E_A, RHO_A), c_p, rtol=1e-12)
        np.testing.assert_allclose(_c(E_A, 4.0 * RHO_A), c_p / 2.0, rtol=1e-12)
        np.testing.assert_allclose(_c(4.0 * E_A, RHO_A), 2.0 * c_p, rtol=1e-12)

        # --- dt > dt_crit is demonstrably unstable on the SAME finite-strain rig.
        # A dedicated config is needed because ``_resolve_explicit_dt`` clamps the
        # step to the REMAINING simulation time, so a rig whose ``solver.time.total``
        # is itself smaller than the inflated dt can never actually take it - which
        # would make this demonstration silently vacuous.
        mgr_u, _cfg_u, sim_u = _manager(
            "tl_explicit_longtotal",
            [_powerlaw_simp_material(0, 0, E_A, RHO_A)],
            analysis_type="explicit_dynamic",
            explicit_total=1.0,
        )
        strategy_u = mgr_u.strategy
        v0 = np.zeros((int(sim_u.Velocity.shape[0]), 3))
        v0[:, 2] = -40.0

        def _run(dt_base: float, n_steps: int, *, deformed_cfl_guard: bool = False) -> float:
            _reset_state(sim_u)
            strategy_u.initialize()
            _seed_velocity(sim_u, v0)
            strategy_u._dt_base = float(dt_base)
            if not deformed_cfl_guard:
                # The TL deformed-mesh CFL refresh (``_refresh_deformed_cfl``) clamps a
                # running dt above the stability limit back down at step 0; switch it
                # off so the forced dt is the dt actually taken.
                strategy_u._cfl_h0 = None
            worst = 0.0
            for _ in range(n_steps):
                strategy_u._step()
                u = np.abs(sim_u.Displacement.to_numpy())
                if not np.isfinite(u).all():
                    return float("inf")
                worst = max(worst, float(u.max()))
                if worst > 1.0e3 * L:
                    break
            return worst

        stable_amp = _run(0.5 * dt_crit, 60)
        unstable_amp = _run(20.0 * dt_crit, 60)
        _record("explicit dt>dt_crit blow-up amplification", unstable_amp / max(stable_amp, 1e-300))
        assert stable_amp < L, (
            f"the control run below dt_crit must stay bounded; reached {stable_amp:.3e} m"
        )
        assert unstable_amp > 1.0e3 * stable_amp, (
            "a deliberately inflated dt = 20 * dt_crit must destabilise the "
            f"explicit finite-strain central-difference update; stable {stable_amp:.3e} m "
            f"vs inflated {unstable_amp:.3e} m - the CFL gate is not discriminating"
        )
        # With the deformed-mesh CFL guard live, the same inflated dt is pulled back to
        # the stability limit and the run stays bounded.
        guarded_amp = _run(20.0 * dt_crit, 60, deformed_cfl_guard=True)
        assert guarded_amp < L, (
            "the deformed-mesh CFL guard must clamp an inflated dt = 20 * dt_crit; "
            f"reached {guarded_amp:.3e} m"
        )
        _reset_state(sim_u)
        _reset_state(sim)
        strategy.initialize()

    def test_explicit_finite_strain_path_performs_no_tangent_or_hessian_work(self):
        """The explicit finite-strain path assembles NO tangent/Hessian."""
        from tifem.fe_operators.adapters import MechanicalOperatorPartial

        mgr, _cfg, sim = _tl_explicit()
        _reset_state(sim)
        mech_op = mgr.components.fe_operators["mechanical"]
        assert isinstance(mech_op, MechanicalOperatorPartial)
        assert mech_op.integrator._formulation == "total_lagrangian"

        stats_before = dict(mech_op.stats())
        ktangent_before = _ktangent_state(sim)
        assert ktangent_before is None or np.all(ktangent_before == 0.0), (
            "Ktangent must start unassembled"
        )

        strategy = mgr.strategy
        strategy.initialize()
        for _ in range(5):
            assert strategy._step().converged

        ktangent_after = _ktangent_state(sim)
        _assert_ktangent_equal(
            ktangent_after,
            ktangent_before,
            err_msg=(
                "the explicit-dynamic finite-strain path must NEVER assemble a "
                "tangent/Hessian - sim.Ktangent must stay exactly zero across the "
                "CFL / predictor-corrector / lumped-mass / BC machinery"
            ),
        )
        stats_after = dict(mech_op.stats())
        assert stats_after["n_operator_updates"] == stats_before["n_operator_updates"] == 0
        assert stats_after["n_matvec_evals"] == stats_before["n_matvec_evals"] == 0
        assert stats_after["n_residual_evals"] >= 5

        # The zero-Ktangent check is discriminating, not vacuous: a mutant
        # explicit path that invoked the tangent seam DOES assemble a non-zero
        # Ktangent and DOES bump the counters.
        # Explicit dynamics allocates no Ktangent at all (allocation_route), which is the
        # structural form of the same guarantee.
        if ktangent_before is None:
            assert not mgr.fields.has_field("Ktangent")
        else:
            mech_op.update_operator(state=None, policy={"force": True})
            assert np.any(sim.Ktangent.to_numpy() != 0.0), (
                "forcing the tangent path must observably assemble Ktangent, "
                "confirming the zero-Ktangent assertion above discriminates"
            )
            assert dict(mech_op.stats())["n_operator_updates"] == 1

        # Same contract on a GROUPED finite-strain composite driven exactly as
        # the explicit strategy drives it (residual only).
        _reset_state(sim)
        op_grouped = _grouped_tl_op(sim, _same_block_groups(sim.Constit))
        _fan_lumped_mass(op_grouped, sim)
        _set_uniform_strain(sim, _uniaxial_z(EPS_PLASTIC_1))
        _drive_explicit_residual(op_grouped, sim)
        _assert_ktangent_equal(
            _ktangent_state(sim),
            None if ktangent_before is None else np.zeros_like(ktangent_before),
            err_msg="grouped explicit finite-strain residual must not touch Ktangent",
        )
        for sub in op_grouped.group_operators:
            assert sub.stats()["n_operator_updates"] == 0
            assert sub.stats()["n_matvec_evals"] == 0
        _reset_state(sim)

    def test_momentum_and_energy_balance_across_multistep_trajectory(self):
        """Linear momentum and the energy balance (kinetic + internal vs external work) close across a multi-step finite-strain trajectory on BOTH dynamic paths."""
        mgr, _cfg, sim = _manager(
            "tl_explicit_free",
            [_powerlaw_simp_material(0, 0, E_A, RHO_A)],
            analysis_type="explicit_dynamic",
            dirichlet=False,
            explicit_total=1.0,
        )
        _reset_state(sim)
        strategy = mgr.strategy
        strategy.initialize()
        mass = sim.Mass.to_numpy().reshape(-1).copy()
        assert np.all(mass > 0.0)

        # --- explicit path: unconstrained rigid translation. With no external
        #     load and no Dirichlet reaction, the internal force of a rigid
        #     motion vanishes, so linear momentum sum(m*v) is conserved exactly
        #     and the kinetic energy is constant.
        v_rigid = np.tile(np.array([3.0, -5.0, 7.0]), (int(sim.Velocity.shape[0]), 1))
        _seed_velocity(sim, v_rigid)
        p0 = (mass[:, None] * sim.Velocity.to_numpy()).sum(axis=0)
        ke0 = 0.5 * float(np.sum(mass[:, None] * v_rigid * v_rigid))
        for _ in range(12):
            assert strategy._step().converged
        vel = sim.Velocity.to_numpy()
        p1 = (mass[:, None] * vel).sum(axis=0)
        ke1 = 0.5 * float(np.sum(mass[:, None] * vel * vel))
        mom_err = float(np.abs(p1 - p0).max() / max(np.abs(p0).max(), 1e-300))
        _record("explicit linear-momentum drift over 12 steps (rel)", mom_err)
        assert mom_err < 1.0e-12, (
            f"linear momentum must be conserved on a traction-free finite-strain "
            f"trajectory; drifted by {mom_err:.3e}"
        )
        ke_err = abs(ke1 - ke0) / max(ke0, 1e-300)
        _record("explicit kinetic-energy drift on a rigid mode (rel)", ke_err)
        assert ke_err < 1.0e-12, (
            f"kinetic energy must be constant on a rigid-translation trajectory; "
            f"drifted by {ke_err:.3e}"
        )
        # ...and the internal force stayed at machine zero throughout (the
        # frame-indifference property the momentum statement rests on).
        f_scale = float(np.abs(sim.Force.to_numpy()).max())
        _record("explicit rigid-mode internal force (N)", f_scale)
        assert f_scale < 1.0e-6, (
            f"a rigid finite-strain motion must generate no internal force; got {f_scale:.3e} N"
        )

        # --- explicit path, ENERGY BALANCE on a genuinely DEFORMING trajectory.
        #     The rigid leg above cannot see an error in the MAGNITUDE of the
        #     acceleration (f_int == 0 there). This leg drives a real stretching
        #     mode and closes KE + W_int against E_0, which is sensitive to that
        #     magnitude.
        _reset_state(sim)
        # ``_reset_state``'s OLD-STATE contract, pinned directly. A stale
        # ``Displacement0`` feeds the TL corotational rate through ``getU0``
        # (``dUdt = (D2 - D1)/dt``) and a stale ``Velocity0`` is what the
        # explicit corrector integrates v^n from. A stale ``|D0| = 1.06e-5``
        # moves this residual 1.65e-3 -> 5.55e-2 (11x over threshold); assert
        # the invariant directly rather than rely on the preceding leg's residue.
        for _old_name in ("Displacement0", "Velocity0"):
            _old = getattr(sim, _old_name, None)
            if _old is not None and hasattr(_old, "to_numpy"):
                _stale = float(np.abs(_old.to_numpy()).max())
                assert _stale == 0.0, (
                    f"_reset_state must zero sim.{_old_name} before a trajectory "
                    f"leg; found |{_old_name}|max = {_stale:.3e}, which silently "
                    "changes the strain increment / initial velocity every probe "
                    "below sees"
                )
        strategy.initialize()
        dt_crit = strategy._compute_cfl_dt()
        # dt well below the CFL limit: the central-difference energy error is
        # O(dt^2) and must be pushed clear of the O(1) systematic error a wrong
        # force->acceleration map produces, so the balance discriminates.
        strategy._dt_base = 0.1 * dt_crit
        X_ref = np.asarray(sim.position.to_numpy(), dtype=np.float64)
        x_mid = 0.5 * (X_ref[:, 0].max() + X_ref[:, 0].min())
        v_stretch = np.zeros_like(X_ref)
        v_stretch[:, 0] = 181.0 * (X_ref[:, 0] - x_mid)
        _seed_velocity(sim, v_stretch)

        def _ke() -> float:
            vv = sim.Velocity.to_numpy()
            return 0.5 * float(np.sum(mass[:, None] * vv * vv))

        e0 = _ke()
        assert e0 > 0.0
        u_prev = sim.Displacement.to_numpy().copy()
        f_prev = sim.Force.to_numpy().copy()
        w_int = 0.0
        worst_residual = 0.0
        swing = 0.0
        for _ in range(100):
            assert strategy._step().converged
            u_now = sim.Displacement.to_numpy().copy()
            f_now = sim.Force.to_numpy().copy()
            # Trapezoidal increment of the work done by the internal force.
            w_int += float(np.sum(0.5 * (f_prev + f_now) * (u_now - u_prev)))
            u_prev, f_prev = u_now, f_now
            worst_residual = max(worst_residual, abs(_ke() + w_int - e0) / e0)
            swing = max(swing, abs(w_int) / e0)

        # The trajectory really exchanges energy (otherwise the balance is
        # vacuous), and stays elastic so there is no plastic dissipation term.
        _record("explicit energy exchanged KE <-> W_int (fraction of E0)", swing)
        assert swing > 0.05, (
            f"the energy-balance probe must actually exchange kinetic and internal "
            f"energy; only {swing:.3e} of E0 was exchanged"
        )
        assert float(sim.PEEQ.to_numpy().max()) == 0.0, (
            "the energy-balance probe must stay elastic; plastic dissipation would "
            "invalidate the conservative KE + W_int balance"
        )
        _record("explicit energy-balance residual |KE+W_int-E0|/E0", worst_residual)
        # MEASURED 1.653e-3 at dt = 0.1 dt_crit, and 4.622e-2 at dt = 0.5 dt_crit
        # - a factor 28 for a 5x step change, i.e. the expected O(dt^2), which is
        # what makes this a convergent estimator rather than a fitted number. The
        # band sits ~3x above the clean value and ~30x below the ~5% systematic
        # offset a wrong force->acceleration map produces.
        assert worst_residual < 5.0e-3, (
            f"the explicit finite-strain energy balance must close; worst residual "
            f"{worst_residual:.3e}"
        )

        # --- implicit path: the same balance through the Newmark seam. The
        #     effective operator applied to a rigid translation must be pure
        #     inertia, i.e. momentum-consistent: K_eff.v == M.v/(beta dt^2).
        _mgr_i, cfg_i, sim_i = _tl_implicit()
        _reset_state(sim_i)
        op = _ungrouped_tl_op(sim_i)
        # ``sim.dt`` is plumbed by the strategies in production; this test drives
        # the seam directly, so it must set it or the rate-aware constitutive
        # call raises at kernel build (this test is run standalone in CI).
        sim_i.dt = 5.0e-7
        op.assemble_residual(x=None, state=None, out_r=None)
        op.update_operator(state=None, policy={"force": True})
        sim_i.Mass.fill(0.0)
        op.integrator.lumped_mass_matrix()
        nodal = sim_i.Mass.to_numpy().reshape(-1).copy()
        sub = _sub_solver(op, _mgr_i, cfg_i, sim_i)
        sub._set_lumped_mass(np.repeat(nodal, 3))
        v = _make_scratch(sim_i)
        v.from_numpy(np.tile(np.array([1.0e-6, -2.0e-6, 3.0e-6]), (nodal.size, 1)))
        beta, dt = 0.25, 1.0e-6
        inv_beta_dt2 = 1.0 / (beta * dt * dt)
        out = _make_scratch(sim_i)
        out.fill(0.0)
        sub._implicit_dynamic_projected_jvp(
            out, v, inv_beta_dt2=inv_beta_dt2, mass=sub._lumped_mass_ti, constraints=None
        )
        inertia = inv_beta_dt2 * nodal[:, None] * v.to_numpy()
        imp_err = _rel_err(out.to_numpy(), inertia)
        _record("implicit Newmark rigid-mode momentum consistency (rel)", imp_err)
        assert imp_err < 1.0e-9, (
            "the Newmark effective operator applied to a rigid finite-strain "
            f"translation must be pure inertia; got {imp_err:.3e}"
        )
        _reset_state(sim)
        _reset_state(sim_i)

    # ------------------------------------------------------------------ #
    # Finite-strain PF composition with both dynamic paths.
    # ------------------------------------------------------------------ #
    def test_finite_strain_pf_composes_with_implicit_dynamic(self):
        """finite-strain phase-field degradation composes with the implicit-dynamic finite-strain path."""
        mgr_pf, cfg_pf, sim_pf = _manager(
            "pf_qs_tl",
            [_pf_material()],
            analysis_type="quasi_static",
            damage={
                "enabled": True,
                "model": "phase_field",
                "coupling": "staggered",
                "pf_type": "spall",
                "solver_approach": "history",
                "pf_viscosity": 0.0,
            },
        )

        # --- (a) production refusal, pinned. The combination is rejected while
        # the manager is built (the supported-combination gate), NOT by the
        # schema, so the raise is asserted at the real construction site.
        from tifem.Sim_managers.unified_manager import UnifiedSimManager

        refused_cfg = _build_config(
            _MESH_DIR / "two_hex.inp",
            [_pf_material()],
            _MESH_DIR / "results",
            analysis_type="implicit_dynamic",
            damage={
                "enabled": True,
                "model": "phase_field",
                "coupling": "staggered",
                "pf_type": "spall",
                "solver_approach": "history",
                "pf_viscosity": 0.0,
            },
        )
        with pytest.raises(ValueError, match="Unsupported physics combination"):
            UnifiedSimManager(config=refused_cfg)

        # --- (b) the composition, at the implicit-dynamic seam. ---
        from tifem.FE_integrators.FE_integrator_Disp_PF_Plastic import (
            MechanicalPFIntegrator,
        )
        from tifem.fe_operators.adapters import MechanicalOperatorPartial

        def _pf_op(compose: bool):
            integ = MechanicalPFIntegrator(sim_pf)
            integ._formulation = "total_lagrangian"
            integ._geometric_stiffness = True
            integ._compose_pf_degradation = compose
            return MechanicalOperatorPartial(sim_pf, integ, formulation="total_lagrangian")

        base_integ = mgr_pf.components.fe_operators["mechanical"].integrator
        assert base_integ._compose_pf_degradation is False, (
            "production ships _compose_pf_degradation = False (opt-in); this rig sets it explicitly"
        )

        op_off = _pf_op(False)
        op_on = _pf_op(True)
        scratch = _make_scratch(sim_pf)

        def _drive(op, phi: float):
            _reset_state(sim_pf)
            sim_pf.Phi.fill(phi)
            if hasattr(sim_pf, "Phi_shear"):
                sim_pf.Phi_shear.fill(phi)
            _set_uniform_strain(sim_pf, _uniaxial_z(EPS_PLASTIC_1))
            sim_pf.dt = 1.0
            op.assemble_residual(x=None, state=None, out_r=None)
            return sim_pf.Force.to_numpy().copy(), sim_pf.Stress.to_numpy().copy()

        # d = 0: the composition must be an exact no-op (g(0) = 1).
        f_off0, s_off0 = _drive(op_off, 0.0)
        f_on0, s_on0 = _drive(op_on, 0.0)
        err0 = max(_rel_err(f_on0, f_off0), _rel_err(s_on0, s_off0))
        _record("PF composition no-op at d=0, implicit seam (rel)", err0)
        assert err0 < 1.0e-14, (
            f"composed PF degradation at d=0 must reproduce the undegraded "
            f"finite-strain assembly; got {err0:.3e}"
        )

        # d > 0: composed reproduces the inline degradation.
        f_off, s_off = _drive(op_off, 0.25)
        f_on, s_on = _drive(op_on, 0.25)
        errd = max(_rel_err(f_on, f_off), _rel_err(s_on, s_off))
        _record(
            "PF composition vs certified no-damage-path oracle at d=0.25, implicit seam (rel)", errd
        )
        assert errd < 1.0e-13, (
            f"the composed finite-strain PF stress/force path must reproduce the "
            f"inline-degradation result at real damage; got {errd:.3e}"
        )
        # ...and the damage is actually doing something (not a vacuous compare).
        damage_effect = _rel_err(f_off, f_off0)
        _record("PF degradation effect on internal force at d=0.25 (rel)", damage_effect)
        assert damage_effect > 1.0e-3, (
            "phi = 0.25 must measurably degrade the finite-strain internal force"
        )

        # --- (c) the Newmark effective tangent composes ADDITIVELY with the
        #     degraded finite-strain tangent. (The quasi-static PF rig allocates
        #     no ``sim.Mass`` - Mass is a dynamic-only field - so a
        #     representative positive nodal mass is supplied directly; the
        #     "damage must not degrade the mass" contract is certified on the
        #     explicit PF rig, which does own sim.Mass.)
        _reset_state(sim_pf)
        sim_pf.Phi.fill(0.25)
        if hasattr(sim_pf, "Phi_shear"):
            sim_pf.Phi_shear.fill(0.25)
        _set_uniform_strain(sim_pf, _uniaxial_z(EPS_PLASTIC_1))
        sim_pf.dt = 1.0
        op_on.assemble_residual(x=None, state=None, out_r=None)
        op_on.update_operator(state=None, policy={"force": True})

        n_nodes = int(sim_pf.Displacement.shape[0])
        nodal_mass = np.full(n_nodes, RHO_A * L**3 / 8.0, dtype=np.float64)
        sub = _sub_solver(op_on, mgr_pf, cfg_pf, sim_pf)
        sub._set_lumped_mass(np.repeat(nodal_mass, 3))
        v = _make_scratch(sim_pf)
        rng = np.random.default_rng(81102)
        v.from_numpy(np.ascontiguousarray(rng.normal(size=(n_nodes, 3)) * 1e-6))
        beta, dt = 0.25, 1.0e-4
        inv_beta_dt2 = 1.0 / (beta * dt * dt)
        out = _make_scratch(sim_pf)
        out.fill(0.0)
        sub._implicit_dynamic_projected_jvp(
            out, v, inv_beta_dt2=inv_beta_dt2, mass=sub._lumped_mass_ti, constraints=None
        )
        scratch.fill(0.0)
        op_on.apply_A(v, None, scratch)
        expected = scratch.to_numpy() + inv_beta_dt2 * nodal_mass[:, None] * v.to_numpy()
        pf_jvp_err = _rel_err(out.to_numpy(), expected)
        _record("degraded Newmark K_eff.v composition (rel)", pf_jvp_err)
        assert pf_jvp_err < 1.0e-12, (
            "the Newmark effective tangent must compose additively with the "
            f"degraded finite-strain tangent; got {pf_jvp_err:.3e}"
        )
        _reset_state(sim_pf)

    def test_finite_strain_pf_composes_with_explicit_dynamic(self):
        """finite-strain phase-field degradation composes with the explicit-dynamic finite-strain path WITHOUT introducing tangent work."""
        from tifem.FE_integrators.FE_integrator_Disp_VPF import MechanicalVPFIntegrator
        from tifem.fe_operators.adapters import MechanicalOperatorPartial

        mgr, _cfg, sim = _manager(
            "pf_expdyn_tl",
            [_pf_material()],
            analysis_type="explicit_dynamic",
            damage={
                "enabled": True,
                "model": "phase_field",
                "coupling": "staggered",
                "pf_type": "spall",
                "solver_approach": "history",
                "pf_viscosity": 0.0,
            },
        )
        mech_op = mgr.components.fe_operators["mechanical"]
        assert isinstance(mech_op.integrator, MechanicalVPFIntegrator)
        assert mech_op.integrator._formulation == "total_lagrangian"
        assert mech_op.integrator._compose_pf_degradation is False

        _reset_state(sim)
        ktangent_zero = _ktangent_state(sim)

        def _vpf_op(compose: bool):
            integ = MechanicalVPFIntegrator(sim)
            integ._formulation = "total_lagrangian"
            integ._geometric_stiffness = True
            integ._compose_pf_degradation = compose
            integ._coupled_pf = getattr(mech_op.integrator, "_coupled_pf", False)
            return MechanicalOperatorPartial(sim, integ, formulation="total_lagrangian")

        op_off = _vpf_op(False)
        op_on = _vpf_op(True)

        def _drive(op, phi: float):
            _reset_state(sim)
            sim.Phi.fill(phi)
            if hasattr(sim, "Phi_shear"):
                sim.Phi_shear.fill(phi)
            _set_uniform_strain(sim, _uniaxial_z(EPS_PLASTIC_1))
            return _drive_explicit_residual(op, sim)

        s_off0, f_off0 = _drive(op_off, 0.0)
        s_on0, f_on0 = _drive(op_on, 0.0)
        err0 = max(_rel_err(f_on0, f_off0), _rel_err(s_on0, s_off0))
        _record("PF composition no-op at d=0, explicit seam (rel)", err0)
        assert err0 < 1.0e-14, (
            f"composed PF degradation at d=0 must be an exact no-op on the "
            f"explicit finite-strain path; got {err0:.3e}"
        )

        s_off, f_off = _drive(op_off, 0.25)
        s_on, f_on = _drive(op_on, 0.25)
        errd = max(_rel_err(f_on, f_off), _rel_err(s_on, s_off))
        _record(
            "PF composition vs certified no-damage-path oracle at d=0.25, explicit seam (rel)", errd
        )
        assert errd < 1.0e-13, (
            f"the composed finite-strain PF internal force must reproduce the "
            f"inline-degradation result at real damage; got {errd:.3e}"
        )
        assert _rel_err(f_off, f_off0) > 1.0e-3, "phi = 0.25 must degrade the force"

        # No tangent work anywhere on the composed explicit path.
        _assert_ktangent_equal(
            _ktangent_state(sim),
            ktangent_zero,
            err_msg=(
                "the composed finite-strain PF explicit path must not assemble a "
                "tangent - sim.Ktangent must stay exactly zero"
            ),
        )
        for op in (op_off, op_on):
            assert op.stats()["n_operator_updates"] == 0
            assert op.stats()["n_matvec_evals"] == 0

        # Phase-field damage softens STIFFNESS, never INERTIA: the lumped mass
        # consumed by the explicit corrector a = -f/M must be independent of the
        # damage field. A degradation leaking into the mass would silently
        # accelerate the damaged region.
        sim.Phi.fill(0.5)
        if hasattr(sim, "Phi_shear"):
            sim.Phi_shear.fill(0.5)
        sim.Mass.fill(0.0)
        mech_op.integrator.lumped_mass_matrix()
        mass_damaged = sim.Mass.to_numpy().reshape(-1).copy()
        sim.Phi.fill(0.0)
        if hasattr(sim, "Phi_shear"):
            sim.Phi_shear.fill(0.0)
        sim.Mass.fill(0.0)
        mech_op.integrator.lumped_mass_matrix()
        mass_intact = sim.Mass.to_numpy().reshape(-1).copy()
        assert np.all(mass_intact > 0.0)
        np.testing.assert_array_equal(
            mass_damaged,
            mass_intact,
            err_msg=(
                "phase-field damage must NOT degrade the lumped mass - it softens "
                "stiffness, never inertia"
            ),
        )
        np.testing.assert_allclose(mass_intact.sum(), 2.0 * L**3 * RHO_A, rtol=1e-12)

        # ...and the real explicit PFF strategy runs the composed-capable
        # integrator end to end without ever touching Ktangent.
        _reset_state(sim)
        strategy = mgr.strategy
        strategy.initialize()
        for _ in range(3):
            assert strategy._step().converged
        _assert_ktangent_equal(
            _ktangent_state(sim),
            ktangent_zero,
            err_msg="the real explicit PFF strategy must never assemble Ktangent",
        )
        assert np.isfinite(sim.Displacement.to_numpy()).all()
        _reset_state(sim)

    def test_single_group_finite_strain_dynamic_pass_through(self):
        """A single-constitutive-group composite is an EXACT pass-through of the wrapped finite-strain operator on both dynamic paths (mass, residual, tangent action)."""
        from tifem.Sim_managers.factories.material_factory import ConstitutiveGroup

        _mgr, _cfg, sim = _tl_implicit()
        _reset_state(sim)
        block = sim.Constit
        scratch = _make_scratch(sim)
        eps = _uniaxial_z(EPS_PLASTIC_1)

        one_group = [
            ConstitutiveGroup(None, block, np.array([0, 1], dtype=np.int64), (), np.array([0]))
        ]
        op_grouped = _grouped_tl_op(sim, one_group)
        assert len(op_grouped.group_operators) == 1

        _reset_state(sim)
        _set_uniform_strain(sim, eps)
        stress_g, f_g, ku_g = _drive_implicit(op_grouped, sim, scratch)
        mass_g = _fan_lumped_mass(op_grouped, sim)

        op_ungrouped = _ungrouped_tl_op(sim)
        _reset_state(sim)
        _set_uniform_strain(sim, eps)
        stress_u, f_u, ku_u = _drive_implicit(op_ungrouped, sim, scratch)
        sim.Mass.fill(0.0)
        op_ungrouped.integrator.lumped_mass_matrix()
        mass_u = sim.Mass.to_numpy().copy().reshape(-1)

        np.testing.assert_array_equal(mass_g, mass_u)
        for name, (a, b) in {
            "stress": (stress_g, stress_u),
            "residual": (f_g, f_u),
            "tangent action": (ku_g, ku_u),
        }.items():
            err = _rel_err(a, b)
            _record(f"single-group pass-through, {name} (rel)", err)
            assert err < 1.0e-14, (
                f"a single-group composite must be an exact pass-through of the "
                f"wrapped finite-strain operator; {name} differs by {err:.3e}"
            )

        # ...and the same on the explicit seam (residual only, no tangent work).
        _reset_state(sim)
        _set_uniform_strain(sim, eps)
        s_g, fx_g = _drive_explicit_residual(op_grouped, sim)
        _reset_state(sim)
        _set_uniform_strain(sim, eps)
        s_u, fx_u = _drive_explicit_residual(op_ungrouped, sim)
        assert _rel_err(fx_g, fx_u) < 1.0e-14
        assert _rel_err(s_g, s_u) < 1.0e-14

        # Shared-buffer OWNERSHIP: the composite performs the single up-front
        # ``sim.Force`` zero and the sub-operators only accumulate, so repeating
        # the assembly with NO external zeroing must be idempotent. Without that
        # ownership the second call would double the residual - and every other
        # assertion in this suite would miss it, because the drivers reset the
        # state themselves.
        _reset_state(sim)
        _set_uniform_strain(sim, eps)
        sim.dt = 1.0
        op_grouped.assemble_residual(x=None, state=None, out_r=None)
        f_once = sim.Force.to_numpy().copy()
        op_grouped.assemble_residual(x=None, state=None, out_r=None)
        f_twice = sim.Force.to_numpy().copy()
        assert float(np.abs(f_once).max()) > 0.0
        np.testing.assert_array_equal(
            f_twice,
            f_once,
            err_msg=(
                "the composite must own the single up-front sim.Force zero: two "
                "back-to-back assemblies with no external zeroing must be "
                "idempotent, never additive"
            ),
        )
        _reset_state(sim)

    def test_constitutive_failure_propagates_on_both_dynamic_paths(self):
        """A raising constitutive group propagates out of BOTH the implicit residual/tangent seam and the explicit force-update seam - fail loud, never swallowed."""
        from tifem.Sim_managers.factories.operator_factory import GroupedMechanicalOperator

        mgr, cfg, sim = _tl_implicit()
        _reset_state(sim)
        ndof = int(sim.Nnodes)
        composite = GroupedMechanicalOperator([_RaisingSubOp(ndof)])  # sim=None -> pure fan

        # --- implicit-dynamic: through the real residual assembly seam. ---
        sub = _sub_solver(composite, mgr, cfg, sim)
        sub._set_lumped_mass(np.ones(int(sim.Displacement.shape[0]) * 3))
        with pytest.raises(RuntimeError, match="constitutive failure"):
            sub._assemble_implicit_dynamic_residual(
                inv_beta_dt2=1.0, mass=sub._lumped_mass_ti, constraints=None
            )
        # ...and through the tangent seams the implicit loop also drives.
        with pytest.raises(RuntimeError, match="constitutive failure"):
            composite.update_operator(state=None, policy={"force": True})
        with pytest.raises(RuntimeError, match="constitutive failure"):
            composite.apply_A(_make_scratch(sim), None, _make_scratch(sim))

        # --- explicit-dynamic: through the force-update seam, driven exactly as
        #     ExplicitDynamicStrategy._assemble_internal_forces drives it. ---
        sim.dt = 1.0
        with pytest.raises(RuntimeError, match="constitutive failure"):
            composite.assemble_residual(x=None, state=None, out_r=None)

        # No partial state was committed by the failed assembly: the archive is
        # untouched and the live fields are still at the reset state.
        assert float(np.abs(sim.Stress.to_numpy()).max()) == 0.0
        assert float(np.abs(sim.Force.to_numpy()).max()) == 0.0
        if getattr(sim, "PEEQ0", None) is not None:
            assert float(np.abs(sim.PEEQ0.to_numpy()).max()) == 0.0

        # The real finite-strain assembly ALSO fails loud on an inadmissible
        # constitutive update rather than absorbing it: the TL finite-strain
        # store driver raises on a non-converged Gauss point (finite-strain
        # state-route contract).
        op = _ungrouped_tl_op(sim)
        integ = op.integrator
        assert hasattr(integ, "_run_fs_store"), (
            "the TL plastic integrator must retain the fail-loud finite-strain "
            "store driver (_run_fs_store) that raises on a non-converged point"
        )
        _reset_state(sim)

    def test_anisotropic_finite_strain_dynamics_does_not_collapse_to_j2(self):
        """The anisotropic finite-strain dynamic path does NOT silently collapse to J2."""
        _mgr_a, _cfg_a, sim_a = _manager(
            "hill_aniso_expdyn",
            [_log_strain_hill_material(HILL_ANISO)],
            analysis_type="explicit_dynamic",
        )
        _mgr_j, _cfg_j, sim_j = _manager(
            "hill_j2_expdyn",
            [_log_strain_hill_material(HILL_J2_RECOVERY)],
            analysis_type="explicit_dynamic",
        )
        for mgr_ in (_mgr_a, _mgr_j):
            integ = mgr_.components.fe_operators["mechanical"].integrator
            assert integ._formulation == "total_lagrangian"
            assert integ._oriented_eval_pk1_hist is True, (
                "the anisotropic finite-strain history route must be armed"
            )

        # A genuinely off-axis finite deformation so shear couples into the
        # anisotropic metric (a purely axial probe under-discriminates).
        F = np.array(
            [[1.06, 0.03, 0.00], [0.00, 0.97, 0.02], [0.01, 0.00, 1.02]],
            dtype=np.float64,
        )

        def _apply_F(sim):
            """Impose the fixed off-axis finite deformation on the reference mesh."""
            _reset_state(sim)
            X = np.asarray(sim.position.to_numpy(), dtype=np.float64)
            _set_displacement(sim, X @ (F - np.eye(3)).T)
            sim.dt = 1.0
            sim.Force.fill(0.0)

        op_a = _mgr_a.components.fe_operators["mechanical"]
        op_j = _mgr_j.components.fe_operators["mechanical"]
        _apply_F(sim_a)
        op_a.assemble_residual(x=None, state=None, out_r=None)
        f_a = sim_a.Force.to_numpy().copy()
        s_a = sim_a.Stress.to_numpy().copy()
        _apply_F(sim_j)
        op_j.assemble_residual(x=None, state=None, out_r=None)
        f_j = sim_j.Force.to_numpy().copy()
        s_j = sim_j.Stress.to_numpy().copy()
        ep_j = sim_j.ep_t.to_numpy().copy()

        assert float(np.abs(f_j).max()) > 0.0, "the J2 control produced no response"

        P_j_np, _A_j_np, _be_j_np, ep_j_np = sim_j.Constit.constitutive_numpy(
            F, np.eye(3), np.eye(3), 0.0
        )
        sigma_j_np = P_j_np @ F.T / np.linalg.det(F)
        sigma_j_voigt_np = sigma_j_np[np.array([0, 1, 2, 0, 0, 1]), np.array([0, 1, 2, 1, 2, 2])]
        exact_ep_error = _rel_err(ep_j, ep_j_np)
        exact_stress_error = _rel_err(s_j, sigma_j_voigt_np)
        _record("exact-Hill manager-vs-numpy PEEQ (rel)", exact_ep_error)
        _record(
            "exact-Hill manager-vs-numpy Cauchy stress (rel)",
            exact_stress_error,
        )
        if (
            float(ep_j.min()) <= 1.0e-3
            or exact_ep_error >= 1.0e-10
            or exact_stress_error >= 1.0e-10
        ):
            pytest.fail(
                "exact-Hill two-hex manager oracle: the affine state is "
                "physically plastic at every quadrature point, but production "
                "does not match LogStrainHill.constitutive_numpy; "
                f"expected PEEQ={ep_j_np:.16e}, observed range="
                f"[{ep_j.min():.16e}, {ep_j.max():.16e}], "
                f"PEEQ relative error={exact_ep_error:.16e}, Cauchy-stress "
                f"relative error={exact_stress_error:.16e}. Independent "
                "criterion value/gradient/Hessian tests are green, so the "
                "smallest implicated production region is the shared "
                "_coupled_return gate/initializer/Newton-line-search/revert path."
            )

        # --- continuous control: near-J2 vs exact-J2 and anisotropic. ---
        # The exact-J2 manager path above already proved plastic PEEQ +
        # host-reference stress match.
        _mgr_n, _cfg_n, sim_n = _manager(
            "hill_near_j2_expdyn",
            [_log_strain_hill_material(HILL_NEAR_J2)],
            analysis_type="explicit_dynamic",
        )
        op_n = _mgr_n.components.fe_operators["mechanical"]
        _apply_F(sim_n)
        op_n.assemble_residual(x=None, state=None, out_r=None)
        f_n = sim_n.Force.to_numpy().copy()
        s_n = sim_n.Stress.to_numpy().copy()
        ep_n = sim_n.ep_t.to_numpy().copy()
        assert float(ep_n.min()) > 1.0e-3, "near-J2 control must also plastic-return at every GP"

        # Hill coefficients reach the finite-strain assembly (ignore-Hill mutant).
        aniso_signal = _rel_err(f_a, f_n)
        _record("anisotropy signal in the CONTINUOUS limit (rel, force seam)", aniso_signal)
        assert aniso_signal > 1.0e-4, (
            "the Hill coefficients must demonstrably reach the finite-strain "
            f"assembly; the continuous-limit signal is only {aniso_signal:.3e}, "
            "which would mean the criterion is being ignored (a real J2 collapse)"
        )

        # Exact-to-near continuity rules out an equality dispatch as a repair.
        disc = _rel_err(f_n, f_j)
        peak_jump = float(np.abs(s_j).max() / np.abs(s_n).max())
        _record("exact-vs-near-J2 continuity (rel)", disc)
        _record("exact-vs-near-J2 peak-stress ratio", peak_jump)
        assert disc < 1.0e-6, (
            f"exact-to-near-J2 continuity jump {disc:.3e} suggests a branch "
            "dispatch rather than continuous coefficient dependence"
        )
        assert peak_jump == pytest.approx(1.0, rel=1.0e-6)

        # Physical margin against the repaired exact-J2 plastic return.
        margin_f = _rel_err(f_a, f_j)
        margin_s = _rel_err(s_a, s_j)
        _record("anisotropic-vs-exact-J2 separation, force seam", margin_f)
        _record("anisotropic-vs-exact-J2 separation, Cauchy stress", margin_s)
        # Noise/refinement floor for the gate (exact/near continuity on this
        # same force seam). Mutation separation: the ignore-Hill mutant is
        # exactly the aniso-vs-exact comparison, so the gate must sit below
        # the measured signal and far above the continuity floor.
        _record("anisotropy gate noise floor (exact/near disc)", disc)
        _record("anisotropy gate signal (aniso/exact force)", margin_f)
        assert disc * 1.0e3 < ANISO_MARGIN_GATE <= margin_f, (
            "ANISO_MARGIN_GATE must sit between 1e3*noise floor and the measured "
            f"aniso signal: floor={disc:.3e}, gate={ANISO_MARGIN_GATE}, "
            f"signal={margin_f:.3e}"
        )
        assert margin_f >= ANISO_MARGIN_GATE, (
            f"the anisotropic finite-strain dynamic force seam collapsed to J2: "
            f"margin {margin_f:.3e} < the dynamic gate {ANISO_MARGIN_GATE}"
        )
        assert margin_s >= ANISO_MARGIN_GATE, (
            f"the anisotropic finite-strain Cauchy stress collapsed to J2: "
            f"margin {margin_s:.3e} < the dynamic gate {ANISO_MARGIN_GATE}"
        )

        # --- StressModel-free lumped mass: ``FE_integrator_Disp_Elastic
        # .lumped_mass_matrix`` resolves density through ``rho_by_mat`` in a
        # ``ti.static`` if/else, so a finite-strain law without a
        # ``StressModel`` must assemble mass and initialise.
        #
        # The preconditions below make this a regression pin: ``rho_by_mat`` IS
        # populated and the flag IS armed, and the bound law carries NO
        # ``StressModel`` - so if an unconditional ``Sim.Constit.StressModel``
        # walk comes back, the kernel AST build hits a missing attribute and this
        # test reddens.
        assert hasattr(sim_a, "rho_by_mat") and hasattr(sim_a, "mat_id_ti")
        np.testing.assert_allclose(sim_a.rho_by_mat.to_numpy(), [RHO_A], rtol=1e-12)
        assert op_a.integrator.has_rho_by_mat is True
        assert not hasattr(type(sim_a.Constit), "StressModel"), (
            "this pin only discriminates while the bound finite-strain law carries "
            "no StressModel - that is the whole point of the rho_by_mat hatch"
        )

        sim_a.Mass.fill(0.0)
        op_a.integrator.lumped_mass_matrix()
        mass_fs = sim_a.Mass.to_numpy().reshape(-1).copy()
        assert np.all(mass_fs > 0.0), (
            "the finite-strain hyperelastic explicit-dynamic path must assemble a "
            "strictly positive lumped mass through the rho_by_mat hatch"
        )
        _record(
            "finite-strain hyperelastic lumped mass vs analytic rho0*V0 (rel)",
            _rel_err(mass_fs.sum(), 2.0 * L**3 * RHO_A),
        )
        np.testing.assert_allclose(mass_fs.sum(), 2.0 * L**3 * RHO_A, rtol=1e-12)

        # ...and the whole explicit-dynamic strategy initialises end to end on
        # this config.
        _reset_state(sim_a)
        strategy_a = _mgr_a.strategy
        strategy_a.initialize()
        assert strategy_a.dt > 0.0
        mass_via_strategy = sim_a.Mass.to_numpy().reshape(-1)
        assert np.all(mass_via_strategy > 0.0)
        np.testing.assert_allclose(mass_via_strategy.sum(), 2.0 * L**3 * RHO_A, rtol=1e-12)

        # --- MULTI-MATERIAL coverage for the ``rho_by_mat`` branch. The rig
        # above is single-material, so
        # ``mat_id_ti[element] -> mat_id_ti[0]`` would survive it. Drive the same
        # kernel with two DISTINCT densities and a per-element material map, and
        # check every node against the analytic HRZ oracle. The fields are
        # swapped in place on the sim (and restored) so this costs no extra
        # manager build; ``has_rho_by_mat`` is read at integrator construction,
        # which happens after the swap.
        from tifem.FE_integrators.FE_integrator_Disp_Elastic import (
            MechanicalIntegrator as ElasticMechanicalIntegrator,
        )

        _mgr_i, _cfg_i, sim_i = _tl_implicit()
        _reset_state(sim_i)
        saved_rho = sim_i.rho_by_mat
        saved_mid = sim_i.mat_id_ti
        try:
            rho2 = ti.field(ti.f64, shape=(2,))
            rho2.from_numpy(np.array([RHO_A, RHO_B], dtype=np.float64))
            mid2 = ti.field(ti.i32, shape=(2,))
            mid2.from_numpy(np.array([0, 1], dtype=np.int32))
            sim_i.rho_by_mat = rho2
            sim_i.mat_id_ti = mid2
            integ_mm = ElasticMechanicalIntegrator(sim_i)
            assert integ_mm.has_rho_by_mat is True
            sim_i.Mass.fill(0.0)
            integ_mm.lumped_mass_matrix()
            mass_mm = sim_i.Mass.to_numpy().reshape(-1).copy()
        finally:
            sim_i.rho_by_mat = saved_rho
            sim_i.mat_id_ti = saved_mid

        m_a = RHO_A * L**3 / 8.0
        m_b = RHO_B * L**3 / 8.0
        expected_mm = np.zeros_like(mass_mm)
        expected_mm[ELEM0_ONLY_NODES] = m_a
        expected_mm[ELEM1_ONLY_NODES] = m_b
        expected_mm[SHARED_NODES] = m_a + m_b
        mm_err = _rel_err(mass_mm, expected_mm)
        _record("multi-material rho_by_mat lumped mass vs analytic oracle (rel)", mm_err)
        np.testing.assert_allclose(mass_mm, expected_mm, rtol=1e-12, atol=0.0)
        # A per-element lookup collapsed to mat_id_ti[0] would give a uniform
        # RHO_A field, so the two densities must be genuinely distinct here.
        assert (
            abs(mass_mm[ELEM0_ONLY_NODES[0]] / mass_mm[ELEM1_ONLY_NODES[0]] - RHO_A / RHO_B) < 1e-9
        )

        # --- ZERO-MASS / MALFORMED-MASS GUARD (fail-loud mass contract). ---
        # Zero density at the material field makes the operator mass contract
        # return non-positive DOF mass; initialize refuses before stepping.
        # Field-level malformations (NaN, partial zero, uniform negative, +inf,
        # uniform zero) are diagnosed by ``_assert_lumped_mass_is_positive``
        # after a successful physical assembly, with material attribution when
        # density itself is zero.
        _reset_state(sim_a)
        saved_rho_a = sim_a.rho_by_mat.to_numpy().copy()
        try:
            sim_a.rho_by_mat.from_numpy(np.zeros_like(saved_rho_a))
            with pytest.raises(RuntimeError, match="non-positive mass values"):
                strategy_a.initialize()

            sim_a.rho_by_mat.from_numpy(saved_rho_a)
            _reset_state(sim_a)
            strategy_a.initialize()
            good_mass = sim_a.Mass.to_numpy().reshape(-1).copy()
            assert np.all(good_mass > 0.0)

            # Attributable uniform-zero: density and assembled mass both zero.
            sim_a.rho_by_mat.from_numpy(np.zeros_like(saved_rho_a))
            sim_a.Mass.from_numpy(np.zeros_like(sim_a.Mass.to_numpy()))
            with pytest.raises(RuntimeError, match="uniformly zero") as excinfo:
                strategy_a._assert_lumped_mass_is_positive()
            msg = str(excinfo.value)
            assert "materials[0]" in msg and "id=0" in msg, (
                f"the guard must NAME the offending material; got: {msg}"
            )
            assert "Physical.rho" in msg, "the guard must point at the physical density source"

            sim_a.rho_by_mat.from_numpy(saved_rho_a)

            nan_mass = good_mass.copy()
            nan_mass[0] = np.nan
            sim_a.Mass.from_numpy(nan_mass.reshape(sim_a.Mass.to_numpy().shape))
            with pytest.raises(RuntimeError, match="malformed") as exc_nan:
                strategy_a._assert_lumped_mass_is_positive()
            assert "non-finite" in str(exc_nan.value)

            partial = good_mass.copy()
            partial[1] = 0.0
            sim_a.Mass.from_numpy(partial.reshape(sim_a.Mass.to_numpy().shape))
            with pytest.raises(RuntimeError, match="malformed") as exc_part:
                strategy_a._assert_lumped_mass_is_positive()
            assert "non-positive" in str(exc_part.value)

            # Uniformly negative mass is malformed (signed det(J) path).
            sim_a.Mass.from_numpy(-good_mass.reshape(sim_a.Mass.to_numpy().shape))
            with pytest.raises(RuntimeError, match="malformed") as exc_neg:
                strategy_a._assert_lumped_mass_is_positive()
            assert "uniformly negative" in str(exc_neg.value), (
                "a uniformly negative mass must be diagnosed as malformed, NOT as "
                f"the never-assembled fallback; got: {exc_neg.value}"
            )

            inf_mass = good_mass.copy()
            inf_mass[2] = np.inf
            sim_a.Mass.from_numpy(inf_mass.reshape(sim_a.Mass.to_numpy().shape))
            with pytest.raises(RuntimeError, match="malformed") as exc_inf:
                strategy_a._assert_lumped_mass_is_positive()
            assert "non-finite" in str(exc_inf.value)

            # Uniformly-zero mass with valid density is a failed assembly/contract.
            sim_a.Mass.from_numpy(np.zeros_like(sim_a.Mass.to_numpy()))
            with pytest.raises(RuntimeError, match="uniformly zero"):
                strategy_a._assert_lumped_mass_is_positive()
        finally:
            sim_a.rho_by_mat.from_numpy(saved_rho_a)
        # ...and with the real density restored the strategy initialises again,
        # so the guard is not simply always-on.
        _reset_state(sim_a)
        strategy_a.initialize()
        assert np.all(sim_a.Mass.to_numpy().reshape(-1) > 0.0)

        _reset_state(sim_i)
        _reset_state(sim_a)
        _reset_state(sim_j)
