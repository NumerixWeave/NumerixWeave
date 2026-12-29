"""Grouped constitutive behaviours: host-side grouping and the quasi-static / dynamic assemblies.

Elements partition by constitutive signature with independent parameter/orientation gathers and
invalid groupings fail loud; on a two-hex mesh two blocks give per-group stress and history, the
residual and (implicit) tangent sum the groups, explicit dynamics forms no tangent, a failing
group propagates, and a single-group run equals the ungrouped assembly.
"""

from __future__ import annotations

import gc
import os
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import meshio
import numpy as np
import pytest
import taichi as ti

from ticonstit.constitutive_palette import ConstitutiveSignature
from tifem.Sim_managers.config.schema import (
    ElasticParams,
    JohnsonCookParams,
    MaterialConfig,
    ThermalMaterialParams,
)
from tifem.Sim_managers.factories.material_factory import (
    ConstitutiveGroup,
    MaterialFactory,
    build_constitutive_groups,
)
from tifem.Sim_managers.factories.operator_factory import GroupedMechanicalOperator

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}


# --------------------------------------------------------------------------- #
# Taichi lifecycle — mirror the plasticity regression suite (f64 CPU).
# --------------------------------------------------------------------------- #
@pytest.fixture(autouse=True)
def _fresh_taichi():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)
    yield
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)


# --------------------------------------------------------------------------- #
# Material constants.  Two DISTINCT Young moduli so the per-element stress
# oracle (Hooke's law) discriminates which constitutive block drove which
# group.  Both stay in the elastic regime for the applied strain.
# --------------------------------------------------------------------------- #
E_A = 200.0e9
E_B = 120.0e9  # deliberately different so σ(E_A) ≠ σ(E_B) at the same strain
NU = 0.29
RHO = 7850.0
SIGMA0 = 250.0e6
K_HARD = 500.0e6
N_HARD = 0.25
L = 0.025  # hex edge (m)
EPS_ELASTIC = 1.0e-4  # ≪ ε_y ≈ σ0/(2μ) so both blocks stay elastic


def _lame(E: float, nu: float) -> tuple[float, float]:
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    return lam, mu


def _hooke_voigt(eps_voigt: np.ndarray, E: float, nu: float) -> np.ndarray:
    """Closed-form linear-isotropic Cauchy stress (raw-tensorial Voigt).

    Voigt order (xx, yy, zz, xy, xz, yz); engineering shear γ_ij = eps_voigt[3..5]
    so σ_ij = μ γ_ij.  Independent of the grouping machinery — the gold oracle.
    """
    lam, mu = _lame(E, nu)
    tr = eps_voigt[0] + eps_voigt[1] + eps_voigt[2]
    sig = np.zeros(6)
    sig[0] = lam * tr + 2.0 * mu * eps_voigt[0]
    sig[1] = lam * tr + 2.0 * mu * eps_voigt[1]
    sig[2] = lam * tr + 2.0 * mu * eps_voigt[2]
    sig[3] = mu * eps_voigt[3]
    sig[4] = mu * eps_voigt[4]
    sig[5] = mu * eps_voigt[5]
    return sig


# --------------------------------------------------------------------------- #
# Two-hex conforming mesh (2 × 1 × 1 along x): elements 0 and 1 share the
# mid-face nodes, so nodal residual/tangent accumulation across groups is
# genuinely exercised.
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

# hex8 order: bottom face CCW (z=0) then top face CCW (z=L).
HEX2_CONN = np.array(
    [
        [0, 1, 4, 3, 6, 7, 10, 9],  # element 0 : x in [0, L]
        [1, 2, 5, 4, 7, 8, 11, 10],  # element 1 : x in [L, 2L]
    ],
    dtype=np.int32,
)

POINT_SETS = {
    "sym_x": np.array([0, 3, 6, 9], dtype=np.int32),  # x = 0
    "sym_y": np.array([0, 1, 2, 6, 7, 8], dtype=np.int32),  # y = 0
    "bottom": np.array([0, 1, 2, 3, 4, 5], dtype=np.int32),  # z = 0
}


def _write_two_hex_mesh(path: Path) -> Path:
    if path.suffix != ".inp":
        path = path.with_suffix(".inp")
    cells = [meshio.CellBlock("hexahedron", HEX2_CONN.copy())]
    cell_sets = {"0": [np.array([0, 1], dtype=np.int32)]}
    mesh = meshio.Mesh(
        points=HEX2_NODES.copy(),
        cells=cells,
        point_sets={k: v.copy() for k, v in POINT_SETS.items()},
        cell_sets=cell_sets,
    )
    mesh.write(str(path))
    return path


def _powerlaw_simp_material(mid: int, region: int, E: float) -> dict[str, Any]:
    return {
        "id": mid,
        "regions": [region],
        "type": "PowerLawSimp",
        "Elastic": {"E": E, "nu": NU, "rho": RHO},
        "Plastic": {"sigma0": SIGMA0, "K": K_HARD, "n": N_HARD},
        "Thermal": {
            "thermal_expansion": 12.0e-6,
            "specific_heat": 460.0,
            "QT_factor": 0.0,
            "conductivity": 45.0,
        },
    }


def _powerlaw_model_material(mid: int, region: int, E: float) -> dict[str, Any]:
    return {
        "id": mid,
        "regions": [region],
        "type": "PowerLawModel",
        "Elastic": {"E": E, "nu": NU, "rho": RHO},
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


def _build_config(mesh_path: Path, material: dict[str, Any], results_dir: Path) -> Any:
    """Single-material SimConfig on the two-hex mesh (small-strain quasi-static).

    Only allocates the shared sim fields for a 2-element plastic mesh — the
    grouped operator is built separately with explicitly chosen blocks so the
    test controls the per-group constitutive assignment directly.
    """
    from tifem.Sim_managers.config.schema import SimConfig

    raw = {
        "name": "grouped_qs_two_hex",
        "mesh": {
            "file": str(mesh_path),
            "element_type": "hex8",
            "dim": 3,
            "scale_factor": 1.0,
        },
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "small_strain",
                "analysis_type": "quasi_static",
            },
        },
        "materials": [material],
        "boundary_conditions": {
            "dirichlet": [
                {"field": "displacement", "region": "sym_x", "components": ["x"], "value": 0.0},
                {"field": "displacement", "region": "sym_y", "components": ["y"], "value": 0.0},
                {"field": "displacement", "region": "bottom", "components": ["z"], "value": 0.0},
            ],
        },
        "solver": {
            "time": {"total": 1.0, "n_steps": 1, "dt": 1.0},
            "mechanical": {
                "type": "newton_krylov",
                "linear_solver": "cg",
                "preconditioner": "diagonal",
                "rtol": 1.0e-8,
                "atol": 1.0e-10,
                "maxiter": 50,
            },
        },
        "output": {
            "directory": str(results_dir),
            "frequency": 1,
            "format": "vtu",
            "fields": ["displacement", "stress", "strain", "peeq"],
        },
        "optimization": {"ti_type": "f64"},
    }
    return SimConfig(**raw)


@pytest.fixture
def two_hex_sim(tmp_path):
    """Yield a callable ``build(material_dict) -> (manager, sim)`` for the 2-hex mesh."""
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    mesh_path = _write_two_hex_mesh(tmp_path / "two_hex.inp")

    def _build(material: dict[str, Any]):
        results = tmp_path / "results"
        results.mkdir(exist_ok=True)
        cfg = _build_config(mesh_path, material, results)
        mgr = UnifiedSimManager(config=cfg)
        sim = mgr.components.fe_operators["mechanical"].sim
        return mgr, sim

    yield _build

    shutil.rmtree(tmp_path / "results", ignore_errors=True)


# --------------------------------------------------------------------------- #
# Field-level drivers (mirror regression/test_plasticity_consistency.py).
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


def _set_uniform_strain(sim, eps_voigt: np.ndarray) -> None:
    H = _eps_to_grad(eps_voigt)
    X = np.asarray(sim.position.to_numpy(), dtype=np.float64)
    sim.Displacement.from_numpy((X @ H.T).astype(np.float64))
    sim.dU.fill(0.0)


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
    ):
        if hasattr(sim, name):
            getattr(sim, name).fill(0.0)
    sim.Force.fill(0.0)
    sim.dU.fill(0.0)


def _build_block(material: dict[str, Any]):
    """Build ONE constitutive block from a raw material dict (ticonstit)."""
    from tifem.Sim_managers.config.schema import MaterialConfig
    from tifem.Sim_managers.factories.material_factory import MaterialFactory

    cfg = MaterialConfig(**material)
    return MaterialFactory.create([cfg], ti_type=ti.f64)[material["id"]]


def _build_assembly_operator(sim, groups, **kwargs):
    """Build a low-level assembly fixture with explicitly supplied material ownership.

    These tests deliberately replace or miswire constitutive blocks. Manager-owned
    bindings remain authoritative on the normal factory path and are restored here
    before the caller executes any operator.
    See lesson L20261112-1rph.
    """
    from tifem.Sim_managers.factories.operator_factory import build_grouped_mechanical_operator

    with patch.object(sim, "domain_bindings", None):
        return build_grouped_mechanical_operator(sim, groups, **kwargs)


def _drive(op, sim) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """update_operator + assemble_residual + apply_A; return (stress, f_int, K·U)."""
    sim.dt = 1.0
    op.update_operator(state=None)
    op.assemble_residual(x=None, state=None, out_r=None)
    stress = sim.Stress.to_numpy().copy()
    f_int = sim.Force.to_numpy().copy()
    sim.dU.fill(0.0)
    op.apply_A(sim.Displacement, None, sim.dU)
    K_U = sim.dU.to_numpy().copy()
    sim.dU.fill(0.0)
    return stress, f_int, K_U


class TestGroupedQuasiStaticAssembly:
    """Grouped behaviours on the non-PF quasi-static path."""

    def test_grouped_behaviours_quasi_static_stress_history_residual_tangent(self, two_hex_sim):
        """Success path: two genuinely-different constitutive blocks (a PowerLawSimp block with ``E_A`` and a PowerLawModel block with ``E_B``) wired as two host-side groups over the two disjoint elements produce the correct per-element stress (each group's own Hooke's law), updated history (elastic ⇒ PEEQ 0), a non-trivial assembled residual, and a consistent tangent action (``K·U == f_int`` to round-off)."""
        from tifem.Sim_managers.factories.material_factory import build_constitutive_groups
        from tifem.Sim_managers.factories.operator_factory import (
            build_grouped_mechanical_operator,
        )

        mat_a = _powerlaw_simp_material(0, region=0, E=E_A)
        mat_b = _powerlaw_model_material(1, region=1, E=E_B)
        _mgr, sim = two_hex_sim(mat_a)

        block_a = _build_block(mat_a)
        block_b = _build_block(mat_b)

        # Real host-side groups (prebuilt reuse ⇒ no rebuild). Different
        # hardening class ⇒ two signatures ⇒ two groups over elements {0} and {1}.
        from tifem.Sim_managers.config.schema import MaterialConfig

        groups, _cpid = build_constitutive_groups(
            [MaterialConfig(**mat_a), MaterialConfig(**mat_b)],
            np.array([0, 1], dtype=np.int64),
            strain_formulation="small_strain",
            prebuilt={0: block_a, 1: block_b},
        )
        assert len(groups) == 2, "PowerLawSimp vs PowerLawModel must form two groups"
        # Order groups so element 0 -> block_a, element 1 -> block_b for the oracle.
        groups = sorted(groups, key=lambda g: int(np.min(g.element_ids)))
        np.testing.assert_array_equal(groups[0].element_ids, [0])
        np.testing.assert_array_equal(groups[1].element_ids, [1])

        with pytest.raises(ValueError, match="constitutive object differs from the binding"):
            build_grouped_mechanical_operator(sim, groups, formulation="small_strain")
        assert sim.domain_bindings is not None

        op = _build_assembly_operator(sim, groups, formulation="small_strain")

        eps = np.array([0.0, 0.0, EPS_ELASTIC, 0.0, 0.0, 0.0])
        _reset_state(sim)
        _set_uniform_strain(sim, eps)
        stress, f_int, K_U = _drive(op, sim)

        # --- stress: each group applied its OWN block (independent Hooke oracle) ---
        sig_a = _hooke_voigt(eps, E_A, NU)
        sig_b = _hooke_voigt(eps, E_B, NU)
        s0 = stress[0].mean(axis=0)
        s1 = stress[1].mean(axis=0)
        scale = max(np.max(np.abs(sig_a)), np.max(np.abs(sig_b)))
        assert np.max(np.abs(s0 - sig_a)) / scale < 1e-6, (
            f"element 0 (group A, E_A) stress {s0} != Hooke(E_A) {sig_a}"
        )
        assert np.max(np.abs(s1 - sig_b)) / scale < 1e-6, (
            f"element 1 (group B, E_B) stress {s1} != Hooke(E_B) {sig_b}"
        )
        # The two blocks are genuinely distinct — the assembly is NOT homogeneous.
        assert np.max(np.abs(s0 - s1)) / scale > 1e-2

        # --- history: elastic strain ⇒ PEEQ stays exactly 0 for both groups ---
        assert sim.PEEQ.to_numpy().max() == 0.0

        # --- residual: assembled internal force is non-trivial ---
        f_norm = float(np.linalg.norm(f_int))
        assert f_norm > 1e-12, "grouped f_int collapsed to ~0"

        # --- tangent action: K·U == f_int to round-off in the elastic regime ---
        rel = float(np.linalg.norm(K_U - f_int)) / f_norm
        assert rel < 1e-8, f"grouped K·U vs f_int inconsistent: rel={rel:.3e}"

    def test_constitutive_failure_propagates_and_wrong_tangent_is_detectable(self, two_hex_sim):
        """Failure / deliberately-wrong path."""
        from tifem.Sim_managers.factories.material_factory import ConstitutiveGroup
        from tifem.Sim_managers.factories.operator_factory import (
            GroupedMechanicalOperator,
        )

        # (a) fail-loud: the composite must not swallow a raising sub-operator.
        class _RaisingOp:
            def ndof(self):
                return 3

            def update_operator(self, state, policy=None):
                pass

            def assemble_residual(self, x, state, out_r):
                raise RuntimeError("ticonstit constitutive failure (propagate me)")

            def apply_A(self, v, state, out_y):
                pass

            def apply_precond(self, r, state, out_z):
                pass

        composite = GroupedMechanicalOperator([_RaisingOp()])  # no sim ⇒ pure fan
        with pytest.raises(RuntimeError, match="constitutive failure"):
            composite.assemble_residual(object(), object(), object())

        # (b) wrong-block-mapping detection on the real assembly.
        mat_a = _powerlaw_simp_material(0, region=0, E=E_A)
        mat_b = _powerlaw_model_material(1, region=1, E=E_B)
        _mgr, sim = two_hex_sim(mat_a)
        block_a = _build_block(mat_a)
        block_b = _build_block(mat_b)

        eps = np.array([0.0, 0.0, EPS_ELASTIC, 0.0, 0.0, 0.0])
        sig_b = _hooke_voigt(eps, E_B, NU)
        scale = max(np.max(np.abs(_hooke_voigt(eps, E_A, NU))), np.max(np.abs(sig_b)))

        def _stress_for(groups):
            op = _build_assembly_operator(sim, groups, formulation="small_strain")
            _reset_state(sim)
            _set_uniform_strain(sim, eps)
            stress, _f, _k = _drive(op, sim)
            return stress

        # WRONG: block_a bound to BOTH groups — element 1 must FAIL the E_B oracle.
        wrong_groups = [
            ConstitutiveGroup(None, block_a, np.array([0], dtype=np.int64), (), np.array([0])),
            ConstitutiveGroup(None, block_a, np.array([1], dtype=np.int64), (), np.array([0])),
        ]
        s_wrong = _stress_for(wrong_groups)[1].mean(axis=0)
        assert np.max(np.abs(s_wrong - sig_b)) / scale > 1e-2, (
            "a wrong wiring (block_a on both groups) must NOT match Hooke(E_B) "
            "— the stress oracle is not discriminating"
        )

        # CORRECT: distinct blocks — element 1 MUST match the E_B oracle.
        right_groups = [
            ConstitutiveGroup(None, block_a, np.array([0], dtype=np.int64), (), np.array([0])),
            ConstitutiveGroup(None, block_b, np.array([1], dtype=np.int64), (), np.array([0])),
        ]
        s_right = _stress_for(right_groups)[1].mean(axis=0)
        assert np.max(np.abs(s_right - sig_b)) / scale < 1e-6

    def test_regression_existing_isotropic_quasi_static_and_builder_paths(self, two_hex_sim):
        """Regression path."""
        from tifem.Sim_managers.factories.material_factory import ConstitutiveGroup
        from tifem.Sim_managers.factories.operator_factory import (
            FEOperatorFactory,
            MechanicalOperatorPartial,
            _select_integrator_class,
        )

        mat_a = _powerlaw_simp_material(0, region=0, E=E_A)
        _mgr, sim = two_hex_sim(mat_a)
        block_a = sim.Constit  # the manager's own block — shared by both paths
        eps = np.array([0.0, 0.0, EPS_ELASTIC, 0.0, 0.0, 0.0])

        # --- (a) grouped (two groups, SAME block) ---
        groups = [
            ConstitutiveGroup(None, block_a, np.array([0], dtype=np.int64), (), np.array([0])),
            ConstitutiveGroup(None, block_a, np.array([1], dtype=np.int64), (), np.array([0])),
        ]
        op_grouped = _build_assembly_operator(sim, groups, formulation="small_strain")
        _reset_state(sim)
        _set_uniform_strain(sim, eps)
        stress_g, f_g, ku_g = _drive(op_grouped, sim)

        # --- ungrouped single-block reference over the whole mesh ---
        from tifem.FE_integrators.FE_integrator_Disp_Plastic import (
            MechanicalIntegrator as PlasticMechanicalIntegrator,
        )

        ref_integ = PlasticMechanicalIntegrator(sim)
        ref_integ._formulation = "small_strain"
        ref_integ._geometric_stiffness = False  # block_a already == sim.Constit
        op_ungrouped = MechanicalOperatorPartial(sim, ref_integ, formulation="small_strain")
        _reset_state(sim)
        _set_uniform_strain(sim, eps)
        sim.dt = 1.0
        op_ungrouped.update_operator(state=None)
        op_ungrouped.assemble_residual(x=None, state=None, out_r=None)
        stress_u = sim.Stress.to_numpy().copy()
        f_u = sim.Force.to_numpy().copy()
        sim.dU.fill(0.0)
        op_ungrouped.apply_A(sim.Displacement, None, sim.dU)
        ku_u = sim.dU.to_numpy().copy()
        sim.dU.fill(0.0)

        np.testing.assert_allclose(stress_g, stress_u, rtol=1e-12, atol=1e-6)
        np.testing.assert_allclose(f_g, f_u, rtol=1e-12, atol=1e-6)
        np.testing.assert_allclose(ku_g, ku_u, rtol=1e-12, atol=1e-6)

        # --- (b) default (ungrouped) factory selection unchanged ---
        assert _select_integrator_class(_mgr.config) == "disp"
        ops = FEOperatorFactory.create(_mgr.config, sim)
        assert isinstance(ops["mechanical"], MechanicalOperatorPartial)
        assert not isinstance(
            ops["mechanical"],
            __import__(
                "tifem.Sim_managers.factories.operator_factory",
                fromlist=["GroupedMechanicalOperator"],
            ).GroupedMechanicalOperator,
        )


E_B_explicit = 120.0e9


RHO_A = 7850.0  # steel


RHO_B = 2700.0  # aluminium — clearly != RHO_A so density is discriminating


EPS_PLASTIC_1 = 5.0e-3  # well past yield (eps_y ~ sigma0/E ~ 1.25e-3)


# Nodes exclusive to each element (for the per-element lumped-mass oracle).
ELEM0_ONLY_NODE = 0


ELEM1_ONLY_NODE = 2


def _powerlaw_simp_material_explicit(mid: int, region: int, E: float, rho: float) -> dict[str, Any]:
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


def _powerlaw_model_material_explicit(
    mid: int, region: int, E: float, rho: float
) -> dict[str, Any]:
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


def _build_config_explicit(
    mesh_path: Path, materials: list[dict[str, Any]], results_dir: Path
) -> Any:
    """Single- or multi-material EXPLICIT-DYNAMIC SimConfig on the two-hex mesh.

    ``analysis_type: "explicit_dynamic"`` is the field-registry gate that
    SKIPS the ``implicit_only`` plastic archive (``PEEQ0``/``EPrate0``/
    ``El_Temp0``) and allocates the dynamic fields (``Velocity``/
    ``Acceleration``/``Mass``) instead — the real field set an explicit run
    gets, matching ``has_plastic_archive is False`` in the integrator. ``dt``
    is fixed (not ``"auto"``) so the tests are deterministic and independent
    of the CFL estimate.
    """
    from tifem.Sim_managers.config.schema import SimConfig

    raw = {
        "name": "grouped_expdyn_two_hex",
        "mesh": {
            "file": str(mesh_path),
            "element_type": "hex8",
            "dim": 3,
            "scale_factor": 1.0,
        },
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "small_strain",
                "analysis_type": "explicit_dynamic",
            },
        },
        "materials": materials,
        "boundary_conditions": {
            "dirichlet": [
                {"field": "displacement", "region": "sym_x", "components": ["x"], "value": 0.0},
                {"field": "displacement", "region": "sym_y", "components": ["y"], "value": 0.0},
                {"field": "displacement", "region": "bottom", "components": ["z"], "value": 0.0},
            ],
        },
        "solver": {
            "time": {"total": 1.0e-6, "dt": 1.0e-9, "cfl_factor": 0.6},
            "mechanical": {"type": "explicit_central_diff"},
        },
        "output": {
            "directory": str(results_dir),
            "frequency": 1,
            "format": "vtu",
            "fields": ["displacement", "stress", "strain", "peeq"],
        },
        "optimization": {"ti_type": "f64"},
    }
    return SimConfig(**raw)


@pytest.fixture
def two_hex_sim_explicit(tmp_path):
    """Yield ``build(materials_list) -> (manager, config, sim)`` for the 2-hex mesh."""
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    mesh_path = _write_two_hex_mesh(tmp_path / "two_hex.inp")
    # Region 1 has no elements: the manager only allocates the fields, on its route with one law.
    # The tests give each element its own law.
    with mesh_path.open("a") as file:
        file.write("*ELSET, ELSET=1\n")

    def _build(materials: list[dict[str, Any]]):
        results = tmp_path / "results"
        results.mkdir(exist_ok=True)
        cfg = _build_config_explicit(mesh_path, materials, results)
        mgr = UnifiedSimManager(config=cfg)
        sim = mgr.components.fe_operators["mechanical"].sim
        return mgr, cfg, sim

    yield _build

    shutil.rmtree(tmp_path / "results", ignore_errors=True)


def _uniaxial_z(ezz: float) -> np.ndarray:
    return np.array([0.0, 0.0, ezz, 0.0, 0.0, 0.0], dtype=np.float64)


def _set_uniform_strain_explicit(sim, eps_voigt: np.ndarray) -> None:
    H = _eps_to_grad(eps_voigt)
    X = np.asarray(sim.position.to_numpy(), dtype=np.float64)
    sim.Displacement.from_numpy((X @ H.T).astype(np.float64))


def _reset_state_explicit(sim) -> None:
    for name in (
        "Stress",
        "Stress0",
        "Strain",
        "Strain0",
        "PEEQ",
        "EPrate",
        "El_Temp",
    ):
        if hasattr(sim, name) and getattr(sim, name) is not None:
            getattr(sim, name).fill(0.0)
    sim.Force.fill(0.0)


def _two_groups(
    mat_a: dict[str, Any], mat_b: dict[str, Any], block_a, block_b, *, swap: bool = False
):
    """Two host-side groups (block_a on element 0, block_b on element 1).

    ``swap=True`` deliberately mis-wires the groups (block_a <-> block_b
    element assignment) for the wrong-dispatch-detectable test.
    """
    from tifem.Sim_managers.config.schema import MaterialConfig
    from tifem.Sim_managers.factories.material_factory import build_constitutive_groups

    mat_id_by_elem = np.array([1, 0], dtype=np.int64) if swap else np.array([0, 1], dtype=np.int64)
    groups, _cpid = build_constitutive_groups(
        [MaterialConfig(**mat_a), MaterialConfig(**mat_b)],
        mat_id_by_elem,
        strain_formulation="small_strain",
        prebuilt={mat_a["id"]: block_a, mat_b["id"]: block_b},
    )
    assert len(groups) == 2, "distinct hardening classes must form two groups"
    groups = sorted(groups, key=lambda g: int(np.min(g.element_ids)))
    return groups


def _make_scratch(sim):
    n = int(sim.Displacement.shape[0])
    return ti.Vector.field(3, dtype=ti.f64, shape=(n,))


def _drive_explicit_residual(op, sim) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Explicit-dynamic assembly seam: ONLY the local material update + residual.

    Mirrors ``ExplicitDynamicStrategy._assemble_internal_forces`` exactly:
    ``sim.dt`` is plumbed, ``sim.Force`` is zeroed, then ``assemble_residual``
    (``Calc_Inner_Force``) runs. NO ``update_operator`` / ``apply_A`` call is
    made anywhere in this helper — the explicit path never assembles a
    tangent.
    """
    sim.dt = 1.0
    op.assemble_residual(x=None, state=None, out_r=None)
    stress = sim.Stress.to_numpy().copy()
    f_int = sim.Force.to_numpy().copy()
    peeq = sim.PEEQ.to_numpy().copy()
    return stress, f_int, peeq


def _ungrouped_block_op(sim, block, formulation: str = "small_strain"):
    """Ungrouped single-block mechanical operator driving ``block`` over the full mesh.

    ``_grouped`` stays False; setting ``_constit`` before the first kernel JIT
    routes every element through ``block`` — the independent per-block oracle.
    """
    from tifem.FE_integrators.FE_integrator_Disp_Plastic import (
        MechanicalIntegrator as PlasticMechanicalIntegrator,
    )
    from tifem.fe_operators.adapters import MechanicalOperatorPartial

    integ = PlasticMechanicalIntegrator(sim)
    integ._formulation = formulation
    integ._geometric_stiffness = False
    integ._constit = block
    return MechanicalOperatorPartial(sim, integ, formulation=formulation)


def _grouped_lumped_mass(op, sim) -> np.ndarray:
    """Production grouped mass via ``GroupedMechanicalOperator.compute_lumped_mass``.

    Calls the composite method (per-DOF diagonal), asserts every displacement
    component at a node carries the same scalar mass, and returns one component
    as the nodal mass for the existing analytical assertions used by the
    explicit-dynamic path.
    """
    mass_dof = np.asarray(op.compute_lumped_mass(), dtype=np.float64).reshape(-1)
    nnodes = int(sim.Mass.to_numpy().reshape(-1).shape[0])
    assert mass_dof.size % nnodes == 0
    dim = mass_dof.size // nnodes
    mass = mass_dof.reshape(nnodes, dim)
    # every displacement component at a node carries the same scalar mass
    for d in range(1, dim):
        np.testing.assert_array_equal(mass[:, d], mass[:, 0])
    return mass[:, 0].copy()


class TestGroupedExplicitDynamicAssembly:
    """Grouped behaviours on the explicit-dynamic path."""

    # ------------------------------------------------------------------ #
    # Case 1: success path — grouped dispatch, no tangent/Hessian.
    # ------------------------------------------------------------------ #
    def test_explicit_dynamic_dispatches_grouped_behaviours_no_tangent(self, two_hex_sim_explicit):
        """Grouped behaviours integrate into the explicit-dynamic residual + lumped-mass seam, each group dispatching its OWN concrete block's local (locally implicit) return map, with NO tangent/Hessian assembly anywhere on the path."""

        mat_a = _powerlaw_simp_material_explicit(0, region=0, E=E_A, rho=RHO_A)
        mat_b = _powerlaw_model_material_explicit(1, region=1, E=E_B_explicit, rho=RHO_B)
        _mgr, _cfg, sim = two_hex_sim_explicit([mat_a, mat_b])

        # The real field set for an explicit-dynamic mesh has NO plastic
        # archive: every group integrator must have taken the explicit branch.
        assert not hasattr(sim, "PEEQ0")
        assert not hasattr(sim, "EPrate0")
        assert not hasattr(sim, "El_Temp0")

        block_a = _build_block(mat_a)
        block_b = _build_block(mat_b)
        groups = _two_groups(mat_a, mat_b, block_a, block_b)

        op = _build_assembly_operator(sim, groups, formulation="small_strain")
        for sub in op.group_operators:
            assert sub.integrator.has_plastic_archive is False, (
                "explicit-dynamic group integrators must take the live-state "
                "(non-archived) branch — no PEEQ0/El_Temp0 in this field set"
            )

        eps1 = _uniaxial_z(EPS_PLASTIC_1)

        # --- grouped explicit residual (local update + f_int, no tangent) ---
        # Route-gated allocation (predicates.allocation_route): explicit dynamics
        # allocates no tangent storage at all, so "never touches Ktangent" is a
        # structural property of the field set, checked here and after the pass.
        for name in ("Ktangent", "GlobalDiag", "dU"):
            assert not hasattr(sim, name), f"explicit dynamics must not allocate {name}"

        _reset_state_explicit(sim)
        _set_uniform_strain_explicit(sim, eps1)
        stress_g, f_g, peeq_g = _drive_explicit_residual(op, sim)
        nodal_mass = _grouped_lumped_mass(op, sim)

        # --- per-block oracle: element i must carry ITS OWN block's return map ---
        op_a = _ungrouped_block_op(sim, block_a)
        _reset_state_explicit(sim)
        _set_uniform_strain_explicit(sim, eps1)
        stress_a, _fa, _pa = _drive_explicit_residual(op_a, sim)

        op_b = _ungrouped_block_op(sim, block_b)
        _reset_state_explicit(sim)
        _set_uniform_strain_explicit(sim, eps1)
        stress_b, _fb, _pb = _drive_explicit_residual(op_b, sim)

        scale = max(np.max(np.abs(stress_a)), np.max(np.abs(stress_b)))
        assert np.max(np.abs(stress_g[0] - stress_a[0])) / scale < 1e-9, (
            "grouped element 0 must match block_a's local return map"
        )
        assert np.max(np.abs(stress_g[1] - stress_b[1])) / scale < 1e-9, (
            "grouped element 1 must match block_b's local return map"
        )
        # The two blocks are genuinely distinct — the assembly is NOT homogeneous.
        assert np.max(np.abs(stress_g[0] - stress_g[1])) / scale > 1e-2
        assert peeq_g.max() > 0.0, "expected plastic flow (PEEQ > 0) at eps=5e-3"
        assert np.linalg.norm(f_g) > 0.0, "internal force must be non-trivial"
        assert np.all(nodal_mass > 0.0), "grouped lumped mass must be strictly positive"

        # --- NO tangent / NO Hessian anywhere on this path ---
        for name in ("Ktangent", "GlobalDiag", "dU"):
            assert not hasattr(sim, name), (
                f"explicit-dynamic residual + lumped-mass must not allocate {name}"
            )
        composite_stats = op.stats()
        assert composite_stats["n_operator_updates"] == 0
        assert composite_stats["n_matvec_evals"] == 0
        assert composite_stats["n_residual_evals"] == 1
        for sub in op.group_operators:
            sub_stats = sub.stats()
            assert sub_stats["n_operator_updates"] == 0, (
                "a group sub-operator must never call update_operator "
                "(Calc_Element_Stiffness) on the explicit-dynamic path"
            )
            assert sub_stats["n_matvec_evals"] == 0, (
                "a group sub-operator must never call apply_A (Mat_Vec_Ku) "
                "on the explicit-dynamic path"
            )

        # --- Discrimination: prove the invariant above is NOT vacuous. A
        # mutant explicit-dynamic implementation that mistakenly invoked the
        # tangent/Hessian path fails loudly on this field set (there is no
        # Ktangent to assemble into) instead of silently paying for a tangent,
        # and the operator counters do not record an update that did not happen.
        # (Taichi wraps the missing-attribute error raised while compiling the
        # stiffness kernel in a TaichiCompilationError.)
        from taichi.lang.exception import TaichiCompilationError

        with pytest.raises((AttributeError, TaichiCompilationError), match="Ktangent"):
            op.update_operator(state=None, policy={"force": True})
        assert op.stats()["n_operator_updates"] == 0

    # ------------------------------------------------------------------ #
    # Case 2: failure / deliberately-wrong-result detectable.
    # ------------------------------------------------------------------ #
    def test_explicit_dynamic_wrong_group_dispatch_detectable(self, two_hex_sim_explicit):
        """(a) A raising sub-operator's residual assembly propagates out of the composite (fail loud through the explicit-dynamic residual seam)."""
        from tifem.FE_integrators.FE_integrator_Disp_Plastic import (
            MechanicalIntegrator as PlasticMechanicalIntegrator,
        )
        from tifem.Sim_managers.factories.operator_factory import (
            GroupedMechanicalOperator,
        )

        mat_a = _powerlaw_simp_material_explicit(0, region=0, E=E_A, rho=RHO_A)
        mat_b = _powerlaw_model_material_explicit(1, region=1, E=E_B_explicit, rho=RHO_B)
        _mgr, _cfg, sim = two_hex_sim_explicit([mat_a, mat_b])
        block_a = _build_block(mat_a)
        block_b = _build_block(mat_b)

        # (a) fail-loud through the explicit-dynamic residual seam — mirrors
        #     ExplicitDynamicStrategy._assemble_internal_forces's direct call
        #     to op.assemble_residual.
        class _RaisingOp:
            def ndof(self):
                return int(sim.Nnodes)

            def update_operator(self, state, policy=None):
                pass

            def assemble_residual(self, x, state, out_r):
                raise RuntimeError("ticonstit constitutive failure (propagate me)")

            def apply_A(self, v, state, out_y):
                pass

            def apply_precond(self, r, state, out_z):
                pass

        raising_composite = GroupedMechanicalOperator([_RaisingOp()])  # sim=None -> pure fan
        with pytest.raises(RuntimeError, match="constitutive failure"):
            raising_composite.assemble_residual(x=None, state=None, out_r=None)

        # (b) wrong group-to-block dispatch is caught by the oracle.
        eps1 = _uniaxial_z(EPS_PLASTIC_1)

        groups_correct = _two_groups(mat_a, mat_b, block_a, block_b, swap=False)
        op_correct = _build_assembly_operator(sim, groups_correct, formulation="small_strain")
        _reset_state_explicit(sim)
        _set_uniform_strain_explicit(sim, eps1)
        stress_correct, _f, _p = _drive_explicit_residual(op_correct, sim)

        groups_wrong = _two_groups(mat_a, mat_b, block_a, block_b, swap=True)
        op_wrong = _build_assembly_operator(sim, groups_wrong, formulation="small_strain")
        _reset_state_explicit(sim)
        _set_uniform_strain_explicit(sim, eps1)
        stress_wrong, _f2, _p2 = _drive_explicit_residual(op_wrong, sim)

        op_a = _ungrouped_block_op(sim, block_a)
        _reset_state_explicit(sim)
        _set_uniform_strain_explicit(sim, eps1)
        stress_a, _fa, _pa = _drive_explicit_residual(op_a, sim)

        scale = np.max(np.abs(stress_a)) or 1.0
        # Correct wiring: element 0 (block_a's element) matches block_a's oracle.
        assert np.max(np.abs(stress_correct[0] - stress_a[0])) / scale < 1e-9
        # Wrong wiring (elements swapped between groups): element 0 now runs
        # block_b's return map, so it must DIVERGE from block_a's oracle —
        # proving the wrong dispatch is detectable, not silently accepted.
        assert np.max(np.abs(stress_wrong[0] - stress_a[0])) / scale > 1e-2, (
            "a swapped group-to-block mapping must be caught by the "
            "independent per-block stress oracle"
        )

        # (c) empty-group guard.
        integ = PlasticMechanicalIntegrator(sim)
        with pytest.raises(ValueError, match="element_ids is empty"):
            integ.set_constitutive_group(block_a, np.array([], dtype=np.int64))
        # No partial/JIT-crashing state was left behind by the rejected call.
        assert integ._grouped is False
        assert integ._group_elem is None

    # ------------------------------------------------------------------ #
    # Case 3: regression of the real, unmodified explicit path.
    # ------------------------------------------------------------------ #
    def test_explicit_dynamic_regression_builder_and_application_paths(self, two_hex_sim_explicit):
        """The pre-existing single-material explicit-dynamic production path — the REAL ``ExplicitDynamicStrategy`` driven through the REAL, unmodified ``FEOperatorFactory``-built operator and ``component_factory._populate_constit_param_fields`` glue — is unchanged: still a plain (non-grouped) ``MechanicalOperatorPartial``, still exactly one constitutive group (no-op contract), CFL/predictor- corrector/lumped-mass/BC machinery runs to completion, and Ktangent is NEVER touched."""
        from tifem.fe_operators.adapters import MechanicalOperatorPartial
        from tifem.Sim_managers.strategies.explicit_dynamic import (
            ExplicitDynamicStrategy,
        )

        mat_a = _powerlaw_simp_material_explicit(0, region=0, E=E_A, rho=RHO_A)
        mgr, _cfg, sim = two_hex_sim_explicit([mat_a])

        # --- builder/application regression: single material -> single group,
        # plain (non-grouped) operator.
        mech_op = mgr.components.fe_operators["mechanical"]
        assert isinstance(mech_op, MechanicalOperatorPartial), (
            "a single-material config must still get the plain ungrouped "
            "operator — no surprise auto-grouping"
        )
        assert hasattr(sim, "_constitutive_groups")
        assert len(sim._constitutive_groups) == 1

        # Route-gated allocation: the explicit route allocates no tangent storage.
        for name in ("Ktangent", "GlobalDiag", "dU"):
            assert not hasattr(sim, name), f"explicit dynamics must not allocate {name}"

        # --- real explicit-dynamic strategy, driven exactly as production
        # code drives it (the orchestrator already selected this strategy).
        strategy = mgr.strategy
        assert isinstance(strategy, ExplicitDynamicStrategy)
        strategy.initialize()
        assert strategy.dt > 0.0

        for _ in range(3):
            result = strategy._step()
            assert result.converged
            assert result.dt > 0.0
            assert np.isfinite(sim.Force.to_numpy()).all()
            assert np.isfinite(sim.Displacement.to_numpy()).all()
            assert np.isfinite(sim.Velocity.to_numpy()).all()

        # --- no tangent/Hessian anywhere in the real production explicit run:
        # nothing allocated the tangent storage lazily, and the operator never
        # assembled or applied a stiffness.
        for name in ("Ktangent", "GlobalDiag", "dU"):
            assert not hasattr(sim, name), (
                f"the real ExplicitDynamicStrategy must not allocate {name}"
            )
        assert mech_op.stats()["n_operator_updates"] == 0
        assert mech_op.stats()["n_matvec_evals"] == 0
        assert mech_op.stats()["n_residual_evals"] >= 3


E_B_implicit = 120.0e9


EPS_PLASTIC_2 = 9.0e-3  # larger increment for the second step (monotone loading)


def _powerlaw_simp_material_implicit(mid: int, region: int, E: float, rho: float) -> dict[str, Any]:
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


def _powerlaw_model_material_implicit(
    mid: int, region: int, E: float, rho: float
) -> dict[str, Any]:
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


def _build_config_implicit(mesh_path: Path, material: dict[str, Any], results_dir: Path) -> Any:
    """Single-material implicit-dynamic SimConfig on the two-hex mesh.

    Allocates the shared plastic + dynamic fields (``Stress0``/``Strain0``/
    ``PEEQ0``/``El_Temp0`` archive AND nodal ``Mass``/``Velocity``/
    ``Acceleration`` for Newmark).  The grouped operator is built separately with
    explicitly chosen blocks so the test controls the per-group constitutive and
    density assignment directly.
    """
    from tifem.Sim_managers.config.schema import SimConfig

    raw = {
        "name": "grouped_impdyn_two_hex",
        "mesh": {
            "file": str(mesh_path),
            "element_type": "hex8",
            "dim": 3,
            "scale_factor": 1.0,
        },
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "small_strain",
                "analysis_type": "implicit_dynamic",
            },
        },
        "materials": [material],
        "boundary_conditions": {
            "dirichlet": [
                {"field": "displacement", "region": "sym_x", "components": ["x"], "value": 0.0},
                {"field": "displacement", "region": "sym_y", "components": ["y"], "value": 0.0},
                {"field": "displacement", "region": "bottom", "components": ["z"], "value": 0.0},
            ],
        },
        "solver": {
            "time": {"total": 2.0, "n_steps": 2, "dt": 1.0},
            "mechanical": {
                "type": "newton_krylov",
                "linear_solver": "cg",
                "preconditioner": "diagonal",
                "rtol": 1.0e-8,
                "atol": 1.0e-10,
                "maxiter": 50,
            },
        },
        "output": {
            "directory": str(results_dir),
            "frequency": 1,
            "format": "vtu",
            "fields": ["displacement", "stress", "strain", "peeq"],
        },
        "optimization": {"ti_type": "f64"},
    }
    return SimConfig(**raw)


@pytest.fixture
def two_hex_sim_implicit(tmp_path):
    """Yield ``build(material_dict) -> (manager, config, sim)`` for the 2-hex mesh."""
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    mesh_path = _write_two_hex_mesh(tmp_path / "two_hex.inp")

    def _build(material: dict[str, Any]):
        results = tmp_path / "results"
        results.mkdir(exist_ok=True)
        cfg = _build_config_implicit(mesh_path, material, results)
        mgr = UnifiedSimManager(config=cfg)
        sim = mgr.components.fe_operators["mechanical"].sim
        return mgr, cfg, sim

    yield _build

    shutil.rmtree(tmp_path / "results", ignore_errors=True)


def _set_uniform_strain_implicit(sim, eps_voigt: np.ndarray) -> None:
    H = _eps_to_grad(eps_voigt)
    X = np.asarray(sim.position.to_numpy(), dtype=np.float64)
    sim.Displacement.from_numpy((X @ H.T).astype(np.float64))


def _reset_state_implicit(sim) -> None:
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
    ):
        if hasattr(sim, name) and getattr(sim, name) is not None:
            getattr(sim, name).fill(0.0)
    sim.Force.fill(0.0)


def _commit(sim) -> None:
    """Archive live -> committed exactly like ``MechanicalSubSolver.swap_state``."""
    for cur, old in (
        ("Stress", "Stress0"),
        ("Strain", "Strain0"),
        ("PEEQ", "PEEQ0"),
        ("El_Temp", "El_Temp0"),
    ):
        if hasattr(sim, old) and getattr(sim, old) is not None:
            getattr(sim, old).from_numpy(getattr(sim, cur).to_numpy())


def _two_groups_implicit(mat_a: dict[str, Any], mat_b: dict[str, Any], block_a, block_b):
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


def _drive_implicit(op, sim, scratch) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Implicit-dynamic assembly seam: forced (converged) tangent + residual + K·U.

    ``policy={"force": True}`` mirrors ``_refresh_implicit_tangent`` for a
    small-strain plastic material — the tangent is REASSEMBLED from the committed
    archive every Newton iteration (converged tangent), never reused stale.
    """
    sim.dt = 1.0
    op.update_operator(state=None, policy={"force": True})
    op.assemble_residual(x=None, state=None, out_r=None)
    stress = sim.Stress.to_numpy().copy()
    f_int = sim.Force.to_numpy().copy()
    scratch.fill(0.0)
    op.apply_A(sim.Displacement, None, scratch)
    ku = scratch.to_numpy().copy()
    return stress, f_int, ku


def _ungrouped_block_op_implicit(sim, block, formulation: str = "small_strain"):
    """Ungrouped single-block mechanical operator driving ``block`` over the full mesh.

    ``_grouped`` stays False; setting ``_constit`` before the first kernel JIT
    routes every element through ``block`` — the independent per-block oracle.
    """
    from tifem.FE_integrators.FE_integrator_Disp_Plastic import (
        MechanicalIntegrator as PlasticMechanicalIntegrator,
    )
    from tifem.Sim_managers.factories.operator_factory import MechanicalOperatorPartial

    integ = PlasticMechanicalIntegrator(sim)
    integ._formulation = formulation
    integ._geometric_stiffness = False
    integ._constit = block
    return MechanicalOperatorPartial(sim, integ, formulation=formulation)


def _grouped_lumped_mass_implicit(op, sim) -> np.ndarray:
    """Production grouped mass via ``GroupedMechanicalOperator.compute_lumped_mass``.

    Calls the composite method (per-DOF diagonal), asserts every displacement
    component at a node carries the same scalar mass, and returns one component
    as the nodal mass for the existing analytical assertions.
    """
    mass_dof = np.asarray(op.compute_lumped_mass(), dtype=np.float64).reshape(-1)
    nnodes = int(sim.Mass.to_numpy().reshape(-1).shape[0])
    assert mass_dof.size % nnodes == 0
    dim = mass_dof.size // nnodes
    mass = mass_dof.reshape(nnodes, dim)
    # every displacement component at a node carries the same scalar mass
    for d in range(1, dim):
        np.testing.assert_array_equal(mass[:, d], mass[:, 0])
    return mass[:, 0].copy()


class TestGroupedImplicitDynamicAssembly:
    """Grouped behaviours on the implicit-dynamic path."""

    # ------------------------------------------------------------------ #
    # Case 1: success path.
    # ------------------------------------------------------------------ #
    def test_implicit_dynamic_converged_tangent_and_history_success(self, two_hex_sim_implicit):
        """Grouped behaviours integrate into the implicit-dynamic seam with a converged (committed-archive) tangent, correct per-block plastic stress, a consistent Newmark effective-tangent action, and persistent history across an accepted step."""
        from tifem.Sim_managers.strategies.sub_solvers.mechanical import (
            MechanicalSubSolver,
        )

        mat_a = _powerlaw_simp_material_implicit(0, region=0, E=E_A, rho=RHO_A)
        mat_b = _powerlaw_model_material_implicit(1, region=1, E=E_B_implicit, rho=RHO_B)
        _mgr, cfg, sim = two_hex_sim_implicit(mat_a)
        block_a = _build_block(mat_a)
        block_b = _build_block(mat_b)
        groups = _two_groups_implicit(mat_a, mat_b, block_a, block_b)
        scratch = _make_scratch(sim)

        eps1 = _uniaxial_z(EPS_PLASTIC_1)

        # --- grouped step 1 (from zero committed state) ---
        op = _build_assembly_operator(sim, groups, formulation="small_strain")
        _reset_state_implicit(sim)
        _set_uniform_strain_implicit(sim, eps1)
        stress_g1, _f_g1, _ku_g1 = _drive_implicit(op, sim, scratch)
        peeq_g1 = sim.PEEQ.to_numpy().copy()

        # --- per-block oracle: element i must carry ITS OWN block's return map ---
        op_a = _ungrouped_block_op_implicit(sim, block_a)
        _reset_state_implicit(sim)
        _set_uniform_strain_implicit(sim, eps1)
        stress_a, _fa, _ka = _drive_implicit(op_a, sim, scratch)

        op_b = _ungrouped_block_op_implicit(sim, block_b)
        _reset_state_implicit(sim)
        _set_uniform_strain_implicit(sim, eps1)
        stress_b, _fb, _kb = _drive_implicit(op_b, sim, scratch)

        scale = max(np.max(np.abs(stress_a)), np.max(np.abs(stress_b)))
        assert np.max(np.abs(stress_g1[0] - stress_a[0])) / scale < 1e-9, (
            "grouped element 0 must match block_a's converged return map"
        )
        assert np.max(np.abs(stress_g1[1] - stress_b[1])) / scale < 1e-9, (
            "grouped element 1 must match block_b's converged return map"
        )
        # The two blocks are genuinely distinct — the assembly is NOT homogeneous.
        assert np.max(np.abs(stress_g1[0] - stress_g1[1])) / scale > 1e-2
        # Both elements yielded (this is the plastic regime the archive path guards).
        assert peeq_g1.max() > 0.0, "expected plastic flow (PEEQ > 0) at eps=5e-3"

        # --- Newmark effective-tangent action: grouped K·v + M·v/(beta*dt^2) ---
        # This is exactly what MechanicalSubSolver._implicit_dynamic_projected_jvp
        # computes; certify the grouped operator composes with the inertia term.
        _reset_state_implicit(sim)
        _set_uniform_strain_implicit(sim, eps1)
        op.update_operator(state=None, policy={"force": True})
        nodal_mass = _grouped_lumped_mass_implicit(op, sim)
        assert np.all(nodal_mass > 0.0), "grouped lumped mass must be strictly positive"

        sub = MechanicalSubSolver(
            operator=op, solver_set=_mgr.components.solvers, config=cfg, sim=sim
        )
        sub._set_lumped_mass(np.repeat(nodal_mass, 3))

        v = _make_scratch(sim)
        v.from_numpy(np.asarray(sim.Displacement.to_numpy(), dtype=np.float64))
        # grouped K·v alone (reference)
        kv = _make_scratch(sim)
        kv.fill(0.0)
        op.apply_A(v, sim, kv)
        kv_np = kv.to_numpy().copy()
        # K_eff·v via the real implicit-dynamic JVP seam
        beta, dt = 0.25, 1.0
        inv_beta_dt2 = 1.0 / (beta * dt * dt)
        out = _make_scratch(sim)
        out.fill(0.0)
        sub._implicit_dynamic_projected_jvp(
            out, v, inv_beta_dt2=inv_beta_dt2, mass=sub._lumped_mass_ti, constraints=None
        )
        out_np = out.to_numpy()
        expected = kv_np + inv_beta_dt2 * nodal_mass[:, None] * v.to_numpy()
        assert np.allclose(out_np, expected, rtol=1e-10, atol=1e-6 * scale), (
            "grouped K_eff·v must equal grouped K·v + M·v/(beta*dt^2)"
        )
        # The inertia term is non-trivial (mass term dominates at dt=1 here).
        assert np.linalg.norm(out_np - kv_np) > 1e-12

        # --- persistent history: commit step 1, drive a larger step 2 ---
        _reset_state_implicit(sim)
        _set_uniform_strain_implicit(sim, eps1)
        _drive_implicit(op, sim, scratch)
        peeq_after_1 = sim.PEEQ.to_numpy().max()
        _commit(sim)  # archive live -> committed (accepted step)
        stress0_committed = sim.Stress0.to_numpy().copy()
        _set_uniform_strain_implicit(sim, _uniaxial_z(EPS_PLASTIC_2))
        stress_g2, _f2, _k2 = _drive_implicit(op, sim, scratch)
        peeq_after_2 = sim.PEEQ.to_numpy().max()

        assert peeq_after_2 > peeq_after_1 > 0.0, (
            "PEEQ must grow monotonically across accepted implicit-dynamic steps"
        )
        # Step 2 read the COMMITTED base: an independent block_a two-step run with
        # the SAME commit must reproduce grouped element 0 exactly.
        op_a2 = _ungrouped_block_op_implicit(sim, block_a)
        _reset_state_implicit(sim)
        _set_uniform_strain_implicit(sim, eps1)
        _drive_implicit(op_a2, sim, scratch)
        _commit(sim)
        _set_uniform_strain_implicit(sim, _uniaxial_z(EPS_PLASTIC_2))
        stress_a2, _fa2, _ka2 = _drive_implicit(op_a2, sim, scratch)
        assert np.max(np.abs(stress_g2[0] - stress_a2[0])) / scale < 1e-9, (
            "grouped element 0 step-2 stress must match block_a's committed-history run"
        )
        # Sanity: the committed archive genuinely carried step-1 stress into step 2.
        assert np.linalg.norm(stress0_committed) > 1e-12

    # ------------------------------------------------------------------ #
    # Case 2: failure / deliberately-wrong-result detectable.
    # ------------------------------------------------------------------ #
    def test_implicit_dynamic_failure_and_wrong_result_detectable(self, two_hex_sim_implicit):
        """(a) A constitutive failure raised inside a group sub-operator propagates out of the implicit-dynamic residual assembly seam (fail loud)."""
        from tifem.Sim_managers.factories.operator_factory import (
            GroupedMechanicalOperator,
        )
        from tifem.Sim_managers.strategies.sub_solvers.mechanical import (
            MechanicalSubSolver,
        )

        mat_a = _powerlaw_simp_material_implicit(0, region=0, E=E_A, rho=RHO_A)
        mat_b = _powerlaw_model_material_implicit(1, region=1, E=E_B_implicit, rho=RHO_B)
        _mgr, cfg, sim = two_hex_sim_implicit(mat_a)
        block_a = _build_block(mat_a)
        block_b = _build_block(mat_b)
        groups = _two_groups_implicit(mat_a, mat_b, block_a, block_b)

        # (a) fail-loud through the implicit-dynamic residual seam. A raising
        #     sub-operator inside the composite must NOT be swallowed by
        #     MechanicalSubSolver._assemble_implicit_dynamic_residual.
        class _RaisingOp:
            def ndof(self):
                return int(sim.Nnodes)

            def update_operator(self, state, policy=None):
                pass

            def assemble_residual(self, x, state, out_r):
                raise RuntimeError("ticonstit constitutive failure (propagate me)")

            def apply_A(self, v, state, out_y):
                pass

            def apply_precond(self, r, state, out_z):
                pass

        raising_composite = GroupedMechanicalOperator([_RaisingOp()])  # sim=None ⇒ pure fan
        sub_fail = MechanicalSubSolver(
            operator=raising_composite, solver_set=_mgr.components.solvers, config=cfg, sim=sim
        )
        sub_fail._set_lumped_mass(np.ones(int(sim.Displacement.shape[0]) * 3))
        with pytest.raises(RuntimeError, match="constitutive failure"):
            sub_fail._assemble_implicit_dynamic_residual(
                inv_beta_dt2=1.0, mass=sub_fail._lumped_mass_ti, constraints=None
            )

        # (b) committed-vs-live discrimination on the real grouped assembly.
        op = _build_assembly_operator(sim, groups, formulation="small_strain")
        assert sim.PEEQ0 is not None and sim.El_Temp0 is not None  # archive path is live
        eps = _uniaxial_z(EPS_PLASTIC_1)

        def _assemble_with_live(live_stress: float, live_peeq: float) -> np.ndarray:
            # Fix a NON-trivial committed base (a prior yielded step), then poison
            # the LIVE fields.  The kernel must read Stress0 / PEEQ0 / El_Temp0.
            _reset_state_implicit(sim)
            sim.Stress0.from_numpy(np.full(sim.Stress0.to_numpy().shape, 3.0e7))
            sim.PEEQ0.from_numpy(np.full(sim.PEEQ0.to_numpy().shape, 1.0e-3))
            sim.Stress.from_numpy(np.full(sim.Stress.to_numpy().shape, live_stress))
            sim.PEEQ.from_numpy(np.full(sim.PEEQ.to_numpy().shape, live_peeq))
            _set_uniform_strain_implicit(sim, eps)
            sim.dt = 1.0
            op.assemble_residual(x=None, state=None, out_r=None)
            return sim.Stress.to_numpy().copy()

        stress_clean = _assemble_with_live(0.0, 0.0)
        stress_poison = _assemble_with_live(1.0e12, 0.5)
        assert np.array_equal(stress_clean, stress_poison), (
            "converged stress must be INVARIANT to live Stress/PEEQ — reading them as "
            "the return-map base (a live-vs-committed history bug) would be caught here"
        )

        # ... and it IS a function of the committed archive: change Stress0 -> result changes.
        _reset_state_implicit(sim)
        sim.Stress0.from_numpy(np.full(sim.Stress0.to_numpy().shape, 9.0e7))
        sim.PEEQ0.from_numpy(np.full(sim.PEEQ0.to_numpy().shape, 1.0e-3))
        _set_uniform_strain_implicit(sim, eps)
        sim.dt = 1.0
        op.assemble_residual(x=None, state=None, out_r=None)
        stress_other_committed = sim.Stress.to_numpy().copy()
        scale = max(np.max(np.abs(stress_clean)), np.max(np.abs(stress_other_committed)))
        assert np.max(np.abs(stress_other_committed - stress_clean)) / scale > 1e-3, (
            "converged stress must depend on the committed Stress0 archive"
        )

    # ------------------------------------------------------------------ #
    # Case 3: regression of affected builder/application paths.
    # ------------------------------------------------------------------ #
    def test_implicit_dynamic_regression_builder_application_paths(self, two_hex_sim_implicit):
        """(a) A two-group run whose groups share ONE block is byte-identical (rtol=1e-12) to the ungrouped single-block assembly — stress, residual, tangent action, AND the group-aware lumped mass — proving the grouping/mass changes are a numeric no-op for one effective block."""
        from tifem.FE_integrators.FE_integrator_Disp_Plastic import (
            MechanicalIntegrator as PlasticMechanicalIntegrator,
        )
        from tifem.Sim_managers.factories.material_factory import ConstitutiveGroup
        from tifem.Sim_managers.factories.operator_factory import (
            MechanicalOperatorPartial,
        )

        mat_a = _powerlaw_simp_material_implicit(0, region=0, E=E_A, rho=RHO_A)
        _mgr, _cfg, sim = two_hex_sim_implicit(mat_a)
        block_a = sim.Constit  # the manager's own block — shared by both paths
        scratch = _make_scratch(sim)
        eps = _uniaxial_z(EPS_PLASTIC_1)

        # --- (a) grouped (two groups, SAME block) vs ungrouped single block ---
        same_groups = [
            ConstitutiveGroup(None, block_a, np.array([0], dtype=np.int64), (), np.array([0])),
            ConstitutiveGroup(None, block_a, np.array([1], dtype=np.int64), (), np.array([0])),
        ]
        op_grouped = _build_assembly_operator(sim, same_groups, formulation="small_strain")
        _reset_state_implicit(sim)
        _set_uniform_strain_implicit(sim, eps)
        stress_g, f_g, ku_g = _drive_implicit(op_grouped, sim, scratch)
        mass_g = _grouped_lumped_mass_implicit(op_grouped, sim)

        ref_integ = PlasticMechanicalIntegrator(sim)
        ref_integ._formulation = "small_strain"
        ref_integ._geometric_stiffness = False  # block_a already == sim.Constit
        op_ungrouped = MechanicalOperatorPartial(sim, ref_integ, formulation="small_strain")
        _reset_state_implicit(sim)
        _set_uniform_strain_implicit(sim, eps)
        stress_u, f_u, ku_u = _drive_implicit(op_ungrouped, sim, scratch)
        sim.Mass.fill(0.0)
        ref_integ.lumped_mass_matrix()
        mass_u = sim.Mass.to_numpy().copy().reshape(-1)

        np.testing.assert_allclose(stress_g, stress_u, rtol=1e-12, atol=1e-6)
        np.testing.assert_allclose(f_g, f_u, rtol=1e-12, atol=1e-6)
        np.testing.assert_allclose(ku_g, ku_u, rtol=1e-12, atol=1e-6)
        np.testing.assert_allclose(mass_g, mass_u, rtol=1e-12, atol=0.0)

        # --- (b) per-block density on the rho_by_mat-absent fallback path ---
        # Delete the per-element density map so the kernel takes the block-density
        # fallback (self._constit.StressModel.elastic.rho).  Two distinct blocks
        # with distinct densities must produce distinct per-element nodal mass.
        block_a_hi = _build_block(_powerlaw_simp_material_implicit(0, 0, E_A, rho=RHO_A))
        block_b_lo = _build_block(_powerlaw_model_material_implicit(1, 1, E_B_implicit, rho=RHO_B))
        for attr in ("rho_by_mat", "mat_id_ti"):
            if hasattr(sim, attr):
                delattr(sim, attr)
        fb_groups = [
            ConstitutiveGroup(None, block_a_hi, np.array([0], dtype=np.int64), (), np.array([0])),
            ConstitutiveGroup(None, block_b_lo, np.array([1], dtype=np.int64), (), np.array([0])),
        ]
        op_fb = _build_assembly_operator(sim, fb_groups, formulation="small_strain")
        # Every group integrator must have taken the fallback (no rho_by_mat).
        for sub in op_fb.group_operators:
            assert sub.integrator.has_rho_by_mat is False
        mass_fb = _grouped_lumped_mass_implicit(op_fb, sim)
        m0 = mass_fb[ELEM0_ONLY_NODE]  # only element 0 (block_a_hi, RHO_A)
        m1 = mass_fb[ELEM1_ONLY_NODE]  # only element 1 (block_b_lo, RHO_B)
        assert m0 > 0.0 and m1 > 0.0, "block-density fallback produced zero mass"
        ratio = m0 / m1
        assert abs(ratio - RHO_A / RHO_B) < 1e-9, (
            f"group lumped mass must use each block's OWN density: ratio {ratio} "
            f"!= RHO_A/RHO_B {RHO_A / RHO_B}"
        )
        # A wrong impl binding sim.Constit (the first block) would give ratio==1.
        assert abs(ratio - 1.0) > 0.1

        # --- (c) _populate_constit_param_fields glue ---
        self._exercise_populate_constit_param_fields(mat_a, block_a_hi)

    # ------------------------------------------------------------------ #
    # Helper for Case 3 (c): the component_factory glue under focused test.
    # ------------------------------------------------------------------ #
    @staticmethod
    def _exercise_populate_constit_param_fields(mat_a, block):
        from tifem.Sim_managers.config.schema import MaterialConfig
        from tifem.Sim_managers.factories.component_factory import (
            _populate_constit_param_fields,
        )

        mat_cfg = MaterialConfig(**mat_a)
        nelm = 2
        mat_id_orig = np.zeros(nelm, dtype=np.int64)  # both elements -> material 0

        def _cfg(mech_enabled: bool = True):
            return SimpleNamespace(
                physics=SimpleNamespace(
                    mechanics=SimpleNamespace(enabled=mech_enabled, formulation="small_strain")
                ),
                materials=[mat_cfg],
            )

        # (c1) mechanics disabled -> skip (no groups / constit_param_id attached).
        sim_off = SimpleNamespace(
            domain_manager=SimpleNamespace(NELM=nelm, mat_id_orig=mat_id_orig)
        )
        _populate_constit_param_fields(
            sim=sim_off,
            config=_cfg(mech_enabled=False),
            materials={mat_a["id"]: block},
            ti_type=ti.f64,
        )
        assert not hasattr(sim_off, "_constitutive_groups")
        assert not hasattr(sim_off, "constit_param_id")

        # (c2) missing mat_id_orig -> skip (fail-safe, no partial state).
        sim_nomap = SimpleNamespace(domain_manager=SimpleNamespace(NELM=nelm, mat_id_orig=None))
        _populate_constit_param_fields(
            sim=sim_nomap,
            config=_cfg(),
            materials={mat_a["id"]: block},
            ti_type=ti.f64,
        )
        assert not hasattr(sim_nomap, "_constitutive_groups")

        # (c3-new) no pre-existing field -> a fresh i32 field is allocated + filled.
        sim_new = SimpleNamespace(
            domain_manager=SimpleNamespace(NELM=nelm, mat_id_orig=mat_id_orig)
        )
        _populate_constit_param_fields(
            sim=sim_new,
            config=_cfg(),
            materials={mat_a["id"]: block},
            ti_type=ti.f64,
        )
        assert hasattr(sim_new, "_constitutive_groups")
        assert len(sim_new._constitutive_groups) == 1  # one signature -> one group
        cpid_new = sim_new.constit_param_id.to_numpy()
        assert cpid_new.shape == (nelm,)
        np.testing.assert_array_equal(cpid_new, np.zeros(nelm, dtype=np.int32))

        # (c3-existing) an allocator-owned field is written IN PLACE (identity kept).
        owned = ti.field(ti.i32, shape=(nelm,))
        owned.from_numpy(np.array([7, 9], dtype=np.int32))  # sentinel to be overwritten
        sim_exist = SimpleNamespace(
            domain_manager=SimpleNamespace(NELM=nelm, mat_id_orig=mat_id_orig),
            constit_param_id=owned,
        )
        _populate_constit_param_fields(
            sim=sim_exist,
            config=_cfg(),
            materials={mat_a["id"]: block},
            ti_type=ti.f64,
        )
        assert sim_exist.constit_param_id is owned, (
            "existing allocator-owned constit_param_id must be written in place"
        )
        np.testing.assert_array_equal(owned.to_numpy(), np.zeros(nelm, dtype=np.int32))


# --------------------------------------------------------------------------- #
# Material builders
# --------------------------------------------------------------------------- #
def _elastic(material_id: int, region: int, E: float = 210.0e9) -> MaterialConfig:
    return MaterialConfig(
        id=material_id,
        regions=[region],
        type="Elastic",
        Elastic=ElasticParams(E=E, nu=0.3, rho=7800.0),
    )


def _elastic_with_criterion(material_id: int, region: int, criterion: str) -> MaterialConfig:
    return MaterialConfig(
        id=material_id,
        regions=[region],
        type="Elastic",
        Elastic=ElasticParams(E=210.0e9, nu=0.3, rho=7800.0),
        Criterion={"model": criterion},
    )


def _johnson_cook(material_id: int, region: int) -> MaterialConfig:
    return MaterialConfig(
        id=material_id,
        regions=[region],
        type="JohnsonCook",
        Elastic=ElasticParams(E=210000.0, nu=0.3, rho=7850.0),
        Plastic=JohnsonCookParams(
            A=350.0,
            B=525.0,
            n=0.45,
            C=0.015,
            m=1.1,
            edot0=1.0,
            T_ref=293.15,
            T_melt=1793.15,
        ),
        Thermal=ThermalMaterialParams(
            thermal_expansion=1.2e-5,
            specific_heat=460.0,
            QT_factor=0.9,
        ),
    )


class _RecordingOp:
    """Duck-typed FEOperatorBase-compatible sub-operator recording its calls."""

    def __init__(self, tag: str) -> None:
        self.tag = tag
        self.calls: list[tuple] = []

    def ndof(self) -> int:
        return 7

    def update_operator(self, state, policy=None) -> None:
        self.calls.append(("update", state, policy))

    def assemble_residual(self, x, state, out_r) -> None:
        self.calls.append(("residual", x, state, out_r))

    def apply_A(self, v, state, out_y) -> None:
        self.calls.append(("apply_A", v, state, out_y))

    def apply_precond(self, r, state, out_z) -> None:
        self.calls.append(("precond", r, state, out_z))


class TestConstitutiveGroupBuilder:
    """Host-side constitutive group construction and the grouped composite."""

    # ------------------------------------------------------------------ #
    # Success path
    # ------------------------------------------------------------------ #
    def test_constitutive_group_success_path(self):
        """Elements partition by compile-time constitutive signature."""
        elastic0 = _elastic(0, region=1, E=210.0e9)
        elastic1 = _elastic(1, region=2, E=200.0e9)
        jc2 = _johnson_cook(2, region=3)
        # elements: 0,1 -> mat0; 2 -> mat1; 3,4 -> mat2
        mat_id = np.array([0, 0, 1, 2, 2], dtype=np.int64)

        groups, cpid = build_constitutive_groups(
            [elastic0, elastic1, jc2],
            mat_id,
            strain_formulation="small_strain",
        )

        # Two signatures -> two groups (the two Elastic materials share one).
        assert len(groups) == 2
        for g in groups:
            assert isinstance(g, ConstitutiveGroup)
            assert isinstance(g.signature, ConstitutiveSignature)

        by_hardening = {g.signature.hardening_class: g for g in groups}
        assert set(by_hardening) == {"Elastic", "JohnsonCook"}

        elastic_group = by_hardening["Elastic"]
        jc_group = by_hardening["JohnsonCook"]

        # Elements partition disjointly and cover the whole mesh.
        np.testing.assert_array_equal(elastic_group.element_ids, [0, 1, 2])
        np.testing.assert_array_equal(jc_group.element_ids, [3, 4])
        union = np.concatenate([g.element_ids for g in groups])
        np.testing.assert_array_equal(np.sort(union), np.arange(5))

        # The two distinct Elastic E values form two parameter rows; JohnsonCook
        # is a single row.
        assert len(elastic_group.param_rows) == 2
        assert len(jc_group.param_rows) == 1

        # Per-element parameter-row gather: elem0,1 -> mat0 (row0); elem2 -> mat1
        # (row1); the JohnsonCook elements are row0 of their own group.
        np.testing.assert_array_equal(cpid, [0, 0, 1, 0, 0])
        np.testing.assert_array_equal(elastic_group.param_id, [0, 0, 1])
        np.testing.assert_array_equal(jc_group.param_id, [0, 0])

        # A real constitutive object was built for each group (build_material).
        for g in groups:
            assert g.constitutive is not None
            assert hasattr(g.constitutive, "StressModel")

    def test_build_material_called_once_per_signature(self):
        """``build_material`` is invoked exactly once per signature."""
        mats = [_elastic(0, 1, E=210e9), _elastic(1, 2, E=200e9), _johnson_cook(2, 3)]
        mat_id = np.array([0, 1, 2], dtype=np.int64)

        with patch("ticonstit.Mat_Obj_builder.build_material") as mock_build:
            mock_build.return_value = object()
            groups, _ = build_constitutive_groups(mats, mat_id, strain_formulation="small_strain")

        assert mock_build.call_count == 2  # one per signature, not per material
        assert len(groups) == 2

    def test_grouped_operator_fans_over_group_operators(self):
        """``GroupedMechanicalOperator`` fans every call over each group."""
        op_a = _RecordingOp("a")
        op_b = _RecordingOp("b")
        composite = GroupedMechanicalOperator([op_a, op_b])

        assert composite.ndof() == 7

        state, policy = object(), {"force": True}
        x, out_r = object(), object()
        v, out_y = object(), object()

        composite.update_operator(state, policy)
        composite.assemble_residual(x, state, out_r)
        composite.apply_A(v, state, out_y)

        for op in (op_a, op_b):
            kinds = [c[0] for c in op.calls]
            assert kinds == ["update", "residual", "apply_A"]

        # Residual/apply args forwarded verbatim to every group operator.
        assert op_a.calls[1] == ("residual", x, state, out_r)
        assert op_b.calls[2] == ("apply_A", v, state, out_y)

    # ------------------------------------------------------------------ #
    # Failure and wrong-result detection
    # ------------------------------------------------------------------ #
    def test_constitutive_group_wrong_result_detectable(self):
        """Forbidden or wrong grouping is detected."""
        # (a) parameter / orientation leakage into the compile-time signature.
        base = {
            "strain_formulation": "small_strain",
            "criterion_class": "hill48",
            "hardening_class": "JohnsonCook",
            "elastic_class": "isotropic",
            "phase_field_mode": "off",
            "eos_mode": "off",
            "integration_algorithm": "closest_point_projection",
            "dtype": __import__("taichi").f64,
        }
        ConstitutiveSignature.from_mapping(base)  # valid
        with pytest.raises(ValueError, match="orient"):
            ConstitutiveSignature.from_mapping({**base, "orient_id": 0})
        with pytest.raises(ValueError, match=r"[Pp]aram"):
            ConstitutiveSignature.from_mapping({**base, "params": [1.0]})

        # (b) criterion class discriminates the signature even for same type.
        m_j2 = _elastic(0, region=1)
        m_hill = _elastic_with_criterion(1, region=2, criterion="hill48")
        mat_id = np.array([0, 1], dtype=np.int64)
        prebuilt = {0: object(), 1: object()}
        groups_bc, _ = build_constitutive_groups(
            [m_j2, m_hill], mat_id, strain_formulation="small_strain", prebuilt=prebuilt
        )
        assert len(groups_bc) == 2, "materials differing only in criterion class must not be merged"
        assert {g.signature.criterion_class for g in groups_bc} == {"j2", "hill48"}

        # (c) identical parameter blocks -> one row (index tracks params, not id).
        same0 = _elastic(0, region=1, E=210e9)
        same1 = _elastic(1, region=2, E=210e9)  # identical params, different id
        _, cpid_same = build_constitutive_groups(
            [same0, same1],
            np.array([0, 1], dtype=np.int64),
            strain_formulation="small_strain",
            prebuilt={0: object(), 1: object()},
        )
        np.testing.assert_array_equal(cpid_same, [0, 0])  # NOT [0, 1]

        # (d) prebuilt objects are reused — build_material must not be called.
        with patch("ticonstit.Mat_Obj_builder.build_material") as mock_build:
            groups_pb, _ = build_constitutive_groups(
                [same0, same1],
                np.array([0, 1], dtype=np.int64),
                strain_formulation="small_strain",
                prebuilt={0: "reused-object", 1: "unused"},
            )
        mock_build.assert_not_called()
        assert groups_pb[0].constitutive == "reused-object"

        # (e) empty composite operator is rejected.
        with pytest.raises(ValueError, match="at least one"):
            GroupedMechanicalOperator([])

    def test_out_of_range_material_index_rejected(self):
        """A per-element material index outside the material list raises."""
        with pytest.raises(ValueError, match="out of range"):
            build_constitutive_groups(
                [_elastic(0, region=1)],
                np.array([0, 1], dtype=np.int64),  # index 1 has no material
                strain_formulation="small_strain",
                prebuilt={0: object()},
            )

    def test_duplicate_material_ids_rejected(self):
        """Duplicate material ids are rejected (the prebuilt reuse and per-signature group key select by id; a duplicate would silently reuse the wrong prebuilt object)."""
        m0 = _elastic(0, region=1, E=210e9)
        dup = _elastic(0, region=2, E=200e9)  # SAME id, different params
        with pytest.raises(ValueError, match=r"unique|duplicate"):
            build_constitutive_groups(
                [m0, dup],
                np.array([0, 1], dtype=np.int64),
                strain_formulation="small_strain",
                prebuilt={0: object()},
            )

    # ------------------------------------------------------------------ #
    # Fail-loud guards on the grouped composite
    # ------------------------------------------------------------------ #
    def test_grouped_operator_rejects_multi_param_row_group(self):
        """``build_grouped_mechanical_operator`` rejects a group carrying more than one distinct parameter row."""
        from tifem.Sim_managers.factories.operator_factory import (
            build_grouped_mechanical_operator,
        )

        m0 = _elastic(0, region=1, E=210.0e9)
        m1 = _elastic(1, region=2, E=200.0e9)  # same signature, different E
        groups, _ = build_constitutive_groups(
            [m0, m1],
            np.array([0, 1], dtype=np.int64),
            strain_formulation="small_strain",
            prebuilt={0: object(), 1: object()},
        )
        assert len(groups) == 1  # one signature
        assert len(groups[0].param_rows) == 2  # two distinct parameter rows
        # The guard fires before any integrator/sim use, so a stub sim suffices.
        with pytest.raises(NotImplementedError, match=r"parameter row|constit_param_id"):
            build_grouped_mechanical_operator(object(), groups)

    def test_grouped_operator_rejects_external_loads_and_cohesive(self):
        """The grouped composite fails loud on a bc_context carrying nonzero external loads OR a cohesive contribution."""

        class _FakeBC:
            def __init__(self, loads):
                self.loads = loads

        # (a) nonzero external loads via bc_context (sim=None pure dispatcher).
        composite = GroupedMechanicalOperator([_RecordingOp("a")])
        composite.bc_context = _FakeBC(loads=[object()])  # one Neumann load
        for call in (
            lambda: composite.assemble_residual(object(), object(), object()),
            lambda: composite.apply_A(object(), object(), object()),
            lambda: composite.update_operator(object(), None),
        ):
            with pytest.raises(NotImplementedError, match=r"external-load|f_ext"):
                call()

        # An EMPTY loads list does NOT trip the guard (byte-identical fan-out).
        composite.bc_context = _FakeBC(loads=[])
        composite.assemble_residual(object(), object(), object())  # must not raise

        # (b) a resolvable cohesive element on sim trips the guard.
        class _FakeKtan:
            shape = (1, 24, 24)  # real cohesive: dense (nelem, ndof, ndof)

        class _FakeCohesive:
            Ktangent = _FakeKtan()
            connectivity = object()
            nnodes = 2

            def Calc_Inner_Force_Cohesive(self, *a, **k):
                pass

            def Calc_Element_Stiffness_Cohesive(self, *a, **k):
                pass

        class _FakeSimWithCohesive:
            cohesive_element = _FakeCohesive()

        comp_coh = GroupedMechanicalOperator([_RecordingOp("a")], sim=_FakeSimWithCohesive())
        with pytest.raises(NotImplementedError, match=r"[Cc]ohesive"):
            comp_coh.assemble_residual(object(), object(), object())

    # ------------------------------------------------------------------ #
    # Regression: single-signature grouping is a no-op
    # ------------------------------------------------------------------ #
    def test_constitutive_group_regression_builder_paths(self):
        """single-signature run reproduces the ungrouped object."""
        elastic = _elastic(0, region=1, E=210.0e9)
        mat_id = np.array([0, 0, 0], dtype=np.int64)

        groups, cpid = build_constitutive_groups(
            [elastic], mat_id, strain_formulation="small_strain"
        )

        assert len(groups) == 1
        g = groups[0]
        np.testing.assert_array_equal(g.element_ids, [0, 1, 2])
        assert len(g.param_rows) == 1
        np.testing.assert_array_equal(cpid, [0, 0, 0])  # no-op gather
        np.testing.assert_array_equal(g.param_id, [0, 0, 0])

        # Numerically identical to the ungrouped MaterialFactory build.
        reference = MaterialFactory.create([elastic])[0]
        assert type(g.constitutive) is type(reference)
        assert pytest.approx(reference.StressModel.elastic.E, rel=1e-10) == (
            g.constitutive.StressModel.elastic.E
        )
        assert pytest.approx(reference.StressModel.elastic.nu, rel=1e-10) == (
            g.constitutive.StressModel.elastic.nu
        )

        # All-same-signature multi-material also collapses to one no-op group.
        elastic_a = _elastic(0, region=1, E=210e9)
        elastic_b = _elastic(1, region=2, E=210e9)
        groups2, cpid2 = build_constitutive_groups(
            [elastic_a, elastic_b],
            np.array([0, 1, 0, 1], dtype=np.int64),
            strain_formulation="small_strain",
        )
        assert len(groups2) == 1
        np.testing.assert_array_equal(cpid2, [0, 0, 0, 0])
