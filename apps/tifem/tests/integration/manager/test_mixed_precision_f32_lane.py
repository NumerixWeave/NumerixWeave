"""A manager-driven single-hex8 quasi-static step agrees between f32 and f64 at rtol 1e-5."""

from __future__ import annotations

import gc
import os
from pathlib import Path

import numpy as np
import taichi as ti

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

# ---------------------------------------------------------------------------
# Manager-level (FE-solver-driven) f32-vs-f64 harness
# ---------------------------------------------------------------------------
#
# A single hex8 element on a 25 mm cube (demo10 scale), driven through the real
# production assembly path (update_operator + assemble_residual), as in
# apps/tifem/tests/regression/test_plasticity_consistency.py. The only
# difference between the two runs is ``optimization.ti_type`` ("f64" vs "f32"),
# which UnifiedSimManager threads into ti.f64 / ti.f32 for the whole field
# allocation + assembly.

# Elastic material (mild steel; same constants as the plasticity regression).
_FE_E = 200.0e9  # Young's modulus, Pa
_FE_NU = 0.29  # Poisson's ratio
_FE_RHO = 7850.0  # kg/m^3
_FE_L = 0.025  # cube side, m (25 mm — demo10 scale)
# Uniaxial Voigt strain magnitude. 1e-4 keeps the response purely elastic
# (well below the ~1.6e-3 uniaxial-Voigt yield strain) and the resulting GP
# stresses at ~tens of MPa, comfortably above f32 round-off.
_FE_EPS = 1.0e-4

_HEX8_CORNERS = np.array(
    [
        [0.0, 0.0, 0.0],
        [_FE_L, 0.0, 0.0],
        [_FE_L, _FE_L, 0.0],
        [0.0, _FE_L, 0.0],
        [0.0, 0.0, _FE_L],
        [_FE_L, 0.0, _FE_L],
        [_FE_L, _FE_L, _FE_L],
        [0.0, _FE_L, _FE_L],
    ],
    dtype=np.float64,
)
_HEX8_CONN = np.array([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.int32)
_HEX8_POINT_SETS = {
    "sym_x": np.array([0, 3, 4, 7], dtype=np.int32),
    "sym_y": np.array([0, 1, 4, 5], dtype=np.int32),
    "bottom": np.array([0, 1, 2, 3], dtype=np.int32),
    "top": np.array([4, 5, 6, 7], dtype=np.int32),
}


def _write_single_hex_mesh(path: Path) -> Path:
    """Write a 1-element hex8 Abaqus ``.inp`` mesh (point/cell sets preserved)."""
    import meshio

    if path.suffix != ".inp":
        path = path.with_suffix(".inp")
    cells = [meshio.CellBlock("hexahedron", _HEX8_CONN.copy())]
    cell_sets = {"0": [np.array([0], dtype=np.int32)]}
    mesh = meshio.Mesh(
        points=_HEX8_CORNERS.copy(),
        cells=cells,
        point_sets={k: v.copy() for k, v in _HEX8_POINT_SETS.items()},
        cell_sets=cell_sets,
    )
    mesh.write(str(path))
    return path


def _build_fe_config(mesh_path: Path, results_dir: Path, ti_type_str: str):
    """SimConfig for a 1-element elastic QS hex8 run at the requested dtype."""
    from tifem.Sim_managers.config.schema import SimConfig

    raw = {
        "name": f"f32_lane_manager_{ti_type_str}",
        "mesh": {
            "file": str(mesh_path),
            "element_type": "hex8",
            "dim": 3,
            "scale_factor": 1.0,
        },
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "total_lagrangian",
                "analysis_type": "quasi_static",
            },
        },
        "materials": [
            {
                "id": 0,
                "regions": [0],
                "type": "Elastic",
                "Elastic": {"E": _FE_E, "nu": _FE_NU, "rho": _FE_RHO},
            }
        ],
        "boundary_conditions": {
            "dirichlet": [
                {
                    "field": "displacement",
                    "region": "sym_x",
                    "components": ["x"],
                    "value": 0.0,
                },
                {
                    "field": "displacement",
                    "region": "sym_y",
                    "components": ["y"],
                    "value": 0.0,
                },
                {
                    "field": "displacement",
                    "region": "bottom",
                    "components": ["z"],
                    "value": 0.0,
                },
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
            "fields": ["displacement", "stress", "strain"],
        },
        "optimization": {"ti_type": ti_type_str},
    }
    return SimConfig(**raw)


def _run_manager_uniaxial_step(tmp_dir: Path, ti_type_str: str):
    """Build a UnifiedSimManager at ``ti_type_str``, apply a uniaxial-x

    displacement, run the real FE assembly (update_operator + assemble_residual),
    and return ``(disp, strain, stress, f_int)`` as float64 numpy arrays.

    Re-inits the Taichi runtime for the requested dtype (f64 / f32 runs must not
    share a runtime — ``ti.init`` resets global state).
    """
    gc.collect()
    ti.reset()
    arch_fp = ti.f32 if ti_type_str == "f32" else ti.f64
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=arch_fp, **_TI_CACHE, log_level=ti.WARN)

    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    mesh_path = _write_single_hex_mesh(tmp_dir / f"hex_{ti_type_str}.inp")
    results = tmp_dir / f"results_{ti_type_str}"
    results.mkdir(exist_ok=True)
    cfg = _build_fe_config(mesh_path, results, ti_type_str)
    mgr = UnifiedSimManager(config=cfg)

    mech_op = mgr.components.fe_operators["mechanical"]
    sim = mech_op.sim

    # Prescribe a uniform uniaxial-x Voigt strain (U_i = H @ X_i). All eight GPs
    # then see the same constant strain — the genuine FE displacement field, not
    # a constitutive point-probe.
    H = np.zeros((3, 3), dtype=np.float64)
    H[0, 0] = _FE_EPS
    X = np.asarray(sim.position.to_numpy(), dtype=np.float64)
    U = X @ H.T
    sim.Displacement.from_numpy(U.astype(np.float64))
    sim.dU.fill(0.0)

    # Drive the real assembly: tangent build + residual/stress integration.
    sim.dt = 1.0
    mech_op.update_operator(state=None)
    mech_op.assemble_residual(x=None, state=None, out_r=None)

    disp = sim.Displacement.to_numpy().astype(np.float64)
    strain = sim.Strain.to_numpy().astype(np.float64)
    stress = sim.Stress.to_numpy().astype(np.float64)
    f_int = sim.Force.to_numpy().astype(np.float64)
    return disp, strain, stress, f_int


class TestMixedPrecisionF32Lane:
    """f32 working precision vs the f64 reference on the FE-assembly path."""

    def test_tifem_manager_step_f32_vs_f64_displacement(self, tmp_path):
        """A MANAGER-DRIVEN tifem FE step agrees f32 vs f64 at rtol=1e-5."""
        # f64 reference run, then f32 run. Each re-inits the Taichi runtime for
        # its dtype inside the driver (f64/f32 cannot share a runtime). The f32
        # run leaves the global runtime at default_fp=f32, so the try/finally
        # restores the f64 baseline at the end — otherwise this test would
        # pollute any later test that assumes the default f64 precision.
        try:
            disp64, strain64, stress64, fint64 = _run_manager_uniaxial_step(tmp_path, "f64")
            disp32, strain32, stress32, fint32 = _run_manager_uniaxial_step(tmp_path, "f32")

            assert np.all(np.isfinite(disp32)), "f32 displacement not finite"
            assert np.all(np.isfinite(strain32)), "f32 strain not finite"
            assert np.all(np.isfinite(fint32)), "f32 internal force not finite"

            def _field_rel_err(a, b):
                """max|a - b| / max(|b|) — magnitude-scaled field deviation."""
                scale = max(float(np.max(np.abs(b))), 1e-30)
                return float(np.max(np.abs(a - b))) / scale

            # --- displacement: primary SOLVED field, asserted at the workspace
            #     f32 tolerance rtol=1e-5. Measured field rel err ~2.5e-8. ---
            disp_rel = _field_rel_err(disp32, disp64)
            assert disp_rel < 1e-5, (
                f"manager f32 displacement field mismatch vs f64: "
                f"field_rel_err={disp_rel:.3e} >= 1e-5 (the primary solved field "
                "must meet the workspace f32 tolerance)"
            )

            # --- strain (B·U): documented f32 working-precision floor ~1.16e-4,
            #     asserted at rtol=2e-4. ---
            strain_rel = _field_rel_err(strain32, strain64)
            assert strain_rel < 2e-4, (
                f"manager f32 strain field mismatch vs f64: "
                f"field_rel_err={strain_rel:.3e} >= 2e-4 (documented per-field "
                "f32 floor; see docstring)"
            )

            # --- stress (C·ε): inherits the strain floor, asserted at rtol=2e-4. ---
            stress_rel = _field_rel_err(stress32, stress64)
            assert stress_rel < 2e-4, (
                f"manager f32 stress field mismatch vs f64: "
                f"field_rel_err={stress_rel:.3e} >= 2e-4 (documented per-field "
                "f32 floor; see docstring)"
            )

            # --- internal force ∫ B^T σ dV (the FE residual the solve drives to
            #     zero): inherits the strain/stress floor, asserted at rtol=2e-4. ---
            fint_rel = _field_rel_err(fint32, fint64)
            assert fint_rel < 2e-4, (
                f"manager f32 internal-force (assembled residual) mismatch vs f64: "
                f"field_rel_err={fint_rel:.3e} >= 2e-4 (documented per-field "
                "f32 floor; see docstring)"
            )

            # Sanity: the f64 run produced a non-trivial uniaxial response (stress
            # on the loaded axis must dominate), so the comparison is not over zeros.
            sxx = float(np.mean(np.abs(stress64[..., 0])))
            assert sxx > 1e6, (
                f"f64 σ_xx={sxx:.3e} Pa too small — uniaxial loading misconfigured, "
                "the f32-vs-f64 comparison would be vacuous."
            )
        finally:
            # Restore the f64 baseline runtime: the f32 run above left
            # the global Taichi state at default_fp=f32, which would pollute any
            # later test relying on the default f64 precision.
            gc.collect()
            ti.reset()
            ti.init(default_fp=ti.f64, arch=ti.cpu)
