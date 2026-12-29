"""Tiny 2-D three-phase KKS fixture shared by the implicit-strategy tests (issue #977).

Same physics family as demo ``01a_three_phase_liquid_layer_gb_2d`` (CASE_2 init, Neumann
faces) on a 12x6 grid. ``subcycled_c_plan`` is a plan-level sub-cycle of the explicit
concentration update (``compute_primary_terms`` as the re-partition) for tests that bypass the
strategy; the production path is ``ImplicitFDStrategy(concentration_update="subcycled")``.
"""

from __future__ import annotations

import math
from typing import Any

import taichi as ti

from tipf.bcs.runtime import BoundaryPlan
from tipf.bcs.schema import BCConfig, FieldBCConfig
from tipf.grid import grid_2D
from tipf.Models.contracts import ExplicitFDStepPlan
from tipf.Models.kks import KKSModel
from tipf.Models.registry import BoundaryFieldSpec


def kks_dict(newton_tol: float = 1.0e-6) -> dict[str, Any]:
    """Legacy-shaped dict for the 12x6 three-phase, one-species KKS fixture."""
    return {
        "time_step": 1.0e-9,
        "number_of_steps": 10,
        "showFrameFrequency": 5,
        "space_step": 1.0e-9,
        "physical_domain": (12.0e-9, 6.0e-9),
        "number_of_cells_in_the_interface": 4,
        "dimensions": 2,
        "time_factor": 1.0e-5,
        "length_factor": 1.0e-9,
        "energy_factor": 1.0e9,
        "interface_energy_12": 1.0,
        "interface_energy_13": 1.0,
        "interface_energy_23": 1.0,
        "mobility_12": 1.0e-14,
        "mobility_13": 1.0e-12,
        "mobility_23": 1.0e-12,
        "gas_constant": 8.31446,
        "molar_volume": 1.0e-5,
        "diffusion_phase_1_species_11": 1.0e-12,
        "diffusion_phase_2_species_11": 1.0e-12,
        "diffusion_phase_3_species_11": 1.0e-10,
        "solvent_melting_temp": 1000.0,
        "number_of_phases": 3,
        "number_of_species": 1,
        "slope_phase_1_specie_1": -10000.0,
        "slope_phase_2_specie_1": -10000.0,
        "slope_phase_3_specie_1": -105.0,
        "Newton_solve_iterations": 300,
        "Newton_norm_tolarence": newton_tol,
        "Newton_res_tolarence": newton_tol,
        "stencil": 3,
        "Initialization_case": "CASE_2",
        "Antitrapping_correction_phases_12": 0,
        "Antitrapping_correction_phases_13": 1,
        "Antitrapping_correction_phases_23": 1,
        "Mobility_correction_phases_12": 0,
        "Mobility_correction_phases_13": 1,
        "Mobility_correction_phases_23": 1,
        "Boundary_conditions": "neumann",
        "folder_path": "kks_fixture",
    }


def build_kks(
    d: dict[str, Any],
    folder: str,
    dtype=ti.f64,
    *,
    clamp_dt: tuple[str, ...] = ("phi", "c"),
    anisotropy: Any = None,
) -> KKSModel:
    """Build the fixture model with uniform Neumann faces on ``phis`` and ``c``.

    ``clamp_dt=()`` lifts the model's explicit ``dt`` clamps, as the manager does for an
    ``implicit_fd`` run whose concentration update is not ``explicit``. ``anisotropy`` is an
    anisotropy kernel; ``None`` is isotropic.
    """
    grid = grid_2D(d)
    specs = (BoundaryFieldSpec("phis", 3), BoundaryFieldSpec("c", 1))
    plan = BoundaryPlan.compile(
        BCConfig(fields={s.name: FieldBCConfig.uniform("neumann", 2) for s in specs}),
        specs,
        grid,
        dtype,
    )
    return KKSModel(
        d,
        grid,
        str(folder) + "/",
        dtype=dtype,
        anisotropy=anisotropy,
        boundary_plan=plan,
        clamp_dt=clamp_dt,
    )


def subcycled_c_plan(model: KKSModel, n_sub: int) -> ExplicitFDStepPlan:
    """The model's step plan with ``compute_c`` replaced by ``n_sub`` sub-steps at ``dt / n_sub``.

    Sub-steps after the first re-partition ``c_i`` through ``compute_primary_terms``; the
    antitrapping current stays at its macro-step value.
    """
    plan = model.explicit_fd_step_plan()

    def subcycled_c() -> None:
        dt = float(model.dt[None])
        model.dt[None] = dt / n_sub
        try:
            for q in range(n_sub):
                if q:
                    model.compute_primary_terms()
                model.compute_c()
        finally:
            model.dt[None] = dt

    return ExplicitFDStepPlan(
        pre_advance=plan.pre_advance, advance=plan.advance, post_advance=(subcycled_c,)
    )


def substeps_for(model: KKSModel, dt: float) -> int:
    """``ceil(dt / dt_c)``: the sub-step count that keeps every sub-step at or below ``dt_c``."""
    return max(1, math.ceil(dt / model.dt_c - 1e-12))
