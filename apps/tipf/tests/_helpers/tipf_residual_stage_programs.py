"""Rank program: ``implicit_fd`` against residual evaluations that run the full stages.

:func:`rank_against_full_stages` runs inside :func:`tidist.testing.run_ranks` children (CPU
Taichi, one thread, loopback transport) and must stay importable by module name. The library
run holds NaN in every output a residual evaluation leaves out, before each of them.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import tipf_implicit_slab_programs as binary
import tipf_kks_implicit_programs as kks
from tipf_kks_slab_programs import Views, full_array

#: Outputs no residual evaluation may write.
UNREAD = {
    "binary": ("energy_density",),
    "kks": ("energy_density", "antitrapping_current", "D_phi_i", "M_field"),
}

STEPS = 3

#: key -> (model, scenario, ``solver.implicit`` options). The slab cases also run serially.
SLAB_CASES: dict[str, tuple[str, str, dict[str, Any]]] = {
    "binary_2d": ("binary", "implicit_2d_dirichlet_x", {}),
    "binary_3d": ("binary", "implicit_3d_mixed", {}),
    "kks_2d_explicit": ("kks", "phis_dirichlet_2d", {}),
    "kks_2d_subcycled": ("kks", "reservoir_2d", {"concentration_update": "subcycled"}),
    "kks_2d_linear": ("kks", "mixed_policies_2d", {"concentration_update": "linearly_implicit"}),
    "kks_3d_explicit": ("kks", "neumann_3d", {}),
}
SERIAL_CASES: dict[str, tuple[str, str, dict[str, Any]]] = {
    "kks_live_gate": ("kks", "neumann_2d", {"phi_gate": "live"}),
    "kks_live_prefactor": ("kks", "neumann_2d", {"lagged_prefactor": False}),
    "kks_live_both": ("kks", "neumann_2d", {"phi_gate": "live", "lagged_prefactor": False}),
    "kks_3d_subcycled": ("kks", "neumann_3d", {"concentration_update": "subcycled"}),
    "kks_3d_linear": ("kks", "neumann_3d", {"concentration_update": "linearly_implicit"}),
}
#: Serial cases with a mechanical driving force of the reduced energy density given here.
MECHANICAL_CASES: dict[str, tuple[str, str, dict[str, Any]]] = {
    "binary_mechanical": ("binary", "implicit_2d_dirichlet_x", {}),
    "kks_mechanical": ("kks", "neumann_2d", {}),
}
MECHANICAL_FORCE = 0.05
#: Serial runs of one f32 process.
F32_CASES = {
    key: {**SLAB_CASES, **SERIAL_CASES}[key]
    for key in ("binary_2d", "binary_3d", "kks_2d_explicit", "kks_2d_linear", "kks_3d_subcycled")
}

#: ``||F||`` tolerance and difference step of an f32 solve; the f64 defaults are below its noise.
F32_NEWTON_TOL = 1.0e-4
F32_DIFFERENCE_STEP = 1.0e-2


def run_full_stages(strategy: Any) -> None:
    """Make every residual evaluation of ``strategy`` run the stages of the accepted state."""
    strategy._step_plan = replace(strategy._step_plan, residual_stages=())


def poison_unread(strategy: Any, names: tuple[str, ...]) -> list[int]:
    """Fill the fields ``names`` with NaN before every residual evaluation of ``strategy`` and
    check after it that all of them are still NaN everywhere; returns the evaluation counter."""
    model, evaluate, count = strategy._model, strategy._eval_residual, [0]

    def poisoned() -> None:
        for name in names:
            getattr(model, name).fill(float("nan"))
        evaluate()
        count[0] += 1
        written = [n for n in names if not np.isnan(getattr(model, n).to_numpy()).all()]
        assert not written, f"a residual evaluation wrote {written}"
        assert np.isfinite(strategy._F.to_numpy()).all()

    strategy._solver.set_residual(poisoned)
    return count


def model_state(model: Any, get: Any) -> dict[str, np.ndarray]:
    """Every field of ``model`` a step leaves behind, through ``get(field)``."""
    names = ("phis", "phis_rates", "energy_density")
    stored = getattr(model, "storage_fields", None)
    fields = stored() if callable(stored) else {name: getattr(model, name) for name in names}
    return {name: get(field) for name, field in fields.items()}


def record_steps(strategy: Any, model: Any, get: Any) -> list[dict[str, Any]]:
    """Make ``strategy.step`` append its state, solve outcome and diagnostics to the result."""
    step, steps = strategy.step, []

    def recorded(index: int) -> Any:
        result = step(index)
        solve = strategy.last_result
        diagnostics = getattr(model, "owned_diagnostics", dict)()
        steps.append(
            {
                "state": model_state(model, get),
                "solve": (solve["status"], solve["iters"], solve["total_krylov_iters"]),
                "residual": solve["F_norm"],
                "evaluations": strategy._solver.residual_evaluations,
                "concentration": (result.c_substeps, result.c_linear_iters),
                "diagnostics": diagnostics,
            }
        )
        return result

    strategy.step = recorded
    return steps


def _config(case: tuple[str, str, dict], directory: Path, *, slab: bool, ti_type: str) -> dict:
    model, name, options = case
    decomposition = "x_slab" if slab else "none"
    if model == "binary":
        raw = binary.implicit_config(
            name, directory, decomposition=decomposition, newton_tol=1.0e-8, n_steps=STEPS
        )
        raw["solver"]["implicit"].update(options)
    else:
        raw = kks.kks_implicit_config(
            name,
            directory,
            decomposition=decomposition,
            n_steps=STEPS,
            update=options.get("concentration_update", "explicit"),
            options=options,
        )
    if ti_type == "f32":
        raw["solver"]["implicit"]["newton_tol"] = F32_NEWTON_TOL
        if model == "kks":
            raw["solver"].update(newton_norm_tol=1.0e-6, newton_res_tol=1.0e-6)
    raw["output"]["frequency"] = 1
    raw["optimization"] = {"ti_type": ti_type}
    return raw


class UniformForce:
    """A uniform mechanical driving force, antisymmetric in the phase pair."""

    version = "mechanical-driving-force-v1"
    description = "uniform antisymmetric force"

    def __init__(self, shape: tuple[int, ...], value: float) -> None:
        import taichi as ti

        self._fields = {sign: ti.field(ti.f64, shape=shape) for sign in (1, -1)}
        for sign, field in self._fields.items():
            field.fill(sign * value)

    def delta_f(self, phase_a: int, phase_b: int) -> Any:
        return self._fields[1 if phase_a > phase_b else -1]


def _run(
    case: Any, directory: Path, context: Any, ti_type: str, *, full: bool, force: bool = False
) -> dict[str, Any]:
    from tipf.Sim_managers.config.schema import SimConfig
    from tipf.Sim_managers.unified_manager import UnifiedSimManager

    raw = _config(case, directory, slab=context is not None, ti_type=ti_type)
    provider = None
    if force:
        raw["physics"]["mechanical_coupling"] = {"enabled": True, "provider": "uniform"}
        grid = raw["grid"]
        shape = tuple(round(n / grid["space_step"]) + 1 for n in grid["physical_domain"])
        provider = UniformForce(shape, MECHANICAL_FORCE)
    config = SimConfig.model_validate(raw)
    manager = UnifiedSimManager(config, mechanical_driving_force=provider, context=context)
    model, strategy = manager._legacy_model, manager._strategy
    if case[0] == "binary":
        views: Any = binary._Views(manager)
        views.perturb()
    else:
        views = Views(manager)
        views.perturb(kks.AMPLITUDES)
    if ti_type == "f32":
        strategy._solver.finite_diff_epsilon = F32_DIFFERENCE_STEP
    # The live gate may stall; the two runs must then stall alike.
    strategy._raise_on_nonconvergence = context is not None
    counted = None
    if full:
        run_full_stages(strategy)
    else:
        counted = poison_unread(strategy, UNREAD[case[0]])
    get = views.get if context is not None else full_array
    steps = record_steps(strategy, model, get)
    exchange = getattr(manager, "_halo_exchange", None)
    before = 0 if exchange is None else exchange.refreshes
    manager.run()
    return {
        "steps": steps,
        "poisoned": None if counted is None else counted[0],
        "exchanges": 0 if exchange is None else exchange.refreshes - before,
    }


def rank_against_full_stages(
    ctx: Any, slab: list[str], serial: list[str], root: str, ti_type: str
) -> dict[str, tuple[dict, dict]]:
    """``(library, reference)`` of the cases on this rank's slab and, on rank 0, serially."""
    cases = {**SLAB_CASES, **SERIAL_CASES, **MECHANICAL_CASES}
    runs = [("x_slab", ctx, slab)]
    if ctx.rank == 0:
        runs.append(("serial", None, serial))
    return {
        f"{where}/{key}": tuple(
            _run(
                cases[key],
                Path(root) / where / key / name,
                context,
                ti_type,
                full=full,
                force=key in MECHANICAL_CASES,
            )
            for name, full in (("library", False), ("reference", True))
        )
        for where, context, keys in runs
        for key in keys
    }


__all__ = [
    "F32_CASES",
    "MECHANICAL_CASES",
    "SERIAL_CASES",
    "SLAB_CASES",
    "STEPS",
    "UNREAD",
    "model_state",
    "poison_unread",
    "rank_against_full_stages",
    "record_steps",
    "run_full_stages",
]
