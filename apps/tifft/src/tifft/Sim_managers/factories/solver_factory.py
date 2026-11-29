"""Dispatch typed solver configs to :mod:`tisolvers` solver instances.

Entry point: :class:`SolverFactory`, returning a :class:`SolverBundle` that carries the
solver, its solve kwargs (``rtol``/``atol``/``maxiter``) and the preconditioner *choice*;
preconditioners are instantiated by the strategy layer once the operator diagonal exists.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import taichi as ti

from tifft.Sim_managers.config.schema import (
    BOX_CONSTRAINED_DAMAGE_SOLVERS,
    DamageSolverConfig,
    MechanicalSolverConfig,
    PhiSolverConfig,
)
from tisolvers.damage import (
    FISTASolver,
    HybridDamageSolver,
    PDASCGSolver,
    PDASVISolver,
)
from tisolvers.linear import (
    BiCGSTABSolver,
    CGPCGSolver,
    FGMRESSolver,
    GMRESSolver,
    MINRESSolver,
)
from tisolvers.nonlinear import LBFGSBoxAdapter
from tisolvers.utils.layout import Layout


@dataclass(frozen=True)
class SolverBundle:
    """Solver + downstream-ready solve kwargs + preconditioner choice."""

    solver: Any
    solver_kind: str
    preconditioner_choice: str
    solve_kwargs: dict[str, Any] = field(default_factory=dict)


_MECHANICAL_DISPATCH: dict[str, type] = {
    "cg": CGPCGSolver,
    "gmres": GMRESSolver,
    "fgmres": FGMRESSolver,
    "bicgstab": BiCGSTABSolver,
    # MINRES: the finite-strain plastic consistent tangent is symmetric but indefinite (CG stalls).
    "minres": MINRESSolver,
}

_INNER_DISPATCH: dict[str, type] = {
    "cg": CGPCGSolver,
    "minres": MINRESSolver,
    "gmres": GMRESSolver,
}

_DAMAGE_DISPATCH: dict[str, type] = {
    "cg": CGPCGSolver,
    "fista": FISTASolver,
    "pdas_cg": PDASCGSolver,
    "pdas_vi": PDASVISolver,
    "hybrid": HybridDamageSolver,
    # True-energy bounded minimiser: energy/gradient closures, no operator/RHS.
    "lbfgs_b": LBFGSBoxAdapter,
}

# Damage solvers that project every phi iterate onto ``[phi_old, 1]`` (not plain ``cg``).
# With a box-constrained solver the history drive must be the current step's ``psi``,
# not ``max(H_old, psi)``: imposing irreversibility twice inflates the drive after unloading.
# Every newly wired damage solver must be classified explicitly.
assert set(_DAMAGE_DISPATCH) >= BOX_CONSTRAINED_DAMAGE_SOLVERS, (
    "BOX_CONSTRAINED_DAMAGE_SOLVERS names a solver absent from "
    "_DAMAGE_DISPATCH; keep the two in sync."
)


# State-aware stopping knobs each damage solver accepts; others are rejected, never dropped,
# so a user-set tolerance is never silently unapplied.
_STATE_STOPPING_SUPPORT: dict[str, frozenset[str]] = {
    "cg": frozenset(),
    "fista": frozenset({"atol_state", "dtol", "active_frac_cap"}),
    "pdas_cg": frozenset({"atol_state"}),
    "pdas_vi": frozenset({"atol_state"}),
    "hybrid": frozenset({"atol_state"}),
    "lbfgs_b": frozenset({"dtol"}),
}

assert set(_STATE_STOPPING_SUPPORT) == set(_DAMAGE_DISPATCH), (
    "_STATE_STOPPING_SUPPORT must classify every damage solver in "
    "_DAMAGE_DISPATCH, one way or the other."
)


def imposes_damage_bounds(solver_type: str) -> bool:
    """``True`` when ``solver_type`` projects phi onto ``[phi_old, 1]``; unknown names ->
    ``False``.
    """
    return str(solver_type) in BOX_CONSTRAINED_DAMAGE_SOLVERS


#: tisolvers' hard cap on a GMRES/FGMRES Krylov basis allocation.
_MAX_KRYLOV_BASIS = 100


def _restart_escalation_ceiling(restart: int) -> int:
    """Allocation ceiling ``min(2 * restart, 100)`` so NewtonKrylov can widen a stalled restart.

    see lesson L382
    """
    return min(2 * int(restart), _MAX_KRYLOV_BASIS)


class SolverFactory:
    """Build :class:`SolverBundle` instances from typed config sections."""

    @staticmethod
    def build_mechanical(
        cfg: MechanicalSolverConfig,
        layout: Layout,
        dtype: ti.DataType = ti.f64,
    ) -> SolverBundle:
        """Build the mechanical Krylov solver; ``cg`` plus a preconditioner selects PCG."""
        try:
            cls = _MECHANICAL_DISPATCH[cfg.linear_solver]
        except KeyError as exc:
            raise ValueError(
                f"Unknown mechanical linear_solver {cfg.linear_solver!r}; "
                f"expected one of {sorted(_MECHANICAL_DISPATCH)}."
            ) from exc

        is_pcg = cfg.linear_solver == "cg" and cfg.preconditioner != "none"
        # use_precond only on the PCG branch: the z workspace is ~9.7 GB at 512³ mat3 f64.
        kwargs: dict[str, Any] = {"layout": layout, "dtype": dtype}
        if cls is CGPCGSolver and is_pcg:
            kwargs["use_precond"] = True
        if cls is FGMRESSolver or cls is GMRESSolver:
            # krylov_restart is the Arnoldi cycle; the basis is allocated up to
            # krylov_max_restart (default min(2 * restart, 100)) so a stall can widen it.
            kwargs["restart"] = int(cfg.krylov_restart)
            kwargs["max_restart"] = (
                int(cfg.krylov_max_restart)
                if cfg.krylov_max_restart is not None
                else _restart_escalation_ceiling(kwargs["restart"])
            )
        solver = cls(**kwargs)

        kind = "pcg" if is_pcg else cfg.linear_solver
        solve_kwargs = {"rtol": cfg.rtol, "maxiter": cfg.krylov_maxiter}
        if cfg.atol is not None:
            solve_kwargs["atol"] = cfg.atol

        return SolverBundle(
            solver=solver,
            solver_kind=kind,
            preconditioner_choice=cfg.preconditioner,
            solve_kwargs=solve_kwargs,
        )

    @staticmethod
    def build_damage(
        cfg: PhiSolverConfig,
        layout: Layout,
        dtype: ti.DataType = ti.f32,
    ) -> SolverBundle:
        """Build the damage / phase-field outer solver (``ti.f32`` default for GPU throughput)."""
        try:
            cls = _DAMAGE_DISPATCH[cfg.type]
        except KeyError as exc:
            raise ValueError(
                f"Unknown damage solver type {cfg.type!r}; "
                f"expected one of {sorted(_DAMAGE_DISPATCH)}."
            ) from exc

        kwargs: dict[str, Any] = {
            "layout": layout,
            "dtype": dtype,
            "reduction_mode": cfg.reduction_mode,
        }
        # Only PDAS-VI accepts ``inner_method``.
        if cfg.type == "pdas_vi":
            kwargs["inner_method"] = cfg.inner_method
        solver = cls(**kwargs)

        # Forward only knobs the chosen solver consumes; refuse rather than silently drop.
        supported = _STATE_STOPPING_SUPPORT[cfg.type]
        solve_kwargs: dict[str, Any] = {"rtol": cfg.rtol, "maxiter": cfg.maxiter}
        for knob in ("atol_state", "dtol", "active_frac_cap"):
            value = getattr(cfg, knob, None)
            if value is None:
                continue
            if knob not in supported:
                raise ValueError(
                    f"phi_solver.{knob} was set but the {cfg.type!r} damage "
                    "solver does not implement it; it is accepted by "
                    f"{sorted(k for k, v in _STATE_STOPPING_SUPPORT.items() if knob in v)}. "
                    "Drop the knob or switch solvers — forwarding it would "
                    "raise, and dropping it silently would report a tolerance "
                    "that was never applied."
                )
            solve_kwargs[knob] = float(value)

        return SolverBundle(
            solver=solver,
            solver_kind=cfg.type,
            preconditioner_choice=cfg.preconditioner,
            solve_kwargs=solve_kwargs,
        )

    @staticmethod
    def build_inner(
        method: str,
        layout: Layout,
        dtype: ti.DataType = ti.f64,
    ) -> SolverBundle:
        """Build the PDAS-VI inner solver (``cg | minres | gmres``)."""
        try:
            cls = _INNER_DISPATCH[method]
        except KeyError as exc:
            raise ValueError(
                f"Unknown inner method {method!r}; expected one of {sorted(_INNER_DISPATCH)}."
            ) from exc
        solver = cls(layout=layout, dtype=dtype)
        return SolverBundle(
            solver=solver,
            solver_kind=method,
            preconditioner_choice="none",
            solve_kwargs={},
        )

    @staticmethod
    def build_from_damage_config(
        cfg: DamageSolverConfig,
        layout: Layout,
        dtype: ti.DataType = ti.f32,
    ) -> SolverBundle:
        """Build the phi sub-solver from a top-level :class:`DamageSolverConfig`."""
        return SolverFactory.build_damage(cfg.phi_solver, layout=layout, dtype=dtype)
