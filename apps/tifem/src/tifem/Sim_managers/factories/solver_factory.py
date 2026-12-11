"""``SolverFactory.create``: build the tisolvers linear, nonlinear, damage and thermal solvers from config."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, cast

import taichi as ti

if TYPE_CHECKING:
    from tifem.Sim_managers.config.schema import (
        DamageSolverConfig,
        MechanicalSolverConfig,
        SimConfig,
        ThermalSolverConfig,
    )


@dataclass
class SolverSet:
    """Solvers for one simulation; ``linear`` / ``nonlinear`` are None for explicit dynamics, ``damage`` without damage."""

    linear: Any
    nonlinear: Any | None = None
    damage: Any | None = None
    thermal: Any | None = None
    preconditioner: Any | None = None
    damage_preconditioner: Any | None = None
    thermal_preconditioner: Any | None = None
    layouts: dict[str, Any] = field(default_factory=dict)
    # ``phi_solver.rtol`` / ``maxiter`` in the keyword names of ``damage.solve`` (see
    # ``damage_solve_kwargs``); empty without a damage solver.
    damage_solve_kwargs: dict[str, Any] = field(default_factory=dict)


def _make_mechanical_layout(nnodes: int, dim: int = 3) -> Any:
    """Create a LayoutSpec for vector-valued mechanical fields."""
    from tisolvers.linear import LayoutSpec

    return LayoutSpec(ndim=1, dims=(nnodes,), kind="vector", vec_dim=dim)


def _make_scalar_layout(ndof: int) -> Any:
    """Create a LayoutSpec for scalar fields (damage, thermal)."""
    from tisolvers.linear import LayoutSpec

    return LayoutSpec(ndim=1, dims=(ndof,), kind="scalar")


def _make_damage_layout(ndof: int) -> Any:
    """Create a DamageLayout for damage solvers."""
    from tisolvers.damage import DamageLayout

    return DamageLayout(ndim=1, dims=(ndof,), kind="scalar")


def _make_nonlin_layout(nnodes: int, dim: int = 3) -> Any:
    """Create a NonlinLayout for nonlinear solvers."""
    from tisolvers.nonlinear import NonlinLayout

    return NonlinLayout(ndim=1, dims=(nnodes,), kind="vector", vec_dim=dim)


_LINEAR_SOLVER_MAP = {
    "cg": "CGPCGSolver",
    "gmres": "GMRESSolver",
    "gmres_fused": "GMRESSolverFused",
    "fgmres": "FGMRESSolver",
    "bicgstab": "BiCGSTABSolver",
    "minres": "MINRESSolver",
}

_NKInnerMethod = Literal["cg", "gmres", "gmres_fused", "fgmres", "bicgstab", "minres"]
_PDASInnerMethod = Literal["cg", "minres", "gmres"]


def _create_linear_solver(
    config: Any,
    layout: Any,
    ti_type: Any = ti.f64,
) -> Any:
    """Instantiate the linear solver, forwarding ``reduction_mode`` and GMRES ``restart``."""
    solver_name = _LINEAR_SOLVER_MAP.get(config.linear_solver)
    if solver_name is None:
        raise ValueError(
            f"Unknown linear solver '{config.linear_solver}'. "
            f"Supported: {sorted(_LINEAR_SOLVER_MAP)}"
        )

    import tisolvers.linear as tsl

    cls = getattr(tsl, solver_name)

    reduction_mode = getattr(config, "reduction_mode", "kahan")
    kwargs: dict[str, Any] = {
        "layout": layout,
        "dtype": ti_type,
        "reduction_mode": reduction_mode,
    }
    if solver_name in ("GMRESSolver", "GMRESSolverFused", "FGMRESSolver"):
        # tisolvers GMRES asserts restart <= 100; clamp here.
        orig = int(getattr(config, "nk_krylov_restart", 20))
        clamped = max(2, min(orig, 100))
        if clamped != orig:
            warnings.warn(
                f"nk_krylov_restart={orig} clamped to {clamped} (valid range [2, 100])",
                RuntimeWarning,
                stacklevel=2,
            )
        kwargs["restart"] = clamped

    return cls(**kwargs)


def _create_preconditioner(
    config: MechanicalSolverConfig,
    layout: Any,
    ti_type: Any = ti.f64,
) -> Any:
    """Create the preconditioner, or a sentinel ComponentFactory resolves later.

    ``"none"`` -> None; ``"diagonal"`` -> ``"diagonal_pending"`` (point Jacobi inside the
    integrator's ``Precon_Ku``); ``"block_jacobi"`` -> ``BlockJacobiPreconditioner`` (assembler
    wired later); ``"additive_schwarz"`` / ``"hp_multigrid"`` -> ``*_pending`` sentinels.
    """
    if config.preconditioner == "none":
        return None

    if config.preconditioner == "diagonal":
        return "diagonal_pending"

    if config.preconditioner == "block_jacobi":
        from tisolvers.linear import BlockJacobiPreconditioner

        return BlockJacobiPreconditioner(
            layout=layout,
            block_size=None,  # auto -> layout.vec_dim (3 for 3-D mechanics)
            ti_type=ti_type,
        )

    if config.preconditioner == "additive_schwarz":
        return "additive_schwarz_pending"

    if config.preconditioner == "hp_multigrid":
        # Smoothed-aggregation AMG, resolved in ComponentFactory (needs Sim.Ktangent,
        # connectivity, the BC mask and coordinates).
        return "hp_multigrid_pending"

    raise ValueError(f"Unknown preconditioner '{config.preconditioner}'")


#: Preconditioners with a true metric action (``has_metric()``), the only ones a MINRES inner
#: solve accepts; block Jacobi, additive Schwarz and AMG apply ``M^-1`` but not ``M``.
_MINRES_PRECONDITIONERS = frozenset({"none", "diagonal"})


def _nk_inner_method(config: MechanicalSolverConfig) -> _NKInnerMethod:
    """``linear_solver`` as NewtonKrylov's ``method``: the same name, or ``ValueError``."""
    from tisolvers.nonlinear.newton_krylov import KRYLOV_METHODS

    method = config.linear_solver
    if method not in KRYLOV_METHODS:
        raise ValueError(
            f"solver.mechanical.linear_solver='{method}' cannot be a Newton inner solver; "
            f"supported: {list(KRYLOV_METHODS)}"
        )
    if method == "minres" and config.preconditioner not in _MINRES_PRECONDITIONERS:
        raise ValueError(
            f"solver.mechanical.linear_solver='minres' under Newton needs a preconditioner "
            f"with a metric action, one of {sorted(_MINRES_PRECONDITIONERS)}; got "
            f"preconditioner='{config.preconditioner}'."
        )
    return cast(_NKInnerMethod, method)


def _create_nonlinear_solver(
    config: MechanicalSolverConfig,
    layout_nonlin: Any,
    ti_type: Any = ti.f64,
    preconditioner: Any = None,
) -> Any | None:
    """Instantiate the nonlinear solver, forwarding the line-search and NK knobs to tisolvers.

    Update-frequency strings were already validated by the schema; the ``"diagonal_pending"``
    sentinel is passed to NK as ``None``. NK builds its own inner solver of the class
    ``linear_solver`` names (a separate instance from ``SolverSet.linear``).
    """
    if config.type == "explicit_central_diff":
        return None  # explicit dynamics doesn't need a nonlinear solver

    reduction_mode = getattr(config, "reduction_mode", "kahan")

    if config.type in ("newton_krylov", "newton_raphson"):
        from tisolvers.nonlinear import NewtonKrylov

        # NewtonKrylov takes a real preconditioner or None; ComponentFactory later replaces
        # "diagonal_pending" by a DiagonalPreconditioner over sim.GlobalDiag on both slots.
        nk_precond = preconditioner if preconditioner != "diagonal_pending" else None
        inner_method = _nk_inner_method(config)
        floor_factor = getattr(config, "residual_floor_factor", None)
        floor_kwargs = {} if floor_factor is None else {"residual_floor_factor": floor_factor}

        return NewtonKrylov(
            layout=layout_nonlin,
            dtype=ti_type,
            reduction_mode=reduction_mode,
            method=inner_method,
            line_search=(config.line_search != "none"),
            armijo_c1=config.armijo_c1,
            armijo_rho=config.armijo_rho,
            ls_interp=config.ls_interp,
            ls_nonmonotone_M=config.ls_nonmonotone_M,
            armijo_c1_adapt=config.armijo_c1_adapt,
            armijo_c1_min=config.armijo_c1_min,
            armijo_c1_max=config.armijo_c1_max,
            max_ls_iters=config.max_ls_iterations,
            eta_choice=config.nk_eta_choice,
            eta_constant=config.nk_eta_constant,
            eta_initial=config.nk_eta_initial,
            krylov_maxiter=config.nk_krylov_maxiter,
            krylov_restart=max(2, min(int(config.nk_krylov_restart), 100)),
            preconditioner=nk_precond,
            tangent_update_freq=config.tangent_update_freq,
            preconditioner_update_freq=config.preconditioner_update_freq,
            **floor_kwargs,
        )

    raise ValueError(
        f"Nonlinear solver type '{config.type}' is not available in tifem. "
        "Supported: newton_krylov, newton_raphson, explicit_central_diff"
    )


#: ``phi_solver.type`` values that select a tisolvers box-constrained damage solver.
BOX_PHI_SOLVER_TYPES = frozenset({"fista", "pdas_cg", "pdas_vi", "hybrid"})


def _history_uses_box_solver(damage_config: Any) -> bool:
    """True when the history route's ``phi_solver.type`` names a box solver (not ``cg``).

    ``cg`` keeps the unconstrained linear increment ``K_phi dPhi = -R``, which has no upper
    bound and is only safe for a convex law with a maximum principle (AT2). The box types
    reuse the ``damage_solver`` route's tisolvers solve on ``[Phi0, 1]`` with the history drive.
    """
    phi_config = getattr(damage_config, "phi_solver", None) if damage_config else None
    return getattr(phi_config, "type", "cg") in BOX_PHI_SOLVER_TYPES


def damage_solve_kwargs(damage_config: Any, solver: Any) -> dict[str, Any]:
    """``phi_solver.rtol`` / ``maxiter`` spelled in ``solver.solve``'s keywords.

    FISTA: ``rtol`` / ``max_iter`` (its absolute ``tol`` floor stays 1e-6). PDAS-CG and
    hybrid: the inner CG ``tol_cg`` / ``max_cg_iter`` (``cg_tol`` / ``cg_max_iter``). PDAS-VI:
    ``inner_rtol`` / ``inner_maxiter``. A linear history solver (CG): ``rtol`` / ``maxiter``.
    Unknown solvers get no keywords.
    """
    phi_config = getattr(damage_config, "phi_solver", None) if damage_config else None
    if solver is None or phi_config is None:
        return {}
    rtol = float(phi_config.rtol)
    maxiter = int(phi_config.maxiter)
    name = type(solver).__name__
    if name == "FISTASolver":
        return {"rtol": rtol, "max_iter": maxiter}
    if name == "PDASCGSolver":
        return {"tol_cg": rtol, "max_cg_iter": maxiter}
    if name == "PDASVISolver":
        return {"inner_rtol": rtol, "inner_maxiter": maxiter}
    if name == "HybridDamageSolver":
        return {"cg_tol": rtol, "cg_max_iter": maxiter}
    if not hasattr(solver, "set_rhs") and hasattr(solver, "solve"):
        return {"rtol": rtol, "maxiter": maxiter}
    return {}


def _create_damage_solver(
    config: DamageSolverConfig,
    ndof: int,
    ti_type: Any = ti.f64,
) -> Any:
    """Instantiate the damage solver from ``phi_solver`` (type incl. ``hybrid``, inner_method, reduction_mode)."""
    layout = _make_damage_layout(ndof)
    # Match the simulation dtype: an f32 damage solver on an f64 PF assembly downcasts the
    # operator every iteration (spurious full-crack jumps).
    damage_dtype = ti_type

    # phi_solver.type picks the solver; config.type is the staggering strategy.
    phi_config = getattr(config, "phi_solver", None)
    solver_type = getattr(phi_config, "type", "fista") if phi_config else "fista"
    reduction_mode = getattr(phi_config, "reduction_mode", "kahan") if phi_config else "kahan"
    inner_method = getattr(phi_config, "inner_method", "cg") if phi_config else "cg"
    if inner_method in ("cg", "minres", "gmres"):
        pdas_inner_method = cast(_PDASInnerMethod, inner_method)
    else:
        pdas_inner_method = "cg"

    if solver_type in ("cg", "fista"):
        from tisolvers.damage import FISTASolver

        return FISTASolver(layout=layout, dtype=damage_dtype, reduction_mode=reduction_mode)

    if solver_type == "pdas_cg":
        from tisolvers.damage import PDASCGSolver

        return PDASCGSolver(layout=layout, dtype=damage_dtype, reduction_mode=reduction_mode)

    if solver_type == "pdas_vi":
        from tisolvers.damage import PDASVISolver

        return PDASVISolver(
            layout=layout,
            dtype=damage_dtype,
            reduction_mode=reduction_mode,
            inner_method=pdas_inner_method,
        )

    if solver_type == "hybrid":
        from tisolvers.damage import HybridDamageSolver

        return HybridDamageSolver(layout=layout, dtype=damage_dtype, reduction_mode=reduction_mode)

    raise ValueError(
        f"Unknown damage solver type '{solver_type}'. "
        "Supported: cg, fista, pdas_cg, pdas_vi, hybrid"
    )


def _create_scalar_preconditioner(config: Any) -> Any | None:
    """Return scalar preconditioner sentinel for thermal/PF linear solves."""
    preconditioner = getattr(config, "preconditioner", "none")
    if preconditioner in {"none", None}:
        return None
    if preconditioner == "diagonal":
        # scalar diagonal paths are operator-local; no string sentinel into generic solvers
        return None
    if preconditioner == "additive_schwarz":
        return "additive_schwarz_pending"
    raise ValueError(f"Unknown scalar preconditioner {preconditioner!r}")


def _create_thermal_solver(
    config: ThermalSolverConfig,
    ndof: int,
    ti_type: Any = ti.f64,
) -> Any:
    """Instantiate a linear solver for thermal DOFs."""
    layout = _make_scalar_layout(ndof)
    return _create_linear_solver(config, layout, ti_type)


class SolverFactory:
    """Map ``SolverConfig`` to tisolvers instances, layouts and preconditioners."""

    @staticmethod
    def create(
        config: SimConfig,
        nnodes: int,
        dim: int = 3,
        ndof_damage: int | None = None,
        ti_type: Any = ti.f64,
        *,
        ndof_thermal: int | None = None,
    ) -> SolverSet:
        """Create the configured solvers, using compact scalar layouts when provided."""
        mech_config = config.solver.mechanical
        layouts: dict[str, Any] = {}

        mech_layout = _make_mechanical_layout(nnodes, dim)
        layouts["mechanical"] = mech_layout

        # Finalize each solver's FieldsBuilder (and NK's inner linear solver) before the next allocation.
        def _finalize(solver: Any) -> Any:
            if solver is None:
                return solver
            if hasattr(solver, "finalize"):
                solver.finalize()
            inner = getattr(solver, "linear_solver", None)
            if inner is not None and hasattr(inner, "finalize"):
                inner.finalize()
            return solver

        # Explicit dynamics without thermal coupling (the explicit strategies) and a run with
        # mechanics disabled (thermal only) solve no mechanical system: no linear / nonlinear
        # solver, no preconditioner, so none of their nodal work vectors is allocated.
        physics_thermal = config.physics.thermal
        explicit_mechanics = not config.physics.mechanics.enabled or (
            config.physics.mechanics.analysis_type == "explicit_dynamic"
            and not (physics_thermal is not None and physics_thermal.enabled)
        )

        nonlin_layout = _make_nonlin_layout(nnodes, dim)
        layouts["mechanical_nonlin"] = nonlin_layout
        if explicit_mechanics:
            linear = None
            precond = None
            nonlinear = None
        else:
            linear = _finalize(_create_linear_solver(mech_config, mech_layout, ti_type))

            # Before the nonlinear solver, which takes it; the block-Jacobi assembler is set
            # later by ComponentFactory once the FE integrator exists.
            precond = _create_preconditioner(mech_config, mech_layout, ti_type)

            nonlinear = _finalize(
                _create_nonlinear_solver(
                    mech_config, nonlin_layout, ti_type, preconditioner=precond
                )
            )

        damage = None
        damage_preconditioner = None
        damage_config = config.solver.damage
        physics_damage = config.physics.damage
        if physics_damage is not None and physics_damage.enabled:
            n_damage = ndof_damage if ndof_damage is not None else nnodes

            if physics_damage.model == "gtn":
                # GTN is constitutive-only
                pass
            elif physics_damage.solver_approach == "damage_solver" and damage_config is not None:
                damage = _finalize(_create_damage_solver(damage_config, n_damage, ti_type))
                layouts["damage"] = _make_damage_layout(n_damage)
            elif physics_damage.solver_approach == "history" and _history_uses_box_solver(
                damage_config
            ):
                # History drive with the tisolvers box solve on [Phi0, 1]: solve_phase_field
                # takes the constrained path for any solver with set_rhs.
                damage = _finalize(_create_damage_solver(damage_config, n_damage, ti_type))
                layouts["damage"] = _make_damage_layout(n_damage)
            elif physics_damage.solver_approach == "history":
                from types import SimpleNamespace

                damage_layout = _make_scalar_layout(n_damage)
                cg_config = SimpleNamespace(linear_solver="cg")
                damage = _finalize(_create_linear_solver(cg_config, damage_layout, ti_type))
                phi_config = getattr(damage_config, "phi_solver", None) if damage_config else None
                if phi_config is not None:
                    damage_preconditioner = _create_scalar_preconditioner(phi_config)
                layouts["damage"] = damage_layout

        thermal = None
        thermal_preconditioner = None
        thermal_config = config.solver.thermal
        if thermal_config is not None and physics_thermal is not None and physics_thermal.enabled:
            n_thermal = nnodes if ndof_thermal is None else ndof_thermal
            thermal = _finalize(_create_thermal_solver(thermal_config, n_thermal, ti_type))
            thermal_preconditioner = _create_scalar_preconditioner(thermal_config)
            layouts["thermal"] = _make_scalar_layout(n_thermal)

        return SolverSet(
            damage_solve_kwargs=damage_solve_kwargs(damage_config, damage),
            linear=linear,
            nonlinear=nonlinear,
            damage=damage,
            thermal=thermal,
            preconditioner=precond,
            damage_preconditioner=damage_preconditioner,
            thermal_preconditioner=thermal_preconditioner,
            layouts=layouts,
        )
