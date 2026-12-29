"""Rank programs for backward Euler (``implicit_fd``) of binary Allen-Cahn on x-slabs.

The functions named ``rank_*`` run inside :func:`tidist.testing.run_ranks` children (CPU
Taichi in f64, loopback transport) and must stay importable by module name. Every rank builds
the scenario through :class:`~tipf.Sim_managers.unified_manager.UnifiedSimManager`; rank 0
also builds the serial run in the same process.

The start is the tanh front plus the globally indexed perturbation of
:mod:`tipf_slab_programs`, so diagonal links across the slab cuts matter. ``dt`` sits at the
model's own clamp, where the coupling across a cut is about a tenth of the diagonal.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from tipf_slab_programs import _faces, _Views

#: name -> (global shape, face kinds per axis or face).
IMPLICIT_SCENARIOS: dict[str, tuple[tuple[int, ...], dict[str, Any]]] = {
    "implicit_2d_periodic": ((11, 7), {}),
    # At R = 3 the slabs are 3, 2, 2 planes and rank 1 owns no constrained cell.
    "implicit_2d_dirichlet_x": (
        (7, 6),
        {"x_min": ("dirichlet", 0.85), "x_max": ("dirichlet", 0.1), "y": "neumann"},
    ),
    # One-plane slabs at R = 3 (2, 1, 1): a prescribed plane next to a remote free row.
    "implicit_2d_width1": (
        (4, 6),
        {"x_min": ("dirichlet", 1.0), "x_max": ("dirichlet", 0.6), "y": "periodic"},
    ),
    "implicit_3d_mixed": (
        (6, 5, 4),
        {"x": "periodic", "y_min": ("dirichlet", 0.3), "y_max": ("dirichlet", 0.7), "z": "neumann"},
    ),
    "implicit_3d_neumann": ((7, 4, 5), {"x": "neumann", "y": "neumann", "z": "neumann"}),
}

#: Scenarios run in check mode (NaN ghost planes after every load and restore of ``phis``).
IMPLICIT_CHECKED = frozenset({"implicit_2d_width1", "implicit_3d_mixed"})

IMPLICIT_STEPS = 5
#: Newton tolerance on ``||F||``, close to its round-off floor: the comparison then measures
#: the decomposition and not the stopping rule.
NEWTON_TOL = 1.0e-11


def implicit_config(
    name: str,
    directory: str | Path,
    *,
    decomposition: str = "x_slab",
    krylov: str = "gmres",
    newton_tol: float = NEWTON_TOL,
    newton_max_iter: int = 20,
    n_steps: int = IMPLICIT_STEPS,
    frequency: int = 1_000_000,
    file_format: str = "npz",
    check_halos: bool | None = None,
) -> dict[str, Any]:
    """The raw ``implicit_fd`` config of scenario ``name`` writing to ``directory``."""
    shape, kinds = IMPLICIT_SCENARIOS[name]
    dims = len(shape)
    cfg: dict[str, Any] = {
        "version": "2.0",
        "name": name,
        "grid": {
            "dims": dims,
            "physical_domain": [(n - 1) * 1.0e-9 for n in shape],
            "space_step": 1.0e-9,
            "stencil_scheme": 3,
            "n_cells_interface": 4,
        },
        "bc": {"fields": {"phis": _faces(kinds, dims)}},
        "materials": {
            "n_phases": 1,
            "n_species": 0,
            "molar_volume": 1.0e-5,
            "solvent_melting_temp": 1000.0,
            "interactions": {"01": {"interface_energy": 1.0, "mobility": 1.0e-12}},
            "phase_species": {},
        },
        # Above the model's limit of about 1e10, which clamps it.
        "time": {"dt": 1.0e11, "n_steps": n_steps},
        "physics": {"model": "binary_allen_cahn"},
        "solver": {
            "kind": "implicit_fd",
            "implicit": {
                "krylov": krylov,
                "newton_tol": newton_tol,
                "newton_max_iter": newton_max_iter,
            },
        },
        "output": {
            "directory": str(directory),
            "frequency": frequency,
            "format": file_format,
            "fields": ["phis"],
            "handoff": "both",
        },
        "optimization": {"ti_type": "f64"},
    }
    if decomposition != "none":
        check = name in IMPLICIT_CHECKED if check_halos is None else check_halos
        cfg["parallel"] = {"decomposition": decomposition, "check_halos": check}
        cfg["allow_experimental"] = True
    return cfg


def _manager(name: str, directory: Path, *, context: Any = None, **overrides: Any) -> Any:
    from tipf.Sim_managers.config.schema import SimConfig
    from tipf.Sim_managers.unified_manager import UnifiedSimManager

    raw = implicit_config(name, directory, **overrides)
    return UnifiedSimManager(SimConfig.model_validate(raw), context=context)


def _phis(manager: Any) -> np.ndarray:
    return _Views(manager).get(manager._legacy_model.phis)[..., 0]


def _trajectory(manager: Any) -> dict[str, Any]:
    """Perturbed start, then every step's owned ``phis`` and solve counts."""
    _Views(manager).perturb()
    strategy = manager._strategy
    out: dict[str, Any] = {"start": _phis(manager), "phis": [], "solve": []}
    for step in range(IMPLICIT_STEPS):
        strategy.step(step)
        solve = strategy.last_result
        out["phis"].append(_phis(manager))
        out["solve"].append((solve["status"], solve["iters"], solve["total_krylov_iters"]))
    return out


def rank_implicit_compare(ctx: Any, cases: list[tuple[str, str]], root: str) -> dict[str, Any]:
    """Each ``(scenario, krylov)`` as x_slab on this rank and, on rank 0, serially.

    The serial solver reduces over a one-rank space (see
    :func:`tipf_imex_slab_programs.serial_solvers_on_a_one_rank_space`). For the first case
    rank 0 also runs the plain serial strategy.
    """
    from tipf_imex_slab_programs import serial_solvers_on_a_one_rank_space

    result: dict[str, Any] = {"slab": {}, "serial": {}, "plain": {}, "exchanges": {}}
    for index, (name, krylov) in enumerate(cases):
        key = f"{krylov}/{name}"
        directory = Path(root) / krylov / name
        manager = _manager(name, directory / "x_slab", context=ctx, krylov=krylov)
        result["slab"][key] = _trajectory(manager)
        result["exchanges"][key] = manager._halo_exchange.refreshes
        if ctx.rank == 0:
            serial = {"decomposition": "none", "krylov": krylov}
            with serial_solvers_on_a_one_rank_space():
                reference = _manager(name, directory / "serial", **serial)
            result["serial"][key] = _trajectory(reference)
            if index == 0:
                result["plain"][key] = _trajectory(_manager(name, directory / "plain", **serial))
    return result


class SkipPerturbedRefresh:
    """Leaves out the halo refresh of the perturbed evaluation in every Jacobian product.

    The call itself is skipped and nothing is poisoned in its place. The other evaluations
    (base, trial, accepted) refresh as usual.
    """

    def __init__(self, strategy: Any) -> None:
        self.skipped = 0
        self._armed = False
        ops, solver = strategy.ops, strategy._solver
        refresh = ops.refresh

        def faulty_refresh(name: str) -> None:
            if self._armed:
                # Only the first refresh of a product belongs to the perturbed evaluation.
                self._armed = False
                self.skipped += 1
                return
            refresh(name)

        def armed(product: Any) -> Any:
            def run(*args: Any) -> None:
                self._armed = True
                try:
                    product(*args)
                finally:
                    self._armed = False

            return run

        ops.refresh = faulty_refresh
        solver._jacobian_vector_product = armed(solver._jacobian_vector_product)
        solver._jacobian_vector_product_masked = armed(solver._jacobian_vector_product_masked)


def _load_owned(field: Any, grid: Any, values: np.ndarray) -> None:
    """Write this rank's rows of a global array into an owned-layout one-component field."""
    local = np.zeros((*field.shape, 1))
    local[: grid.owned_count, ..., 0] = values[grid.owned_start : grid.owned_stop]
    field.from_numpy(local)


def rank_residual_and_products(
    ctx: Any, names: list[str], root: str, skip_perturbed: bool
) -> dict[str, Any]:
    """The slab residual and both Jacobian products of each scenario, for a dense comparison.

    The residual is evaluated at a random iterate, the products at the first Newton iterate
    ``P phi_n``, where the ghost planes left over from the step start hold ``phi_n``: a
    perturbed evaluation without a refresh then only misses the coupling across the cuts.
    Each scenario returns the perturbed start, the owned rows and the model's constants.
    """
    import taichi as ti

    result: dict[str, Any] = {}
    for name in names:
        shape = IMPLICIT_SCENARIOS[name][0]
        for krylov in ("gmres", "fgmres"):
            manager = _manager(
                name, Path(root) / krylov / name, context=ctx, krylov=krylov, check_halos=False
            )
            _Views(manager).perturb()
            strategy, model, grid = manager._strategy, manager._legacy_model, manager._grid
            solver = strategy._solver
            fault = SkipPerturbedRefresh(strategy) if skip_perturbed else None
            manager._halo_exchange.refresh("phis")
            strategy.ops.snapshot(strategy._phi_old, model.phis)
            strategy._dt_cur = float(model.dt[None])
            n = grid.owned_count
            rng = np.random.default_rng(77)
            w, v = rng.uniform(0.0, 1.0, shape), rng.standard_normal(shape)
            entry = result.setdefault(
                name,
                {
                    "start": _phis(manager),
                    "w": w,
                    "v": v,
                    "constants": {
                        "dt": strategy._dt_cur,
                        "dx": float(model.dx),
                        "mobility": float(model.L),
                        "kappa": float(model.kappa),
                        "well": float(model.W),
                    },
                },
            )
            _load_owned(strategy._x, grid, w)
            strategy._eval_residual()
            entry["residual"] = strategy._F.to_numpy()[:n, ..., 0]
            entry["padding"] = strategy._F.to_numpy()[n:].copy()

            strategy.ops.seed(strategy._x, strategy._phi_old)
            strategy._eval_residual()
            solver.x, solver.F = strategy._x, strategy._F
            direction = ti.Vector.field(1, ti.f64, shape=strategy._x.shape)
            product = ti.Vector.field(1, ti.f64, shape=strategy._x.shape)
            _load_owned(direction, grid, v)
            if krylov == "gmres":
                solver._jacobian_vector_product(product, direction)
            else:
                active = ti.field(ti.i32, shape=())
                active[None] = 1
                solver._jacobian_vector_product_masked(product, direction, active)
            entry[krylov] = product.to_numpy()[:n, ..., 0]
            entry[f"{krylov}_skipped"] = 0 if fault is None else fault.skipped
    return result


def rank_step_failure(
    ctx: Any, fault: str, krylov: str, root: str, name: str = "implicit_2d_dirichlet_x"
) -> dict[str, Any]:
    """One step with ``fault`` injected; report what this rank raised and the state after it.

    ``skipped_refresh`` (check mode, every rank), ``max_iters`` (one Newton iteration for an
    unreachable tolerance), ``line_search`` (rank 1's residual is large at every trial
    point), ``nonfinite_rate`` (rank 1's rate holds a NaN), ``unequal_dt`` (rank 1's ``dt``
    is one ulp larger), ``zero_dt`` (every rank).
    """
    overrides: dict[str, Any] = {"check_halos": fault == "skipped_refresh"}
    if fault == "max_iters":
        overrides.update(newton_max_iter=1, newton_tol=1.0e-300)
    manager = _manager(name, Path(root) / fault, context=ctx, krylov=krylov, **overrides)
    _Views(manager).perturb()
    strategy, model = manager._strategy, manager._legacy_model
    ops, solver = strategy.ops, strategy._solver
    evaluations = [0]
    assemble = ops.assemble
    in_line_search = [False]

    def counted(F: Any, x: Any, phis: Any, phi_old: Any, rate: Any, dt: float) -> None:
        evaluations[0] += 1
        if fault == "nonfinite_rate" and ctx.rank == 1:
            cell = (manager._grid.owned_storage[0], *(1 for _ in rate.shape[1:]))
            rate[cell][0] = float("nan")
        assemble(F, x, phis, phi_old, rate, dt)
        if fault == "line_search" and ctx.rank == 1 and in_line_search[0]:
            F.fill(1.0e3)

    ops.assemble = counted
    if fault == "line_search":
        search = solver._backtracking_line_search

        def flagged(*args: Any, **kwargs: Any) -> Any:
            in_line_search[0] = True
            try:
                return search(*args, **kwargs)
            finally:
                in_line_search[0] = False

        solver._backtracking_line_search = flagged
    skip = SkipPerturbedRefresh(strategy) if fault == "skipped_refresh" else None
    if fault == "unequal_dt" and ctx.rank == 1:
        model.dt[None] = float(np.nextafter(model.dt[None], np.inf))
    if fault == "zero_dt":
        model.dt[None] = 0.0
    refreshes = manager._halo_exchange.refreshes
    before = _phis(manager)
    outcome: dict[str, Any] = {"type": None, "message": ""}
    try:
        strategy.step(0)
    except Exception as exc:
        outcome = {"type": type(exc).__name__, "message": str(exc)}
    return {
        **outcome,
        "unchanged": bool(np.array_equal(before, _phis(manager))),
        "evaluations": evaluations[0],
        "refreshes": manager._halo_exchange.refreshes - refreshes,
        "skipped": 0 if skip is None else skip.skipped,
        "status": None if strategy.last_result is None else strategy.last_result["status"],
    }


def rank_build_failure(ctx: Any, where: str, root: str) -> dict[str, Any]:
    """Construct the manager while rank 1's allocation fails: ``strategy`` (after the slab
    operations are built) or ``lift`` (the Dirichlet lifting state, before any exchange)."""
    from tipf.bcs import runtime
    from tipf.parallel import implicit

    if where == "strategy":
        owner, attribute = implicit.SlabImplicitOps, "__init__"
    else:
        owner, attribute = runtime.BoundBoundaryPlan, "_lift_state"
    original = getattr(owner, attribute)

    def failing(*args: Any, **kwargs: Any) -> Any:
        original(*args, **kwargs)
        raise MemoryError("injected allocation failure")

    if ctx.rank == 1:
        setattr(owner, attribute, failing)
    try:
        _manager("implicit_2d_dirichlet_x", Path(root) / where, context=ctx)
    except Exception as exc:
        cause = exc.__cause__
        return {
            "type": type(exc).__name__,
            "message": str(exc),
            "cause": None if cause is None else type(cause).__name__,
        }
    finally:
        setattr(owner, attribute, original)
    return {"type": None, "message": "", "cause": None}


def rank_implicit_run(
    ctx: Any, name: str, root: str, krylov: str, file_format: str
) -> dict[str, Any]:
    """``run_x_slab`` of a scenario with dumps; rank 0 also runs it serially to completion."""
    from tipf.parallel.launch import run_x_slab
    from tipf.Sim_managers.config.schema import SimConfig
    from tipf.Sim_managers.unified_manager import UnifiedSimManager

    options = {"krylov": krylov, "frequency": 2, "file_format": file_format}
    raw = implicit_config(name, Path(root) / "x_slab", **options)
    manager = run_x_slab(SimConfig.model_validate(raw), context=ctx)
    result = {
        "phis": _phis(manager),
        "checks": manager._step_boundary.checks,
        "timings": manager.timings(),
    }
    if ctx.rank == 0:
        raw = implicit_config(name, Path(root) / "serial", decomposition="none", **options)
        serial = UnifiedSimManager(SimConfig.model_validate(raw))
        serial.run()
        result["serial_phis"] = _phis(serial)
    return result


__all__ = [
    "IMPLICIT_CHECKED",
    "IMPLICIT_SCENARIOS",
    "IMPLICIT_STEPS",
    "NEWTON_TOL",
    "SkipPerturbedRefresh",
    "implicit_config",
    "rank_build_failure",
    "rank_implicit_compare",
    "rank_implicit_run",
    "rank_residual_and_products",
    "rank_step_failure",
]
