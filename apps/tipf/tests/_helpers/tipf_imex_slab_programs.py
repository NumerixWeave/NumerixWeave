"""Rank programs for the x-slab IMEX tests (a Krylov solve on the distributed Helmholtz operator).

The functions named ``rank_*`` run inside :func:`tidist.testing.run_ranks` children (one
process per rank, CPU Taichi, loopback transport) and must stay importable by module name.

Two levels:

- *component* programs build one rank's :class:`~tipf.grid.slab_grid.SlabGrid`, a compiled
  and bound boundary plan on it, and the slab operator or integrator directly, so a test can
  probe the operator column by column and compare an IMEX step with dense elimination;
- *manager* programs run a binary Allen-Cahn ``imex_fd`` config as x_slab through
  :class:`~tipf.Sim_managers.unified_manager.UnifiedSimManager`; rank 0 also runs the
  serial manager in the same process, so the reference comes from the same Taichi build.

Face policies are ``{face: (kind, value list or None)}``, the format of
:mod:`dense_boundary_reference`. Global arrays passed to a program are sliced to the rank's
owned planes inside it. Grids use ``dx = 1``.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
from tipf_slab_programs import _faces

FACES_2D = ("x_min", "x_max", "y_min", "y_max")
FACES_3D = (*FACES_2D, "z_min", "z_max")


def _dtype(ti_type: str) -> Any:
    import taichi as ti

    return ti.f64 if ti_type == "f64" else ti.f32


def _np_dtype(ti_type: str) -> Any:
    return np.float64 if ti_type == "f64" else np.float32


def _policy(face_specs: dict[str, tuple[str, Any]]) -> Any:
    from tipf.bcs.schema import FieldBCConfig

    return FieldBCConfig.model_validate(
        {
            face: ({"kind": kind, "value": list(value)} if kind == "dirichlet" else {"kind": kind})
            for face, (kind, value) in face_specs.items()
        }
    )


def slab_setup(ctx: Any, shape: tuple[int, ...], face_specs: dict, ti_type: str = "f64"):
    """``(grid, bound plan, state field)`` of this rank's slab for a scalar ``phis``."""
    import taichi as ti

    from tidist.partition import SlabPartition
    from tipf.bcs.runtime import BoundaryPlan
    from tipf.bcs.schema import BCConfig
    from tipf.grid import SlabGrid
    from tipf.Models.registry import BoundaryFieldSpec

    dictionary = {
        "space_step": 1.0,
        "length_factor": 1.0,
        "physical_domain": tuple(float(n - 1) for n in shape),
        "stencil": 3,
    }
    periodic = face_specs["x_min"][0] == "periodic"
    partition = SlabPartition(tuple(shape), ctx.size, axis=0, halo=1, periodic=periodic)
    grid = SlabGrid(dictionary, partition, ctx.rank)
    dtype = _dtype(ti_type)
    compiled = BoundaryPlan.compile(
        BCConfig(fields={"phis": _policy(face_specs)}),
        (BoundaryFieldSpec("phis", 1),),
        grid,
        dtype,
    )
    state = ti.field(dtype=dtype, shape=grid.d_size)
    return grid, compiled.bind({"phis": state}), state


def _owned_layout(grid: Any, global_array: np.ndarray, dims: tuple[int, ...], dtype: Any):
    """The owned rows of a global array in the owned layout, zero padding rows."""
    out = np.zeros(dims, dtype=dtype)
    out[: grid.owned_count] = global_array[grid.owned_start : grid.owned_stop]
    return out


def _to_storage(grid: Any, field: Any, global_array: np.ndarray, dtype: Any) -> None:
    from tipf.parallel.slab import scatter_owned

    field.fill(0.0)
    scatter_owned(field, grid, global_array[grid.owned_start : grid.owned_stop].astype(dtype))


def _owned_storage(grid: Any, field: Any) -> np.ndarray:
    from tipf.parallel.slab import gather_owned

    return gather_owned(field, grid)


@contextlib.contextmanager
def serial_solvers_on_a_one_rank_space() -> Iterator[None]:
    """Serial IMEX and implicit strategies built inside reduce over a one-rank space.

    A slab's GMRES solves its small system on the host. A serial GMRES may solve it on the
    device, which rounds differently and can stop at another column. On a one-rank space the
    serial solver takes the host solve too, so it is the reference for a bitwise comparison
    and for iteration counts.
    """
    from tipf.integrators.imex import SerialIMEXStepOps
    from tipf.integrators.implicit_c import SerialConcentrationOps
    from tipf.Sim_managers.strategies.implicit_fd import SerialImplicitOps
    from tisolvers.utils.collective import CollectiveSpace

    def scalar_options(self: Any) -> dict[str, Any]:
        return {"space": CollectiveSpace(self.layout(), None, None, dtype=self.dtype)}

    def implicit_options(self: Any) -> dict[str, Any]:
        return {"space": CollectiveSpace(self.layout, None, None, dtype=_dtype("f64"))}

    patched = {
        SerialIMEXStepOps: scalar_options,
        SerialConcentrationOps: scalar_options,
        SerialImplicitOps: implicit_options,
    }
    saved = {owner: owner.solver_options for owner in patched}
    for owner, options in patched.items():
        owner.solver_options = options
    try:
        yield
    finally:
        for owner, options in saved.items():
            owner.solver_options = options


def rank_operator_matrix(
    ctx: Any,
    shape: tuple[int, ...],
    face_specs: dict,
    coeff: float,
    lifted: bool,
    ti_type: str = "f64",
) -> dict[str, Any]:
    """This rank's owned rows of the distributed operator, probed column by column.

    Also: linearity on two globally indexed random vectors, the identity on padding rows,
    and how many operand exchanges ran.
    """
    import taichi as ti

    from tipf.parallel.imex import SlabHelmholtzOperator

    grid, bound, _state = slab_setup(ctx, shape, face_specs, ti_type)
    op = SlabHelmholtzOperator(
        ctx,
        grid,
        bound.neighbor_map("phis"),
        bound.plan.face_codes("phis"),
        dx=1.0,
        dtype=_dtype(ti_type),
        free_mask=bound.free_mask("phis") if lifted else None,
    )
    op.set_coeff(coeff)
    dims = op.dims
    npd = _np_dtype(ti_type)
    x = ti.field(_dtype(ti_type), shape=dims)
    y = ti.field(_dtype(ti_type), shape=dims)
    n = grid.owned_count

    def apply(global_vector: np.ndarray, padding: float = 0.0) -> np.ndarray:
        local = _owned_layout(grid, global_vector, dims, npd)
        local[n:] = padding
        x.from_numpy(local)
        op.apply_A(y, x)
        return y.to_numpy()

    total = int(np.prod(shape))
    columns = np.zeros((n * int(np.prod(shape[1:])), total))
    unit = np.zeros(shape)
    for q in range(total):
        unit.reshape(-1)[:] = 0.0
        unit.reshape(-1)[q] = 1.0
        columns[:, q] = apply(unit)[:n].reshape(-1)

    rng = np.random.default_rng(2024)
    u = rng.standard_normal(shape)
    v = rng.standard_normal(shape)
    a, b = 0.75, -1.5
    combined = apply(a * u + b * v)[:n]
    separate = a * apply(u)[:n].astype(np.float64) + b * apply(v)[:n].astype(np.float64)
    padded = apply(u, padding=3.25)
    return {
        "start": grid.owned_start,
        "stop": grid.owned_stop,
        "columns": columns,
        "linearity": float(np.max(np.abs(combined - separate))),
        "linearity_scale": float(np.max(np.abs(separate))),
        "padding_rows": padded[n:].copy(),
        "applications": op.applications,
        "refreshes": op.exchange.refreshes,
    }


def rank_operator_cases(ctx: Any, cases: list[tuple]) -> list[dict[str, Any]]:
    """:func:`rank_operator_matrix` for each ``(shape, face_specs, coeff, lifted)`` case."""
    return [rank_operator_matrix(ctx, *case) for case in cases]


def rank_imex_cases(ctx: Any, cases: list[tuple[tuple, dict]]) -> list[dict[str, Any]]:
    """:func:`rank_imex_steps` for each ``(args, kwargs)`` case, in one set of ranks."""
    return [rank_imex_steps(ctx, *args, **kwargs) for args, kwargs in cases]


def rank_imex_steps(
    ctx: Any,
    shape: tuple[int, ...],
    face_specs: dict,
    phi_n: np.ndarray,
    rate: np.ndarray | None,
    dts: list[float],
    stiff_coeff: float,
    *,
    ti_type: str = "f64",
    rtol: float = 1.0e-13,
    atol: float = 1.0e-16,
    maxiter: int = 1000,
    raise_on_nonconvergence: bool = True,
    serial: bool = True,
    solver: str = "minres",
    restart: int | None = None,
) -> dict[str, Any]:
    """Run the slab IMEX integrator for one step per ``dts`` entry; rank 0 also serially.

    ``restart`` shortens the cycles of GMRES and FGMRES, so a small system takes several.
    Their serial reference reduces over a one-rank space
    (:func:`serial_solvers_on_a_one_rank_space`). Returns per step this rank's owned state, ``H g`` (lifted runs), projected RHS and
    solution vector, and the step's diagnostics; on rank 0 the serial states and
    diagnostics as well. A raised exception is returned as ``{"error": ...}``.
    """
    import taichi as ti

    from tipf.parallel.imex import SlabIMEXIntegrator

    dtype, npd = _dtype(ti_type), _np_dtype(ti_type)
    grid, bound, state = slab_setup(ctx, shape, face_specs, ti_type)
    _to_storage(grid, state, phi_n, npd)
    bound.writeback(state)
    rate_field = None
    if rate is not None:
        rate_field = ti.field(dtype, shape=grid.d_size)
        _to_storage(grid, rate_field, rate, npd)
    integrator = SlabIMEXIntegrator(
        ctx,
        1.0,
        stiff_coeff=stiff_coeff,
        boundary_plan=bound,
        solver=solver,
        rtol=rtol,
        atol=atol,
        maxiter=maxiter,
        dtype=dtype,
        raise_on_nonconvergence=raise_on_nonconvergence,
    )
    if restart is not None:
        integrator.solver.restart = restart
    callback = None if rate_field is None else (lambda _s: rate_field)
    n = grid.owned_count
    result: dict[str, Any] = {"start": grid.owned_start, "stop": grid.owned_stop, "steps": []}
    for dt in dts:
        try:
            integrator.step(state, callback, dt)
        except Exception as exc:
            result["error"] = {"type": type(exc).__name__, "message": str(exc)}
            result["state_after_error"] = _owned_storage(grid, state)
            break
        res = integrator.last_result
        entry = {
            "state": _owned_storage(grid, state),
            "rhs": integrator._b.to_numpy()[:n].copy(),
            "solution": integrator._x.to_numpy()[:n].copy(),
            "status": res.linear_status,
            "iters": res.linear_iters,
            "residual": res.linear_residual,
            "rhs_norm": res.rhs_norm,
            "relative": res.relative_residual,
            "lift_refreshes": integrator.lift_cache_refreshes,
        }
        hg = bound.lift_scratch("phis")
        if hg is not None:
            entry["hg"] = _owned_storage(grid, hg)
        result["steps"].append(entry)
    result["exchanges"] = integrator.operator.exchange.refreshes
    result["applications"] = integrator.operator.applications
    if ctx.rank == 0 and serial:
        reference = (
            contextlib.nullcontext() if solver == "minres" else serial_solvers_on_a_one_rank_space()
        )
        with reference:
            result["serial"] = _serial_steps(
                shape,
                face_specs,
                phi_n,
                rate,
                dts,
                stiff_coeff,
                ti_type,
                rtol,
                atol,
                maxiter,
                solver,
                restart,
            )
    return result


def _serial_steps(
    shape,
    face_specs,
    phi_n,
    rate,
    dts,
    stiff_coeff,
    ti_type,
    rtol,
    atol,
    maxiter,
    solver,
    restart,
):
    """The serial IMEXIntegrator on the same problem (rank 0's reference)."""
    import taichi as ti

    from tipf.bcs.runtime import BoundaryPlan
    from tipf.bcs.schema import BCConfig
    from tipf.grid import grid_2D, grid_3D
    from tipf.integrators import IMEXIntegrator
    from tipf.Models.registry import BoundaryFieldSpec

    dtype, npd = _dtype(ti_type), _np_dtype(ti_type)
    grid = (grid_2D if len(shape) == 2 else grid_3D)(
        {
            "space_step": 1.0,
            "length_factor": 1.0,
            "physical_domain": tuple(float(n - 1) for n in shape),
            "stencil": 3,
        }
    )
    compiled = BoundaryPlan.compile(
        BCConfig(fields={"phis": _policy(face_specs)}), (BoundaryFieldSpec("phis", 1),), grid, dtype
    )
    state = ti.field(dtype, shape=grid.d_size)
    bound = compiled.bind({"phis": state})
    state.from_numpy(np.asarray(phi_n, dtype=npd))
    bound.writeback(state)
    rate_field = None
    if rate is not None:
        rate_field = ti.field(dtype, shape=grid.d_size)
        rate_field.from_numpy(np.asarray(rate, dtype=npd))
    integrator = IMEXIntegrator(
        tuple(grid.d_size),
        1.0,
        stiff_coeff=stiff_coeff,
        boundary_plan=bound,
        solver=solver,
        rtol=rtol,
        atol=atol,
        maxiter=maxiter,
        dtype=dtype,
    )
    if restart is not None:
        integrator.solver.restart = restart
    callback = None if rate_field is None else (lambda _s: rate_field)
    steps = []
    for dt in dts:
        try:
            integrator.step(state, callback, dt)
        except Exception as exc:
            return {"error": {"type": type(exc).__name__, "message": str(exc)}, "steps": steps}
        res = integrator.last_result
        steps.append(
            {
                "state": state.to_numpy(),
                "status": res.linear_status,
                "iters": res.linear_iters,
                "residual": res.linear_residual,
                "rhs_norm": res.rhs_norm,
            }
        )
    return {"steps": steps}


# -- manager-level scenarios ------------------------------------------------------------------

#: name -> (global shape, face kinds per axis or face, working precision).
IMEX_SCENARIOS: dict[str, tuple[tuple[int, ...], dict[str, Any], str]] = {
    "imex_2d_periodic_f64": ((11, 7), {}, "f64"),
    # Unequal Dirichlet values on x; at R = 3 the slabs are 3, 2, 2 and rank 1 owns no
    # constrained cell (an interior-only rank that still follows the lifted schedule).
    "imex_2d_dirichlet_x_f64": (
        (7, 6),
        {"x_min": ("dirichlet", 0.85), "x_max": ("dirichlet", 0.1), "y": "neumann"},
        "f64",
    ),
    # Width-one slabs at R = 3 (2, 1, 1 planes): a nonzero Dirichlet plane next to a remote
    # free row, so the free row's -c·Δg term needs the exchanged g.
    "imex_2d_width1_f64": (
        (4, 6),
        {"x_min": ("dirichlet", 1.0), "x_max": ("dirichlet", 0.6), "y": "periodic"},
        "f64",
    ),
    # Mixed axes: periodic x (the cut axis), Dirichlet y, Neumann z.
    "imex_3d_mixed_f64": (
        (6, 5, 4),
        {"x": "periodic", "y_min": ("dirichlet", 0.3), "y_max": ("dirichlet", 0.7), "z": "neumann"},
        "f64",
    ),
    "imex_3d_neumann_f64": ((7, 4, 5), {"x": "neumann", "y": "neumann", "z": "neumann"}, "f64"),
    "imex_2d_mixed_f32": (
        (10, 6),
        {"x": "neumann", "y_min": ("dirichlet", 0.2), "y_max": ("dirichlet", 0.9)},
        "f32",
    ),
}

#: Scenarios run in check mode (NaN-poisoned operand ghosts, sequence words).
IMEX_CHECKED = frozenset({"imex_2d_width1_f64", "imex_3d_mixed_f64"})

IMEX_STEPS = 4
#: Linear tolerance of the f64 comparison runs: tight, so the comparison measures the
#: decomposition and not the stopping rule. ``tol="tight"`` selects it for f64 and the
#: reachable dtype default (1e-5) for f32.
TIGHT_TOL = 1.0e-13
#: Explicit-limit multiple; the model clamps dt to its explicit bounds in any case.
_DT = 1.5e9


def imex_config(
    name: str,
    directory: str | Path,
    *,
    decomposition: str = "x_slab",
    tol: float | str | None = "tight",
    n_steps: int = IMEX_STEPS,
    frequency: int = 1_000_000,
    check_halos: bool | None = None,
    linear: str = "minres",
) -> dict[str, Any]:
    """The raw ``imex_fd`` config of scenario ``name`` writing to ``directory``."""
    shape, kinds, ti_type = IMEX_SCENARIOS[name]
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
        "time": {"dt": _DT, "n_steps": n_steps},
        "physics": {"model": "binary_allen_cahn"},
        "solver": {"kind": "imex_fd", "imex": {"linear": linear}},
        "output": {
            "directory": str(directory),
            "frequency": frequency,
            "format": "npz",
            "fields": ["phis"],
            "handoff": "both",
        },
        "optimization": {"ti_type": ti_type},
    }
    if tol == "tight":
        tol = TIGHT_TOL if ti_type == "f64" else None
    if tol is not None:
        cfg["solver"]["imex"]["tol"] = tol
    if decomposition != "none":
        check = name in IMEX_CHECKED if check_halos is None else check_halos
        cfg["parallel"] = {"decomposition": decomposition, "check_halos": check}
        cfg["allow_experimental"] = True
    return cfg


def imex_precision(name: str) -> str:
    return IMEX_SCENARIOS[name][2]


def _manager(name: str, directory: Path, *, context: Any = None, **overrides: Any):
    from tipf.Sim_managers.config.schema import SimConfig
    from tipf.Sim_managers.unified_manager import UnifiedSimManager

    raw = imex_config(name, directory, **overrides)
    return UnifiedSimManager(SimConfig.model_validate(raw), context=context)


def _owned_phis(manager: Any) -> np.ndarray:
    model = manager._legacy_model
    if getattr(manager, "_context", None) is not None:
        return _owned_storage(manager._grid, model.phis)[..., 0]
    return model.phis.to_numpy()[..., 0]


def _perturb_and_seed(manager: Any) -> None:
    """Add the globally indexed perturbation, write the Dirichlet slabs, reseed the IMEX state."""
    from tipf_slab_programs import _Views

    _Views(manager).perturb()
    manager._legacy_model._imex_seed_kernel()


def imex_trajectory(manager: Any, steps: int = IMEX_STEPS) -> dict[str, Any]:
    """Perturbed IC, then ``steps`` IMEX steps: ``phis`` and solve diagnostics per step."""
    _perturb_and_seed(manager)
    out: dict[str, Any] = {"perturbed": _owned_phis(manager), "phis": [], "solve": []}
    strategy = manager._strategy
    for step in range(steps):
        strategy.step(step)
        res = strategy.last_result
        out["phis"].append(_owned_phis(manager))
        out["solve"].append(
            {
                "status": res.linear_status,
                "iters": res.linear_iters,
                "residual": res.linear_residual,
                "rhs_norm": res.rhs_norm,
            }
        )
    return out


def rank_imex_compare(
    ctx: Any, names: list[str], root: str, tol: float | str | None = "tight"
) -> dict[str, Any]:
    """Every scenario as x_slab on this rank and, on rank 0, serially."""
    result: dict[str, Any] = {"rank": ctx.rank, "slab": {}, "serial": {}, "start": {}}
    for name in names:
        manager = _manager(name, Path(root) / name / "x_slab", context=ctx, tol=tol)
        result["start"][name] = manager._grid.owned_start
        result["slab"][name] = imex_trajectory(manager)
        integrator = manager._strategy.integrator
        result.setdefault("exchanges", {})[name] = integrator.operator.exchange.refreshes
        result.setdefault("lift_refreshes", {})[name] = integrator.lift_cache_refreshes
        if ctx.rank == 0:
            serial = _manager(name, Path(root) / name / "serial", decomposition="none", tol=tol)
            result["serial"][name] = imex_trajectory(serial)
    return result


def rank_imex_krylov_compare(
    ctx: Any, names: list[str], root: str, linears: list[str]
) -> dict[str, Any]:
    """Every scenario with every linear solver as x_slab; rank 0 also serially, on a one-rank
    space. Keys are ``"<linear>/<scenario>"``; the slab entry carries the solver's buffers."""
    result: dict[str, Any] = {"slab": {}, "serial": {}, "buffers": {}}
    for name in names:
        for linear in linears:
            key = f"{linear}/{name}"
            directory = Path(root) / linear / name
            manager = _manager(name, directory / "x_slab", context=ctx, linear=linear)
            result["slab"][key] = imex_trajectory(manager)
            result["buffers"][key] = {
                r["field"]: (r["shape"], r["components"])
                for r in manager._strategy.allocation_records()
            }
            if ctx.rank == 0:
                with serial_solvers_on_a_one_rank_space():
                    serial = _manager(
                        name, directory / "serial", decomposition="none", linear=linear
                    )
                result["serial"][key] = imex_trajectory(serial)
    return result


class _StaleOperand:
    """Operand exchange that refreshes only the first time (a stale-halo fault)."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self._done = False
        self.refreshes = 0

    def refresh(self, name: str) -> None:
        if not self._done:
            self._inner.refresh(name)
            self._done = True
        self.refreshes += 1


def rank_imex_stale_operand(ctx: Any, name: str, root: str) -> dict[str, Any]:
    """x_slab IMEX trajectory whose operand halo is exchanged once and then left stale."""
    manager = _manager(name, Path(root) / name / "stale", context=ctx, check_halos=False)
    operator = manager._strategy.integrator.operator
    operator._exchange = _StaleOperand(operator._exchange)
    result = {"slab": imex_trajectory(manager), "start": manager._grid.owned_start}
    if ctx.rank == 0:
        serial = _manager(name, Path(root) / name / "serial", decomposition="none")
        result["serial"] = imex_trajectory(serial)
    return result


def rank_imex_failure(ctx: Any, name: str, root: str) -> dict[str, Any]:
    """A manager whose solve cannot reach its tolerance: report what every rank raised.

    The config asks for rtol 1e-300; the integrator's absolute floor and iteration limit,
    which the config does not expose, are lowered to 0 and 3 so the solve hits ``maxiter``.
    """
    manager = _manager(name, Path(root) / name / "fail", context=ctx, tol=1.0e-300)
    integrator = manager._strategy.integrator
    integrator._atol = 0.0
    integrator._maxiter = 3
    before = _owned_phis(manager)
    try:
        manager._strategy.step(0)
    except Exception as exc:
        return {
            "type": type(exc).__name__,
            "message": str(exc),
            "unchanged": bool(np.array_equal(before, _owned_phis(manager))),
            "result": vars(manager._strategy.last_result),
        }
    return {"type": None, "message": "", "unchanged": False, "result": None}


def rank_imex_build_failure(ctx: Any, root: str) -> dict[str, Any]:
    """Construct an x_slab IMEX manager whose strategy build fails on rank 1 only.

    Rank 1's slab integrator raises after its operator's collective schedule build and its
    solver allocation, as an out-of-memory error at that point would. Reports what every
    rank raised.
    """
    from tipf.parallel import imex as slab_imex

    original = slab_imex.SlabIMEXIntegrator.__init__

    def failing_init(self: Any, *args: Any, **kwargs: Any) -> None:
        original(self, *args, **kwargs)
        raise MemoryError("injected IMEX strategy allocation failure")

    if ctx.rank == 1:
        slab_imex.SlabIMEXIntegrator.__init__ = failing_init
    try:
        _manager("imex_2d_dirichlet_x_f64", Path(root) / "build_failure", context=ctx)
    except Exception as exc:
        cause = exc.__cause__
        return {
            "type": type(exc).__name__,
            "message": str(exc),
            "cause": None if cause is None else type(cause).__name__,
        }
    finally:
        slab_imex.SlabIMEXIntegrator.__init__ = original
    return {"type": None, "message": "", "cause": None}


def rank_imex_lift_failure(ctx: Any, root: str) -> dict[str, Any]:
    """Construct an x_slab IMEX manager whose lift-state allocation fails on rank 1 only.

    The Dirichlet lifting state is allocated on first request. Rank 1's request raises, as an
    out-of-memory error in its SNode materialization would. The request must come under the
    first setup gather, ahead of the operator's collective schedule build. Reports what every
    rank raised.
    """
    from tipf.bcs import runtime

    original = runtime.BoundBoundaryPlan._lift_state

    def failing_lift_state(self: Any, field_name: str) -> Any:
        raise MemoryError("injected lift state allocation failure")

    if ctx.rank == 1:
        runtime.BoundBoundaryPlan._lift_state = failing_lift_state
    try:
        _manager("imex_2d_dirichlet_x_f64", Path(root) / "lift_failure", context=ctx)
    except Exception as exc:
        cause = exc.__cause__
        return {
            "type": type(exc).__name__,
            "message": str(exc),
            "cause": None if cause is None else type(cause).__name__,
        }
    finally:
        runtime.BoundBoundaryPlan._lift_state = original
    return {"type": None, "message": "", "cause": None}


def rank_imex_run(ctx: Any, name: str, root: str, frequency: int = 2) -> dict[str, Any]:
    """``run_x_slab`` of a scenario with dumps; rank 0 also runs it serially to completion."""
    from tipf.parallel.launch import run_x_slab
    from tipf.Sim_managers.config.schema import SimConfig
    from tipf.Sim_managers.unified_manager import UnifiedSimManager

    raw = imex_config(name, Path(root) / "x_slab", n_steps=5, frequency=frequency)
    manager = run_x_slab(SimConfig.model_validate(raw), context=ctx)
    result = {
        "rank": ctx.rank,
        "owned": [manager._grid.owned_start, manager._grid.owned_stop],
        "phis": _owned_phis(manager),
        "checks": manager._step_boundary.checks,
    }
    if ctx.rank == 0:
        serial_raw = imex_config(
            name, Path(root) / "serial", decomposition="none", n_steps=5, frequency=frequency
        )
        serial = UnifiedSimManager(SimConfig.model_validate(serial_raw))
        result["serial_ic"] = _owned_phis(serial)
        serial.run()
        result["serial_phis"] = _owned_phis(serial)
    return result


__all__ = [
    "IMEX_CHECKED",
    "IMEX_SCENARIOS",
    "IMEX_STEPS",
    "TIGHT_TOL",
    "imex_config",
    "imex_precision",
    "rank_imex_build_failure",
    "rank_imex_cases",
    "rank_imex_compare",
    "rank_imex_failure",
    "rank_imex_krylov_compare",
    "rank_imex_lift_failure",
    "rank_imex_run",
    "rank_imex_stale_operand",
    "rank_imex_steps",
    "rank_operator_cases",
    "rank_operator_matrix",
    "serial_solvers_on_a_one_rank_space",
    "slab_setup",
]
