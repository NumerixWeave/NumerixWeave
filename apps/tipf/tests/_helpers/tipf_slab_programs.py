"""Rank programs and oracles for the x-slab tests.

The functions named ``rank_*`` run inside :func:`tidist.testing.run_ranks` children (one
process per rank, CPU Taichi, loopback transport); they must stay importable by module name.
Every rank builds the same scenario as an ``x_slab`` run, and rank 0 also builds the serial
run of it in its own process, so the reference uses the same Taichi build and settings.

Scenarios are small binary Allen-Cahn grids with an uneven x extent, so R = 3 gives an
interior rank and slabs of different widths. Before the first rate evaluation the tanh
front gets a globally indexed perturbation that is nonseparable (a hash-like field) and has
an oblique Fourier mode; both cross the slab seams and the periodic edges. On the bare
front, which is uniform along y and z, the diagonal stencil links equal the axial ones and a
missing diagonal would go unnoticed.

The manager refuses a working dtype other than Taichi's ``default_fp``, so every rank
process is started with the ``default_fp`` of the scenarios it runs: :func:`ti_init_kwargs`
for one precision, :func:`run_ranks_by_precision` for a mixed list of scenarios.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

# Model units: dx = 1, L = 1e-12, kappa = 12, so the explicit limit is about 1e10 / dims.
_DT = 1.5e9
_PERTURBATION = 0.08

_FACES_2D = ("x_min", "x_max", "y_min", "y_max")
_FACES_3D = (*_FACES_2D, "z_min", "z_max")


def _faces(kinds: dict[str, Any], dims: int) -> dict[str, Any]:
    names = _FACES_2D if dims == 2 else _FACES_3D
    policy = {}
    for name in names:
        kind = kinds.get(name, kinds.get(name[0], "periodic"))
        if isinstance(kind, tuple):
            policy[name] = {"kind": kind[0], "value": [kind[1]]}
        else:
            policy[name] = {"kind": kind}
    return policy


#: name -> (global shape, face kinds per axis or face, working precision).
SCENARIOS: dict[str, tuple[tuple[int, ...], dict[str, Any], str]] = {
    "2d_periodic_f64": ((11, 7), {}, "f64"),
    "2d_periodic_f32": ((10, 6), {}, "f32"),
    # Width-one slabs at R = 3 (2, 1, 1 planes); the x_max reflection reads a ghost plane.
    "2d_dirichlet_x_f64": (
        (4, 6),
        {"x_min": ("dirichlet", 1.0), "x_max": ("dirichlet", 0.0), "y": "neumann"},
        "f64",
    ),
    "2d_neumann_x_f32": ((10, 5), {"x": "neumann", "y": "periodic"}, "f32"),
    "3d_periodic_f64": ((7, 5, 4), {}, "f64"),
    "3d_periodic_f32": ((8, 4, 5), {}, "f32"),
    # The demo 05 policy: Dirichlet x, Neumann y and z.
    "3d_dirichlet_x_f64": (
        (7, 5, 4),
        {"x_min": ("dirichlet", 1.0), "x_max": ("dirichlet", 0.0), "y": "neumann", "z": "neumann"},
        "f64",
    ),
    # Neumann on the cut axis, periodic y, Dirichlet z.
    "3d_mixed_f32": (
        (5, 4, 6),
        {"x": "neumann", "y": "periodic", "z_min": ("dirichlet", 0.3), "z_max": ("dirichlet", 0.7)},
        "f32",
    ),
}

#: Scenarios run in check mode (poisoned ghost planes, sequence words, non-finite scan).
CHECKED = frozenset(
    {"2d_dirichlet_x_f64", "2d_neumann_x_f32", "3d_dirichlet_x_f64", "3d_mixed_f32"}
)

STEPS = 4
"""Steps of the multi-step comparison (the first one is also the one-step comparison)."""


def scenario_config(
    name: str,
    directory: str | Path,
    *,
    decomposition: str = "x_slab",
    check_halos: bool | None = None,
    n_steps: int = STEPS,
    frequency: int = 1_000_000,
) -> dict[str, Any]:
    """The raw config dict of scenario ``name`` writing to ``directory``."""
    shape, kinds, ti_type = SCENARIOS[name]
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
        "solver": {"kind": "explicit_fd"},
        "output": {
            "directory": str(directory),
            "frequency": frequency,
            "format": "npz",
            "fields": ["phis"],
            "handoff": "both",
        },
        "optimization": {"ti_type": ti_type},
    }
    if decomposition != "none":
        check = name in CHECKED if check_halos is None else check_halos
        cfg["parallel"] = {"decomposition": decomposition, "check_halos": check}
        cfg["allow_experimental"] = True
    return cfg


def perturbation(shape: tuple[int, ...]) -> np.ndarray:
    """A globally indexed f64 perturbation: a hash-like nonseparable field plus an oblique mode."""
    index = np.meshgrid(*(np.arange(n, dtype=np.float64) for n in shape), indexing="ij")
    phase = sum((12.9898 + 7.0 * d) * g for d, g in enumerate(index))
    hashed = np.sin(phase) * 43758.5453
    hashed = 2.0 * (hashed - np.floor(hashed)) - 1.0
    oblique = np.sin(
        2.0
        * math.pi
        * sum((d + 1) * g / n for d, (g, n) in enumerate(zip(index, shape, strict=True)))
    )
    return _PERTURBATION * (0.7 * hashed + 0.3 * oblique)


def _build(name: str, directory: Path, *, context: Any = None, **overrides: Any):
    from tipf.Sim_managers.config.schema import SimConfig
    from tipf.Sim_managers.unified_manager import UnifiedSimManager

    raw = scenario_config(name, directory, **overrides)
    return UnifiedSimManager(SimConfig.model_validate(raw), context=context)


class _Views:
    """Read and write a manager's ``phis``-family fields as owned global x ranges."""

    def __init__(self, manager: Any) -> None:
        self.manager = manager
        self.model = manager._legacy_model
        self.grid = manager._grid
        self.slab = getattr(manager, "_context", None) is not None

    def get(self, field: Any) -> np.ndarray:
        if self.slab:
            from tipf.parallel.slab import gather_owned

            return gather_owned(field, self.grid)
        return field.to_numpy()

    def x_range(self) -> slice:
        if self.slab:
            return slice(self.grid.owned_start, self.grid.owned_stop)
        return slice(None)

    def perturb(self) -> None:
        """Add the global perturbation to the owned planes, then the exact Dirichlet writeback."""
        phis = self.get(self.model.phis)
        shape = tuple(self.model.global_size)
        local = perturbation(shape)[self.x_range()][..., None]
        new = (phis.astype(np.float64) + local).astype(phis.dtype)
        if self.slab:
            from tipf.parallel.slab import scatter_owned

            scatter_owned(self.model.phis, self.grid, new)
        else:
            self.model.phis.from_numpy(new)
        self.model.boundary.initial_writeback()


def trajectory(manager: Any, steps: int = STEPS) -> dict[str, np.ndarray]:
    """IC, perturbed state, first rate/energy, one step and ``steps`` steps of a manager."""
    views = _Views(manager)
    model = views.model
    out = {"ic": views.get(model.phis)}
    views.perturb()
    out["perturbed"] = views.get(model.phis)
    strategy = manager._strategy
    strategy.step(0)
    out["phis_rates"] = views.get(model.phis_rates)
    out["energy_density"] = views.get(model.energy_density)
    out["one_step"] = views.get(model.phis)
    for step in range(1, steps):
        strategy.step(step)
    out["steps"] = views.get(model.phis)
    return out


def rank_compare(ctx: Any, names: list[str], root: str) -> dict[str, Any]:
    """Run every scenario as x_slab on this rank, plus the serial run on rank 0."""
    root_path = Path(root)
    result: dict[str, Any] = {"rank": ctx.rank, "slab": {}, "serial": {}, "start": {}}
    for name in names:
        manager = _build(name, root_path / name / "x_slab", context=ctx)
        result["start"][name] = manager._grid.owned_start
        result["slab"][name] = trajectory(manager)
        result.setdefault("exchanges", {})[name] = manager._halo_exchange.refreshes
        if ctx.rank == 0:
            serial = _build(name, root_path / name / "serial", decomposition="none")
            result["serial"][name] = trajectory(serial)
    return result


class _StaleHalo:
    """Exchange wrapper that refreshes only the first time (a stale-halo fault)."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self._done = False

    def refresh(self, name: str) -> None:
        if not self._done:
            self._inner.refresh(name)
            self._done = True


class _SkippedHalo:
    """Exchange wrapper that only poisons the ghost planes from call ``skip_from`` on."""

    def __init__(self, inner: Any, grid: Any, fields: dict[str, Any], skip_from: int) -> None:
        self._inner = inner
        self._grid = grid
        self._fields = fields
        self._skip_from = skip_from
        self._calls = 0

    def refresh(self, name: str) -> None:
        from tipf.parallel.slab import poison_ghost_planes

        if self._calls >= self._skip_from:
            poison_ghost_planes(self._fields[name], self._grid)
        else:
            self._inner.refresh(name)
        self._calls += 1


def rank_stale_halo(ctx: Any, name: str, root: str) -> dict[str, Any]:
    """x_slab trajectory whose halo is exchanged once and then left stale."""
    manager = _build(name, Path(root) / name / "stale", context=ctx, check_halos=False)
    manager._strategy._halo_exchange = _StaleHalo(manager._strategy._halo_exchange)
    result = {"slab": trajectory(manager), "start": manager._grid.owned_start}
    if ctx.rank == 0:
        result["serial"] = trajectory(_build(name, Path(root) / name / "s", decomposition="none"))
    return result


def rank_skipped_exchange(ctx: Any, name: str, root: str) -> dict[str, Any]:
    """Check mode with every exchange from the second step on skipped: report what was raised."""
    manager = _build(name, Path(root) / name / "skip", context=ctx, check_halos=True)
    strategy = manager._strategy
    strategy._halo_exchange = _SkippedHalo(
        strategy._halo_exchange, manager._grid, {"phis": manager._legacy_model.phis}, 1
    )
    steps_done = 0
    try:
        for step in range(STEPS):
            strategy.step(step)
            steps_done += 1
    except Exception as exc:  # the collective status raises the same error on every rank
        return {"type": type(exc).__name__, "message": str(exc), "steps_done": steps_done}
    return {"type": None, "message": "", "steps_done": steps_done}


def faulty_rate_without_cross_cut_diagonals(manager: Any) -> np.ndarray:
    """The owned rate if the diagonal values across the cut were missing.

    Emulates an exchange that delivers only the axial neighbour across the slab seam: every
    diagonal stencil read whose x index is a ghost plane falls back to the ghost value at
    the cell's own transverse position. The correction is applied to the real distributed
    rate, after a real exchange, using the rank's real neighbor map for the transverse
    indices. Laplacians: 2-D Karma ``(2/3) L_axial + (1/3) L_diag``, 3-D 19-point.
    """
    model = manager._legacy_model
    grid = manager._grid
    manager._halo_exchange.refresh("phis")
    model.compute_phi_rate_owned(*grid.owned_storage)
    rate = model.phis_rates.to_numpy()[..., 0].astype(np.float64)
    phi = model.phis.to_numpy()[..., 0].astype(np.float64)
    nmap = model.neighbor_maps["phis"].field.to_numpy()
    lo, hi = grid.owned_storage
    ghosts = {lo - 1, hi}
    dx = float(model.dx)
    lk = float(model.L) * float(model.kappa)
    out = rate.copy()
    for index in np.ndindex(*rate.shape):
        if not lo <= index[0] < hi:
            continue
        xs = nmap["x"][index]
        ys = nmap["y"][index]
        delta = 0.0
        for side in (0, 2):
            xg = int(xs[side])
            if xg not in ghosts:
                continue
            if grid.ndim == 2:
                axial = phi[xg, ys[1]]
                diag = phi[xg, ys[0]] + phi[xg, ys[2]]
                delta += (1.0 / 3.0) * (2.0 * axial - diag) / (2.0 * dx**2)
            else:
                zs = nmap["z"][index]
                axial = phi[xg, ys[1], zs[1]]
                diag = (
                    phi[xg, ys[0], zs[1]]
                    + phi[xg, ys[2], zs[1]]
                    + phi[xg, ys[1], zs[0]]
                    + phi[xg, ys[1], zs[2]]
                )
                delta += (4.0 * axial - diag) / (6.0 * dx**2)
        out[index] = rate[index] + lk * delta
    return out[lo:hi]


def rank_dropped_diagonals(ctx: Any, name: str, root: str) -> dict[str, Any]:
    """Faulty (no cross-cut diagonals) and true rates on the bare front and the perturbed state."""
    manager = _build(name, Path(root) / name / "diag", context=ctx, check_halos=False)
    views = _Views(manager)
    result: dict[str, Any] = {"start": manager._grid.owned_start}
    result["bare_faulty"] = faulty_rate_without_cross_cut_diagonals(manager)
    views.perturb()
    result["faulty"] = faulty_rate_without_cross_cut_diagonals(manager)
    result["true"] = views.get(manager._legacy_model.phis_rates)[..., 0]
    if ctx.rank == 0:
        serial = _build(name, Path(root) / name / "s", decomposition="none")
        model = serial._legacy_model
        model.compute_phi_rate()
        result["serial_bare"] = model.phis_rates.to_numpy()[..., 0]
        _Views(serial).perturb()
        model.compute_phi_rate()
        result["serial"] = model.phis_rates.to_numpy()[..., 0]
    return result


def rank_refusal(ctx: Any, case: str, root: str) -> dict[str, Any]:
    """Construct a refused x_slab manager; report the exception and whether fields were placed."""
    import taichi as ti

    from tipf.Sim_managers.config.schema import SimConfig
    from tipf.Sim_managers.unified_manager import UnifiedSimManager
    from tisolvers.utils.snode_trees import snode_trees_in_use

    raw = scenario_config("2d_periodic_f64", Path(root) / "refuse")
    provider = None
    if case == "mechanical_provider":
        provider = object()
    elif case == "different_configs" and ctx.rank == 1:
        raw["time"]["n_steps"] = STEPS + 1

    def trees() -> int:
        # Pending ti.root fields become a tree only when materialized; count them too.
        ti.lang.impl.get_runtime().materialize()
        return snode_trees_in_use()

    before = trees()
    try:
        UnifiedSimManager(SimConfig.model_validate(raw), provider, context=ctx)
    except Exception as exc:
        return {"type": type(exc).__name__, "message": str(exc), "trees_added": trees() - before}
    return {"type": None, "message": "", "trees_added": trees() - before}


def rank_run(ctx: Any, name: str, root: str) -> dict[str, Any]:
    """``UnifiedSimManager(config, context=ctx).run()`` through the distributed entry point."""
    from tipf.parallel.launch import run_x_slab
    from tipf.Sim_managers.config.schema import SimConfig

    raw = scenario_config(name, Path(root) / "x_slab", frequency=2)
    manager = run_x_slab(SimConfig.model_validate(raw), context=ctx)
    return {"rank": ctx.rank, "steps": manager._step_boundary.checks}


def rank_setup_failure(ctx: Any, root: str) -> dict[str, Any]:
    """Construct an x_slab manager whose setup fails on rank 1 only; report what was raised."""
    from tipf.Sim_managers.config.schema import SimConfig
    from tipf.Sim_managers.unified_manager import UnifiedSimManager

    raw = scenario_config("2d_periodic_f64", Path(root) / "setup")

    class _FailingOnRankOne(UnifiedSimManager):
        def _construct(self, config: Any, mechanical_driving_force: Any) -> None:
            if ctx.rank == 1:
                raise ValueError("injected setup failure")
            super()._construct(config, mechanical_driving_force)

    try:
        _FailingOnRankOne(SimConfig.model_validate(raw), context=ctx)
    except Exception as exc:
        cause = exc.__cause__
        return {
            "type": type(exc).__name__,
            "message": str(exc),
            "cause": None if cause is None else type(cause).__name__,
        }
    return {"type": None, "message": "", "cause": None}


def rank_demo(
    ctx: Any, path: str, root: str, n_steps: int, dt: float | None = None
) -> dict[str, Any]:
    """Run a demo config as x_slab on this rank; rank 0 also runs it serially.

    Only the output directory, ``n_steps``, ``dt`` (when given), the opt-in and the
    decomposition are changed. Returns this rank's owned final ``phis`` (component 0) and,
    on rank 0, the serial initial and final ``phis``.
    """
    import yaml

    from tipf.parallel.launch import run_x_slab
    from tipf.parallel.slab import gather_owned
    from tipf.Sim_managers.config.schema import SimConfig
    from tipf.Sim_managers.unified_manager import UnifiedSimManager

    def config(directory: Path, decomposition: bool) -> Any:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        raw["output"]["directory"] = str(directory)
        raw["time"]["n_steps"] = n_steps
        if dt is not None:
            raw["time"]["dt"] = dt
        if decomposition:
            raw["parallel"] = {"decomposition": "x_slab"}
            raw["allow_experimental"] = True
        return SimConfig.model_validate(raw)

    manager = run_x_slab(config(Path(root) / "x_slab", True), context=ctx)
    result: dict[str, Any] = {
        "start": manager._grid.owned_start,
        "phis": gather_owned(manager._legacy_model.phis, manager._grid)[..., 0],
    }
    if ctx.rank == 0:
        serial = UnifiedSimManager(config(Path(root) / "serial", False))
        result["serial_ic"] = serial._legacy_model.phis.to_numpy()[..., 0]
        serial.run()
        result["serial"] = serial._legacy_model.phis.to_numpy()[..., 0]
    return result


def assemble(results: list[dict[str, Any]], key: str, name: str, quantity: str) -> np.ndarray:
    """Concatenate the ranks' owned blocks of one quantity along x, in rank order."""
    starts = [r["start"][name] if isinstance(r["start"], dict) else r["start"] for r in results]
    assert starts == sorted(starts)
    blocks = [r[key][name][quantity] if name is not None else r[key][quantity] for r in results]
    return np.concatenate(blocks, axis=0)


def tolerance(dtype: np.dtype) -> float:
    """Acceptance rtol: 1e-10 for f64, 1e-5 for f32."""
    return 1.0e-10 if np.dtype(dtype) == np.float64 else 1.0e-5


def violation(distributed: np.ndarray, serial: np.ndarray, rtol: float) -> float:
    """Largest ``|d - s| / (rtol |s| + atol)`` with ``atol = rtol max|s|``; <= 1 passes."""
    d = np.asarray(distributed, dtype=np.float64)
    s = np.asarray(serial, dtype=np.float64)
    if d.shape != s.shape:
        raise AssertionError(f"shape {d.shape} != serial {s.shape}")
    atol = rtol * float(np.max(np.abs(s)))
    bound = rtol * np.abs(s) + atol
    if not np.all(np.isfinite(d)):
        return math.inf
    return float(np.max(np.abs(d - s) / np.where(bound > 0, bound, 1.0)))


def ti_init_kwargs(ti_type: str) -> dict[str, Any]:
    """``ti.init`` keywords whose ``default_fp`` is the working precision ``ti_type``."""
    import taichi as ti

    return {"default_fp": ti.f64 if ti_type == "f64" else ti.f32}


def run_ranks_by_precision(
    ranks: int,
    program: Any,
    names: list[str],
    *args: Any,
    precision: Any,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """``run_ranks(ranks, program, names, *args)`` once per working precision, merged per rank.

    ``precision(name)`` gives a scenario's ``ti_type``; each run starts its ranks with that
    ``default_fp`` and gets the scenarios of that precision, in their order in ``names``.
    The per-rank result dicts are merged key by key (nested dicts by name).
    """
    from tidist.testing import run_ranks

    groups: dict[str, list[str]] = {}
    for name in names:
        groups.setdefault(precision(name), []).append(name)
    merged: list[dict[str, Any]] = [{} for _ in range(ranks)]
    for ti_type, group in groups.items():
        results = run_ranks(
            ranks, program, group, *args, ti_init_kwargs=ti_init_kwargs(ti_type), **kwargs
        )
        for target, result in zip(merged, results, strict=True):
            for key, value in result.items():
                if isinstance(value, dict):
                    target.setdefault(key, {}).update(value)
                else:
                    target[key] = value
    return merged


def precision_of(name: str) -> str:
    """The working precision of binary scenario ``name``."""
    return SCENARIOS[name][2]


__all__ = [
    "CHECKED",
    "SCENARIOS",
    "STEPS",
    "assemble",
    "perturbation",
    "precision_of",
    "rank_compare",
    "rank_demo",
    "rank_dropped_diagonals",
    "rank_refusal",
    "rank_run",
    "rank_setup_failure",
    "rank_skipped_exchange",
    "rank_stale_halo",
    "run_ranks_by_precision",
    "scenario_config",
    "ti_init_kwargs",
    "tolerance",
    "trajectory",
    "violation",
]
