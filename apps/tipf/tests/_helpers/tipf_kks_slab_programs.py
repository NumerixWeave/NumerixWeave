"""Rank programs and oracles for the KKS x-slab tests.

The functions named ``rank_*`` run inside :func:`tidist.testing.run_ranks` children (one
process per rank, CPU Taichi, loopback transport); they must stay importable by module name.
Every rank builds the same scenario as an ``x_slab`` run, and rank 0 also builds the serial
run of it in its own process, so the reference uses the same Taichi build and settings.

Scenarios are small three-phase, one-species KKS grids with the physics of demos 01a
(CASE_2) and 02a (CASE_5), antitrapping on for the solid-liquid pairs. Before the first
step the state gets a globally indexed perturbation: ``phis`` is reweighted per phase by a
nonseparable hash-like field and renormalised onto the simplex (pure phases stay pure), and
``c`` is scaled by another one. The perturbation varies along y and z, so the diagonal
stencil links and a z-dependent 3-D state are exercised across the cut.
"""

from __future__ import annotations

import math
import traceback
from pathlib import Path
from typing import Any

import numpy as np

STEPS = 5
"""Steps of the multi-step comparison (the first one is also the one-step comparison)."""

_PHI_AMPLITUDE = 0.3
_C_AMPLITUDE = 0.05

_FACES_2D = ("x_min", "x_max", "y_min", "y_max")
_FACES_3D = (*_FACES_2D, "z_min", "z_max")

#: Quantities compared after a step. Each holds its stage value after the whole step: stage
#: 1 writes D_phi_i and c_i, stage 2 J, M_field, the rates and the energy density, and
#: nothing later changes them; phis is the advanced and projected phase, c the new species.
QUANTITIES = (
    "D_phi_i",
    "c_i",
    "antitrapping_current",
    "M_field",
    "phis_rates",
    "energy_density",
    "phis",
    "c",
    "T",
)

#: The fields exchanged under the c topology, whose ghost planes are checked after a step.
INTERMEDIATES = ("D_phi_i", "c_i", "antitrapping_current")


def _faces(kinds: dict[str, Any], dims: int) -> dict[str, Any]:
    names = _FACES_2D if dims == 2 else _FACES_3D
    policy = {}
    for name in names:
        kind = kinds.get(name, kinds.get(name[0], "neumann"))
        if isinstance(kind, tuple):
            policy[name] = {"kind": kind[0], "value": [kind[1]]}
        else:
            policy[name] = {"kind": kind}
    return policy


#: name -> (global shape, initial case, interface_energy_12, phis faces, c faces, precision).
SCENARIOS: dict[str, tuple[tuple[int, ...], str, float, dict, dict, str]] = {
    # Shrunk demo 01a: CASE_2 liquid layer in a grain boundary, Neumann everywhere.
    "01a_case2_2d": ((23, 13), "CASE_2", 1.0, {}, {}, "f64"),
    # Shrunk demo 02a: CASE_5 grooving, gamma_12 = 3, Neumann everywhere.
    "02a_case5_2d": ((23, 13), "CASE_5", 3.0, {}, {}, "f64"),
    # Demo 01b physics in 3-D with a z-dependent perturbation and a periodic z axis.
    "01b_case2_3d": ((13, 9, 6), "CASE_2", 1.0, {"z": "periodic"}, {"z": "periodic"}, "f64"),
    # A square whose x edges sit on the R = 3 cuts (planes 11 and 21 of 31).
    "cut_interface_2d": ((31, 11), "CASE_7", 1.0, {}, {}, "f64"),
    # Different phis and c policies: phis periodic in x, c Neumann in x and periodic in y.
    "mixed_policies_2d": (
        (22, 12),
        "CASE_2",
        1.0,
        {"x": "periodic", "y": "neumann"},
        {"x": "neumann", "y": "periodic"},
        "f64",
    ),
    # f32, 3-D: c Dirichlet on x_min (a reservoir) and Neumann x_max, phis Neumann.
    "mixed_dirichlet_3d_f32": (
        (12, 7, 5),
        "CASE_5",
        3.0,
        {},
        {"x_min": ("dirichlet", 0.05), "y": "periodic"},
        "f32",
    ),
}

#: Scenarios run in check mode (poisoned ghost planes, sequence words, non-finite scans).
CHECKED = frozenset({"01b_case2_3d", "mixed_dirichlet_3d_f32", "cut_interface_2d"})


def precision_of(name: str) -> str:
    """The working precision of scenario ``name``; its ranks need this ``default_fp``."""
    return SCENARIOS[name][5]


def scenario_config(
    name: str,
    directory: str | Path,
    *,
    decomposition: str = "x_slab",
    check_halos: bool | None = None,
    n_steps: int = STEPS,
) -> dict[str, Any]:
    """The raw config dict of scenario ``name`` writing to ``directory``."""
    shape, case, ie12, phis_kinds, c_kinds, ti_type = SCENARIOS[name]
    dims = len(shape)
    solid_liquid = {"interface_energy": 1.0, "mobility": 1.0e-12}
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
        "bc": {"fields": {"phis": _faces(phis_kinds, dims), "c": _faces(c_kinds, dims)}},
        "materials": {
            "n_phases": 3,
            "n_species": 1,
            "gas_constant": 8.31446,
            "molar_volume": 1.0e-5,
            "solvent_melting_temp": 1000.0,
            "interactions": {
                "12": {
                    "interface_energy": ie12,
                    "mobility": 1.0e-14,
                    "antitrapping_correction": False,
                    "mobility_correction": False,
                },
                "13": {
                    **solid_liquid,
                    "antitrapping_correction": True,
                    "mobility_correction": True,
                },
                "23": {
                    **solid_liquid,
                    "antitrapping_correction": True,
                    "mobility_correction": True,
                },
            },
            "phase_species": {
                "1_1": {"diffusion": 1.0e-12, "slope": -10000.0},
                "2_1": {"diffusion": 1.0e-12, "slope": -10000.0},
                "3_1": {"diffusion": 1.0e-10, "slope": -105.0},
            },
        },
        "time": {"dt": 1.0e-9, "n_steps": n_steps},
        "physics": {"model": "multiphase_kks", "initial_condition": case, "temperature": 900.0},
        "solver": {
            "kind": "explicit_fd",
            "newton_max_iter": 100,
            "newton_norm_tol": 1.0e-6,
            "newton_res_tol": 1.0e-6,
        },
        "output": {
            "directory": str(directory),
            "frequency": 1_000_000,
            "format": "npz",
            "fields": ["phis", "c"],
            "handoff": "both",
        },
        "optimization": {"ti_type": ti_type},
    }
    if decomposition != "none":
        check = name in CHECKED if check_halos is None else check_halos
        cfg["parallel"] = {"decomposition": decomposition, "check_halos": check}
        cfg["allow_experimental"] = True
    return cfg


def full_array(field: Any) -> np.ndarray:
    """``field.to_numpy()`` with the component axes of :mod:`tidist.pack`.

    ``to_numpy`` drops the column axis of a one-column matrix field; ``gather_owned`` keeps
    it.
    """
    from tidist import pack

    return field.to_numpy().reshape(*field.shape, *pack.component_shape(field))


def _hashed(shape: tuple[int, ...], salt: float) -> np.ndarray:
    """A nonseparable hash-like field in [-1, 1] over the global index space."""
    index = np.meshgrid(*(np.arange(n, dtype=np.float64) for n in shape), indexing="ij")
    phase = sum((12.9898 + 7.0 * d + salt) * g for d, g in enumerate(index))
    hashed = np.sin(phase) * 43758.5453
    return 2.0 * (hashed - np.floor(hashed)) - 1.0


def perturbed_state(
    phis: np.ndarray,
    c: np.ndarray,
    x_range: slice,
    shape: tuple[int, ...],
    amplitudes: tuple[float, float] = (_PHI_AMPLITUDE, _C_AMPLITUDE),
):
    """``phis`` reweighted per phase and renormalised, and ``c`` scaled, in f64 then cast.

    ``phis`` and ``c`` are the owned block (``x_range`` of the global grid ``shape``).
    """
    weights = np.stack(
        [1.0 + amplitudes[0] * _hashed(shape, 3.1 * a)[x_range] for a in range(phis.shape[-1])],
        axis=-1,
    )
    raw = phis.astype(np.float64) * weights
    new_phis = raw / raw.sum(axis=-1, keepdims=True)
    scale = 1.0 + amplitudes[1] * _hashed(shape, 11.7)[x_range]
    new_c = c.astype(np.float64) * scale[..., None]
    return new_phis.astype(phis.dtype), new_c.astype(c.dtype)


def build(name: str, directory: Path, *, context: Any = None, **overrides: Any):
    """The manager of scenario ``name`` (x_slab with ``context``, else what ``overrides`` say)."""
    from tipf.Sim_managers.config.schema import SimConfig
    from tipf.Sim_managers.unified_manager import UnifiedSimManager

    raw = scenario_config(name, directory, **overrides)
    return UnifiedSimManager(SimConfig.model_validate(raw), context=context)


class Views:
    """Read and write a manager's fields as owned global x ranges."""

    def __init__(self, manager: Any) -> None:
        self.manager = manager
        self.model = manager._legacy_model
        self.grid = manager._grid
        self.slab = getattr(manager, "_context", None) is not None

    def get(self, field: Any) -> np.ndarray:
        if self.slab:
            from tipf.parallel.slab import gather_owned

            return gather_owned(field, self.grid)
        return full_array(field)

    def put(self, field: Any, values: np.ndarray) -> None:
        if self.slab:
            from tipf.parallel.slab import scatter_owned

            scatter_owned(field, self.grid, values)
        else:
            field.from_numpy(values)

    def x_range(self) -> slice:
        if self.slab:
            return slice(self.grid.owned_start, self.grid.owned_stop)
        return slice(None)

    def perturb(self, amplitudes: tuple[float, float] = (_PHI_AMPLITUDE, _C_AMPLITUDE)) -> None:
        """Apply :func:`perturbed_state` to the owned cells, then the Dirichlet writeback."""
        model = self.model
        phis, c = perturbed_state(
            self.get(model.phis),
            self.get(model.c),
            self.x_range(),
            tuple(model.global_size),
            amplitudes,
        )
        self.put(model.phis, phis)
        self.put(model.c, c)
        model.boundary.initial_writeback()

    def quantities(self) -> dict[str, np.ndarray]:
        return {name: self.get(getattr(self.model, name)) for name in QUANTITIES}


def ghost_planes(manager: Any, topology: str = "c") -> dict[str, dict[int, np.ndarray]]:
    """The received ghost planes of the c-topology intermediates, by global x plane.

    Only ghost planes an exchange fills are listed: across an internal cut, and across the
    domain edge when the topology is periodic in x.
    """
    grid = manager._grid
    codes = manager._boundary_plan.face_codes(topology)
    periodic = codes[0] == "periodic"
    n = grid.global_size[0]
    lo, hi = grid.owned_storage
    planes = {}
    if grid.owned_start > 0 or periodic:
        planes[lo - 1] = (grid.owned_start - 1) % n
    if grid.owned_stop < n or periodic:
        planes[hi] = grid.owned_stop % n
    model = manager._legacy_model
    out: dict[str, dict[int, np.ndarray]] = {}
    for name in INTERMEDIATES:
        values = full_array(getattr(model, name))
        out[name] = {g: values[s].copy() for s, g in planes.items()}
    return out


#: Fields no stage reads at a neighbouring cell; their ghost planes are never exchanged.
LOCAL_FIELDS = ("T", "c", "M_field", "phis_rates", "energy_density")


def poison_local_fields(manager: Any) -> None:
    """Fill the ghost planes of :data:`LOCAL_FIELDS` with NaN; a neighbour read would show."""
    from tipf.parallel.slab import poison_ghost_planes

    model = manager._legacy_model
    for name in LOCAL_FIELDS:
        poison_ghost_planes(getattr(model, name), manager._grid)


def trajectory(manager: Any, steps: int = STEPS, *, ghosts: bool = False) -> dict[str, Any]:
    """IC, the perturbed state, every quantity after one step and after ``steps`` steps."""
    views = Views(manager)
    model = views.model
    out: dict[str, Any] = {"ic_phis": views.get(model.phis), "ic_c": views.get(model.c)}
    views.perturb()
    strategy = manager._strategy
    strategy.step(0)
    out["one_step"] = views.quantities()
    if ghosts:
        out["ghosts"] = ghost_planes(manager)
    for step in range(1, steps):
        strategy.step(step)
    out["steps"] = views.quantities()
    return out


def rank_compare(ctx: Any, names: list[str], root: str) -> dict[str, Any]:
    """Run every scenario as x_slab on this rank, plus the serial run on rank 0."""
    root_path = Path(root)
    result: dict[str, Any] = {"rank": ctx.rank, "slab": {}, "serial": {}, "start": {}}
    result["exchanges"] = {}
    for name in names:
        manager = build(name, root_path / name / "x_slab", context=ctx)
        if manager.cfg.parallel.check_halos:
            poison_local_fields(manager)
        result["start"][name] = manager._grid.owned_start
        result["slab"][name] = trajectory(manager, ghosts=True)
        result["exchanges"][name] = manager._halo_exchange.refreshes
        if ctx.rank == 0:
            serial = build(name, root_path / name / "serial", decomposition="none")
            result["serial"][name] = trajectory(serial)
    return result


def rank_mass(ctx: Any, name: str, root: str, steps: int) -> dict[str, Any]:
    """Global diagnostics of an x_slab run after every step; serial inventories on rank 0."""
    from tipf.parallel.slab import global_kks_diagnostics

    manager = build(name, Path(root) / "x_slab", context=ctx)
    Views(manager).perturb()
    model = manager._legacy_model
    history = [global_kks_diagnostics(ctx, model)]
    for step in range(steps):
        manager._strategy.step(step)
        history.append(global_kks_diagnostics(ctx, model))
    result: dict[str, Any] = {"history": history}
    if ctx.rank == 0:
        serial = build(name, Path(root) / "serial", decomposition="none")
        Views(serial).perturb()
        smodel = serial._legacy_model
        sums = [smodel.c.to_numpy().sum(axis=tuple(range(smodel.dims)))]
        for step in range(steps):
            serial._strategy.step(step)
            sums.append(smodel.c.to_numpy().sum(axis=tuple(range(smodel.dims))))
        result["serial_inventory"] = np.asarray(sums)
        result["serial_diagnostics"] = smodel.owned_diagnostics()
    return result


class SkipExchanges:
    """Exchange wrapper that stops exchanging ``names`` after the first ``keep`` steps.

    The skipped fields keep the ghost values of their last real exchange: a stale
    intermediate, or, for the antitrapping current, a missing exchange.
    """

    def __init__(self, inner: Any, names: tuple[str, ...], keep: int = 1) -> None:
        self._inner = inner
        self._names = set(names)
        self._keep = keep
        self._completed: dict[str, int] = {}

    def _skip(self, name: str) -> bool:
        return name in self._names and self._completed.get(name, 0) >= self._keep

    def start(self, name: str) -> None:
        if not self._skip(name):
            self._inner.start(name)

    def refresh(self, name: str) -> None:
        if not self._skip(name):
            self._inner.refresh(name)
        self._completed[name] = self._completed.get(name, 0) + 1


def rank_faulty_exchange(
    ctx: Any, name: str, root: str, skipped: tuple[str, ...]
) -> dict[str, Any]:
    """x_slab trajectory whose ``skipped`` exchanges stop after step 0; serial on rank 0."""
    manager = build(name, Path(root) / "fault", context=ctx, check_halos=False)
    strategy = manager._strategy
    strategy._halo_exchange = SkipExchanges(strategy._halo_exchange, skipped)
    result = {"slab": trajectory(manager), "start": manager._grid.owned_start}
    if ctx.rank == 0:
        result["serial"] = trajectory(build(name, Path(root) / "s", decomposition="none"))
    return result


def rank_failure(ctx: Any, name: str, root: str, fault: str) -> dict[str, Any]:
    """Inject ``fault`` on rank 1 only and run the steps; report what every rank raised.

    ``nonfinite``: a NaN in ``c`` at an interior owned cell of rank 1 before step 1, far
    enough from the cuts that one step leaves it on rank 1. ``dt``: rank 1 sets ``dt`` to
    twice the explicit concentration limit before step 1.
    """
    manager = build(name, Path(root) / fault, context=ctx, check_halos=False)
    model = manager._legacy_model
    grid = manager._grid
    strategy = manager._strategy
    steps_done = 0
    try:
        for step in range(3):
            if step == 1 and ctx.rank == 1:
                if fault == "nonfinite":
                    values = Views(manager).get(model.c)
                    index = (values.shape[0] // 2, *(n // 2 for n in values.shape[1:-1]), 0)
                    values[index] = math.nan
                    Views(manager).put(model.c, values)
                elif fault == "dt":
                    model.dt[None] = 2.0 * model.dt_c
            strategy.step(step)
            steps_done += 1
    except Exception as exc:  # the collective status raises the same error on every rank
        return {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
            "steps_done": steps_done,
            "owned": grid.owned_count,
        }
    return {
        "type": None,
        "message": "",
        "traceback": "",
        "steps_done": steps_done,
        "owned": grid.owned_count,
    }


def rank_records(ctx: Any, name: str, root: str) -> dict[str, Any]:
    """Run scenario ``name`` through the entry point, dumping every step; return its records.

    Rank 0 also returns ``parallel.json``, the shard manifest, the ``tipf.parallel`` log
    lines and the serial model's diagnostics after each step.
    """
    import json
    import logging

    from tipf.parallel.launch import run_x_slab
    from tipf.Sim_managers.config.schema import SimConfig

    raw = scenario_config(name, Path(root), n_steps=2)
    raw["output"]["frequency"] = 1
    lines: list[str] = []

    class Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            lines.append(record.getMessage())

    logger = logging.getLogger("tipf.parallel")
    handler, level = Collect(), logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        manager = run_x_slab(SimConfig.model_validate(raw), context=ctx)
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
    out = Path(root) / name
    result: dict[str, Any] = {
        "record": json.loads((out / f"parallel_rank{ctx.rank:04d}.json").read_text()),
        "steps": manager._step_boundary.checks,
        "newton": manager._step_boundary.newton_unconverged,
        "storage": list(manager._grid.d_size),
        "log": lines,
    }
    if ctx.rank == 0:
        result["run_record"] = json.loads((out / "parallel.json").read_text())
        result["manifest"] = json.loads((out / "shards_manifest.json").read_text())
        serial = build(name, Path(root) / "serial", decomposition="none")
        diagnostics = []
        for step in range(2):
            serial._strategy.step(step)
            diagnostics.append(serial._legacy_model.owned_diagnostics())
        result["serial_diagnostics"] = diagnostics
    return result


def build_model(name: str, directory: Path, *, context: Any = None) -> Any:
    """The ``KKSModel`` of scenario ``name`` built as the manager builds it, without the manager.

    On the rank's x-slab with ``context``, else on the serial grid. The manager refuses a
    working dtype other than Taichi's ``default_fp``; this builds the model under any
    ``default_fp``, to test what the model itself does with it.
    """
    from dataclasses import replace

    import taichi as ti

    from tipf.bcs.runtime import BoundaryPlan
    from tipf.grid import SlabGrid, grid_2D, grid_3D
    from tipf.Models.kks import KKSModel
    from tipf.Models.registry import capabilities_of
    from tipf.parallel.slab import x_periodic, x_slab_partition
    from tipf.Sim_managers.config.schema import SimConfig
    from tipf.Sim_managers.unified_manager import UnifiedSimManager

    cfg = SimConfig.model_validate(scenario_config(name, directory, decomposition="none"))
    dtype = ti.f64 if cfg.optimization.ti_type == "f64" else ti.f32
    legacy = UnifiedSimManager._build_legacy_dict(cfg)
    if context is None:
        grid = (grid_2D if cfg.grid.dims == 2 else grid_3D)(legacy)
    else:
        periodic = x_periodic((cfg.bc.fields["phis"].x_min.kind,))
        grid = SlabGrid(
            legacy, x_slab_partition(legacy, context.size, periodic=periodic), context.rank
        )
    specs = tuple(
        replace(
            spec,
            components=(
                getattr(cfg.materials, spec.components)
                if isinstance(spec.components, str)
                else spec.components
            ),
        )
        for spec in capabilities_of("multiphase_kks").boundary_fields
    )
    plan = BoundaryPlan.compile(cfg.bc, specs, grid, dtype)
    directory.mkdir(parents=True, exist_ok=True)
    return KKSModel(legacy, grid, str(directory) + "/", dtype=dtype, boundary_plan=plan)


def rank_timestep(ctx: Any, name: str, root: str) -> dict[str, Any]:
    """``dt`` and ``dt_c`` of scenario ``name`` on x-slabs and, on rank 0, serially.

    The models are built directly (:func:`build_model`), and the slab limits are reduced
    over the ranks as the manager does. The manager itself must refuse the scenario when
    Taichi's ``default_fp`` is not the scenario's precision: ``refusal`` holds the type and
    message every rank raised, or ``None``.
    """
    from tipf.parallel.slab import agree_on_timestep

    model = build_model(name, Path(root) / "x_slab", context=ctx)
    agree_on_timestep(ctx, model.timestep_fields())
    result: dict[str, Any] = {"dt": float(model.dt[None]), "dt_c": model.dt_c}
    if ctx.rank == 0:
        serial = build_model(name, Path(root) / "serial")
        result.update(serial_dt=float(serial.dt[None]), serial_dt_c=serial.dt_c)
    try:
        build(name, Path(root) / "manager", context=ctx)
    except Exception as exc:
        result["refusal"] = {"type": type(exc).__name__, "message": str(exc)}
    else:
        result["refusal"] = None
    return result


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


def seam_planes(starts: list[int], n: int) -> list[int]:
    """Global x planes adjacent to a cut (both sides), for the seam-local error report."""
    planes = set()
    for start in starts[1:]:
        planes.update({start - 1, start})
    return sorted(p for p in planes if 0 <= p < n)


__all__ = [
    "CHECKED",
    "INTERMEDIATES",
    "LOCAL_FIELDS",
    "QUANTITIES",
    "SCENARIOS",
    "STEPS",
    "SkipExchanges",
    "Views",
    "build",
    "build_model",
    "full_array",
    "ghost_planes",
    "perturbed_state",
    "poison_local_fields",
    "precision_of",
    "rank_compare",
    "rank_failure",
    "rank_faulty_exchange",
    "rank_mass",
    "rank_records",
    "rank_timestep",
    "scenario_config",
    "seam_planes",
    "tolerance",
    "trajectory",
    "violation",
]
