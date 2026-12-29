"""Scenarios and rank programs for KKS with cubic anisotropy, serial and as x-slabs.

The scenarios are those of ``tipf_kks_slab_programs`` (same materials, grid spacing and
perturbation) with ``physics.anisotropy`` set to a rotated cubic law. The perturbed interface
varies along y as well, so its normals take every direction and the pair fields change along
the planes next to a cut. The strength 0.05 is below 1/15, where the interface stiffness turns
negative.

The functions named ``rank_*`` run inside :func:`tidist.testing.run_ranks` children and must
stay importable by module name.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import tipf_kks_slab_programs as kks

ZETA = 0.05
ANGLE_DEG = 17.0

#: Fields of the cubic kernel, written by stage 1 and read at a neighbour by stage 2.
PAIR_FIELDS = ("anisotropy", "anisotropy_term")

#: Steps of the fault runs. The stale pair field drifts away from the true one at first in
#: proportion to the step, so its effect on ``phis`` grows with the square of the count.
FAULT_STEPS = 12

#: Scenarios in the format of ``tipf_kks_slab_programs.SCENARIOS``.
SCENARIOS: dict[str, tuple] = {
    # Three phases, Neumann everywhere; at R = 3 the slabs own 8, 8 and 7 planes.
    "cubic_case5_2d": ((23, 13), "CASE_5", 3.0, {}, {}, "f64"),
    # A solid-liquid square whose x edges sit on the R = 3 cuts.
    "cubic_square_2d": ((31, 11), "CASE_7", 1.0, {}, {}, "f64"),
    # phis periodic along the cut axis (the pair fields wrap with it), c Neumann.
    "cubic_periodic_phis_2d": (
        (22, 12),
        "CASE_2",
        1.0,
        {"x": "periodic", "y": "neumann"},
        {"x": "neumann", "y": "periodic"},
        "f64",
    ),
    # phis Neumann along the cut axis, c periodic: the pair fields must not wrap with c.
    "cubic_periodic_c_2d": (
        (22, 12),
        "CASE_2",
        1.0,
        {"x": "neumann", "y": "periodic"},
        {"x": "periodic", "y": "neumann"},
        "f64",
    ),
    # Four planes: slabs of width 2, 1, 1 at R = 3, and phis Dirichlet on x_max.
    "cubic_dirichlet_width1_2d": ((4, 12), "CASE_2", 1.0, {}, {}, "f64"),
    # phis Dirichlet on one face of each axis, across and along the cuts, meeting in a corner.
    "cubic_dirichlet_faces_2d": ((9, 12), "CASE_2", 1.0, {}, {}, "f64"),
    "cubic_case5_2d_f32": ((23, 13), "CASE_5", 3.0, {}, {}, "f32"),
}

#: Prescribed ``phis`` of the Dirichlet faces; the other faces follow ``SCENARIOS``.
PHIS_DIRICHLET: dict[str, dict[str, list[float]]] = {
    "cubic_dirichlet_width1_2d": {"x_max": [0.0, 1.0, 0.0]},
    "cubic_dirichlet_faces_2d": {"x_max": [0.2, 0.8, 0.0], "y_min": [0.2, 0.8, 0.0]},
}

#: Scenarios run in check mode, with NaN in every ghost plane no stage may read.
CHECKED = frozenset(
    {
        "cubic_square_2d",
        "cubic_periodic_c_2d",
        "cubic_dirichlet_width1_2d",
        "cubic_dirichlet_faces_2d",
    }
)


def precision_of(name: str) -> str:
    """The working precision of scenario ``name``."""
    return SCENARIOS[name][5]


def cubic_config(
    name: str,
    directory: str | Path,
    *,
    zeta: float | None = ZETA,
    angle_deg: float = ANGLE_DEG,
    shape: tuple[int, int] | None = None,
    phis_dirichlet: dict[str, list[float]] | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    """The raw config of scenario ``name``; ``zeta=None`` gives the isotropic one.

    ``shape`` and ``phis_dirichlet`` replace the grid and the prescribed faces of the scenario.
    """
    overrides.setdefault("check_halos", name in CHECKED)
    # Only for this call: other tests of the same process run every scenario of that table.
    scenario = (shape or SCENARIOS[name][0], *SCENARIOS[name][1:])
    with patch.dict(kks.SCENARIOS, {name: scenario}):
        raw = kks.scenario_config(name, directory, **overrides)
    prescribed = PHIS_DIRICHLET.get(name, {}) if phis_dirichlet is None else phis_dirichlet
    for face, value in prescribed.items():
        raw["bc"]["fields"]["phis"][face] = {"kind": "dirichlet", "value": list(value)}
    if zeta is not None:
        raw["physics"]["anisotropy"] = {"kind": "cubic", "zeta": zeta, "angle_deg": angle_deg}
        raw["allow_experimental"] = True
    return raw


def build(name: str, directory: Path, *, context: Any = None, **overrides: Any) -> Any:
    """The manager of scenario ``name``: x_slab with ``context``, serial without."""
    from tipf.Sim_managers.config.schema import SimConfig
    from tipf.Sim_managers.unified_manager import UnifiedSimManager

    overrides.setdefault("decomposition", "none" if context is None else "x_slab")
    raw = cubic_config(name, directory, **overrides)
    return UnifiedSimManager(SimConfig.model_validate(raw), context=context)


def quantities(views: kks.Views) -> dict[str, np.ndarray]:
    """Every stage output of the step, the pair fields of a cubic model included."""
    stored = views.model.storage_fields()
    pair = {name: views.get(stored[name]) for name in PAIR_FIELDS if name in stored}
    return {**views.quantities(), **pair}


def pair_ghosts(manager: Any) -> dict[str, dict[int, np.ndarray]]:
    """The received ghost planes of the pair fields, by the global x plane they copy."""
    grid = manager._grid
    periodic = manager._boundary_plan.face_codes("phis")[0] == "periodic"
    n = grid.global_size[0]
    lo, hi = grid.owned_storage
    planes = {}
    if grid.owned_start > 0 or periodic:
        planes[lo - 1] = (grid.owned_start - 1) % n
    if grid.owned_stop < n or periodic:
        planes[hi] = grid.owned_stop % n
    stored = manager._legacy_model.storage_fields()
    values = {name: kks.full_array(stored[name]) for name in PAIR_FIELDS}
    return {
        name: {plane: array[storage].copy() for storage, plane in planes.items()}
        for name, array in values.items()
    }


def trajectory(manager: Any, steps: int, *, ghosts: bool = False) -> dict[str, Any]:
    """Every stage output after one step and after ``steps`` steps from the perturbed state."""
    views = kks.Views(manager)
    views.perturb()
    out: dict[str, Any] = {}
    manager._strategy.step(0)
    out["one_step"] = quantities(views)
    if ghosts:
        out["ghosts"] = pair_ghosts(manager)
    for step in range(1, steps):
        manager._strategy.step(step)
    out["steps"] = quantities(views)
    return out


def rank_compare(ctx: Any, names: list[str], root: str) -> dict[str, Any]:
    """Run every scenario as x_slab on this rank, plus the serial run on rank 0."""
    result: dict[str, Any] = {
        key: {} for key in ("slab", "serial", "start", "exchanges", "isotropic")
    }
    for name in names:
        directory = Path(root) / name
        manager = build(name, directory / "x_slab", context=ctx)
        if manager.cfg.parallel.check_halos:
            kks.poison_local_fields(manager)
        result["start"][name] = manager._grid.owned_start
        result["slab"][name] = trajectory(manager, kks.STEPS, ghosts=True)
        result["exchanges"][name] = manager._halo_exchange.refreshes
        if ctx.rank == 0:
            result["serial"][name] = trajectory(build(name, directory / "serial"), kks.STEPS)
            isotropic = build(name, directory / "isotropic", zeta=None)
            result["isotropic"][name] = trajectory(isotropic, kks.STEPS)
    return result


def rank_stale_field(ctx: Any, name: str, root: str, skipped: str) -> dict[str, Any]:
    """x_slab trajectory in which ``skipped`` is exchanged in the first step only."""
    manager = build(name, Path(root) / "fault", context=ctx, check_halos=False)
    strategy = manager._strategy
    strategy._halo_exchange = kks.SkipExchanges(strategy._halo_exchange, (skipped,))
    result = {"slab": trajectory(manager, FAULT_STEPS)}
    if ctx.rank == 0:
        result["serial"] = trajectory(build(name, Path(root) / "serial"), FAULT_STEPS)
    return result


def rank_run(ctx: Any, name: str, root: str) -> dict[str, Any]:
    """A two-step run through the distributed entry point; rank 0 also runs it serially."""
    from tipf.parallel.launch import run_x_slab
    from tipf.Sim_managers.config.schema import SimConfig

    raw = cubic_config(name, Path(root) / "x_slab", n_steps=2)
    manager = run_x_slab(SimConfig.model_validate(raw), context=ctx)
    if ctx.rank == 0:
        build(name, Path(root) / "serial", n_steps=2).run()
    return {"storage": list(manager._grid.d_size), "steps": manager._step_boundary.checks}


__all__ = [
    "ANGLE_DEG",
    "CHECKED",
    "FAULT_STEPS",
    "PAIR_FIELDS",
    "PHIS_DIRICHLET",
    "SCENARIOS",
    "ZETA",
    "build",
    "cubic_config",
    "pair_ghosts",
    "precision_of",
    "quantities",
    "rank_compare",
    "rank_run",
    "rank_stale_field",
    "trajectory",
]
