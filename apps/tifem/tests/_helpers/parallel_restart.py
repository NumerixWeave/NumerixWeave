"""Decks and rank programs of the restart tests on several ranks.

A run and its continuation are two launches, so the second one has nothing but the files of the
first, and the compiled kernels of :func:`launch`. Every run goes through
``UnifiedSimManager.run()``. The meshes are the distorted L of six bricks of
``parallel_family.distorted_mesh``, which three ranks cut along a common edge, and the box of
``parallel_coupled``.
"""

from __future__ import annotations

import json
import os
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np

from tidist.testing import run_ranks

PULL_SPEED = 3.0
"""Speed [m/s] of the far face at the end of its ramp, unless a deck says otherwise."""


def launch(cache: Path, ranks: int, program, *args: Any, wait: float = 900) -> list[Any]:
    """``program(ctx, *args)`` on ``ranks`` new CPU processes.

    Compiling takes most of the time of a run, and every process would do it again: ``cache`` keeps
    the compiled kernels from one launch to the next, in a folder per rank, because processes that
    run at the same time must not share one. ``wait`` limits each wait for another rank, in seconds.
    """
    return run_ranks(
        ranks, _on_cpu, str(cache), program, *args,
        timeout=1800, transport_timeout=wait, init_taichi=False,
    )  # fmt: skip


def _on_cpu(ctx, cache, program, *args):
    import taichi as ti

    # Bits are compared, and a sum on a GPU has no fixed order. Taichi lets TI_ARCH override arch.
    os.environ.pop("TI_ARCH", None)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    ti.init(
        arch=ti.cpu,
        default_fp=ti.f64,
        fast_math=False,
        cpu_max_num_threads=1,
        cfg_optimization=False,
        offline_cache=True,
        offline_cache_file_path=os.path.join(cache, f"ranks{ctx.size}_rank{ctx.rank}"),
    )
    try:
        return program(ctx, *args)
    finally:
        ti.reset()  # writes the index of the cache; a rank process ends without exit handlers


def _common(raw: dict[str, Any], folder: Path, name: str, restart, frequency: int) -> None:
    """Output, diagnostics and checkpoints of the run ``name`` in ``folder``."""
    root = folder / name
    raw["output"] = {
        "directory": str(root / "out"),
        "format": "npz",
        "frequency": 1,
        "fields": ["displacement", "stress"],
    }
    raw["debug"] = {
        f"{kind}_csv": f"{kind}.csv" for kind in ("step_diagnostics", "solver_iteration")
    }
    raw["restart"] = {
        "checkpoint_directory": str(root / "checkpoints"),
        "checkpoint_frequency": frequency,
        "keep_last": 1000,
        **(restart or {}),
    }
    raw["parallel"] = {**raw.get("parallel", {}), "check_ghosts": 1, "refresh_every": 0}
    raw["allow_experimental"] = True


def explicit_deck(
    folder: Path,
    name: str,
    *,
    damage: bool,
    steps: int,
    ramp: tuple[float, float],
    speed: float = PULL_SPEED,
    bar: bool = False,
    restart: dict[str, Any] | None = None,
    frequency: int = 1,
) -> dict[str, Any]:
    """The L of HEX8 elements, or the tapered ``bar`` of ``stable_courant_ranks``, held at
    ``x = 0``. The velocity of the far face along x follows a cosine ramp from 0 to ``speed`` over
    the times ``ramp``.

    With ``damage`` the card is viscoplastic and yields, with forward-Euler spall damage of a
    viscosity so small that the damage reaction splits sweeps.
    """
    from _helpers.parallel_family import LARGE, distorted_mesh, family_config, write_mesh
    from _helpers.stable_courant_ranks import bar as tapered_bar

    raw = family_config(folder, "hex8", LARGE, damage, True)[0]
    raw = raw.model_dump(mode="json", exclude_unset=True)
    path = folder / "hex8.inp"
    raw["mesh"]["file"] = str(path)
    if bar:
        points, conn = tapered_bar()
        loaded, held = 5, np.flatnonzero(points[:, 0] == 0.0)
        far = np.flatnonzero(points[:, 0] == points[:, 0].max())
    else:
        points, conn, loaded, held = distorted_mesh("hex8")
        far = np.flatnonzero(np.isclose(points[:, 0], 3.0 * (1.0 + 0.4 * points[:, 1])))
    if not path.exists():
        write_mesh(path, "hex8", points, conn, loaded, held, pulled=far)
    value = {"type": "cosine_ramp", "start": 0.0, "end": speed}
    value.update(t_start=ramp[0], t_end=ramp[1])
    raw["boundary_conditions"]["dirichlet"].append(
        {"field": "velocity", "region": "pulled", "components": ["x"], "value": value}
    )
    if damage:
        raw["physics"]["damage"]["pf_viscosity"] = 0.002
        raw["materials"][0]["Plastic"]["sigma0"] = 1.0e4
    raw["solver"]["time"]["n_steps"] = steps
    _common(raw, folder, name, restart, frequency)
    return raw


def coupled_deck(
    folder: Path, name: str, *, steps: int, restart=None, frequency: int = 1
) -> dict[str, Any]:
    """The box of ``parallel_coupled`` that is torn apart: Johnson-Cook with a scattered yield
    stress, an equation of state and both damage fields."""
    from _helpers.parallel_coupled import raw_config, write_mesh

    if not (folder / "fast_box.inp").exists():
        write_mesh(folder, "fast_box")
    raw = raw_config(folder, "fast_box", True)
    raw["solver"]["time"]["n_steps"] = steps
    _common(raw, folder, name, restart, frequency)
    return raw


def implicit_deck(
    folder: Path,
    name: str,
    family: str,
    *,
    steps: int,
    output_format: str = "npz",
    restart=None,
    frequency: int = 1,
    **options,
) -> dict[str, Any]:
    """The deck of ``parallel_implicit`` in ``steps`` steps, with cut-back."""
    from _helpers.parallel_implicit import implicit_config

    span = 0.08 if options.get("analysis") == "implicit_dynamic" else 1.0
    time = {"total": span, "dt": span / steps, "n_steps": steps}
    config = implicit_config(folder, family, time=time, decomposition="centroid_slab", **options)
    raw = config.model_dump(mode="json", exclude_unset=True)
    _common(raw, folder, name, restart, frequency)
    raw["output"]["format"] = output_format
    return raw


def fracture_deck(
    folder: Path, name: str, *, restart=None, frequency: int = 1, **options
) -> dict[str, Any]:
    """The quasi-static fracture deck of ``parallel_fracture``."""
    from _helpers.parallel_fracture import fracture_config

    config = fracture_config(folder, decomposition="centroid_slab", **options)
    raw = config.model_dump(mode="json", exclude_unset=True)
    _common(raw, folder, name, restart, frequency)
    raw["output"]["fields"] += ["phi", "history"]
    return raw


def manager_of(ctx, raw):
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    config = SimConfig(**raw)
    # On its own, one rank is a decomposed run of one piece, or a serial run.
    return UnifiedSimManager(config=config, context=ctx if "parallel" in raw else None)


def simulate(ctx, raw, *, fail_second: bool = False):
    """Run ``raw``; the accepted steps of this rank and the largest ghost difference in ulp.

    A step is its number, end time, dt, iterations, cuts and the sweeps of its damage updates.
    With ``fail_second`` the first attempt at step 2 fails on rank 1 alone, so that the run goes on
    with a cut step.
    """
    from unittest.mock import patch

    from _helpers.parallel_coupled import BOXES, start_box
    from _helpers.parallel_implicit import _fail_first_step

    manager = manager_of(ctx, raw)
    strategy = manager.strategy
    if raw["materials"][0]["type"] == "JohnsonCook":
        start_box(manager, strategy._get_sim(), BOXES["fast_box"][0])
    steps, sweeps = [], []
    count = getattr(strategy, "_damage_substeps", None)
    if count is not None:

        def counted(field_tag):
            sweeps.append(count(field_tag))
            return sweeps[-1]

        strategy._damage_substeps = counted
    advance = strategy._advance_execution_step

    def observe(index):
        sweeps.clear()
        result = advance(index)
        cuts = (result.metadata or {}).get("cutback", {}).get("cuts", 0)
        steps.append((result.step, result.time, result.dt, result.iterations, cuts, tuple(sweeps)))
        return result

    failing = _fail_first_step(manager, ctx.rank, attempt=2) if fail_second else nullcontext()
    with failing, patch.object(strategy, "_advance_execution_step", side_effect=observe):
        manager.run()
    return steps, manager.parallel_run.max_ghost_ulp


def simulate_with_a_cut(ctx, raw):
    """:func:`simulate` with ``fail_second``."""
    return simulate(ctx, raw, fail_second=True)


def outcome(run) -> tuple[str, str]:
    """The type and text of what ``run()`` raises, or ``("none", "")``."""
    try:
        run()
    except Exception as error:
        return type(error).__name__, str(error)
    return "none", ""


def files(folder: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(folder)): p.read_bytes()
        for p in sorted(Path(folder).rglob("*"))
        if p.is_file()
    }


def attempt(ctx, raw):
    """The :func:`outcome` of a run on this rank."""
    return outcome(lambda: manager_of(ctx, raw).run())


def refused(ctx, raw, folder, lost_shard: bool = False):
    """The outcome of a run that must not continue, the names of the files in ``folder`` that are
    not as they were, and the largest displacement the run holds.

    With ``lost_shard`` rank 1 loses its shard after the ranks have accepted the checkpoint.
    """
    from tidist.checkpoint import ShardedCheckpoint

    before = files(folder)
    ctx.transport.barrier()
    managers = []
    open_checkpoint = ShardedCheckpoint.open

    def opened_and_lost(store, *args):
        reader = open_checkpoint(store, *args)
        if ctx.rank == 1:
            reader.path.unlink()
        return reader

    def run():
        managers.append(manager_of(ctx, raw))
        managers[0].run()

    if lost_shard:
        ShardedCheckpoint.open = opened_and_lost
    try:
        result = outcome(run)
    finally:
        ShardedCheckpoint.open = open_checkpoint
    ctx.transport.barrier()
    after = files(folder)
    changed = [n for n in sorted({*before, *after}) if before.get(n) != after.get(n)]
    moved = 0.0
    if managers:
        moved = float(np.abs(managers[0].strategy._get_sim().Displacement.to_numpy()).max())
    return result, changed, moved


def refused_each(ctx, runs):
    """:func:`refused` for each deck and folder of ``runs``, with a new manager each."""
    return [refused(ctx, raw, folder) for raw, folder in runs]


def checkpoint(folder: Path, step: int) -> dict[str, Any]:
    """The manifest of ``step`` without the names of its files: identity, controls and the digest
    of every array of every rank."""
    manifest = json.loads((folder / f"step_{step:08d}.json").read_text())
    return {
        "identity": manifest["identity"],
        "controls": manifest["controls"],
        "arrays": [shard["arrays"] for shard in manifest["shards"]],
    }


def array(folder: Path, step: int, name: str) -> list[np.ndarray]:
    """The array ``name`` of every rank in the checkpoint of ``step``."""
    manifest = json.loads((folder / f"step_{step:08d}.json").read_text())
    parts = []
    for shard in manifest["shards"]:
        with np.load(folder / shard["file"]) as data:
            parts.append(data[name])
    return parts
