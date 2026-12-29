"""Decks and rank programs of the TiFFT restart tests, and :func:`launch`, which starts the rank
programs of all slab tests.

A stopped run and its continuation are two launches, so the second one has nothing but the files of
the first, and the compiled kernels of :func:`launch`. Every run goes through
``UnifiedSimManager.run()``.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
import tifft_slab_run_programs as prog

from tidist.testing import run_ranks

STEPS, CUT = 4, 2
"""Steps of the uninterrupted run and steps before the stop. Every load path ends at step 3, so the
last step has no load increment."""

REFERENCE = {"preconditioner": "reference_green"}
LOOSE = {"mechanical": {"rtol": 1e-6}}
LOOSE_DAMAGE = {"mechanical": {"rtol": 1e-4}, "phi_solver": {"rtol": 1e-4},
                "stagger": {"stagger_phi_tol": 1e-2, "stagger_strain_tol": 1e-2}}  # fmt: skip
"""Tolerances of the cases. Equal bits need no converged solution, and on ranks the messages of the
Krylov iterations take most of the time that compiling does not."""

CASES: dict[str, tuple[tuple[int, int, int], dict[str, Any]]] = {
    # dims, changes of the config; three ranks own slabs of different sizes, except of three planes
    "reference": ((7, 6, 5), {"mechanical": REFERENCE}),
    "damage-jacobi": ((7, 6, 5), {"damage": "het"}),
    "damage-plain": ((7, 5, 4), {
        "damage": "het", "phi_solver": {"preconditioner": "none"},
        "mechanical": {"linear_solver": "minres"},
        "fft": {"mechanical_scheme": "rotated", "nyquist": "plane"}}),
    "damage-spectral": ((5, 4, 6), {
        "damage": "het", "phi_solver": {"preconditioner": "history_spectral"},
        "mechanical": {"linear_solver": "bicgstab"}, "fft": {"mechanical_scheme": "fd"}}),
    "slabs-without-damage": ((8, 5, 4), {
        "damage": "inclusion", "mechanical": {"linear_solver": "fgmres", **REFERENCE}}),
    "elastic-newton": ((5, 4, 6), {
        "mechanical": {**prog.NEWTON, "type": "implicit_stag", "nonlinear_mode": "newton",
                       "nk_eta_choice": "eisenstat_walker", "nk_line_search": False,
                       "newton_maxiter": 40}}),
    "j2": ((7, 6, 5), {"law": "j2"}),
    "j2-inclusion": ((8, 5, 4), {
        "law": "j2-inclusion", "mechanical": {"linear_solver": "fgmres"},
        "fft": {"mechanical_scheme": "rotated", "nyquist": "native"}}),
    "stvk": ((5, 4, 3), {"law": "stvk"}),
    "finite-j2": ((3, 3, 3), {"law": "finite-j2"}),
    "finite-j2-inclusion": ((7, 3, 3), {"law": "finite-j2-inclusion"}),
}  # fmt: skip
"""Together they cover every law, Krylov solver and preconditioner that runs on slabs."""

SEED = {
    "type": "pattern", "pattern": "penny", "family": "at2", "profile": "gaussian",
    "Gf": 0.1, "ft": 1.0, "E0": 1.0e4, "ell0": 0.5, "d0": 0.5,
    "center": [1.75, 1.0, 0.75], "normal": [1.0, 0.0, 0.0], "radius": 0.5,
}  # fmt: skip
"""The initial damage of the case ``seeded``, which runs serially only."""


def launch(cache: Path, ranks: int, program, *args: Any, wait: float = 900) -> list[Any]:
    """``program(ctx, *args)`` on ``ranks`` new CPU processes, or on one for a serial run (0).

    Compiling takes most of the time of a run, and every process would do it again: ``cache`` keeps
    the compiled kernels from one launch to the next, in a folder per rank, because processes that
    run at the same time must not share one. ``wait`` limits each wait for another rank, in seconds;
    that finds a hang, so the limit of the whole launch, which may run many decks, is high.
    """
    return run_ranks(
        max(ranks, 1), _on_cpu, str(cache), program, *args,
        timeout=7000, transport_timeout=wait, init_taichi=False,
    )  # fmt: skip


def launch_each(cache: Path, ranks: int, program, cases: list[tuple]) -> list[list[Any]]:
    """What :func:`launch` returns for each entry of ``cases``, the arguments of ``program``, from one
    start of the processes. Every case has a Taichi program of its own: the fields of a manager stay
    allocated until the program ends, and one program holds those of about ten."""
    by_rank = launch(cache, ranks, _in_turn, str(cache), program, cases)
    return [list(results) for results in zip(*by_rank, strict=True)]


def _in_turn(ctx, cache, program, cases):
    return [_on_cpu(ctx, cache, program, *args) for args in cases]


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
        cfg_optimization=False,  # a finite-strain J2 deck compiles five times as fast without it
        offline_cache=True,
        offline_cache_file_path=os.path.join(cache, f"ranks{ctx.size}_rank{ctx.rank}"),
    )
    try:
        return program(ctx, *args)
    finally:
        ti.reset()  # writes the index of the cache; a rank process ends without exit handlers


def deck(
    case: str, folder: Path, name: str, *, ranks: bool, steps: int, restart=None, **output: Any
) -> dict[str, Any]:
    """The deck of ``case`` with ``steps`` steps, both CSV files and the ``restart`` block.
    ``tight`` is ``damage-jacobi`` with the tolerances of the slab tests."""
    if case == "hill":
        raw = prog.hill_deck(folder, name, ranks=ranks)
        raw["solver"]["time"].update(total=0.25 * steps, n_steps=steps)
    else:
        dims, changes = CASES["damage-jacobi" if case in ("seeded", "tight") else case]
        if case != "tight":
            loose = LOOSE_DAMAGE if "damage" in changes else LOOSE
            changes = {**changes, **{k: {**v, **changes.get(k, {})} for k, v in loose.items()}}
        raw = prog.deck(folder, name, dims, ranks=ranks, steps=steps, **changes)
    if case == "seeded":
        raw["physics"]["damage"]["initial_damage"] = [dict(SEED)]
    raw["output"].update(output)
    raw["debug"] = {
        f"{kind}_csv": str(folder / f"{name}_{kind}.csv")
        for kind in ("solver_iteration", "step_diagnostics")
    }
    if restart is not None:
        raw["restart"] = restart
        raw["allow_experimental"] = True
    return raw


def simulate(ctx, raw):
    """The history of the run ``raw``; see ``simulate`` of the slab tests."""
    return prog.simulate(ctx, raw)[0]


def simulate_and_log(ctx, raw):
    """The history of the run ``raw`` and what its checkpoints log as a warning on this rank."""
    messages = []
    handler = logging.Handler(logging.WARNING)
    handler.emit = lambda record: messages.append(record.getMessage())
    logger = logging.getLogger("tifft.Sim_managers.restart")
    logger.addHandler(handler)
    try:
        return prog.simulate(ctx, raw)[0], messages
    finally:
        logger.removeHandler(handler)


def files(folder: Path) -> dict[str, bytes]:
    return {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def refused(ctx, raw, folder):
    """The outcome of a run that must not continue, whether every file in ``folder`` is as it was,
    and the largest strain the run holds."""
    before = files(Path(folder))
    ctx.transport.barrier()
    manager = prog.manager_of(ctx if "parallel" in raw else None, raw)
    outcome = prog._outcome(manager.run)
    ctx.transport.barrier()
    strain = manager._bridge.sim_data.strain.to_numpy()
    return outcome, files(Path(folder)) == before, float(np.abs(strain).max())


def refused_each(ctx, runs):
    """:func:`refused` for each deck and folder of ``runs``, with a new manager each."""
    return [refused(ctx, raw, folder) for raw, folder in runs]


def override_on_one_rank(ctx, raw):
    """The outcome of building the manager when only the last rank passes a callable."""
    from tifft.Sim_managers.config.loader import ConfigLoader
    from tifft.Sim_managers.unified_manager import UnifiedSimManager

    config, context = ConfigLoader.from_dict(raw), ctx if "parallel" in raw else None
    last = ctx.rank == ctx.size - 1
    callables = {"loading_fn": lambda step: np.zeros((3, 3))} if last else {}
    return prog._outcome(lambda: UnifiedSimManager(config, context=context, **callables))


def load_fails(ctx, raw, folder):
    """Rank 1 loses its shard between the validation and the loading; the outcome of this rank and
    the names of the files in ``folder`` that are not as they were."""
    before = files(Path(folder))
    ctx.transport.barrier()
    manager = prog.manager_of(ctx, raw)
    opened = manager._checkpoint.open

    def opened_and_lost():
        step = opened()
        if ctx.rank == 1:
            manager._checkpoint._reader.path.unlink()
        return step

    manager._checkpoint.open = opened_and_lost
    outcome = prog._outcome(manager.run)
    ctx.transport.barrier()
    after = files(Path(folder))
    names = sorted({*before, *after})
    return outcome, [name for name in names if before.get(name) != after.get(name)]
