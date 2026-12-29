"""Distributed entry point: one process per rank, ``python -m tipf.parallel <config.yaml>``.

The launcher (``srun``, ``mpiexec``, ``torchrun``, or ``python -m tidist.loopback`` for a CPU
check) starts one process per rank and sets the rank variables tidist reads. Each process
then, in this order:

1. binds its GPU (:func:`tidist.device.bind_from_environment`) and points Taichi's offline
   cache at a per-rank directory (:func:`tidist.cache.set_rank_cache_path`), both before
   anything can create a CUDA context;
2. initialises Taichi from ``TI_BACKEND`` (:func:`tipf.backend.init_taichi_from_env`), without
   the fallback to the CPU: step 4 would not notice CPU ranks that were started for CUDA;
3. creates the distributed context (:func:`tidist.init`);
4. checks the device binding (:func:`tidist.device.verify_rank_devices`, collective): on
   CUDA every rank reads the UUID of its ordinal 0, the ranks gather them, and two ranks on
   one GPU raise on every rank; on a CPU backend nothing is checked. The result, the rank's
   GPU and the run's rank-to-GPU map, goes into the rank record (``device``);
5. runs ``UnifiedSimManager(config, context=ctx, device=record)``. An exception from step 4
   or from the manager on one rank of several is the abort backstop's case: the rank writes
   its traceback to stderr and ends the whole job through ``transport.abort()``, instead of
   leaving its peers blocked in the next exchange until the transport timeout. Collective
   failures (admission, setup, the per-step status, the binding check) raise on every rank
   alike and take the same path. The one exception is a failed handoff export
   (``HandoffExportError``): rank 0 runs it after the last collective, when the other ranks
   have finished, so there is nobody to abort; that rank exits with the error.

The config must set ``parallel.decomposition: x_slab`` and ``allow_experimental: true``.
Rank count, device binding and rendezvous come from the launcher, not from the config.
Under ``python -m tidist.loopback`` keep ``parallel.transport: auto``, which picks the
launcher's loopback connection; ``host`` needs a real rendezvous (``MASTER_ADDR`` and
``MASTER_PORT`` for gloo, or an MPI launcher).
"""

from __future__ import annotations

import argparse
import traceback
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from nw_capabilities.rank_output import (
    rank_log_handler,
    rank_output_requested,
    write_rank_failure,
)


def run_x_slab(config: Any, *, context: Any | None = None) -> Any:
    """Run one rank of an x-slab simulation and return its manager.

    ``config`` is a validated ``SimConfig`` or a path to a YAML/JSON config. Without
    ``context`` this performs steps 1-4 of the module docstring first, and an exception from
    the binding check or the manager on a run of more than one rank aborts the job (step 5);
    this call does not return then. With a ``context`` (for example inside :func:`tidist.testing.run_ranks`,
    where Taichi is initialised already and the harness stops the peers of a failed rank)
    it runs the manager directly and lets exceptions propagate.

    Raises:
        ValueError: the config does not select ``parallel.decomposition: x_slab``.
    """
    from tipf.Sim_managers.config.loader import load_sim_config
    from tipf.Sim_managers.unified_manager import UnifiedSimManager

    cfg = load_sim_config(Path(config)) if isinstance(config, (str, Path)) else config
    if cfg.parallel.decomposition != "x_slab":
        raise ValueError(
            "tipf.parallel runs configs with parallel.decomposition: x_slab "
            f"(got {cfg.parallel.decomposition!r})."
        )
    if context is not None:
        manager = UnifiedSimManager(cfg, context=context)
        manager.run()
        return manager

    import tidist
    from tidist.cache import set_rank_cache_path
    from tidist.device import bind_from_environment, verify_rank_devices
    from tipf.backend import init_taichi_from_env, with_working_precision
    from tipf.parallel.export import HandoffExportError

    binding = bind_from_environment()
    set_rank_cache_path()
    _, ti_type = init_taichi_from_env(requested=cfg.optimization.ti_type, enable_fallback=False)
    cfg = with_working_precision(cfg, ti_type)
    context = tidist.init(transport=cfg.parallel.transport)
    try:
        device = verify_rank_devices(context.transport, binding, rank_device_identity())
        manager = UnifiedSimManager(cfg, context=context, device=device)
        manager.run()
    except (SystemExit, HandoffExportError):
        raise
    except BaseException as exc:
        if context.size > 1:
            _abort_job(context, exc)
        raise
    return manager


def rank_device_identity() -> dict[str, Any] | None:
    """This process's CUDA ordinal 0 (:func:`tidist.device.cuda_device_identity`) when
    Taichi runs on CUDA, else ``None``: a CPU run has no device to check."""
    from tidist.device import cuda_device_identity
    from tipf.backend import active_arch_name

    if active_arch_name() != "cuda":
        return None
    return cuda_device_identity()


def _abort_job(context: Any, exc: BaseException) -> None:
    """Write ``exc`` with its traceback to stderr, then end the whole job (does not return).

    The handler runs while ``exc`` is being handled, not in a ``finally`` or an excepthook:
    a ``finally`` runs before ``sys.excepthook`` would, and launchers that run the program
    inside their own frame (``tidist.loopback``) never reach the excepthook at all.
    """
    try:
        write_rank_failure(
            f"tipf.parallel: exception on rank {context.rank} of {context.size}; "
            "aborting the job\n" + "".join(traceback.format_exception(exc)),
            context.rank,
        )
    finally:
        context.transport.abort(1)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tipf.parallel",
        description="Run one rank of an x-slab tipf simulation (start one process per rank).",
    )
    parser.add_argument("config", type=Path, help="tipf config with parallel.decomposition: x_slab")
    args = parser.parse_args(argv)
    _log_to_stderr()
    run_x_slab(args.config)
    return 0


def _log_to_stderr() -> None:
    """Send tipf's INFO records (the per-dump KKS diagnostics) to stderr, the job's log."""
    import logging

    from tidist import rank_from_environment

    logger = logging.getLogger("tipf")
    if not logger.handlers:
        rank = rank_from_environment().rank if rank_output_requested() else 0
        handler = rank_log_handler(rank)
        handler.setFormatter(logging.Formatter("%(asctime)s %(name)s: %(message)s"))
        logger.addHandler(handler)
    if logger.level == logging.NOTSET or logger.level > logging.INFO:
        logger.setLevel(logging.INFO)


__all__ = ["main", "rank_device_identity", "run_x_slab"]
