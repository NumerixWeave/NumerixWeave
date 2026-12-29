"""Distributed entry point: one process per rank, ``python -m tifft.parallel <config.yaml>``.

The launcher (``torchrun``, ``srun``, ``mpiexec``, or ``python -m tidist.loopback`` for a run
without a GPU) starts one process per rank and sets the rank variables tidist reads. Each
process then, in this order:

1. loads the config and refuses, before Taichi starts, what cannot run: an invalid config, no
   ``parallel.decomposition: x_slab``, fewer than two ranks, a ``TI_BACKEND`` other than ``cpu``
   or ``cuda``, an NCCL transport without ``TI_BACKEND=cuda``, a rank without a GPU of its own;
2. on CUDA binds its GPU (:func:`tidist.device.bind_from_environment`), and points Taichi's
   offline cache at a per-rank directory (:func:`tidist.cache.set_rank_cache_path`), both
   before anything can create a CUDA context;
3. initialises Taichi on the ``TI_BACKEND`` arch with ``default_fp=f64``;
4. creates the distributed context of ``parallel.transport`` (:func:`tidist.init`). The NCCL
   transports check here, on all ranks together, that each rank has a GPU of its own and that
   the engine has what they need;
5. checks collectively that no two ranks hold the same GPU
   (:func:`tidist.device.verify_rank_devices`; nothing is checked on a CPU run);
6. runs ``UnifiedSimManager(config, context=ctx, device=record)`` and closes the context. An
   exception from step 5 or 6 is written to stderr with its traceback and ends the whole job
   through ``transport.abort()``, instead of leaving the peers blocked in their next exchange
   until the transport timeout. Failures the ranks agree on (a refused run, a step that did not
   converge) raise on every rank and take the same path.

Exit status of a rank: 0 after a complete run, 2 for a refusal of steps 1 to 4, 1 for any other
failure. ``torchrun`` and ``tidist.loopback`` report every failure as 1. A rank that fails
before step 5 has no transport to abort its peers with. ``torchrun`` and ``mpiexec`` stop them;
``srun`` does so only with ``--kill-on-bad-exit=1``.

Rank count, device binding and rendezvous come from the launcher, not from the config. Relative
paths in the config are relative to the working directory, and every rank must see the output
directory. The run writes shards; ``python -m tifft.parallel.export <output.directory>`` turns
them into the files of a serial run.

Under Open MPI start the ranks with ``--bind-to none``: with ``--oversubscribe`` Open MPI may bind
every rank to one core, where a rank that waits for its GPU holds up the others.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import traceback
from collections.abc import Sequence
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

BACKENDS = ("cpu", "cuda")
"""``TI_BACKEND`` values a decomposed run accepts."""

REFUSED = 2
"""Exit status of a run refused before it started."""

_USAGE = """\
start one process per rank, from the directory the config's relative paths refer to:

  without a GPU       python -m tidist.loopback -n 2 tifft.parallel config.yaml
  one node, 2 GPUs    TI_BACKEND=cuda torchrun --standalone --nproc-per-node=2 \\
                        -m tifft.parallel config.yaml
  Slurm, 2 GPUs       MASTER_ADDR=127.0.0.1 MASTER_PORT=29512 TI_BACKEND=cuda \\
                        srun --nodes=1 --ntasks=2 --gpus-per-node=2 --kill-on-bad-exit=1 \\
                        python -m tifft.parallel config.yaml
  nccl_native, 2 GPUs TI_BACKEND=cuda mpiexec --bind-to none -n 2 \\
                        python -m mpi4py -m tifft.parallel config.yaml

The config needs allow_experimental: true and parallel.decomposition: x_slab. With
parallel.transport auto or host the blocks of the transform go through host memory. On GPUs set
transport: nccl (torchrun or srun) or nccl_native (mpiexec), which keep them on the GPUs.
Afterwards: python -m tifft.parallel.export <output.directory>
"""


class LaunchRefused(ValueError):
    """The run was refused before it started; the message says what to change."""


def run_x_slab(config: Any, *, context: Any | None = None) -> Any:
    """Run one rank of an x-slab simulation and return its manager.

    ``config`` is a validated ``SimConfig`` or a path to a YAML config. Without ``context``
    this performs all steps of the module docstring, and an exception after the context exists
    aborts the job; this call does not return then. With a ``context`` (for example inside
    :func:`tidist.testing.run_ranks`, where Taichi is initialised already and the harness stops
    the peers of a failed rank) it runs the manager directly, on any number of ranks, and lets
    exceptions propagate.

    Raises:
        LaunchRefused: the run cannot start as configured or launched.
    """
    from tifft.Sim_managers.unified_manager import UnifiedSimManager

    cfg = _load(config)
    if context is not None:
        manager = UnifiedSimManager(config=cfg, context=context)
        manager.run()
        return manager

    import tidist
    from tidist.cache import set_rank_cache_path
    from tidist.device import DeviceBindingError, bind_from_environment, verify_rank_devices
    from tidist.transport import TransportUnavailable
    from tifft.parallel.admission import DEVICE_TRANSPORTS

    size = _rank_environment().size
    if size < 2:
        raise LaunchRefused(
            "started as one process, but a decomposed run needs at least two ranks. Start one "
            "process per rank with torchrun, srun, mpiexec or python -m tidist.loopback "
            "(examples: python -m tifft.parallel --help), or run the config without the "
            "parallel block for one device."
        )
    backend = _backend_from_env()
    if cfg.parallel.transport in DEVICE_TRANSPORTS and backend != "cuda":
        raise LaunchRefused(
            f"parallel.transport={cfg.parallel.transport!r} moves blocks between GPUs, but "
            f"TI_BACKEND is {backend!r}. Set TI_BACKEND=cuda, or use transport 'auto'."
        )
    binding = None
    if backend == "cuda":
        try:
            binding = bind_from_environment()
        except DeviceBindingError as exc:
            raise LaunchRefused(f"{exc}. Start one rank per GPU of the node.") from exc
    set_rank_cache_path()
    _init_taichi(backend)
    try:
        ctx = tidist.init(transport=cfg.parallel.transport)
    except (TransportUnavailable, DeviceBindingError) as exc:
        raise LaunchRefused(
            f"the transport of parallel.transport={cfg.parallel.transport!r} is not available: "
            f"{exc}"
        ) from exc
    try:
        device = verify_rank_devices(ctx.transport, binding, rank_device_identity())
        if ctx.rank == 0:
            logger.info(
                "%d ranks over %s, (host, GPU) by rank: %s",
                ctx.size,
                ctx.transport_name,
                device["ranks"],
            )
        manager = UnifiedSimManager(config=cfg, context=ctx, device=device)
        manager.run()
    except SystemExit:
        raise
    except BaseException as exc:
        if ctx.size > 1:
            _abort_job(ctx, exc)
        raise
    ctx.close()
    return manager


def rank_device_identity() -> dict[str, Any] | None:
    """This process's CUDA ordinal 0 (:func:`tidist.device.cuda_device_identity`) when Taichi
    runs on CUDA, else ``None``: a CPU run has no device to check."""
    from tidist.device import cuda_device_identity
    from tifft.Utils.backend_guard import active_arch_name

    return cuda_device_identity() if active_arch_name() == "cuda" else None


def _load(config: Any) -> Any:
    """The validated config, with the decomposition this module runs."""
    from tifft.parallel.admission import DECOMPOSITION
    from tifft.Sim_managers.config.loader import ConfigError, ConfigLoader

    if isinstance(config, (str, Path)):
        try:
            config = ConfigLoader.load(config)
        except (ConfigError, OSError, ValueError) as exc:
            raise LaunchRefused(str(exc)) from exc
    if config.parallel.decomposition != DECOMPOSITION:
        raise LaunchRefused(
            "the config has no decomposition to run "
            f"(parallel.decomposition={config.parallel.decomposition!r}). Set "
            f"allow_experimental: true and parallel: {{decomposition: {DECOMPOSITION}}}, or run "
            "it on one device without this command."
        )
    return config


def _rank_environment() -> Any:
    from tidist import rank_from_environment

    try:
        return rank_from_environment()
    except ValueError as exc:
        raise LaunchRefused(f"the launcher's rank variables are not usable: {exc}") from exc


def _backend_from_env() -> str:
    backend = os.environ.get("TI_BACKEND", "cpu").strip().lower()
    if backend not in BACKENDS:
        raise LaunchRefused(
            f"TI_BACKEND={backend!r}: a decomposed run needs one of {', '.join(BACKENDS)}"
        )
    return backend


def _init_taichi(backend: str) -> None:
    """``ti.init`` in f64. A node whose CUDA fails to start raises instead of using the CPU."""
    import taichi as ti

    arch = {"cpu": ti.cpu, "cuda": ti.cuda}[backend]
    ti.init(arch=arch, default_fp=ti.f64, enable_fallback=backend != "cuda")
    ti.set_logging_level("error")


def _abort_job(context: Any, exc: BaseException) -> None:
    """Write ``exc`` with its traceback to stderr, then end the whole job (does not return).

    The handler runs while ``exc`` is being handled, not in a ``finally`` or an excepthook:
    a ``finally`` runs before ``sys.excepthook`` would, and launchers that run the program
    inside their own frame (``tidist.loopback``) never reach the excepthook at all.
    """
    try:
        sys.stderr.write(
            f"tifft.parallel: exception on rank {context.rank} of {context.size}; "
            "aborting the job\n"
        )
        traceback.print_exception(type(exc), exc, exc.__traceback__, file=sys.stderr)
        sys.stderr.flush()
    finally:
        context.transport.abort(1)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tifft.parallel",
        description="Run one rank of a decomposed tifft simulation (experimental).",
        epilog=_USAGE,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "config", type=Path, help="tifft config with parallel.decomposition: x_slab"
    )
    args = parser.parse_args(argv)
    who = "tifft.parallel"
    try:
        env = _rank_environment()
        if env.size > 1:
            who += f": rank {env.rank} of {env.size}"
        _log_to_stderr(logging.INFO if env.rank == 0 else logging.WARNING)
        run_x_slab(args.config)
    except LaunchRefused as exc:
        sys.stderr.write(f"{who}: refused: {exc}\n")
        sys.stderr.flush()
        return REFUSED
    return 0


def _log_to_stderr(level: int) -> None:
    """Send tifft's records from ``level`` up to stderr, the job's log. Rank 0 logs the progress
    of the run (INFO), the other ranks only warnings."""
    package = logging.getLogger("tifft")
    if not package.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(name)s: %(message)s"))
        package.addHandler(handler)
    if package.level == logging.NOTSET or package.level > level:
        package.setLevel(level)


__all__ = ["LaunchRefused", "main", "rank_device_identity", "run_x_slab"]
