"""Checkpoints of a TiPF run and the restart from one, serial and on x slabs.

The files are :mod:`tidist.checkpoint`'s, one shard per rank; a serial run is the one-rank
case. A checkpoint of step ``n`` holds the state after ``n`` completed steps: the fields of the
model's ``restart_fields()`` and of the strategy's, owned planes only. Ghost planes, the IMEX
state and the Dirichlet lifting cache are rebuilt from them.

The identity holds a digest per configuration block, the partition and the step limits. A block
is digested without its default values, so an optional key that a later version adds leaves the
identity of existing checkpoints unchanged while it is not set.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from tidist import pack, serial_context
from tidist.checkpoint import (
    CheckpointArray,
    CheckpointError,
    CheckpointReader,
    ShardedCheckpoint,
    settings_digest,
)
from tipf.parallel.staging import OwnedFieldExtractor, chunk_bytes_from_environment

#: Configuration blocks that decide the state; of ``time`` everything but ``n_steps``.
_STATE_BLOCKS = ("grid", "bc", "materials", "time", "physics", "solver", "optimization")


@dataclass(frozen=True)
class _WholeGrid:
    """A serial grid as the one slab of a one-rank partition."""

    global_size: tuple[int, ...]
    size: int = 1

    @property
    def d_size(self) -> tuple[int, ...]:
        return self.global_size

    @property
    def owned_count(self) -> int:
        return self.global_size[0]

    @property
    def owned_storage(self) -> tuple[int, int]:
        return self.owned_range(0)

    @property
    def partition(self) -> _WholeGrid:
        return self

    def owned_range(self, rank: int) -> tuple[int, int]:
        del rank
        return (0, self.global_size[0])


def config_identity(cfg: Any) -> dict[str, str]:
    """``config.<block>`` digests of the values that decide the state of a run."""
    out = {"model": cfg.physics.model}
    for name in _STATE_BLOCKS:
        values = getattr(cfg, name).model_dump(
            mode="json", exclude_defaults=True, exclude={"n_steps"} if name == "time" else None
        )
        out[f"config.{name}"] = settings_digest(values)
    return out


class RunCheckpoint:
    """Writes the checkpoints of a run and loads the one it continues.

    Args:
        cfg: the validated :class:`~tipf.Sim_managers.config.schema.SimConfig`.
        model: the model; it must have ``restart_fields()``.
        strategy: the built strategy.
        output_dir: the run's output folder.
        context: the :class:`tidist.DistributedContext` of an x-slab run, else ``None``.
        extractor: the output's extractor of an x-slab run, else ``None``.

    Raises:
        CheckpointError: the model does not say which fields a restart needs.
    """

    def __init__(
        self,
        cfg: Any,
        model: Any,
        strategy: Any,
        output_dir: Path,
        *,
        context: Any | None = None,
        extractor: OwnedFieldExtractor | None = None,
    ) -> None:
        declared = getattr(model, "restart_fields", None)
        if not callable(declared):
            raise CheckpointError(
                f"physics.model={cfg.physics.model!r} has no restart_fields(), so it can neither "
                "write nor load a checkpoint; remove the restart block."
            )
        self._cfg = cfg
        self._context = context if context is not None else serial_context()
        if extractor is None:
            grid = _WholeGrid(tuple(int(n) for n in model.phis.shape))
            extractor = OwnedFieldExtractor(grid, chunk_bytes_from_environment())
        self._extractor = extractor
        self._fields: dict[str, Any] = {**declared(), **strategy.restart_fields()}
        self._identity = {
            "application": "tipf",
            **config_identity(cfg),
            "partition": self._partition(),
            "dt": float(model.dt[None]),
            "dt_c": float(model.dt_c) if hasattr(model, "dt_c") else None,
        }
        self._target = self._store(cfg.restart.checkpoint_directory or output_dir / "checkpoints")
        self._reader: CheckpointReader | None = None

    def _partition(self) -> dict[str, Any]:
        grid = self._extractor.grid
        return {
            "axis": 0,
            "global_shape": [int(n) for n in grid.global_size],
            "owned_ranges": [
                [int(n) for n in grid.partition.owned_range(r)] for r in range(grid.size)
            ],
        }

    def _store(self, directory: Path) -> ShardedCheckpoint:
        return ShardedCheckpoint(
            self._context,
            directory,
            identity=self._identity,
            chunk_bytes=self._extractor.chunk_bytes,
        )

    def _arrays(self) -> list[CheckpointArray]:
        return [
            CheckpointArray(
                name,
                self._extractor.owned_shape(field),
                pack.field_dtype(field),
                partial(self._chunks, name, field),
            )
            for name, field in self._fields.items()
        ]

    def _chunks(self, name: str, field: Any) -> Iterator[np.ndarray]:
        for _, block in self._extractor.x_chunks(field, purpose="checkpoint", name=name):
            if name == "phis" and not np.isfinite(block).all():
                raise CheckpointError(
                    "phis is not finite, so no checkpoint is written; the earlier ones stay."
                )
            yield block

    def open(self) -> int:
        """Validate ``restart.restart_from`` on every rank (collective); no field changes.

        Returns:
            The number of completed steps, which is the index of the next one.

        Raises:
            CheckpointError: the checkpoint is missing, damaged or of another run, or no step
                is left to run.
        """
        restart = self._cfg.restart
        reader = self._store(restart.restart_from).open(self._arrays(), restart.restart_step)
        n_steps = self._cfg.time.n_steps
        if reader.step >= n_steps:
            raise CheckpointError(
                f"the checkpoint in {restart.restart_from} has {reader.step} completed steps and "
                f"time.n_steps is {n_steps}: no step is left to run."
            )
        self._reader = reader
        return reader.step

    def load(self) -> None:
        """Load the checkpoint :meth:`open` validated into the owned planes (collective)."""
        reader = self._reader
        assert reader is not None, "open() comes first"
        status = self._context.status.step_status()
        try:
            for name, field in self._fields.items():
                begin = self._extractor.x_offset(field)
                for first, block in reader.rows(name):
                    rows = block.reshape(-1)
                    pack.scatter_planes(field, 0, begin + first, len(block), rows, 0)
        except Exception as exc:
            status.fail(exc)
        status.check()

    def retire_others(self) -> None:
        """Set the checkpoints that this run does not continue aside, so that the next restart does
        not take one as the latest (collective).

        A new run does so with all in the folder it writes to, a restarted one with those after
        the loaded step, and only when it writes to the folder it was loaded from: another folder
        may be of another run. A run that writes no checkpoints leaves all as they are.
        """
        restart, folder = self._cfg.restart, self._target.directory
        if restart.checkpoint_frequency == 0:
            return
        if self._reader is None:
            self._target.retire_later(0)
        elif folder.exists() and folder.samefile(restart.restart_from):
            self._target.retire_later(self._reader.step)

    def after_step(self, completed: int, result: Any) -> None:
        """Write the checkpoint of ``completed`` steps when one is due (collective)."""
        frequency = self._cfg.restart.checkpoint_frequency
        if frequency > 0 and completed % frequency == 0:
            self._target.save(
                completed,
                self._arrays(),
                {"time": float(result.t), "dt": float(result.dt)},
                keep_last=self._cfg.restart.keep_last,
            )


__all__ = ["CheckpointError", "RunCheckpoint", "config_identity"]
