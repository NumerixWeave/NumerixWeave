"""Checkpoints of a TiFFT run and the restart from one, serial and on x slabs.

The files are :mod:`tidist.checkpoint`'s, one shard per rank; a serial run is the one-rank case. A
checkpoint of step ``n`` holds the state after ``n`` accepted load steps, each rank its own planes:

- the strain, or at finite strain the deformation gradient, and the stress. A step without a load
  increment is accepted without a solve, so its output is the stress from before;
- the damage and its history field;
- the committed plastic history.

The other fields are written before they are read in a step, or are copies of these. The solvers
start every step anew: the Krylov solvers from zero, Newton from the committed strain, with fresh
tolerances. One number of theirs lives longer, the reference medium of ``reference_green``, which
is derived at the first solve of a run and then kept. It is in the ``controls``, together with the
time, one line per completed step for ``manifest.json``, and the ``route``: the device and the
transform of the run. A restart may take another route, which changes round-off only; it is logged.

The identity holds a digest per configuration block, one of the phase map and the partition. The
load of a step follows from its number and the ``loading`` block. A block is digested without its
default values, so an optional key that a later version adds leaves the identity of existing
checkpoints unchanged while it is not set. Which configurations are admitted is decided by
:mod:`tifft.Sim_managers.config.restart`.
"""

from __future__ import annotations

import hashlib
import logging
import math
from collections.abc import Iterator
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from tidist import pack, serial_context
from tidist.checkpoint import (
    DEFAULT_CHUNK_BYTES,
    CheckpointArray,
    CheckpointError,
    CheckpointReader,
    ShardedCheckpoint,
    settings_digest,
)
from tifft.Sim_managers.config.restart import checkpoint_folder

_LOG = logging.getLogger(__name__)


def run_identity(config: Any, phases: np.ndarray) -> dict[str, str]:
    """What makes two runs the same: digests of the values that decide the state.

    Args:
        phases: the phase map of the whole grid. It stands for the ``microstructure`` block, so a
            voxel file may move but not change.
    """

    def dump(block: Any, **options: Any) -> Any:
        return block.model_dump(mode="json", exclude_defaults=True, **options)

    blocks = {
        "grid": dump(config.grid),
        "physics": dump(config.physics),
        "materials": [dump(material) for material in config.materials],
        "loading": dump(config.loading),
        "solver": dump(config.solver, exclude={"time": {"n_steps", "total"}}),
    }
    phases = np.ascontiguousarray(phases, dtype=np.int32)
    return {
        "application": "tifft",
        **{f"config.{name}": settings_digest(values) for name, values in blocks.items()},
        "precision": config.optimization.ti_type,
        "phases": hashlib.sha256(memoryview(phases).cast("B")).hexdigest()[:16],
    }


def _state_fields(bridge: Any) -> dict[str, Any]:
    """The fields of a checkpoint by name, the same names on every rank."""
    sd = bridge.sim_data
    finite = sd.finite_strain
    fields = {"strain": sd.strain, "stress": bridge.piola_stress if finite else sd.stress}
    if sd.staggered:
        fields.update(damage=sd.damage, damage_history=sd.History)
    if sd.has_plastic_small_strain:
        fields.update(
            plastic_strain=sd.peeq_t,
            temperature=sd.temperature_t,
            committed_strain=sd.strain_t,
            committed_stress=sd.stress_t,
        )
    if sd.has_plastic_finite_strain:
        fields.update(plastic_strain=sd.ep_t, elastic_strain=sd.be_t)
    return fields


class RunCheckpoint:
    """Writes the checkpoints of a run and loads the one it continues.

    Args:
        config: the ``SimConfig``, with ``restart`` in use.
        bridge: the run's :class:`~tifft.Sim_managers.wiring.sim_data_bridge.SimDataBridge`.
        identity: :func:`run_identity` of the run.
        slab_run: the :class:`tifft.parallel.runtime.SlabRun` of an x-slab run, else ``None``.
        route: the names of the device and the transform of this run. Those of rank 0 are recorded,
            so the constructor is collective.
    """

    def __init__(
        self,
        config: Any,
        bridge: Any,
        identity: dict[str, str],
        slab_run: Any,
        *,
        route: dict[str, str],
    ) -> None:
        self._config = config
        self._bridge = bridge
        self._context = serial_context() if slab_run is None else slab_run.context
        self._route = self._context.transport.allgather_object(route)[0]
        self._fields = _state_fields(bridge)
        dims = [int(n) for n in config.grid.dims]
        ranges = (
            [[0, dims[0]]]
            if slab_run is None
            else [[int(n) for n in box[0]] for box in slab_run.slab.geometry.mixed_layout.boxes]
        )
        self._identity = {**identity, "partition": {"dims": dims, "x_ranges": ranges}}
        self._target = self._store(checkpoint_folder(config))
        self._reader: CheckpointReader | None = None

    def _store(self, directory: Path) -> ShardedCheckpoint:
        return ShardedCheckpoint(self._context, directory, identity=self._identity)

    def _arrays(self) -> list[CheckpointArray]:
        return [
            CheckpointArray(
                name,
                (*field.shape, *pack.component_shape(field)),
                pack.field_dtype(field),
                partial(self._chunks, name, field),
            )
            for name, field in self._fields.items()
        ]

    @staticmethod
    def _chunks(name: str, field: Any) -> Iterator[np.ndarray]:
        """The field in pieces of a few planes, or entries of a compact field."""
        dtype = pack.field_dtype(field)
        row = math.prod(field.shape[1:]) * math.prod(pack.component_shape(field))
        rows = field.shape[0]
        count = max(1, DEFAULT_CHUNK_BYTES // (row * dtype.itemsize))
        for begin in range(0, rows, count):
            taken = min(count, rows - begin)
            block = np.empty(taken * row, dtype=dtype)
            pack.gather_planes(field, 0, begin, taken, block, 0)
            if not np.isfinite(block).all():
                raise CheckpointError(
                    f"{name} is not finite, so no checkpoint is written; the earlier ones stay."
                )
            yield block

    @property
    def _reference(self) -> Any:
        """The preconditioner that keeps a reference medium, or ``None``."""
        preconditioner = getattr(self._bridge.sim_manager, "mechanical_preconditioner", None)
        return preconditioner if hasattr(preconditioner, "restore_reference") else None

    def open(self) -> int:
        """Validate ``restart.restart_from`` on every rank (collective); no field changes.

        Returns:
            The number of completed steps, which is the index of the next one.

        Raises:
            CheckpointError: the checkpoint is missing, damaged or of another run, or no step is
                left to run.
        """
        restart = self._config.restart
        reader = self._store(restart.restart_from).open(self._arrays(), restart.restart_step)
        n_steps = self._config.solver.time.n_steps
        if reader.step >= n_steps:
            raise CheckpointError(
                f"the checkpoint in {restart.restart_from} has {reader.step} completed steps and "
                f"solver.time.n_steps is {n_steps}: no step is left to run."
            )
        self._reader = reader
        return reader.step

    def load(self) -> list[dict[str, Any]]:
        """Load the checkpoint :meth:`open` validated and rebuild what follows from it (collective).

        Returns:
            The records of the completed steps, as :meth:`after_step` got them.
        """
        reader = self._reader
        assert reader is not None, "open() comes first"
        status = self._context.status.step_status()
        try:
            for name, field in self._fields.items():
                for first, block in reader.rows(name):
                    pack.scatter_planes(field, 0, first, len(block), block.reshape(-1), 0)
            self._bridge.restore_derived_state()
        except Exception as exc:
            status.fail(exc)
        status.check()
        lame = reader.controls["reference_lame"]
        if lame is not None and self._reference is not None:
            self._reference.restore_reference(*lame)
        self._log_another_route(reader.controls.get("route") or {})
        return list(reader.controls["steps"])

    def _log_another_route(self, written: dict[str, str]) -> None:
        changed = [
            f"{key} was {written.get(key)!r} and is {value!r}"
            for key, value in self._route.items()
            if written.get(key) != value
        ]
        if changed and self._context.rank == 0:
            _LOG.warning(
                "the checkpoint in %s was written on another device or transform (%s); the results "
                "differ from those of an uninterrupted run by round-off",
                self._config.restart.restart_from,
                ", ".join(changed),
            )

    def retire_others(self) -> None:
        """Set the checkpoints that this run does not continue aside, so that the next restart does
        not take one as the latest (collective).

        A new run does so with all in the folder it writes to, a restarted one with those after
        the loaded step, and only when it writes to the folder it was loaded from: another folder
        may be of another run. A run that writes no checkpoints leaves all as they are.
        """
        restart, folder = self._config.restart, self._target.directory
        if restart.checkpoint_frequency == 0:
            return
        if self._reader is None:
            self._target.retire_later(0)
        elif folder.exists() and folder.samefile(restart.restart_from):
            self._target.retire_later(self._reader.step)

    def after_step(self, steps: list[dict[str, Any]]) -> None:
        """Write the checkpoint of the completed ``steps`` when one is due (collective)."""
        frequency, completed = self._config.restart.checkpoint_frequency, len(steps)
        if frequency == 0 or completed % frequency != 0:
            return
        lame = None if self._reference is None else self._reference.lame
        controls = {
            "time": steps[-1]["time"],
            "reference_lame": None if lame is None else [float(value) for value in lame],
            "route": self._route,
            "steps": steps,
        }
        self._target.save(
            completed, self._arrays(), controls, keep_last=self._config.restart.keep_last
        )


__all__ = ["CheckpointError", "RunCheckpoint", "run_identity"]
