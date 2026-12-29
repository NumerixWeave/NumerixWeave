"""Checkpoints of a run on several ranks and the restart from one.

The files are those of :mod:`tidist.checkpoint`, one shard per rank and one manifest, in
``restart.checkpoint_directory``. A checkpoint is written after the ranks have agreed on the step.
The shard of a rank holds, for every state field a serial checkpoint has:

- of a nodal field the rows of the nodes the rank owns. A restart takes the ghost rows from their
  owners, by one exchange per field;
- of an element or Gauss-point field all rows, because an element is on one rank only.

``Ktangent`` and ``GlobalDiag`` are left out: an implicit solve assembles the tangent, its diagonal
and the preconditioner before it reads them. The manifest carries the time, the step size and the
step controls of the strategy, the same as in a serial checkpoint.

The identity names what must be the same: digests of the boundary conditions, materials and
physics, of the mesh (coordinates and connectivity, not its path) and, per rank, of the partition,
of the nodes and faces the conditions act on, and of the layout of the state. A configuration block
is digested without its default values, so an optional key that a later version adds leaves the
identity unchanged while it is not set. The solver settings may change, with a warning, as in a
serial restart.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from tidist import pack
from tidist.checkpoint import (
    CheckpointArray,
    CheckpointError,
    CheckpointReader,
    ShardedCheckpoint,
    settings_digest,
)
from tifem.Sim_managers.allocation.field_registry import FIELD_REGISTRY, FieldLevel
from tifem.Sim_managers.strategies.checkpoint import (
    CheckpointManager,
    identity_array_digest,
    wire_identity,
)

logger = logging.getLogger(__name__)

REBUILT_FIELDS = frozenset({"Ktangent", "GlobalDiag"})
"""State fields that every tangent update writes anew."""

SHAPE_REFERENCE = "stable_courant_displacement"
"""The displacement at which an explicit run last measured its stable Courant number. Every
checkpoint of an explicit run has the array, zero while the reference is the start mesh, because a
restart declares its arrays before it has seen the checkpoint."""

_LEVELS = {
    **{field.name: field.level for fields in FIELD_REGISTRY.values() for field in fields},
    "yield_scale_by_elem": FieldLevel.ELEMENT,
    SHAPE_REFERENCE: FieldLevel.NODAL,
}
_CONFIG_KEYS = frozenset({"mesh_sha256", "constitutive_hash", "boundary_hash", "solver_hash"})
_REGION_KEYS = ("boundary_bindings", "roller_and_start_bindings")
#: The mesh options a serial checkpoint compares, besides the element and its rule.
_MESH_OPTIONS = {"scale_factor", "hourglass_control"}


@dataclass(frozen=True)
class _Block:
    """The rows of one state field that this rank stores; ``owned`` are those of a nodal field."""

    name: str
    shape: tuple[int, ...]
    dtype: np.dtype
    field: Any = None
    owned: np.ndarray | None = None

    def declare(self, values: np.ndarray | None = None) -> CheckpointArray:
        shape = self.shape if self.owned is None else (len(self.owned), *self.shape[1:])
        return CheckpointArray(self.name, shape, self.dtype, partial(self._rows, values))

    def _rows(self, values: np.ndarray | None) -> Iterator[np.ndarray]:
        if values is None:
            values = self.field.to_numpy()
        yield values if self.owned is None else values[self.owned]

    def read(self, reader: CheckpointReader) -> np.ndarray:
        """The stored rows in place; a nodal field's ghost rows are zero."""
        values = np.zeros(self.shape, dtype=self.dtype)
        for first, block in reader.rows(self.name):
            if not self.shape:
                values = block
            elif self.owned is None:
                values[first : first + len(block)] = block
            else:
                values[self.owned[first : first + len(block)]] = block
        return values


class RankCheckpoints:
    """The checkpoints of one rank's strategy, with the calls of :class:`CheckpointManager`.

    ``save``, ``load`` and ``set_aside_later`` are collective.

    Args:
        manager: the checkpoint manager built from the rank's own configuration and mesh piece. It
            resolves the state fields and checks the step controls.
        run: the :class:`tifem.parallel.runtime.ParallelRun`.
    """

    def __init__(self, manager: CheckpointManager, run: Any) -> None:
        self._manager = manager
        self._run = run
        self._layout = manager._layout.identity
        self._folder = Path(manager._config.checkpoint_directory)
        self._explicit = not run.implicit
        self._kept_identity: dict[str, Any] | None = None
        self.restored_controls: dict[str, int | float | None] = {}
        self.restored_arrays: dict[str, np.ndarray] = {}
        self.solver_settings_changed = False

    @property
    def restart_requested(self) -> bool:
        return self._manager.restart_requested

    def should_save(self, step: int) -> bool:
        return self._manager.should_save(step)

    def _store(self, sim: Any, folder: Path) -> ShardedCheckpoint:
        """The checkpoints in ``folder`` (collective at the first call)."""
        if self._kept_identity is None:
            self._kept_identity = self._identity(sim)
        return ShardedCheckpoint(self._run.ctx, folder, identity=self._kept_identity)

    def _identity(self, sim: Any) -> dict[str, Any]:
        run, digests = self._run, {}

        def dump(block: Any, **options: Any) -> Any:
            return block.model_dump(mode="json", exclude_defaults=True, **options)

        with run.collective():
            own = wire_identity(self._layout)
            regions = {key: own.get(key) for key in _REGION_KEYS}
            layout = {k: v for k, v in own.items() if k not in (*_CONFIG_KEYS, *_REGION_KEYS)}
            layout["aliases"] = self._manager._state_registry(sim).aliases
            piece = run.local.node_ids, run.local.node_owners, run.local.element_ids
            digests = {
                "partition": settings_digest([identity_array_digest(rows) for rows in piece]),
                "region_nodes": settings_digest(regions),
                "state": settings_digest(layout),
            }
        by_rank = run.ctx.transport.allgather_object(digests)
        config = run.global_config
        return {
            "application": "tifem",
            "boundary_conditions": settings_digest(dump(config.boundary_conditions)),
            "materials": settings_digest([dump(card) for card in config.materials]),
            "mesh": {
                "options": settings_digest(dump(config.mesh, include=_MESH_OPTIONS)),
                "sha256": run.mesh_digest,
            },
            "physics": settings_digest(dump(config.physics)),
            **{key: [entry[key] for entry in by_rank] for key in digests},
        }

    def _blocks(self, sim: Any) -> list[_Block]:
        """What this rank stores, in the same order on every rank."""
        owned = np.flatnonzero(self._run.local.owned_mask)
        blocks = []
        for name, field in sorted(self._manager._state_registry(sim).fields.items()):
            if name in REBUILT_FIELDS:
                continue
            if name not in _LEVELS:
                raise ValueError(f"no rule says which rows of state field {name!r} a rank stores")
            nodal = _LEVELS[name] is FieldLevel.NODAL
            shape = (*field.shape, *pack.component_shape(field))
            dtype = np.dtype(pack.field_dtype(field))
            blocks.append(_Block(name, shape, dtype, field, owned if nodal else None))
        if self._explicit:
            shape = (len(self._run.local.node_ids), 3)
            blocks.append(_Block(SHAPE_REFERENCE, shape, np.dtype(np.float64), owned=owned))
        return blocks

    def save(
        self,
        sim: Any,
        step: int,
        time: float,
        dt: float,
        *,
        controls: dict[str, int | float | None] | None = None,
        arrays: Mapping[str, np.ndarray] | None = None,
    ) -> Path:
        """Write the checkpoint of ``step``, which every rank has accepted."""
        given = dict(arrays or {})
        store = self._store(sim, self._folder)
        with self._run.collective():
            if not given.keys() <= ({SHAPE_REFERENCE} if self._explicit else set()):
                raise ValueError(f"unknown checkpoint arrays {sorted(given)}")
            # The status gives its reductions as NumPy scalars.
            plain = {
                name: float(value) if isinstance(value, np.floating) else value
                for name, value in (controls or {}).items()
            }
            strategy = self._manager._validate_controls({"controls": plain}, 2, plain)
            declared = [
                block.declare(given.get(block.name, np.zeros(block.shape)))
                if block.field is None
                else block.declare()
                for block in self._blocks(sim)
            ]
        path = store.save(
            step,
            declared,
            {
                "time": float(time),
                "dt": float(dt),
                "solver_hash": self._layout["solver_hash"],
                "strategy": strategy,
                "arrays": sorted(given),
            },
            keep_last=self._manager._config.keep_last,
        )
        if self._run.ctx.rank == 0:
            logger.info("Checkpoint saved: step=%d, time=%.6e → %s", step, time, path)
        return path

    def load(
        self,
        sim: Any,
        step: int | None = None,
        *,
        controls: dict[str, int | float | None] | None = None,
    ) -> tuple[int, float, float]:
        """Restore the state of ``step``, or of the latest checkpoint; see the module docstring.

        Raises:
            CheckpointError: (every rank) the checkpoint is missing, damaged or of another run.
                Neither the state nor a file has changed then.
        """
        run, folder = self._run, Path(self._manager._config.restart_from)
        store = self._store(sim, folder)
        with run.collective():
            if not store.steps() and any(folder.glob("step_*/metadata.json")):
                raise CheckpointError(
                    f"{folder} holds checkpoints of a run on one process without "
                    "parallel.decomposition; a decomposed run cannot restart from them."
                )
            blocks = self._blocks(sim)
        reader = store.open([block.declare() for block in blocks], step)
        with run.collective():
            saved = reader.controls
            self.restored_controls = self._manager._validate_controls(
                {"controls": saved["strategy"]}, 2, controls or {}
            )
            self.solver_settings_changed = saved["solver_hash"] != self._layout["solver_hash"]
        if self.solver_settings_changed and run.ctx.rank == 0:
            logger.warning(
                "Solver settings differ from the run that wrote the checkpoint; the restart uses "
                "the current settings. An explicit run keeps the checkpoint's dt where the current "
                "settings allow a larger one"
            )
        for block in blocks:
            with run.collective():
                values = block.read(reader)
            if block.owned is not None:
                run.refresh_host(values)
            if block.field is not None:
                block.field.from_numpy(values)
            elif block.name in saved["arrays"]:
                self.restored_arrays[block.name] = values
        if run.ctx.rank == 0:
            logger.info("Checkpoint loaded: step=%d from %s", reader.step, folder)
        return reader.step, float(saved["time"]), float(saved["dt"])

    def set_aside_later(self, step: int | None) -> None:
        """As :meth:`CheckpointManager.set_aside_later`, by rank 0. An error that another rank met
        on its own since the last exchange is raised on every rank here."""
        with self._run.collective():
            if self._run.ctx.rank == 0:
                self._manager.set_aside_later(step)


__all__ = ["REBUILT_FIELDS", "RankCheckpoints"]
