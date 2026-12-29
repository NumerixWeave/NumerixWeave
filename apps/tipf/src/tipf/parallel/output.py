"""Sharded output of an x-slab run: field dumps, the final handoff, manifests, run records.

Every rank writes only its own owned planes, under file names that carry its rank, and only
through the bounded :class:`~tipf.parallel.staging.OwnedFieldExtractor`: no rank, rank 0
included, ever holds a global array or calls ``to_numpy()`` on a field. Rank 0 alone writes
the manifests, the VTI indexes and the serial-format handoff archives, and only after a
collective success check, so a manifest never names a file that some rank failed to write.

Directory layout under ``output.directory / name``::

    shards/<name>_t<step:06d>_rank<r:04d>.npz    field dump shards   (output.format: npz)
    shards/<name>_t<step:06d>_rank<r:04d>.vti    VTI pieces          (output.format: vti)
    <name>_t<step:06d>.pvti, <name>.pvd          VTI index per step and time series (rank 0)
    shards/handoff_{label,continuous}_rank<r:04d>.npz   handoff shards
    shards_manifest.json, handoff_manifest.json  versioned manifests (rank 0)
    handoff_label.npz, handoff_continuous.npz    serial-format handoff archives (rank 0)
    parallel.json, parallel_rank<r:04d>.json     run records

Writing protocol, per dump and for the handoff:

1. every rank writes its shard to a temporary (:func:`~tipf.parallel.shard_io.partial_path`)
   and renames it into place;
2. one collective status check; on failure every rank removes its files of that dump and
   raises the same exception;
3. rank 0 publishes (indexes, manifest written through a temporary), then a second check,
   so a failure there is raised on every rank too.

The serial-format handoff archives are the one exception: rank 0 streams them from the
shards after the handoff's last collective, alone, so no peer waits on an export whose time
grows with the global grid (:func:`write_slab_handoff`). The handoff manifest records the
outcome in its ``export`` entry; a failure is raised on rank 0 only.

:meth:`SlabOutputContext.prepare` runs once before the first step (collective): rank 0
removes the manifests of an earlier run in the same directory first, then the files they
published, any leftover temporaries, any serial-format handoff archive and the ``shards``
directory. A crash at any point therefore leaves either a published manifest whose files
are all complete, or no manifest for the interrupted write, and the next run starts from a
clean directory. A run restarted from a checkpoint calls :meth:`SlabShardWriter.resume`
instead, which keeps the dumps of the steps before the checkpoint and their manifest entries.
:meth:`SlabShardWriter.plan_resume` finds them first, before the run loads its state, and
refuses the dumps of another run.

Shards (``.npz``, uncompressed members, ZIP64):

- a dump shard holds one array per dumped field, shape ``(owned_count, *transverse,
  *components)``, plus ``global_shape``, ``global_start`` (first owned global x plane),
  ``axis`` (0), ``step`` and ``t``;
- ``handoff_continuous_rank<r>.npz`` holds ``schema_version``, ``phis`` and, when the model
  has them, ``c``, ``c_i`` and ``T``; ``handoff_label_rank<r>.npz`` holds the int32 ``phase``
  label (:func:`~tipf.Sim_managers.handoff.phase_labels`). Both carry ``global_dims``,
  ``global_start``, ``axis`` and the time metadata of
  :class:`~tipf.Sim_managers.handoff.HandoffState`.

Concatenating the shards of all ranks along x in rank order gives the global arrays; the
compatibility export (:mod:`tipf.parallel.export`) does exactly that, streaming.

Manifests (JSON, ``format_version`` :data:`MANIFEST_VERSION`):

- ``shards_manifest.json`` (``format: tipf.x_slab.fields``): ``status`` (``running`` until
  the run finalizes its output, then ``complete``), ``identity`` (the configuration digests of
  :func:`tipf.Sim_managers.restart.config_identity`), the layout (decomposition, axis, ranks,
  global shape, owned ranges), the VTI geometry (``origin``, ``spacing``, ``dims``: 3-tuples,
  ``nz = 1`` in 2-D), ``output_format``, ``fields`` (dtype and component shape of each
  dumped field) and ``steps``: per committed dump its ``step``, ``time``, ``epoch``, the
  shard ``files`` in rank order, for VTI the ``index`` (``.pvti``) and each piece's
  ``extents`` and, for KKS, the global ``diagnostics`` (species ``inventory``, ``energy``,
  ``simplex_error``) at the dump;
- ``handoff_manifest.json`` (``format: tipf.x_slab.handoff``): the layout, ``mode``,
  ``step``, ``epoch``, ``t``, ``dt``, ``configured_dt``, per channel the arrays with dtype,
  component shape and global shape, the shard files per rank, and ``export``: the status
  of the serial-format archives, ``pending`` until rank 0 has exported them, then
  ``complete`` with the ``files``, or ``failed`` with the ``error`` and the ``fallback``
  command (:func:`tipf.parallel.export.export_and_record_handoff`).

``epoch`` is the number of completed time steps the state reflects: a dump after step
index ``s`` has epoch ``s + 1``. Times are the strategy's model times for dumps and
``cfg.time.dt`` units for the handoff, as in a serial run. Every manifest lists in
``published`` the files outside ``shards/`` it accounts for.

Run records (JSON): ``parallel.json`` (rank 0: decomposition, rank count, global shape,
owned ranges, transport and, for KKS, the global diagnostics of every dump) and
``parallel_rank<r:04d>.json`` (each rank: host, transport, owned range, storage shape,
exchange bytes, the allocation records of its storage-shaped fields and of its output
staging buffers, ``device``: the rank's GPU and the run's rank-to-GPU map as
:func:`tidist.device.verify_rank_devices` recorded them, ``null`` when the run was not
started through ``python -m tipf.parallel``, and, when ``NW_TIPF_TIMING`` is set, the
``timings`` of :mod:`tipf.parallel.timing` at the end of the run). The rank record also lists
every exchange schedule (``exchange_schedules``: field, staging bytes and where the staging
lives, host memory or the GPU under the ``nccl`` transport) and, when ``NW_TIDIST_PROFILE`` is
set, the exchange profiles of :mod:`tidist.profile` at the end of the run
(``exchange_profile``: messages and bytes per field, pack, post, fence, wait and unpack
seconds).
"""

from __future__ import annotations

import json
import logging
import math
import shutil
import socket
import zipfile
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, Literal

import numpy as np

from tidist import pack
from tipf.parallel.export import (
    FIELDS_FORMAT,
    HANDOFF_FORMAT,
    HANDOFF_MANIFEST,
    MANIFEST_VERSION,
    SHARD_DIR,
    SHARD_MANIFEST,
    HandoffExportError,
    export_and_record_handoff,
)
from tipf.parallel.shard_io import (
    VtiArray,
    atomic_file,
    atomic_write_text,
    is_partial,
    write_npy_array,
    write_npy_member,
    write_pvd,
    write_pvti,
    write_vti_piece,
)
from tipf.parallel.staging import (
    OwnedFieldExtractor,
    array_component_shape,
    chunk_bytes_from_environment,
)
from tipf.Sim_managers.handoff import (
    CONTINUOUS_FILENAME,
    LABEL_FILENAME,
    LABEL_TIE_ATOL,
    SCHEMA_VERSION,
    phase_labels,
)
from tipf.Sim_managers.output_manager import TipfOutputManager, check_continues

_INT32_MAX = 2**31 - 1

#: The run log: rank 0 reports the global KKS diagnostics of every dump here at INFO level.
LOG = logging.getLogger("tipf.parallel")

# Failure kinds of the output status: every rank raises the lowest failing rank's type.
_OUTPUT_FAILURES: dict[str, type[Exception]] = {
    "error": RuntimeError,
    "os": OSError,
    "value": ValueError,
    "type": TypeError,
}


def _failure_kind(exc: Exception) -> str:
    for kind, error_type in _OUTPUT_FAILURES.items():
        if kind != "error" and isinstance(exc, error_type):
            return kind
    return "error"


def _rank_suffix(rank: int) -> str:
    return f"rank{rank:04d}"


def _owned_ranges(grid: Any) -> list[list[int]]:
    return [list(grid.partition.owned_range(r)) for r in range(grid.size)]


def _layout(grid: Any) -> dict[str, Any]:
    return {
        "decomposition": "x_slab",
        "axis": 0,
        "ranks": grid.size,
        "global_shape": list(grid.global_size),
        "owned_ranges": _owned_ranges(grid),
    }


def _array_meta(field: Any, grid: Any) -> dict[str, Any]:
    components = list(array_component_shape(field))
    return {
        "dtype": pack.field_dtype(field).name,
        "component_shape": components,
        "global_shape": [*grid.global_size, *components],
    }


class SlabOutputContext:
    """What every output path of one rank shares: directories, extractor, collective status.

    Args:
        context: the :class:`tidist.DistributedContext`.
        grid: the rank's :class:`~tipf.grid.slab_grid.SlabGrid`.
        directory: the run directory, ``output.directory / name``.
        chunk_bytes: staging budget per buffer; default from
            :func:`~tipf.parallel.staging.chunk_bytes_from_environment`.
    """

    def __init__(
        self, context: Any, grid: Any, directory: Path, *, chunk_bytes: int | None = None
    ) -> None:
        self.context = context
        self.grid = grid
        self.directory = Path(directory)
        self.shard_dir = self.directory / SHARD_DIR
        self.extractor = OwnedFieldExtractor(
            grid, chunk_bytes if chunk_bytes is not None else chunk_bytes_from_environment()
        )
        self._status = context.status.step_status(failures=_OUTPUT_FAILURES)
        self.prepared = False

    @property
    def rank(self) -> int:
        return int(self.context.rank)

    @property
    def is_root(self) -> bool:
        return self.rank == 0

    def geometry(self) -> dict[str, list[float] | list[int]]:
        """VTI geometry: ``dims``, ``origin`` and ``spacing`` as 3-lists, ``nz = 1`` in 2-D."""
        dims = [*self.grid.global_size, 1][:3]
        dx = float(self.grid.dx)
        return {"dims": dims, "origin": [0.0, 0.0, 0.0], "spacing": [dx, dx, dx]}

    def collective(
        self,
        action: Callable[[], Any],
        *,
        root_only: bool = False,
        cleanup: Callable[[], None] | None = None,
    ) -> Any:
        """Run ``action`` (on rank 0 only with ``root_only``), then a collective status check.

        A rank-local exception from ``action`` is recorded, and the check raises it on every
        rank; ``cleanup`` then runs on every rank before the exception propagates.
        """
        result = None
        if self.is_root or not root_only:
            try:
                result = action()
            except Exception as exc:
                self._status.fail(exc, kind=_failure_kind(exc))
        try:
            self._status.check()
        except BaseException:
            if cleanup is not None:
                try:
                    cleanup()
                except OSError:
                    pass
            raise
        return result

    def prepare(self, *, keep: frozenset[str] = frozenset(), drop: Iterable[str] = ()) -> None:
        """Create the directories and clear what an earlier run left there (collective).

        ``keep`` names the files, relative to the run directory, that the dump manifest in
        place still lists (a restarted run); that manifest then stays. ``drop`` names files
        an earlier version of it listed.
        """
        self.collective(lambda: self._recover(keep, drop), root_only=True)
        self.prepared = True

    def ensure_prepared(self) -> None:
        """:meth:`prepare` unless done already (collective: every rank reaches it together)."""
        if not self.prepared:
            self.prepare()

    def _recover(self, keep: frozenset[str], drop: Iterable[str]) -> None:
        directory = self.directory
        directory.mkdir(parents=True, exist_ok=True)
        published = [name for name in drop if name not in keep]
        # The manifests go first, so no published manifest outlives the files it names.
        for name in (HANDOFF_MANIFEST,) if keep else (SHARD_MANIFEST, HANDOFF_MANIFEST):
            path = directory / name
            if not path.exists():
                continue
            try:
                published.extend(json.loads(path.read_text()).get("published", []))
            except (OSError, ValueError, AttributeError):
                pass
            path.unlink()
        root = directory.resolve()
        for relative in published:
            target = (directory / relative).resolve()
            if target.parent == root and target.is_file():
                target.unlink()
        for leftover in directory.iterdir():
            if is_partial(leftover) and leftover.is_file():
                leftover.unlink()
        # Archives no manifest lists: an export interrupted between its renames, or an
        # earlier run's. Readers open them by name, so none may outlive this run's start.
        for name in (LABEL_FILENAME, CONTINUOUS_FILENAME):
            (directory / name).unlink(missing_ok=True)
        if keep and self.shard_dir.exists():
            for path in self.shard_dir.iterdir():
                if f"{SHARD_DIR}/{path.name}" not in keep:
                    path.unlink()
        elif self.shard_dir.exists():
            shutil.rmtree(self.shard_dir)
        self.shard_dir.mkdir(exist_ok=True)

    def staging_records(self) -> list[dict[str, Any]]:
        """The largest staging buffer allocated per purpose so far."""
        return self.extractor.records()


# ── field dumps ──────────────────────────────────────────────────────────────


class SlabShardWriter:
    """Frequency-gated writer of owned-slab field shards: the slab stand-in for viz output.

    It keeps the schedule of :class:`~tipf.Sim_managers.output_manager.TipfOutputManager`
    (``should_dump``, ``fields``) and receives the Taichi fields themselves
    (``accepts_device_fields``). Fields not in ``fields`` are dropped before anything is
    copied. ``dump`` and ``finalize`` are collective: every rank calls them for the same steps.

    With ``diagnostics_model`` set (a model with ``owned_diagnostics``, i.e. KKS), every dump
    also reduces the global species inventory, energy and simplex error
    (:func:`tipf.parallel.slab.global_kks_diagnostics`), appends them to
    :attr:`diagnostics_log`, writes them into the step's manifest entry and logs them on
    rank 0 (:data:`LOG`). Only at dumps: the reduction is two collectives.
    """

    accepts_device_fields = True

    def __init__(
        self,
        output: SlabOutputContext,
        *,
        sim_name: str,
        fields: list[str],
        schedule: TipfOutputManager,
        file_format: Literal["npz", "vti"],
        identity: dict[str, str] | None = None,
    ) -> None:
        if file_format not in ("npz", "vti"):
            raise ValueError(f"unsupported x_slab output format {file_format!r}.")
        self.output = output
        self.sim_name = sim_name
        self.fields = list(fields)
        self.schedule = schedule
        self.format = file_format
        #: The run's configuration digests, recorded in the manifest; ``None`` when not given.
        self.identity = identity
        self._field_meta: dict[str, dict[str, Any]] = {}
        self._steps: list[dict[str, Any]] = []
        #: The manifest a restarted run found in the directory.
        self._earlier: dict[str, Any] = {}
        #: Model whose global diagnostics every dump records; ``None`` records none.
        self.diagnostics_model: Any = None
        #: Per dump: ``step``, ``time``, ``epoch``, ``inventory``, ``energy``, ``simplex_error``.
        self.diagnostics_log: list[dict[str, Any]] = []

    @property
    def grid(self) -> Any:
        return self.output.grid

    @property
    def directory(self) -> Path:
        return self.output.directory

    def should_dump(self, step: int, t: float | None = None) -> bool:
        return self.schedule.should_dump(step, t)

    def shard_name(self, step: int, rank: int) -> str:
        return f"{SHARD_DIR}/{self.sim_name}_t{step:06d}_{_rank_suffix(rank)}.{self.format}"

    def index_name(self, step: int) -> str:
        return f"{self.sim_name}_t{step:06d}.pvti"

    @property
    def pvd_name(self) -> str:
        return f"{self.sim_name}.pvd"

    def prepare(self) -> None:
        """Clear the run directory for a new run (:meth:`SlabOutputContext.prepare`)."""
        self.output.prepare()

    def plan_resume(self, completed: int, *, fields: dict[str, Any]) -> None:
        """Find the dumps of the first ``completed`` steps (collective); no file changes.

        Without a manifest in the directory there are none.

        Raises:
            ValueError: (every rank) the dumps there are of another run, or have another
                layout, format or fields.
        """
        arrays = {name: _array_meta(value, self.grid) for name, value in fields.items()}
        found = self.output.collective(lambda: self._earlier_dumps(arrays), root_only=True)
        self._earlier = self.output.context.transport.allgather_object(found)[0] or {}
        self._steps = [s for s in self._earlier.get("steps", ()) if s["epoch"] <= completed]

    def resume(self) -> None:
        """Continue the dumps :meth:`plan_resume` found (collective); used by a restarted run
        instead of :meth:`prepare`.

        The manifest of the earlier run is cut to those steps and published before the files
        of the later ones are deleted.
        """
        steps, previous = self._steps, self._earlier
        if not steps:
            self.output.prepare()
            return
        self._field_meta = previous["fields"]
        self.diagnostics_log = [
            {**{key: s[key] for key in ("step", "time", "epoch")}, **s["diagnostics"]}
            for s in steps
            if "diagnostics" in s
        ]

        def publish() -> None:
            if self.format == "vti":
                self._write_series()
            self._write_manifest("running")

        self.output.collective(publish, root_only=True)
        keep = {name for s in steps for name in s["files"]}
        if self.format == "vti":
            keep |= {s["index"] for s in steps} | {self.pvd_name}
        self.output.prepare(keep=frozenset(keep), drop=previous["published"])

    def _earlier_dumps(self, arrays: dict[str, Any]) -> dict[str, Any] | None:
        """The dump manifest in the run directory (rank 0), ``None`` without one."""
        path = self.directory / SHARD_MANIFEST
        if not path.exists():
            return None
        found = json.loads(path.read_text())
        expected = {
            "format_version": MANIFEST_VERSION,
            "sim_name": self.sim_name,
            **_layout(self.grid),
            **self.output.geometry(),
            "output_format": self.format,
            "identity": self.identity,
        }
        if found.get("steps"):
            expected["fields"] = arrays
        check_continues(self.directory, found, expected)
        return found

    def dump(self, step: int, t: float, fields: dict[str, Any]) -> Path:
        """Write this rank's owned planes of the configured subset of ``fields`` (collective)."""
        self.output.ensure_prepared()
        diagnostics = self._diagnostics(step, t) if self.diagnostics_model is not None else None
        selected = {name: value for name, value in fields.items() if name in self.fields}
        path = self.directory / self.shard_name(step, self.output.rank)

        def remove() -> None:
            path.unlink(missing_ok=True)

        writer = self._write_npz if self.format == "npz" else self._write_vti
        self.output.collective(lambda: writer(path, step, t, selected), cleanup=remove)
        if not self._field_meta:
            self._field_meta = {
                name: _array_meta(value, self.grid) for name, value in selected.items()
            }
        entry = {
            "step": int(step),
            "time": float(t),
            "epoch": int(step) + 1,
            "files": [self.shard_name(step, r) for r in range(self.grid.size)],
        }
        if self.format == "vti":
            entry["index"] = self.index_name(step)
            entry["extents"] = [list(self._extent(r)) for r in range(self.grid.size)]
        if diagnostics is not None:
            entry["diagnostics"] = {
                key: diagnostics[key] for key in ("inventory", "energy", "simplex_error")
            }
        self._steps.append(entry)

        def withdraw() -> None:
            self._steps.pop()
            remove()

        self.output.collective(lambda: self._publish(selected), root_only=True, cleanup=withdraw)
        return path

    def _diagnostics(self, step: int, t: float) -> dict[str, Any]:
        """Global diagnostics of the dumped state (collective); logged on rank 0."""
        from tipf.parallel.slab import global_kks_diagnostics

        model = self.diagnostics_model
        # The owned part first, under a status check, so a rank-local failure is raised on
        # every rank instead of leaving the others in the reduction.
        local = self.output.collective(model.owned_diagnostics)
        values = global_kks_diagnostics(self.output.context, model, local=local)
        record = {
            "step": int(step),
            "time": float(t),
            "epoch": int(step) + 1,
            "inventory": list(values["inventory"]),
            "energy": float(values["energy"]),
            "simplex_error": float(values["simplex_error"]),
        }
        self.diagnostics_log.append(record)
        if self.output.is_root:
            LOG.info(
                "%s step %d (t = %.9g): species inventory %s, energy %.12g, max simplex error %.3e",
                self.sim_name,
                record["step"],
                record["time"],
                ", ".join(f"{v:.15g}" for v in record["inventory"]),
                record["energy"],
                record["simplex_error"],
            )
        return record

    def finalize(self) -> Path | None:
        """Mark the manifest complete (collective); return the ``.pvd`` path for VTI."""
        self.output.ensure_prepared()
        self.output.collective(lambda: self._write_manifest("complete"), root_only=True)
        if self.format == "vti" and self._steps:
            return self.directory / self.pvd_name
        return None

    # ── rank-local writers ──

    def _write_npz(self, path: Path, step: int, t: float, selected: dict[str, Any]) -> None:
        grid = self.grid
        extractor = self.output.extractor
        with (
            atomic_file(path) as handle,
            zipfile.ZipFile(handle, "w", zipfile.ZIP_STORED, allowZip64=True) as archive,
        ):
            for name, field in selected.items():
                shape = extractor.owned_shape(field)
                with write_npy_member(archive, name, shape, pack.field_dtype(field)) as write:
                    for _, block in extractor.x_chunks(field, purpose="dump", name=name):
                        write(block)
            write_npy_array(archive, "global_shape", np.asarray(grid.global_size, dtype=np.int64))
            write_npy_array(archive, "global_start", np.int64(grid.owned_start))
            write_npy_array(archive, "axis", np.int64(0))
            write_npy_array(archive, "step", np.int64(step))
            write_npy_array(archive, "t", np.float64(t))

    def _extent(self, rank: int) -> tuple[int, int, int, int, int, int]:
        start, stop = self.grid.partition.owned_range(rank)
        nx, ny, nz = self.output.geometry()["dims"]
        del nx
        return (int(start), int(stop), 0, int(ny), 0, int(nz))

    def _write_vti(self, path: Path, step: int, t: float, selected: dict[str, Any]) -> None:
        del step, t
        extractor = self.output.extractor
        ndim = self.grid.ndim

        def chunks(name: str, field: Any, components: int) -> Callable[[], Any]:
            def generate() -> Any:
                for _, block in extractor.last_axis_chunks(field, purpose="vti", name=name):
                    flat = block.reshape((*block.shape[:ndim], components))
                    # VTK cell order is x fastest: reverse the spatial axes, keep components last.
                    yield np.transpose(flat, (*range(ndim - 1, -1, -1), ndim))

            return generate

        arrays = []
        for name, field in selected.items():
            components = math.prod(pack.component_shape(field))
            arrays.append(
                VtiArray(name, pack.field_dtype(field), components, chunks(name, field, components))
            )
        geometry = self.output.geometry()
        write_vti_piece(
            path,
            extent=self._extent(self.output.rank),
            origin=tuple(geometry["origin"]),
            spacing=tuple(geometry["spacing"]),
            arrays=arrays,
        )

    # ── rank 0 ──

    def _publish(self, selected: dict[str, Any]) -> None:
        if self.format == "vti":
            entry = self._steps[-1]
            geometry = self.output.geometry()
            nx, ny, nz = geometry["dims"]
            arrays = [
                (name, pack.field_dtype(f), math.prod(pack.component_shape(f)))
                for name, f in selected.items()
            ]
            pieces = [
                (tuple(extent), source)
                for extent, source in zip(entry["extents"], entry["files"], strict=True)
            ]
            write_pvti(
                self.directory / entry["index"],
                whole_extent=(0, nx, 0, ny, 0, nz),
                origin=tuple(geometry["origin"]),
                spacing=tuple(geometry["spacing"]),
                arrays=arrays,
                pieces=pieces,
            )
            self._write_series()
        self._write_manifest("running")

    def _write_series(self) -> None:
        write_pvd(self.directory / self.pvd_name, [(s["time"], s["index"]) for s in self._steps])

    def _write_manifest(self, status: str) -> Path:
        published: list[str] = []
        if self.format == "vti" and self._steps:
            published = [s["index"] for s in self._steps] + [self.pvd_name]
        manifest = {
            "format": FIELDS_FORMAT,
            "format_version": MANIFEST_VERSION,
            "status": status,
            "sim_name": self.sim_name,
            "identity": self.identity,
            **_layout(self.grid),
            **self.output.geometry(),
            "output_format": self.format,
            "shard_dir": SHARD_DIR,
            "file_pattern": f"{SHARD_DIR}/{self.sim_name}_t{{step:06d}}_rank{{rank:04d}}."
            f"{self.format}",
            "fields": self._field_meta,
            "steps": self._steps,
            "published": published,
        }
        path = self.directory / SHARD_MANIFEST
        atomic_write_text(path, json.dumps(manifest, indent=2))
        return path


def build_shard_writer(
    cfg: Any,
    sim_name: str,
    output: SlabOutputContext,
    *,
    identity: dict[str, str] | None = None,
) -> SlabShardWriter:
    """The shard writer for ``output`` with ``cfg``'s schedule, fields and format."""
    schedule = TipfOutputManager(
        directory=output.directory,
        frequency=cfg.frequency,
        time_interval=cfg.time_interval,
        mode=cfg.mode,
        format="npz",  # schedule only; "vti" would create a serial chunk directory
        fields=list(cfg.fields),
        sim_name=sim_name,
    )
    return SlabShardWriter(
        output,
        sim_name=sim_name,
        fields=list(cfg.fields),
        schedule=schedule,
        file_format=cfg.format,
        identity=identity,
    )


# ── handoff ──────────────────────────────────────────────────────────────────


def _handoff_shard_name(channel: str, rank: int) -> str:
    return f"{SHARD_DIR}/handoff_{channel}_{_rank_suffix(rank)}.npz"


def _time_arrays(
    step: int, t: float, dt: float, configured_dt: float | None
) -> dict[str, np.ndarray]:
    out = {"step": np.int64(step), "t": np.float64(t), "dt": np.float64(dt)}
    if configured_dt is not None:
        out["configured_dt"] = np.float64(configured_dt)
    return out


def write_slab_handoff(
    output: SlabOutputContext,
    fields: dict[str, Any],
    *,
    step: int,
    t: float,
    dt: float,
    configured_dt: float | None = None,
    mode: Literal["label", "continuous", "both"] = "both",
    export: bool = True,
) -> dict[str, Path]:
    """Write the handoff shards and the manifest (collective), then let rank 0 export alone.

    ``fields`` maps ``phis`` (required) and optionally ``c``, ``c_i``, ``T`` to slab fields;
    only ``phis`` is read in ``label`` mode. ``t``, ``dt`` and ``configured_dt`` are in
    ``cfg.time.dt`` units, as in :class:`~tipf.Sim_managers.handoff.HandoffState`.

    The collective part ends with the manifest published, its ``export`` entry ``pending``.
    With ``export``, rank 0 then streams the shards into ``handoff_label.npz`` /
    ``handoff_continuous.npz`` (:func:`export_published_handoff`) while the other ranks
    return: the export reads and writes the whole grid on one stream, and no peer may wait
    on it inside a collective with a transport timeout. A caller that has rank-local work
    left passes ``export=False`` and calls :func:`export_published_handoff` on rank 0 last.

    Returns:
        ``{channel: path}`` of this rank's shards.

    Raises:
        HandoffExportError: (rank 0 only, with ``export``) the export failed; the shards and
            the manifest are complete and the manifest records the failure.
    """
    output.ensure_prepared()
    grid = output.grid
    channels = [c for c in ("label", "continuous") if mode in (c, "both")]
    continuous = {"phis": fields["phis"]}
    for name in ("c", "c_i", "T"):
        if fields.get(name) is not None:
            continuous[name] = fields[name]
    paths = {c: output.directory / _handoff_shard_name(c, output.rank) for c in channels}
    common = {
        "global_dims": np.asarray(grid.global_size, dtype=np.int32),
        "global_start": np.int64(grid.owned_start),
        "axis": np.int64(0),
        **_time_arrays(step, t, dt, configured_dt),
    }
    extractor = output.extractor

    def write() -> None:
        if "label" in paths:
            phis = continuous["phis"]
            with (
                atomic_file(paths["label"]) as handle,
                zipfile.ZipFile(handle, "w", zipfile.ZIP_STORED, allowZip64=True) as archive,
            ):
                shape = extractor.owned_shape(phis)[: 1 + len(grid.d_size[1:])]
                with write_npy_member(archive, "phase", shape, np.int32) as put:
                    for _, block in extractor.x_chunks(phis, purpose="handoff", name="phis"):
                        put(phase_labels(block))
                for key, value in common.items():
                    write_npy_array(archive, key, value)
        if "continuous" in paths:
            with (
                atomic_file(paths["continuous"]) as handle,
                zipfile.ZipFile(handle, "w", zipfile.ZIP_STORED, allowZip64=True) as archive,
            ):
                write_npy_array(archive, "schema_version", np.int32(SCHEMA_VERSION))
                for name, field in continuous.items():
                    shape = extractor.owned_shape(field)
                    with write_npy_member(archive, name, shape, pack.field_dtype(field)) as put:
                        for _, block in extractor.x_chunks(field, purpose="handoff", name=name):
                            put(block)
                for key, value in common.items():
                    write_npy_array(archive, key, value)

    def remove() -> None:
        for path in paths.values():
            path.unlink(missing_ok=True)

    output.collective(write, cleanup=remove)

    manifest: dict[str, Any] = {
        "format": HANDOFF_FORMAT,
        "format_version": MANIFEST_VERSION,
        **_layout(grid),
        "mode": mode,
        "step": int(step),
        "epoch": int(step) + 1,
        "t": float(t),
        "dt": float(dt),
        "configured_dt": None if configured_dt is None else float(configured_dt),
        "channels": {},
        "shards": [
            {
                "rank": r,
                "owned_range": list(grid.partition.owned_range(r)),
                **{c: _handoff_shard_name(c, r) for c in channels},
            }
            for r in range(grid.size)
        ],
        "export": {"status": "pending"},
        "published": [],
    }
    if "label" in channels:
        manifest["channels"]["label"] = {
            "tie_atol": LABEL_TIE_ATOL,
            "arrays": {
                "phase": {
                    "dtype": "int32",
                    "component_shape": [],
                    "global_shape": list(grid.global_size),
                }
            },
        }
    if "continuous" in channels:
        manifest["channels"]["continuous"] = {
            "schema_version": SCHEMA_VERSION,
            "arrays": {name: _array_meta(f, grid) for name, f in continuous.items()},
        }

    def publish() -> None:
        atomic_write_text(output.directory / HANDOFF_MANIFEST, json.dumps(manifest, indent=2))

    output.collective(publish, root_only=True, cleanup=remove)
    # The last collective of the handoff is done: what follows involves rank 0 only.
    if export:
        export_published_handoff(output)
    return paths


def export_published_handoff(output: SlabOutputContext) -> None:
    """Rank 0: stream the published handoff shards into the serial-format archives.

    Not collective, and a no-op on the other ranks. Call it after the run's last
    collective. The manifest records the outcome
    (:func:`tipf.parallel.export.export_and_record_handoff`).

    Raises:
        HandoffExportError: (rank 0) the export failed.
    """
    if output.is_root:
        export_and_record_handoff(output.directory, chunk_bytes=output.extractor.chunk_bytes)


# ── run records ──────────────────────────────────────────────────────────────


def allocation_records(grid: Any, fields: dict[str, Any]) -> list[dict[str, Any]]:
    """Shape, owned/ghost extents, element count and bytes of each slab field.

    ``fields`` maps a name to a scalar, vector or matrix Taichi field whose first axes are the
    storage shape. A field with axes past the grid's (``D_phi_i`` has one per phase) is
    counted over its whole shape: ``components`` is the values per storage point (the
    product of the extra axes and the component shape) and ``extra_axes`` lists the extra
    axes. The rank's neighbor map, an int32 struct field with one ``stencil``-wide member
    per axis, is appended as one record per member (``neighbor_map.x``, ...), since each
    member is its own Taichi field. Counts use Python integers, so they cannot overflow.
    ``int32_ok`` says whether the field's element count fits the int32 index range of Taichi
    kernels; :class:`~tipf.grid.SlabGrid` refuses a storage shape whose neighbor-map member
    would not.
    """
    points = math.prod(grid.d_size)
    grid_axes = len(grid.d_size)
    entries = []
    for name, f in fields.items():
        extra = [int(n) for n in tuple(f.shape)[grid_axes:]]
        per_point = math.prod(extra) * math.prod(pack.component_shape(f))
        entries.append((name, per_point, pack.field_dtype(f), extra))
    entries.extend(
        (f"neighbor_map.{axis}", int(grid.stencil), np.dtype(np.int32), [])
        for axis in "xyz"[: grid.ndim]
    )
    records = []
    for name, per_point, dtype, extra in entries:
        elements = points * per_point
        record = {
            "field": name,
            "kind": "field",
            "storage_shape": list(grid.d_size),
            "components": per_point,
            "dtype": str(dtype),
            "owned_planes": [grid.owned_start, grid.owned_stop],
            "ghost_planes_per_side": grid.halo,
            "elements": elements,
            "bytes": elements * dtype.itemsize,
            "int32_ok": elements <= _INT32_MAX,
        }
        if extra:
            record["extra_axes"] = extra
        records.append(record)
    return records


def staging_records(
    output: SlabOutputContext,
    dump_fields: dict[str, Any],
    handoff_fields: dict[str, Any],
    *,
    dump_format: str,
) -> list[dict[str, Any]]:
    """Allocation records of the largest output staging buffer per purpose, before the run.

    Each buffer is both a host array and, on a GPU, a device temporary of the same size.
    """
    extractor = output.extractor
    axis = "last" if dump_format == "vti" else "x"
    purpose = "vti" if dump_format == "vti" else "dump"
    plans = [
        extractor.plan(f, axis=axis, purpose=purpose, name=n) for n, f in dump_fields.items()
    ] + [extractor.plan(f, axis="x", purpose="handoff", name=n) for n, f in handoff_fields.items()]
    largest: dict[str, Any] = {}
    for plan in plans:
        if plan.purpose not in largest or plan.bytes > largest[plan.purpose].bytes:
            largest[plan.purpose] = plan
    return [
        {
            "field": f"staging.{p}",
            "kind": "staging",
            "staged_field": largest[p].field,
            "storage_shape": list(largest[p].shape),
            "dtype": largest[p].dtype,
            "elements": largest[p].elements,
            "bytes": largest[p].bytes,
            "device_temporary_bytes": largest[p].bytes,
            "chunk_bytes": extractor.chunk_bytes,
            "int32_ok": largest[p].elements <= _INT32_MAX,
        }
        for p in sorted(largest)
    ]


def write_rank_record(
    directory: Path,
    context: Any,
    grid: Any,
    *,
    check_halos: bool,
    exchange_bytes: dict[str, dict[str, int]],
    allocations: list[dict[str, Any]],
    staging_allocated: list[dict[str, Any]] | None = None,
    device: dict[str, Any] | None = None,
    timings: dict[str, Any] | None = None,
    exchange_schedules: list[dict[str, Any]] | None = None,
    exchange_profile: list[dict[str, Any]] | None = None,
) -> Path:
    """Write ``parallel_rank<r:04d>.json`` with this rank's run facts.

    ``reductions`` says where the sums of the solvers ran: ``device`` or ``host``.

    ``staging_allocated`` lists the largest output staging buffer actually allocated per
    purpose; the run rewrites the record with it once its output is complete. ``device`` is
    the rank's device record (``None`` is written as ``null``); ``timings`` is added only
    when given. ``exchange_schedules`` (:meth:`tidist.schedule.ScheduleFactory.records`) is
    written as a list, empty when ``None``; ``exchange_profile``
    (:meth:`tidist.schedule.ScheduleFactory.profiles`) is added only when given.
    """
    record = {
        "rank": context.rank,
        "size": context.size,
        "local_rank": context.local_rank,
        "hostname": socket.gethostname(),
        "transport": context.transport_name,
        "reductions": getattr(context, "reduction_route", "host"),
        "owned_range": [grid.owned_start, grid.owned_stop],
        "storage_shape": list(grid.d_size),
        "check_halos": bool(check_halos),
        "exchange_bytes_per_refresh": exchange_bytes,
        "allocations": allocations,
        "staging_allocated": list(staging_allocated or []),
        "device": device,
        "exchange_schedules": list(exchange_schedules or []),
    }
    if timings is not None:
        record["timings"] = timings
    if exchange_profile is not None:
        record["exchange_profile"] = exchange_profile
    path = directory / f"parallel_{_rank_suffix(context.rank)}.json"
    atomic_write_text(path, json.dumps(record, indent=2))
    return path


def write_run_record(
    directory: Path,
    context: Any,
    grid: Any,
    *,
    check_halos: bool,
    diagnostics: list[dict[str, Any]] | None = None,
) -> Path:
    """Write ``parallel.json`` with the run-level facts (rank 0).

    ``diagnostics`` lists the global KKS diagnostics of each dump so far
    (:attr:`SlabShardWriter.diagnostics_log`); the key is omitted when ``None``.
    """
    record = {
        **_layout(grid),
        "halo": grid.halo,
        "storage_shape": list(grid.d_size),
        "transport": context.transport_name,
        "reductions": getattr(context, "reduction_route", "host"),
        "check_halos": bool(check_halos),
    }
    if diagnostics is not None:
        record["kks_diagnostics"] = list(diagnostics)
    path = directory / "parallel.json"
    atomic_write_text(path, json.dumps(record, indent=2))
    return path


__all__ = [
    "FIELDS_FORMAT",
    "HANDOFF_FORMAT",
    "HANDOFF_MANIFEST",
    "LOG",
    "MANIFEST_VERSION",
    "SHARD_DIR",
    "SHARD_MANIFEST",
    "HandoffExportError",
    "SlabOutputContext",
    "SlabShardWriter",
    "allocation_records",
    "build_shard_writer",
    "export_published_handoff",
    "staging_records",
    "write_rank_record",
    "write_run_record",
    "write_slab_handoff",
]
