"""Sharded checkpoints: one file per rank, published by one manifest.

:class:`ShardedCheckpoint` writes and reads the committed state of a distributed run on the
same partition. It knows nothing about fields or grids: every rank hands over named arrays
(:class:`CheckpointArray`, the rank's own block, in pieces), the run hands over an
``identity`` and, per step, ``controls``. One rank writes the same files with one shard, so a
serial run uses the same format.

Files, all in one directory that every rank can reach::

    step_<step:08d>.json                             manifest: the checkpoint exists with it
    step_<step:08d>_<token>_rank<r:04d>.npz          shard of rank r (NPY members, ZIP64)

``token`` is new for every write, so writing a step again never touches the files of the
checkpoint that is already there.

The manifest (JSON) holds ``format``, ``format_version``, ``step``, ``ranks``, ``identity``,
``controls``, per rank the shard's ``file``, ``bytes`` and ``arrays`` (shape, dtype and SHA-256
of the C-order data of each array), and ``checksum``, the SHA-256 of all of that. JSON keeps
every finite float exactly.

``identity``
    What must be the same for a restart: configuration fingerprints, the partition, digests
    of the global numbers of the rows each rank stores. It is the same on every rank (gather
    rank-local digests first) and is compared key by key, so a refusal names the key.
``controls``
    Scalars of the committed step that the run needs again or wants to report: time, step
    size, load position, controller history.

Writing (:meth:`ShardedCheckpoint.save`)
    1. the ranks agree on the step, the identity and the controls, and on a token;
    2. every rank writes its shard and flushes it to the storage device;
    3. one collective status check: if a rank failed, every rank deletes its shard and raises
       the same error;
    4. rank 0 publishes the manifest with one atomic rename; a second check follows. If it
       fails, every rank keeps its shard: a rank whose check broke down, or a file system that
       reports an error for a rename it has done, cannot tell whether the manifest is there;
    5. rank 0 deletes the shards no manifest names (of a replaced or a pruned checkpoint, or
       of a writer that failed to publish or was stopped).

    A writer stopped at any point leaves either the new checkpoint or the ones before it.

Going back (:meth:`ShardedCheckpoint.retire_later`)
    A run that restarts from an earlier step leaves the later checkpoints of the run it departs
    from behind, and a new run finds those of an earlier one in its directory. Rank 0 renames their
    manifests to ``step_<step:08d>.abandoned_<token>.json``: they are no longer listed, taken as the
    latest or counted by ``keep_last``, and their shards stay. Renaming such a manifest back to
    ``step_<step:08d>.json`` restores the checkpoint.

Reading (:meth:`ShardedCheckpoint.open`)
    Rank 0 reads the manifest and sends it to the others, every rank checks version, rank
    count, identity, array names, shapes and dtypes and the checksum of every byte of its
    shard, and one collective check ends the validation. Only then does the caller get a
    :class:`CheckpointReader`; until then nothing of the live state has changed. Any problem
    raises :class:`CheckpointError` on every rank, naming the file or the key and the other
    checkpoints in the directory. Another checkpoint is never chosen in its place.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import uuid
import zipfile
import zlib
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .files import (
    PARTIAL_SUFFIX,
    atomic_file,
    atomic_write_text,
    is_partial,
    npy_member_header,
    read_npy_member,
    write_npy_member,
)

CHECKPOINT_FORMAT = "tidist.checkpoint"
CHECKPOINT_VERSION = 1

#: Default size of the pieces a shard is read in, 64 MiB.
DEFAULT_CHUNK_BYTES = 64 * 2**20

_LOG = logging.getLogger("tidist")
_MANIFEST = re.compile(r"step_(\d{8,})\.json")
_ABANDONED = re.compile(r"step_(\d{8,})\.abandoned_[0-9a-f]{8}\.json")
_SHARD = re.compile(r"step_(\d{8,})_[0-9a-f]{8}_rank\d{4,}\.npz")
#: What a damaged archive raises, besides a wrong checksum.
_DAMAGE = (zipfile.BadZipFile, zlib.error, EOFError, KeyError, ValueError, NotImplementedError)

__all__ = [
    "CHECKPOINT_FORMAT",
    "CHECKPOINT_VERSION",
    "CheckpointArray",
    "CheckpointError",
    "CheckpointReader",
    "ShardedCheckpoint",
    "settings_digest",
]


class CheckpointError(ValueError):
    """A checkpoint that cannot be written or does not fit this run; the message says why."""


_FAILURES: dict[str, type[Exception]] = {
    "error": RuntimeError,
    "checkpoint": CheckpointError,
    "os": OSError,
}


@dataclass(frozen=True)
class CheckpointArray:
    """One rank's block of a named array.

    ``chunks`` yields the block's data in C order, in pieces of any size; only
    :meth:`ShardedCheckpoint.save` calls it. A rank that owns no row passes a zero extent.
    """

    name: str
    shape: tuple[int, ...]
    dtype: Any
    chunks: Callable[[], Iterable[np.ndarray]] | None = None

    def meta(self) -> dict[str, Any]:
        return {"shape": [int(n) for n in self.shape], "dtype": np.dtype(self.dtype).str}


@dataclass(frozen=True)
class CheckpointReader:
    """This rank's shard of a validated checkpoint."""

    step: int
    controls: dict[str, Any]
    path: Path
    chunk_bytes: int = field(default=DEFAULT_CHUNK_BYTES, repr=False)

    def rows(self, name: str) -> Iterator[tuple[int, np.ndarray]]:
        """Yield ``(first, block)``: rows ``[first, first + len(block))`` of array ``name``.

        A block holds whole rows of the first axis, at most ``chunk_bytes`` of them but at
        least one, in memory of its own.
        """
        with zipfile.ZipFile(self.path) as archive:
            header = npy_member_header(archive, name)
            if header.nbytes == 0:
                yield 0, np.empty(header.shape, dtype=header.dtype)
                return
            if not header.shape:
                ((_, data),) = read_npy_member(archive, name, header.nbytes)
                yield 0, np.frombuffer(data, dtype=header.dtype).reshape(()).copy()
                return
            row = header.nbytes // header.shape[0]
            piece = max(row, self.chunk_bytes // row * row)
            first = 0
            for _, data in read_npy_member(archive, name, piece):
                block = np.frombuffer(data, dtype=header.dtype).reshape((-1, *header.shape[1:]))
                yield first, block.copy()
                first += len(block)


class ShardedCheckpoint:
    """The checkpoints of one run in ``directory`` (see the module docstring).

    :meth:`save` and :meth:`open` are collective: every rank calls them for the same step with
    arrays of the same names.

    Args:
        context: the run's :class:`tidist.DistributedContext`; ``serial_context()`` for one
            process.
        directory: where the files go, reachable by every rank; created when needed.
        identity: JSON values that must be equal at restart, the same on every rank.
        chunk_bytes: size of the pieces a shard is read in.
    """

    def __init__(
        self,
        context: Any,
        directory: str | Path,
        *,
        identity: Mapping[str, Any],
        chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    ) -> None:
        self.directory = Path(directory)
        self.chunk_bytes = int(chunk_bytes)
        # As the manifest will give it back: tuples become lists.
        self.identity: dict[str, Any] = json.loads(json.dumps(dict(identity)))
        self._context = context
        self._rank = int(context.rank)
        self._status = context.status.step_status(failures=_FAILURES, message_bytes=2048)

    # -- the directory --------------------------------------------------------------------------

    def steps(self) -> list[int]:
        """The steps with a published manifest, ascending (local)."""
        if not self.directory.is_dir():
            return []
        found = (_MANIFEST.fullmatch(path.name) for path in self.directory.iterdir())
        return sorted(int(match[1]) for match in found if match)

    def manifest_path(self, step: int) -> Path:
        return self.directory / f"step_{step:08d}.json"

    # -- writing --------------------------------------------------------------------------------

    def save(
        self,
        step: int,
        arrays: Sequence[CheckpointArray],
        controls: Mapping[str, Any] | None = None,
        *,
        keep_last: int | None = None,
    ) -> Path:
        """Write and publish the checkpoint of ``step`` (collective); return the manifest path.

        With ``keep_last`` only the newest ``keep_last`` checkpoints up to ``step`` stay.
        Checkpoints of later steps are not touched; a run that restarts from an earlier step
        calls :meth:`retire_later` first, so that they are not in its way.

        Raises:
            CheckpointError: the ranks disagree on step, identity or controls, or an array is
                not as declared.
            OSError: a file could not be written.
        """
        step = int(step)
        token, controls = self._agree(step, dict(controls or {}))
        path = self.directory / f"step_{step:08d}_{token}_rank{self._rank:04d}.npz"
        record: dict[str, Any] = {}

        def remove() -> None:
            path.unlink(missing_ok=True)

        self._collective(lambda: record.update(self._write_shard(path, arrays)), cleanup=remove)
        shards = self._context.transport.allgather_object(record)

        def publish() -> None:
            if self._rank != 0:
                return
            body = {
                "format": CHECKPOINT_FORMAT,
                "format_version": CHECKPOINT_VERSION,
                "step": step,
                "ranks": int(self._context.size),
                "identity": self.identity,
                "controls": controls,
                "shards": shards,
            }
            body["checksum"] = _checksum(body)
            atomic_write_text(self.manifest_path(step), json.dumps(body, indent=1), sync=True)
            _sync_directory(self.directory)

        # No clean-up here: the manifest may be in place although this check fails.
        self._collective(publish)
        # The peers go on; they write here again only after the next token, which rank 0 sends.
        if self._rank == 0:
            self._tidy(step, keep_last, {shard["file"] for shard in shards})
        return self.manifest_path(step)

    def retire_later(self, step: int) -> None:
        """Rename the manifests of the steps after ``step`` as abandoned (collective).

        For a run that has accepted a restart from ``step`` in this directory, or for a new run
        (``step`` 0), before it writes a checkpoint. Nothing is deleted (see the module docstring);
        each renamed manifest is logged.

        Raises:
            OSError: a manifest could not be renamed.
        """

        def rename() -> None:
            if self._rank != 0:
                return
            later = [s for s in self.steps() if s > int(step)]
            token = uuid.uuid4().hex[:8]
            for abandoned in later:
                path = self.manifest_path(abandoned)
                kept = path.with_name(f"{path.stem}.abandoned_{token}.json")
                path.rename(kept)
                _LOG.warning(
                    "checkpoint of step %d in %s is of an earlier run, and this one goes on from step "
                    "%d; its manifest is now %s",
                    abandoned,
                    self.directory,
                    step,
                    kept.name,
                )
            if later:
                _sync_directory(self.directory)

        self._collective(rename)

    def _agree(self, step: int, controls: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        """Compare what every rank must hold alike; return the token of this write and the
        controls as the manifest will give them back."""
        head: dict[str, Any] = {}

        def encode() -> None:
            kept = json.loads(json.dumps(controls))
            head.update(step=step, identity=self.identity, controls=kept)

        self._collective(encode)
        gathered = self._context.transport.allgather_object((_checksum(head), uuid.uuid4().hex[:8]))
        differing = [r for r, (digest, _) in enumerate(gathered) if digest != gathered[0][0]]
        if differing:
            raise CheckpointError(
                f"checkpoint of step {step}: rank {', '.join(map(str, differing))} holds another "
                "step, identity or controls than rank 0."
            )
        return gathered[0][1], head["controls"]

    def _write_shard(self, path: Path, arrays: Sequence[CheckpointArray]) -> dict[str, Any]:
        names = [array.name for array in arrays]
        if len(set(names)) != len(names):
            raise CheckpointError(f"array names repeat: {names}.")
        self.directory.mkdir(parents=True, exist_ok=True)
        entries: dict[str, Any] = {}
        with (
            atomic_file(path, sync=True) as handle,
            zipfile.ZipFile(handle, "w", zipfile.ZIP_STORED, allowZip64=True) as archive,
        ):
            for array in arrays:
                if array.chunks is None:
                    raise CheckpointError(f"array {array.name!r} has no data to write.")
                dtype = np.dtype(array.dtype)
                digest = hashlib.sha256()
                with write_npy_member(archive, array.name, array.shape, dtype) as write:
                    for chunk in array.chunks():
                        if chunk.dtype != dtype:
                            raise CheckpointError(
                                f"array {array.name!r} is declared {dtype} and gave {chunk.dtype}."
                            )
                        block = np.ascontiguousarray(chunk)
                        digest.update(memoryview(block).cast("B") if block.size else b"")
                        if block.size:
                            write(block)
                entries[array.name] = {**array.meta(), "sha256": digest.hexdigest()}
        return {"file": path.name, "bytes": path.stat().st_size, "arrays": entries}

    def _tidy(self, step: int, keep_last: int | None, written: set[str]) -> None:
        """Delete checkpoints beyond ``keep_last`` and every shard no manifest names (rank 0);
        an abandoned manifest counts as one that names its shards.

        A manifest goes before its shards, so a published one never names a deleted file. The
        shards ``written`` just now stay even if the directory does not list their manifest
        yet. Any problem here is logged and not raised: the checkpoint just written is
        complete, and the other ranks have gone on.
        """
        try:
            if keep_last is not None:
                for old in [s for s in self.steps() if s <= step][: -int(keep_last)]:
                    self.manifest_path(old).unlink()
            named = set(written)
            unreadable: set[int] = set()
            files = list(self.directory.iterdir())
            for path in files:
                match = _MANIFEST.fullmatch(path.name) or _ABANDONED.fullmatch(path.name)
                if match is None:
                    continue
                try:
                    body = json.loads(path.read_text())
                    named.update(shard["file"] for shard in body["shards"])
                except Exception:  # damaged in whatever way: its shards stay
                    unreadable.add(int(match[1]))
            for path in files:
                name = path.name
                if is_partial(path):
                    name = name[1:].removesuffix(PARTIAL_SUFFIX)
                shard = _SHARD.fullmatch(name)
                if (shard and name not in named and int(shard[1]) not in unreadable) or (
                    is_partial(path) and _MANIFEST.fullmatch(name)
                ):
                    path.unlink(missing_ok=True)
        except Exception as exc:
            _LOG.warning("old checkpoint files in %s were not all deleted: %s", self.directory, exc)

    # -- reading --------------------------------------------------------------------------------

    def open(self, arrays: Sequence[CheckpointArray], step: int | None = None) -> CheckpointReader:
        """Validate a checkpoint on every rank and return this rank's reader (collective).

        ``arrays`` declares the blocks this run needs (``chunks`` is not used); ``step=None``
        takes the latest published step.

        Raises:
            CheckpointError: (every rank) there is no such checkpoint, it is damaged or
                incomplete, or it does not fit this run.
        """
        found: dict[str, Any] = {}
        if self._rank == 0:
            try:
                found = self._select(step)
            except (CheckpointError, OSError) as exc:
                found = {"error": str(exc)}
            except Exception as exc:  # the others wait for this rank's answer
                found = {
                    "error": f"no checkpoint could be read in {self.directory}: "
                    f"{type(exc).__name__}: {exc}"
                }
        found = self._context.transport.allgather_object(found)[0]
        if "error" in found:
            raise CheckpointError(found["error"])
        manifest = found["manifest"]
        others = [s for s in found["steps"] if s != manifest["step"]]
        hint = f" Other checkpoints here: step {', '.join(map(str, others))}." if others else ""

        def check() -> None:
            try:
                self._check_identity(manifest)
                self._check_shard(manifest["shards"][self._rank], arrays)
            except CheckpointError as exc:
                raise CheckpointError(
                    f"checkpoint {self.manifest_path(manifest['step'])}: {exc}{hint}"
                ) from exc

        self._collective(check)
        return CheckpointReader(
            step=int(manifest["step"]),
            controls=dict(manifest["controls"]),
            path=self.directory / manifest["shards"][self._rank]["file"],
            chunk_bytes=self.chunk_bytes,
        )

    def _select(self, step: int | None) -> dict[str, Any]:
        """The manifest of ``step`` (rank 0), checked for damage, version and rank count."""
        steps = self.steps()
        if not steps:
            raise CheckpointError(f"no checkpoint in {self.directory}.")
        listing = ", ".join(map(str, steps))
        chosen = steps[-1] if step is None else int(step)
        if chosen not in steps:
            raise CheckpointError(
                f"no checkpoint of step {chosen} in {self.directory}; it has step {listing}."
            )
        path = self.manifest_path(chosen)
        try:
            manifest = json.loads(path.read_text())
            if manifest.get("format") != CHECKPOINT_FORMAT:
                raise CheckpointError(f"{path} is not a {CHECKPOINT_FORMAT} manifest.")
            version = manifest.get("format_version")
            if version != CHECKPOINT_VERSION:
                raise CheckpointError(
                    f"{path} has format version {version}; this version reads {CHECKPOINT_VERSION}."
                )
            intact = manifest.pop("checksum", None) == _checksum(manifest)
        except (AttributeError, ValueError, RecursionError) as exc:
            if isinstance(exc, CheckpointError):
                raise
            intact = False
        if not intact or manifest["step"] != chosen:
            raise CheckpointError(f"manifest {path} is damaged. Checkpoints here: step {listing}.")
        if manifest["ranks"] != self._context.size:
            raise CheckpointError(
                f"{path} was written by {manifest['ranks']} rank(s) and this run has "
                f"{self._context.size}; a checkpoint restarts on the same partition only."
            )
        return {"manifest": manifest, "steps": steps}

    def _check_identity(self, manifest: dict[str, Any]) -> None:
        saved = manifest["identity"]
        for key in sorted({*saved, *self.identity}):
            if key not in saved or key not in self.identity or saved[key] != self.identity[key]:
                there, here = (_short(d, key) for d in (saved, self.identity))
                raise CheckpointError(
                    f"{key} is not that of this run (checkpoint: {there}, run: {here})."
                )

    def _check_shard(self, entry: dict[str, Any], arrays: Sequence[CheckpointArray]) -> None:
        name = entry["file"]
        path = self.directory / name
        if not _SHARD.fullmatch(name):
            raise CheckpointError(f"{name!r} is not a shard name.")
        if not path.is_file():
            raise CheckpointError(f"shard {name} is missing.")
        size = path.stat().st_size
        if size != entry["bytes"]:
            raise CheckpointError(f"shard {name} has {size} bytes, written were {entry['bytes']}.")
        saved = {
            key: {"shape": meta["shape"], "dtype": meta["dtype"]}
            for key, meta in entry["arrays"].items()
        }
        needed = {array.name: array.meta() for array in arrays}
        for key in sorted({*saved, *needed}):
            if saved.get(key) != needed.get(key):
                raise CheckpointError(
                    f"array {key!r} is not that of this run (checkpoint: {_short(saved, key)}, "
                    f"run: {_short(needed, key)})."
                )
        try:
            with zipfile.ZipFile(path) as archive:
                for key, meta in entry["arrays"].items():
                    header = npy_member_header(archive, key)
                    digest = hashlib.sha256()
                    for _, data in read_npy_member(archive, key, self.chunk_bytes):
                        digest.update(data)
                    if (
                        list(header.shape) != meta["shape"]
                        or header.dtype.str != meta["dtype"]
                        or digest.hexdigest() != meta["sha256"]
                    ):
                        raise CheckpointError(f"array {key!r} does not match its checksum.")
        except _DAMAGE as exc:
            raise CheckpointError(f"shard {name} is damaged ({exc}).") from exc

    # -- collectives ----------------------------------------------------------------------------

    def _collective(
        self, action: Callable[[], Any], *, cleanup: Callable[[], None] | None = None
    ) -> None:
        """Run ``action``, then a status check that raises one rank's failure on every rank;
        ``cleanup`` runs on every rank before it propagates."""
        try:
            action()
        except Exception as exc:
            kind = "error"
            if isinstance(exc, CheckpointError):
                kind = "checkpoint"
            elif isinstance(exc, OSError):
                kind = "os"
            self._status.fail(exc, kind=kind)
        try:
            self._status.check()
        except Exception:
            if cleanup is not None:
                try:
                    cleanup()
                except OSError:
                    pass
            raise


def settings_digest(values: Any) -> str:
    """A digest of JSON ``values`` for an identity: 16 hexadecimal digits.

    Empty objects do not count, at any depth. A configuration block dumped without its default
    values is one while nothing in it is set, so an optional key that a later version adds leaves
    the digest as it is until someone sets it.
    """

    def pruned(value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        kept = {key: pruned(item) for key, item in value.items()}
        return {key: item for key, item in kept.items() if item != {}}

    text = json.dumps(pruned(values), sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _checksum(body: Mapping[str, Any]) -> str:
    """SHA-256 of ``body`` as canonical JSON."""
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()


def _short(values: Mapping[str, Any], key: str) -> str:
    text = json.dumps(values[key]) if key in values else "absent"
    return text if len(text) <= 120 else text[:117] + "..."


def _sync_directory(directory: Path) -> None:
    """Flush a rename to the storage device where the file system can; never an error, since
    the rename is done."""
    try:
        handle = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(handle)
        finally:
            os.close(handle)
    except OSError:
        pass
