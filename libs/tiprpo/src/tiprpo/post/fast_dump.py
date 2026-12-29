"""Raw binary run dumps: :class:`FastDumpManager` (mesh) and :class:`VoxelFieldDumper` (voxel).

One ``.bin`` per field per step plus a JSON ``meta`` sidecar; files are written
atomically (tmp + ``os.replace``) on an optional bounded-queue writer thread.
"""

import atexit
import copy
import json
import math
import os
import queue
import shutil
import threading
from collections.abc import Iterable, Mapping
from functools import partial
from operator import index
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast

import numpy as np

from tiprpo.post._fast_dump_append import MESH_FILES, field_name, load_manifest, present


def _ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def _atomic_to_file(path: Path, arr: np.ndarray):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        arr.tofile(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _atomic_write_bytes(path: Path, data: bytes):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _atomic_write_json(path: Path, obj: dict, indent: int | None = None):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=indent)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class _AsyncWriteWorker:
    """Single FIFO writer thread; ``submit`` blocks when the queue is full.

    The first job that fails ends the writing. The jobs behind it are dropped, because a later
    one may declare the files of the failed one complete, and every later ``submit`` raises.
    ``wait`` and ``close`` raise the failure only if no call has raised it yet.

    The thread is a daemon. The interpreter joins other threads before it runs the ``atexit``
    calls, so a program that never closed its writer would wait for ever; as a daemon the
    thread still runs when ``close`` drains the queue from ``atexit``.
    """

    def __init__(self, buffer_size: int = 3, name: str = "dump-writer"):
        self.q: queue.Queue = queue.Queue(maxsize=int(buffer_size))
        self._error: BaseException | None = None
        self._raised = False
        self._active = True
        self.thread = threading.Thread(target=self._run, daemon=True, name=name)
        self.thread.start()

    def _run(self):
        while self._active or not self.q.empty():
            try:
                job = self.q.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                if self._error is None:
                    job()
            except BaseException as exc:
                self._error = exc
            finally:
                self.q.task_done()

    def submit(self, job) -> None:
        """Enqueue ``job``; blocks while the bounded queue is full, raises after a failure."""
        self.raise_failure()
        if not self._active:
            raise RuntimeError("async dump writer is closed")
        self.q.put(job)

    def wait(self) -> None:
        """Block until every enqueued job has been processed."""
        self.q.join()
        self.raise_pending()

    def close(self) -> None:
        """Drain the queue, stop and join the writer thread."""
        if self._active:
            self.q.join()
            self._active = False
            if self.thread.is_alive():
                self.thread.join()
        self.raise_pending()

    def raise_pending(self) -> None:
        """Raise the failure of a job unless a call has raised it before."""
        if not self._raised:
            self.raise_failure()

    def raise_failure(self) -> None:
        """Raise the failure of a job, if there is one."""
        if self._error is not None:
            self._raised = True
            raise RuntimeError(
                "async dump writer failed; see the chained exception"
            ) from self._error


def _close_after(dumper: Any, error: BaseException | None) -> None:
    """Close ``dumper`` at the end of its ``with`` block. An ``error`` that ends the block is not
    replaced by a failed write, which becomes a note on it."""
    try:
        dumper.close()
    except Exception as failure:
        if error is None:
            raise
        error.add_note(f"Closing the dump failed too: {failure.__cause__ or failure!r}")


QUADRATURE_KEYS = ("points", "weights", "N", "dN")
#: Where the values of a mesh field live, as ``location`` of its record in a step's
#: ``meta.json``: one row per node, per element, or per element and integration point.
FIELD_LOCATIONS = ("node", "element", "point")


def location_problem(location: str, shape: tuple[int, ...], manifest: Mapping[str, Any]) -> str:
    """Why a field of ``shape`` cannot live at ``location`` of the mesh of ``manifest``; empty
    when it can, or when the mesh is not written yet."""
    if location not in FIELD_LOCATIONS:
        return f"location {location!r} is none of {', '.join(FIELD_LOCATIONS)}"
    if not manifest.get("mesh_written"):
        return ""
    rows = int(manifest["Np"] if location == "node" else manifest["Ne"])
    if not shape or shape[0] != rows:
        return f"a field of the {location}s has {rows} rows, not shape {tuple(shape)}"
    if location == "point" and (len(shape) < 2 or shape[1] != int(manifest["nGP"])):
        return f"a field of the points has shape (Ne, nGP={manifest['nGP']}, ...), not {shape}"
    return ""


def quadrature_record(quadrature: Mapping[str, Any], n_gp: int) -> dict[str, list]:
    """The point rule of the element as plain lists for ``manifest.json``.

    ``quadrature`` holds ``points [q][3]``, ``weights [q]``, ``N [q][a]`` and ``dN [q][a][3]``
    in the order the dumped per-point fields use. ``ValueError`` when a key is missing, a
    shape does not fit or a value is not finite.
    """
    missing = [key for key in QUADRATURE_KEYS if key not in quadrature]
    if missing:
        raise ValueError(f"quadrature is missing {', '.join(missing)}")
    arrays = {key: np.asarray(quadrature[key], dtype=np.float64) for key in QUADRATURE_KEYS}
    n_nodes = arrays["N"].shape[1] if arrays["N"].ndim == 2 else -1
    shapes = {"points": (n_gp, 3), "weights": (n_gp,), "N": (n_gp, n_nodes),
              "dN": (n_gp, n_nodes, 3)}  # fmt: skip
    for key, shape in shapes.items():
        if arrays[key].shape != shape or n_nodes <= 0:
            raise ValueError(
                f"quadrature {key} has shape {arrays[key].shape}, expected {shape} for nGP={n_gp}"
            )
        if not np.all(np.isfinite(arrays[key])):
            raise ValueError(f"quadrature {key} has a value that is not finite")
    return {key: arrays[key].tolist() for key in QUADRATURE_KEYS}


def _materialize(value: Any) -> np.ndarray:
    """Copy ``value`` to a private contiguous ndarray on the caller (sim) thread."""
    arr = value.to_numpy() if hasattr(value, "to_numpy") else np.asarray(value)
    return np.ascontiguousarray(arr).copy()


class FastDumpManager:
    """Stream raw mesh-run dumps: mesh once (``X0/conn/types.bin``), then per-step fields.

    Layout: ``manifest.json`` at the root, ``step_<step:06d>/<name>.bin`` + ``meta.json``.
    With ``append_existing=True``, reopen a validated run on the same mesh and add
    only later steps. ``replace_from`` is for a run resumed from a checkpoint: steps from that
    number on, left by the run it continues, may be written again. Each is replaced when its new
    version is complete; those not written again stay. Writers do not coordinate: only one should
    write a directory at a time.

    ``quadrature`` (see :func:`quadrature_record`) records the element's own point rule in the
    manifest, for an element whose points are not the built-in ones of its node count; the
    converter then places each per-point value at its own point. ``keep`` names files and
    folders at the root that clearing a previous dump in the same directory must not delete, such
    as those a run wrote before its first output.

    The manifest lists a step only when all its files are written. A failed write ends the
    output, and nothing is written after it. Without ``use_async`` the call that writes raises
    the failure; with it the next call does (``begin_step``, ``dump_field``, ``end_step``,
    ``wait`` or ``close``).

    See lesson L20261111-e5ey.
    """

    def __init__(
        self,
        dump_dir: str | Path,
        nGP: int = 8,
        use_async: bool = True,
        buffer_size: int = 3,
        delete_existing: bool = True,
        append_existing: bool = False,
        quadrature: Mapping[str, Any] | None = None,
        keep: Iterable[str] = (),
        replace_from: int | None = None,
    ):
        if replace_from is not None and not append_existing:
            raise ValueError("replace_from requires append_existing=True")
        if append_existing:
            if delete_existing:
                raise ValueError("Raw output append requires delete_existing=False")
            try:
                n_gp = index(nGP)
            except TypeError as exc:
                raise ValueError("Raw output append nGP must be a positive integer") from exc
            if isinstance(nGP, (bool, np.bool_)) or n_gp <= 0:
                raise ValueError("Raw output append nGP must be a positive integer")
        else:
            n_gp = int(nGP)
        record = None if quadrature is None else quadrature_record(quadrature, n_gp)
        kept = frozenset(keep)
        self.root = Path(dump_dir)
        _ensure_dir(self.root)
        self.manifest_path = self.root / "manifest.json"
        self.m: dict[str, Any] = {
            "Np": None,
            "Ne": None,
            "nverts": None,
            "nGP": n_gp,
            "mesh_written": False,
            "steps": [],
            "format": "raw-f32-le",
            "version": 1,
        }
        if record is not None:
            self.m["quadrature"] = record
        self._append = append_existing
        self._replace_from = replace_from
        self._open = False
        self._append_fields: dict[str, np.ndarray] | None = None
        self._append_mesh_ready = False
        self._append_last_step = -1
        self._append_failed = False
        self._write_failed = False
        self.use_async = use_async
        self._worker: _AsyncWriteWorker | None = None
        self.q: queue.Queue | None = None
        self.th: threading.Thread | None = None
        self.active = False
        self._step_meta: dict[str, Any] = {}

        self._open = True
        try:
            if append_existing:
                existing = load_manifest(self.root, n_gp, replace_from)
                if existing is not None:
                    if existing.get("quadrature") != record:
                        raise ValueError(
                            f"Current quadrature differs from the existing raw output: {self.root}"
                        )
                    self.m = existing
                    self._append_last_step = max(
                        (step for step in self.m["steps"] if not self._may_replace(step)),
                        default=-1,
                    )
            elif delete_existing and self.manifest_path.exists():
                print(f"Deleting existing files in dump directory {self.root}")
                for entry in self.root.iterdir():
                    if entry.name in kept:
                        continue
                    if entry.is_file():
                        entry.unlink()
                    elif entry.is_dir():
                        shutil.rmtree(entry)
            elif self.manifest_path.exists():
                raise ValueError(
                    "The output folder is not empty. Please empty the folder or set delete_existing=True"
                )
            if use_async:
                self._worker = _AsyncWriteWorker(buffer_size=buffer_size)
                self.q = self._worker.q
                self.th = self._worker.thread
                self.active = True
            if not self._append:
                self._save_manifest_sync()
        except BaseException:
            self.close()
            raise
        atexit.register(self.close)

    def _may_replace(self, step: int) -> bool:
        """Whether an existing ``step`` may be written again (see ``replace_from``)."""
        return self._replace_from is not None and step >= self._replace_from

    def _require_open(self) -> None:
        if not self._open:
            raise RuntimeError("Raw output writer is closed")

    def write_mesh_once(
        self, X0: np.ndarray, conn: np.ndarray, types: np.ndarray | None = None, assume_hex20=True
    ):
        """Write the mesh once: points, connectivity and the VTK cell type of every element.

        Without ``types`` an 8-node cell is taken for a hexahedron (12) and a 20-node one for
        a quadratic hexahedron (25, with ``assume_hex20``); any other node count raises
        ``ValueError``, since a 6-node wedge or a 4- or 10-node tetrahedron would be written
        with the wrong cell.
        """
        self._require_open()
        if self.m["mesh_written"] and (not self._append or self._append_mesh_ready):
            return
        X0 = self._np32(X0, expect_last=3)
        conn = self._np_i32(conn)
        Ne, nverts = conn.shape
        if types is None:
            tcode = {8: 12, 20: 25 if assume_hex20 else None}.get(int(nverts))
            if tcode is None:
                raise ValueError(
                    f"write_mesh_once needs the VTK cell types of {nverts}-node cells; only 8- "
                    "and 20-node hexahedra are assumed without them"
                )
            types = np.full(Ne, tcode, dtype=np.uint8)
        else:
            types = np.asarray(types).astype(np.uint8, copy=False)

        if self._append:
            self._prepare_append_mesh(X0, conn, types)
            return

        self._dump_raw(self.root / "X0.bin", X0)
        self._dump_raw(self.root / "conn.bin", conn)
        self._dump_raw(self.root / "types.bin", types)

        self.m.update(
            {"Np": int(X0.shape[0]), "Ne": int(Ne), "nverts": int(nverts), "mesh_written": True}
        )
        # Behind the mesh files, which may still be queued.
        self._dump_json(self.manifest_path, self.m, indent=2)

    def _prepare_append_mesh(
        self, positions: np.ndarray, connectivity: np.ndarray, types: np.ndarray
    ) -> None:
        if (
            positions.ndim != 2
            or positions.shape[1] != 3
            or len(positions) == 0
            or connectivity.ndim != 2
            or min(connectivity.shape) == 0
            or types.shape != (len(connectivity),)
        ):
            raise ValueError("Invalid mesh shape for raw output append")
        mesh = {"Np": len(positions), "Ne": len(connectivity), "nverts": connectivity.shape[1]}
        arrays = dict(zip(MESH_FILES, (positions, connectivity, types), strict=True))
        if self.m["mesh_written"]:
            if any(self.m[key] != value for key, value in mesh.items()) or any(
                (self.root / name).read_bytes() != array.tobytes() for name, array in arrays.items()
            ):
                raise ValueError(f"Current mesh differs from the existing raw output: {self.root}")
        else:
            written: list[Path] = []
            updated = {**self.m, **mesh, "mesh_written": True}
            try:
                with TemporaryDirectory(prefix=".fast-dump-mesh-", dir=self.root) as directory:
                    staging = Path(directory)
                    for name, array in arrays.items():
                        _atomic_to_file(staging / name, array)
                    for name in arrays:
                        path = self.root / name
                        if present(path):
                            raise ValueError(f"Raw mesh file already exists: {path}")
                        (staging / name).rename(path)
                        written.append(path)
                self._write_append_manifest(updated)
            except BaseException:
                if not present(self.manifest_path):
                    for path in written:
                        path.unlink()
                raise
            self.m = updated
        self._append_mesh_ready = True

    def begin_step(self, step: int, *, time: float | None = None, dt: float | None = None):
        self._require_open()
        if self._append:
            try:
                number = index(step)
            except TypeError as exc:
                raise ValueError("Raw output append step must be an integer") from exc
            if isinstance(step, (bool, np.bool_)):
                raise ValueError("Raw output append step must be an integer")
            directory = self.root / f"step_{number:06d}"
            if not self._append_mesh_ready:
                raise RuntimeError("Validate the mesh before appending raw output")
            if self._append_failed:
                raise RuntimeError("A previous raw output append failed")
            if self._append_fields is not None:
                raise RuntimeError("Finish the current raw output step before opening another")
            if number <= self._append_last_step or (
                present(directory) and not self._may_replace(number)
            ):
                raise ValueError(f"Raw output append needs a new later step: {directory}")
            if time is not None and not math.isfinite(time):
                raise ValueError("Raw output step time must be finite")
            if dt is not None and (not math.isfinite(dt) or dt <= 0.0):
                raise ValueError("Raw output step dt must be finite and positive")
            self._append_fields = {}
        else:
            self._raise_failed_write()
            number = int(step)
            directory = self.root / f"step_{step:06d}"
            _ensure_dir(directory)
        self._step = number
        self._step_dir = directory
        self._step_meta = {"fields": {}, "step": number}
        if time is not None:
            self._step_meta["time"] = float(time)
        if dt is not None:
            self._step_meta["dt"] = float(dt)

    def dump_field(
        self, field: np.ndarray, name: str, enforce_f32=True, location: str | None = None
    ):
        """Write ``field`` under ``name`` in the open step.

        ``location`` (one of :data:`FIELD_LOCATIONS`) records whether its rows are the nodes,
        the elements or the elements' integration points, which the shape alone does not tell
        when there are as many nodes as elements or as many points as tensor components.
        ``ValueError`` when the shape does not fit it. Without it the record has none, and a
        reader guesses from the shape, as for dumps written before the record existed.
        """
        self._require_open()
        arr = field.to_numpy() if hasattr(field, "to_numpy") else np.asarray(field)
        if enforce_f32 and arr.dtype.kind == "f":
            arr = arr.astype(np.float32, copy=False)
        if self._append and (
            self._append_fields is None or not field_name(name) or arr.dtype.kind not in "biufc"
        ):
            raise ValueError(f"Invalid field for raw output append: {name!r}")
        record: dict[str, Any] = {"shape": list(arr.shape), "dtype": str(arr.dtype)}
        if location is not None:
            problem = location_problem(location, arr.shape, self.m)
            if problem:
                raise ValueError(f"field {name!r}: {problem}")
            record["location"] = location
        fields_meta = cast(dict[str, Any], self._step_meta["fields"])
        fields_meta[name] = record
        if self._append_fields is not None:
            self._append_fields[name] = np.ascontiguousarray(arr).copy()
        else:
            self._dump_raw(self._step_dir / f"{name}.bin", arr)

    def end_step(self):
        self._require_open()
        if self._append:
            if self._append_fields is None:
                raise RuntimeError("Open a raw output step before publishing it")
            publish = partial(
                self._publish_append_step, self._step_dir, self._step_meta, self._append_fields
            )
            if self._worker is None:
                publish()
            else:
                self._worker.submit(publish)
            self._append_last_step = self._step
            self._append_fields = None
            return
        self._dump_json(self._step_dir / "meta.json", self._step_meta)
        if self._step not in self.m["steps"]:
            self.m["steps"].append(self._step)
            self.m["steps"].sort()
        self._dump_json(self.manifest_path, self.m)

    def _write_append_manifest(self, manifest: dict[str, Any]) -> None:
        with TemporaryDirectory(prefix=".fast-dump-manifest-", dir=self.root) as directory:
            staged = Path(directory) / "manifest.json"
            _atomic_write_json(staged, manifest, indent=2)
            staged.replace(self.manifest_path)

    def _publish_append_step(
        self, path: Path, meta: dict[str, Any], fields: dict[str, np.ndarray]
    ) -> None:
        if self._append_failed:
            return
        published = False
        # Holds the step this one replaces until the new one is listed in the manifest.
        with TemporaryDirectory(prefix=".fast-dump-replaced-", dir=self.root) as holder:
            replaced = Path(holder) / path.name
            try:
                with TemporaryDirectory(prefix=".fast-dump-step-", dir=self.root) as directory:
                    staging = Path(directory)
                    for name, data in fields.items():
                        _atomic_to_file(staging / f"{name}.bin", data)
                    _atomic_write_json(staging / "meta.json", meta)
                    if present(path):
                        if not self._may_replace(meta["step"]):
                            raise ValueError(f"Raw output step already exists: {path}")
                        path.rename(replaced)
                    staging.rename(path)
                    published = True
                updated = {**self.m, "steps": sorted({*self.m["steps"], meta["step"]})}
                self._write_append_manifest(updated)
            except BaseException:
                self._append_failed = True
                if published and self._append_manifest_matches(self.m):
                    shutil.rmtree(path)
                if present(replaced) and not present(path):
                    replaced.rename(path)
                raise
        self.m = updated

    def _append_manifest_matches(self, expected: dict[str, Any]) -> bool:
        try:
            return json.loads(self.manifest_path.read_text()) == expected
        except (OSError, ValueError):
            return False

    @staticmethod
    def load_field(step_dir: str | Path, name: str, meta: dict):
        step_dir = Path(step_dir)
        spec = meta["fields"][name]
        shp = tuple(spec["shape"])
        dt = np.dtype(spec["dtype"])
        buf = np.fromfile(step_dir / f"{name}.bin", dtype=dt)
        return buf.reshape(shp)

    def _dump_raw(self, path: str | Path, arr: np.ndarray):
        path = Path(path)
        # Copy so the queued job never aliases the Taichi backing store.
        safe = np.ascontiguousarray(arr).copy()
        self._put(lambda: _atomic_to_file(path, safe))

    def _dump_json(self, path: str | Path, obj: dict, indent: int | None = None):
        path = Path(path)
        # The caller goes on changing ``obj`` (the list of steps grows) while the job is queued.
        snapshot = copy.deepcopy(obj)
        self._put(lambda: _atomic_write_json(path, snapshot, indent=indent))

    def _put(self, job):
        """Queue the write ``job``, or run it without a worker; raise after a failed write."""
        self._raise_failed_write()
        if self._worker is not None:
            self._worker.submit(job)
            return
        try:
            job()
        except BaseException:
            self._write_failed = True
            raise

    def _raise_failed_write(self):
        if self._worker is not None:
            self._worker.raise_failure()
        elif self._write_failed:
            raise RuntimeError("an earlier write of this dump failed; nothing more is written")

    def wait(self):
        if self.use_async and self._worker:
            self._worker.wait()

    def close(self):
        try:
            if self.use_async and self.active:
                assert self._worker is not None
                self._worker.close()
        finally:
            self.active = False
            self._open = False
            atexit.unregister(self.close)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        _close_after(self, exc)

    def _save_manifest_sync(self):
        _atomic_write_json(self.manifest_path, self.m, indent=2)

    @staticmethod
    def _np32(a, expect_last=None):
        a = a.to_numpy() if hasattr(a, "to_numpy") else np.asarray(a)
        if expect_last is not None and (a.ndim == 2 and a.shape[1] != expect_last):
            raise ValueError(f"expected last dim {expect_last}, got {a.shape}")
        return a.astype(np.float32, copy=False)

    @staticmethod
    def _np_i32(a):
        a = a.to_numpy() if hasattr(a, "to_numpy") else np.asarray(a)
        return a.astype(np.int32, copy=False)


class VoxelFieldDumper:
    """Stream dense voxel fields, one raw ``.bin`` per field per step, native dtype kept.

    Layout: ``<root>/t000/<name>.bin`` + ``meta.json`` (``{step, time, codec, fields}``);
    :meth:`write_once` singles go to ``<root>/<name>.bin`` + ``<name>.meta.json``.
    ``meta.json`` is queued after the payloads and dropped when one of them fails, so its
    presence marks the step complete. ``codec='blosc-zstd'`` compresses on the worker thread.
    """

    FORMAT = "raw-voxel-v1"
    _CODECS = ("blosc-zstd",)

    def __init__(
        self,
        dump_dir: str | Path,
        *,
        use_async: bool = True,
        buffer_size: int = 3,
        codec: str | None = None,
        codec_level: int = 5,
        step_dir_fmt: str = "t{step:03d}",
    ):
        self.root = Path(dump_dir)
        _ensure_dir(self.root)
        self.step_dir_fmt = step_dir_fmt
        if codec is not None and codec not in self._CODECS:
            raise ValueError(f"codec must be one of {self._CODECS} or None, got {codec!r}")
        self.codec = codec
        self.codec_level = int(codec_level)
        self._blosc = None
        if codec == "blosc-zstd":
            try:
                from numcodecs import Blosc
            except ImportError as exc:  # pragma: no cover
                raise ImportError(
                    "codec='blosc-zstd' requires numcodecs (installed with the "
                    "workspace zarr stack); use codec=None for raw output."
                ) from exc
            self._blosc = Blosc(cname="zstd", clevel=self.codec_level, shuffle=Blosc.SHUFFLE)
        self.use_async = use_async
        self._worker: _AsyncWriteWorker | None = None
        self._once_written: set[str] = set()
        if use_async:
            self._worker = _AsyncWriteWorker(buffer_size=buffer_size, name="voxel-dump-writer")
            atexit.register(self.close)

    def write_step(
        self,
        step: int,
        fields: dict[str, Any],
        *,
        time: float | None = None,
    ) -> Path:
        """Dump ``{name: array or Taichi field}`` for ``step``; return the step directory."""
        step = int(step)
        step_dir = self.root / self.step_dir_fmt.format(step=step)
        _ensure_dir(step_dir)
        meta: dict[str, Any] = {
            "format": self.FORMAT,
            "version": 1,
            "step": step,
            "codec": self._codec_meta(),
            "fields": {},
        }
        if time is not None:
            meta["time"] = float(time)
        staged: list[tuple[Path, np.ndarray]] = []
        for name, value in fields.items():
            arr = _materialize(value)
            meta["fields"][name] = {
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
                "order": "C",
            }
            staged.append((step_dir / f"{name}.bin", arr))
        for path, arr in staged:
            self._put_array(path, arr)
        self._put_json(step_dir / "meta.json", meta)
        return step_dir

    def write_once(self, name: str, value: Any) -> bool:
        """Write a step-independent field once; ``False`` if already written."""
        meta_path = self.root / f"{name}.meta.json"
        if name in self._once_written or meta_path.exists():
            self._once_written.add(name)
            return False
        arr = _materialize(value)
        meta = {
            "format": self.FORMAT,
            "version": 1,
            "codec": self._codec_meta(),
            "fields": {name: {"shape": list(arr.shape), "dtype": str(arr.dtype), "order": "C"}},
        }
        self._put_array(self.root / f"{name}.bin", arr)
        self._put_json(meta_path, meta)
        self._once_written.add(name)
        return True

    def wait(self):
        if self._worker is not None:
            self._worker.wait()

    def close(self):
        """Drain the queue and join the writer thread; surfaces worker errors."""
        if self._worker is not None:
            self._worker.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        _close_after(self, exc)

    @staticmethod
    def load_step(step_dir: str | Path, field: str | None = None):
        """Return ``{name: ndarray}`` for a step, or the single array when ``field`` is given."""
        step_dir = Path(step_dir)
        with open(step_dir / "meta.json") as f:
            meta = json.load(f)
        names = [field] if field is not None else list(meta["fields"])
        out = {
            name: VoxelFieldDumper._decode_field(step_dir / f"{name}.bin", meta, name)
            for name in names
        }
        return out[field] if field is not None else out

    @staticmethod
    def load_once(root: str | Path, name: str) -> np.ndarray:
        """Read back a :meth:`write_once` field from the dump root."""
        root = Path(root)
        with open(root / f"{name}.meta.json") as f:
            meta = json.load(f)
        return VoxelFieldDumper._decode_field(root / f"{name}.bin", meta, name)

    def _codec_meta(self) -> dict[str, Any] | None:
        if self._blosc is None:
            return None
        return {
            "name": "blosc",
            "cname": "zstd",
            "clevel": self.codec_level,
            "shuffle": "byte",
        }

    def _put_array(self, path: Path, arr: np.ndarray):
        blosc = self._blosc
        if self._worker is not None:
            if blosc is not None:
                self._worker.submit(lambda: _atomic_write_bytes(path, blosc.encode(arr)))
            else:
                self._worker.submit(lambda: _atomic_to_file(path, arr))
        elif blosc is not None:
            _atomic_write_bytes(path, blosc.encode(arr))
        else:
            _atomic_to_file(path, arr)

    def _put_json(self, path: Path, obj: dict):
        if self._worker is not None:
            self._worker.submit(lambda: _atomic_write_json(path, obj))
        else:
            _atomic_write_json(path, obj)

    @staticmethod
    def _decode_field(bin_path: Path, meta: dict, name: str) -> np.ndarray:
        spec = meta["fields"][name]
        dtype = np.dtype(spec["dtype"])
        shape = tuple(spec["shape"])
        raw = bin_path.read_bytes()
        codec = meta.get("codec")
        if codec is not None:
            if codec.get("name") != "blosc":
                raise ValueError(f"unsupported codec in {bin_path.parent / 'meta.json'}: {codec}")
            from numcodecs import Blosc

            raw = Blosc().decode(raw)
        return np.frombuffer(raw, dtype=dtype).reshape(shape).copy()
