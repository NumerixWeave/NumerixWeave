"""Self-test of the device transport against the host transport, on real ranks.

::

    torchrun --standalone --nproc_per_node=2 -m tidist.selftest [--mask permuted|isolated]
        [--fence stream|sync|both] [--sizes 128,640,1280] [--repeat 20] [--out summary.json]

Every rank binds its GPU (:func:`tidist.device.bind_from_environment`), initialises Taichi on
CUDA, joins one process group and builds the host transport over gloo, which is the
reference, and the ``nccl`` transport once per fence mode. Then:

1. **Halo planes.** Slab fields of several shapes, dtypes and component counts, periodic and
   open, with and without the debug sequence word, are filled from global indices with every
   ghost plane poisoned, refreshed through each transport for several trials (new values
   each trial, the same buffers), and read back. Each result must equal the analytic ghost
   values bit for bit, poisoned planes included, and equal the host transport's result.
2. **Interface rows.** A row schedule with out-of-order rows is refreshed and assembled; the
   results must equal the host transport's bit for bit, and the refresh the analytic values.
3. **Ordering.** On one large slab, a Taichi kernel changes the owned planes, the schedule
   refreshes, and a second kernel adds the ghost planes into an accumulator, for many rounds
   without any host synchronisation in between. A transfer that read a send buffer before
   the pack kernel finished, or an unpack that ran before the transfer landed, leaves a
   wrong sum. This is the check of the ``stream`` fence mode.
4. **Timing.** For each plane size, the median and minimum seconds of one refresh (until the
   device is idle), per transport, and the per-phase breakdown of :mod:`tidist.profile`
   (``sync`` mode).

Rank 0 prints one JSON summary (every rank's report) and writes it to ``--out`` if given,
once the reports are gathered and before the transports close, so a teardown that hangs
(an NCCL group that does not destroy) cannot lose a result. The exit status is 0 when every
check passed on every rank. ``--device cpu`` runs the same suite
with CPU tensors over gloo, without a GPU. ``--mask isolated`` narrows
``CUDA_VISIBLE_DEVICES`` to the rank's own GPU before binding (cgroup-style isolation);
``permuted`` (default) rotates the full list so the rank's GPU comes first.

The rendezvous is torchrun's ``env://``; ``--init-method`` (or ``NW_TIDIST_INIT_METHOD``)
gives another, for example ``file:///shared/dir/store``. Nothing here submits a job.
"""

# No `from __future__ import annotations`: Taichi 1.7.4 reads kernel annotations at runtime.

import argparse
import json
import os
import platform
import statistics
import sys
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import taichi as ti

from .device import bind_from_environment
from .partition import SlabPartition
from .profile import device_sync
from .schedule import ScheduleError, ScheduleFactory

__all__ = ["main", "run"]

#: (name, transverse shape, components, dtype, periodic, check) of the halo-plane cases.
SLAB_CASES = (
    ("3d_f64_periodic", (6, 5), (), "float64", True, False),
    ("3d_vec3_f32_open_checked", (4, 3), (3,), "float32", False, True),
    ("2d_f64_open", (7,), (), "float64", False, False),
    ("3d_i32_periodic_checked", (5, 4), (), "int32", True, True),
    ("3d_mat2x2_f64_periodic", (3, 2), (2, 2), "float64", True, False),
    ("3d_f64_large_periodic", (192, 160), (), "float64", True, False),
)
#: (name, components, dtype, check) of the interface-row cases.
ROW_CASES = (
    ("rows_f64", (), "float64", False),
    ("rows_vec2_f32_checked", (2,), "float32", True),
)
ORDER_PLANE = (256, 256)
ORDER_ROUNDS = 24
_MODULUS = 2_000_003
_TI_DTYPES = {"float64": ti.f64, "float32": ti.f32, "int32": ti.i32}


def _poison(dtype: np.dtype) -> Any:
    return np.nan if dtype.kind == "f" else np.iinfo(dtype).min


def _global_values(shape: tuple[int, ...], dtype: np.dtype, trial: int) -> np.ndarray:
    """A global array whose every element names its own global index and the trial."""
    index = np.arange(int(np.prod(shape)), dtype=np.int64).reshape(shape)
    values = (index * 7919 + trial * 104729) % _MODULUS
    if dtype.kind == "f":
        return (values.astype(np.float64) + 0.25).astype(dtype)
    return values.astype(dtype)


def _make_field(storage: tuple[int, ...], components: tuple[int, ...], dtype: str) -> Any:
    ti_dtype = _TI_DTYPES[dtype]
    if not components:
        return ti.field(ti_dtype, shape=storage)
    if len(components) == 1:
        return ti.Vector.field(components[0], ti_dtype, shape=storage)
    return ti.Matrix.field(components[0], components[1], ti_dtype, shape=storage)


def _storage_arrays(
    partition: SlabPartition, rank: int, components: tuple[int, ...], dtype: np.dtype, trial: int
) -> tuple[np.ndarray, np.ndarray]:
    """The initial storage (owned planes set, everything else poisoned) and the expected one
    after a refresh, as arrays of shape ``(*storage_shape, *components)``."""
    full = _global_values((*partition.shape, *components), dtype, trial)
    storage = np.full((*partition.storage_shape, *components), _poison(dtype), dtype=dtype)
    h = partition.halo
    start, stop = partition.owned_range(rank)
    storage[h : h + stop - start] = full[start:stop]
    expected = storage.copy()
    n = partition.extent
    for side, ghost in ((-1, slice(0, h)), (1, slice(h + stop - start, 2 * h + stop - start))):
        if partition.neighbor(rank, side) is None:
            continue
        planes = np.arange(start - h, start) if side < 0 else np.arange(stop, stop + h)
        expected[ghost] = full[planes % n]
    return storage, expected


def _check_slabs(factories: dict[str, ScheduleFactory], rank: int, size: int, trials: int) -> dict:
    out: dict[str, Any] = {}
    for name, transverse, components, dtype_name, periodic, check in SLAB_CASES:
        dtype = np.dtype(dtype_name)
        partition = SlabPartition((3 * size + 1, *transverse), size, periodic=periodic)
        field = _make_field(partition.storage_shape, components, dtype_name)
        failures: list[str] = []
        results: dict[str, list[bytes]] = {}
        for label, factory in factories.items():
            schedule = factory.slab(
                partition, components=components, dtype=dtype, check=check, label=name
            )
            results[label] = []
            try:
                for trial in range(trials):
                    initial, expected = _storage_arrays(partition, rank, components, dtype, trial)
                    field.from_numpy(initial)
                    schedule.refresh(field)
                    got = field.to_numpy()
                    results[label].append(got.tobytes())
                    if got.tobytes() != expected.tobytes():
                        failures.append(
                            f"{label}, trial {trial}: ghost planes differ from analytic"
                        )
            except ScheduleError as exc:
                failures.append(f"{label}: {type(exc).__name__}: {exc}")
        out[name] = _verdict(results, failures)
    return out


def _verdict(results: dict[str, list[bytes]], failures: list[str]) -> dict[str, Any]:
    """Compare every transport's results with the host transport's; the check's record.

    A sequence-word mismatch (``ScheduleError``) is raised after the exchange has completed on
    both ends, so the ranks stay in step and the next case can run.
    """
    host = results.pop("host")
    for label, values in results.items():
        if values != host:
            failures.append(f"{label}: differs from the host transport")
    return {"ok": not failures, "failures": failures[:8]}


def _row_layout(rank: int, size: int) -> dict[str, Any]:
    """Five owned rows per rank; rows 5, 6 ghost the next rank's rows 1, 0 (out of order)."""
    nxt, prev = (rank + 1) % size, (rank - 1) % size
    gids = [rank * 5 + i for i in range(5)] + [nxt * 5 + 1, nxt * 5 + 0]
    return {
        "gids": np.array(gids, dtype=np.int64),
        "owned": {prev: [1, 0]},
        "ghosts": {nxt: [5, 6]},
    }


def _check_rows(factories: dict[str, ScheduleFactory], rank: int, size: int, trials: int) -> dict:
    out: dict[str, Any] = {}
    if size < 2:
        return out
    layout = _row_layout(rank, size)
    gids = layout["gids"]
    for name, components, dtype_name, check in ROW_CASES:
        dtype = np.dtype(dtype_name)
        field = _make_field((len(gids),), components, dtype_name)
        failures: list[str] = []
        results: dict[str, list[bytes]] = {}
        for label, factory in factories.items():
            schedule = factory.rows(
                len(gids),
                layout["owned"],
                layout["ghosts"],
                global_ids=gids,
                components=components,
                dtype=dtype,
                check=check,
                label=name,
            )
            results[label] = []
            try:
                for trial in range(trials):
                    values = _global_values((5 * size, *components), dtype, trial)[gids]
                    start = values.copy()
                    start[5:] = _poison(dtype)
                    field.from_numpy(start)
                    schedule.refresh(field)
                    refreshed = field.to_numpy()
                    if refreshed.tobytes() != values.tobytes():
                        failures.append(f"{label}, trial {trial}: refreshed rows differ")
                    field.from_numpy(values)
                    schedule.assemble(field)
                    results[label].append(refreshed.tobytes() + field.to_numpy().tobytes())
            except ScheduleError as exc:
                failures.append(f"{label}: {type(exc).__name__}: {exc}")
        out[name] = _verdict(results, failures)
    return out


@ti.kernel
def _bump_owned(field: ti.template(), lo: ti.i32, hi: ti.i32, delta: ti.f64):
    for I in ti.grouped(field):
        if I[0] >= lo and I[0] < hi:
            field[I] += delta


@ti.kernel
def _accumulate_outside(field: ti.template(), acc: ti.template(), lo: ti.i32, hi: ti.i32):
    for I in ti.grouped(field):
        if I[0] < lo or I[0] >= hi:
            acc[I] += field[I]


def _check_ordering(factories: dict[str, ScheduleFactory], rank: int, size: int) -> dict:
    """Bump, refresh, accumulate the ghosts, ``ORDER_ROUNDS`` times without a host sync."""
    partition = SlabPartition((4 * size, *ORDER_PLANE), size, periodic=True)
    dtype = np.dtype(np.float64)
    h = partition.halo
    start, stop = partition.owned_range(rank)
    lo, hi = h, h + stop - start
    field = _make_field(partition.storage_shape, (), "float64")
    acc = _make_field(partition.storage_shape, (), "float64")
    initial, expected_ghosts = _storage_arrays(partition, rank, (), dtype, 0)
    ghost = np.zeros(partition.storage_shape, dtype=bool)
    ghost[:lo] = True
    ghost[hi : hi + h] = True
    want = np.zeros(partition.storage_shape)
    for k in range(ORDER_ROUNDS):
        bumped = np.where(ghost, expected_ghosts + (k + 1) * (k + 2) / 2.0, 0.0)
        want = want + bumped
    out: dict[str, Any] = {}
    for label, factory in factories.items():
        schedule = factory.slab(partition, dtype=dtype, label="ordering")
        field.from_numpy(initial)
        acc.fill(0.0)
        ti.sync()
        for k in range(ORDER_ROUNDS):
            _bump_owned(field, lo, hi, float(k + 1))
            schedule.refresh(field)
            _accumulate_outside(field, acc, lo, hi)
        got = acc.to_numpy()
        ok = bool(np.array_equal(got[ghost], want[ghost]))
        out[label] = {"ok": ok, "rounds": ORDER_ROUNDS, "plane": list(ORDER_PLANE)}
    return out


def _time_refresh(
    factories: dict[str, ScheduleFactory],
    profiled: dict[str, ScheduleFactory],
    size: int,
    edges: tuple[int, ...],
    repeat: int,
) -> list[dict[str, Any]]:
    rows = []
    for edge in edges:
        partition = SlabPartition((4 * size, edge, edge), size, periodic=True)
        field = _make_field(partition.storage_shape, (), "float64")
        field.fill(1.0)
        plane_bytes = edge * edge * 8
        entry: dict[str, Any] = {"plane": [edge, edge], "bytes_per_message": plane_bytes}
        for label, factory in factories.items():
            schedule = factory.slab(partition, dtype=np.float64, label=f"timing_{edge}")
            for _ in range(3):
                schedule.refresh(field)
            device_sync()
            seconds = []
            for _ in range(repeat):
                begin = time.perf_counter()
                schedule.refresh(field)
                device_sync()
                seconds.append(time.perf_counter() - begin)
            breakdown = profiled[label].slab(partition, dtype=np.float64, label=f"profile_{edge}")
            for _ in range(repeat):
                breakdown.refresh(field)
            device_sync()
            median = statistics.median(seconds)
            moved = 2 * plane_bytes * (1 if size > 1 else 0)
            entry[label] = {
                "median_s": median,
                "min_s": min(seconds),
                "sent_GBps_median": (moved / median / 1e9) if moved else None,
                "phases_mean_s": breakdown.profile.as_dict()["mean_seconds"],
            }
        rows.append(entry)
    return rows


def _environment(device: str, *, native: bool = False) -> dict[str, Any]:

    info: dict[str, Any] = {
        "hostname": platform.node(),
        "python": platform.python_version(),
        "taichi": ".".join(map(str, ti.__version__)),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "nccl_env": {k: v for k, v in os.environ.items() if k.startswith("NCCL_")},
    }
    if native:
        from .device import cuda_device_identity

        info["device"] = cuda_device_identity()
        info["torch_loaded"] = "torch" in sys.modules
        return info
    import torch

    info["torch"] = torch.__version__
    if device == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["device"] = {"name": props.name, "uuid": str(getattr(props, "uuid", ""))}
        info["visible_device_count"] = torch.cuda.device_count()
        try:
            info["nccl_version"] = ".".join(map(str, torch.cuda.nccl.version()))
        except Exception as exc:  # recorded, not fatal
            info["nccl_version"] = f"unavailable: {exc}"
        if torch.cuda.device_count() > 1:
            info["peer_access_0_1"] = bool(torch.cuda.can_device_access_peer(0, 1))
    return info


def run(
    *,
    device: str = "cuda",
    fences: tuple[str, ...] = ("stream", "sync"),
    sizes: tuple[int, ...] = (128, 640),
    repeat: int = 10,
    trials: int = 3,
    init_method: str | None = None,
    timeout: float = 300.0,
    on_summary: Callable[[dict[str, Any]], None] | None = None,
    native: bool = False,
) -> dict[str, Any]:
    """Run the self-test on this rank and return the summary of every rank (collective).

    Taichi must be initialised already (``arch=ti.cuda`` for ``device="cuda"``) and, on CUDA,
    the device bound. Rank and size come from the launcher (``RANK``/``WORLD_SIZE``).
    ``on_summary`` is called on every rank with the summary once the reports are gathered and
    before the transports close, so its output survives a teardown that hangs.
    """
    from .context import rank_from_environment
    from .transport import GlooTransport, MpiTransport, NativeNcclTransport, TorchTensorTransport

    env = rank_from_environment()
    if native and device != "cuda":
        raise ValueError("native NCCL self-test needs CUDA")
    host = (
        MpiTransport(timeout)
        if native
        else GlooTransport(env.rank, env.size, timeout=timeout, init_method=init_method)
    )
    devices: dict[str, Any] = {}
    try:
        if native:
            devices["nccl_native"] = NativeNcclTransport(
                rank=env.rank, size=env.size, timeout=timeout
            )
        else:
            for fence in fences:
                label = f"{'nccl' if device == 'cuda' else 'torch_gloo'}_{fence}"
                devices[label] = TorchTensorTransport(
                    env.rank, env.size, device=device, fence=fence, timeout=timeout
                )
    except BaseException:
        # A refused device transport refuses on every rank alike; leave no groups behind.
        for transport in devices.values():
            transport.close()
        host.close()
        raise
    transports = {"host": host, **devices}
    report: dict[str, Any] = {"rank": env.rank, "size": env.size, "device": device}
    try:
        report["environment"] = (
            _environment(device, native=True) if native else _environment(device)
        )
        # Two factories on one transport hand out the same schedule IDs. Their exchanges never
        # overlap here, so the tags (and NCCL's issue order) cannot be confused.
        factories = {k: ScheduleFactory(t, profile="off") for k, t in transports.items()}
        profiled = {k: ScheduleFactory(t, profile="sync") for k, t in transports.items()}
        checks = {
            **_check_slabs(factories, env.rank, env.size, trials),
            **_check_rows(factories, env.rank, env.size, trials),
        }
        ordering = _check_ordering(factories, env.rank, env.size)
        checks.update({f"ordering_{k}": v for k, v in ordering.items()})
        report["checks"] = checks
        report["timing"] = _time_refresh(factories, profiled, env.size, tuple(sizes), repeat)
        report["ok"] = all(c["ok"] for c in checks.values())
    except Exception as exc:
        report["ok"] = False
        report["error"] = f"{type(exc).__name__}: {exc}"
    try:
        gathered = host.allgather_object(report)
        summary = {"ok": all(r.get("ok") for r in gathered), "ranks": gathered}
        if on_summary is not None:
            on_summary(summary)
    finally:
        for transport in devices.values():
            transport.close()
        host.close()
    return summary


def _mask_isolated(local_rank: int) -> None:
    """Narrow ``CUDA_VISIBLE_DEVICES`` to this rank's own GPU, as cgroup isolation would."""
    from .device import _parse_mask, nvidia_smi_device_count

    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = (
        _parse_mask(mask)
        if mask is not None
        else tuple(str(i) for i in range(nvidia_smi_device_count()))
    )
    if local_rank < len(devices):
        os.environ["CUDA_VISIBLE_DEVICES"] = devices[local_rank]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tidist.selftest",
        description="Compare the nccl transport with the host transport bit for bit, and time "
        "both. Start one process per GPU (torchrun --nproc_per_node=N).",
    )
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--native", action="store_true", help="compare native NCCL with MPI host")
    parser.add_argument("--fence", choices=("stream", "sync", "both"), default="both")
    parser.add_argument("--mask", choices=("permuted", "isolated"), default="permuted")
    parser.add_argument("--sizes", default="128,640,1280", help="plane edges for the timing")
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--init-method", default=None)
    parser.add_argument("--out", default=None, help="rank 0 writes the JSON summary here")
    args = parser.parse_args(argv)
    from .context import rank_from_environment
    from .device import local_rank_from_environment

    if args.native and (args.device != "cuda" or args.init_method is not None):
        parser.error("--native requires CUDA and MPI launcher setup")

    if args.device == "cuda":
        local, _ = local_rank_from_environment()
        if args.mask == "isolated" and local is not None:
            _mask_isolated(local)
        bind_from_environment()
    ti.init(
        arch=ti.cuda if args.device == "cuda" else ti.cpu,
        offline_cache=False,
        enable_fallback=False,
    )
    fences = ("stream", "sync") if args.fence == "both" else (args.fence,)
    sizes = tuple(int(s) for s in args.sizes.split(",") if s.strip())
    from .transport import TransportUnavailable

    def publish(summary: dict[str, Any]) -> None:
        summary["mask"] = args.mask
        if rank_from_environment().rank == 0:
            text = json.dumps(summary, indent=2, default=str)
            print(text, flush=True)
            if args.out:
                with open(args.out, "w", encoding="utf-8") as handle:
                    handle.write(text + "\n")

    try:
        summary = run(
            device=args.device,
            fences=fences,
            sizes=sizes,
            repeat=args.repeat,
            trials=args.trials,
            init_method=args.init_method,
            timeout=args.timeout,
            on_summary=publish,
            native=args.native,
        )
    except TransportUnavailable as exc:  # raised on every rank alike
        summary = {"ok": False, "error": f"TransportUnavailable: {exc}", "ranks": []}
        publish(summary)
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
