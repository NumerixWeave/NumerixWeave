"""Rank programs of the sharded checkpoint: write, damage, read. No Taichi, NumPy arrays only."""

from __future__ import annotations

import os
import stat
from pathlib import Path
from typing import Any

import numpy as np

import tidist.checkpoint
from tidist.checkpoint import CheckpointArray, ShardedCheckpoint

#: Rows owned by each rank, uneven; a rank may own none.
ROWS = {1: (7,), 2: (4, 3), 3: (4, 3, 0)}
#: Smaller than two rows of ``state``, so every array is read in several pieces.
CHUNK_BYTES = 100


def state(size: int, rank: int, step: int) -> dict[str, np.ndarray]:
    """What a rank stores: a slab block, history rows with their global numbers, a flag."""
    first = sum(ROWS[size][:rank])
    rows = np.arange(first, first + ROWS[size][rank], dtype=np.int64)
    base = rows[:, None, None] + np.arange(12.0).reshape(4, 3) / 7.0
    values = base * (1.0 + step) * np.pi
    if len(values):
        values[0, 0] = [np.nan, -0.0, 5e-324]
    return {
        "state": values,
        "history": (rows[:, None] * np.ones((1, 2)) / 3.0).astype(np.float32),
        "row_ids": rows * 10**12,
        "active": np.array(rank % 2, dtype=np.int32),
    }


def declare(values: dict[str, np.ndarray], *, fail_after: int | None = None) -> list:
    """The arrays, each given in pieces of one row; ``fail_after`` pieces the writer dies."""

    def pieces(value: np.ndarray) -> Any:
        for index in range(len(value) if value.ndim else 1):
            if fail_after is not None and index >= fail_after:
                raise OSError("injected: disk full")
            yield value[index : index + 1] if value.ndim else value

    return [
        CheckpointArray(name, value.shape, value.dtype, lambda value=value: pieces(value))
        for name, value in values.items()
    ]


def store(ctx: Any, root: str, **identity: Any) -> ShardedCheckpoint:
    given = {"configuration": "abc", "rows": ROWS[ctx.size], **identity}
    return ShardedCheckpoint(ctx, root, identity=given, chunk_bytes=CHUNK_BYTES)


def outcome(action: Any) -> tuple[str, str] | None:
    try:
        action()
    except Exception as exc:
        return type(exc).__name__, str(exc)
    return None


def read(ctx: Any, checkpoint: ShardedCheckpoint, step: int | None = None) -> dict[str, Any]:
    """Open and read back every array; the bits against :func:`state` of the step found."""
    arrays = declare(state(ctx.size, ctx.rank, 0))
    reader = checkpoint.open(arrays, step)
    expected = state(ctx.size, ctx.rank, reader.step)
    same = {}
    for name, value in expected.items():
        got = np.empty(value.shape, dtype=value.dtype)
        pieces = 0
        for first, block in reader.rows(name):
            assert block.flags.writeable
            pieces += 1
            if value.ndim:
                got[first : first + len(block)] = block
            else:
                got[...] = block
        same[name] = got.tobytes() == value.tobytes()
        if name == "state" and len(value) > 1:
            assert pieces > 1
    return {"step": reader.step, "controls": reader.controls, "same": same}


def round_trip(ctx: Any, root: str) -> dict[str, Any]:
    checkpoint = store(ctx, root)
    for step in (2, 4, 6):
        controls = {"time": step * 0.1, "history": [1e-300, step / 3.0]}
        checkpoint.save(step, declare(state(ctx.size, ctx.rank, step)), controls)
    return {"latest": read(ctx, checkpoint), "chosen": read(ctx, checkpoint, 2)}


def write(ctx: Any, root: str, steps: list[int], keep_last: int | None = None) -> None:
    checkpoint = store(ctx, root)
    for step in steps:
        checkpoint.save(
            step, declare(state(ctx.size, ctx.rank, step)), {"step": step}, keep_last=keep_last
        )


def go_back(ctx: Any, root: str, step: int, then: list[int]) -> dict[str, Any]:
    """Restart from ``step``, set the later checkpoints aside and write those of ``then``, of
    which two are kept."""
    checkpoint = store(ctx, root)
    read(ctx, checkpoint, step)
    checkpoint.retire_later(step)
    ctx.transport.barrier()
    after = checkpoint.steps()
    for new in then:
        checkpoint.save(new, declare(state(ctx.size, ctx.rank, new)), {"step": new}, keep_last=2)
    return {"steps after": after, "latest": read(ctx, checkpoint)}


def retire_fails(ctx: Any, root: str) -> Any:
    """The manifest cannot be renamed on rank 0."""
    checkpoint = store(ctx, root)

    def broken(self: Path, target: Any) -> None:
        raise OSError("injected: rename")

    rename, Path.rename = Path.rename, broken
    try:
        return outcome(lambda: checkpoint.retire_later(2))
    finally:
        Path.rename = rename


def attempt(ctx: Any, root: str, step: int | None, change: str | None = None) -> Any:
    """Try to open the checkpoint, with one thing changed; what this rank raised."""
    identity = {"configuration": "other"} if change == "identity" else {}
    values = state(ctx.size, ctx.rank, 0)
    if change == "dtype":
        values["state"] = values["state"].astype(np.float32)
    elif change == "missing array":
        del values["history"]
    checkpoint = store(ctx, root, **identity)
    return outcome(lambda: checkpoint.open(declare(values), step))


def interrupted_writer(ctx: Any, root: str) -> dict[str, Any]:
    """Step 2 is complete. Rank 1 then dies while it writes step 4, and while it writes step 2
    again; rank 0 fails to publish step 4."""
    checkpoint = store(ctx, root)
    values = state(ctx.size, ctx.rank, 2)
    checkpoint.save(2, declare(values), {"step": 2})
    dies = 1 if ctx.rank == 1 else None
    out: dict[str, Any] = {}
    out["new step"] = outcome(lambda: checkpoint.save(4, declare(values, fail_after=dies)))
    out["same step"] = outcome(lambda: checkpoint.save(2, declare(values, fail_after=dies)))
    ctx.transport.barrier()
    if ctx.rank == 0:
        (Path(root) / "step_00000004.json").mkdir()  # the rename of the manifest cannot succeed
    out["publish"] = outcome(lambda: checkpoint.save(4, declare(values)))
    ctx.transport.barrier()
    if ctx.rank == 0:
        (Path(root) / "step_00000004.json").rmdir()
    ctx.transport.barrier()
    out["files"] = sorted(path.name for path in Path(root).iterdir())
    out["read"] = read(ctx, checkpoint)
    checkpoint.save(6, declare(state(ctx.size, ctx.rank, 6)))
    ctx.transport.barrier()
    out["files after the next write"] = sorted(path.name for path in Path(root).iterdir())
    return out


def fails_after_the_rename(ctx: Any, root: str, step: int, how: str) -> dict[str, Any]:
    """Step 2 is complete. The manifest of ``step`` is then renamed into place, and an error
    follows: the rename itself is reported as failed (``rename``), closing the directory fails
    (``close``), both on rank 0, or the status check breaks down on rank 1 (``gather``)."""
    checkpoint = store(ctx, root)
    checkpoint.save(2, declare(state(ctx.size, ctx.rank, 2)), {"write": "first"})
    write_text, close, check = tidist.checkpoint.atomic_write_text, os.close, None

    def reported_as_failed(*args: Any, **kwargs: Any) -> None:
        write_text(*args, **kwargs)
        raise OSError("injected: rename")

    def close_directory(handle: int) -> None:
        directory = stat.S_ISDIR(os.fstat(handle).st_mode)
        close(handle)
        if directory:
            raise OSError("injected: close")

    if how == "rename" and ctx.rank == 0:
        tidist.checkpoint.atomic_write_text = reported_as_failed
    elif how == "close" and ctx.rank == 0:
        os.close = close_directory
    elif how == "gather" and ctx.rank == 1:
        check, calls = checkpoint._status.check, []

        def broken_check() -> None:
            check()
            calls.append(None)
            if len(calls) == 3:  # the one after the publication
                raise RuntimeError("injected: gather")

        checkpoint._status.check = broken_check
    values = declare(state(ctx.size, ctx.rank, step))
    try:
        raised = outcome(lambda: checkpoint.save(step, values, {"write": "second"}))
    finally:
        tidist.checkpoint.atomic_write_text, os.close = write_text, close
        if check is not None:
            checkpoint._status.check = check
    ctx.transport.barrier()
    return {"raised": raised, "read": read(ctx, checkpoint, step)}


def disagreement(ctx: Any, root: str) -> Any:
    values = declare(state(ctx.size, ctx.rank, 2))
    return outcome(lambda: store(ctx, root).save(2, values, {"dt": 0.1 * (1 + ctx.rank)}))
