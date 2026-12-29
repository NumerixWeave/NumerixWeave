"""Sharded checkpoints on loopback ranks: exact round trips, one error on every rank for
whatever does not fit or is damaged, and a published checkpoint that no failed or stopped
writer can take away."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from _helpers import tidist_checkpoint_programs as prog

from tidist.checkpoint import _checksum, settings_digest
from tidist.testing import run_ranks

#: JSON too deeply nested to parse: the parser raises a RecursionError, not a ValueError.
NESTED = "[" * 100_000


def _run(ranks: int, program, *args):
    return run_ranks(ranks, program, *args, init_taichi=False, timeout=60)


def _same_error(results: list) -> str:
    assert all(result == results[0] for result in results), results
    kind, message = results[0]
    assert kind == "CheckpointError"
    return message


@pytest.mark.parametrize("ranks", (1, 2, 3))
def test_round_trip_is_exact(ranks: int, tmp_path: Path) -> None:
    for result in _run(ranks, prog.round_trip, str(tmp_path)):
        for key, step in (("latest", 6), ("chosen", 2)):
            got = result[key]
            assert got["step"] == step
            assert got["controls"] == {"time": step * 0.1, "history": [1e-300, step / 3.0]}
            assert got["same"] == dict.fromkeys(("state", "history", "row_ids", "active"), True)
    assert len(list(tmp_path.glob("step_*_rank*.npz"))) == 3 * ranks


def test_a_writer_that_fails_leaves_the_checkpoint_before_it(tmp_path: Path) -> None:
    results = _run(3, prog.interrupted_writer, str(tmp_path))
    for result in results:
        for case in ("new step", "same step"):
            assert result[case] == ("OSError", "rank 1: injected: disk full")
        assert result["publish"] == results[0]["publish"]
        assert result["publish"][0] == "OSError"
        # No file of the two writes that failed before the publication, and no temporary. The
        # shards of the third stay until the next write: they may belong to a manifest.
        kept = [name for name in result["files"] if name.startswith("step_00000004_")]
        assert len(kept) == 3
        assert len(result["files"]) == 4 + len(kept)
        assert result["read"]["step"] == 2
        assert all(result["read"]["same"].values())
        after = result["files after the next write"]
        assert len(after) == 8
        assert not any("step_00000004" in name for name in after)


@pytest.mark.parametrize("how", ("rename", "close", "gather"))
@pytest.mark.parametrize("step", (2, 4))
def test_an_error_after_the_rename_deletes_nothing(step: int, how: str, tmp_path: Path) -> None:
    results = _run(3, prog.fails_after_the_rename, str(tmp_path), step, how)
    raised = [result["raised"] for result in results]
    if how == "rename":
        assert raised == [("OSError", "rank 0: injected: rename")] * 3
    elif how == "close":
        assert raised == [None] * 3
    else:
        assert raised == [None, ("RuntimeError", "injected: gather"), None]
    for result in results:
        assert result["read"]["controls"] == {"write": "second"}
        assert all(result["read"]["same"].values())


def test_files_of_a_stopped_writer_are_no_checkpoint_and_are_deleted(tmp_path: Path) -> None:
    _run(2, prog.write, str(tmp_path), [2])
    leftovers = [
        tmp_path / "step_00000004_0123abcd_rank0000.npz",
        tmp_path / ".step_00000004_0123abcd_rank0001.npz.partial",
        tmp_path / ".step_00000004.json.partial",
    ]
    foreign = tmp_path / "notes.npz"
    for path in (*leftovers, foreign):
        path.write_bytes(b"half")
    message = _same_error(_run(2, prog.attempt, str(tmp_path), 4))
    assert "no checkpoint of step 4" in message and "it has step 2" in message
    assert _run(2, prog.attempt, str(tmp_path), None) == [None, None]
    _run(2, prog.write, str(tmp_path), [6])
    assert not any(path.exists() for path in leftovers)
    assert foreign.exists()


def _damage(root: Path, how: str) -> str:
    """Damage the newest checkpoint; return what the error must say."""
    manifest = root / "step_00000004.json"
    shard = root / json.loads(manifest.read_text())["shards"][1]["file"]
    data = bytearray(shard.read_bytes())
    if how == "missing":
        shard.unlink()
        return f"rank 1: checkpoint {manifest}: shard {shard.name} is missing."
    if how == "short":
        shard.write_bytes(data[:-10])
        return f"shard {shard.name} has {len(data) - 10} bytes, written were {len(data)}."
    if how == "flipped":
        data[300] ^= 1  # inside the data of the first array
        shard.write_bytes(data)
        return f"shard {shard.name} is damaged"
    text = manifest.read_text()
    damaged = {
        "cut manifest": text[:-20],
        "edited manifest": text.replace('"step": 4', '"step": 5'),
        "nested manifest": NESTED,
    }
    manifest.write_text(damaged[how])
    return f"manifest {manifest} is damaged."


@pytest.mark.parametrize(
    "how", ("missing", "short", "flipped", "cut manifest", "edited manifest", "nested manifest")
)
def test_damage_is_refused_by_name_and_the_older_checkpoint_reads(how: str, tmp_path: Path) -> None:
    _run(3, prog.write, str(tmp_path), [2, 4])
    expected = _damage(tmp_path, how)
    message = _same_error(_run(3, prog.attempt, str(tmp_path), None))
    assert expected in message
    # The latest one is never replaced silently: the message names the other, a step selects it.
    assert "heckpoints here: step 2" in message
    assert _run(3, prog.attempt, str(tmp_path), 2) == [None] * 3


def test_an_unforeseen_error_on_rank_0_reaches_every_rank(tmp_path: Path) -> None:
    _run(3, prog.write, str(tmp_path), [2])
    manifest = tmp_path / "step_00000002.json"
    body = json.loads(manifest.read_text())
    # An intact manifest without an entry that every manifest has.
    del body["checksum"], body["ranks"]
    manifest.write_text(json.dumps({**body, "checksum": _checksum(body)}))
    message = _same_error(_run(3, prog.attempt, str(tmp_path), None))
    assert message == f"no checkpoint could be read in {tmp_path}: KeyError: 'ranks'"


def test_a_damaged_neighbour_does_not_stop_a_write(tmp_path: Path) -> None:
    _run(3, prog.write, str(tmp_path), [2, 4])
    (tmp_path / "step_00000004.json").write_text(NESTED)
    leftover = tmp_path / "step_00000003_0123abcd_rank0000.npz"
    leftover.write_bytes(b"half")
    _run(3, prog.write, str(tmp_path), [6])
    assert _run(3, prog.attempt, str(tmp_path), 6) == [None] * 3
    # The clean-up went on, and kept the files whose manifest it cannot read.
    assert not leftover.exists()
    assert len(list(tmp_path.glob("step_00000004_*.npz"))) == 3


@pytest.mark.parametrize(
    ("change", "expected"),
    (
        ("identity", 'configuration is not that of this run (checkpoint: "abc", run: "other")'),
        ("dtype", "array 'state' is not that of this run"),
        ("missing array", "array 'history' is not that of this run"),
    ),
)
def test_another_run_is_refused_by_name(change: str, expected: str, tmp_path: Path) -> None:
    _run(2, prog.write, str(tmp_path), [2])
    assert expected in _same_error(_run(2, prog.attempt, str(tmp_path), None, change))


@pytest.mark.parametrize("ranks", (1, 3))
def test_another_rank_count_is_refused_by_name(ranks: int, tmp_path: Path) -> None:
    _run(2, prog.write, str(tmp_path), [2])
    message = _same_error(_run(ranks, prog.attempt, str(tmp_path), None))
    assert f"written by 2 rank(s) and this run has {ranks}" in message
    assert "same partition only" in message


def test_an_unknown_format_version_is_refused(tmp_path: Path) -> None:
    _run(1, prog.write, str(tmp_path), [2])
    manifest = tmp_path / "step_00000002.json"
    manifest.write_text(manifest.read_text().replace('"format_version": 1', '"format_version": 9'))
    message = _same_error(_run(1, prog.attempt, str(tmp_path), None))
    assert "has format version 9; this version reads 1" in message


def test_keep_last_counts_back_from_the_step_just_written(tmp_path: Path) -> None:
    _run(2, prog.write, str(tmp_path), [2, 4, 6, 8])
    # A run that starts again writes lower steps: they stay, and so do the later ones.
    _run(2, prog.write, str(tmp_path), [3, 5], 2)
    assert sorted(int(p.stem[5:]) for p in tmp_path.glob("*.json")) == [4, 5, 6, 8]
    assert len(list(tmp_path.glob("*.npz"))) == 2 * 4


@pytest.mark.parametrize("ranks", (1, 3))
def test_checkpoints_of_an_abandoned_run_are_set_aside(ranks: int, tmp_path: Path) -> None:
    _run(ranks, prog.write, str(tmp_path), [2, 4, 6, 8])
    for result in _run(ranks, prog.go_back, str(tmp_path), 4, [5, 7]):
        assert result["steps after"] == [2, 4]
        # Neither step 8 is the latest, nor does step 6 count among the two that are kept.
        assert result["latest"]["step"] == 7
        assert all(result["latest"]["same"].values())
    assert sorted(p.name for p in tmp_path.glob("step_????????.json")) == [
        "step_00000005.json",
        "step_00000007.json",
    ]
    # Nothing of the abandoned run is lost: with its old name a checkpoint reads again.
    (kept,) = tmp_path.glob("step_00000008.abandoned_*.json")
    assert len(list(tmp_path.glob("step_00000006.abandoned_*.json"))) == 1
    kept.rename(tmp_path / "step_00000008.json")
    assert _run(ranks, prog.attempt, str(tmp_path), 8) == [None] * ranks


def test_a_manifest_that_cannot_be_renamed_stops_every_rank(tmp_path: Path) -> None:
    _run(3, prog.write, str(tmp_path), [2, 4])
    results = _run(3, prog.retire_fails, str(tmp_path))
    assert results == [("OSError", "rank 0: injected: rename")] * 3
    assert _run(3, prog.attempt, str(tmp_path), 4) == [None] * 3


def test_a_settings_digest_does_not_see_empty_blocks() -> None:
    plain = settings_digest({"a": 0, "b": None})
    # What a new optional block with nothing set is dumped as.
    assert settings_digest({"b": None, "a": 0, "new": {"inner": {}}}) == plain
    assert settings_digest({"a": 0, "b": None, "new": {"inner": 1}}) != plain


def test_ranks_that_disagree_write_nothing(tmp_path: Path) -> None:
    message = _same_error(_run(3, prog.disagreement, str(tmp_path)))
    assert "rank 1, 2 holds another step, identity or controls than rank 0" in message
    assert list(tmp_path.iterdir()) == []


def test_an_empty_folder_is_named(tmp_path: Path) -> None:
    message = _same_error(_run(1, prog.attempt, str(tmp_path / "nowhere"), None))
    assert message == f"no checkpoint in {tmp_path / 'nowhere'}."
