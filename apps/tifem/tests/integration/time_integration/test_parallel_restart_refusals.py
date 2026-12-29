"""Restarts of a decomposed run that are refused, and what a run does to the checkpoints it finds.

The deck is the elastic explicit one of ``parallel_restart`` on two ranks. Nothing here needs the
other routes: the checks are made before the first step, by code they all share.
"""

from __future__ import annotations

import json
import shutil

import numpy as np
import pytest
from _helpers import parallel_restart as prog

RANKS = 2
STEPS = 5


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    """The compiled kernels of the launches of this file."""
    folder = tmp_path_factory.mktemp("kernels")
    yield folder
    shutil.rmtree(folder, ignore_errors=True)


def _deck(folder, restart=None, steps=STEPS + 2, **changes):
    raw = prog.explicit_deck(
        folder, "run", damage=False, steps=steps, ramp=(0.0, 1.0), restart=restart, **changes
    )
    # The two halves of the bricks in z; a cut along x gives another partition.
    raw["parallel"]["axis"] = "z"
    return raw


@pytest.fixture(scope="module")
def written(cache, tmp_path_factory):
    """The folder of a run with the checkpoints of its last two steps."""
    root = tmp_path_factory.mktemp("written")
    prog.launch(cache, RANKS, prog.simulate, _deck(root, {"keep_last": 2}, steps=STEPS))
    assert _manifests(root) == [f"step_{step:08d}.json" for step in (STEPS - 2, STEPS - 1)]
    return root


def _manifests(root):
    return sorted(path.name for path in (root / "run" / "checkpoints").glob("*.json"))


def _copy(written, root):
    shutil.copytree(written, root)
    return {"restart_from": str(root / "run" / "checkpoints")}


def _shard(root):
    (path,) = (root / "run" / "checkpoints").glob(f"step_{STEPS - 1:08d}_*_rank0001.npz")
    return path


def _damage(root):
    path = _shard(root)
    content = bytearray(path.read_bytes())
    content[len(content) // 2] ^= 1
    path.write_bytes(content)


def _change_mesh(root, change):
    import meshio

    mesh = meshio.read(root / "hex8.inp")
    change(mesh)
    meshio.write(str(root / "hex8.inp"), mesh, file_format="abaqus")


def _move_a_node(mesh):
    mesh.points[-1, 1] += 1.0e-3


def _drop_a_held_node(mesh):
    mesh.point_sets["held"] = mesh.point_sets["held"][:-1]


def _another_index(root):
    path = root / "run" / "out" / "shards_index.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "size": 3}))


def _another_partition_shard(root):
    path = root / "run" / "out" / "rank0001" / "partition.npz"
    with np.load(path) as data:
        arrays = dict(data)
    arrays["owned_nodes"] = ~arrays["owned_nodes"]
    np.savez(path, **arrays)


def _bad_row(root):
    path = root / "run" / "out" / "rank0001" / "step_diagnostics.csv"
    lines = path.read_text().splitlines()
    cells = lines[1].split(",")
    cells[1] = "early"
    path.write_text("\n".join([lines[0], ",".join(cells), *lines[2:]]) + "\n")


def _serial_checkpoints(root):
    folder = root / "run" / "checkpoints"
    shutil.rmtree(folder)
    (folder / "step_00000004").mkdir(parents=True)
    (folder / "step_00000004" / "metadata.json").write_text("{}")


REFUSED = {
    # what changes in the folder, what changes in the deck, the message
    "mesh": (lambda root: _change_mesh(root, _move_a_node), None, "mesh is not that of this run"),
    "node set": (
        lambda root: _change_mesh(root, _drop_a_held_node),
        None,
        "region_nodes is not that of this run",
    ),
    "partition": (
        None,
        lambda raw: raw["parallel"].update(axis="x"),
        "partition is not that of this run",
    ),
    "material": (
        None,
        lambda raw: raw["materials"][0]["Elastic"].update(nu=0.3),
        "materials is not that of this run",
    ),
    "load": (
        None,
        lambda raw: raw["boundary_conditions"]["loads"][0].update(value=[1.0, 0.0, 0.0]),
        "boundary_conditions is not that of this run",
    ),
    "pruned": (None, lambda raw: raw["restart"].update(restart_step=1), "no checkpoint of step 1"),
    "lost shard": (lambda root: _shard(root).unlink(), None, "is missing"),
    "damaged shard": (_damage, None, "_rank0001.npz"),
    "serial checkpoints": (_serial_checkpoints, None, "a run on one process"),
    "output of three ranks": (_another_index, None, "the output of another partition"),
    "output on one rank": (_another_partition_shard, None, "the output of another partition"),
    "file on one rank": (_bad_row, None, "not a number"),
}


@pytest.fixture(scope="module")
def refusals(cache, written, tmp_path_factory):
    """What every rank reports for each of ``REFUSED``. They share a launch; each has its own copy
    of the folder and its own manager."""
    runs = []
    for in_folder, in_deck, _ in REFUSED.values():
        root = tmp_path_factory.mktemp("refused") / "copy"
        raw = _deck(root, _copy(written, root))
        if in_folder is not None:
            in_folder(root)
        if in_deck is not None:
            in_deck(raw)
        runs.append((raw, str(root)))
    by_rank = prog.launch(cache, RANKS, prog.refused_each, runs)
    return dict(zip(REFUSED, zip(*by_rank, strict=True), strict=True))


CHECKED_AFTER_LOADING = {"output of three ranks", "output on one rank", "file on one rank"}
"""The output is checked once the step to go on with is known, so the fields are loaded then."""


@pytest.mark.parametrize("reason", REFUSED)
def test_what_does_not_fit_is_refused_before_a_file_changes(refusals, reason):
    results, message = refusals[reason], REFUSED[reason][2]
    for (kind, text), changed, moved in results:
        assert kind != "none" and message in text, text
        assert text == results[0][0][1]
        assert changed == []
        assert (moved > 0.0) == (reason in CHECKED_AFTER_LOADING)


@pytest.mark.parametrize("ranks", [1, 3])
def test_another_number_of_ranks_is_refused(cache, tmp_path, written, ranks):
    root = tmp_path / "copy"
    raw = _deck(root, _copy(written, root))
    for (_, text), changed, moved in prog.launch(cache, ranks, prog.refused, raw, str(root)):
        assert f"was written by {RANKS} rank(s) and this run has {ranks}" in text
        assert changed == [] and moved == 0.0


def test_a_shard_that_is_lost_while_loading_stops_every_rank(cache, tmp_path, written):
    root = tmp_path / "copy"
    raw = _deck(root, {**_copy(written, root), "restart_step": STEPS - 2})
    results = prog.launch(cache, RANKS, prog.refused, raw, str(root), True)
    (_, text), changed, _ = results[0]
    assert "rank 1: " in text and [result[:2] for result in results] == [results[0][:2]] * RANKS
    # The output, the CSV files and the later checkpoint are as they were.
    (lost,) = changed
    assert lost.endswith("_rank0001.npz") and "step_00000003_" in lost


def test_a_restart_without_a_step_left_changes_no_file(cache, tmp_path, written):
    root = tmp_path / "copy"
    raw = _deck(root, _copy(written, root), steps=STEPS)
    for (kind, text), changed, moved in prog.launch(cache, RANKS, prog.refused, raw, str(root)):
        assert kind == "none", text
        assert changed == [] and moved > 0.0


def test_a_smaller_courant_number_lowers_the_step_alike_on_every_rank(cache, tmp_path, written):
    """The limit is that of the shortest element, which one rank holds. ``solver`` settings may
    change."""
    root = tmp_path / "copy"
    restart = _copy(written, root)
    before = prog.checkpoint(root / "run" / "checkpoints", STEPS - 1)["controls"]["dt"]
    raw = _deck(root, restart)
    raw["solver"]["time"]["cfl_factor"] = 0.3
    results = prog.launch(cache, RANKS, prog.simulate, raw)
    steps = results[0][0]
    assert [result[0] for result in results] == [steps] * RANKS
    assert [step[0] for step in steps] == [STEPS + 1, STEPS + 2]
    assert steps[0][2] < 0.5 * before


def test_a_restart_into_another_folder_leaves_its_checkpoints(cache, tmp_path, written):
    """Options written out at their defaults, and a mesh file that has moved, are the same run."""
    root = tmp_path / "copy"
    restart = {**_copy(written, root), "restart_step": STEPS - 2}
    other = root / "other"
    shutil.copytree(root / "run" / "checkpoints", other)
    raw = _deck(root, {**restart, "checkpoint_directory": str(other)}, steps=STEPS)
    raw["mesh"]["hourglass_control"] = "none"
    raw["physics"]["mechanics"]["element_tangent"] = "stored"
    raw["materials"][0]["yield_scatter_std"] = 0.0
    (root / "hex8.inp").rename(root / "moved.inp")
    raw["mesh"]["file"] = str(root / "moved.inp")
    before = _manifests(root)
    prog.launch(cache, RANKS, prog.simulate, raw)
    assert _manifests(root) == before == sorted(path.name for path in other.glob("*.json"))


def test_a_new_run_sets_the_checkpoints_of_the_earlier_one_aside(cache, tmp_path, written):
    root = tmp_path / "copy"
    _copy(written, root)
    prog.launch(cache, RANKS, prog.simulate, _deck(root, steps=2))
    names = _manifests(root)
    assert [name for name in names if "abandoned" not in name] == ["step_00000001.json"]
    aside = [name.split(".")[0] for name in names if "abandoned" in name]
    assert aside == [f"step_{step:08d}" for step in (STEPS - 2, STEPS - 1)]
    # Nothing is deleted.
    assert len(list((root / "run" / "checkpoints").glob("*.npz"))) == 3 * RANKS


def test_a_new_run_sets_the_checkpoints_of_a_serial_run_aside(cache, tmp_path):
    folder = tmp_path / "run" / "checkpoints"
    (folder / "step_00000004").mkdir(parents=True)
    (folder / "step_00000004" / "metadata.json").write_text("{}")
    prog.launch(cache, RANKS, prog.simulate, _deck(tmp_path, steps=2))
    assert [path.name for path in folder.iterdir() if path.is_dir()] == ["superseded_00000004"]
    assert (folder / "superseded_00000004" / "metadata.json").read_text() == "{}"
    assert _manifests(tmp_path) == ["step_00000001.json"]


def test_a_file_that_one_rank_cannot_open_stops_every_rank_with_its_error(cache, tmp_path):
    """An implicit run begins its solver diagnostics after the last exchange of its set-up, so the
    others learn of the error when the checkpoints of the earlier run are set aside."""
    raw = prog.implicit_deck(tmp_path, "run", "hex8", steps=2)
    (tmp_path / "run" / "out" / "rank0001" / "solver_iteration.csv").mkdir(parents=True)
    results = prog.launch(cache, RANKS, prog.attempt, raw, wait=120)
    for kind, text in results:
        assert kind == "ParallelFailure", text
        assert text.startswith("rank 1: ") and "solver_iteration.csv" in text


def test_a_new_run_in_a_used_vtu_directory_keeps_its_own_files(cache, tmp_path):
    """The first output clears the dump of the earlier run. The partition and the diagnostics are
    those of the new run by then, and a restart needs them."""
    for steps, restart in ((3, None), (3, None), (4, {})):
        raw = _deck(tmp_path, restart, steps=steps)
        raw["output"]["format"] = "vtu"
        if restart is not None:
            raw["restart"]["restart_from"] = raw["restart"]["checkpoint_directory"]
        prog.launch(cache, RANKS, prog.simulate, raw)
        for rank in range(RANKS):
            folder = tmp_path / "run" / "out" / f"rank{rank:04d}"
            assert (folder / "partition.npz").is_file() and (folder / "piece.npz").is_file()
            rows = (folder / "step_diagnostics.csv").read_text().splitlines()
            assert len(rows) == 1 + steps
