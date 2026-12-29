"""Restarts of a TiFFT run that are refused, and what a run does to the checkpoints it finds."""

from __future__ import annotations

import json
import shutil

import numpy as np
import pytest
import tifft_restart_programs as prog
from tifft_restart_programs import STEPS

from tifft.Sim_managers.factories.output_factory import DUMP_RECORD

SERIAL = 0
"""In place of a number of ranks."""


@pytest.fixture(scope="module", params=[SERIAL, 2], ids=["serial", "x_slab"])
def written(request, kernels, tmp_path_factory):
    """A run of three steps with the checkpoints of the last two: its ranks and its folder."""
    root, ranks = tmp_path_factory.mktemp("written"), request.param
    restart = {"checkpoint_frequency": 1, "keep_last": 2}
    raw = prog.deck("reference", root, "out", ranks=ranks > 0, steps=3, restart=restart)
    prog.launch(kernels, ranks, prog.simulate, raw)
    names = sorted(path.name for path in (root / "out_checkpoints").glob("*.json"))
    assert names == ["step_00000002.json", "step_00000003.json"]
    return ranks, root


def _record(folder):
    """The file that names the dumps."""
    return folder / (DUMP_RECORD if (folder / DUMP_RECORD).exists() else "shards_index.json")


def _edit(folder, change):
    record = json.loads(_record(folder).read_text())
    change(record)
    _record(folder).write_text(json.dumps(record))


def _lose_a_dump(root):
    first = "cell_t000000.npz"
    if not (root / "out" / first).exists():
        first = "shards/step_000000/strain.rank0001.bin"
    (root / "out" / first).unlink()


def _other_phases(root, raw):
    path = root / "other.npz"
    with np.load(raw["microstructure"]["params"]["path"]) as archive:
        np.savez(path, phase=1 - archive["phase"])
    raw["microstructure"]["params"]["path"] = str(path)


REFUSED = {
    # what changes in the folder, what changes in the deck, the message
    "material": (None, lambda root, raw: raw["materials"][0]["Elastic"].update(G=5.0),
                 "config.materials is not that of this run"),
    "tolerance": (None, lambda root, raw: raw["solver"]["mechanical"].update(rtol=1e-9),
                  "config.solver is not that of this run"),
    "load": (None, lambda root, raw: raw["loading"]["components"][5].update(value=1e-4),
             "config.loading is not that of this run"),
    "phases": (None, _other_phases, "phases is not that of this run"),
    "nothing left": (None, lambda root, raw: raw["solver"]["time"].update(n_steps=3, total=3.0),
                     "no step is left to run"),
    "pruned": (None, lambda root, raw: raw["restart"].update(restart_step=1),
               "no checkpoint of step 1"),
    "format": (None, lambda root, raw: raw["output"].update(format="vti"),
               "output_format is 'npz' there and 'vti' in this run"),
    "other output": (lambda root: _edit(root / "out", lambda r: r["identity"].update(phases="0")),
                     None, "is of another run: phases not the same there"),
    "unnamed output": (lambda root: _edit(root / "out", lambda r: r.pop("identity")), None,
                       "does not say which run its dumps are of"),
    "lost dump": (_lose_a_dump, None, "is missing. Set another output.directory"),
    "columns": (lambda root: (root / "out_step_diagnostics.csv").write_text("step,other\n"), None,
                "has other columns than this run writes"),
}  # fmt: skip


@pytest.fixture(scope="module")
def refusals(kernels, written, tmp_path_factory):
    """What every rank reports for each of ``REFUSED``. They share a launch; each has its own copy
    of the folder and its own manager."""
    ranks, source = written
    runs = []
    for in_folder, in_deck, _ in REFUSED.values():
        root = tmp_path_factory.mktemp("refused") / "copy"
        shutil.copytree(source, root)
        restart = {"checkpoint_frequency": 1, "restart_from": str(root / "out_checkpoints")}
        raw = prog.deck("reference", root, "out", ranks=ranks > 0, steps=STEPS, restart=restart)
        if in_folder is not None:
            in_folder(root)
        if in_deck is not None:
            in_deck(root, raw)
        runs.append((raw, str(root)))
    by_rank = prog.launch(kernels, ranks, prog.refused_each, runs)
    return dict(zip(REFUSED, zip(*by_rank, strict=True), strict=True))


@pytest.mark.parametrize("reason", REFUSED)
def test_what_does_not_fit_is_refused_before_anything_changes(refusals, reason):
    results, message = refusals[reason], REFUSED[reason][2]
    for (kind, text), untouched, strain in results:
        assert kind != "none" and message in text
        assert text == results[0][0][1]
        assert untouched and strain == 0.0


@pytest.mark.parametrize("written", [2], indirect=True)
@pytest.mark.parametrize("ranks", [1, 3])
def test_another_number_of_ranks_is_refused(kernels, tmp_path, written, ranks):
    root = tmp_path / "copy"
    shutil.copytree(written[1], root)
    restart = {"restart_from": str(root / "out_checkpoints")}
    raw = prog.deck("reference", root, "out", ranks=True, steps=STEPS, restart=restart)
    for (kind, text), untouched, _ in prog.launch(kernels, ranks, prog.refused, raw, str(root)):
        assert kind == "CheckpointError" and untouched
        assert f"was written by 2 rank(s) and this run has {ranks}" in text


@pytest.mark.parametrize("written", [2], indirect=True)
def test_a_shard_that_is_lost_while_loading_stops_every_rank(kernels, tmp_path, written):
    root = tmp_path / "copy"
    shutil.copytree(written[1], root)
    # From step 2 the run would write the dump and the rows of the third step again.
    restart = {
        "checkpoint_frequency": 1,
        "restart_from": str(root / "out_checkpoints"),
        "restart_step": 2,
    }
    raw = prog.deck("reference", root, "out", ranks=True, steps=STEPS, restart=restart)
    results = prog.launch(kernels, 2, prog.load_fails, raw, str(root))
    outcome, changed = results[0]
    assert results[1] == results[0] and outcome[1].startswith("rank 1: ")
    # The dumps, the CSV files and the later checkpoint are as they were.
    (lost,) = changed
    assert lost.startswith("out_checkpoints/step_00000002_") and lost.endswith("_rank0001.npz")


@pytest.mark.parametrize(
    ("ranks", "kind", "message"),
    [(SERIAL, "ValueError", "restart cannot be used with"), (2, "SlabRefused", "rank 1: ")],
    ids=["serial", "x_slab"],
)
def test_a_callable_on_one_rank_is_refused_on_every_rank(kernels, tmp_path, ranks, kind, message):
    restart = {"checkpoint_frequency": 1}
    raw = prog.deck("reference", tmp_path, "out", ranks=ranks > 0, steps=1, restart=restart)
    results = prog.launch(kernels, ranks, prog.override_on_one_rank, raw, wait=60)
    assert results == [results[0]] * len(results)
    assert results[0][0] == kind and results[0][1].startswith(message)
    assert "callables passed to UnifiedSimManager" in results[0][1]


def _manifests(folder):
    return sorted(path.name for path in folder.glob("*.json"))


@pytest.mark.parametrize("writes", [True, False], ids=["another folder", "no checkpoints"])
def test_a_restart_leaves_the_checkpoints_it_does_not_replace(kernels, tmp_path, written, writes):
    ranks, source = written
    root = tmp_path / "copy"
    shutil.copytree(source, root)
    saved, other = root / "out_checkpoints", root / "other"
    shutil.copytree(saved, other)
    restart = {"restart_from": str(saved), "restart_step": 2}
    if writes:
        restart.update(checkpoint_frequency=1, checkpoint_directory=str(other))
    raw = prog.deck("reference", root, "out", ranks=ranks > 0, steps=3, restart=restart)
    prog.launch(kernels, ranks, prog.simulate, raw)
    for folder in (saved, other):
        assert _manifests(folder) == ["step_00000002.json", "step_00000003.json"]


def test_a_new_run_sets_the_checkpoints_of_the_earlier_one_aside(kernels, tmp_path, written):
    ranks, source = written
    root = tmp_path / "copy"
    shutil.copytree(source, root)
    restart = {"checkpoint_frequency": 1}
    raw = prog.deck("reference", root, "out", ranks=ranks > 0, steps=1, restart=restart)
    prog.launch(kernels, ranks, prog.simulate, raw)
    names = _manifests(root / "out_checkpoints")
    assert [name for name in names if "abandoned" not in name] == ["step_00000001.json"]
    aside = [name.split(".")[0] for name in names if "abandoned" in name]
    assert aside == ["step_00000002", "step_00000003"]
    # Nothing is deleted.
    assert len(list((root / "out_checkpoints").glob("*.npz"))) == 3 * max(ranks, 1)
