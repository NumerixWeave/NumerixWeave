"""A stopped and resumed TiFFT run against the uninterrupted one, bit for bit.

Serial and on R = 1, 2, 3 loopback ranks. Compared are the fields and the solver numbers of every
step after the stop and the files of both runs: the dumps from before and after the stop, their
index, the steps of the manifest and the CSV files. Every run is a launch of its own.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import tifft_restart_programs as prog
from tifft_restart_programs import CASES, CUT, STEPS

from tifft.parallel.export import read_index
from tifft.Sim_managers.factories.output_factory import DUMP_RECORD

SERIAL = 0
"""In place of a number of ranks."""
SOME = ["reference", "damage-jacobi", "j2", "finite-j2-inclusion"]
FIELDS = ("strain", "stress", "damage")
NUMBERS = ("iterations", "newton", "residual", "threshold", "scale", "reference", "phase")
RECORDS = ("manifest.json", "shards_index.json", DUMP_RECORD)
"""They name the options or the identity of their run, so a part of each is compared."""


def _assert_same_steps(whole, resumed, first):
    for ours, theirs in zip(resumed, whole, strict=True):
        assert len(theirs) == STEPS and len(ours) == STEPS - first
        for k, (got, want) in enumerate(zip(ours, theirs[first:], strict=True), first):
            for name in FIELDS:
                np.testing.assert_array_equal(got[name], want[name], err_msg=f"step {k} {name}")
            assert set(got["history"]) == set(want["history"])
            for name, value in want["history"].items():
                np.testing.assert_array_equal(got["history"][name], value, err_msg=f"step {k}")
            for a, b in zip(got["average"], want["average"], strict=True):
                np.testing.assert_array_equal(a, b)
            assert {key: got[key] for key in NUMBERS} == {key: want[key] for key in NUMBERS}, k


def _output(folder):
    """The files of a run by name: the arrays of an archive, the bytes of any other file."""
    found = {}
    for path in folder.rglob("*"):
        if not path.is_file() or path.name in RECORDS:
            continue
        name = str(path.relative_to(folder))
        if path.suffix == ".npz":
            with np.load(path) as archive:
                found[name] = {k: (archive[k].shape, archive[k].tobytes()) for k in archive.files}
        else:
            found[name] = path.read_bytes()
    return found


def _assert_same_files(root, whole, resumed, ranks):
    want, got = _output(root / whole), _output(root / resumed)
    assert sorted(got) == sorted(want)
    assert not [name for name, content in want.items() if got[name] != content]
    names = (whole, resumed)
    manifests = [json.loads((root / name / "manifest.json").read_text()) for name in names]
    assert manifests[1]["steps"] == manifests[0]["steps"]
    assert manifests[1]["n_steps"] == manifests[0]["n_steps"] == STEPS
    if ranks == SERIAL:
        record = json.loads((root / resumed / DUMP_RECORD).read_text())
        assert [entry["step"] for entry in record["steps"]] == list(range(STEPS))
    else:
        indices = [read_index(root / name) for name in names]
        assert indices[1].pop("identity")
        assert indices[1] == indices[0]
    for kind in ("solver_iteration", "step_diagnostics"):
        rows = [(root / f"{name}_{kind}.csv").read_bytes() for name in names]
        assert rows[1] == rows[0] and rows[0].count(b"\n") > STEPS


def _stop_and_resume(kernels, root, case, ranks, *, cut=CUT, first_steps=None, **output):
    """Run ``case`` whole, and run it to ``first_steps`` and continue it from step ``cut``."""
    slabs = ranks != SERIAL
    whole = prog.deck(case, root, "whole", ranks=slabs, steps=STEPS, **output)
    write = {"checkpoint_frequency": cut}
    first = prog.deck(
        case, root, "split", ranks=slabs, steps=first_steps or cut, restart=write, **output
    )
    read = {"restart_from": str(root / "split_checkpoints"), "restart_step": cut}
    second = prog.deck(case, root, "split", ranks=slabs, steps=STEPS, restart=read, **output)
    uninterrupted = prog.launch(kernels, ranks, prog.simulate, whole)
    stopped = prog.launch(kernels, ranks, prog.simulate, first)
    # Writing checkpoints changes no bit either.
    for theirs, ours in zip(uninterrupted, stopped, strict=True):
        np.testing.assert_array_equal(ours[-1]["strain"], theirs[len(ours) - 1]["strain"])
    resumed = prog.launch(kernels, ranks, prog.simulate, second)
    _assert_same_steps(uninterrupted, resumed, cut)
    _assert_same_files(root, "whole", "split", ranks)
    return uninterrupted


@pytest.mark.parametrize(
    ("ranks", "case"),
    [*((ranks, case) for ranks in (SERIAL, 3) for case in CASES),
     *((ranks, case) for ranks in (1, 2) for case in SOME)],
)  # fmt: skip
def test_a_resumed_run_has_the_bits_of_the_whole_run(kernels, tmp_path, ranks, case):
    by_rank = _stop_and_resume(kernels, tmp_path, case, ranks)
    # The checkpoint had something to carry: the state at the stop is not the initial one.
    stop = [history[CUT - 1] for history in by_rank]
    if case.startswith(("damage", "slabs")):
        assert max(step["damage"].max() for step in stop) > 0.02
    if "j2" in case:
        assert max(step["history"]["peeq"].max() for step in stop) > 1e-5
    if case == "slabs-without-damage" and ranks == 3:
        assert stop[-1]["damage"].max() == 0.0


def test_a_resumed_run_with_an_analytic_seed_has_the_bits_of_the_whole_run(kernels, tmp_path):
    (history,) = _stop_and_resume(kernels, tmp_path, "seeded", SERIAL)
    assert history[CUT - 1]["damage"].max() > 0.05


@pytest.mark.slow
@pytest.mark.parametrize("ranks", [SERIAL, 2])
def test_a_resumed_oriented_hill_run_has_the_bits_of_the_whole_run(kernels, tmp_path, ranks):
    by_rank = _stop_and_resume(kernels, tmp_path, "hill", ranks)
    assert max(history[CUT - 1]["history"]["peeq"].max() for history in by_rank) > 1e-5


@pytest.mark.parametrize("ranks", [SERIAL, 2])
@pytest.mark.parametrize("case", ["damage-jacobi", "j2", "stvk"])
def test_a_first_step_without_a_load_increment_keeps_the_stress(kernels, tmp_path, ranks, case):
    """The step is accepted without a mechanical solve, so its stress is that of the checkpoint."""
    by_rank = _stop_and_resume(kernels, tmp_path, case, ranks, cut=STEPS - 1)
    if case != "damage-jacobi":  # a second pass of the stagger would solve again
        assert by_rank[0][-1]["iterations"] == 0
    assert np.abs(by_rank[0][-1]["stress"]).max() > 0.0


@pytest.mark.parametrize("ranks", [SERIAL, 3])
def test_the_dumps_after_the_checkpoint_are_written_again(kernels, tmp_path, ranks):
    """The first run went on past the checkpoint; the time series is continued."""
    _stop_and_resume(kernels, tmp_path, "reference", ranks, first_steps=STEPS, format="vti")
    if ranks == SERIAL:
        assert (tmp_path / "split/cell.pvd").read_text().count("<DataSet") == STEPS


@pytest.mark.parametrize("serial_first", [True, False])
def test_a_checkpoint_goes_from_the_serial_run_to_one_slab_and_back(
    kernels, tmp_path, serial_first
):
    """The two transforms differ in round-off, so the runs agree to the tolerance of the solver, and
    the restart says so."""
    case, slab_first = "tight", not serial_first
    write = {"checkpoint_frequency": CUT, "checkpoint_directory": str(tmp_path / "saved")}
    read = {"restart_from": str(tmp_path / "saved")}
    whole = prog.deck(case, tmp_path, "whole", ranks=slab_first, steps=STEPS)
    first = prog.deck(case, tmp_path, "first", ranks=slab_first, steps=CUT, restart=write)
    second = prog.deck(case, tmp_path, "second", ranks=serial_first, steps=STEPS, restart=read)
    (want,) = prog.launch(kernels, 1, prog.simulate, whole)
    prog.launch(kernels, 1, prog.simulate, first)
    manifest = json.loads((tmp_path / "saved" / f"step_{CUT:08d}.json").read_text())
    transform = manifest["controls"]["route"]["fft_backend"]
    assert transform.startswith("x_slab") == slab_first
    [(got, (message,))] = prog.launch(kernels, 1, prog.simulate_and_log, second)
    assert f"fft_backend was {transform!r}" in message and "round-off" in message
    assert len(got) == STEPS - CUT
    for ours, theirs in zip(got, want[CUT:], strict=True):
        for name in FIELDS:  # the stagger stops at an increment of 1e-8
            scale = np.abs(theirs[name]).max()
            np.testing.assert_allclose(ours[name], theirs[name], rtol=0.0, atol=1e-7 * scale)


@pytest.mark.parametrize("ranks", [SERIAL, 2])
def test_the_latest_checkpoint_is_never_one_of_an_abandoned_run(kernels, tmp_path, ranks):
    slabs, saved = ranks != SERIAL, tmp_path / "out_checkpoints"

    def out(steps, **restart):
        every = {"checkpoint_frequency": 1, **restart}
        return prog.deck("reference", tmp_path, "out", ranks=slabs, steps=steps, restart=every)

    whole = prog.launch(kernels, ranks, prog.simulate, out(STEPS, keep_last=9))
    second = out(2, restart_from=str(saved), restart_step=1, keep_last=2)
    prog.launch(kernels, ranks, prog.simulate, second)
    names = sorted(path.name for path in saved.glob("*.json"))
    assert [name for name in names if "abandoned" not in name] == [
        "step_00000001.json",
        "step_00000002.json",
    ]
    assert len(names) == 2 + 3  # the steps 2, 3 and 4 of the first run
    again = out(STEPS, restart_from=str(saved))
    results = prog.launch(kernels, ranks, prog.simulate_and_log, again)
    _assert_same_steps(whole, [history for history, _ in results], 2)
    # The device and the transform are those of the first run, so there is nothing to say.
    assert [messages for _, messages in results] == [[]] * len(results)
