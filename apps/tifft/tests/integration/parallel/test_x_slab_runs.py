"""``parallel.decomposition: x_slab`` through the manager on loopback CPU ranks.

The reference is the serial run of the same config in a process of its own. It takes the full
complex transform of nine components and the recurrence of a serial solver, so it shares neither
the transform nor the reductions with the ranks.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pytest
import tifft_slab_run_programs as prog
from tifft_restart_programs import launch, launch_each

from tifft.parallel.export import export_shards, read_index
from tifft.parallel.output import INDEX_FILE, INDEX_FORMAT, INDEX_VERSION, shard_name

TOLERANCE = 1e-8
"""Of the largest value of a field. The solvers stop at a relative residual of 1e-10."""


def _close(got, want, tolerance=TOLERANCE):
    scale = np.abs(want).max()
    assert np.isfinite(got).all()
    assert np.abs(got - want).max() <= tolerance * scale


def _joined(by_rank, step, name):
    return np.concatenate([history[step][name] for history, _ in by_rank])


REFERENCE = {"preconditioner": "reference_green"}

CASES = {
    # ranks, dims, changes of the config
    "two": (2, (7, 6, 5), {}),
    "three-checked": (3, (7, 6, 5), {"parallel": {"check_exchanges": True}}),
    "spheres": (2, (8, 7, 6), {"spheres": True}),
    "rotated": (3, (8, 5, 4), {"fft": {"mechanical_scheme": "rotated", "nyquist": "native"}}),
    "fd": (2, (5, 7, 6), {"fft": {"mechanical_scheme": "fd"}}),
    "central": (2, (6, 5, 4), {"fft": {"mechanical_scheme": "central", "nyquist": "plane"}}),
    "minres": (2, (5, 4, 6), {"mechanical": {"linear_solver": "minres"}}),
    "bicgstab": (2, (5, 4, 6), {"mechanical": {"linear_solver": "bicgstab"}}),
    "gmres": (2, (5, 4, 6), {"mechanical": {"linear_solver": "gmres"}}),
    "fgmres": (2, (5, 4, 6), {"mechanical": {"linear_solver": "fgmres"}}),
    "reference-cg": (3, (7, 6, 5), {"mechanical": REFERENCE, "parallel": {"check_exchanges": True}}),
    "reference-bicgstab": (2, (5, 4, 6), {"mechanical": {"linear_solver": "bicgstab", **REFERENCE},
                    "fft": {"mechanical_scheme": "fd"}}),
    "reference-gmres": (2, (6, 5, 4), {"mechanical": {"linear_solver": "gmres", **REFERENCE},
                    "fft": {"mechanical_scheme": "central", "nyquist": "plane"}}),
    "reference-fgmres": (3, (8, 5, 4), {"mechanical": {"linear_solver": "fgmres", **REFERENCE},
                    "fft": {"mechanical_scheme": "rotated", "nyquist": "native"}}),
}  # fmt: skip


class Run(NamedTuple):
    """The decks of a case, and what ``simulate`` returns for its serial run and for every rank."""

    folder: Path
    serial_deck: dict
    slab_deck: dict
    serial: tuple
    by_rank: list


def _runs_of(kernels, root, cases) -> dict[str, Run]:
    """The runs of ``cases``, serial and on ranks. The cases with one number of ranks share a launch,
    because starting a process takes as long as many of these runs."""
    decks = {}
    for name, (_, dims, changes) in cases.items():
        folder = root / name
        folder.mkdir()
        whole = {key: value for key, value in changes.items() if key != "parallel"}
        serial_deck = prog.deck(folder, "serial", dims, ranks=False, **whole)
        decks[name] = (folder, serial_deck, prog.deck(folder, "slabs", dims, **changes))
    arguments = [(serial_deck,) for _, serial_deck, _ in decks.values()]
    launched = launch_each(kernels, 1, prog.simulate, arguments)
    serial = {name: run for name, [run] in zip(cases, launched, strict=True)}
    found = {}
    for size in sorted({ranks for ranks, _, _ in cases.values()}):
        names = [name for name, (ranks, _, _) in cases.items() if ranks == size]
        arguments = [(decks[name][2],) for name in names]
        launched = launch_each(kernels, size, prog.simulate, arguments)
        for name, by_rank in zip(names, launched, strict=True):
            found[name] = Run(*decks[name], serial[name], by_rank)
    return found


@pytest.fixture(scope="module")
def elastic_runs(kernels, tmp_path_factory):
    return _runs_of(kernels, tmp_path_factory.mktemp("elastic"), CASES)


@pytest.fixture(scope="module")
def norms(kernels, elastic_runs):
    """Per case the residual norm of the serial operator at each strain field of the ranks."""
    arguments = [
        (run.serial_deck, [_joined(run.by_rank, k, "strain") for k in range(3)])
        for run in elastic_runs.values()
    ]
    found = launch_each(kernels, 1, prog.serial_residuals, arguments)
    return {name: norms for name, [norms] in zip(elastic_runs, found, strict=True)}


@pytest.mark.parametrize("case", CASES)
def test_the_ranks_reproduce_the_serial_run(elastic_runs, norms, case):
    changes = CASES[case][2]
    _, _, _, (serial, serial_modes), by_rank = elastic_runs[case]

    steps = range(len(serial))
    assert len(serial) == 3
    assert all(modes == serial_modes == {"linear"} for _, modes in by_rank)
    for k in steps:
        for name in ("strain", "stress"):
            _close(_joined(by_rank, k, name), serial[k][name])
        for history, _ in by_rank:
            own, first = history[k], by_rank[0][0][k]
            for got, want in zip(own["average"], serial[k]["average"], strict=True):
                _close(got, want)
            # The decisions of a step rest on these, so they must not differ in one bit.
            for key in ("residual", "threshold", "scale", "iterations", "reference"):
                assert own[key] == first[key]
            # A reference from one slab would still converge, with another preconditioner.
            if "preconditioner" in changes.get("mechanical", {}):
                assert own["reference"] == pytest.approx(serial[k]["reference"], rel=1e-10)
                assert own["applications"] > 0
            else:
                assert own["reference"] is None
            assert own["scale"] == pytest.approx(serial[k]["scale"], rel=TOLERANCE)
            assert 0.0 < own["residual"] <= own["threshold"]
            assert own["certificate"]["converged"]
            assert own["certificate"]["final_true_residual"] == pytest.approx(
                own["residual"], abs=1e-13 * own["scale"]
            )
    # The fields vary along the cut: the same stress one plane further is far off.
    stress = _joined(by_rank, 0, "stress")
    assert np.abs(np.roll(stress, 1, axis=0) - serial[0]["stress"]).max() > 1e-3 * abs(stress).max()

    # The reported residual is the equilibrium residual of the serial operator.
    for k, norm in enumerate(norms[case]):
        reported = by_rank[0][0][k]
        assert norm == pytest.approx(reported["residual"], abs=1e-13 * reported["scale"])


NEWTON_CASES = {
    # ranks, dims, changes of the config
    "elastic": (2, (5, 4, 6), {
        "mechanical": {**prog.NEWTON, "type": "implicit_stag", "nonlinear_mode": "newton",
                       "nk_eta_choice": "eisenstat_walker", "nk_line_search": False,
                       "newton_maxiter": 40}}),
    "j2": (2, (7, 6, 5), {"law": "j2"}),
    "j2-inclusion": (3, (8, 5, 4), {
        "law": "j2-inclusion", "parallel": {"check_exchanges": True},
        "mechanical": {"linear_solver": "fgmres", "type": "implicit_stag"},
        "fft": {"mechanical_scheme": "rotated", "nyquist": "native"}}),
    "stvk": (2, (5, 4, 3), {"law": "stvk"}),
    "finite-j2-two": (2, (3, 3, 3), {"law": "finite-j2"}),
    "finite-j2-three": (3, (3, 3, 3), {
        "law": "finite-j2", "mechanical": {"linear_solver": "fgmres"}}),
    "finite-j2-inclusion": (3, (6, 3, 3), {"law": "finite-j2-inclusion"}),
}  # fmt: skip


def test_one_rank_warns_about_layers_that_the_ranks_share(kernels, tmp_path):
    """Layers normal to the cut: no rank holds all of them after the start."""
    phase = np.ones((4, 3, 3), dtype=np.int32)
    phase[0] = 0
    np.savez(tmp_path / "layers.npz", phase=phase)
    deck = prog.deck(tmp_path, "slabs", phase.shape)
    deck["microstructure"]["params"]["path"] = str(tmp_path / "layers.npz")
    first, second = launch(kernels, 2, prog.layer_warnings, deck)
    assert len(first) == 1 and "layers normal to x (4 voxels)" in first[0]
    assert second == []


def _check_newton_runs(serial, by_rank, tolerance=1e-7):
    """The runs took the same Newton steps to the same fields; returns the joined histories."""
    joined = []
    for k, want in enumerate(serial):
        fields = {name: (_joined(by_rank, k, name), want[name]) for name in ("strain", "stress")}
        # One action of the projected tangent on the same random field.
        fields["tangent"] = (_joined(by_rank, k, "tangent"), want["tangent"])
        plastic = {
            name: np.concatenate([history[k]["history"][name] for history, _ in by_rank])
            for name in want["history"]
        }
        joined.append(plastic)
        for name, value in plastic.items():
            fields[name] = (value, want["history"][name])
        for got, reference in fields.values():
            _close(got, reference, tolerance)
        first = by_rank[0][0][k]
        for history, _ in by_rank:
            own = history[k]
            for key in ("residual", "threshold", "scale", "iterations", "newton"):
                assert own[key] == first[key], key
            for got, average in zip(own["average"], want["average"], strict=True):
                _close(got, average, tolerance)
        assert first["newton"] == want["newton"]
        for history, _ in by_rank:
            for key in ("restart_escalations", "effective_restart"):
                assert history[k]["linear work"][key] == want["linear work"][key], key
        assert first["scale"] == pytest.approx(want["scale"], rel=tolerance)
        assert first["residual"] <= first["threshold"]
    assert max(step["newton"] for step in serial) > 1
    return joined


def _check_plastic_path(joined):
    """Every voxel keeps its plastic strain, and the last increment unloads some elastically."""
    peeq = [step["peeq"] for step in joined]
    for before, after in itertools.pairwise(peeq):
        assert (after >= before - 1e-14).all()
    yielded = peeq[-2] > 1e-5
    assert yielded.any()
    assert np.isclose(peeq[-1], peeq[-2], rtol=0.0, atol=1e-14)[yielded].any()


@pytest.fixture(scope="module")
def newton_runs(kernels, tmp_path_factory):
    return _runs_of(kernels, tmp_path_factory.mktemp("newton"), NEWTON_CASES)


@pytest.mark.parametrize("case", NEWTON_CASES)
def test_newton_steps_on_ranks_reproduce_the_serial_run(newton_runs, case):
    folder, _, slab_deck, (serial, modes), by_rank = newton_runs[case]

    assert len(serial) == 3
    assert all(own == modes == {"newton"} for _, own in by_rank)
    joined = _check_newton_runs(serial, by_rank)
    if "j2" in case:
        _check_plastic_path(joined)
    if "inclusion" in case:  # the slabs without a plastic voxel take the same steps
        assert joined[1]["peeq"].max() > 1e-4
        assert by_rank[-1][0][1]["history"]["peeq"].max() == 0.0
    if case == "stvk":  # the last step returns to the first
        _close(_joined(by_rank, 2, "stress"), _joined(by_rank, 0, "stress"), 1e-6)
        assert np.abs(serial[1]["strain"] - np.swapaxes(serial[1]["strain"], -1, -2)).max() > 0.1

    export_shards(folder / "slabs")
    name = "cell_t000002.npz"
    with np.load(folder / "serial" / name) as want, np.load(folder / "slabs" / name) as got:
        assert set(got.files) == set(want.files) == set(slab_deck["output"]["fields"])
        for field in want.files:
            _close(got[field], want[field], 1e-7)


def test_a_stalled_linear_solve_widens_the_restart_of_every_rank(kernels, tmp_path):
    """Four Krylov iterations cannot reach the forcing term, so each step widens the restart after
    its first Newton step, from the configured length to the configured ceiling."""
    law = {
        "law": "j2",
        "mechanical": {
            "krylov_restart": 2,
            "krylov_max_restart": 4,
            "nk_krylov_maxiter": 4,
            "newton_maxiter": 80,
        },
    }
    dims, stall_ratio = (7, 6, 5), 1e-6
    serial_deck = prog.deck(tmp_path, "serial", dims, ranks=False, **law)
    slab_deck = prog.deck(tmp_path, "slabs", dims, **law)
    [(serial, _)] = launch(kernels, 1, prog.simulate, serial_deck, stall_ratio)
    by_rank = launch(kernels, 2, prog.simulate, slab_deck, stall_ratio)
    _check_newton_runs(serial, by_rank)
    for k, want in enumerate(serial):
        assert want["linear work"]["restart_escalations"] == 1
        assert want["linear work"]["effective_restart"] == 4
        assert by_rank[0][0][k]["iterations"] == want["iterations"]


@pytest.mark.parametrize(
    ("law", "ranks", "dims"),
    [("j2", 2, (7, 6, 5)), ("finite-j2", 3, (3, 3, 3))],
    ids=["small", "finite"],
)
def test_the_retry_after_a_rejected_line_search_has_the_tangent_of_its_base(
    kernels, tmp_path, law, ranks, dims
):
    """The retry on ranks, and the same increments accepted without one in a serial run."""
    room = {"krylov_restart": 50, "krylov_max_restart": 100}
    serial_deck = prog.deck(tmp_path, "serial", dims, ranks=False, law=law, mechanical=room)
    slab_deck = prog.deck(tmp_path, "slabs", dims, law=law, mechanical=room)
    [(_, serial)] = launch(kernels, 1, prog.stepped, serial_deck, False)
    by_rank = launch(kernels, ranks, prog.retried, slab_deck)
    for _, (base, _, retry), widened in by_rank:
        np.testing.assert_array_equal(retry, base)
        assert widened[1] >= 1 and widened == by_rank[0][2]
    base, trial = (np.concatenate([tangents[k] for _, tangents, _ in by_rank]) for k in (0, 1))
    assert np.abs(trial - base).max() > 1e-3 * np.abs(base).max()
    for name, want in serial.items():
        _close(np.concatenate([state[name] for state, *_ in by_rank]), want, 1e-7)


@pytest.mark.slow
def test_oriented_hill_plasticity_on_ranks_reproduces_the_serial_run(kernels, tmp_path):
    [(serial, _)] = launch(
        kernels, 1, prog.simulate, prog.hill_deck(tmp_path, "serial", ranks=False)
    )
    by_rank = launch(kernels, 2, prog.simulate, prog.hill_deck(tmp_path, "slabs"))
    assert len(serial) == 3
    _check_plastic_path(_check_newton_runs(serial, by_rank))
    # Neighbouring planes differ, so a slab with the planes of another one would be far off.
    for field in (serial[-1]["stress"], serial[-1]["history"]["peeq"], serial[-1]["tangent"]):
        for shift in (1, 2):
            distance = np.abs(np.roll(field, shift, axis=0) - field)
            assert distance.reshape(len(field), -1).max(axis=1).min() > 1e-3 * np.abs(field).max()


@pytest.mark.parametrize(
    ("law", "ranks", "dims"),
    [("j2", 2, (7, 6, 5)), ("finite-j2", 3, (3, 3, 3))],
    ids=["small", "finite"],
)
def test_a_rejected_increment_leaves_no_trace_on_any_rank(kernels, tmp_path, law, ranks, dims):
    serial_deck = prog.deck(tmp_path, "serial", dims, ranks=False, law=law)
    slab_deck = prog.deck(tmp_path, "slabs", dims, law=law)
    [(_, serial)] = launch(kernels, 1, prog.stepped, serial_deck, False)
    clean = launch(kernels, ranks, prog.stepped, slab_deck, False)
    replayed = launch(kernels, ranks, prog.stepped, slab_deck, True)
    for outcomes, _ in replayed:
        # Rank by rank the same verdict on the same residual, and nothing committed.
        assert outcomes == replayed[0][0]
        assert [(converged, changed) for converged, _, changed in outcomes] == [(False, [])] * 2
    for name, want in serial.items():
        for (_, accepted), (_, state) in zip(clean, replayed, strict=True):
            np.testing.assert_array_equal(state[name], accepted[name])
        _close(np.concatenate([state[name] for _, state in replayed]), want, 1e-7)
    assert serial["ep_t" if law == "finite-j2" else "peeq_t"].max() > 1e-4


DAMAGE_CASES = {
    # ranks, dims, changes of the config
    "het-jacobi": (2, (7, 6, 5), {"damage": "het"}),
    "hom-spectral": (3, (8, 5, 4), {
        "damage": "hom", "phi_solver": {"preconditioner": "history_spectral"},
        "stagger": {"stagger_norm": "max_abs", "max_stagger": 200},
        "parallel": {"check_exchanges": True},
        "mechanical": {"linear_solver": "gmres"}}),
    "het-plain": (2, (6, 5, 4), {
        "damage": "het", "phi_solver": {"preconditioner": "none"},
        "stagger": {"stagger_norm": "relative_l2", "max_stagger": 200, "tangent_floor_over_a0": 4.0},
        "mechanical": {"linear_solver": "minres"},
        "fft": {"mechanical_scheme": "rotated", "nyquist": "plane"}}),
    "het-spectral": (2, (5, 4, 6), {
        "damage": "het", "phi_solver": {"preconditioner": "history_spectral"},
        "mechanical": {"linear_solver": "bicgstab"}, "fft": {"mechanical_scheme": "fd"}}),
    "slabs-without-damage": (3, (8, 5, 4), {
        "damage": "inclusion", "mechanical": {"linear_solver": "fgmres", **REFERENCE}}),
}  # fmt: skip


EARLY_STOP = {
    "mechanical": {"rtol": 1e-6},
    "phi_solver": {"rtol": 1e-6},
    "stagger": {"stagger_phi_tol": 1e-4, "stagger_strain_tol": 1e-4},
}
"""The ranks take the iterations of the serial solves, so the two runs agree to round-off however early
the solves stop."""


@pytest.fixture(scope="module")
def damage_runs(kernels, tmp_path_factory):
    cases = {}
    for name, (ranks, dims, changes) in DAMAGE_CASES.items():
        early = {key: {**value, **changes.get(key, {})} for key, value in EARLY_STOP.items()}
        cases[name] = (ranks, dims, {**changes, **early})
    return _runs_of(kernels, tmp_path_factory.mktemp("damage"), cases)


@pytest.mark.parametrize("case", DAMAGE_CASES)
def test_staggered_damage_on_ranks_reproduces_the_serial_run(damage_runs, case):
    _, _, _, (serial, modes), by_rank = damage_runs[case]

    assert len(serial) == 3
    assert all(own == modes == {"linear"} for _, own in by_rank)
    for k, want in enumerate(serial):
        # Both runs stop after the same pass.
        for name in ("strain", "stress", "damage"):
            _close(_joined(by_rank, k, name), want[name], 1e-7)
        first = by_rank[0][0][k]
        assert first["phase"]["stagger_converged"]
        assert first["phase"]["stagger_iterations"] == want["phase"]["stagger_iterations"] >= 2
        for history, _ in by_rank:
            # The ranks decide on these alone, so they must not differ in one bit.
            for key in ("phase", "residual", "threshold", "scale", "iterations", "reference"):
                assert history[k][key] == first[key], key
            for got, average in zip(history[k]["average"], want["average"], strict=True):
                _close(got, average, 1e-7)
    assert serial[0]["phase"]["stagger_iterations"] > 2
    damage = [_joined(by_rank, k, "damage") for k in range(3)]
    assert 0.02 < damage[1].max() < 1.0
    # The last increment unloads the volume: without the retained history the damage would vanish.
    assert damage[2].sum() > 0.99 * damage[1].sum()
    if case == "slabs-without-damage":
        assert by_rank[-1][0][1]["damage"].max() == 0.0


def test_a_failed_phase_solve_is_raised_and_rolled_back_on_every_rank(kernels, tmp_path):
    slab_deck = prog.deck(tmp_path, "slabs", (6, 5, 4), damage="het", phi_solver={"maxiter": 1})
    results = launch(kernels, 2, prog.rejected, slab_deck)
    for (kind, message), left in results:
        assert kind == "RuntimeError"
        assert "Phase-field solve did not converge at step 0" in message
        assert message == results[0][0][1]
        assert left == [0.0, 0.0, 0.0]


@pytest.mark.parametrize(
    ("file_format", "schedule", "dumped"),
    [
        ("npz", {"frequency": 2}, [0, 2]),
        ("vti", {"mode": "time_interval", "time_interval": 1.5}, [2]),
    ],
)
def test_the_export_writes_the_files_of_the_serial_run(
    kernels, tmp_path, file_format, schedule, dumped
):
    dims, ranks = (7, 6, 5), 3
    output = {"format": file_format, **schedule}
    serial_deck = prog.deck(tmp_path, "serial", dims, ranks=False, output=output)
    csv_files = {f"{name}_csv": tmp_path / f"{name}.csv"
                 for name in ("solver_iteration", "step_diagnostics")}  # fmt: skip
    debug = {**csv_files, "print_solver_diagnostics": True}
    slab_deck = prog.deck(tmp_path, "slabs", dims, output=output, debug=debug)
    launch(kernels, 1, prog.simulate, serial_deck)
    by_rank = launch(kernels, ranks, prog.simulate, slab_deck)
    serial, slabs = tmp_path / "serial", tmp_path / "slabs"

    # One rank reports for all: a header and one row per step.
    for path in csv_files.values():
        rows = path.read_text().splitlines()
        assert len(rows) == 4
        column = rows[0].split(",").index("mech_final_true_residual")
        assert [float(row.split(",")[column]) for row in rows[1:]] == [
            record["residual"] for record in by_rank[0][0]
        ]
    index = read_index(slabs)
    assert index["complete"] is True
    assert [step["step"] for step in index["steps"]] == dumped
    assert index["x_ranges"] == [[0, 3], [3, 5], [5, 7]]
    for step in index["steps"]:
        history = by_rank[0][0][step["step"]]
        for name, average in zip(("strain", "stress"), history["average"], strict=True):
            np.testing.assert_array_equal(step["fields"][name]["average"], average)
        assert "average" not in step["fields"]["phase_indicator"]
    assert not list(slabs.glob("cell*"))  # nothing of the whole grid is written by the run

    manifest = json.loads((slabs / "manifest.json").read_text())
    reference = json.loads((serial / "manifest.json").read_text())
    assert manifest["steps"] == reference["steps"]
    assert manifest["experimental_options"] == ["parallel.decomposition"]
    assert manifest["fft_backend"] == "x_slab_numpy_on_fields"
    assert manifest["mechanical_backend"] == "x_slab"
    assert manifest["parallel"] == {
        "decomposition": "x_slab",
        "ranks": ranks,
        "x_ranges": index["x_ranges"],
        "transport": "loopback",
        "reductions": "host",
    }

    export_shards(slabs)
    names = {p.relative_to(serial) for p in serial.rglob("*") if p.is_file()}
    exported = {p.relative_to(slabs) for p in slabs.rglob("*") if p.is_file()}
    assert names <= exported
    fields = {"stress", "strain", "damage", "phase_indicator"}
    for number in dumped:
        if file_format == "npz":
            with (
                np.load(serial / f"cell_t{number:06d}.npz") as want,
                np.load(slabs / f"cell_t{number:06d}.npz") as got,
            ):
                assert set(got.files) == set(want.files) == fields
                pairs = {name: (got[name], want[name]) for name in fields}
        else:
            folder = f"_chunks/step_{number:06d}"
            meta = json.loads((slabs / folder / "meta.json").read_text())
            assert meta == json.loads((serial / folder / "meta.json").read_text())
            pairs = {
                name: tuple(
                    np.fromfile(root / folder / f"{name}.bin", dtype=spec["dtype"]).reshape(
                        spec["shape"]
                    )
                    for root in (slabs, serial)
                )
                for name, spec in meta["fields"].items()
            }
        for name, (got, want) in pairs.items():
            assert (got.dtype, got.shape) == (want.dtype, want.shape)
            if name in ("stress", "strain"):
                np.testing.assert_array_equal(got, _joined(by_rank, number, name))
                _close(got, want)
            else:
                np.testing.assert_array_equal(got, want)
    if file_format == "vti":
        assert (slabs / "cell.pvd").read_text() == (serial / "cell.pvd").read_text()


def test_a_rerun_that_dumps_nothing_replaces_the_results_of_the_first(kernels, tmp_path):
    first = prog.deck(tmp_path, "out", (5, 4, 6), steps=1)
    never = {"mode": "time_interval", "time_interval": 100.5}
    second = prog.deck(tmp_path, "out", (5, 4, 6), steps=1, output=never)
    launch(kernels, 2, prog.simulate, first)
    assert [step["step"] for step in read_index(tmp_path / "out")["steps"]] == [0]
    launch(kernels, 2, prog.simulate, second)
    index = read_index(tmp_path / "out")
    assert index["steps"] == [] and index["complete"]
    assert not list((tmp_path / "out/shards").rglob("*.bin"))
    assert export_shards(tmp_path / "out") == []


def _windows(shape):
    return {shape[k : k + 3] for k in range(len(shape) - 2)}


def test_the_record_of_fields_follows_their_trees(kernels):
    """The storage test below finds nothing that this record misses."""
    dims = (4, 3, 2)
    double, vector, integer = [(dims, 192)], [(dims, 96)] * 2, [(dims, 96)]
    [seen] = launch(kernels, 1, prog.recorded_fields, dims)
    assert {name: sorted(found) for name, found in seen.items()} == {
        "empty": [],
        "dropped": double,
        "two trees": sorted(double + vector),
        "first destroyed": vector,
        "number used again": sorted(vector + integer),
        "all destroyed": [],
        "waiting": double,
        "on the root": double,
    }


@pytest.mark.parametrize(
    "changes",
    [{}, {"mechanical": REFERENCE}, {"damage": "het"}, {"law": "finite-j2-inclusion"}],
    ids=["none", "reference", "damage", "finite-plastic"],
)
def test_no_rank_holds_a_field_of_the_whole_grid(kernels, tmp_path, changes):
    dims, ranks = (9, 7, 8), 3
    nx, ny, nz = dims
    nh = nz // 2 + 1
    one_deck, slab_deck = (
        prog.deck(tmp_path, name, dims, steps=1, **changes) for name in ("one", "slabs")
    )
    [(one, _)] = launch(kernels, 1, prog.storage, one_deck)
    by_rank = launch(kernels, ranks, prog.storage, slab_deck)

    whole = {(nx, ny, nz), (nx, ny, nh), (ny, nh, nx)}
    assert any(_windows(shape) & whole for shape, _ in one["fields"])  # the search finds them
    total = sum(size for _, size in one["fields"])
    assert sum(size for found, _ in by_rank for _, size in found["fields"]) == total
    for found, (x_range, y_range) in by_rank:
        share = max((x_range[1] - x_range[0]) / nx, (y_range[1] - y_range[0]) / ny)
        assert sum(size for _, size in found["fields"]) <= share * total
        shapes = [shape for shape, _ in found["fields"]] + found["arrays"]
        assert not [shape for shape in shapes if _windows(shape) & whole]
        assert 0 < found["buffer"] <= (x_range[1] - x_range[0]) * ny * nz * 9 * 8


def test_what_cannot_start_is_refused_on_every_rank(kernels, tmp_path):
    shard = tmp_path / "taken" / shard_name(0, "stress", 0)
    shard.parent.mkdir(parents=True)
    shard.write_bytes(b"of the first run")
    index = {"format": INDEX_FORMAT, "format_version": INDEX_VERSION, "name": "first",
             "steps": [{"step": 0, "time": 0.0, "fields": {"stress": {}}}],
             "x_ranges": [[0, 7]]}  # fmt: skip
    (tmp_path / "taken" / INDEX_FILE).write_text(json.dumps(index))
    results = launch(kernels, 2, prog.refusals, prog.deck(tmp_path, "out", (7, 6, 5)))
    assert shard.read_bytes() == b"of the first run"
    assert json.loads((tmp_path / "taken" / INDEX_FILE).read_text()) == index
    for outcomes, fields, created in results:
        assert outcomes == results[0][0]
        assert {kind for kind, _ in outcomes.values()} == {"SlabRefused"}
        assert "belongs to the run 'first'" in outcomes["directory"][1]
        assert "the configs of ranks [1] differ from that of rank 0" in outcomes["configs"][1]
        assert "callables passed to UnifiedSimManager" in outcomes["overrides"][1]
        assert "2 ranks need at least as many x planes" in outcomes["planes"][1]
        assert "parallel.decomposition is 'none'" in outcomes["no decomposition"][1]
        assert fields == [] and not created


@pytest.mark.parametrize(
    ("where", "kind", "message"),
    [
        ("setup", "SlabStateError", "rank 1: FileNotFoundError: no voxel file on this node"),
        ("step", "FloatingPointError", "rank 1: "),
        ("output", "OSError", "rank 1: "),
        ("stagger csv", "OSError", "rank 0: "),
    ],
)
def test_a_failure_of_one_rank_is_raised_on_every_rank(kernels, tmp_path, where, kind, message):
    changes = {"debug": {"check_nan_inf": where == "step"}}
    if where == "stagger csv":
        changes = {"damage": "het", "debug": {"solver_iteration_csv": str(tmp_path / "rows.csv")}}
    deck = prog.deck(tmp_path, "out", (7, 6, 5), **changes)
    results = launch(kernels, 3, prog.failure, deck, where)
    for got, text in results:
        assert got == kind
        assert message in text
    if where == "step":
        assert "debug.check_nan_inf" in results[0][1]
    if where == "output":
        assert "no space left on this node" in results[0][1]
        index = read_index(tmp_path / "out")
        assert [step["step"] for step in index["steps"]] == [0] and not index["complete"]
        assert not [p for p in (tmp_path / "out/shards/step_000001").iterdir() if p.is_file()]
        [exported] = export_shards(tmp_path / "out")
        assert exported.name == "cell_t000000.npz"
