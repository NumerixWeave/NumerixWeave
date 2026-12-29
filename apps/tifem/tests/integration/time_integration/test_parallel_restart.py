"""Restarted runs on several ranks against the uninterrupted ones, bit for bit.

Every case runs once with a checkpoint after every step. Then its folder is copied, as a run leaves
it that was killed after its last step, and a new launch goes on from an earlier checkpoint in the
copy. Compared are

- the number, end time, dt, iterations, cuts and damage sweeps of every step taken again, on every
  rank;
- the checkpoints of these steps: the controls, and the SHA-256 of every array of every rank, which
  is the whole state that a step reads;
- the output of every rank and its diagnostics file, which the restarted run continues.

There is no tolerance: with one thread per rank and fast math off both runs add the same numbers in
the same order.
"""

from __future__ import annotations

import shutil

import pytest
from _helpers import parallel_restart as prog

DYNAMIC = {"analysis": "implicit_dynamic"}
YIELDING = {
    "cycle": [[0.0, 0.0], [0.5, 0.03], [0.75, 0.027], [1.0, 0.04]],
    "force": (0.0, 0.0, 0.0),
}
"""Load to ten times the yield strain in two steps, unload and load again."""


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    """The compiled kernels of the launches of this file."""
    folder = tmp_path_factory.mktemp("kernels")
    yield folder
    shutil.rmtree(folder, ignore_errors=True)


def _run(cache, ranks, program, raw):
    results = prog.launch(cache, ranks, program, raw)
    steps = results[0][0]
    # The ranks take the same steps, and every ghost row has its owner's bits.
    assert results == [(steps, 0)] * ranks
    return steps


def _rows(root):
    """The bytes of the fields and diagnostics that the ranks wrote. The archives hold the time of
    their writing, and the records name the run."""
    out = root / "out"
    paths = [p for p in out.rglob("*") if p.is_file() and p.suffix not in {".npz", ".json"}]
    return {str(path.relative_to(out)): path.read_bytes() for path in paths}


def _restart(cache, ranks, deck, folder, cut, full):
    """Go on after the step of index ``cut`` in a copy of the run and compare with ``full``."""
    name = f"from{cut}"
    shutil.copytree(folder / "run", folder / name)
    saved = folder / name / "checkpoints"
    raw = deck(folder, name, restart={"restart_from": str(saved), "restart_step": cut})
    steps = _run(cache, ranks, prog.simulate, raw)
    assert steps == full[cut + 1 :]
    for step in range(cut + 1, len(full)):
        expected = prog.checkpoint(folder / "run" / "checkpoints", step)
        assert prog.checkpoint(saved, step) == expected, step
    # The checkpoints of the run before are aside and not the ones compared.
    assert len(list(saved.glob("*.abandoned_*.json"))) == len(full) - cut - 1
    written = _rows(folder / "run")
    assert len(written) > ranks * len(full)
    assert _rows(folder / name) == written


SPALL_RAMP = (2.0e-4, 6.0e-4)


def _spall(folder, name, **options):
    return prog.explicit_deck(folder, name, damage=True, steps=14, ramp=SPALL_RAMP, **options)


def test_yielding_and_spall_go_on_across_the_ramp_and_a_split_sweep(cache, tmp_path):
    """The far face is pulled until the elements next to it yield and break. The run goes on from
    inside the ramp; at the end of the ramp, before the step whose damage sweep is split; and after
    that step, which the reaction tangent of its last sub-sweep limits."""
    full = _run(cache, 3, prog.simulate, _spall(tmp_path, "run"))
    (split,) = [index for index, step in enumerate(full) if step[5][0] > 1]
    assert SPALL_RAMP[0] < full[split - 3][1] < SPALL_RAMP[1] == full[split - 1][1]
    assert full[split + 1][2] < 0.6 * full[split][2]
    folder = tmp_path / "run" / "checkpoints"
    for name in ("PEEQ", "Phi"):
        assert max(part.max() for part in prog.array(folder, split - 1, name)) > 0.0, name
    for cut in (split - 3, split - 1, split):
        _restart(cache, 3, _spall, tmp_path, cut, full)


def _bar(folder, name, **options):
    ramp = (0.0, 5.0e-3)
    return prog.explicit_deck(
        folder, name, damage=False, steps=22, ramp=ramp, speed=-50.0, bar=True, **options
    )


def test_the_step_limits_of_a_deforming_mesh_go_on(cache, tmp_path):
    """The bar is compressed until the checks at steps 10 and 20 cut dt and measure the stable
    Courant number again. The run goes on just before the first check, which reads the length that
    the ranks reduced at the end of the step before, and between the two, where the shape of the
    last measurement is part of the state."""
    full = _run(cache, 2, prog.simulate, _bar(tmp_path, "run"))
    dt = [step[2] for step in full]
    assert dt[9] < 0.5 * dt[8] and dt[19] < 0.5 * dt[18]
    folder = tmp_path / "run" / "checkpoints"
    for cut, measured in ((8, False), (14, True)):
        assert bool(prog.checkpoint(folder, cut)["controls"]["arrays"]) == measured
        _restart(cache, 2, _bar, tmp_path, cut, full)


def _coupled(folder, name, **options):
    return prog.coupled_deck(folder, name, steps=14, **options)


def test_johnson_cook_with_both_damage_fields_goes_on(cache, tmp_path):
    full = _run(cache, 2, prog.simulate, _coupled(tmp_path, "run"))
    _restart(cache, 2, _coupled, tmp_path, 1, full)


@pytest.mark.parametrize(
    ("family", "options"),
    [
        pytest.param("hex8", {"output_format": "vtu"}, id="quasi-static"),
        pytest.param(
            "tet4", {**DYNAMIC, "law": "neo_hookean", "initial_velocity": True}, id="newmark"
        ),
        pytest.param(
            "tet4", {**DYNAMIC, **YIELDING, "law": "viscoplastic"}, id="newmark-viscoplastic"
        ),
        pytest.param(
            "hex8",
            {
                **YIELDING,
                "law": "gtn",
                "solver": {
                    "preconditioner": "block_jacobi_coarse",
                    "rtol": 1.0e-9,
                    "atol": 1.0e-11,
                },
            },
            id="porous-coarse-correction",
        ),
    ],
)
def test_an_implicit_run_goes_on_with_a_cut_step(cache, tmp_path, family, options):
    def deck(folder, name, **run):
        return prog.implicit_deck(folder, name, family, steps=4, **run, **options)

    full = _run(cache, 3, prog.simulate_with_a_cut, deck(tmp_path, "run"))
    assert [step[4] for step in full] == [0, 1, 0, 0]
    if "cycle" in options:
        peeq = prog.array(tmp_path / "run" / "checkpoints", 1, "PEEQ")
        assert max(part.max() for part in peeq) > 0.0
    _restart(cache, 3, deck, tmp_path, 1, full)


@pytest.mark.parametrize(
    "options",
    [
        pytest.param(
            {"params": {"Gc": 8.0, "ell": 1.0, "xi": 1.0, "a1": 2.0, "a2": -0.5}},
            id="bounded-damage",
        ),
        pytest.param(
            {
                "approach": "history",
                "formulation": "total_lagrangian",
                "phi": {"type": "cg"},
            },
            id="history-drive",
        ),
    ],
)
def test_quasi_static_fracture_goes_on_with_its_damage(cache, tmp_path, options):
    """The body is damaged at both restarts. The last step moves the face back, so the damage of
    the checkpoint is its lower bound, or its largest drive is what keeps the damage."""
    path = ((0.0, 0.0), (1.0, 0.15), (2.0, 0.25), (3.0, 0.3), (4.0, 0.1))

    def deck(folder, name, **run):
        return prog.fracture_deck(folder, name, path=path, **run, **options)

    full = _run(cache, 3, prog.simulate, deck(tmp_path, "run"))
    folder = tmp_path / "run" / "checkpoints"
    stored = set(prog.checkpoint(folder, 1)["arrays"][0])
    assert {"Phi", "Phi0"} <= stored
    if options.get("approach") == "history":
        assert {"History", "History0"} <= stored
    damage = [max(part.max() for part in prog.array(folder, step, "Phi")) for step in (1, 2)]
    assert 0.1 < damage[0] < damage[1]
    for cut in (1, 2):
        _restart(cache, 3, deck, tmp_path, cut, full)
