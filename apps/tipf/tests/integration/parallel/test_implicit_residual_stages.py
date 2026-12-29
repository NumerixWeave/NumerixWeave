"""``implicit_fd`` residual evaluations compute only what the residual reads.

Each run is compared with one whose residual evaluations run the full stages of the accepted
state. Every field, the diagnostics, the iteration counts, the exchanges and every written
array must be equal bit for bit: binary Allen-Cahn and KKS, 2-D and 3-D, f64 and f32, with
and without a mechanical driving force, serially and on 1, 2 and 3 loopback ranks. The outputs a residual does not read hold NaN before each
evaluation and must still hold it afterwards.

Bit identity needs ``fast_math=False``: fast math may reassociate a rate differently when the
energy density no longer shares its terms. The default is compared to round-off.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from kks_fixture import build_kks, kks_dict
from tipf_kks_slab_programs import violation
from tipf_residual_stage_programs import (
    F32_CASES,
    MECHANICAL_CASES,
    SERIAL_CASES,
    SLAB_CASES,
    STEPS,
    UNREAD,
    poison_unread,
    rank_against_full_stages,
    record_steps,
    run_full_stages,
)
from tipf_slab_programs import ti_init_kwargs

from ticonstit.Microstructure.anisotropy import CubicAnisotropy
from tidist.testing import run_ranks
from tipf.Sim_managers.strategies import ImplicitFDStrategy


def _assert_same_steps(library: list[dict], reference: list[dict], key: str) -> None:
    assert len(library) == len(reference) > 0, key
    for index, (got, expected) in enumerate(zip(library, reference, strict=True)):
        for name in ("solve", "residual", "evaluations", "concentration", "diagnostics"):
            assert got[name] == expected[name], (key, index, name)
        assert set(got["state"]) == set(expected["state"]), key
        for name, values in expected["state"].items():
            assert np.isfinite(values).all(), (key, index, name)
            np.testing.assert_array_equal(
                got["state"][name], values, err_msg=f"{key}[{index}]/{name}"
            )


def _assert_same_output(library: Path, reference: Path) -> None:
    files = sorted(p.relative_to(reference) for p in reference.rglob("*.npz"))
    assert files and files == sorted(p.relative_to(library) for p in library.rglob("*.npz"))
    for file in files:
        with np.load(library / file) as got, np.load(reference / file) as expected:
            assert sorted(got.files) == sorted(expected.files), file
            for name in expected.files:
                np.testing.assert_array_equal(got[name], expected[name], err_msg=f"{file}/{name}")
    for record in reference.rglob("parallel.json"):
        got = json.loads((library / record.relative_to(reference)).read_text())
        expected = json.loads(record.read_text())
        assert got.get("kks_diagnostics") == expected.get("kks_diagnostics")


def _run(
    ranks: int, slab: Any, serial: Any, root: Path, ti_type: str = "f64", **init: Any
) -> list[dict]:
    results = run_ranks(
        ranks,
        rank_against_full_stages,
        list(slab),
        list(serial),
        str(root),
        ti_type,
        ti_init_kwargs={**ti_init_kwargs(ti_type), **init},
        timeout=3000,
    )
    assert len(results[0]) == len(slab) + len(serial) > 0
    return results


def _compare(ranks: int, slab: Any, serial: Any, root: Path, ti_type: str = "f64") -> None:
    results = _run(ranks, slab, serial, root, ti_type, fast_math=False)
    for result in results:
        for key, (library, reference) in result.items():
            _assert_same_steps(library["steps"], reference["steps"], key)
            assert len(library["steps"]) == STEPS
            assert library["exchanges"] == reference["exchanges"], key
            assert library["poisoned"] >= STEPS, key
    for key in results[0]:
        _assert_same_output(root / key / "library", root / key / "reference")


@pytest.mark.parametrize("ranks", [1, 2, pytest.param(3, marks=pytest.mark.slow)])
@pytest.mark.parametrize("model", ["binary", "kks"])
def test_slab_steps_equal_those_with_full_stages(model: str, ranks: int, tmp_path) -> None:
    cases = [key for key, case in SLAB_CASES.items() if case[0] == model]
    _compare(ranks, cases, [], tmp_path)


def test_serial_steps_equal_those_with_full_stages(tmp_path) -> None:
    _compare(1, [], [*SLAB_CASES, *SERIAL_CASES, *MECHANICAL_CASES], tmp_path)


def test_serial_f32_steps_equal_those_with_full_stages(tmp_path) -> None:
    _compare(1, [], F32_CASES, tmp_path, "f32")


def test_fast_math_changes_round_off_only(tmp_path) -> None:
    cases = ["binary_3d", "kks_2d_linear", "kks_3d_explicit"]
    for key, (library, reference) in _run(1, [], cases, tmp_path)[0].items():
        for index, (got, expected) in enumerate(
            zip(library["steps"], reference["steps"], strict=True)
        ):
            assert got["solve"] == expected["solve"], (key, index)
            for name, values in expected["state"].items():
                if not np.any(
                    values
                ):  # no scale for a relative bound: fields this run never writes
                    assert not np.any(got["state"][name]), (key, index, name)
                    continue
                assert violation(got["state"][name], values, 1.0e-10) <= 1.0, (key, index, name)


@pytest.mark.parametrize(
    "gate", [{}, {"frozen_gate": False, "lagged_prefactor": False}], ids=["gated", "live"]
)
def test_cubic_steps_equal_those_with_full_stages(gate, tmp_path, bit_identity_cpu) -> None:
    """A cubic kernel that cools ``T`` in stage 1: the residual needs the pair fields, the
    gradient and the cooled ``T``."""
    runs = {}
    for name in ("library", "reference"):
        anisotropy = CubicAnisotropy(zeta=(0.05,) * 3, angle_deg=(17.0,) * 3, cool_temperature=True)
        model = build_kks(kks_dict(1.0e-10), tmp_path / name, anisotropy=anisotropy)
        strategy = ImplicitFDStrategy(model, raise_on_nonconvergence=False, **gate)
        if name == "library":
            evaluations = poison_unread(strategy, UNREAD["kks"])
        else:
            run_full_stages(strategy)
        steps = record_steps(strategy, model, lambda field: field.to_numpy())
        for index in range(STEPS):
            strategy.step(index)
        runs[name] = steps
    assert evaluations[0] >= STEPS
    cooled = runs["reference"][-1]["state"]["T"]
    assert (cooled < model.T0).all()
    _assert_same_steps(runs["library"], runs["reference"], "cubic")
