"""Finite-strain runs of phases with ``type: Elastic`` and an anisotropic ``Elastic`` block.

The block has to give the run of ``type: ElasticAnisotropic``, and at a small stretch the run of the
same cards at small strain.
"""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import numpy as np
import taichi as ti
import tifft_slab_run_programs as prog

# Odd, so that no scheme leaves out a strain that alternates from voxel to voxel.
DIMS = (5, 5, 5)
TURN = {"palette": [{"input_form": "axis_angle", "axis": [1.0, 2.0, 2.0], "angle": 0.6}]}


def _stiffness() -> np.ndarray:
    C = np.diag([1.9, 1.5, 1.3, 0.5, 0.4, 0.35])
    C[0, 1] = C[1, 0] = 0.5
    C[0, 2] = C[2, 0] = 0.4
    C[1, 2] = C[2, 1] = 0.45
    return C


def _cards(kind: str, block: str, **scalars: float) -> list[dict[str, Any]]:
    """An oriented phase, and one that is four times stiffer without an orientation."""
    cards = [
        {
            "id": number,
            "type": kind,
            block: {
                "model": "anisotropic",
                "C_voigt": (scale * _stiffness()).tolist(),
                **scalars,
            },
        }
        for number, scale in enumerate((1.0, 4.0))
    ]
    cards[0]["orientation"] = TURN
    return cards


def _run(raw: dict[str, Any]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Strain (F at finite strain) and stress (P at finite strain) of every step."""
    raw["optimization"] = {"torch_device": "cpu"}
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, log_level=ti.WARN)
    history, _ = prog.simulate(None, raw)
    return [(step["strain"], step["stress"]) for step in history]


def test_both_ways_to_write_the_law_give_the_same_run(tmp_path: Path) -> None:
    """E and nu of the ``Elastic`` block belong to another material and have no effect."""
    runs = []
    for name, cards in (
        ("block", _cards("Elastic", "Elastic", E=30.0, nu=0.1)),
        ("type", _cards("ElasticAnisotropic", "Anisotropic")),
    ):
        raw = prog.deck(tmp_path, name, DIMS, ranks=False, law="stvk")
        raw["materials"] = cards
        runs.append(_run(raw))
    assert len(runs[0]) == len(runs[1]) == 3
    for (F, P), (F_type, P_type) in zip(*runs, strict=True):
        np.testing.assert_allclose(F, F_type, rtol=0.0, atol=1e-9)
        np.testing.assert_allclose(P, P_type, rtol=0.0, atol=1e-9)
    F, _ = runs[0][1]
    assert np.ptp(F[..., 0, 1]) > 1e-3  # the phases do not deform alike


def test_a_small_stretch_gives_the_small_strain_result(tmp_path: Path) -> None:
    strain = {"xx": 1.0e-4, "yy": -5.0e-5, "xy": 8.0e-5}

    def ramp(start: float, end: float) -> dict[str, Any]:
        return {"type": "tabular", "table": [[0.0, start], [1.0, end]]}

    small = prog.deck(tmp_path, "small", DIMS, ranks=False, steps=1)
    small["loading"]["components"] = [
        {"field": name, "value": ramp(0.0, strain.get(name.removeprefix("eps_"), 0.0))}
        for name in prog.VOIGT
    ]
    finite = prog.deck(tmp_path, "finite", DIMS, ranks=False, steps=1, law="stvk")
    finite["loading"]["components"] = [
        {
            "field": f"F_{a}{b}",
            "value": ramp(float(a == b), float(a == b) + strain.get(min(a + b, b + a), 0.0)),
        }
        for a in "xyz"
        for b in "xyz"
    ]
    small["materials"] = _cards("Elastic", "Elastic")
    finite["materials"] = _cards("Elastic", "Elastic")

    [(eps, stress)] = _run(small)
    [(F, P)] = _run(finite)
    # The solver keeps the small strain as a gradient without symmetrising it.
    eps, symmetric = (0.5 * (H + np.swapaxes(H, -1, -2)) for H in (eps, F - np.eye(3)))
    # The two differ by terms of the relative size of the strain.
    np.testing.assert_allclose(symmetric, eps, rtol=0.0, atol=3e-3 * np.abs(eps).max())
    np.testing.assert_allclose(P, stress, rtol=0.0, atol=3e-3 * np.abs(stress).max())
