"""Demo 28 (composite boxels with a Chen 2021 interface) end to end.

The demo bar is pulled past the interface strength, unloaded and reloaded. Pinned: the mean
axial stress and the largest interface damage of every step (CPU f64, deterministic), plus the
invariants the physics requires: the response is linear before onset, the damage never
decreases, and unloading at full damage is secant (proportional to the end displacement).

The pinned table is a regression pin of the model as built, not a physical reference: after
full separation of the oblique plane the bar still carries 10.9 to 13.4 MPa (stress locking of
an element-embedded interface, see the workflow page), which a physical crack would not.
"""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

DEMO = Path(__file__).resolve().parents[4] / "examples/fem/demos/28_composite_boxel_chen_interface"

# (mean sigma_xx in Pa, max interface damage) per step, measured on CPU f64.
PINNED = [
    (6727127.369082225, 0.0),
    (13454254.738164447, 0.0),
    (20181382.107246675, 0.0),
    (26908509.476328902, 0.0),
    (33418628.91496376, 0.6187106747916162),
    (31910544.85154227, 0.9629548978835921),
    (21835099.279705696, 0.9929530257988336),
    (9546632.266444197, 1.0),
    (8054970.974761782, 1.0),
    (6563309.68313839, 1.0),
    (5071648.3915160345, 1.0),
    (3579987.0998936687, 1.0),
    (6264977.424813947, 1.0),
    (8949967.749734197, 1.0),
    (10874107.122218411, 1.0),
    (13383516.458114378, 1.0),
]


def _demo_module():
    spec = importlib.util.spec_from_file_location("demo28_run", DEMO / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.slow
def test_demo28_load_unload_reload(tmp_path, fresh_taichi_cpu_runtime_per_test, monkeypatch):
    shutil.copy(DEMO / "config.yaml", tmp_path / "config.yaml")
    (tmp_path / "meshes").mkdir()
    monkeypatch.chdir(tmp_path)
    rows = _demo_module().main(tmp_path / "config.yaml")
    assert len(rows) == len(PINNED)
    sigma = np.array([r["sigma_xx"] for r in rows])
    z = np.array([r["z_max"] for r in rows])
    u = np.array([r["u_end"] for r in rows])
    np.testing.assert_allclose(sigma, [p[0] for p in PINNED], rtol=1e-10)
    np.testing.assert_allclose(z, [p[1] for p in PINNED], rtol=1e-10, atol=1e-14)
    np.testing.assert_allclose(sigma[:4] / u[:4], sigma[0] / u[0], rtol=1e-10)
    assert np.all(np.diff(z) >= 0.0)
    # Steps 8-14 (unload and reload to the previous maximum at full interface damage) are secant.
    np.testing.assert_allclose(sigma[7:14] / u[7:14], sigma[7] / u[7], rtol=1e-10)
