"""Forward-Euler damage subcycling with coupled spall + shear (demo fem/21 coarse plate).

The 2 x 2 x 4 HEX8 plate at the CI-scale thresholds of the demo-21 regression: the shear field
saturates early and the reflected tension spalls the plate from ~3.86 us. Its mechanical limit
(~2e-7 s) is far above the damage limits (5e-10 to 5e-9 s), so the comparison caps the
mechanical step with ``solver.time.dt``. Each sub-sweep advances spall then shear, as one
unsubcycled step does. Checks:

* both damage fields stay in [0, 1], never heal and both activate, with subcycling and with
  subcycling plus shear erosion (the shear field saturates early) at the default controller
  settings;
* subcycled against unsubcycled at the same capped mechanical step: the difference in the
  spall onset, the damage maxima, the crack energies and the free-face velocity shrinks when
  the cap is refined from 2e-8 s to 5e-9 s (where the subcycled run takes ~1-4 sub-sweeps).
"""

from __future__ import annotations

import numpy as np
import pytest
from _helpers.forward_euler_subcycling import (
    coupled_plate_mesh,
    coupled_plate_raw,
    onset_time,
    run_recorded,
    velocity_difference,
)

pytestmark = [pytest.mark.slow, pytest.mark.usefixtures("fresh_taichi_cpu_runtime")]

_PURE = {"enabled": True, "max_substeps": 1000, "max_damage_increment": 1.0}
_COARSE_DT, _FINE_DT = 2.0e-8, 5.0e-9  # [s]


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("subcycled_plate")
    eroding = coupled_plate_raw(tmp / "eroding", subcycling={"enabled": True})
    eroding["physics"]["damage"]["erosion"] = {
        "enabled": True,
        "phi_threshold": 0.9,  # element means reach ~0.93 by 1 us
        "field": "shear",
        "require": "element_mean",
        "mode": "delete",
    }
    raws = {
        # The unsubcycled step stays below 5.3e-9 s, so the 2e-8 s cap leaves it unchanged.
        "off": coupled_plate_raw(tmp / "off", dt=_COARSE_DT),
        "subcycled": coupled_plate_raw(tmp / "subcycled", dt=_COARSE_DT, subcycling=_PURE),
        "off_fine": coupled_plate_raw(tmp / "off_fine", dt=_FINE_DT),
        "subcycled_fine": coupled_plate_raw(tmp / "subcycled_fine", dt=_FINE_DT, subcycling=_PURE),
        "eroding": eroding,
    }
    return {name: run_recorded(raw, coupled_plate_mesh()) for name, raw in raws.items()}


@pytest.mark.parametrize("name", ["subcycled", "subcycled_fine", "eroding"])
def test_both_fields_bounded_irreversible_and_active(runs, name):
    run = runs[name]
    for key, field in (("phi", "Phi"), ("phi_shear", "Phi_shear")):
        history = run[key]
        assert np.all(np.diff(history) >= 0.0), key
        assert history[-1] > 0.0, key
        final = run[field]
        assert np.all(np.isfinite(final)) and final.min() >= 0.0 and final.max() <= 1.0
    assert run["n_sub"].max() >= 2


def test_shear_erosion_runs_with_subcycling(runs):
    eroding = runs["eroding"]
    assert eroding["eroded"] > 0
    assert np.all(np.isfinite(eroding["Velocity"]))


def _difference(ref, run):
    return {
        "onset": abs(onset_time(run, 0.1) - onset_time(ref, 0.1)),
        "phi_max": abs(run["phi"][-1] - ref["phi"][-1]),
        "crack_energy": abs(run["crack_energy"] / ref["crack_energy"] - 1.0),
        "crack_energy_shear": abs(run["crack_energy_shear"] / ref["crack_energy_shear"] - 1.0),
        "v_rms": velocity_difference(ref, run)[0],
    }


def test_coupled_difference_shrinks_when_the_mechanical_step_is_refined(runs):
    off = runs["off"]
    assert onset_time(off, 0.1) == pytest.approx(3.866e-6, rel=0.01)
    coarse = _difference(off, runs["subcycled"])
    fine = _difference(runs["off_fine"], runs["subcycled_fine"])
    print("mechanical step 2e-8 s:", coarse, "\n5e-9 s:", fine)
    for key in ("phi_max", "crack_energy", "v_rms"):
        assert fine[key] < 0.5 * coarse[key], (key, coarse, fine)
    assert fine["onset"] <= coarse["onset"], (coarse, fine)
    # At the fine cap (reference machine): max spall damage 7e-3 apart, spall crack energy 6 %
    # (the spall band has only just formed at the end time), shear crack energy 3e-5.
    assert fine["phi_max"] < 0.02, fine
    assert fine["crack_energy"] < 0.1, fine
    assert fine["crack_energy_shear"] < 0.02, fine
