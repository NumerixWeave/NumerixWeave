"""Start rates of time-dependent boundary values and the inconsistent-implicit-start warning.

The warning fires for undamped Newmark (gamma = 1/2) implicit dynamics when a prescribed
displacement already moves at t = 0 while the body starts at rest; a smooth ramp from rest, an
initial velocity, or gamma > 1/2 keep it silent. Demo 11's shipped configs are checked as
they are and with the linear ramp it used to start with.
"""

import copy
import math
import warnings
from pathlib import Path

import pytest
import yaml

from tifem.Sim_managers.config.schema import SimConfig
from tifem.Sim_managers.factories.bc_factory import TimeDependentBC
from tifem.Sim_managers.strategies._initial_state import (
    InconsistentImplicitStartWarning,
    bc_start_rates,
    warn_inconsistent_implicit_start,
)

_DEMO11 = Path(__file__).resolve().parents[5] / "examples/fem/demos/11_impdyn_tl_evp_thermorad"
_LINEAR_RAMP = {"type": "ramp", "start": 0.0, "end": 5.0e-3, "t_start": 0.0, "t_end": 0.5}


def _tbc(**kwargs):
    return TimeDependentBC(**kwargs)


class TestBcStartRates:
    def test_constant_value_is_at_rest(self):
        assert bc_start_rates(_tbc(bc_type="constant", value=3.0)) == (0.0, 0.0)

    def test_linear_ramp_from_zero_moves_at_its_slope(self):
        v0, a0 = bc_start_rates(_tbc(bc_type="ramp", start=0.0, end=2.0, t_start=0.0, t_end=4.0))
        assert (v0, a0) == (0.5, 0.0)

    def test_delayed_ramp_is_at_rest_at_zero(self):
        assert bc_start_rates(_tbc(bc_type="ramp", start=0.0, end=2.0, t_start=1.0, t_end=4.0)) == (
            0.0,
            0.0,
        )

    def test_cosine_ramp_starts_from_rest_with_its_curvature(self):
        v0, a0 = bc_start_rates(
            _tbc(bc_type="cosine_ramp", start=0.0, end=2.0, t_start=0.0, t_end=4.0)
        )
        assert v0 == 0.0
        assert a0 == pytest.approx(0.5 * 2.0 * (math.pi / 4.0) ** 2, rel=1e-14)

    def test_sine_moves_at_two_pi_f_amplitude(self):
        v0, a0 = bc_start_rates(_tbc(bc_type="sine", frequency=3.0, amplitude=0.1))
        assert v0 == pytest.approx(2.0 * math.pi * 0.3, rel=1e-14)
        assert a0 == 0.0

    def test_table_sampling_a_parabola_starts_from_rest(self):
        accel, dt = 0.5, 2.0e-3
        table = [[k * dt, 0.5 * accel * (k * dt) ** 2] for k in range(6)]
        v0, a0 = bc_start_rates(_tbc(bc_type="tabular", table=table))
        assert v0 == pytest.approx(0.0, abs=1e-15)
        assert a0 == pytest.approx(accel, rel=1e-10)

    def test_two_row_table_moves_at_its_slope(self):
        v0, a0 = bc_start_rates(_tbc(bc_type="tabular", table=[[0.0, 0.0], [2.0, 1.0]]))
        assert (v0, a0) == (0.5, 0.0)

    def test_table_starting_after_zero_is_at_rest(self):
        table = [[1.0, 0.0], [2.0, 1.0], [3.0, 3.0]]
        assert bc_start_rates(_tbc(bc_type="tabular", table=table)) == (0.0, 0.0)


def _demo_raw(name="config.yaml"):
    raw = yaml.safe_load((_DEMO11 / name).read_text(encoding="utf-8"))
    raw["mesh"]["file"] = str(_DEMO11 / raw["mesh"]["file"])
    return raw


def _top_face(raw):
    return next(d for d in raw["boundary_conditions"]["dirichlet"] if d["region"] == "top_face")


def _warns(raw) -> bool:
    config = SimConfig(**raw)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        returned = warn_inconsistent_implicit_start(config)
    fired = [w for w in caught if issubclass(w.category, InconsistentImplicitStartWarning)]
    assert returned is bool(fired)
    assert len(fired) <= 1
    return bool(fired)


def _linear_ramp_at_rest():
    raw = _demo_raw()
    _top_face(raw)["value"] = copy.deepcopy(_LINEAR_RAMP)
    return raw


class TestInconsistentStartWarning:
    def test_fires_for_linear_ramp_from_rest_with_average_acceleration(self):
        raw = _linear_ramp_at_rest()
        assert raw["solver"]["newmark"] == {"beta": 0.25, "gamma": 0.5}
        with pytest.warns(InconsistentImplicitStartWarning, match="top_face"):
            assert warn_inconsistent_implicit_start(SimConfig(**raw))

    def test_silent_with_the_smooth_start_ramp(self):
        assert _top_face(_demo_raw())["value"]["type"] == "tabular"
        assert not _warns(_demo_raw())

    def test_silent_with_initial_velocity(self):
        raw = _demo_raw("config_initial_velocity.yaml")
        assert _top_face(raw)["value"] == _LINEAR_RAMP
        assert raw["boundary_conditions"]["initial_velocity"]
        assert not _warns(raw)

    def test_silent_with_dissipative_newmark(self):
        raw = _linear_ramp_at_rest()
        raw["solver"]["newmark"] = {"beta": 0.3025, "gamma": 0.6}
        assert not _warns(raw)

    @pytest.mark.parametrize(
        "config_name", ["config_dissipative.yaml", "config_initial_velocity_dissipative.yaml"]
    )
    def test_shipped_dissipative_configs_are_silent(self, config_name):
        raw = _demo_raw(config_name)
        assert raw["solver"]["newmark"] == {"beta": 0.3025, "gamma": 0.6}
        assert not _warns(raw)

    def test_silent_with_a_cosine_ramp(self):
        raw = _linear_ramp_at_rest()
        _top_face(raw)["value"]["type"] = "cosine_ramp"
        assert not _warns(raw)

    def test_silent_for_quasi_static_analysis(self):
        raw = _linear_ramp_at_rest()
        raw["physics"]["mechanics"]["analysis_type"] = "quasi_static"
        assert not _warns(raw)
