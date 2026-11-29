"""AdaptiveTimeController: parameter validation, accept/reject, PI-controlled dt bounds."""

import pytest

from tifem.Time_integration import AdaptiveTimeController, PIController

_BOUNDS = {"dt_min": 1e-6, "dt_max": 1e-3, "dt_initial": 1e-4}


def _controller(**overrides):
    return AdaptiveTimeController(**{**_BOUNDS, **overrides})


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"dt_min": 1e-5, "dt_max": 1e-6, "dt_initial": 1e-5}, r"dt_min.*dt_max"),
        ({"dt_initial": 1e-7}, "dt_initial"),
        ({"dt_initial": 1e-2}, "dt_initial"),
        ({"dt_min": 0.0}, "dt_min"),
        ({"dt_min": -1e-6}, "dt_min"),
        ({"dt_max": 0.0}, "dt_max"),
        ({"safety_factor": 0.0}, "safety"),
        ({"safety_factor": 1.0}, "safety"),
        ({"growth_factor": 0.0}, "growth"),
        ({"growth_factor": 0.5}, "growth"),
        ({"shrink_factor": 0.0}, "shrink"),
        ({"shrink_factor": 1.5}, "shrink"),
    ],
)
def test_invalid_parameters_raise(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _controller(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dt_min": 1e-4, "dt_max": 1e-4, "dt_initial": 1e-4},
        {"safety_factor": 0.5},
        {"growth_factor": 1.0},
        {"shrink_factor": 1.0},
    ],
)
def test_boundary_parameters_accepted(kwargs):
    controller = _controller(**kwargs)
    assert controller.current_dt == kwargs.get("dt_initial", 1e-4)
    for name in ("safety_factor", "growth_factor", "shrink_factor"):
        if name in kwargs:
            assert getattr(controller, name) == kwargs[name]


@pytest.mark.parametrize(
    ("error", "accepted"),
    [(1e-6, True), (0.5e-6, True), (2e-6, False), (1e-3, False)],
)
def test_step_accepted_iff_error_within_tolerance(error, accepted):
    result = _controller().compute_suggested_dt(error=error, tolerance=1e-6, current_dt=1e-4)
    assert result.accepted is accepted


def test_error_ratio_reported_in_info():
    result = _controller().compute_suggested_dt(error=2e-6, tolerance=1e-6, current_dt=1e-4)
    assert result.info["error_ratio"] == pytest.approx(2.0)


def _suggest_after_warmup(controller, error):
    controller.pi_controller.reset()
    controller.pi_controller.compute_factor(1e-6, 1e-6)
    return controller.compute_suggested_dt(error=error, tolerance=1e-6, current_dt=1e-4)


def test_dt_grows_monotonically_as_error_falls():
    controller = _controller()
    moderate = _suggest_after_warmup(controller, 0.5e-6).suggested_dt
    small = _suggest_after_warmup(controller, 0.1e-6).suggested_dt
    assert 1e-4 < moderate < small


def test_dt_shrinks_monotonically_as_error_rises():
    controller = _controller()
    moderate = _suggest_after_warmup(controller, 2e-6).suggested_dt
    large = _suggest_after_warmup(controller, 10e-6).suggested_dt
    assert large < moderate < 1e-4


def test_growth_limited_by_growth_factor():
    controller = _controller(dt_initial=1e-5, growth_factor=2.0)
    result = controller.compute_suggested_dt(error=1e-15, tolerance=1e-6, current_dt=1e-5)
    assert result.suggested_dt <= 2.0 * 1e-5 + 1e-10


def test_shrink_limited_by_shrink_factor():
    controller = _controller(dt_min=1e-9, shrink_factor=0.5)
    result = controller.compute_suggested_dt(error=1e-3, tolerance=1e-6, current_dt=1e-4)
    assert result.suggested_dt >= 0.5 * 1e-4


def test_suggested_dt_clamped_at_dt_max():
    controller = _controller(dt_max=1e-4, dt_initial=5e-5, growth_factor=10.0)
    result = controller.compute_suggested_dt(error=1e-15, tolerance=1e-6, current_dt=5e-5)
    assert result.suggested_dt == pytest.approx(1e-4)


def test_suggested_dt_clamped_at_dt_min():
    controller = _controller(dt_initial=1e-5, shrink_factor=0.01)
    result = controller.compute_suggested_dt(error=1e3, tolerance=1e-6, current_dt=1e-5)
    assert result.suggested_dt == pytest.approx(1e-6)


def test_accept_never_exceeds_dt_max():
    controller = _controller(dt_max=1e-4, dt_initial=1e-4)
    controller.accept_step()
    assert controller.current_dt <= 1e-4


def test_repeated_rejects_clamp_at_dt_min():
    controller = _controller(shrink_factor=0.5)
    for _ in range(20):
        controller.reject_step()
    assert controller.current_dt == pytest.approx(1e-6)


def _dt_history(controller, dt0, errors):
    dts = [dt0]
    for error in errors:
        dts.append(
            controller.compute_suggested_dt(
                error=error, tolerance=1e-6, current_dt=dts[-1]
            ).suggested_dt
        )
    return dts


def test_steady_error_produces_no_dt_oscillation():
    dts = _dt_history(_controller(), 1e-4, [1e-6] * 10)
    for i in range(4, len(dts)):
        assert abs((dts[i] / dts[i - 1]) * (dts[i - 1] / dts[i - 2]) - 1.0) < 1.0


def test_dt_tracks_gradually_falling_error_upward():
    dts = _dt_history(_controller(dt_initial=1e-5), 1e-5, [1e-6 * 0.9**i for i in range(10)])
    assert sum(dts[i] > dts[i - 1] for i in range(1, len(dts))) >= 5


def test_dt_tracks_gradually_rising_error_downward():
    dts = _dt_history(_controller(dt_initial=5e-4), 5e-4, [0.5e-6 * 1.2**i for i in range(10)])
    assert sum(dts[i] < dts[i - 1] for i in range(1, len(dts))) >= 3


def test_acceptance_statistics_and_reset():
    controller = _controller()
    for _ in range(8):
        controller.accept_step()
    for _ in range(2):
        controller.reject_step()
    assert controller.accepted_count == 8
    assert controller.rejected_count == 2
    assert controller.acceptance_rate == pytest.approx(0.8)

    controller.reset_statistics()
    assert controller.step_count == 0
    assert controller.accepted_count == 0
    assert controller.rejected_count == 0
    assert controller.acceptance_rate == 1.0


def test_pi_controller_defaults():
    pi = PIController()
    assert (pi.kI, pi.kP, pi.order) == (pytest.approx(0.35), pytest.approx(0.2), 2)


def test_pi_factor_grows_below_and_shrinks_above_tolerance():
    assert PIController().compute_factor(err=0.5e-6, tol=1e-6) > 1.0
    pi = PIController()
    pi.compute_factor(err=1e-6, tol=1e-6)
    assert pi.compute_factor(err=2e-6, tol=1e-6) < 1.0
