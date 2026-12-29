"""Held-opening and driven work for a backward-Euler cohesive step."""

import numpy as np
import pytest
import taichi as ti

from ticonstit.Cohesive import CohesiveDissipationSplit, CohesiveInput, CohesiveLaw

PARAMS = {
    "sigma_n": 1.0,
    "sigma_s": 1.5,
    "K_n": 1.0,
    "K_s": 0.7,
    "G_Ic": 2.0,
    "G_IIc": 4.0,
    "bk_eta": 1.45,
}


@pytest.fixture(autouse=True)
def _taichi(bit_identity_init_kwargs):
    ti.init(arch=ti.cpu, default_fp=ti.f64, **bit_identity_init_kwargs)
    yield
    ti.reset()


def _evaluate(regional, eta):
    # A different global strength makes missing regional dispatch visible on either evaluation.
    params = dict(PARAMS, sigma_n=1.75) if regional else PARAMS
    law = CohesiveLaw(dict(params, eta_visc=eta), law_kind="bk")
    point = ti.Vector.field(7, ti.f64, shape=())
    point[None] = ti.Vector(law.point_params(**PARAMS).tolist())
    result = CohesiveDissipationSplit.field(shape=())

    @ti.kernel
    def evaluate(
        dn: ti.f64, ds: ti.f64, n0: ti.f64, s0: ti.f64, d0: ti.f64, dt: ti.f64, override: ti.f64
    ):
        inp = CohesiveInput(
            delta_n=dn, delta_s=ds, delta_max_in=ti.f64(0.0), damage_in=d0, dt=dt, eta=override
        )
        if ti.static(regional):
            result[None] = law.dissipation_split_at(inp, n0, s0, point[None])
        else:
            result[None] = law.dissipation_split(inp, n0, s0)

    def run(dn, ds, n0, s0, d0=0.1, dt=0.25, override=0.0):
        evaluate(dn, ds, n0, s0, d0, dt, override)
        return result.to_numpy()

    return run


def test_held_trial_starts_from_committed_damage_and_driven_work_is_signed():
    run = _evaluate(False, 0.25)
    start = (1.5, 0.0)
    hold = run(*start, *start)
    # At 1.5 the target is 4/9. The stored damage initially lags at 0.1.
    assert hold["total"]["damage_out"] == pytest.approx(0.1 + 0.5 * (4 / 9 - 0.1))
    baseline = hold["total"]["m"]
    # A held opening books its driving force times the damage increment (w = 1/2).
    assert baseline == pytest.approx(0.5 * (0.5 * 1.5**2) * (4 / 9 - 0.1), rel=1e-14)
    assert hold["driven"]["dm_dn"] > 0
    assert hold["driven"]["m"] == 0
    for x, sign in [(2.0, 1), (1.3, -1), (0.5, -1)]:
        out = run(x, 0.0, *start)
        driven, relax, total = out["driven"], out["relaxation"], out["total"]
        assert relax["m"] == baseline
        assert sign * driven["m"] > 0
        for key in ("m", "dm_dn", "dm_ds"):
            assert relax[key] + driven[key] == pytest.approx(total[key], abs=1e-14)
        if x == 0.5:
            assert total["m"] == 0 and total["damage_out"] == 0.1
    for kwargs in ({"dt": 0.0}, {"d0": 1.0}):
        out = run(2.0, 0.5, *start, **kwargs)
        for part in ("relaxation", "driven"):
            assert all(value == 0 for value in out[part].values())


def test_mixed_split_derivatives_and_regional_equivalence():
    scalar = _evaluate(False, 0.5)
    regional = _evaluate(True, 0.5)
    x = np.array([2.0, 1.2, 1.5, 0.7])
    out = scalar(*x, override=0.125)
    assert out["relaxation"]["m"] > 0
    other = regional(*x, override=0.125)
    for part in ("total", "relaxation", "driven"):
        for key, value in out[part].items():
            assert other[part][key] == value
    assert scalar(*x)["relaxation"]["m"] != out["relaxation"]["m"]
    for key in ("drelaxation_dstart_n", "drelaxation_dstart_s"):
        assert out[key] == other[key]
    for i, e in enumerate(np.eye(4)):
        h = 1.0e-5
        plus = scalar(*(x + h * e), override=0.125)
        minus = scalar(*(x - h * e), override=0.125)
        axis = "n" if i % 2 == 0 else "s"
        for part in ("relaxation", "driven"):
            fd = (plus[part]["m"] - minus[part]["m"]) / (2 * h)
            if i < 2:
                slope = out[part]["dm_d" + axis]
                if part == "relaxation":
                    assert slope == 0
            else:
                slope = out["drelaxation_dstart_" + axis]
                if part == "driven":
                    slope = out["total"]["dm_dstart_" + axis] - slope
            assert slope == pytest.approx(float(fd), rel=1e-7, abs=0)


def test_equilibrated_rate_independent_start_has_no_relaxation():
    run = _evaluate(False, 0.0)
    out = run(2.0, 0.0, 1.5, 0.0, d0=0.5)
    assert out["relaxation"]["m"] == 0
    assert out["driven"]["m"] == out["total"]["m"] > 0


def test_driven_work_is_a_step_dependent_measure_of_progress():
    """On a smooth ramp the driven sum shrinks as dt, while total work stays finite."""
    run = _evaluate(False, 0.25)
    sums = []
    for n in (64, 128, 256):
        d = held = driven = total = 0.0
        for i in range(n):
            out = run(1 + (i + 1) / n, 0.0, 1 + i / n, 0.0, d0=d, dt=1 / n)
            d = float(out["total"]["damage_out"])
            total += float(out["total"]["m"])
            driven += float(out["driven"]["m"])
            held += float(out["relaxation"]["m"])
        assert held + driven == pytest.approx(total, rel=1e-13)
        assert total > 0.4 and 0 < driven < held
        print(f"{n=} {total=:.8g} {held=:.8g} {driven=:.8g}")
        sums.append(driven)
    np.testing.assert_allclose(np.array(sums[1:]) / sums[:-1], 0.5, rtol=0.05)
