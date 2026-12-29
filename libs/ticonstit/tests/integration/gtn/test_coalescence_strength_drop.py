"""A coalesced GTN point loses its strength over ``coalescence_drop_strain``.

The yield surface keeps the shape of the limit porosity (``q1 f* = 0.9``) and the matrix flow
stress is multiplied by ``g = max(1 - e / e_drop, g_min)``, with ``e`` the plastic strain since
coalescence at the start of the step. The flow stress itself is that of the end of the step. The
states are checked in NumPy against that surface. Stresses in MPa, ``dt = 1``.
"""

import gc

import numpy as np
import pytest
import taichi as ti
from _helpers.gtn_uni_material_point import (
    IV,
    LinearHardening,
    RateLinearHardening,
    StressModelStub,
)

_E, _NU = 200.0e3, 0.3  # [MPa], [-]
_BULK = _E / 3.0 / (1.0 - 2.0 * _NU)
_MU = _E / 2.0 / (1.0 + _NU)
_STIFFNESS = 2.0 * _MU * np.eye(6) + (_BULK - 2.0 * _MU / 3.0) * np.outer(IV, IV)
_SIG_Y0, _HARD = 350.0, 1000.0  # [MPa]
_Q1, _Q2, _FC, _FF = 1.5, 1.0, 0.12, 0.25
_F_LIMIT = _FC + (0.9 / _Q1 - _FC) * (_FF - _FC) / (1.0 / _Q1 - _FC)  # f* = 0.9/q1
_RATE_M, _RATE_0 = 0.05, 1.0  # exponent, reference rate [1/s]
_DROP = 0.05
_G_MIN = 1.0e-5
_N = 16
_COLUMNS = ("dEp", "dEq", "p", "q", "f", "peeq", "edot", "e", "converged")
_NP = {ti.f64: np.float64, ti.f32: np.float32}

# Strain directions. Shear has a plastic strain sqrt(dEq^2 + 2/9 dEp^2) of 1 per unit length.
_SHEAR = np.array([0.0, 0.0, 0.0, np.sqrt(3.0) / 2.0, 0.0, 0.0])
_TENSION = np.array([1.0, -0.3, -0.3, 0.0, 0.0, 0.0])
_PATHS = np.array([_SHEAR, _TENSION, -_TENSION])


@pytest.fixture(scope="module", autouse=True)
def init_taichi():
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    yield
    gc.collect()
    ti.reset()


def _model(ti_type=ti.f64, rate=False, hardening=_HARD, **options):
    from ticonstit.GTN_Uni import constitutive_model
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic

    elastic = ElasticIsotropic({"E": _E, "nu": _NU, "rho": 7.85e-9}, ti_type=ti_type)
    if rate:
        law = RateLinearHardening(_SIG_Y0, hardening, m=_RATE_M, edot0=_RATE_0, ti_type=ti_type)
    else:
        law = LinearHardening(_SIG_Y0, hardening, ti_type=ti_type)
    options = {
        "coalesced_response": "limit_surface",
        "q1": _Q1,
        "q2": _Q2,
        "fc": _FC,
        "ff": _FF,
        "f_N": 0.0,
        **options,
    }
    return constitutive_model(
        StressModelStub(elastic, law),
        GTN_Update_Flag="Implicit",
        do_rate=int(rate),
        ti_type=ti_type,
        s_N=0.1,
        eps_N=0.3,
        **options,
    )


@ti.data_oriented
class _Points:
    """The implicit update and its tangent for up to ``_N`` points."""

    def __init__(self, model, ti_type=ti.f64):
        self.model = model
        self.dtype = _NP[ti_type]
        self.rate = ti.Vector.field(6, ti_type, shape=_N)
        self.stress0 = ti.Vector.field(6, ti_type, shape=_N)
        self.state0 = ti.field(ti_type, shape=(_N, 3))  # f, peeq, e
        self.stress = ti.Vector.field(6, ti_type, shape=_N)
        self.result = ti.field(ti_type, shape=(_N, len(_COLUMNS)))
        self.cep = ti.Matrix.field(6, 6, ti_type, shape=_N)

    @ti.kernel
    def _update(self):
        for i in range(_N):
            inp = self.model._make_input(
                self.rate[i], self.stress0[i], self.state0[i, 1], self.state0[i, 0], 300.0, 1.0
            )
            inp.coalesced_strain = self.state0[i, 2]
            out = self.model.Stress_Update(inp)
            self.stress[i] = out.stress
            self.result[i, 0] = out.dEp
            self.result[i, 1] = out.dEq
            self.result[i, 2] = out.p
            self.result[i, 3] = out.VM
            self.result[i, 4] = out.f
            self.result[i, 5] = out.peeq
            self.result[i, 6] = out.edot
            self.result[i, 7] = out.coalesced_strain
            self.result[i, 8] = out.converged

    @ti.kernel
    def _tangent(self):
        for i in range(_N):
            self.cep[i] = self.model.get_Cep_implicit(
                self.rate[i],
                self.stress0[i],
                self.state0[i, 1],
                self.state0[i, 0],
                300.0,
                1.0,
                symmetrize=False,
                coalesced_strain=self.state0[i, 2],
            )

    def _load(self, strain, f, peeq, e, stress):
        count = len(strain)
        rate, stress0 = np.zeros((_N, 6)), np.zeros((_N, 6))
        state = np.zeros((_N, 3))
        state[:, 0] = 1.0e-3
        rate[:count], stress0[:count] = strain, stress
        state[:count] = np.column_stack(np.broadcast_arrays(f, peeq, e, np.zeros(count)))[:, :3]
        self.rate.from_numpy(rate.astype(self.dtype))
        self.stress0.from_numpy(stress0.astype(self.dtype))
        self.state0.from_numpy(state.astype(self.dtype))
        return count

    def step(self, strain, f=_F_LIMIT, peeq=0.5, e=0.0, stress=0.0):
        """Results by column name for the strain increments ``strain``, as f64."""
        count = self._load(strain, f, peeq, e, stress)
        self._update()
        table = self.result.to_numpy().astype(float)[:count]
        out = dict(zip(_COLUMNS, table.T, strict=True))
        out["stress"] = self.stress.to_numpy().astype(float)[:count]
        return out

    def tangent(self, strain, f=_F_LIMIT, peeq=0.5, e=0.0, stress=0.0):
        count = self._load(strain, f, peeq, e, stress)
        self._tangent()
        return self.cep.to_numpy()[:count]

    @ti.kernel
    def _surface(self, below: ti.f64):
        gp = self.model._gtn_params_scalar()
        f = self.model._limit_porosity(gp) * ti.cast(1.0 - below, self.model.float_ti)
        self.result[0, 0] = self.model._eval_fstar(self.model._surface_porosity(f, gp), gp)
        self.result[0, 1] = self.model._surface_dfstar(f, gp)

    def surface(self, below):
        """``f*`` of the yield surface and its slope at ``1 - below`` of the limit porosity."""
        self._surface(below)
        return self.result.to_numpy().astype(float)[0, :2]


def _march(points, paths, size, steps, f=_F_LIMIT):
    """``steps`` increments ``size * paths`` from zero stress. Every step holds its results and
    the matrix strain and drop strain of its start (``peeq0``, ``e0``)."""
    state = {"f": f, "peeq": 0.5, "e": 0.0, "stress": 0.0}
    history = []
    for _ in range(steps):
        out = points.step(size * np.atleast_2d(paths), **state)
        out["peeq0"] = np.broadcast_to(state["peeq"], out["q"].shape)
        out["e0"] = np.broadcast_to(state["e"], out["q"].shape)
        history.append(out)
        state = {name: out[name] for name in state}
    return {name: np.array([row[name] for row in history]) for name in history[0]}


def _share(e, drop=_DROP):
    return np.maximum(1.0 - e / drop, _G_MIN)


@pytest.mark.parametrize("rate", [False, True], ids=["rate_independent", "rate_dependent"])
def test_the_stress_follows_the_falling_surface(rate):
    """In shear, tension and compression up to twice the drop strain. The same share of the flow
    stress is in the yield function and in the matrix work."""
    model = _model(rate=rate)
    model.reset_failed_flag()
    path = _march(_Points(model), _PATHS, 2.0e-3, 70)
    np.testing.assert_array_equal(path["converged"], 1.0)
    assert model.simulation_failed_flag[None] == 0
    assert (path["e"][-1] > 2.0 * _DROP).all()

    step = np.sqrt(path["dEq"] ** 2 + 2.0 / 9.0 * path["dEp"] ** 2)
    np.testing.assert_allclose(path["e"], path["e0"] + step, rtol=1e-12)
    flow = _SIG_Y0 + _HARD * path["peeq"]
    if rate:
        flow = flow * (1.0 + path["edot"] / _RATE_0) ** _RATE_M
    sb = _share(path["e0"]) * flow
    phi = (path["q"] / sb) ** 2 + 1.8 * np.cosh(1.5 * _Q2 * path["p"] / sb) - 1.0 - 0.9**2
    assert np.abs(phi).max() < 1e-4
    work = path["p"] * path["dEp"] + path["q"] * path["dEq"]
    np.testing.assert_allclose(
        path["peeq"] - path["peeq0"], work / ((1.0 - _F_LIMIT) * sb), rtol=1e-3, atol=1e-12
    )
    # The loads keep their sign: tension stays tension until nothing is left.
    assert (path["p"][:, 1] > 0.0).all() and (path["p"][:, 2] < 0.0).all()
    # Shear strength at the end: 0.1 g_min of the flow stress.
    np.testing.assert_allclose(path["q"][-1, 0], 1.0e-6 * flow[-1, 0], rtol=1e-3)
    assert (np.abs(path["stress"][-1]) < 2.0e-6 * flow[-1].max()).all()


@pytest.mark.parametrize("drop", [0.02, 0.1])
def test_the_error_of_the_drop_is_proportional_to_the_step(drop):
    """A step takes the share at its start, so the strength lags by one step."""
    model = _model(coalescence_drop_strain=drop)
    points = _Points(model)
    errors = []
    for steps in (40, 80):
        path = _march(points, _SHEAR, 1.2 * drop / steps, steps)
        strength = path["q"] / (0.1 * (_SIG_Y0 + _HARD * path["peeq"]))
        flows = path["dEq"] > 0.0  # the first small step may be elastic
        lag = (strength - _share(path["e"], drop))[flows]
        assert (lag > -1e-4).all()  # never below the curve
        errors.append(lag.max())
    print(f"drop {drop}: errors {errors}")
    np.testing.assert_allclose(errors, [0.03, 0.015], rtol=0.05)
    assert errors[0] / errors[1] == pytest.approx(2.0, rel=0.05)


def test_the_step_that_reaches_the_limit_keeps_the_full_rest_strength():
    points = _Points(_model())
    strain = np.array([2.0e-3 * _TENSION])
    first = points.step(strain, f=_F_LIMIT - 1.0e-6)
    assert first["converged"][0] == 1.0
    np.testing.assert_allclose(first["f"], _F_LIMIT, rtol=1e-12)
    assert first["e"][0] == 0.0
    second = points.step(
        strain, f=first["f"], peeq=first["peeq"], e=first["e"], stress=first["stress"]
    )
    assert second["e"][0] > 0.0


def test_unloading_does_not_restore_strength():
    points = _Points(_model())
    loaded = _march(points, _SHEAR, 1.0e-3, 25)
    state = {name: loaded[name][-1] for name in ("f", "peeq", "e", "stress")}
    before, q_before = state["e"].copy(), loaded["q"][-1, 0]
    assert 0.4 * _DROP < before[0] < 0.6 * _DROP

    back = 0.5 * q_before / (3.0 * _MU)  # takes half of the stress off
    unloaded = points.step(-back * np.atleast_2d(_SHEAR), **state)
    np.testing.assert_array_equal(unloaded["e"], before)
    np.testing.assert_allclose(unloaded["q"], 0.5 * q_before, rtol=1e-9)

    state = {name: unloaded[name] for name in state}
    reloaded = points.step(2.0 * back * np.atleast_2d(_SHEAR), **state)
    flow = _SIG_Y0 + _HARD * reloaded["peeq"]
    np.testing.assert_allclose(reloaded["q"], 0.1 * _share(before) * flow, rtol=1e-4)
    assert reloaded["q"][0] < q_before
    assert reloaded["e"][0] > before[0]


@pytest.mark.parametrize("rate", [False, True], ids=["rate_independent", "rate_dependent"])
def test_the_tangent_is_the_derivative_during_the_drop(rate):
    """Central differences of the stress plus 1e-6 of the elastic stiffness, for shares of the
    strength from 1 to the smallest."""
    points = _Points(_model(rate=rate, tol_res=1.0e-13, tol_inc=1.0e-16))
    ratios = np.array([0.0, 0.5, 0.9, 1.5])
    e = np.repeat(ratios * _DROP, len(_PATHS))
    strain = 2.0e-3 * np.tile(_PATHS, (len(ratios), 1))
    cep = points.tangent(strain, e=e)
    h = 1.0e-6
    differences = np.zeros_like(cep)
    for k in range(6):
        delta = h * np.eye(6)[k]
        plus, minus = points.step(strain + delta, e=e), points.step(strain - delta, e=e)
        assert (plus["converged"] == 1.0).all() and (minus["converged"] == 1.0).all()
        differences[:, :, k] = (plus["stress"] - minus["stress"]) / (2.0 * h)
    expected = differences + 1.0e-6 * _STIFFNESS
    error = np.linalg.norm(cep - expected, axis=(1, 2)) / np.linalg.norm(expected, axis=(1, 2))
    print(f"tangent error {error}")
    assert error.max() < 1e-4
    if not rate:
        # A perfectly plastic tangent has a zero eigenvalue; the added stiffness lifts it.
        symmetric = 0.5 * (cep + np.swapaxes(cep, 1, 2))
        assert (np.linalg.eigvalsh(symmetric)[:, 0] > 0.0).all()


def test_single_precision_stops_at_a_larger_rest_strength():
    """The round-off of an f32 trial stress is larger than 1e-6 of the flow stress."""
    path = _march(_Points(_model(ti.f32), ti.f32), _SHEAR, 2.0e-3, 40)
    np.testing.assert_array_equal(path["converged"], 1.0)
    flow = _SIG_Y0 + _HARD * path["peeq"][-1, 0]
    np.testing.assert_allclose(path["q"][-1, 0], 1.0e-4 * flow, rtol=0.05)


def test_a_single_precision_step_contains_its_own_hardening():
    """One step in shear in which the matrix hardens by 14 %."""
    hardening = 2.0e4  # [MPa]
    points = _Points(_model(ti.f32, hardening=hardening), ti.f32)
    out = points.step(0.02 * np.atleast_2d(_SHEAR), peeq=0.0)
    assert out["converged"][0] == 1.0
    flow = _SIG_Y0 + hardening * out["peeq"]
    assert flow[0] > 1.1 * _SIG_Y0
    # The f32 tolerance of 1e-4 on Phi, where (q / sigma_bar)^2 is 0.01, is 0.5 % of q.
    np.testing.assert_allclose(out["q"], 0.1 * flow, rtol=1e-2)
    work = out["p"] * out["dEp"] + out["q"] * out["dEq"]
    np.testing.assert_allclose(out["peeq"], work / ((1.0 - _F_LIMIT) * flow), rtol=1e-3)


@pytest.mark.parametrize(("ti_type", "below"), [(ti.f32, 5.0e-7), (ti.f64, 5.0e-13)])
def test_the_slope_of_the_surface_is_zero_only_where_its_porosity_is_capped(ti_type, below):
    """Just below the limit ``f*`` still moves with the porosity, also within the margin in which a
    stored porosity counts as coalesced."""
    points = _Points(_model(ti_type), ti_type)
    value, slope = points.surface(below)
    assert value < 0.9 / _Q1
    np.testing.assert_allclose(slope, (1.0 / _Q1 - _FC) / (_FF - _FC), rtol=1e-6)
    for above in (0.0, -below):
        value, slope = points.surface(above)
        np.testing.assert_allclose(value, 0.9 / _Q1, rtol=1e-6)
        assert slope == 0.0


def test_a_porosity_stored_just_below_the_limit_has_the_tangent_of_the_limit():
    points = _Points(_model(tol_res=1.0e-13, tol_inc=1.0e-16))
    strain = 2.0e-3 * _PATHS
    at_limit = points.tangent(strain)
    below = points.tangent(strain, f=_F_LIMIT * (1.0 - 5.0e-13))
    np.testing.assert_allclose(below, at_limit, rtol=0, atol=1e-8 * np.abs(at_limit).max())


def test_the_frozen_response_does_not_read_the_strain():
    model = _model(coalesced_response="frozen")
    assert not model.tracks_coalesced_strain
    points = _Points(model)
    strain = 2.0e-3 * _PATHS
    for f in (0.05, 0.24):  # plastic, frozen
        plain = points.step(strain, f=f, peeq=0.0)
        with_strain = points.step(strain, f=f, peeq=0.0, e=0.04)
        assert (plain["dEq"] > 0.0).all() == (f == 0.05)
        for name in ("stress", "q", "p", "f", "peeq"):
            np.testing.assert_array_equal(plain[name], with_strain[name])
        np.testing.assert_array_equal(with_strain["e"], 0.0)


def test_the_default_drop_strain():
    model = _model()
    assert model.tracks_coalesced_strain
    assert model.coalescence_drop_strain == 0.05


@pytest.mark.parametrize("value", [0.0, -0.1, float("nan"), float("inf")])
def test_a_drop_strain_that_is_not_positive_and_finite_is_refused(value):
    with pytest.raises(ValueError, match="coalescence_drop_strain"):
        _model(coalescence_drop_strain=value)


@pytest.mark.parametrize("ti_type", [ti.f32, ti.f64], ids=["f32", "f64"])
def test_the_limit_margin_is_one_of_effective_porosity(ti_type):
    """``ff`` is 10 units of 2^-25 above ``fc = 0.25``, so ``q1 f*`` rises by 1/20 per unit. A point
    at ``fc`` has ``q1 f* = 1/2`` and half the flow stress in shear; it is not coalesced although
    its porosity is within 1e-6 of the limit."""
    unit, trial = 2.0**-25, 250.0  # [-], [MPa]
    options = {"q1": 2.0, "fc": 0.25, "ff": 0.25 + 10.0 * unit, "f_N": 0.0}
    points = _Points(_model(ti_type=ti_type, hardening=0.0, **options), ti_type)
    out = points.step(np.array([trial / (3.0 * _MU) * _SHEAR]), f=0.25)
    assert out["converged"][0] == 1.0
    assert out["f"][0] == 0.25 and out["e"][0] == 0.0
    np.testing.assert_allclose(out["q"], 0.5 * _SIG_Y0, rtol=3e-4 if ti_type == ti.f32 else 3e-6)


def test_a_coalescence_range_below_the_float_resolution_is_refused():
    """In f32 the porosities 0.25 and 0.25 + 1e-8 are one number, in f64 they are not."""
    from ticonstit.GTN_Uni import GTNParamPalette

    narrow = {"q1": 2.0, "fc": 0.25, "ff": 0.25 + 1.0e-8}
    _model(ti_type=ti.f64, **narrow)
    with pytest.raises(ValueError, match=r"ff must exceed fc by at least 4 units.*float32"):
        _model(ti_type=ti.f32, **narrow)
    palette = GTNParamPalette([{"q2": 1.0, **narrow}], group_ids=np.zeros(1, dtype=int))
    with pytest.raises(ValueError, match=r"ff must exceed fc by at least 4 units.*float32"):
        _model(ti_type=ti.f32, param_palette=palette)
