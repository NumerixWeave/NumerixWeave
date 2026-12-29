"""The implicit GTN return takes the matrix flow stress at the end of the step.

* Without voids it is the backward-Euler J2 return: on a proportional path the stress does not
  depend on the number of steps, with strain, rate and temperature dependence and with a table
  that softens.
* With voids it converges at first order to the rate equations, integrated here in NumPy.
* The tangent is the derivative of the update for each kind of flow stress.
* Where a softening matrix allows several states, the return takes the first one that a growing
  load reaches, and the tangent is the derivative there too. A matrix that hardens from almost no
  strength is solved the same way.
* Where no state exists the return is reported as not converged, with the reason: no strength at
  melt, a matrix that loses its strength within the step, a porosity above ``ff``.

Stresses in MPa.
"""

import gc

import numpy as np
import pytest
import taichi as ti
from _helpers.gtn_uni_material_point import LinearHardening, StressModelStub

_E, _NU = 200.0e3, 0.3  # [MPa], [-]
_BULK = _E / 3.0 / (1.0 - 2.0 * _NU)
_MU = _E / 2.0 / (1.0 + _NU)
_Q1, _Q2, _FC, _FF = 1.5, 1.0, 0.12, 0.25
_N = 16
_COLUMNS = ("p", "q", "f", "peeq", "converged", "failure", "search", "temperature")
_T0 = 300.0  # [K]

_POWER = {"sigma0": 350.0, "eps0": (350.0 / 900.0) ** (1.0 / 0.15), "n": 0.15}
_JC = {"A": 350.0, "B": 275.0, "n_JC": 0.36, "C_JC": 0.022, "edot_ref": 1.0, "m_JC": 1.0}
_JC.update(T_ref=293.0, T_melt=1793.0)
_TABLES = {
    "softening": [[0.0, 400.0], [0.1, 300.0]],
    "steep": [[0.0, 400.0], [0.01, 40.0]],
    # Falls gently, then steeply, then stays low.
    "dip": [[0.0, 400.0], [0.002, 304.9143], [0.0025, 180.0], [0.0027, 180.0], [0.0032, 150.0]],
    # Falls by 80 MPa over 2e-4 after a gentle start: more steeply than ``-3 mu``.
    "drop": [[0.0, 400.0], [0.001, 390.0], [0.0012, 310.0], [0.01, 300.0]],
    # Within reach of a trial stress of 500 MPa at 3 mu = 1e5 MPa the work ``x sigma_bar(x)`` rises,
    # and yet the second piece falls more steeply than ``-3 mu``.
    "crossings": [[0.0, 400.0], [0.00165, 336.64], [0.0022, 275.0]],
    # Slope -49152 MPa up to a strain of 1/512, where a strength of 288 MPa is left.
    "balanced": [[0.0, 384.0], [1.0 / 512.0, 288.0 - 96.0 * 2.0**-40]],
}

# Strain directions: isochoric with an equivalent strain of 1 per unit length, and uniaxial
# tension with the elastic lateral contraction, whose mean stress rises in the plastic range.
_ISOCHORIC = np.array([1.0, -0.5, -0.5, 0.0, 0.0, 0.0])
_TENSION = np.array([1.0, -0.3, -0.3, 0.0, 0.0, 0.0])


@pytest.fixture(scope="module", autouse=True)
def init_taichi():
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    yield
    gc.collect()
    ti.reset()


def _law(name, ti_type=ti.f64):
    from ticonstit.generated.plasticity.johnson_cook import JohnsonCook
    from ticonstit.generated.plasticity.tabulated_isotropic import TabulatedIsotropic
    from ticonstit.Stress_models.PlasticityModels import PowerLawModel

    if name == "power":
        return PowerLawModel({**_POWER, "edot0": 1.0, "m": 0.0, "k": 0.0, "T_melt": 1800.0})
    if name == "johnson_cook":
        return JohnsonCook(_JC)
    if name == "constant":
        return LinearHardening(400.0, 0.0, ti_type=ti_type)
    if name == "nearly_no_strength":
        return LinearHardening(1.0e-6, 1000.0, ti_type=ti_type)
    if name == "falling_line":
        return LinearHardening(400.0, -1.0e5, ti_type=ti_type)
    return TabulatedIsotropic({"table": _TABLES[name]}, ti_type=ti_type)


def _flow_stress(name, peeq, rate=0.0, temperature=_T0):
    """The laws of :func:`_law`, written out."""
    if name == "power":
        return _POWER["sigma0"] * (1.0 + peeq / _POWER["eps0"]) ** _POWER["n"]
    if name == "johnson_cook":
        share = (temperature - _JC["T_ref"]) / (_JC["T_melt"] - _JC["T_ref"])
        static = _JC["A"] + _JC["B"] * (peeq + 1.0e-12) ** _JC["n_JC"]
        return static * (1.0 + _JC["C_JC"] * np.log1p(rate)) * (1.0 - share)
    return np.interp(peeq, *np.transpose(_TABLES[name]))


def _model(name, f_N=0.0, shear=_MU, ti_type=ti.f64, thermal=None, **options):
    """The implicit law with shear modulus ``shear`` [MPa]; ``options`` replace the values here.

    ``name`` is one of :func:`_law` or a law itself.
    """
    from ticonstit.GTN_Uni import constitutive_model
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic

    young = 2.0 * shear * (1.0 + _NU)
    elastic = ElasticIsotropic({"E": young, "nu": _NU, "rho": 7.85e-9}, ti_type=ti_type)
    values = {
        "q1": _Q1,
        "q2": _Q2,
        "fc": _FC,
        "ff": _FF,
        "f_N": f_N,
        "s_N": 0.1,
        "eps_N": 0.1,
        "tol_res": 1.0e-13,
        "tol_inc": 1.0e-16,
        **options,
    }
    values.setdefault("do_rate", int(name == "johnson_cook"))
    law = _law(name, ti_type) if isinstance(name, str) else name
    return constitutive_model(
        StressModelStub(elastic, law, thermal=thermal),
        GTN_Update_Flag="Implicit",
        ti_type=ti_type,
        **values,
    )


@ti.data_oriented
class _Points:
    """The implicit update and its tangent for up to ``_N`` points at one temperature."""

    def __init__(self, model, max_iter=100):
        self.model = model
        self.max_iter = max_iter
        self.ti_type = model.float_ti
        self.dtype = np.float32 if self.ti_type == ti.f32 else np.float64
        self.rate = ti.Vector.field(6, self.ti_type, shape=_N)
        self.stress0 = ti.Vector.field(6, self.ti_type, shape=_N)
        self.state0 = ti.field(self.ti_type, shape=(_N, 2))  # f, peeq
        self.stress = ti.Vector.field(6, self.ti_type, shape=_N)
        self.result = ti.field(self.ti_type, shape=(_N, len(_COLUMNS)))
        self.cep = ti.Matrix.field(6, 6, self.ti_type, shape=_N)

    @ti.kernel
    def _update(self, temperature: ti.f64, dt: ti.f64):
        for i in range(_N):
            inp = self.model._make_input(
                self.rate[i],
                self.stress0[i],
                self.state0[i, 1],
                self.state0[i, 0],
                ti.cast(temperature, self.ti_type),
                ti.cast(dt, self.ti_type),
            )
            inp.max_iter = self.max_iter
            out = self.model.Stress_Update(inp)
            self.stress[i] = out.stress
            self.result[i, 0] = out.p
            self.result[i, 1] = out.VM
            self.result[i, 2] = out.f
            self.result[i, 3] = out.peeq
            self.result[i, 4] = out.converged
            self.result[i, 5] = out.failure
            self.result[i, 6] = out.search
            self.result[i, 7] = out.El_Temp

    @ti.kernel
    def _tangent(self, temperature: ti.f64, dt: ti.f64):
        for i in range(_N):
            self.cep[i] = self.model.get_Cep_implicit(
                self.rate[i],
                self.stress0[i],
                self.state0[i, 1],
                self.state0[i, 0],
                temperature,
                dt,
                symmetrize=False,
            )

    def _load(self, strain, f, peeq, stress, dt):
        """Fill the first rows; the other points stay unloaded."""
        count = len(strain)
        rate, stress0, state = np.zeros((_N, 6)), np.zeros((_N, 6)), np.zeros((_N, 2))
        rate[:count], stress0[:count] = strain / dt, stress
        state[:count, 0], state[:count, 1] = f, peeq
        self.rate.from_numpy(rate.astype(self.dtype))
        self.stress0.from_numpy(stress0.astype(self.dtype))
        self.state0.from_numpy(state.astype(self.dtype))
        return count

    def step(self, strain, f=0.0, peeq=0.0, stress=0.0, temperature=_T0, dt=1.0):
        """Results by column name for the strain increments ``strain``."""
        count = self._load(np.atleast_2d(strain), f, peeq, stress, dt)
        self._update(temperature, dt)
        out = dict(zip(_COLUMNS, self.result.to_numpy()[:count].T, strict=True))
        out["stress"] = self.stress.to_numpy()[:count]
        return out

    def tangent(self, strain, f=0.0, peeq=0.0, stress=0.0, temperature=_T0, dt=1.0):
        count = self._load(np.atleast_2d(strain), f, peeq, stress, dt)
        self._tangent(temperature, dt)
        return self.cep.to_numpy()[:count]

    def march(self, strain, steps, f=0.0, peeq=0.0, **conditions):
        """``strain`` in equal steps from zero stress; the list of the step results."""
        state, history = {"f": f, "peeq": peeq, "stress": 0.0}, []
        for _ in range(steps):
            out = self.step(strain / steps, **state, **conditions)
            assert out["converged"][0] == 1.0
            history.append(out)
            state = {name: out[name] for name in state}
        return history


# ---------------------------------------------------------------------------------------------
# No voids: J2
# ---------------------------------------------------------------------------------------------
def _j2_mises(flow_stress, total, plastic0=0.0):
    """von Mises stress ``3 mu (total - x) = flow_stress(plastic0 + x)`` at the total equivalent
    strain ``total``, by bisection; it falls with ``x`` faster than the flow stress. Below yield
    ``x`` goes to 0 and the stress is elastic."""
    low, high = 0.0, total
    for _ in range(200):
        middle = 0.5 * (low + high)
        if 3.0 * _MU * (total - middle) > flow_stress(plastic0 + middle):
            low = middle
        else:
            high = middle
    return 3.0 * _MU * (total - high)


@pytest.mark.parametrize("f0", [1.0e-4, 1.0e-6, 0.0])
@pytest.mark.parametrize("name", ["power", "softening"])
def test_without_voids_the_stress_is_that_of_j2_for_any_number_of_steps(name, f0):
    """Every step ends on the J2 solution, the first one too. In shear voids do not grow. They
    lower the yield stress to ``(1 - q1 f0) sigma_bar``, and the work closure then gives the matrix
    strain ``(1 - q1 f0) / (1 - f0)`` of the plastic strain of the point."""
    points, total = _Points(_model(name)), 0.0325
    strength = 1.0 - _Q1 * f0

    def yield_stress(plastic):
        return strength * _flow_stress(name, strength / (1.0 - f0) * plastic)

    for steps in (1, 2, 8, 32):
        history = points.march(total * _ISOCHORIC, steps, f=f0)
        observed = [out["q"][0] for out in history]
        expected = [_j2_mises(yield_stress, total * (k + 1) / steps) for k in range(steps)]
        np.testing.assert_allclose(observed, expected, rtol=1e-10)


@pytest.mark.parametrize("dt", [1.0, 1.0e-3, 1.0e-6])
@pytest.mark.parametrize("temperature", [_T0, 1000.0])
def test_rate_and_temperature_scale_the_end_of_step_flow_stress(temperature, dt):
    """Johnson-Cook at strain rates up to 5e3 / s, from a point without plastic strain."""
    points, total, steps = _Points(_model("johnson_cook")), 0.02, 4
    stress, plastic = 0.0, 0.0
    history = points.march(total * _ISOCHORIC, steps, temperature=temperature, dt=dt)
    for out in history:
        start = plastic

        def flow_stress(peeq, start=start):
            return _flow_stress("johnson_cook", peeq, (peeq - start) / dt, temperature)

        # The stress carried into the step counts as elastic strain of the step.
        stress = _j2_mises(flow_stress, total / steps + stress / (3.0 * _MU), start)
        np.testing.assert_allclose(out["q"][0], stress, rtol=1e-10)
        plastic = out["peeq"][0]
    assert plastic > 0.9 * total - stress / (3.0 * _MU)


# ---------------------------------------------------------------------------------------------
# With voids: the rate equations
# ---------------------------------------------------------------------------------------------
_F0, _PEEQ0, _F_N, _TOTAL = 0.02, 0.05, 0.04, 0.03


def _rate_solution(steps=4000):
    """``(p, q)`` of the GTN rate equations along ``_TENSION``, by Runge-Kutta from first yield."""
    volumetric, deviatoric = _TENSION[:3].sum(), 2.0 / 3.0 * 1.3  # per unit axial strain

    def partials(p, q, f, peeq):
        sb = _flow_stress("power", peeq)
        x = 1.5 * _Q2 * p / sb
        phi = (q / sb) ** 2 + 2.0 * _Q1 * f * np.cosh(x) - 1.0 - (_Q1 * f) ** 2
        dp = 3.0 * _Q1 * _Q2 * f * np.sinh(x) / sb
        dq = 2.0 * q / sb**2
        ds = -(p * dp + q * dq) / sb  # Phi depends on p / sb and q / sb
        df = 2.0 * _Q1 * np.cosh(x) - 2.0 * _Q1**2 * f
        return sb, phi, dp, dq, ds, df

    def slope(state):
        p, q, f, peeq = state
        sb, _phi, dp, dq, ds, df = partials(*state)
        hardening = _POWER["n"] * sb / (_POWER["eps0"] + peeq)
        nucleation = _F_N / (0.1 * np.sqrt(2.0 * np.pi)) * np.exp(-0.5 * ((peeq - 0.1) / 0.1) ** 2)
        matrix = (p * dp + q * dq) / ((1.0 - f) * sb)
        load = _BULK * dp * volumetric + 3.0 * _MU * dq * deviatoric
        resistance = _BULK * dp**2 + 3.0 * _MU * dq**2
        resistance -= (ds * hardening + df * nucleation) * matrix + df * (1.0 - f) * dp
        rate = load / resistance
        return np.array(
            [
                _BULK * (volumetric - rate * dp),
                3.0 * _MU * (deviatoric - rate * dq),
                (1.0 - f) * rate * dp + nucleation * rate * matrix,
                rate * matrix,
            ]
        )

    def elastic(strain):
        return np.array([_BULK * volumetric * strain, 3.0 * _MU * deviatoric * strain, _F0, _PEEQ0])

    low, high = 0.0, _TOTAL
    for _ in range(100):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if partials(*elastic(middle))[1] < 0.0 else (low, middle)
    state, h = elastic(low), (_TOTAL - low) / steps
    for _ in range(steps):
        k1 = slope(state)
        k2 = slope(state + 0.5 * h * k1)
        k3 = slope(state + 0.5 * h * k2)
        k4 = slope(state + h * k3)
        state = state + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    assert abs(partials(*state)[1]) < 1e-8 and state[2] < _FC
    return state[:2]


def test_a_porous_point_converges_at_first_order_to_the_rate_equations():
    points, exact = _Points(_model("power", f_N=_F_N)), _rate_solution()
    errors = []
    for steps in (40, 80, 160, 320):
        out = points.march(_TOTAL * _TENSION, steps, f=_F0, peeq=_PEEQ0)[-1]
        errors.append(np.linalg.norm([out["p"][0] - exact[0], out["q"][0] - exact[1]]))
    errors = np.array(errors) / np.linalg.norm(exact)
    orders = np.log2(errors[:-1] / errors[1:])
    print(f"errors {errors}, orders {orders}")
    assert errors[-1] < 5e-3
    assert (orders[1:] > 0.8).all() and (orders[1:] < 1.2).all()


# ---------------------------------------------------------------------------------------------
# Tangent
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("name", "conditions"),
    [
        ("power", {}),
        ("softening", {}),
        ("johnson_cook", {"dt": 1.0}),
        ("johnson_cook", {"dt": 1.0e-6}),
        ("johnson_cook", {"dt": 1.0e-6, "temperature": 1000.0}),
    ],
    ids=["hardening", "softening", "slow", "fast", "fast_and_hot"],
)
def test_the_tangent_is_the_derivative_of_the_update(name, conditions):
    """Central differences in the strain increment, in tension, compression and shear."""
    points = _Points(_model(name, f_N=_F_N))
    shear = np.array([0.1, 0.0, 0.0, 1.0, 0.3, 0.0])
    strain = 4.0e-3 * np.array([_TENSION, -_TENSION, shear])
    state = {"f": _F0, "peeq": 0.03, **conditions}
    base = points.step(strain, **state)
    assert (base["converged"] == 1.0).all() and (base["peeq"] > 0.0305).all()
    cep = points.tangent(strain, **state)
    h, differences = 1.0e-7, np.zeros_like(cep)
    for k in range(6):
        delta = h * np.eye(6)[k]
        plus, minus = points.step(strain + delta, **state), points.step(strain - delta, **state)
        assert (plus["converged"] == 1.0).all() and (minus["converged"] == 1.0).all()
        differences[:, :, k] = (plus["stress"] - minus["stress"]) / (2.0 * h)
    norm = np.linalg.norm(differences, axis=(1, 2))
    error = np.linalg.norm(cep - differences, axis=(1, 2)) / norm
    print(f"tangent error {error}")
    assert error.max() < 1e-6


# ---------------------------------------------------------------------------------------------
# Steep softening
# ---------------------------------------------------------------------------------------------
def test_the_first_state_is_taken_where_a_table_allows_several():
    """At a trial stress of 500 MPa the line ``500 - 3 mu x`` crosses the table first on its gentle
    part, at 309 MPa, and again at 150 MPa behind the steep part. The work ``x sigma_bar(x)`` falls
    in between, so a growing load does not reach the second state."""
    stiffness = 1.0e5  # 3 mu [MPa]
    points = _Points(_model("dip", shear=stiffness / 3.0))
    out = points.step(500.0 / stiffness * _ISOCHORIC)
    slope = (_TABLES["dip"][1][1] - 400.0) / 0.002
    plastic = (500.0 - 400.0) / (stiffness + slope)
    assert plastic < 0.002
    assert _flow_stress("dip", 0.0035) == pytest.approx(500.0 - stiffness * 0.0035)
    assert out["converged"][0] == 1.0
    np.testing.assert_allclose(out["q"], 500.0 - stiffness * plastic, rtol=1e-10)
    np.testing.assert_allclose(out["peeq"], plastic, rtol=1e-10)


def test_a_singular_first_newton_matrix_does_not_stop_the_return():
    """At twice the initial strength a slope of ``-3 mu / 4`` cancels the elastic part of the
    derivative of the yield function, here to 1e-12. The Newton step then leaves the range of
    admissible increments by far. The state is on the constant part of the table, at 288 MPa."""
    stiffness = 196608.0  # 3 mu [MPa]
    points = _Points(_model("balanced", shear=stiffness / 3.0))
    out = points.step(768.0 / stiffness * _ISOCHORIC)
    assert out["converged"][0] == 1.0
    np.testing.assert_allclose(out["q"], 288.0, rtol=1e-10)
    np.testing.assert_allclose(out["peeq"], (768.0 - 288.0) / stiffness, rtol=1e-10)


@pytest.mark.parametrize("f0", [0.0, 0.01])
def test_a_state_behind_the_largest_matrix_work_is_reached(f0):
    """The steep table falls from 400 to 40 MPa over 0.01, less steeply than ``-3 mu``, and stays
    there. A strain of 0.02 has one state in balance, at the low end. ``x sigma_bar(x)`` has its
    maximum at 0.0056, long before it, so the Newton iteration on the work cannot reach it. In shear
    voids lower the strength to ``(1 - q1 f0) sigma_bar`` and do not grow."""
    x = np.linspace(0.0, 0.02, 200001)
    strength = _flow_stress("steep", x)
    assert x[np.argmax(x * strength)] < 0.006
    out = _Points(_model("steep")).step(0.02 * _ISOCHORIC, f=f0)
    assert out["converged"][0] == 1.0
    share = 1.0 - _Q1 * f0
    np.testing.assert_allclose(out["q"], share * 40.0, rtol=1e-10)
    plastic = 0.02 - share * 40.0 / (3.0 * _MU)
    np.testing.assert_allclose(out["peeq"], share / (1.0 - f0) * plastic, rtol=1e-10)


def _all_states(name, trial, f0, samples=20001):
    """Every ``(x, p, q, f)`` in balance after a step from zero stress, in order of the matrix strain
    ``x`` and without nucleation: at each ``x`` the plastic increments of the trial stress
    ``trial = (p, q)`` at the flow stress of ``x``, at the first root below the trial mean stress
    (a fine scan and a bisection), then the sign changes of
    ``(1 - f0) x sigma_bar - (p dEp + q dEq)``."""
    p_tr, q_tr = trial

    def surface(p, strength):
        f = f0 + (1.0 - f0) * (p_tr - p) / _BULK
        square = 1.0 + (_Q1 * f) ** 2 - 2.0 * _Q1 * f * np.cosh(1.5 * _Q2 * p / strength)
        return f, square

    def state(p, strength):
        f, square = surface(p, strength)
        q = strength * np.sqrt(np.maximum(square, 0.0))
        flow_p = 3.0 * _Q1 * _Q2 * f * np.sinh(1.5 * _Q2 * p / strength) / strength
        flow_q = 2.0 * q / strength**2
        rest = (p_tr - p) / _BULK * flow_q - (q_tr - q) / (3.0 * _MU) * flow_p
        return f, q, (square > 0.0) & (rest > 0.0)

    def at(x):
        strength = _flow_stress(name, x)
        # The porosity of the start bounds the mean stress on the surface.
        bound = np.arccosh((1.0 + (_Q1 * f0) ** 2) / (2.0 * _Q1 * f0)) * strength / 1.5 / _Q2
        high, step = np.minimum(p_tr, bound), np.minimum(p_tr, bound) / 400.0
        searching = np.ones(x.shape, dtype=bool)
        for _ in range(399):
            searching &= ~state(high - step, strength)[2]
            high = np.where(searching, high - step, high)
        low = np.maximum(high - step, 0.0)
        for _ in range(60):
            p = 0.5 * (low + high)
            f, q, below = state(p, strength)
            low, high = np.where(below, p, low), np.where(below, high, p)
        work = p * (p_tr - p) / _BULK + q * (q_tr - q) / (3.0 * _MU)
        return (1.0 - f0) * x * strength - work, p, q, f

    reach = 3.0 * (q_tr / (3.0 * _MU) + p_tr / _BULK)
    grid = np.linspace(0.0, reach, samples)
    balance = at(grid)[0]
    low = grid[:-1][np.diff(np.sign(balance)) != 0.0]
    high = low + grid[1]
    sign = np.sign(at(low)[0])
    for _ in range(60):
        middle = 0.5 * (low + high)
        same = np.sign(at(middle)[0]) == sign
        low, high = np.where(same, middle, low), np.where(same, high, middle)
    return np.transpose([low, *at(low)[1:]])


@pytest.mark.parametrize("ti_type", [ti.f32, ti.f64], ids=["f32", "f64"])
def test_the_first_porous_state_is_taken_on_every_side_of_a_drop(ti_type):
    """Uniaxial tension with voids over a range of loads: before the drop there is one state, then
    three of which the first is before the drop, and one behind it once the load has passed the
    largest one that the first branch carries."""
    tolerances = {} if ti_type == ti.f64 else {"tol_res": None, "tol_inc": None}
    points = _Points(_model("drop", ti_type=ti_type, **tolerances))
    strain = np.linspace(2.4e-3, 3.6e-3, _N)[:, None] * _TENSION
    out = points.step(strain, f=_F0)
    volumetric, deviatoric = _TENSION[:3].sum(), 2.0 / 3.0 * 1.3
    counts, expected = [], []
    for e in strain[:, 0]:
        trial = _BULK * volumetric * e, 3.0 * _MU * deviatoric * e
        states = _all_states("drop", trial, _F0)
        counts.append(len(states))
        expected.append(states[0])
    x, p, q, f = np.transpose(expected)
    print(f"states {counts}, first at {x}")
    assert {1, 3} <= set(counts) and x.min() < 0.001 and x.max() > 0.0012
    assert (out["converged"] == 1.0).all()
    np.testing.assert_array_equal(out["search"], np.where(x > 0.0012, 2, 1))
    rtol = 1e-9 if ti_type == ti.f64 else 2e-3
    for name, reference in (("p", p), ("q", q), ("f", f), ("peeq", x)):
        np.testing.assert_allclose(out[name], reference, rtol=rtol, err_msg=name)


@pytest.mark.parametrize(("name", "search"), [("softening", 0.0), ("drop", 2.0)])
def test_the_first_state_is_taken_at_a_high_mean_stress(name, search):
    """A softening matrix at a mean stress of three times the flow stress, where the growth of few
    voids softens the point as well and may give two mean stresses at one matrix strain. The gentle
    start of the drop is already too steep there: the first yielding load passes the drop."""
    direction, f0 = np.array([1.0, 0.8, 0.8, 0.0, 0.0, 0.0]), 3.0e-3
    points = _Points(_model(name))
    strain = np.r_[np.linspace(3.1e-3, 3.3e-3, 10), np.linspace(3.35e-3, 3.8e-3, 6)]
    strain = strain[:, None] * direction
    out = points.step(strain, f=f0)
    assert (out["converged"] == 1.0).all()
    flows = out["peeq"] > 0.0
    strain, out = strain[flows], {name: values[flows] for name, values in out.items()}
    trial = strain[:, 0] * _BULK * 2.6, strain[:, 0] * 3.0 * _MU * 2.0 / 3.0 * 0.2
    states = [_all_states(name, pair, f0) for pair in zip(*trial, strict=True)]
    ratio = out["p"] / _flow_stress(name, out["peeq"])
    print(f"states {[len(s) for s in states]}, p / sigma_bar {ratio}, search {out['search']}")
    assert (ratio > 3.0).sum() >= 6 and set(out["search"]) == {search}
    x, p, q, f = np.transpose([s[0] for s in states])
    for column, reference in (("p", p), ("q", q), ("f", f), ("peeq", x)):
        np.testing.assert_allclose(out[column], reference, rtol=1e-8, err_msg=column)


def test_a_step_over_a_drop_and_many_small_ones_end_close_together():
    """One step against 64 across the drop, with strain nucleation and plastic heat. No path is
    continuous there. The porosity and the heat of a jump hold values of its start and end, so the
    difference does not go to zero with the step, but it stays small."""
    from ticonstit.Stress_models.ThermalIsotropic import ThermalIsotropic

    thermal = ThermalIsotropic({"specific_heat": 4.6e8, "QT_factor": 0.9})  # [mJ/(t K)], [-]
    points = _Points(_model("drop", f_N=_F_N, thermal=thermal))
    whole = points.step(4.0e-3 * _TENSION, f=_F0)
    state, jumps = {"f": _F0, "peeq": 0.0, "stress": 0.0, "temperature": _T0}, 0
    for _ in range(64):
        out = points.step(4.0e-3 / 64 * _TENSION, **state)
        assert out["converged"][0] == 1.0
        jumps += int(out["search"][0] == 2.0)
        state = {name: out[name] if name != "temperature" else out[name][0] for name in state}
    assert whole["converged"][0] == 1.0 and whole["search"][0] == 2.0
    assert jumps == 1
    heat = [end["temperature"][0] - _T0 for end in (whole, out)]
    gaps = {name: abs(whole[name][0] / out[name][0] - 1.0) for name in ("p", "q", "f", "peeq")}
    gaps["heat"] = abs(heat[0] / heat[1] - 1.0)
    print(f"gaps {gaps}")
    assert min(heat) > 0.0
    assert max(gaps[name] for name in ("p", "q", "f", "peeq")) < 0.04
    assert gaps["heat"] < 0.11


def _solve_work(model, works, starts, peeq, dt, temperature=_T0):
    """The matrix work equation for each work ``w`` and each increment that the iteration starts at.

    Returns ``(sb, x, beta, solved)`` and the law evaluated anew, by another kernel, at ``x`` and at
    the increments a few units in the last place beside it: ``(sb, beta)`` of each.
    """
    ti_type = model.float_ti
    dtype = np.float32 if ti_type == ti.f32 else np.float64
    works, starts = np.asarray(works, dtype=dtype), np.asarray(starts, dtype=dtype)
    shape = (works.size, starts.size)
    work_of, start_of = (ti.field(ti_type, shape=values.size) for values in (works, starts))
    work_of.from_numpy(works)
    start_of.from_numpy(starts)
    found = ti.Vector.field(4, ti_type, shape=shape)
    x_at = ti.field(ti_type, shape=(*shape, 3))
    law_at = ti.Vector.field(2, ti_type, shape=(*shape, 3))

    @ti.func
    def point():
        zero = ti.Vector.zero(ti_type, 6)
        return model._make_input(
            zero,
            zero,
            ti.cast(ti.f64(peeq), ti_type),
            0.0,
            temperature,
            ti.cast(ti.f64(dt), ti_type),
        )

    @ti.kernel
    def solve():
        for i, j in found:
            inp = point()
            gp = model._gtn_params_elem(0)
            sb0, beta0 = model._flow_stress_slope(inp.peeq, ti.cast(0.0, ti_type), inp, gp)
            sb_near, beta_near = model._flow_stress_slope(inp.peeq, start_of[j], inp, gp)
            sb, x, beta, solved = model._work_closure(
                work_of[i], sb0, beta0, start_of[j], sb_near, beta_near, inp, gp
            )
            found[i, j] = ti.Vector([sb, x, beta, ti.cast(solved, ti_type)])

    @ti.kernel
    def evaluate():
        for index in ti.grouped(law_at):
            inp = point()
            sb, beta = model._flow_stress_slope(
                inp.peeq, x_at[index], inp, model._gtn_params_elem(0)
            )
            law_at[index] = ti.Vector([sb, beta])

    solve()
    result = found.to_numpy()
    x = result[..., 1]
    beside = 4.0 * np.finfo(dtype).eps * np.array([0.0, -1.0, 1.0])
    x_beside = (x[..., None] * (1.0 + beside)).astype(dtype)
    x_at.from_numpy(x_beside)
    evaluate()
    law = law_at.to_numpy().astype(np.float64)
    phi = x_beside.astype(np.float64) * law[..., 0] - works.astype(np.float64)[:, None, None]
    return *np.moveaxis(result.astype(np.float64), -1, 0), law, phi


def _voce(ti_type=ti.f64, **values):
    from ticonstit.Stress_models.PlasticityModels import VoceHardeningModel

    card = {"edot0": 1.0, "m": 0.0, "alpha": 0.0, "T_ref": 293.0, **values}
    return VoceHardeningModel(card, ti_type=ti_type)


def _nixon(ti_type=ti.f64):
    """A rate factor with a kink: constant below 1e-7 / s, a square root above."""
    from ticonstit.Stress_models.NixonRateHardening import NixonRateHardening

    card = {"sigma0": 400.0, "eps0": 1.0, "n": 0.0, "m": 0.5, "edot0": 1.0e-7}
    return NixonRateHardening(card, ti_type=ti_type)


@pytest.mark.parametrize(
    ("name", "ti_type"),
    [("power", ti.f64), ("johnson_cook", ti.f64), ("constant", ti.f64), ("power", ti.f32)],
    ids=["power", "johnson_cook", "constant", "power-f32"],
)
def test_the_matrix_work_is_solved_from_any_start(name, ti_type):
    """``x sigma_bar(x) = w`` holds for strain increments from 1e-9 to 1, rate dependence included,
    also when the state that the iteration starts from is far away. Stress and slope are those of the
    law at the returned increment."""
    model = _model(name, ti_type=ti_type, tol_res=None, tol_inc=None)
    peeq, dt = 0.02, 1.0e-6
    works = 400.0 * np.logspace(-9, 0, 10)
    sb, x, beta, solved, law, phi = _solve_work(model, works, [0.0, 1.0e-6, 1.0e-2], peeq, dt)
    rtol = 3.0e-6 if ti_type == ti.f32 else 1.0e-12
    assert (solved == 1.0).all()
    assert (np.abs(phi[..., 0]) <= rtol * works[:, None]).all()
    np.testing.assert_allclose(sb, law[..., 0, 0], rtol=rtol)
    np.testing.assert_allclose(beta, law[..., 0, 1], rtol=30.0 * rtol)
    if ti_type == ti.f64 and name != "constant":
        # The slope is that of the law written out here, by central differences.
        h = 1.0e-4 * x
        up, down = (_flow_stress(name, peeq + x + d, (x + d) / dt) for d in (h, -h))
        np.testing.assert_allclose(beta, (up - down) / (2.0 * h), rtol=1.0e-4)


@pytest.mark.parametrize("ti_type", [ti.f64, ti.f32], ids=["f64", "f32"])
def test_the_first_branch_of_the_matrix_work_is_taken_from_any_start(ti_type):
    """This matrix loses its strength with strain and gains with the rate: its work reaches ``w`` at
    7.5e-4, falls below it and reaches it again at 1e-2. Both strengths rise there."""
    law = _voce(ti_type, sigma0=40.0, Q_inf=-39.8919291329265, b=1000.0, m=1.0)
    model = _model(law, ti_type=ti_type, do_rate=1, tol_res=None, tol_inc=None)
    _sb, x, beta, solved, _law, _phi = _solve_work(
        model, [0.4406266509954512], [0.0, 7.5e-4, 1.0e-2], 0.0, 2.5e-5
    )
    assert (solved == 1.0).all() and (beta > 0.0).all()
    np.testing.assert_allclose(x, 7.5e-4, rtol=1.0e-4 if ti_type == ti.f32 else 1.0e-9)


@pytest.mark.parametrize(
    ("ti_type", "start", "work"),
    [(ti.f64, 1.0009e-7, 4.0000002e-5), (ti.f32, 1.025e-7, 4.0002e-5)],
    ids=["f64", "f32"],
)
def test_a_step_across_a_kink_of_the_rate_factor_is_evaluated(ti_type, start, work):
    """The root lies just below the kink, the start just above it, where the slope is 2e9 MPa."""
    model = _model(_nixon(ti_type), ti_type=ti_type, do_rate=1, tol_res=None, tol_inc=None)
    _sb, _x, beta, solved, law, phi = _solve_work(model, [work], [start], 0.0, 1.0)
    assert solved[0, 0] == 1.0
    assert abs(phi[0, 0, 0]) <= (1.0e-6 if ti_type == ti.f32 else 1.0e-14) * work * (1.0 + 1.0e-6)
    np.testing.assert_allclose(beta[0, 0], law[0, 0, 0, 1], rtol=1.0e-5)


@pytest.mark.parametrize("ti_type", [ti.f64, ti.f32], ids=["f64", "f32"])
def test_a_steep_law_is_solved_as_far_as_its_rounding_allows(ti_type):
    """A strength of 1 that gains 4096 is a small difference of large numbers. In f32 it moves in
    jumps of 2.4e-4, so no increment may have a small residual; the one returned then has the
    residual change sign beside it."""
    law = _voce(ti_type, sigma0=1.0, Q_inf=4096.0, b=16384.0)
    model = _model(law, ti_type=ti_type, do_rate=1, tol_res=None, tol_inc=None)
    works = 4.659341357182711e-9 * np.array([1.0, 1.7, 40.0, 3000.0])
    sb, _x, _beta, solved, law_at, phi = _solve_work(model, works, [0.0, 1.0e-6], 0.0, 1.0)
    assert (solved == 1.0).all()
    np.testing.assert_allclose(sb, law_at[..., 0, 0], rtol=2.0e-6 if ti_type == ti.f32 else 1e-13)
    tol = (1.0e-6 if ti_type == ti.f32 else 1.0e-14) * works[:, None]
    changes_sign = phi.min(axis=-1) * phi.max(axis=-1) <= 0.0
    assert ((np.abs(phi[..., 0]) <= 1.001 * tol) | changes_sign).all()


@pytest.mark.parametrize("ti_type", [ti.f64, ti.f32], ids=["f64", "f32"])
def test_stress_and_slope_belong_to_the_same_piece_of_a_table(ti_type):
    """Work that ends within a rounding of a knot: the slope is 0 on one side, 393216 on the other."""
    from ticonstit.generated.plasticity.tabulated_isotropic import TabulatedIsotropic

    table = TabulatedIsotropic({"table": [[0.0, 128.0], [1.0 / 1024.0, 512.0]]}, ti_type=ti_type)
    model = _model(table, ti_type=ti_type, tol_res=None, tol_inc=None)
    unit = 2.0**-54 if ti_type == ti.f64 else 2.0**-25
    works = 0.5 + unit * np.array([-8.0, -2.0, -1.0, 0.0, 2.0, 8.0])
    sb, x, beta, solved, law, _phi = _solve_work(model, works, [0.0], 0.0, 1.0)
    assert (solved == 1.0).all()
    np.testing.assert_array_equal(beta, law[..., 0, 1])
    np.testing.assert_array_equal(beta, np.where(x < 1.0 / 1024.0, 393216.0, 0.0))
    np.testing.assert_array_equal(sb, law[..., 0, 0])


def _first_crossing(strength, work, end):
    """Smallest ``x`` at which ``x strength(x)`` reaches ``work``, by dense sampling."""
    x = np.linspace(0.0, end, 2_000_001)[1:]
    return x[np.argmax(x * strength(x) >= work)]


@pytest.mark.parametrize("ti_type", [ti.f64, ti.f32], ids=["f64", "f32"])
def test_a_branch_that_ends_early_in_the_step_is_not_skipped(ti_type):
    """At a high rate the work passes 22 at a strain of 0.002, falls to 8 and passes it again at 0.014,
    all far below the strain that the strength at zero rate would need."""
    law = _voce(ti_type, sigma0=40.0, Q_inf=-39.8919291329265, b=1000.0, m=1.0)
    model = _model(law, ti_type=ti_type, do_rate=1, tol_res=None, tol_inc=None)
    _sb, x, _beta, solved, _law, _phi = _solve_work(model, [22.0], [0.0, 1.4e-2], 0.0, 1.0e-6)

    def strength(x):
        return (40.0 - 39.8919291329265 * (1.0 - np.exp(-1000.0 * x))) * (1.0 + x / 1.0e-6)

    assert (solved == 1.0).all()
    np.testing.assert_allclose(x, _first_crossing(strength, 22.0, 3.0e-3), rtol=1.0e-3)


@pytest.mark.parametrize("ti_type", [ti.f64, ti.f32], ids=["f64", "f32"])
def test_a_law_derived_from_a_known_one_is_not_taken_for_it(ti_type):
    """The work of this one falls again after 1.5 and passes 1 three times."""
    from ticonstit.generated.plasticity.johnson_cook import JohnsonCook

    @ti.data_oriented
    class Hump(JohnsonCook):
        @ti.func
        def eval_components(self, peeq, edot, T, yield_scale=1.0):
            one, zero = ti.cast(1.0, self.float_ti), ti.cast(0.0, self.float_ti)
            rest = one - peeq
            strength = one + 16 * peeq * rest * rest
            slope = 16 * rest * rest - 32 * peeq * rest
            return yield_scale * strength, one, one, yield_scale * slope, zero, zero

    law = Hump({**_JC, "A": 1.0, "B": 0.0}, ti_type=ti_type)
    model = _model(law, ti_type=ti_type, tol_res=None, tol_inc=None)
    _sb, x, _beta, solved, _law, _phi = _solve_work(model, [1.0], [0.0, 1.0], 0.0, 1.0)
    first = _first_crossing(lambda x: 1.0 + 16.0 * x * (1.0 - x) ** 2, 1.0, 0.5)
    assert (solved == 1.0).all()
    np.testing.assert_allclose(x, first, rtol=1.0e-5)


@pytest.mark.parametrize("ti_type", [ti.f64, ti.f32], ids=["f64", "f32"])
def test_the_strength_behind_a_jump_of_a_table_is_kept(ti_type):
    """The strength rises from 1 to 5 within one rounding of the strain."""
    from ticonstit.generated.plasticity.tabulated_isotropic import TabulatedIsotropic

    unit = 2.0**-52 if ti_type == ti.f64 else 2.0**-23
    rows = [[0.0, 1.0], [1.0, 1.0], [1.0 + unit, 5.0], [2.0, 5.0]]
    table = TabulatedIsotropic({"table": rows}, ti_type=ti_type)
    model = _model(table, ti_type=ti_type, tol_res=None, tol_inc=None)
    _sb, x, _beta, solved, _law, _phi = _solve_work(model, [9.0], [0.0], 0.0, 1.0)
    assert solved[0, 0] == 1.0
    np.testing.assert_allclose(x, 1.8, rtol=1.0e-6 if ti_type == ti.f32 else 1.0e-13)


@pytest.mark.parametrize("ti_type", [ti.f64, ti.f32], ids=["f64", "f32"])
def test_a_work_that_falls_through_the_value_has_risen_through_it_before(ti_type):
    """The increments that are looked at include 1, where the work is 0.5 and falls."""
    from ticonstit.Stress_models.PlasticityModels import PowerLawSimp

    law = PowerLawSimp({"sigma0": 1.0, "K": -0.25, "n": 2.0, "p0": 0.5}, ti_type=ti_type)
    model = _model(law, ti_type=ti_type, tol_res=None, tol_inc=None)
    _sb, x, _beta, solved, _law, _phi = _solve_work(model, [0.5], [0.0], 0.0, 1.0)
    assert solved[0, 0] == 1.0
    np.testing.assert_allclose(x, np.sqrt(3.0) - 1.0, rtol=1.0e-5 if ti_type == ti.f32 else 1.0e-12)


@pytest.mark.parametrize("ti_type", [ti.f64, ti.f32], ids=["f64", "f32"])
def test_a_step_that_loses_more_than_half_the_strength_is_not_solved(ti_type):
    """The work of this matrix rises throughout while its strength falls from 40 to 10. A strain of 0.3
    leaves 32 and is solved, a strain of 5 leaves 10.2 and is too large a step."""
    law = _voce(ti_type, sigma0=40.0, Q_inf=-30.0, b=1.0)
    model = _model(law, ti_type=ti_type, tol_res=None, tol_inc=None)
    strain = np.array([0.3, 5.0])
    works = strain * (40.0 - 30.0 * (1.0 - np.exp(-strain)))
    _sb, x, _beta, solved, _law, _phi = _solve_work(model, works, [0.0], 0.0, 1.0)
    np.testing.assert_array_equal(solved[:, 0], [1.0, 0.0])
    np.testing.assert_allclose(x[0], 0.3, rtol=1.0e-5)


def test_an_explicit_step_evaluates_the_hardening_law_twice_per_state(monkeypatch):
    """The cost of the flow stress at the end of the step: one evaluation for the start of the step
    and two for each later state that the Newton iteration looks at, on the tangent of the state
    before and at the increment that is returned."""
    model = _model("power", tol_res=None, tol_inc=None)
    calls = ti.field(ti.i32, shape=2)
    components, state = model._hardening_components, model._implicit_state_near

    @ti.func
    def counted_components(peeq, edot, T, yield_scale, gp: ti.template()):
        calls[0] += 1
        return components(peeq, edot, T, yield_scale, gp)

    @ti.func
    def counted_state(
        dEp,
        dEq,
        p_tr,
        q_tr,
        dev,
        normal,
        chi,
        sb0,
        b0,
        x,
        sb,
        b,
        inp: ti.template(),
        gp: ti.template(),
    ):
        calls[1] += 1
        return state(dEp, dEq, p_tr, q_tr, dev, normal, chi, sb0, b0, x, sb, b, inp, gp)

    monkeypatch.setattr(model, "_hardening_components", counted_components)
    monkeypatch.setattr(model, "_implicit_state_near", counted_state)
    points = _Points(model)
    # On the yield surface of a porosity of 0.01 without mean stress.
    strength = (1.0 - 0.01 * _Q1) * _flow_stress("power", 0.02)
    start = strength * np.array([2.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0, 0.0, 0.0, 0.0])
    out = points.step(1.0e-5 * _ISOCHORIC, f=0.01, peeq=0.02, stress=start)
    assert (out["converged"] == 1).all() and (out["peeq"] > 0.02).all()
    evaluations, states = calls.to_numpy()
    # The first state is that of the trial stress, whose plastic work is zero. The points without
    # load evaluate the law once each.
    assert 2 <= states <= 4
    assert evaluations - (_N - 1) == 1 + 2 * (states - 1)


def test_the_search_is_compiled_where_newton_may_not_do():
    """Not for laws that do not soften, whose compile time it would double."""
    from ticonstit.GTN_Uni import FAILURE_STEEP_SOFTENING
    from ticonstit.Stress_models.PlasticityModels import VoceHardeningModel

    _TABLES["rising"] = [[0.0, 400.0], [0.1, 500.0]]
    _TABLES["gentle"] = [[0.0, 400.0], [1.0, 390.0]]
    for name in ("power", "johnson_cook", "rising", "gentle"):
        assert not _model(name)._has_equilibrium_search, name
        assert _model(name, state_search=True)._has_equilibrium_search, name
    for name in ("softening", "drop", "constant", "nearly_no_strength"):  # the last two: unknown
        assert _model(name)._has_equilibrium_search, name
    voce = {"sigma0": 350.0, "Q_inf": 200.0, "b": 10.0, "edot0": 1.0, "m": 0.0}
    voce.update(alpha=0.0, T_ref=300.0)
    for changes, needed in (({}, False), ({"sigma0": 1.0}, True), ({"Q_inf": -200.0}, True)):
        model = _model("power")
        plastic = VoceHardeningModel({**voce, **changes})
        stress_model = StressModelStub(model.StressModel.elastic, plastic)
        assert type(model)(stress_model)._has_equilibrium_search is needed, changes

    # Without the search a step that may have several states is refused, not taken on any of them.
    model = _model("crossings", shear=1.0e5 / 3.0, state_search=False)
    out = _Points(model).step(np.array([450.0, 500.0, 510.0])[:, None] / 1.0e5 * _ISOCHORIC)
    np.testing.assert_array_equal(out["converged"], 0.0)
    np.testing.assert_array_equal(out["failure"], FAILURE_STEEP_SOFTENING)


def test_the_first_crossing_is_taken_where_the_work_rises_throughout():
    """The line ``500 - 3 mu x`` crosses the table at 337.66 MPa and, behind the steep piece, at
    275 MPa. ``x sigma_bar(x)`` rises everywhere, so the work equation alone does not tell the two
    apart. At 510 MPa only the second crossing is left."""
    stiffness = 1.0e5  # 3 mu [MPa]
    x = np.linspace(0.0, 0.0022, 1001)
    assert (np.diff(x * _flow_stress("crossings", x)) > 0.0).all()
    points = _Points(_model("crossings", shear=stiffness / 3.0))
    trial = np.array([450.0, 500.0, 501.0, 510.0])  # [MPa]
    plastic = (trial - 400.0) / (stiffness + (336.64 - 400.0) / 0.00165)
    assert (plastic[:3] < 0.00165).all() and plastic[3] > 0.00165
    plastic[3] = (510.0 - 275.0) / stiffness
    out = points.step((trial / stiffness)[:, None] * _ISOCHORIC)
    assert (out["converged"] == 1.0).all()
    np.testing.assert_allclose(out["q"], trial - stiffness * plastic, rtol=1e-10)
    np.testing.assert_allclose(out["peeq"], plastic, rtol=1e-10)


@pytest.mark.parametrize("ti_type", [ti.f32, ti.f64], ids=["f32", "f64"])
def test_a_matrix_that_hardens_from_almost_no_strength_is_returned(ti_type):
    """``R = 1e-6 + 1000 x`` MPa at a trial stress of 500 MPa: the first Newton step is 1e-18, and
    the default number of steps does not lead to the solution."""
    stiffness = 1.0e5  # 3 mu [MPa]
    model = _model(
        "nearly_no_strength", shear=stiffness / 3.0, ti_type=ti_type, tol_res=None, tol_inc=None
    )
    out = _Points(model, max_iter=30).step(500.0 / stiffness * _ISOCHORIC)
    assert out["converged"][0] == 1.0
    plastic = (500.0 - 1.0e-6) / (stiffness + 1000.0)
    rtol = 1e-10 if ti_type == ti.f64 else 1e-4
    np.testing.assert_allclose(out["peeq"], plastic, rtol=rtol)
    np.testing.assert_allclose(out["q"], 1.0e-6 + 1000.0 * plastic, rtol=rtol)


@pytest.mark.parametrize("name", ["steep", "drop", "nearly_no_strength"])
def test_the_tangent_is_the_derivative_where_the_state_is_bracketed(name):
    """Central differences on both sides of the drop, behind the largest matrix work and at almost
    no initial strength."""
    points = _Points(_model(name, f_N=_F_N))
    shear = np.array([0.1, 0.0, 0.0, 1.0, 0.3, 0.0])
    strain = {
        "steep": np.array([5.0e-3 * _TENSION, 2.0e-2 * _ISOCHORIC, 0.02 * shear]),
        "drop": np.array([2.8e-3 * _TENSION, 3.6e-3 * _TENSION, 0.01 * shear]),
        "nearly_no_strength": np.array([5.0e-3 * _ISOCHORIC, 5.0e-3 * shear]),
    }[name]
    state = {"f": _F0 if name != "nearly_no_strength" else 1.0e-4}
    base = points.step(strain, **state)
    assert (base["converged"] == 1.0).all() and (base["peeq"] > 0.0).all()
    cep = points.tangent(strain, **state)
    h, differences = 1.0e-8, np.zeros_like(cep)
    for k in range(6):
        delta = h * np.eye(6)[k]
        plus, minus = points.step(strain + delta, **state), points.step(strain - delta, **state)
        assert (plus["converged"] == 1.0).all() and (minus["converged"] == 1.0).all()
        differences[:, :, k] = (plus["stress"] - minus["stress"]) / (2.0 * h)
    error = np.linalg.norm(cep - differences, axis=(1, 2))
    error /= np.linalg.norm(differences, axis=(1, 2))
    print(f"tangent error {error}")
    assert error.max() < 1e-6


# ---------------------------------------------------------------------------------------------
# No end-of-step state
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("temperature", [1793.0, 2000.0], ids=["at_melt", "above_melt"])
def test_a_matrix_without_strength_is_reported(temperature):
    from ticonstit.GTN_Uni import FAILURE_NO_STRENGTH

    model = _model("johnson_cook")
    points = _Points(model)
    model.reset_failed_flag()
    strain = np.tile(0.02 * _ISOCHORIC, (2, 1))
    out = points.step(strain, f=np.array([0.0, 0.01]), temperature=temperature)
    np.testing.assert_array_equal(out["converged"], 0.0)
    np.testing.assert_array_equal(out["failure"], FAILURE_NO_STRENGTH)
    assert model.simulation_failed_flag[None] == 1


def test_a_matrix_that_loses_its_strength_within_the_step_is_reported():
    """The strength falls to 0 at a strain of 0.004; the step needs more plastic strain than that."""
    from ticonstit.GTN_Uni import FAILURE_WORK_CLOSURE

    model = _model("falling_line")
    points = _Points(model)
    model.reset_failed_flag()
    out = points.step(np.tile(0.02 * _ISOCHORIC, (2, 1)), f=np.array([0.0, 0.01]))
    np.testing.assert_array_equal(out["converged"], 0.0)
    np.testing.assert_array_equal(out["failure"], FAILURE_WORK_CLOSURE)
    assert model.simulation_failed_flag[None] == 1


@pytest.mark.parametrize("ti_type", [ti.f32, ti.f64], ids=["f32", "f64"])
def test_a_porosity_just_above_the_failure_porosity_is_reported(ti_type):
    """``ff`` is 8 units of 2^-25 above ``fc``, so ``f*`` rises by 1/32 per unit. The first Newton
    step solves both equations at ``f = ff + 2`` units, with ``q1 f* = 1.125`` and ``q = 50`` MPa.
    At ``f = ff`` the surface is a point and the same stress has ``Phi = 1/64``."""
    from ticonstit.GTN_Uni import FAILURE_POROSITY_ABOVE_FF

    unit, stiffness = 2.0**-25, 1.0e5  # [-], 3 mu [MPa]
    f0, ff = 0.25 + 6.0 * unit, 0.25 + 8.0 * unit
    trial = (3.0 + np.sqrt(8.0)) / 8.0  # trial stress over the strength of 400 MPa
    # Matrix strain of the step from the work balance, and the nucleation rate for 4 units.
    matrix = 50.0 * (400.0 * trial - 50.0) / stiffness / ((1.0 - f0) * 400.0)
    rate = 4.0 * unit / matrix
    model = _model(
        "constant",
        f_N=rate * 0.1 * np.sqrt(2.0 * np.pi),
        shear=stiffness / 3.0,
        ti_type=ti_type,
        q1=2.0,
        fc=0.25,
        ff=ff,
        eps_N=0.0,
        tol_res=None,
        tol_inc=1.0e-7,
    )
    out = _Points(model).step(400.0 * trial / stiffness * _ISOCHORIC, f=f0)
    assert out["converged"][0] == 0.0
    assert out["failure"][0] == FAILURE_POROSITY_ABOVE_FF
    assert out["f"][0] <= ff


def test_a_step_past_the_failure_porosity_is_reported():
    """From f = 0.15 a uniaxial strain of 0.12 or more leaves no state with f <= ff: at f = ff
    the elastic strain left carries 390 MPa, and the yield surface has shrunk to a point."""
    strain = np.array([0.125, 0.15, 0.2])[:, None] * np.eye(6)[0]
    out = _Points(_model("power")).step(strain, f=0.15)
    np.testing.assert_array_equal(out["converged"], 0.0)
    assert (out["f"] <= _FF).all()
