"""Which states the implicit GTN return accepts, and what a coalesced point does.

Every returned state is checked in NumPy against the equations of the return: the yield
surface, the flow rule, the elastic relations and the matrix work balance. Stresses in MPa.

* A return that reports convergence lies on the yield surface, in f64 and in f32, and its
  stress, porosity and matrix strain belong to the increments it returns.
* It follows the flow rule, and it does not depend on the unit of stress.
* A pressure whose hyperbolic cosine overflows does not make a yielding point elastic.
* With ``coalesced_response="limit_surface"`` a coalesced point flows on the yield surface of
  the limit porosity, whether it starts there or crosses the limit within the step.
"""

import gc

import numpy as np
import pytest
import taichi as ti
from _helpers.gtn_uni_material_point import LinearHardening, RateLinearHardening, StressModelStub

_E, _NU = 200.0e3, 0.3  # [MPa], [-]
_BULK = _E / 3.0 / (1.0 - 2.0 * _NU)
_MU = _E / 2.0 / (1.0 + _NU)
_SIG_Y0, _HARD = 350.0, 1000.0  # [MPa]
_Q1, _Q2, _FC, _FF = 1.5, 1.0, 0.12, 0.25
_XK = (1.0 / _Q1 - _FC) / (_FF - _FC)
_F_LIMIT = _FC + (0.9 / _Q1 - _FC) / _XK  # f* = 0.9/q1
_RATE_M, _RATE_0 = 0.05, 1.0  # exponent, reference rate [1/s]
_N = 256
_COLUMNS = ("dEp", "dEq", "p", "q", "f", "peeq", "edot", "converged")
_NP = {ti.f64: np.float64, ti.f32: np.float32}


@pytest.fixture(scope="module", autouse=True)
def init_taichi():
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    yield
    gc.collect()
    ti.reset()


def _model(ti_type=ti.f64, rate=False, pf_model=None, scale=1.0, law=None, **options):
    """The model in a unit of stress of ``1/scale`` MPa; ``law`` replaces the linear hardening."""
    from ticonstit.GTN_Uni import constitutive_model
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic

    elastic = ElasticIsotropic({"E": _E * scale, "nu": _NU, "rho": 7.85e-9}, ti_type=ti_type)
    sig_y0, hard = _SIG_Y0 * scale, _HARD * scale
    if rate:
        law = RateLinearHardening(sig_y0, hard, m=_RATE_M, edot0=_RATE_0, ti_type=ti_type)
    elif law is None:
        law = LinearHardening(sig_y0, hard, ti_type=ti_type)
    card = {"q1": _Q1, "q2": _Q2, "fc": _FC, "ff": _FF, "f_N": 0.0, "s_N": 0.1, "eps_N": 0.3}
    options = {"GTN_Update_Flag": "Implicit", **options}
    return constitutive_model(
        StressModelStub(elastic, law, pf_model),
        do_rate=int(rate),
        ti_type=ti_type,
        **card,
        **options,
    )


@ti.data_oriented
class _Points:
    """The implicit update of up to ``_N`` points; ``tol`` overrides the model's tolerances."""

    def __init__(self, model, ti_type=ti.f64, tol=None):
        self.model = model
        self.dtype = _NP[ti_type]
        self.own_tol = tol is not None
        self.tol_res, self.tol_inc = tol if self.own_tol else (0.0, 0.0)
        self.rate = ti.Vector.field(6, ti_type, shape=_N)
        self.stress0 = ti.Vector.field(6, ti_type, shape=_N)
        self.state0 = ti.field(ti_type, shape=(_N, 2))  # f, peeq
        self.stress = ti.Vector.field(6, ti_type, shape=_N)
        self.result = ti.field(ti_type, shape=(_N, len(_COLUMNS)))

    @ti.kernel
    def _run(self):
        for i in range(_N):
            inp = self.model._make_input(
                self.rate[i], self.stress0[i], self.state0[i, 1], self.state0[i, 0], 300.0, 1.0
            )
            if ti.static(self.own_tol):
                inp.tol_res = self.tol_res
                inp.tol_inc = self.tol_inc
            out = self.model.Stress_Update(inp)
            self.stress[i] = out.stress
            self.result[i, 0] = out.dEp
            self.result[i, 1] = out.dEq
            self.result[i, 2] = out.p
            self.result[i, 3] = out.VM
            self.result[i, 4] = out.f
            self.result[i, 5] = out.peeq
            self.result[i, 6] = out.edot
            self.result[i, 7] = out.converged

    def __call__(self, strain, f0, peeq0=0.0, stress0=None):
        """Results by column name for the strain increments ``strain`` (dt = 1), as f64."""
        strain = np.atleast_2d(np.asarray(strain, dtype=float))
        count = len(strain)
        rows = {name: np.zeros((_N, 6)) for name in ("rate", "stress0")}
        rows["state0"] = np.zeros((_N, 2))
        rows["rate"][:count] = strain
        if stress0 is not None:
            rows["stress0"][:count] = stress0
        rows["state0"][:, 0] = 1.0e-3
        rows["state0"][:count, 0] = f0
        rows["state0"][:count, 1] = peeq0
        for name, value in rows.items():
            getattr(self, name).from_numpy(value.astype(self.dtype))
        self._run()
        table = self.result.to_numpy().astype(float)[:count]
        out = dict(zip(_COLUMNS, table.T, strict=True))
        out["stress"] = self.stress.to_numpy().astype(float)[:count]
        return out


def _linear_flow_stress(peeq):
    return _SIG_Y0 + _HARD * peeq


def _fstar(f):
    return np.where(f <= _FC, f, _FC + _XK * (f - _FC))


def _relative_phi(out, sb):
    """``Phi`` at the returned state over the sum of the sizes of its terms."""
    big_f = _Q1 * _fstar(out["f"])
    # An accepted state has an argument of order one; the bound keeps the others finite.
    cosh = np.cosh(np.clip(1.5 * _Q2 * out["p"] / sb, -300.0, 300.0))
    q_term = (out["q"] / sb) ** 2
    phi = q_term + 2.0 * big_f * cosh - 1.0 - big_f**2
    return np.abs(phi) / (q_term + 2.0 * big_f * cosh + 1.0 + big_f**2)


def _invariants(strain):
    """Mean stress and von Mises stress of an elastic strain increment from zero stress."""
    volumetric = strain[:, :3].sum(axis=1)
    deviator = strain.copy()
    deviator[:, :3] -= volumetric[:, None] / 3.0
    norm = (deviator[:, :3] ** 2).sum(axis=1) + 2.0 * (deviator[:, 3:] ** 2).sum(axis=1)
    return _BULK * volumetric, 2.0 * _MU * np.sqrt(1.5 * norm)


def _random_strain(size, seed=1):
    strain = np.random.default_rng(seed).normal(size=(_N, 6))
    return strain * size / np.linalg.norm(strain, axis=1)[:, None]


# ---------------------------------------------------------------------------------------------
# Accepted states
# ---------------------------------------------------------------------------------------------
# Bound of the relative yield residual of an accepted state: the acceptance limit of the return
# with a factor of two for the round-off of this check.
_PHI_BOUND = {ti.f64: 2.0e-4, ti.f32: 2.0e-3}


@pytest.mark.parametrize("ti_type", [ti.f64, ti.f32], ids=["f64", "f32"])
def test_an_accepted_return_lies_on_the_yield_surface(ti_type):
    """Large increments make Newton stall or fall on another root; those are reported failed.

    The first point of each batch is stretched by 0.04 along one axis with the others held; its
    solution comes from a bisection. Of the others all are accepted at a strain of 0.003 and more
    than 90 % at 0.01 (a few of the small ones may fail in f32).
    """
    least_share = {0.003: 1.0 if ti_type == ti.f64 else 0.95, 0.01: 0.9}
    stretched = _uniaxial_strain_solution(0.04, _linear_flow_stress, 1.0e-3)
    points = _Points(_model(ti_type), ti_type)
    for size in (0.003, 0.01, 0.04, 0.1):
        strain = _random_strain(size)
        strain[0] = [0.0, 0.0, 0.04, 0.0, 0.0, 0.0]
        out = points(strain, f0=1.0e-3)
        accepted = out["converged"] == 1.0
        flows = accepted & (np.abs(out["dEq"]) + np.abs(out["dEp"]) > 0.0)
        residual = _relative_phi(out, _linear_flow_stress(out["peeq"]))[flows].max(initial=0.0)
        print(f"strain {size}: accepted {accepted.mean():.2f}, Phi {residual:.1e}")
        assert residual <= _PHI_BOUND[ti_type]
        assert accepted[1:].mean() >= least_share.get(size, 0.0)
        assert (out["peeq"][accepted] >= -2.0e-7).all()
        assert (out["dEq"][accepted] >= -2.0e-7).all()
        if accepted[0] and ti_type == ti.f64:
            np.testing.assert_allclose(
                [out["p"][0], out["q"][0], out["f"][0]], stretched, rtol=1e-2
            )
        if size == 0.003:
            assert flows.sum() > _N // 2


def _uniaxial_strain_solution(strain, flow_stress, f0):
    """``(p, q, f)`` after a uniaxial strain step from rest, by bisection on ``p``.

    At a given ``p`` the elastic relation gives ``dEp``, the void growth ``f`` and the yield
    surface ``q``; the flow rule is then positive at ``p = 0`` and negative at the trial value.
    The matrix strain at the end of the step follows from the plastic work by substitution: the
    flow stress changes it by a small share per pass.
    """
    p_tr, q_tr = _BULK * strain, 2.0 * _MU * strain

    def state(p):
        dep = (p_tr - p) / _BULK
        f = f0 + (1.0 - f0) * dep
        big_f, sb = _Q1 * _fstar(f), flow_stress(0.0)
        for _ in range(60):
            x = 1.5 * _Q2 * p / sb
            q = sb * np.sqrt(max(1.0 + big_f**2 - 2.0 * big_f * np.cosh(x), 0.0))
            work = p * dep + q * (q_tr - q) / (3.0 * _MU)
            sb = flow_stress(work / ((1.0 - f0) * sb))
        flow = dep * 2.0 * q / sb**2
        flow -= (q_tr - q) / (3.0 * _MU) * 3.0 * big_f * _Q2 / sb * np.sinh(x)
        return flow, q, f

    low, high = 0.0, p_tr
    assert state(low)[0] > 0.0 > state(high)[0]
    for _ in range(100):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if state(middle)[0] > 0.0 else (low, middle)
    return low, *state(low)[1:]


@pytest.mark.parametrize(("ti_type", "rtol"), [(ti.f64, 1e-3), (ti.f32, 5e-3)], ids=["f64", "f32"])
def test_a_large_uniaxial_strain_step_converges_to_the_solution(ti_type, rtol):
    """A steel with power-law hardening, stretched by up to 0.01 in one step."""
    from ticonstit.Stress_models.PlasticityModels import PowerLawModel

    card = {"sigma0": 350.0, "eps0": (350.0 / 900.0) ** (1.0 / 0.15), "n": 0.15}
    card.update(edot0=1.0, m=0.0, k=0.0, T_melt=1800.0)
    model = _model(ti_type, law=PowerLawModel(card, ti_type=ti_type))
    sizes = np.array([0.003, 0.005, 0.01])
    out = _Points(model, ti_type)(sizes[:, None] * np.eye(6)[2], f0=1.0e-3)
    np.testing.assert_array_equal(out["converged"], 1.0)

    def flow_stress(peeq):
        return card["sigma0"] * (1.0 + peeq / card["eps0"]) ** card["n"]

    expected = np.array([_uniaxial_strain_solution(size, flow_stress, 1.0e-3) for size in sizes])
    np.testing.assert_allclose(np.stack([out["p"], out["q"], out["f"]], 1), expected, rtol=rtol)


@pytest.mark.parametrize(
    ("ti_type", "scale", "sizes", "rtol"),
    [
        # A power of two scales every stress without rounding, so also the difficult large
        # increments, where Newton is sensitive to it, must take the same iterates.
        (ti.f64, 2.0**20, (0.003, 0.01, 0.04, 0.1), 1e-9),
        (ti.f32, 2.0**20, (0.003, 0.01, 0.04, 0.1), 1e-4),
        (ti.f64, 1.0e6, (0.001, 0.003), 1e-6),
    ],
    ids=["f64_power_of_two", "f32_power_of_two", "f64_Pa"],
)
def test_the_return_does_not_depend_on_the_unit_of_stress(ti_type, scale, sizes, rtol):
    megapascal = _Points(_model(ti_type), ti_type)
    other = _Points(_model(ti_type, scale=scale), ti_type)
    for size in sizes:
        strain = _random_strain(size)
        a, b = megapascal(strain, f0=1.0e-3), other(strain, f0=1.0e-3)
        np.testing.assert_array_equal(a["converged"], b["converged"], err_msg=f"strain {size}")
        accepted = a["converged"] == 1.0
        assert accepted.any()
        for name, unit in (("p", scale), ("q", scale), ("f", 1.0), ("dEq", 1.0)):
            np.testing.assert_allclose(
                b[name][accepted] / unit,
                a[name][accepted],
                rtol=rtol,
                atol=rtol * (1e-3 * _SIG_Y0 if unit == scale else 1e-6),
                err_msg=f"{name}, strain {size}",
            )


@pytest.mark.parametrize("scale", [1.0, 1.0e6], ids=["MPa", "Pa"])
def test_an_accepted_return_follows_the_flow_rule(scale):
    """A tiny plastic step under a large pressure, where one Newton step closes Phi.

    The porosity falls by about a quarter in the step, and the volumetric share of the flow with
    it. The first Newton step takes the direction at the start, so its volumetric part is about a
    quarter too large, while Phi is already below 1e-6.
    """
    f0, argument, sb = 1.0e-9, 13.25, _SIG_Y0 * scale
    p = -argument / (1.5 * _Q2) * sb
    q = sb * np.sqrt(1.0 + 1.0e-3 - 2.0 * _Q1 * f0 * np.cosh(argument))  # Phi = 1e-3
    stress0 = [p, p, p, q / np.sqrt(3.0), 0.0, 0.0]
    out = _Points(_model(scale=scale))(np.zeros(6), f0=f0, stress0=stress0)
    assert out["converged"][0] == 1.0
    assert 0.0 < out["f"][0] < f0 and out["dEq"][0] > 0.0
    sb = _linear_flow_stress(out["peeq"]) * scale
    flow_q = out["dEp"] * 2.0 * out["q"] / sb
    flow_p = out["dEq"] * 3.0 * _Q1 * _Q2 * out["f"] * np.sinh(1.5 * _Q2 * out["p"] / sb)
    np.testing.assert_allclose(flow_q, flow_p, rtol=1e-3)


@pytest.mark.parametrize("ti_type", [ti.f64, ti.f32], ids=["f64", "f32"])
def test_a_yielding_point_under_a_huge_pressure_is_not_elastic(ti_type):
    """At 70 flow stresses the cosh of the yield function overflows f32. With q at twice the
    flow stress the point yields all the same; without voids it is the J2 return,
    ``q = q_tr - 3 mu x = sigma_y0 + H x``."""
    points = _Points(_model(ti_type), ti_type)
    p, tau = -70.0 * _SIG_Y0, 2.0 * _SIG_Y0 / np.sqrt(3.0)
    stress0 = np.tile([p, p, p, tau, 0.0, 0.0], (2, 1))
    out = points(np.zeros((2, 6)), f0=np.array([0.0, 1.0e-3]), stress0=stress0)
    assert out["converged"][0] == 1.0 and out["dEq"][0] > 0.0
    j2 = _linear_flow_stress(_SIG_Y0 / (3.0 * _MU + _HARD))  # q_tr - sigma_y0 = sigma_y0
    np.testing.assert_allclose([out["p"][0], out["q"][0]], [p, j2], rtol=1e-3)
    # With voids the step may be too hard and fail, but it is never accepted outside the surface.
    assert out["converged"][1] == 0.0 or out["q"][1] <= 1.01 * _linear_flow_stress(out["peeq"][1])


def test_single_precision_accepts_what_double_precision_accepts():
    """The residual test leaves room for the round-off of f32: no return fails at its floor."""
    strain = _random_strain(0.003)
    double = _Points(_model())(strain, f0=0.01)["converged"] == 1.0
    single = _Points(_model(ti.f32), ti.f32)(strain, f0=0.01)["converged"] == 1.0
    assert double.sum() > _N // 2
    assert single[double].mean() > 0.95


def test_the_returned_state_belongs_to_the_returned_increments():
    """After a stop on a small increment, too. A coarse ``tol_inc`` makes the last increment
    large enough to see: a state of the iterate before it is off by up to ``K tol_inc``."""
    tol_inc = 1.0e-5
    strain = _random_strain(0.003)
    out = _Points(_model(), tol=(1.0e-15, tol_inc))(strain, f0=0.01)
    accepted = (out["converged"] == 1.0) & (out["dEq"] > 0.0) & (out["f"] > 0.0)
    assert accepted.sum() > _N // 2
    out = {name: value[accepted] for name, value in out.items()}
    p_tr, q_tr = (value[accepted] for value in _invariants(strain))
    np.testing.assert_allclose(out["p"], p_tr - _BULK * out["dEp"], rtol=0, atol=1e-9 * _SIG_Y0)
    np.testing.assert_allclose(out["q"], q_tr - 3 * _MU * out["dEq"], rtol=0, atol=1e-9 * _SIG_Y0)
    np.testing.assert_allclose(out["f"], 0.01 + 0.99 * out["dEp"], rtol=1e-12)
    work = out["p"] * out["dEp"] + out["q"] * out["dEq"]
    matrix_work = 0.99 * out["peeq"] * _linear_flow_stress(out["peeq"])
    np.testing.assert_allclose(matrix_work, work, rtol=1e-9, atol=1e-12)


# ---------------------------------------------------------------------------------------------
# Coalesced points
# ---------------------------------------------------------------------------------------------
# Uniaxial strain, uniaxial stress (elastic ratio) and shear with some tension.
_PATHS = np.array(
    [
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, -0.3, -0.3, 0.0, 0.0, 0.0],
        [0.1, 0.0, 0.0, 1.0, 0.0, 0.0],
    ]
)


def _flow_stress(out, rate):
    base = _linear_flow_stress(out["peeq"])
    return base * (1.0 + out["edot"] / _RATE_0) ** _RATE_M if rate else base


@pytest.mark.parametrize("rate", [False, True], ids=["rate_independent", "rate_dependent"])
@pytest.mark.parametrize("f0", [_F_LIMIT, 0.24, _FF])
def test_a_coalesced_point_flows_on_the_limit_surface(rate, f0):
    """The return is the closest-point solution on the surface of the limit porosity, for
    increments of any size and both signs, and it raises no failure."""
    model = _model(rate=rate, coalesced_response="limit_surface")
    points = _Points(model)
    model.reset_failed_flag()
    peeq0 = 0.5
    sizes = np.array([2.0e-3, 2.0e-2, 0.5])
    strain = np.concatenate([sign * size * _PATHS for size in sizes for sign in (1.0, -1.0)])
    out = points(strain, f0=f0, peeq0=peeq0)
    p_tr, q_tr = _invariants(strain)
    sb = _flow_stress(out, rate)

    np.testing.assert_array_equal(out["converged"], 1.0)
    assert model.simulation_failed_flag[None] == 0
    np.testing.assert_allclose(out["f"], f0, rtol=1e-15)
    assert (out["peeq"] > peeq0).all()
    # The small rest strength of the surface: q <= (1 - 0.9) sb, and |p| where q = 0.
    p_max = np.arccosh((1.0 + 0.9**2) / (2.0 * 0.9)) * 2.0 / (3.0 * _Q2)
    assert (out["q"] <= 0.1 * sb * (1.0 + 1e-4)).all()
    assert (np.abs(out["p"]) <= p_max * sb * (1.0 + 1e-4)).all()
    # Surface, elastic relations and flow rule.
    assert _relative_phi({**out, "f": np.full_like(sb, _F_LIMIT)}, sb).max() < 1e-4
    assert (np.abs(out["p"] - p_tr + _BULK * out["dEp"]) <= 1e-9 * np.abs(p_tr)).all()
    assert (np.abs(out["q"] - q_tr + 3 * _MU * out["dEq"]) <= 1e-9 * q_tr).all()
    flow_q = out["dEp"] * 2.0 * out["q"] / sb**2
    flow_p = out["dEq"] * 3.0 * 0.9 * _Q2 / sb * np.sinh(1.5 * _Q2 * out["p"] / sb)
    np.testing.assert_allclose(flow_q, flow_p, rtol=1e-3)


def test_crossing_the_limit_joins_the_surface_of_a_coalesced_point():
    """The stress of a point that crosses the limit within the step is that of a point that
    starts at it, with no jump between. The start porosity still enters the matrix work through
    ``1 - f0``: a share of 1e-3 of a hardening of about 0.1 MPa moves the stress by some 1e-7."""
    model = _model(coalesced_response="limit_surface")
    points = _Points(model, tol=(1.0e-13, 1.0e-16))
    model.reset_failed_flag()
    below = np.array([1.0e-4, 1.0e-6, 1.0e-9, 0.0, -1.0e-3])
    strain = np.tile(1.0e-3 * _PATHS[0], (len(below), 1))
    out = points(strain, f0=_F_LIMIT - below, peeq0=0.5)
    np.testing.assert_array_equal(out["converged"], 1.0)
    assert model.simulation_failed_flag[None] == 0
    assert (out["dEp"] > 5.0 * below[0]).all()  # the void growth of the step passes the limit
    np.testing.assert_allclose(
        out["stress"], np.broadcast_to(out["stress"][3], out["stress"].shape), rtol=1e-6
    )
    np.testing.assert_allclose(out["f"], np.maximum(_F_LIMIT, _F_LIMIT - below), rtol=1e-12)


def test_the_stress_stays_bounded_along_a_path_through_coalescence():
    model = _model(coalesced_response="limit_surface")
    points = _Points(model)
    model.reset_failed_flag()
    stress, f, peeq = np.zeros((1, 6)), 0.2, 0.5
    history = []
    for _ in range(60):
        out = points(1.0e-3 * _PATHS[0], f0=f, peeq0=peeq, stress0=stress)
        assert out["converged"][0] == 1.0
        sb = _linear_flow_stress(out["peeq"][0])
        history.append((f, out["f"][0], out["q"][0], out["p"][0], sb))
        stress, f, peeq = out["stress"], out["f"][0], out["peeq"][0]
    start, end, q, p, sb = np.array(history).T
    assert (np.diff(end) >= 0.0).all()
    np.testing.assert_allclose(end[-1], _F_LIMIT, rtol=1e-12)  # held once it is reached
    coalesced = start >= _F_LIMIT * (1.0 - 1e-12)
    assert 1 < coalesced.sum() < len(coalesced)
    assert (q[coalesced] <= 0.1 * sb[coalesced] * (1.0 + 1e-4)).all()
    assert (p[coalesced] <= 0.08 * sb[coalesced]).all()
    assert model.simulation_failed_flag[None] == 0


class _Degradation:
    """The part of a phase-field model the constructor reads."""

    drive_mode = "dev"


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"coalesced_response": "melted"}, "Unknown coalesced_response"),
        (
            {"coalesced_response": "limit_surface", "GTN_Update_Flag": "Rate_Tangent"},
            "not the implicit return map",
        ),
        ({"coalesced_response": "limit_surface", "pf_model": [_Degradation()]}, "phase-field"),
    ],
    ids=["unknown", "explicit_update", "phase_field"],
)
def test_a_coalesced_response_that_does_not_apply_is_refused(options, match):
    with pytest.raises(ValueError, match=match):
        _model(**options)
