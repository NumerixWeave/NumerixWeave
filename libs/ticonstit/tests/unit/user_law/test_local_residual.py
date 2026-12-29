"""Laws of kind ``local_residual/1``: :class:`LocalResidualLaw` against the hand-written J2
map, its tangent against differences, its statuses, and the native path against the reference.

The proof laws are the example packages ``chaboche_residual`` (Chaboche with two
backstresses, one unknown ``delta_p``) and ``j2_stress_residual`` (the same law with the
stress and the multiplier unknown, seven unknowns). Both must equal the shipped ``Chaboche``
law, which reduces the step to one scalar equation by hand, to 1e-10 in stress, state and
tangent.
"""

import numpy as np
import pytest
import taichi as ti
from _helpers import law_packages as lp

from ticonstit import _nw_engine, registry
from ticonstit.user_law import (
    STATUS_CONVERGED,
    STATUS_DOMAIN_ERROR,
    STATUS_NONFINITE,
    STATUS_RETRY,
    packages,
)
from ticonstit.user_law.driver import MaterialPoints
from ticonstit.user_law.packages import PackageLawSpec

ELASTIC = {"E": 200.0e9, "nu": 0.3}
PHYSICAL = {"rho": 7850.0}
G = 200.0e9 / 2.6
M = np.diag([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
PROOF_LAWS = {
    "one unknown": (lp.CHABOCHE_PROJECT, "ChabocheResidual"),
    "seven unknowns": (lp.J2_STRESS_PROJECT, "J2StressResidual"),
}


def _law(project, name) -> PackageLawSpec:
    return packages.source_package(project).law(name)


def _paths(steps=60):
    """Uniaxial, shear with a reversal, and a path with all six components whose direction
    turns; each ends with steps without increment (on the yield surface: elastic)."""
    uniaxial = np.zeros((steps, 6))
    uniaxial[:30] = [2.0e-4, -6.0e-5, -6.0e-5, 0.0, 0.0, 0.0]
    shear = np.zeros((steps, 6))
    shear[:15, 3] = 2.0e-4
    shear[15:30, 3] = -2.0e-4
    rng = np.random.default_rng(1)
    turning = rng.normal(size=(steps, 6))
    for k in range(1, steps):
        turning[k] = 0.7 * turning[k - 1] + 0.7 * turning[k]
    turning *= 1.5e-4
    return np.stack([uniaxial, shear, turning], axis=1)  # (steps, path, 6)


def _relative(a, b, scale):
    return float(np.abs(np.asarray(a) - np.asarray(b)).max() / scale)


def _fd_tangent(points, d_eps, h):
    """Central differences of the trial stress in each strain component, at the committed
    state, with Richardson extrapolation from ``h`` and ``h / 2``."""
    slopes = []
    for step in (h, 0.5 * h):
        columns = []
        for b in range(6):
            e = np.zeros(6)
            e[b] = step
            plus = points.evaluate(d_eps + e).sigma
            minus = points.evaluate(d_eps - e).sigma
            columns.append((plus - minus) / (2.0 * step))
        slopes.append(np.stack(columns, axis=2))
    return (4.0 * slopes[1] - slopes[0]) / 3.0


@pytest.mark.parametrize("which", PROOF_LAWS, ids=list(PROOF_LAWS))
def test_a_residual_law_equals_the_hand_written_map(which):
    spec = _law(*PROOF_LAWS[which])
    resolved = spec.resolve(ELASTIC, PHYSICAL, lp.CHABOCHE_PARAMS)
    assert resolved.layout.size == 13 and resolved.capabilities.tangent_symmetry == "general"
    chaboche = registry.get_law("Chaboche")
    reference = chaboche.resolve(ELASTIC, PHYSICAL, lp.CHABOCHE_CARD_PARAMS)
    law, hand = MaterialPoints([resolved] * 3, spec), MaterialPoints([reference] * 3, chaboche)
    paths = _paths()
    errors = np.zeros(3)
    plastic = 0
    for d_eps in paths:
        a, b = law.step(d_eps, tangent=True), hand.step(d_eps, tangent=True)
        assert a.accepted and b.accepted
        scale = max(np.abs(b.sigma).max(), 1.0)
        errors = np.maximum(errors, [_relative(a.sigma, b.sigma, scale),
                                     _relative(a.state, b.state, scale),
                                     _relative(a.tangent, b.tangent, G)])  # fmt: skip
        plastic += int((b.delta_p > 0.0).sum())
    print(f"{which}: stress {errors[0]:.2e} state {errors[1]:.2e} tangent {errors[2]:.2e}")
    assert plastic > 60
    assert (errors <= 1e-10).all(), errors

    # One more step from the reached state, along the current flow direction turned by a
    # fixed increment: the tangent against differences of the whole update, and not
    # symmetric in the energy product.
    sigma, state = law.committed_stress, law.committed_state
    eta = sigma - sigma[:, :3].mean(axis=1, keepdims=True) * [1, 1, 1, 0, 0, 0]
    eta -= state[:, 1:7] + state[:, 7:13]
    flow = eta / np.sqrt(np.einsum("pi,ij,pj->p", eta, M, eta))[:, None]
    d_eps = 3.0e-4 * flow + 1.0e-4 * np.array([1.0, -0.5, 0.2, 0.6, -0.4, 0.3])
    result = law.evaluate(d_eps, tangent=True)
    assert (result.delta_p > 0.0).all()
    slope = _fd_tangent(law, d_eps, 1.0e-7)
    assert _relative(result.tangent, slope, G) <= 1e-6
    MC = M @ result.tangent[2]
    assert np.abs(MC - MC.T).max() > 1e-3 * G


# Statuses, with one small device class whose behaviour the last parameter selects:
# 0 a plain equation, 1 a guess outside the bounds, 2 a zero Jacobian, 3 a nonfinite
# residual, 4 finish reports a domain error, 5 an equation without a root.
@ti.data_oriented
class _Modes:
    @ti.func
    def trial(self, sn, de, dt, s, el, row):
        return sn + de * row[0], 1

    @ti.func
    def guess(self, sn, de, dt, s, el, row):
        x = ti.Vector([ti.f64(0.5)])
        if row[1] == ti.f64(1.0):
            x[0] = ti.f64(2.0)
        return x

    @ti.func
    def bounds(self, sn, de, dt, s, el, row):
        return ti.Vector([ti.f64(0.0)]), ti.Vector([ti.f64(1.0)])

    @ti.func
    def residual(self, x, sn, de, dt, s, el, row):
        r = ti.Vector([x[0] - ti.f64(0.25)])
        if row[1] == ti.f64(3.0):
            r[0] = r[0] / ti.f64(0.0)
        if row[1] == ti.f64(5.0):
            r[0] = x[0] * x[0] + ti.f64(1.0)
        return r

    @ti.func
    def jacobian(self, x, sn, de, dt, s, el, row):
        J = ti.Matrix([[ti.f64(1.0)]])
        if row[1] == ti.f64(2.0):
            J[0, 0] = ti.f64(0.0)
        if row[1] == ti.f64(5.0):
            J[0, 0] = ti.f64(2.0) * x[0]
        return J

    @ti.func
    def finish(self, x, sn, de, dt, s, el, row):
        status = 0
        if row[1] == ti.f64(4.0):
            status = 2
        return sn + x[0] * row[0] * de, s + x[0], x[0], de * x[0], status

    @ti.func
    def tangent_parts(self, x, sn, de, dt, s, el, row):
        return (
            ti.Matrix.zero(ti.f64, 1, 6),
            ti.Matrix.zero(ti.f64, 6, 1),
            ti.Matrix.zero(ti.f64, 6, 6),
        )


@pytest.fixture(params=[_nw_engine.REFERENCE, _nw_engine.NATIVE])
def solve_path(request):
    """Runs the test with the local solve of this module and with the engine's."""
    from ticonstit.user_law import local_residual

    if request.param == _nw_engine.NATIVE and not local_residual._fused_native():
        pytest.skip("this Taichi has no ti.nw.solvers.local_newton_tangent")
    previous = _nw_engine.set_path_override(request.param)
    yield request.param
    _nw_engine.set_path_override(previous)


def test_every_failure_has_its_status_and_returns_the_input(solve_path):
    from ticonstit.user_law.device import LawInput
    from ticonstit.user_law.local_residual import LocalResidualLaw

    law = LocalResidualLaw(_Modes(), n_unknowns=1, state_size=1, law_row_size=2)
    n_modes = 6
    out = ti.field(ti.f64, shape=(2, n_modes, 9))

    @ti.kernel
    def run():
        for t, mode in ti.ndrange(2, n_modes):
            sn = ti.Vector([ti.f64(1.0), ti.f64(2.0), ti.f64(3.0), ti.f64(4.0), ti.f64(5.0),
                            ti.f64(6.0)])  # fmt: skip
            inp = LawInput(sigma_n=sn, d_eps=sn * ti.f64(0.01), dt=ti.f64(1.0))
            state = ti.Vector([ti.f64(7.0)])
            el = ti.Vector([ti.f64(3.0), ti.f64(2.0)])
            row = ti.Vector([ti.f64(10.0), ti.cast(mode, ti.f64)])
            if t == 0:
                r, s = law.update(inp, state, el, row)
                out[t, mode, 0] = ti.cast(r.status, ti.f64)
                out[t, mode, 1] = s[0]
                out[t, mode, 2] = r.sigma[0]
                out[t, mode, 3] = r.delta_p
            else:
                r, s, C = law.update_with_tangent(inp, state, el, row)
                out[t, mode, 0] = ti.cast(r.status, ti.f64)
                out[t, mode, 1] = s[0]
                out[t, mode, 2] = r.sigma[0]
                out[t, mode, 3] = r.delta_p
                out[t, mode, 4] = C[0, 0]
                out[t, mode, 5] = C[3, 3]

    run()
    values = out.to_numpy()
    expected = [STATUS_CONVERGED, STATUS_RETRY, STATUS_RETRY, STATUS_NONFINITE,
                STATUS_DOMAIN_ERROR, STATUS_RETRY]  # fmt: skip
    for t in range(2):
        assert values[t, :, 0].tolist() == expected
        # the converged step: x = 0.25
        assert values[t, 0, 1] == 7.25 and values[t, 0, 3] == 0.25
        assert values[t, 0, 2] == pytest.approx(1.0 + 0.25 * 10.0 * 0.01)
        # every failure: input stress and state, no plastic increment
        assert (values[t, 1:, 1] == 7.0).all() and (values[t, 1:, 2] == 1.0).all()
        assert (values[t, 1:, 3] == 0.0).all()
    # the tangent of a failure is the elastic one: K + 4G/3 on the normal diagonal, 2G shear
    assert values[1, 1:, 4] == pytest.approx(3.0 + 4.0 * 2.0 / 3.0)
    assert (values[1, 1:, 5] == 4.0).all()


@pytest.mark.parametrize(
    ("version", "n_unknowns", "expected"),
    [
        (80, 1, _nw_engine.REFERENCE),
        (80, 2, _nw_engine.NATIVE),
        (80, 9, _nw_engine.NATIVE),
        (79, 7, _nw_engine.REFERENCE),
        (None, 7, _nw_engine.REFERENCE),
    ],
)
def test_the_engine_solves_two_or_more_unknowns_by_default(
    monkeypatch, version, n_unknowns, expected
):
    from types import SimpleNamespace

    from ticonstit.user_law import local_residual

    solvers = SimpleNamespace(local_newton_tangent=None)
    nw = SimpleNamespace(
        CAPABILITIES_VERSION=version, supports=lambda operation, **query: True, solvers=solvers
    )
    monkeypatch.setattr(ti, "nw", nw, raising=False)
    monkeypatch.setattr(_nw_engine, "engine", lambda: nw if version else None)
    assert _nw_engine.path_override() is None
    assert local_residual.solver_path(n_unknowns) == expected


def test_a_failed_point_commits_nothing():
    spec = _law(*PROOF_LAWS["one unknown"])
    resolved = spec.resolve(ELASTIC, PHYSICAL, lp.CHABOCHE_PARAMS)
    points = MaterialPoints([resolved] * 2, spec)
    points.step(np.array([2.0e-3, -6.0e-4, -6.0e-4, 0.0, 0.0, 0.0]))
    sigma, state = points.committed_stress, points.committed_state
    assert state[:, 0].min() > 0.0
    d_eps = np.zeros((2, 6))
    d_eps[1, 0] = np.nan
    result = points.step(d_eps)
    assert not result.accepted and result.status.tolist() == [STATUS_CONVERGED, STATUS_NONFINITE]
    assert (points.committed_stress == sigma).all() and (points.committed_state == state).all()


def test_the_package_route_resolves_a_residual_law(tmp_path, monkeypatch):
    lp.install_wheel(tmp_path, lp.CHABOCHE_PROJECT)
    lp.use_site(monkeypatch, tmp_path)
    law = registry.get_law("ChabocheResidual")
    assert isinstance(law, PackageLawSpec) and law.kind == "local_residual/1"
    resolved = law.resolve(ELASTIC, PHYSICAL, lp.CHABOCHE_PARAMS)
    assert [v.name for v in resolved.layout.variables] == ["p", "X1", "X2"]
    assert [v.frame for v in resolved.layout.variables] == ["invariant", "spatial", "spatial"]
    caps = resolved.capabilities
    assert caps.tangent == "consistent" and not caps.rate_dependent
    assert not caps.stiffer_than_elastic
    assert resolved.provenance.kind == "local_residual/1"
    with pytest.raises(Exception, match="backstress"):
        law.resolve(ELASTIC, PHYSICAL, {**lp.CHABOCHE_PARAMS, "backstress": []})


@pytest.mark.skipif(
    not (_nw_engine.supports("solvers.local_newton") and _nw_engine.supports(
        "solvers.condense_tangent")),
    reason="this Taichi has no ti.nw.solvers.local_newton",
)  # fmt: skip
@pytest.mark.parametrize("which", PROOF_LAWS, ids=list(PROOF_LAWS))
def test_the_native_path_equals_the_reference(which):
    spec = _law(*PROOF_LAWS[which])
    resolved = spec.resolve(ELASTIC, PHYSICAL, lp.CHABOCHE_PARAMS)
    results = {}
    for path in (_nw_engine.REFERENCE, _nw_engine.NATIVE):
        previous = _nw_engine.set_path_override(path)
        try:
            points = MaterialPoints([resolved] * 3, spec)
            history = [points.step(d_eps, tangent=True) for d_eps in _paths()]
        finally:
            _nw_engine.set_path_override(previous)
        assert all(r.accepted for r in history)
        results[path] = history
    for a, b in zip(results[_nw_engine.REFERENCE], results[_nw_engine.NATIVE], strict=True):
        scale = max(np.abs(a.sigma).max(), 1.0)
        assert _relative(a.sigma, b.sigma, scale) <= 1e-12
        assert _relative(a.state, b.state, scale) <= 1e-12
        assert _relative(a.tangent, b.tangent, G) <= 1e-12


def test_a_device_class_without_tangent_parts_is_refused():
    from ticonstit.user_law.local_residual import LocalResidualLaw

    class NoTangentParts(_Modes):
        tangent_parts = None

    with pytest.raises(ValueError, match="no method tangent_parts"):
        LocalResidualLaw(NoTangentParts(), n_unknowns=1, state_size=1, law_row_size=2)
