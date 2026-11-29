"""Bounded KKS partition Newton (``KKSCouplingPhysics.Newton``), issue #977.

The undamped Newton stepped c_liquid past 1 on a large jump in c, and ``log(1 - c_l)``
turned the partition into NaN although a root inside (0, 1) existed. Steps that would
leave ``[b, 1 - b]`` are now halved, and an unconverged call increments the
``newton_nonconverged`` counter.
"""

import gc
import math
import os

import numpy as np
import pytest

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

# Nondimensional binary-dilute 3-phase physics of the tipf KKS fixtures
# (gas_constant 8.31446, molar_volume 1e-5, energy_factor 1e9, length_factor 1e-9).
_R = 8.31446 / (1.0e9 * 1.0e-27)
_VM = 1.0e-5 / 1.0e-27
_T = 900.0
_TM = 1000.0
_SLOPES = (-1.0e4, -1.0e4, -105.0)

# Cell (0, 3) of the 20x-dt_c KKS run in issue #977: the undamped first step took
# c_l from 0.955 to 1.023.
_REPLAY_C = 0.2778084303509837
_REPLAY_PHIS = (0.37431662023790396, 0.37431662023792556, 0.2513667595241704)
_REPLAY_SEED = (0.01066211791928133, 0.01066211791928133, 0.9552342512035689)


def _make_coupling(max_iter: int, tol: float):
    import taichi as ti

    from ticonstit.Microstructure.multiphase.kks_coupling import KKSCouplingPhysics

    ones_off_diag = [[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]]

    @ti.func
    def dummy_gradient(field, I, i):
        return ti.Vector([0.0, 0.0])

    @ti.func
    def dummy_divergence(field, I, i):
        return 0.0

    return KKSCouplingPhysics(
        Driving_force_function=None,
        gradient=dummy_gradient,
        divergence=dummy_divergence,
        nphases=3,
        n_species=1,
        k_ij=ti.Matrix(ones_off_diag),
        omega_ij=ti.Matrix(ones_off_diag),
        M_ij=ti.Matrix(ones_off_diag),
        D_alpha_ij=ti.Matrix([[1.0e-12, 1.0e-12, 1.0e-10]]),
        slope_alpha_i=ti.Matrix([[s] for s in _SLOPES]),
        Tm_pure=_TM,
        eps=4.0,
        Mobility_correction_phases_ij=ti.Matrix([[0, 0, 1], [0, 0, 1], [1, 1, 0]]),
        Antitrapping_correction_phases_ij=ti.Matrix([[0, 0, 1], [0, 0, 1], [1, 1, 0]]),
        dims=2,
        dtype=ti.f64,
        R=_R,
        Vm=_VM,
        max_iter=max_iter,
        tol_norm=tol,
        tol_res=tol,
    )


def _make_runner(coupling):
    """``run(c, phis, seed) -> (c_i, counter increment)`` for one Newton call."""
    import taichi as ti

    out = ti.Vector.field(3, dtype=ti.f64, shape=())

    @ti.kernel
    def solve(c: ti.f64, p0: ti.f64, p1: ti.f64, p2: ti.f64, s0: ti.f64, s1: ti.f64, s2: ti.f64):
        phis = ti.Vector([p0, p1, p2])
        c_i = ti.Matrix([[s0], [s1], [s2]])
        c_i_eq = coupling.Equilibrium_concentration(_T)
        out[None] = coupling.Newton(_T, c, phis, c_i_eq, c_i, 0)

    def run(c, phis, seed):
        before = coupling.newton_nonconverged_count()
        solve(c, *phis, *seed)
        return out[None].to_numpy(), coupling.newton_nonconverged_count() - before

    return run


@pytest.fixture(scope="module", autouse=True)
def _f64_runtime(taichi_initialized):
    """Keep equilibrium constants and local Newton arithmetic in double precision."""
    if not taichi_initialized:
        pytest.skip("Taichi not available")
    import taichi as ti

    # Sibling module fixtures allocate fields before per-test runtime checks run.
    # Keep the shared runtime available; see lessons L20261112-w1rt and L20261112-b1tv.
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)


@pytest.fixture(scope="module")
def newton(_f64_runtime):
    return _make_runner(_make_coupling(max_iter=300, tol=1.0e-10))


def _true_root(c, phis):
    """Bisection on the equal-chemical-potential line: c_s = c_0 = c_1, logit(c_l) = logit(c_s) + K."""
    c_eq = [(_T - _TM) / s for s in _SLOPES]
    K = math.log(c_eq[2] / c_eq[0]) - math.log((1 - c_eq[2]) / (1 - c_eq[0]))

    def c_liquid(c_s):
        return 1.0 / (1.0 + math.exp(-(math.log(c_s / (1 - c_s)) + K)))

    lo, hi = 1.0e-12, 1.0 - 1.0e-12
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if (phis[0] + phis[1]) * mid + phis[2] * c_liquid(mid) - c < 0.0:
            lo = mid
        else:
            hi = mid
    return np.array([lo, lo, c_liquid(lo)])


def _undamped_newton(c, phis, seed, max_iter=300, tol=1.0e-10):
    """The pre-#977 algorithm in numpy: full steps, no bounds.

    Returns the iterate and whether every iterate stayed inside (0, 1).
    """
    a = _R * _T / _VM
    c_eq = [(_T - _TM) / s for s in _SLOPES]
    off = [math.log(c_eq[2] / c_eq[k]) - math.log((1 - c_eq[2]) / (1 - c_eq[k])) for k in (0, 1)]
    ci = np.array(seed, dtype=np.float64)
    inside = True
    for _ in range(max_iter):
        mu0 = a * (math.log(ci[0]) + off[0] - math.log(1 - ci[0]))
        mu1 = a * (math.log(ci[1]) + off[1] - math.log(1 - ci[1]))
        mu2 = a * (math.log(ci[2]) - math.log(1 - ci[2]))
        F = np.array([-c + np.dot(phis, ci), mu0 - mu1, mu1 - mu2])
        h = [a * (1 / (1 - x) + 1 / x) for x in ci]
        J = np.array([phis, [h[0], -h[1], 0.0], [0.0, h[1], -h[2]]])
        ci = ci - np.linalg.solve(J, F)
        inside = inside and bool(np.all((ci > 0.0) & (ci < 1.0)))
        if not (np.linalg.norm(F) > tol and np.max(np.abs(F)) > tol):
            break
    return ci, inside


@pytest.mark.taichi
def test_replayed_issue_977_cell_finds_the_true_root(newton):
    """The undamped step leaves (0, 1) here; the bounded Newton lands on the root inside."""
    undamped_first, _ = _undamped_newton(_REPLAY_C, _REPLAY_PHIS, _REPLAY_SEED, max_iter=1)
    assert undamped_first[2] > 1.0  # the failure mode being guarded

    c_i, failures = newton(_REPLAY_C, _REPLAY_PHIS, _REPLAY_SEED)
    assert failures == 0
    assert np.all(np.isfinite(c_i))
    np.testing.assert_allclose(c_i, _true_root(_REPLAY_C, _REPLAY_PHIS), rtol=1.0e-9)
    np.testing.assert_allclose(c_i, [0.0394037, 0.0394037, 0.9878375], atol=1.0e-6)
    assert abs(np.dot(_REPLAY_PHIS, c_i) - _REPLAY_C) < 1.0e-12


@pytest.mark.taichi
@pytest.mark.parametrize("c", [0.47, 0.48, 0.5])
def test_in_bounds_case_matches_the_undamped_newton(newton, c):
    """Where no full step leaves the box, the result is the undamped Newton's."""
    phis = (0.2, 0.3, 0.5)
    c_eq = [(_T - _TM) / s for s in _SLOPES]
    seed = (c_eq[0] - 0.001, c_eq[1] - 0.001, c_eq[2] + 0.002)  # the tipf KKS seed

    reference, inside = _undamped_newton(c, phis, seed)
    assert inside
    c_i, failures = newton(c, phis, seed)
    assert failures == 0
    np.testing.assert_allclose(c_i, reference, rtol=1.0e-12)


@pytest.mark.taichi
@pytest.mark.parametrize("c", [0.40, 0.45])
def test_fresh_seed_whose_full_step_leaves_the_box_converges(newton, c):
    """From the tipf seed the undamped Newton hits log(<= 0) at these c; bounded converges."""
    phis = (0.2, 0.3, 0.5)
    c_eq = [(_T - _TM) / s for s in _SLOPES]
    seed = (c_eq[0] - 0.001, c_eq[1] - 0.001, c_eq[2] + 0.002)
    with pytest.raises(ValueError, match="math domain error"):
        _undamped_newton(c, phis, seed)
    c_i, failures = newton(c, phis, seed)
    assert failures == 0
    np.testing.assert_allclose(c_i, _true_root(c, phis), rtol=1.0e-9)


@pytest.mark.taichi
@pytest.mark.parametrize("c", [1.2, -0.1])
def test_no_root_in_the_box_sets_the_flag_and_stays_finite(newton, c):
    """``sum phi_k c_k = c`` has no solution with every c_k in (0, 1): flagged, still finite."""
    c_i, failures = newton(c, _REPLAY_PHIS, _REPLAY_SEED)
    assert failures == 1
    assert np.all(np.isfinite(c_i))
    assert np.all((c_i > 0.0) & (c_i < 1.0))


@pytest.mark.taichi
def test_iteration_cap_sets_the_flag(_f64_runtime):
    """One iteration cannot reach 1e-10 from the replay seed: the cap counts as unconverged."""
    coupling = _make_coupling(max_iter=1, tol=1.0e-10)
    run = _make_runner(coupling)
    c_i, failures = run(_REPLAY_C, _REPLAY_PHIS, _REPLAY_SEED)
    assert failures == 1
    assert np.all(np.isfinite(c_i))
    coupling.reset_newton_nonconverged()
    assert coupling.newton_nonconverged_count() == 0
