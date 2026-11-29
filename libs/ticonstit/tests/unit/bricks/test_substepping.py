"""Substepping retry policy ``apply_substepped`` and its J2 instance ``j2_substepped``.

The policy is driven both through a physics-agnostic mock step (convergence iff the
sub-increment norm is small) and through the real J2 radial return.
"""

import numpy as np
import pytest
import taichi as ti

from ticonstit.bricks.j2_small_strain import elastic_predictor, j2_newton_return
from ticonstit.bricks.substepping import SubstepPolicy, apply_substepped, j2_substepped
from ticonstit.generated.plasticity.swift_voce import SwiftVoce
from ticonstit.MechBase import MechBase
from ticonstit.Stress_models.PlasticityModels import PowerLawSimp

_E = 210.0e9
_NU = 0.3
_MU = _E / (2.0 * (1.0 + _NU))

_TOL = 1.0e-4
_MAX_ITER = 50
_ARMIJO_MAX_ITER = 10
_ARMIJO_ALPHA = 0.1

# Rate-independent power law: proportional sub-increments are path-exact.
_POWERLAW_PARAMS = {"sigma0": 250.0e6, "K": 800.0e6, "n": 0.3, "p0": 1.0e-4}

# Unphysical strong softening: the seed denominator 3*mu + dR0 < 0 clamps the seed
# to dlam = 0 and the only dlam >= 0 root lies on the negative-flow-stress branch
# the positivity guard declines, so the return fails at every substep scale.
_SOFT_PARAMS = {
    "sigma0": 250.0e6,
    "Q_inf": -5.0e10,
    "b": 12.0,
    "K": 0.0,
    "edot0": 1.0e-3,
    "m": 0.02,
    "alpha": 5.0e-4,
    "T_ref": 300.0,
}

# The mock step converges iff ||sub_deps|| <= this threshold.
_MOCK_THRESH = 0.4

_MECH = MechBase(is_eng=2, ti_type=ti.f64)


def _canonical_stiffness_np() -> np.ndarray:
    Lmat, _K, _shear, _lame = _MECH.Lmat_E_nu(float(_E), float(_NU))
    return Lmat.to_numpy().reshape(6, 6)


@ti.kernel
def _drive_substepped(
    C: ti.template(),
    law: ti.template(),
    sig_n: ti.template(),
    d_eps: ti.template(),
    sig_out: ti.template(),
    out_scal: ti.template(),
    mu: ti.f64,
    peeq_n: ti.f64,
    Dt: ti.f64,
    T: ti.f64,
    yield_scale: ti.f64,
    max_iter: ti.i32,
    tol: ti.f64,
    armijo_max_iter: ti.i32,
    armijo_alpha: ti.f64,
    max_substeps: ti.i32,
    cut_factor: ti.i32,
):
    s, p, n_used, converged = j2_substepped(
        sig_n[None],
        d_eps[None],
        peeq_n,
        Dt,
        T,
        yield_scale,
        law,
        C[None],
        mu,
        max_iter,
        tol,
        armijo_max_iter,
        armijo_alpha,
        max_substeps,
        cut_factor,
    )
    sig_out[None] = s
    out_scal[0] = ti.cast(n_used, ti.f64)
    out_scal[1] = 1.0 if converged else 0.0
    out_scal[2] = p


@ti.kernel
def _drive_direct_single(
    C: ti.template(),
    law: ti.template(),
    sig_n: ti.template(),
    d_eps: ti.template(),
    sig_out: ti.template(),
    out_scal: ti.template(),
    mu: ti.f64,
    peeq_n: ti.f64,
    Dt: ti.f64,
    T: ti.f64,
    yield_scale: ti.f64,
    max_iter: ti.i32,
    tol: ti.f64,
    armijo_max_iter: ti.i32,
    armijo_alpha: ti.f64,
):
    """One direct elastic_predictor -> j2_newton_return (the un-substepped path)."""
    sigma_tr, sigma_eq_tr, s_tr = elastic_predictor(sig_n[None], C[None], d_eps[None])
    _dl, sig_upd, peeq_upd, converged = j2_newton_return(
        sigma_tr,
        sigma_eq_tr,
        s_tr,
        C[None],
        mu,
        peeq_n,
        Dt,
        T,
        yield_scale,
        law,
        max_iter,
        tol,
        armijo_max_iter,
        armijo_alpha,
    )
    sig_out[None] = sig_upd
    out_scal[0] = 1.0
    out_scal[1] = 1.0 if converged else 0.0
    out_scal[2] = peeq_upd


@ti.func
def _mock_step(
    sigma_start,
    peeq_start,
    sub_deps,
    C,
    mu,
    Dt,
    T,
    yield_scale,
    law,
    max_iter,
    tol,
    armijo_max_iter,
    armijo_alpha,
):
    """Physics-agnostic single-step mock matching the substepping contract.

    Converges iff the sub-increment L2 norm is small enough; ignores the
    physics/solver bundle (C, mu, law, …). Path-additive state so a converged
    split reconstructs ``sig_n + delta_eps`` exactly.
    """
    inc_norm = sub_deps.norm()
    ok = inc_norm <= _MOCK_THRESH
    sigma_out = sigma_start + sub_deps
    peeq_out = peeq_start + inc_norm
    return sigma_out, peeq_out, ok


@ti.kernel
def _drive_mock(
    C: ti.template(),
    law: ti.template(),
    sig_n: ti.template(),
    d_eps: ti.template(),
    sig_out: ti.template(),
    out_scal: ti.template(),
    mu: ti.f64,
    peeq_n: ti.f64,
    Dt: ti.f64,
    T: ti.f64,
    yield_scale: ti.f64,
    max_iter: ti.i32,
    tol: ti.f64,
    armijo_max_iter: ti.i32,
    armijo_alpha: ti.f64,
    max_substeps: ti.i32,
    cut_factor: ti.i32,
):
    s, p, n_used, converged = apply_substepped(
        _mock_step,
        sig_n[None],
        peeq_n,
        d_eps[None],
        C[None],
        mu,
        Dt,
        T,
        yield_scale,
        law,
        max_iter,
        tol,
        armijo_max_iter,
        armijo_alpha,
        max_substeps,
        cut_factor,
    )
    sig_out[None] = s
    out_scal[0] = ti.cast(n_used, ti.f64)
    out_scal[1] = 1.0 if converged else 0.0
    out_scal[2] = p


@ti.func
def _mock_step_record_dt(
    sigma_start,
    peeq_start,
    sub_deps,
    C,
    mu,
    Dt,
    T,
    yield_scale,
    law,
    max_iter,
    tol,
    armijo_max_iter,
    armijo_alpha,
):
    """Mock that ACCUMULATES the Dt it receives into peeq — to prove
    apply_substepped forwards Dt/n_sub (rate-consistent), not the full Dt."""
    ok = sub_deps.norm() <= _MOCK_THRESH
    return sigma_start + sub_deps, peeq_start + Dt, ok


@ti.kernel
def _drive_mock_record_dt(
    C: ti.template(),
    law: ti.template(),
    sig_n: ti.template(),
    d_eps: ti.template(),
    sig_out: ti.template(),
    out_scal: ti.template(),
    mu: ti.f64,
    peeq_n: ti.f64,
    Dt: ti.f64,
    max_substeps: ti.i32,
    cut_factor: ti.i32,
):
    s, p, n_used, converged = apply_substepped(
        _mock_step_record_dt,
        sig_n[None],
        peeq_n,
        d_eps[None],
        C[None],
        mu,
        Dt,
        300.0,
        1.0,
        law,
        50,
        1.0e-4,
        10,
        0.1,
        max_substeps,
        cut_factor,
    )
    sig_out[None] = s
    out_scal[0] = ti.cast(n_used, ti.f64)
    out_scal[1] = 1.0 if converged else 0.0
    out_scal[2] = p


_FIELDS: dict = {}


def _fields():
    if not _FIELDS:
        C = ti.Matrix.field(6, 6, ti.f64, shape=())
        C.from_numpy(_canonical_stiffness_np())
        _FIELDS["C"] = C
        _FIELDS["sig_n"] = ti.Vector.field(6, ti.f64, shape=())
        _FIELDS["d_eps"] = ti.Vector.field(6, ti.f64, shape=())
        _FIELDS["sig_out"] = ti.Vector.field(6, ti.f64, shape=())
        _FIELDS["out_scal"] = ti.field(ti.f64, shape=3)
    return _FIELDS


def _axial(axial: float) -> np.ndarray:
    de = np.zeros(6)
    de[0] = axial
    return de


def _drive(
    kernel,
    law,
    sig_n_np,
    d_eps_np,
    peeq_n,
    max_substeps,
    cut_factor,
    Dt=1.0,
    max_iter=_MAX_ITER,
    tol=_TOL,
):
    f = _fields()
    f["sig_n"].from_numpy(np.ascontiguousarray(sig_n_np, dtype=np.float64).reshape(6))
    f["d_eps"].from_numpy(np.ascontiguousarray(d_eps_np, dtype=np.float64).reshape(6))
    kernel(
        f["C"],
        law,
        f["sig_n"],
        f["d_eps"],
        f["sig_out"],
        f["out_scal"],
        float(_MU),
        float(peeq_n),
        float(Dt),
        300.0,
        1.0,
        int(max_iter),
        float(tol),
        int(_ARMIJO_MAX_ITER),
        float(_ARMIJO_ALPHA),
        int(max_substeps),
        int(cut_factor),
    )
    scal = f["out_scal"].to_numpy()
    return {
        "sigma_out": f["sig_out"].to_numpy().reshape(6),
        "n_used": round(float(scal[0])),
        "converged": bool(scal[1] > 0.5),
        "peeq_out": float(scal[2]),
    }


def _direct_single(law, sig_n_np, d_eps_np, peeq_n, Dt=1.0, max_iter=_MAX_ITER, tol=_TOL):
    f = _fields()
    f["sig_n"].from_numpy(np.ascontiguousarray(sig_n_np, dtype=np.float64).reshape(6))
    f["d_eps"].from_numpy(np.ascontiguousarray(d_eps_np, dtype=np.float64).reshape(6))
    _drive_direct_single(
        f["C"],
        law,
        f["sig_n"],
        f["d_eps"],
        f["sig_out"],
        f["out_scal"],
        float(_MU),
        float(peeq_n),
        float(Dt),
        300.0,
        1.0,
        int(max_iter),
        float(tol),
        int(_ARMIJO_MAX_ITER),
        float(_ARMIJO_ALPHA),
    )
    scal = f["out_scal"].to_numpy()
    return {
        "sigma_out": f["sig_out"].to_numpy().reshape(6),
        "converged": bool(scal[1] > 0.5),
        "peeq_out": float(scal[2]),
    }


def _sequential_direct(
    law, sig_n_np, d_eps_np, peeq_n, n_sub, Dt=1.0, max_iter=_MAX_ITER, tol=_TOL
):
    """Apply delta_eps in n_sub equal direct sub-steps, threading the state."""
    sig = np.array(sig_n_np, dtype=np.float64)
    peeq = float(peeq_n)
    sub = np.array(d_eps_np, dtype=np.float64) / n_sub
    for _ in range(n_sub):
        r = _direct_single(law, sig, sub, peeq, Dt=Dt, max_iter=max_iter, tol=tol)
        assert r["converged"], "sequential reference sub-step failed to converge"
        sig = r["sigma_out"]
        peeq = r["peeq_out"]
    return sig, peeq


def _run_mock(delta_eps_np, max_substeps, cut_factor=2, peeq_n=0.0, sig_n_np=None):
    f = _fields()
    if sig_n_np is None:
        sig_n_np = np.zeros(6)
    f["sig_n"].from_numpy(np.ascontiguousarray(sig_n_np, dtype=np.float64).reshape(6))
    f["d_eps"].from_numpy(np.ascontiguousarray(delta_eps_np, dtype=np.float64).reshape(6))
    law = PowerLawSimp(_POWERLAW_PARAMS)
    _drive_mock(
        f["C"],
        law,
        f["sig_n"],
        f["d_eps"],
        f["sig_out"],
        f["out_scal"],
        float(_MU),
        float(peeq_n),
        1.0,  # Dt
        300.0,  # T
        1.0,  # yield_scale
        50,  # max_iter
        1.0e-4,  # tol
        10,  # armijo_max_iter
        0.1,  # armijo_alpha
        int(max_substeps),
        int(cut_factor),
    )
    scal = f["out_scal"].to_numpy()
    return {
        "sigma_out": f["sig_out"].to_numpy().reshape(6),
        "n_used": round(float(scal[0])),
        "converged": bool(scal[1] > 0.5),
        "peeq_out": float(scal[2]),
    }


def _run_record_dt(delta_eps_np, Dt, max_substeps, cut_factor=2):
    f = _fields()
    f["sig_n"].from_numpy(np.zeros(6))
    f["d_eps"].from_numpy(np.ascontiguousarray(delta_eps_np, dtype=np.float64).reshape(6))
    law = PowerLawSimp(_POWERLAW_PARAMS)
    _drive_mock_record_dt(
        f["C"],
        law,
        f["sig_n"],
        f["d_eps"],
        f["sig_out"],
        f["out_scal"],
        float(_MU),
        0.0,
        float(Dt),
        int(max_substeps),
        int(cut_factor),
    )
    scal = f["out_scal"].to_numpy()
    return {
        "n_used": round(float(scal[0])),
        "converged": bool(scal[1] > 0.5),
        "dt_sum": float(scal[2]),  # sum of the Dt each sub-step received
    }


def test_policy_rejects_nonterminating_contract():
    with pytest.raises(ValueError, match="cut_factor"):
        SubstepPolicy(max_substeps=16, cut_factor=1)
    with pytest.raises(ValueError, match="max_substeps"):
        SubstepPolicy(max_substeps=0, cut_factor=2)


def test_raw_func_clamps_out_of_contract_scalars(skip_if_no_taichi):
    """cut_factor < 2 is clamped to 2 and max_substeps < 1 to 1 (a missing clamp hangs)."""
    d = np.array([0.6, 0.0, 0.0, 0.0, 0.0, 0.0])  # fails whole, needs n_sub=2
    ref = _run_mock(d, max_substeps=16, cut_factor=2)
    assert ref["converged"] is True and ref["n_used"] == 2
    np.testing.assert_allclose(ref["sigma_out"], d, rtol=1e-12, atol=1e-12)
    for bad_cf in (1, 0):
        r = _run_mock(d, max_substeps=16, cut_factor=bad_cf)
        assert r["converged"] is True
        assert r["n_used"] == ref["n_used"]
        np.testing.assert_array_equal(r["sigma_out"], ref["sigma_out"])
    sig_n = np.array([7.0, -3.0, 1.0, 0.5, 0.0, 0.0])
    r0 = _run_mock(d, max_substeps=0, cut_factor=2, sig_n_np=sig_n)
    assert r0["converged"] is False
    assert r0["n_used"] == 1
    np.testing.assert_array_equal(r0["sigma_out"], sig_n)


def test_raw_func_no_i32_overflow_on_extreme_scalars(skip_if_no_taichi):
    """n_sub growth near 2**31 exhausts cleanly instead of wrapping to a spurious success."""
    # ||d|| / 65536 still exceeds the threshold, so every attempt fails.
    d = np.array([3.0e4, 0.0, 0.0, 0.0, 0.0, 0.0])
    sig_n = np.array([7.0, -3.0, 1.0, 0.5, 0.0, 0.0])
    r = _run_mock(d, max_substeps=2**31 - 1, cut_factor=65536, sig_n_np=sig_n)
    assert r["converged"] is False
    assert np.all(np.isfinite(r["sigma_out"]))
    np.testing.assert_array_equal(r["sigma_out"], sig_n)


def test_apply_substepped_splits_dt_rate_consistently(skip_if_no_taichi):
    """Each of n sub-steps receives Dt/n; an unsplit step receives the full Dt."""
    d = np.array([0.6, 0.0, 0.0, 0.0, 0.0, 0.0])
    r = _run_record_dt(d, Dt=2.0, max_substeps=8)
    assert r["converged"] is True
    assert r["n_used"] == 2
    assert r["dt_sum"] == pytest.approx(2.0, rel=1e-12)
    r1 = _run_record_dt(np.array([0.3, 0.0, 0.0, 0.0, 0.0, 0.0]), Dt=2.0, max_substeps=8)
    assert r1["converged"] is True and r1["n_used"] == 1
    assert r1["dt_sum"] == pytest.approx(2.0, rel=1e-12)


def test_whole_converges_no_split_matches_direct(skip_if_no_taichi):
    """A convergent J2 step is not split and equals a direct return bit-for-bit."""
    law = PowerLawSimp(_POWERLAW_PARAMS)
    d = _axial(5.0e-2)
    r = _drive(_drive_substepped, law, np.zeros(6), d, 0.0, max_substeps=8, cut_factor=2)
    direct = _direct_single(law, np.zeros(6), d, 0.0)
    assert r["converged"] is True
    assert r["n_used"] == 1
    np.testing.assert_array_equal(r["sigma_out"], direct["sigma_out"])
    assert r["peeq_out"] == direct["peeq_out"]


def test_maxiter_split_converges_and_matches_sequential(skip_if_no_taichi):
    """A J2 step one Newton iteration short whole converges in two halves."""
    law = PowerLawSimp(_POWERLAW_PARAMS)
    d = _axial(0.20)
    common = {"max_substeps": 1, "cut_factor": 2, "tol": 1.0e7}
    whole = _drive(_drive_substepped, law, np.zeros(6), d, 0.0, max_iter=1, **common)
    assert whole["converged"] is False
    whole_mi2 = _drive(_drive_substepped, law, np.zeros(6), d, 0.0, max_iter=2, **common)
    assert whole_mi2["converged"] is True and whole_mi2["n_used"] == 1
    split = _drive(
        _drive_substepped,
        law,
        np.zeros(6),
        d,
        0.0,
        max_substeps=8,
        cut_factor=2,
        max_iter=1,
        tol=1.0e7,
    )
    assert split["converged"] is True
    assert split["n_used"] == 2
    seq_sig, seq_peeq = _sequential_direct(law, np.zeros(6), d, 0.0, n_sub=2, max_iter=1, tol=1.0e7)
    np.testing.assert_allclose(split["sigma_out"], seq_sig, rtol=1e-12)
    assert split["peeq_out"] == pytest.approx(seq_peeq, rel=1e-12)


def test_illposed_softening_exhaustion_clean_failure(skip_if_no_taichi):
    """A return the positivity guard refuses at every scale exhausts and reverts exactly."""
    law = SwiftVoce(_SOFT_PARAMS)
    d = _axial(3.0e-2)
    sig_n = np.array([1.0e7, -4.0e6, 2.0e6, 5.0e5, 0.0, 0.0])
    r = _drive(_drive_substepped, law, sig_n, d, 0.0, max_substeps=32, cut_factor=2)
    assert r["converged"] is False
    assert r["n_used"] == 32
    np.testing.assert_array_equal(r["sigma_out"], sig_n)
