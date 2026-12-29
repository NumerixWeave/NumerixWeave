"""The certificate of ``LogStrainJ2`` and ``LogStrainHill`` accepts what the return map accepts, and
nothing that is clearly outside its tolerance, in f64 and f32.

The return map stops when its scaled residual is at most ``tol``. The certificate evaluates the
residual again, from the PK2 stress, with another rounding. Here each converged stress is moved
until its residual sits just below ``tol``, which must be accepted, and to a residual slightly
above the allowance, which must be refused.
"""

import gc

import numpy as np
import pytest
import taichi as ti

from ticonstit.bricks.anisotropic_plasticity import (
    _assemble_local_residual,
    _criterion_value_grad,
    _scaled_residual_norm,
)
from ticonstit.bricks.hencky_anisotropic import (
    CERT_ELASTIC_MISMATCH,
    CERT_FLOW_HISTORY,
    CERT_HISTORY,
    CERT_OK,
    CERT_STRESS_RESIDUAL,
    CERT_YIELD_RESIDUAL,
)
from ticonstit.LogStrainHill import LogStrainHill
from ticonstit.LogStrainJ2 import LogStrainJ2

N = 256
STEEL = {"K": 166.7e3, "mu": 76.9e3, "H": 1000.0, "tauy0": 250.0}
HILL_COEFFS = (0.7, 0.45, 0.6, 1.4, 1.2, 1.6)
TOL = {ti.f64: 2.0e-12, ti.f32: 1.9073486e-6}
# A residual just outside the allowance of a step of up to 1 % without a large stretch.
OUTSIDE = {ti.f64: 2.05e-12, ti.f32: 1.0e-5}
I = np.eye(3)


@pytest.fixture(scope="module", params=[ti.f64, ti.f32], ids=["f64", "f32"])
def dtype(request, taichi_initialized):
    """A runtime whose literals have the precision of the law."""
    gc.collect()
    ti.init(default_fp=request.param, arch=ti.cpu, cfg_optimization=False)
    yield request.param
    gc.collect()
    ti.reset()


def _law(model, dtype):
    if model == "j2":
        return LogStrainJ2(**STEEL, ti_type=dtype, stress_measure="pk2")
    return LogStrainHill(**STEEL, coeffs=HILL_COEFFS, ti_type=dtype, stress_measure="pk2")


def _symmetric(rng, size, deviatoric=False):
    a = rng.uniform(-1.0, 1.0, (N, 3, 3))
    a = size * 0.5 * (a + a.transpose(0, 2, 1))
    if deviatoric:
        a -= np.trace(a, axis1=1, axis2=2)[:, None, None] * I / 3.0
    return a


def _rotation(rng):
    q, _r = np.linalg.qr(rng.normal(size=(N, 3, 3)))
    return q * np.sign(np.linalg.det(q))[:, None, None]


def _stretch(rng, largest):
    q = _rotation(rng)
    d = np.exp(rng.uniform(-np.log(largest), np.log(largest), (N, 3)))
    d /= np.cbrt(d.prod(axis=1))[:, None]
    return np.einsum("nij,nj,nkj->nik", q, d, q)


def _states(regime):
    """``(F, F_t, be_t, ep_t)`` of ``N`` steps."""
    rng = np.random.default_rng(20)
    ep_t = rng.uniform(0.0, 0.5, N)
    be_t = I + _symmetric(rng, 1.0e-3, deviatoric=True)
    if regime == "elastic":
        F_t = _rotation(rng) @ _stretch(rng, 1.2)
        return _rotation(rng) @ (I + _symmetric(rng, 1.0e-4)) @ F_t, F_t, be_t, ep_t
    if regime == "plastic":
        F_t = _rotation(rng)
        step = I + _symmetric(rng, 1.0e-2, deviatoric=True)
        return _rotation(rng) @ step @ F_t, F_t, be_t, ep_t
    if regime == "stretched":
        F_t = _rotation(rng) @ _stretch(rng, 4.0)
        return (I + _symmetric(rng, 1.0e-2, deviatoric=True)) @ F_t, F_t, be_t, 4.0 * ep_t
    # A step of 10 % under a volume change of up to 30 %.
    volume = 1.0 + rng.uniform(-0.1, 0.1, (N, 1, 1))
    step = I + _symmetric(rng, 0.2, deviatoric=True)
    return volume * step, np.broadcast_to(I, (N, 3, 3)), be_t, ep_t


def _fields(dtype, values):
    fields = []
    for value in values:
        shape = () if value.ndim == 1 else (3, 3)
        field = ti.Matrix.field(*shape, dtype, shape=N) if shape else ti.field(dtype, shape=N)
        field.from_numpy(np.array(value, dtype=np.float64 if dtype == ti.f64 else np.float32))
        fields.append(field)
    return fields


def _sweep(law, dtype, regime):
    """Certify each converged state, the state moved to ``TOL``, and the one moved to ``OUTSIDE``."""
    block = law._behaviour
    rng = np.random.default_rng(21)
    F_in, F_t_in, be_t_in, ep_t_in, way_in = _fields(
        dtype, (*_states(regime), _symmetric(rng, 1.0))
    )
    residual = ti.field(dtype, shape=(N, 2))
    flags = ti.field(ti.i32, shape=(N, 7))
    levels = ti.Vector([TOL[dtype], OUTSIDE[dtype]], dtype)

    @ti.func
    def norm_and_scale(tau, tau_trial, dgamma, ep_t, row, active):
        R_tau, R_f, q, flow = _assemble_local_residual(
            block._C_op(),
            tau,
            tau_trial,
            dgamma,
            ep_t,
            ti.cast(0.0, dtype),
            ti.cast(1.0, dtype),
            ti.cast(1.0, dtype),
            block.criterion,
            block.flow,
            row,
            active,
            block.frozen_segment_criterion,
        )
        return _scaled_residual_norm(R_tau, R_f, tau_trial, q, flow, block.criterion.sigma_ref)

    @ti.kernel
    def run():
        for s in range(N):
            F, F_t, be_t, ep_t = F_in[s], F_t_in[s], be_t_in[s], ep_t_in[s]
            row = block._criterion_params(0.0)
            active, _ceiling = block.segment_ceiling(ep_t)
            S0, be0, ep, converged, plastic, trial = law.eval_pk2_stress_diagnostics(
                F, F_t, be_t, ep_t, True
            )
            flags[s, 0], flags[s, 1] = converged, plastic
            _a, _p, reason, _m = law.certify_returned_pk2_stress(
                F, F_t, be_t, ep_t, trial, S0, be0, ep
            )
            flags[s, 2] = reason
            _a, _p, reason, _m = law.certify_pk2_stress_diagnostics(F, F_t, be_t, ep_t, S0, be0, ep)
            flags[s, 3] = reason

            lnbe_tr = block._v2t(ti.Vector([trial[i] for i in range(6)], dtype))
            tau_tr = ti.Vector([trial[6 + i] for i in range(6)], dtype)
            dgamma = trial[12]
            tau = block._t2v(F @ S0 @ F.transpose())
            way = block._t2v(way_in[s])
            Finv = F.inverse()
            _start, scale = norm_and_scale(tau, tau_tr, dgamma, ep_t, row, active)
            for level in ti.static(range(2)):
                low = ti.cast(0.0, dtype)
                high = ti.cast(8.0, dtype) * levels[level] * scale
                for _ in range(48):
                    middle = ti.cast(0.5, dtype) * (low + high)
                    value, _s = norm_and_scale(
                        tau + middle * way, tau_tr, dgamma, ep_t, row, active
                    )
                    if value <= levels[level]:
                        low = middle
                    else:
                        high = middle
                edge = tau + (low if level == 0 else high) * way
                value, _s = norm_and_scale(edge, tau_tr, dgamma, ep_t, row, active)
                residual[s, level] = value
                _q, normal, _q_p = _criterion_value_grad(
                    block.criterion, block.frozen_segment_criterion, edge, ep, active, row
                )
                be = block._spd_exp(lnbe_tr - ti.cast(2.0, dtype) * dgamma * block._v2t(normal))
                S = Finv @ (block._v2t(edge) @ Finv.transpose())
                _a, _p, reason, _m = law.certify_returned_pk2_stress(
                    F, F_t, be_t, ep_t, trial, S, be, ep
                )
                flags[s, 4 + level] = reason
                if ti.static(level == 0):
                    _a, _p, reason, _m = law.certify_pk2_stress_diagnostics(
                        F, F_t, be_t, ep_t, S, be, ep
                    )
                    flags[s, 6] = reason

    run()
    out = flags.to_numpy()
    keep = out[:, 0] == 1
    return out[keep], residual.to_numpy()[keep]


@pytest.mark.parametrize("regime", ["elastic", "plastic", "stretched", "large_step"])
@pytest.mark.parametrize("model", ["j2", "hill"])
def test_the_certificate_accepts_what_the_return_map_accepts(dtype, model, regime):
    out, residual = _sweep(_law(model, dtype), dtype, regime)
    assert len(out) > 0.95 * N
    plastic = out[:, 1] == 1
    assert plastic.mean() < 0.5 if regime == "elastic" else plastic.mean() > 0.5

    assert (out[:, 2] == CERT_OK).all(), out[out[:, 2] != CERT_OK, 2]
    assert (out[:, 3] == CERT_OK).all(), out[out[:, 3] != CERT_OK, 3]
    if regime == "elastic":
        return  # the residual of a plastic state says nothing here

    # The sweep reaches the case it is about: a residual just below the solver's tolerance.
    at_edge = plastic & (residual[:, 0] <= TOL[dtype] * (1.0 + 1.0e-6))
    assert np.mean(residual[at_edge, 0] > 0.9 * TOL[dtype]) > 0.5
    assert (out[at_edge][:, [4, 6]] == CERT_OK).all()

    if regime == "plastic":
        beyond = plastic & (residual[:, 1] > OUTSIDE[dtype])
        assert beyond.sum() > N // 4
        wrong = CERT_STRESS_RESIDUAL | CERT_YIELD_RESIDUAL
        assert (out[beyond, 5] & wrong).all()


@pytest.mark.parametrize("model", ["j2", "hill"])
def test_a_state_just_outside_the_allowance_is_refused(dtype, model):
    """At ``F = F_t = be_t = I`` the answer is zero stress; the errors are relative to yield."""
    law = _law(model, dtype)
    outside = OUTSIDE[dtype]
    # A second evaluation of the trial state needs a larger allowance, up to 1e-3 in f32.
    own = {ti.f64: 4.0e-12, ti.f32: 1.0e-3}[dtype]
    one = np.float64(1.0)
    out = ti.field(ti.i32, shape=8)
    # Uniaxial isochoric stretch whose elastic trial stress is 0.1 % above yield.
    log_stretch = 1.001 * STEEL["tauy0"] / (3.0 * STEEL["mu"])
    stretch = np.exp([log_stretch, -0.5 * log_stretch, -0.5 * log_stretch])

    @ti.kernel
    def run(outside: dtype, own: dtype, a: dtype, b: dtype):
        eye = ti.Matrix.identity(dtype, 3)
        zero = ti.cast(0.0, dtype)
        S0, be0, ep0, _c, _p, trial = law.eval_pk2_stress_diagnostics(eye, eye, eye, zero, True)
        unit = ti.Matrix.zero(dtype, 3, 3)
        unit[0, 0] = ti.cast(STEEL["tauy0"], dtype)
        _a, _p1, out[0], _m = law.certify_returned_pk2_stress(
            eye, eye, eye, zero, trial, S0, be0, ep0
        )
        _a, _p1, out[1], _m = law.certify_returned_pk2_stress(
            eye, eye, eye, zero, trial, S0 + outside * unit, be0, ep0
        )
        _a, _p1, out[2], _m = law.certify_pk2_stress_diagnostics(
            eye, eye, eye, zero, S0 + own * unit, be0, ep0
        )
        _a, _p1, out[3], _m = law.certify_returned_pk2_stress(
            eye, eye, eye, zero, trial, S0, be0 * (ti.cast(1.0, dtype) + outside), ep0
        )
        _a, _p1, out[4], _m = law.certify_returned_pk2_stress(
            eye, eye, eye, zero, trial, S0, be0, ep0 + outside
        )
        # A return that failed and was reverted to its elastic trial state.
        F = ti.Matrix([[a, zero, zero], [zero, b, zero], [zero, zero, b]], dtype)
        _S, _be, _ep, _c1, plastic, trial = law.eval_pk2_stress_diagnostics(F, eye, eye, zero, True)
        out[5] = plastic
        trial[12] = zero
        Finv = F.inverse()
        tau = law._behaviour._v2t(ti.Vector([trial[6 + i] for i in range(6)], dtype))
        S = Finv @ tau @ Finv.transpose()
        be = F @ F.transpose()
        _a, _p1, out[6], _m = law.certify_returned_pk2_stress(F, eye, eye, zero, trial, S, be, zero)
        _a, _p1, out[7], _m = law.certify_pk2_stress_diagnostics(F, eye, eye, zero, S, be, zero)

    run(outside * one, own * one, stretch[0], stretch[1])
    accepted, stress, own_stress, history, strain, plastic, reverted, own_reverted = out.to_numpy()
    assert accepted == CERT_OK
    assert stress & CERT_ELASTIC_MISMATCH
    assert own_stress & CERT_ELASTIC_MISMATCH
    assert history & CERT_FLOW_HISTORY
    assert strain & CERT_HISTORY
    if model == "j2":  # the Hill card yields at another stress in this direction
        assert plastic == 1
        assert reverted & CERT_YIELD_RESIDUAL
        assert own_reverted & CERT_YIELD_RESIDUAL
