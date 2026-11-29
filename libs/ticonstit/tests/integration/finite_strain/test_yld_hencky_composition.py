"""Yld2004/Yld2011 criteria composed into the Hencky finite-strain block: stress measure, backends, anisotropy, objectivity, tangent."""

import gc
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import taichi as ti
from _helpers.taichi_runtime import init_cpu_f64_cfg_off

from ticonstit.bricks.behaviour_factory import build_finite_strain_behaviour
from ticonstit.bricks.hencky_anisotropic import HenckyAssociativePlasticityBlock
from ticonstit.criteria import (
    J2Criterion,
    Yld2004Criterion,
    Yld2004Params,
    Yld2011Criterion,
    Yld2011Params,
)
from ticonstit.LogStrainJ2 import _LinearIsotropicHardening
from ticonstit.Mat_Obj_builder import build_material

_CRITERIA = ("yld2004_18p", "yld2011_27p")


# --------------------------------------------------------------------------
# Independent references (loaded by path).
# --------------------------------------------------------------------------
def _load(relparts, modname):
    path = Path(__file__).resolve().parents[2].joinpath(*relparts)
    spec = importlib.util.spec_from_file_location(modname, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_aniso_ref = _load(("_helpers", "aniso_sym_ref.py"), "_yld_hencky_aniso_sym_ref")
_y4 = _load(("_helpers", "oracles", "yld2004_reference.py"), "_yld_hencky_yld2004_reference")
_y11 = _load(("_helpers", "oracles", "yld2011_reference.py"), "_yld_hencky_yld2011_reference")
R_from_axis_angle = _aniso_ref.R_from_axis_angle
_hencky_iso_C4e = _aniso_ref._hencky_iso_C4e

_K = 0.833
_MU = 0.386
_H = 0.008
_TAUY0 = 0.006

_TOL = 1.0e-9
_EXACT = 1.0e-10
_FD_STEP = 2.0e-6
# Roundoff in Q^T(QF) is amplified by the shipped numeric Yld Hessian to ~4e-8
# in A; state/P identities stay at 1e-10 and the frozen-axis gap is O(1e-2).
_OBJECTIVE_A_TOL = 1.0e-7
# History-fixed-FD tangent floor per criterion.  The converged state depends
# only on the criterion value/gradient (matched ~1e-9); the CONSISTENT tangent
# depends on the criterion stress Hessian, which the shipped Yld backends compute
# by finite differences, so it matches a true central FD of P(F) only to the
# Hessian's own accuracy (~1.2e-4), not the exact-Hessian 3e-5.  The tangent is
# still structurally correct -- every wrong-structure variant is 2-4 orders
# further from the FD.
_FD_TANGENT_TOL = {"yld2004_18p": 5.0e-4, "yld2011_27p": 5.0e-4}
# Cross-backend converged-state agreement.  Yld2004 (numeric vs
# analytic-grad) agrees to ~8e-7, but Yld2011 (analytic vs numeric gradient)
# differs by ~2.3e-6: the two gradients differ by the numeric FD error, which
# perturbs the Newton PATH and the root of a 1e-14 system by that much.  5e-6
# is the honest floor; it is a stencil difference, not a physics difference.
_CROSS_BACKEND = 5.0e-6

_I = np.eye(3)
_SYM = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
_F_PROBE = np.array([[1.12, 0.06, -0.02], [-0.03, 0.97, 0.04], [0.015, -0.01, 1.05]])

_SHIPPED = {
    "yld2004_18p": (
        float(_y4.EXPONENT),
        tuple(float(v) for v in _y4.SOURCE_COEFFICIENTS.flat),
    ),
    "yld2011_27p": (
        float(_y11.EXPONENT),
        tuple(float(v) for v in _y11.SOURCE_COEFFICIENTS.flat),
    ),
}
_CRIT_CLASS = {"yld2004_18p": Yld2004Criterion, "yld2011_27p": Yld2011Criterion}
_PARAM_CLASS = {"yld2004_18p": Yld2004Params, "yld2011_27p": Yld2011Params}
# These tables pin the shipped derivative backends (Yld2004 defaults to
# analytic_grad_numeric_hess, Yld2011 to source_analytic).
_DEFAULT_BACKEND = {
    "yld2004_18p": "analytic_grad_numeric_hess",
    "yld2011_27p": "source_analytic",
}
_ALT_BACKEND = {
    "yld2004_18p": "source_numeric",
    "yld2011_27p": "source_numeric",
}
_EQ_STRESS = {
    "yld2004_18p": _y4.equivalent_stress,
    "yld2011_27p": _y11.equivalent_stress,
}

# Asymmetric test-owned cards (c55 != c66 in every group); the shipped Yld2011
# card has c55 == c66 == 1.0, so a swap probe on it is a no-op.
_ASYM_GROUPS = {
    "yld2004_18p": [
        (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.3, 0.7),
        (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.2, 0.8),
    ],
    "yld2011_27p": [
        (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.3, 0.7),
        (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.2, 0.8),
        (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.25, 0.75),
    ],
}
# c44 raised relative to c55/c66 (xy shear stiffened) for the directional check.
_C44HI_GROUPS = {
    "yld2004_18p": [
        (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.7, 0.9, 0.8),
        (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.7, 0.9, 0.8),
    ],
    "yld2011_27p": [
        (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.7, 0.9, 0.8),
        (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.7, 0.9, 0.8),
        (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.7, 0.9, 0.8),
    ],
}


def _card(name, kind):
    if kind == "shipped":
        return _SHIPPED[name]
    exponent = _SHIPPED[name][0]
    source = _C44HI_GROUPS if kind == "c44hi" else _ASYM_GROUPS
    groups = [list(g) for g in source[name]]
    if kind == "swap":
        for g in groups:
            g[7], g[8] = g[8], g[7]
    return exponent, tuple(float(x) for g in groups for x in g)


def _criterion(name, kind="shipped", *, backend=None, ti_type=ti.f64):
    exponent, coeffs = _card(name, kind)
    kwargs = {} if backend is None else {"derivative_backend": backend}
    return _CRIT_CLASS[name](_PARAM_CLASS[name](exponent, coeffs), ti_type, **kwargs)


class _Ctx:
    ti_type = ti.f64


def _make_block(criterion, *, tauy0=_TAUY0, H=_H, stress_measure="pk1"):
    return build_finite_strain_behaviour(
        {
            "model": "HenckyAssociativePlasticity",
            "K": _K,
            "mu": _MU,
            "stress_measure": stress_measure,
            "max_iter": 120,
            "line_search_steps": 60,
            "rel_tol": 1.0e-14,
            "abs_tol": 1.0e-14,
        },
        criterion=criterion,
        hardening=_LinearIsotropicHardening(tauy0, H, ti.f64),
        context=_Ctx(),
    )


def _cbar():
    return 0.5 * _hencky_iso_C4e(_K, _MU)


def _v2t(v):
    T = np.zeros((3, 3))
    for a, (i, j) in enumerate(_SYM):
        T[i, j] = v[a]
        T[j, i] = v[a]
    return T


def _t2v(T):
    return np.array([T[i, j] for (i, j) in _SYM])


def _rel(observed, expected):
    return float(np.max(np.abs(observed - expected))) / max(
        float(np.max(np.abs(expected))), 1.0e-300
    )


def _np_ln_spd(A):
    vals, vecs = np.linalg.eig(A)
    return sum(np.log(vals[k]) * np.outer(vecs[:, k], vecs[:, k]) for k in range(3)).real


def _invariants(T):
    return np.array([np.trace(T), 0.5 * (np.trace(T) ** 2 - np.trace(T @ T)), np.linalg.det(T)])


# --------------------------------------------------------------------------
# Device harness.
# --------------------------------------------------------------------------
_F_in = None
_Ft_in = None
_bet_in = None
_ept_in = None
_P_out = None
_A_out = None
_be_out = None
_sc_out = None

_BLOCKS = {}
_KERNELS = {}


@pytest.fixture(scope="module", autouse=True)
def init_taichi():
    init_cpu_f64_cfg_off()
    global _F_in, _Ft_in, _bet_in, _ept_in, _P_out, _A_out, _be_out, _sc_out
    _F_in = ti.Matrix.field(3, 3, ti.f64, shape=())
    _Ft_in = ti.Matrix.field(3, 3, ti.f64, shape=())
    _bet_in = ti.Matrix.field(3, 3, ti.f64, shape=())
    _ept_in = ti.field(ti.f64, shape=())
    _P_out = ti.field(ti.f64, shape=(3, 3))
    _A_out = ti.field(ti.f64, shape=81)
    _be_out = ti.field(ti.f64, shape=(3, 3))
    _sc_out = ti.field(ti.f64, shape=16)
    yield
    _BLOCKS.clear()
    _KERNELS.clear()
    gc.collect()
    ti.reset()


class _Card:
    """One Yld coefficient card of a shared block.

    The brick reads the criterion row from a field, so the shipped, asym, swap
    and c44hi cards of one (criterion, backend) share ONE compiled kernel;
    ``_run`` writes the card's row before every launch.
    """

    def __init__(self, block, coefficients):
        self.block = block
        self.coefficients = coefficients

    @property
    def criterion(self):
        return self.block.criterion

    def apply(self):
        exponent = self.block.criterion.params.exponent
        self.block.set_criterion_params((exponent, *self.coefficients))
        return self.block


def _block(name, kind="shipped", *, backend=None):
    key = (name, backend)
    if key not in _BLOCKS:
        _BLOCKS[key] = _make_block(_criterion(name, kind, backend=backend))
    return _Card(_BLOCKS[key], _card(name, kind)[1])


def _j2_block():
    if "__j2__" not in _BLOCKS:
        _BLOCKS["__j2__"] = _make_block(J2Criterion())
    return _BLOCKS["__j2__"]


def _kernel(block):
    kernel = _KERNELS.get(id(block))
    if kernel is None:

        @ti.kernel
        def kernel():
            # One offloaded task: a top-level call of the block entry would split its inner loops
            # into separate tasks with misaligned tensor temporaries on CUDA (#934, L497).
            for _ in range(1):
                state = block.state_type(
                    F=_F_in[None],
                    F_t=_Ft_in[None],
                    be_t=_bet_in[None],
                    ep_t=_ept_in[None],
                    dt=1.0,
                    temperature=0.0,
                    yield_scale=1.0,
                )
                P, dPdF, be, ep, tau, dgamma, _iters, conv, plastic = (
                    block.eval_pk1_state_diagnostics(state, 0.0)
                )
                for i, j in ti.ndrange(3, 3):
                    _P_out[i, j] = P[i, j]
                    _be_out[i, j] = be[i, j]
                for n in range(81):
                    _A_out[n] = dPdF[n]
                _sc_out[0] = ep
                _sc_out[1] = dgamma
                _sc_out[3] = 1.0 if conv else 0.0
                _sc_out[4] = 1.0 if plastic else 0.0
                for i in ti.static(range(6)):
                    _sc_out[5 + i] = tau[_SYM[i][0], _SYM[i][1]]

        _KERNELS[id(block)] = kernel
    return kernel


def _run(block, F, F_t, be_t, ep_t):
    _F_in[None] = F
    _Ft_in[None] = F_t
    _bet_in[None] = be_t
    _ept_in[None] = float(ep_t)
    _kernel(block.apply() if isinstance(block, _Card) else block)()
    sc = _sc_out.to_numpy()
    return {
        "P": _P_out.to_numpy(),
        "A": _A_out.to_numpy().reshape(3, 3, 3, 3),
        "be": _be_out.to_numpy(),
        "ep": float(sc[0]),
        "dgamma": float(sc[1]),
        "converged": bool(sc[3] == 1.0),
        "plastic": bool(sc[4] == 1.0),
        "tau": _v2t(sc[5:11]),
    }


def _history_fixed_fd(block, F, F_t, be_t, ep_t):
    step = _FD_STEP * max(float(np.max(np.abs(F))), 1.0)
    derivative = np.zeros((3, 3, 3, 3))
    for k in range(3):
        for l in range(3):
            plus = F.copy()
            minus = F.copy()
            plus[k, l] += step
            minus[k, l] -= step
            up = _run(block, plus, F_t, be_t, ep_t)["P"]
            down = _run(block, minus, F_t, be_t, ep_t)["P"]
            derivative[:, :, k, l] = (up - down) / (2.0 * step)
    return derivative


class TestYldHenckyComposition:
    @pytest.mark.parametrize("criterion_name", _CRITERIA)
    def test_log_strain_associative_builds_the_hencky_block_with_the_yld_criterion(
        self, criterion_name
    ):

        exponent, coeffs = _SHIPPED[criterion_name]
        law = build_material(
            {
                "id": 1,
                "HyperElastic": {
                    "model": "log_strain_associative",
                    "K": _K,
                    "mu": _MU,
                    "Criterion": {
                        "model": criterion_name,
                        "exponent": exponent,
                        "coefficients": coeffs,
                    },
                    "Plastic": {
                        "type": "PowerLawModel",
                        "sigma0": 200.0,
                        "eps0": 1.0e-3,
                        "n": 0.1,
                        "edot0": 1.0,
                        "m": 0.0,
                        "k": 0.0,
                        "T_melt": 1800.0,
                    },
                },
            }
        )
        assert type(law) is HenckyAssociativePlasticityBlock
        assert type(law.criterion) is _CRIT_CLASS[criterion_name]
        assert law.criterion.name == criterion_name

    @pytest.mark.parametrize("criterion_name", _CRITERIA)
    def test_criterion_receives_kirchhoff_stress_and_no_orientation_argument(self, criterion_name):
        block = _block(criterion_name)
        F = _F_PROBE
        assert abs(np.linalg.det(F) - 1.0) > 0.05
        result = _run(block, F, _I, _I, 0.0)
        assert result["plastic"] and result["converged"]

        tau = result["tau"]
        tau_from_be = np.einsum("ijkl,kl->ij", _cbar(), _np_ln_spd(result["be"]))
        assert _rel(tau, tau_from_be) < _EXACT, "criterion stress is not tau=Cbar:ln(be)"

        # On the yield surface (the criterion was evaluated on the Kirchhoff tau).
        sigma_y = _TAUY0 + _H * result["ep"]
        q_tau = _EQ_STRESS[criterion_name](_t2v(tau))
        assert abs(q_tau - sigma_y) < 1.0e-8 * max(sigma_y, 1.0)

        # Wrong-measure discriminators (both must bite at |det F - 1| > 0.05).
        J = np.linalg.det(F)
        Finv = np.linalg.inv(F)
        cauchy = tau / J
        pk2 = Finv @ tau @ Finv.T
        assert float(np.max(np.abs(tau - cauchy))) > 1.0e-3
        assert float(np.max(np.abs(tau - pk2))) > 1.0e-3
        # Feeding Cauchy or PK2 to the criterion would move it well off the yield
        # surface -- >1% relative to sigma_y (the GooseFFT stress scale is ~1e-2,
        # so an absolute 1e-3 margin would be scale-dependent; the relative gap is
        # the scale-invariant statement that the wrong measure is not conjugate).
        assert abs(_EQ_STRESS[criterion_name](_t2v(cauchy)) - sigma_y) / sigma_y > 1.0e-2
        assert abs(_EQ_STRESS[criterion_name](_t2v(pk2)) - sigma_y) / sigma_y > 1.0e-2

    @pytest.mark.parametrize("criterion_name", _CRITERIA)
    def test_selected_derivative_backend_is_the_one_the_composition_uses(self, criterion_name):
        default_block = _block(criterion_name)
        assert default_block.criterion.derivative_backend == _DEFAULT_BACKEND[criterion_name]

        alt_block = _block(criterion_name, backend=_ALT_BACKEND[criterion_name])
        assert alt_block.criterion.derivative_backend == _ALT_BACKEND[criterion_name]

        F = np.array([[1.12, 0.06, -0.02], [-0.03, 0.97, 0.04], [0.015, -0.01, 1.05]])
        default = _run(default_block, F, _I, _I, 0.0)
        alt = _run(alt_block, F, _I, _I, 0.0)
        assert default["converged"] and alt["converged"]
        assert default["plastic"] and alt["plastic"]
        margin = max(
            _rel(alt["tau"], default["tau"]),
            _rel(alt["be"], default["be"]),
            abs(alt["ep"] - default["ep"]) / max(default["ep"], 1e-300),
        )
        assert margin < _CROSS_BACKEND, margin

    @pytest.mark.parametrize("criterion_name", _CRITERIA)
    def test_cp55_xz_and_cp66_yz_mapping_is_applied_and_a_swap_is_detected(self, criterion_name):
        for group in _ASYM_GROUPS[criterion_name]:
            assert group[7] != group[8]  # c55 (xz) != c66 (yz)

        block = _block(criterion_name, "asym")
        F_xz = _I.copy()
        F_xz[0, 2] = 0.14
        F_yz = _I.copy()
        F_yz[1, 2] = 0.14
        xz = _run(block, F_xz, _I, _I, 0.0)
        yz = _run(block, F_yz, _I, _I, 0.0)
        assert xz["plastic"] and yz["plastic"] and xz["converged"] and yz["converged"]
        stress_gap = _rel(xz["tau"], yz["tau"])
        dgamma_gap = abs(xz["dgamma"] - yz["dgamma"]) / max(yz["dgamma"], 1e-300)
        assert stress_gap > 1.0e-2, stress_gap
        assert dgamma_gap > 1.0e-2, dgamma_gap

        swap = _block(criterion_name, "swap")
        swapped = _run(swap, F_xz, _I, _I, 0.0)
        swap_gap = _rel(swapped["tau"], xz["tau"])
        assert swap_gap > 1.0e-2, swap_gap

    @pytest.mark.parametrize("criterion_name", _CRITERIA)
    def test_silent_collapse_to_j2_is_detected_by_an_explicit_anisotropy_margin(
        self, criterion_name
    ):

        block = _block(criterion_name)
        j2 = _j2_block()
        F = np.array([[1.02, 0.11, 0.07], [0.05, 1.0, 0.09], [0.06, 0.04, 1.02]])
        yld = _run(block, F, _I, _I, 0.0)
        ref = _run(j2, F, _I, _I, 0.0)
        assert yld["plastic"] and ref["plastic"]
        assert yld["converged"] and ref["converged"]
        stress_margin = _rel(yld["tau"], ref["tau"])
        dgamma_margin = abs(yld["dgamma"] - ref["dgamma"]) / max(ref["dgamma"], 1e-300)
        ep_margin = abs(yld["ep"] - ref["ep"]) / max(ref["ep"], 1e-300)
        tangent_margin = _rel(yld["A"], ref["A"])
        assert stress_margin > 1.0e-2, stress_margin
        assert dgamma_margin > 1.0e-3, dgamma_margin
        assert ep_margin > 1.0e-3, ep_margin
        assert tangent_margin > 1.0e-3, tangent_margin

    @pytest.mark.parametrize("criterion_name", _CRITERIA)
    def test_external_material_frame_rotation_changes_the_yield_response(self, criterion_name):
        block = _block(criterion_name)
        R = R_from_axis_angle([0.3, 1.0, -0.6], 0.9)
        F = _F_PROBE
        base = _run(block, F, _I, _I, 0.0)
        assert base["plastic"] and base["converged"]

        # (a) frame-consistent reference rotation reproduces the answer.
        consistent = _run(block, F @ R.T, _I @ R.T, _I, 0.0)
        assert _rel(consistent["tau"], base["tau"]) < _EXACT
        assert _rel(consistent["be"], base["be"]) < _EXACT
        assert abs(consistent["ep"] - base["ep"]) < _EXACT * max(base["ep"], 1.0)
        assert abs(consistent["dgamma"] - base["dgamma"]) < _EXACT * max(base["dgamma"], 1.0)

        # (b) a spatial rotation of the frame changes the response.  The shipped
        # Yld cards are only mildly anisotropic, so ep (most sensitive near yield)
        # is the discriminating channel; the converged stress moves less.
        Q = R_from_axis_angle([0.2, -0.7, 0.5], 1.1)
        moved = _run(block, Q @ F, Q @ _I, Q @ _I @ Q.T, 0.0)
        ep_gap = abs(moved["ep"] - base["ep"]) / max(base["ep"], 1e-300)
        assert ep_gap > 1.0e-2, ep_gap
        assert abs(moved["dgamma"] - base["dgamma"]) > 1.0e-3

        # (c) directional: on a card whose c44 (xy) is raised relative to c55
        # (xz), the xy shear slot is stiffer, so an xy-dominant step yields EARLIER
        # and -- at a FIXED strain -- accumulates LESS plastic (lower dgamma) than
        # an xz-dominant step, through the whole finite-strain path.
        c44hi = _block(criterion_name, "c44hi")
        gamma = 0.13
        F_xy = _I.copy()
        F_xy[0, 1] = gamma
        F_xz = _I.copy()
        F_xz[0, 2] = gamma
        xy = _run(c44hi, F_xy, _I, _I, 0.0)
        xz = _run(c44hi, F_xz, _I, _I, 0.0)
        assert xy["plastic"] and xz["plastic"]
        assert xy["converged"] and xz["converged"]
        assert xz["dgamma"] - xy["dgamma"] > 1.0e-9, (xy["dgamma"], xz["dgamma"])

    @pytest.mark.parametrize("criterion_name", _CRITERIA)
    def test_objectivity_and_converged_pk_tangent_action_on_one_probe_step(self, criterion_name):
        block = _block(criterion_name)
        Q = R_from_axis_angle([0.2, -0.7, 0.5], 1.1)
        F = np.array([[1.12, 0.06, -0.02], [-0.03, 0.97, 0.04], [0.015, -0.01, 1.05]])
        base_m = _run(block, F, _I, _I, 0.0)
        assert base_m["plastic"] and base_m["converged"]

        # Genuine co-rotated material-orientation route.  The criterion is
        # orientation-free, so the caller performs this Q^T material pull-back.
        co_m = _run(
            block,
            Q.T @ (Q @ F),
            Q.T @ Q,
            Q.T @ (Q @ _I @ Q.T) @ Q,
            0.0,
        )
        assert co_m["plastic"] and co_m["converged"]
        assert _rel(Q.T @ (Q @ F), F) < _EXACT
        assert _rel(Q.T @ Q, _I) < _EXACT
        assert _rel(Q.T @ (Q @ _I @ Q.T) @ Q, _I) < _EXACT
        co_tau = Q @ co_m["tau"] @ Q.T
        co_be = Q @ co_m["be"] @ Q.T
        co_P = Q @ co_m["P"]
        co_A = np.einsum("im,ko,mjol->ijkl", Q, Q, co_m["A"])
        assert float(np.max(np.abs(Q @ base_m["tau"] @ Q.T - base_m["tau"]))) > 1.0e-3
        assert _rel(co_tau, Q @ base_m["tau"] @ Q.T) < _EXACT
        assert _rel(co_be, Q @ base_m["be"] @ Q.T) < _EXACT
        assert _rel(co_P, Q @ base_m["P"]) < _EXACT
        assert (
            _rel(
                np.linalg.inv(Q @ F) @ co_P,
                np.linalg.inv(F) @ base_m["P"],
            )
            < _EXACT
        )
        expected_co_A = np.einsum("im,kn,mjnl->ijkl", Q, Q, base_m["A"])
        assert _rel(co_A, expected_co_A) < _OBJECTIVE_A_TOL
        assert abs(co_m["ep"] - base_m["ep"]) < _EXACT * max(base_m["ep"], 1.0)
        assert abs(co_m["dgamma"] - base_m["dgamma"]) < _EXACT * max(base_m["dgamma"], 1.0)
        q_base = _EQ_STRESS[criterion_name](_t2v(base_m["tau"]))
        q_co = _EQ_STRESS[criterion_name](_t2v(co_m["tau"]))
        assert abs(q_co - q_base) < _EXACT * max(q_base, 1.0)
        for key in ("tau", "be"):
            assert (
                _rel(
                    _invariants({"tau": co_tau, "be": co_be}[key]),
                    _invariants(Q @ base_m[key] @ Q.T),
                )
                < _EXACT
            ), key

        # Frozen anisotropy axes are the non-objective mutant and must not pass.
        frozen = _run(block, Q @ F, Q, Q @ _I @ Q.T, 0.0)
        frozen_ep_gap = abs(frozen["ep"] - base_m["ep"]) / max(base_m["ep"], 1.0e-300)
        frozen_tau_gap = _rel(frozen["tau"], Q @ base_m["tau"] @ Q.T)
        assert frozen_ep_gap > 1.0e-2, frozen_ep_gap
        assert frozen_tau_gap > 1.0e-3, frozen_tau_gap

        # Co-rotated spatial objectivity on accumulated post-yield history.
        direction = np.array([[0.8, 0.35, -0.1], [0.05, -0.4, 0.2], [-0.15, 0.1, 0.3]])
        F0 = _I + 0.06 * direction
        prior = _run(block, F0, _I, _I, 0.0)
        assert prior["plastic"] and prior["converged"]
        be_t, ep_t = prior["be"], prior["ep"]
        assert _rel(be_t, _I) > 1.0e-3 and ep_t > 1.0e-3  # genuinely non-identity
        F1 = _I + 0.12 * direction
        hist_base = _run(block, F1, F0, be_t, ep_t)
        assert hist_base["plastic"] and hist_base["converged"]
        hist_co_m = _run(
            block,
            Q.T @ (Q @ F1),
            Q.T @ (Q @ F0),
            Q.T @ (Q @ be_t @ Q.T) @ Q,
            ep_t,
        )
        assert hist_co_m["plastic"] and hist_co_m["converged"]
        assert _rel(Q @ hist_co_m["tau"] @ Q.T, Q @ hist_base["tau"] @ Q.T) < _EXACT
        assert _rel(Q @ hist_co_m["be"] @ Q.T, Q @ hist_base["be"] @ Q.T) < _EXACT
        assert _rel(Q @ hist_co_m["P"], Q @ hist_base["P"]) < _EXACT
        assert abs(hist_co_m["ep"] - hist_base["ep"]) < _EXACT * max(hist_base["ep"], 1.0)
        assert abs(hist_co_m["dgamma"] - hist_base["dgamma"]) < _EXACT * max(
            hist_base["dgamma"], 1.0
        )
        q_hb = _EQ_STRESS[criterion_name](_t2v(hist_base["tau"]))
        q_hc = _EQ_STRESS[criterion_name](_t2v(hist_co_m["tau"]))
        assert abs(q_hc - q_hb) < _EXACT * max(q_hb, 1.0)
        hist_frozen = _run(block, Q @ F1, Q @ F0, Q @ be_t @ Q.T, ep_t)
        assert abs(hist_frozen["ep"] - hist_base["ep"]) / max(hist_base["ep"], 1.0e-300) > 1.0e-3

        # Converged PK1 tangent action vs history-fixed central FD.
        fd = _history_fixed_fd(block, F, _I, _I, 0.0)
        error = _rel(base_m["A"], fd)
        zero_margin = _rel(np.zeros((3, 3, 3, 3)), fd)
        swap_margin = _rel(np.einsum("jikl->ijkl", base_m["A"]), fd)
        assert error < _FD_TANGENT_TOL[criterion_name], (criterion_name, error)
        assert zero_margin > 1.0e2 * error, (zero_margin, error)
        assert swap_margin > 1.0e2 * error, (swap_margin, error)
