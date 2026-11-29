"""Hill48 ``q`` accuracy under hydrostatic dominance and Hencky stress/tangent entry parity.

Half A drives only ``criterion.value`` (fast).  Half B sweeps 150 admissible
finite-strain states through both Hencky entries and is ``slow``; it is a non-strict
xfail: the two entries' last-bit rounding differs by compilation (backend, optimizer
flags) and the raw-stress contraction in ``Hill48Criterion`` amplifies it.
"""

import math
from fractions import Fraction

import numpy as np
import pytest
import taichi as ti
from _helpers.criterion_rows import criterion_row

from ticonstit.bricks.hencky_anisotropic import HenckyAssociativePlasticityBlock
from ticonstit.criteria import Hill48Criterion, J2Criterion

# GooseFFT demo material -- the same constants as the Hencky block tests.
_K = 0.833
_MU = 0.386
_H = 0.008
_TAUY0 = 0.006

# Hill coefficients (F, G, H, L, M, N).  The first set reproduces J2 exactly; the second
# is genuinely anisotropic.
_J2_COEFFS = (0.5, 0.5, 0.5, 1.5, 1.5, 1.5)
_ANISO_COEFFS = (0.7, 0.45, 0.6, 1.4, 1.2, 1.6)

_I = np.eye(3)
_EPS = float(np.finfo(np.float64).eps)
# The accuracy a non-cancelling implementation of this quadratic form should reach.
_ULP_BUDGET = 64.0 * _EPS


class _Context:
    """Minimal build context: the brick reads only ``ti_type`` off it."""

    def __init__(self, ti_type=ti.f64):
        self.ti_type = ti_type


@ti.data_oriented
class _LinearHardening:
    """Rate- and temperature-free linear isotropic hardening ``R = s0 + h p``."""

    def __init__(self, sigma0, modulus):
        self.sigma0 = float(sigma0)
        self.modulus = float(modulus)

    @ti.func
    def eval_components(self, peeq, edot, temperature, yield_scale):
        value = yield_scale * (self.sigma0 + self.modulus * peeq)
        slope = yield_scale * self.modulus
        zero = peeq - peeq
        one = zero + 1.0
        return value, one, one, slope, zero, zero

    @ti.func
    def static_yield(self, peeq, temperature, yield_scale):
        return (
            yield_scale * (self.sigma0 + self.modulus * peeq),
            yield_scale * self.modulus,
        )

    @ti.func
    def get_dR(self, peeq, yield_scale=1.0):
        return yield_scale * self.modulus

    @ti.func
    def get_dH(self, edot):
        return edot - edot

    @ti.func
    def get_dQ(self, temperature):
        return temperature - temperature


# ==============================================================================
# Exact oracle (Fraction) -- platform-independent.
# ==============================================================================
# ``np.longdouble`` is 64-bit on arm64 macOS, so it buys no headroom over the quantity
# under test.  Every input here is an exactly-representable float64 and the Hill
# quadratic form is products and sums only, so rational arithmetic gives the *exact*
# ``q**2`` on every platform.


def _hill_q2_exact(sigma, coeffs):
    """Exact ``q**2 = sigma : P : sigma`` in rational arithmetic, term for term as shipped."""

    s = [Fraction(float(v)) for v in sigma]
    F, G, H, L, M, N = (Fraction(float(c)) for c in coeffs)
    metric = [
        G * (s[0] - s[2]) + H * (s[0] - s[1]),
        F * (s[1] - s[2]) + H * (s[1] - s[0]),
        G * (s[2] - s[0]) + F * (s[2] - s[1]),
        N * s[3],
        M * s[4],
        L * s[5],
    ]
    q2 = sum(s[i] * metric[i] for i in range(6))
    q2 += sum(s[i] * metric[i] for i in range(3, 6))
    return q2


def _hill_q_reference(sigma, coeffs):
    """Correctly-rounded ``q`` from the exact ``q**2`` (error below 1 ulp)."""

    return math.sqrt(float(_hill_q2_exact(sigma, coeffs)))


# A fixed, fully triaxial traceless deviator with shear in all three planes.
_DEVIATOR = np.array([0.011, -0.004, -0.007, 0.005, -0.003, 0.002])
# Hydrostatic offsets driving r = ||sigma||_inf / q from roughly 1 up to several hundred.
_PRESSURES = (0.0, 0.05, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0)


def _hydrostatic_family(deviator=_DEVIATOR, pressures=_PRESSURES):
    """Return ``sigma = s + p*1`` for each ``p``; the true ``q`` is constant across it."""

    states = []
    for p in pressures:
        sigma = np.array(deviator, dtype=float)
        sigma[:3] += float(p)
        states.append(sigma)
    return states


# ==============================================================================
# Half A -- criterion-level accuracy
# ==============================================================================
_HILL_ANISO = Hill48Criterion(_ANISO_COEFFS, ti.f64)
_HILL_EXACT_J2 = Hill48Criterion(_J2_COEFFS, ti.f64)
_J2 = J2Criterion()


@ti.kernel
def _evaluate_q(
    sigma_in: ti.types.ndarray(dtype=ti.f64, ndim=1),
    out: ti.types.ndarray(dtype=ti.f64, ndim=1),
):
    """Shipping ``value`` entries only -- no re-implementation of the criterion."""

    sigma = ti.Vector([sigma_in[i] for i in ti.static(range(6))])
    out[0] = _HILL_ANISO.value(sigma, 0.0, criterion_row(_HILL_ANISO))
    out[1] = _HILL_EXACT_J2.value(sigma, 0.0, criterion_row(_HILL_EXACT_J2))
    out[2] = _J2.value(sigma, 0.0, criterion_row(_J2))


def _device_q(sigma):
    """Return ``(hill_anisotropic, hill_exact_j2, j2)`` for one stress state."""

    sigma_in = np.ascontiguousarray(np.asarray(sigma, dtype=np.float64))
    out = np.zeros(3, dtype=np.float64)
    _evaluate_q(sigma_in, out)
    return float(out[0]), float(out[1]), float(out[2])


class TestHill48CancellationFloor:
    """Round-off floor of the Hill48 equivalent stress."""

    def test_cancellation_error_is_independent_of_hydrostatic_dominance(self):
        """``q`` stays within 64 ulp of the exact value however hydrostatic ``sigma`` is."""

        rows = []
        for sigma in _hydrostatic_family():
            q_ref = _hill_q_reference(sigma, _ANISO_COEFFS)
            q_dev = _device_q(sigma)[0]
            r = float(np.max(np.abs(sigma))) / q_ref
            rel_err = abs(q_dev - q_ref) / q_ref
            rows.append((r, rel_err))

        worst_r, worst_err = max(rows, key=lambda row: row[1])
        assert worst_err <= _ULP_BUDGET, (
            f"q relative error {worst_err:.6e} at r={worst_r:.6e} exceeds 64*eps; "
            "the error is set by hydrostatic dominance, not by the deviator"
        )

    def test_j2_criterion_is_the_control_and_does_not_cancel(self):
        """``J2Criterion`` (deviator first) reproduces the exact-J2 Hill ``q`` within 64 ulp."""

        worst_j2 = 0.0
        for sigma in _hydrostatic_family():
            q_ref = _hill_q_reference(sigma, _J2_COEFFS)
            _aniso, _q_hill, q_j2 = _device_q(sigma)
            worst_j2 = max(worst_j2, abs(q_j2 - q_ref) / q_ref)
        assert worst_j2 <= _ULP_BUDGET, f"J2 q relative error {worst_j2:.6e} exceeds 64*eps"


# ==============================================================================
# Half B -- the 150-state population parity sweep
# ==============================================================================
# 150 pseudo-random smooth admissible finite-strain states:
# F = I + U(-0.06, 0.06)^{3x3}, rejected unless 0.5 < det F < 2.0, seed 20260805.
_PARITY_SEED = 20260805
_PARITY_COUNT = 150


def _parity_states(seed=_PARITY_SEED, count=_PARITY_COUNT):
    """Return ``count`` accepted deformation gradients from the population generator."""

    rng = np.random.default_rng(seed)
    states = []
    while len(states) < count:
        F = _I + rng.uniform(-0.06, 0.06, size=(3, 3))
        if 0.5 < float(np.linalg.det(F)) < 2.0:
            states.append(F)
    return states


def _make_block(coeffs, scale):
    """Hencky block on the GooseFFT card, with every stress-dimensioned input scaled.

    ``scale = 1.0`` is the Pa card and ``scale = 1.0e-6`` the MPa card -- identical
    physics, different unit system.
    """

    return HenckyAssociativePlasticityBlock(
        model_config={
            "model": "HenckyAssociativePlasticity",
            "K": _K * scale,
            "mu": _MU * scale,
            "stress_measure": "pk1",
            "max_iter": 60,
            # The LogStrainHill wrapper's shipping local tolerance; NOT widened.
            "rel_tol": 1.0e-14,
            "abs_tol": 1.0e-14,
        },
        criterion=Hill48Criterion(coeffs),
        hardening=_LinearHardening(_TAUY0 * scale, _H * scale),
        context=_Context(ti.f64),
    )


_PARITY_FIELDS = {}


def _parity_harness():
    """Allocate the shared IO fields lazily, i.e. after the runtime exists."""

    fields = _PARITY_FIELDS.get("fields")
    if fields is None:
        fields = {
            "F": ti.Matrix.field(3, 3, ti.f64, shape=()),
            "Ft": ti.Matrix.field(3, 3, ti.f64, shape=()),
            "bet": ti.Matrix.field(3, 3, ti.f64, shape=()),
            "ept": ti.field(ti.f64, shape=()),
            "out": ti.field(ti.f64, shape=4),
        }
        _PARITY_FIELDS["fields"] = fields
    return fields


def _entry_kernels(block):
    """Separate stress-only and full-tangent kernels, as compiled in production."""

    f = _parity_harness()
    F_in, Ft_in, bet_in, ept_in, out = f["F"], f["Ft"], f["bet"], f["ept"], f["out"]

    @ti.kernel
    def stress_kernel():
        # One offloaded task: a top-level call of the block entry would split its inner loops
        # into separate tasks with misaligned tensor temporaries on CUDA (#934, L497).
        for _ in range(1):
            state = block.state_type(
                F=F_in[None],
                F_t=Ft_in[None],
                be_t=bet_in[None],
                ep_t=ept_in[None],
                dt=1.0,
                temperature=0.0,
                yield_scale=1.0,
            )
            _P, _be, ep = block.eval_pk1_stress_state(state, 0.0)
            out[0] = ep

    @ti.kernel
    def diagnostics_kernel():
        # One offloaded task: a top-level call of the block entry would split its inner loops
        # into separate tasks with misaligned tensor temporaries on CUDA (#934, L497).
        for _ in range(1):
            state = block.state_type(
                F=F_in[None],
                F_t=Ft_in[None],
                be_t=bet_in[None],
                ep_t=ept_in[None],
                dt=1.0,
                temperature=0.0,
                yield_scale=1.0,
            )
            (
                _P,
                _dPdF,
                _be,
                ep,
                _tau,
                _dgamma,
                _iterations,
                converged,
                _plastic,
            ) = block.eval_pk1_state_diagnostics(state, 0.0)
            out[1] = ep
            out[2] = 1.0 if converged else 0.0

    return stress_kernel, diagnostics_kernel


def _sweep_entry_parity(block):
    """Return per-state ``(ep_stress, ep_diagnostics, diagnostics_converged)`` rows."""

    f = _parity_harness()
    stress_kernel, diagnostics_kernel = _entry_kernels(block)
    rows = []
    for F in _parity_states():
        f["F"][None] = F
        f["Ft"][None] = _I
        f["bet"][None] = _I
        f["ept"][None] = 0.0
        stress_kernel()
        diagnostics_kernel()
        rows.append((float(f["out"][0]), float(f["out"][1]), float(f["out"][2])))
    return rows


@pytest.mark.slow
@pytest.mark.parametrize("units", ("Pa", "MPa"))
@pytest.mark.parametrize("card", ("exact_j2", "aniso"))
# Non-strict: whether the two entries round alike is a property of the compilation, not of
# the physics. Default optimizer: 22-32 of 150 states differ (measured at e8716302) and all
# four cards xfail on x64 and CUDA. With TI_ADVANCED_OPTIMIZATION=0
# and TI_CFG_OPTIMIZATION=0, CUDA commits identical ep on all four cards (XPASS)
# while x64 under the same flags still xfails.
@pytest.mark.xfail(
    strict=False,
    reason=(
        "The stress-only and full-tangent entries are two compiled kernels that keep "
        "different live parts of one inlined return map, so they round differently; the "
        "raw-stress contraction in Hill48Criterion amplifies that last-bit difference near "
        "hydrostatic dominance and part of the population commits a different ep. Whether "
        "the two kernels round alike depends on the backend and the optimizer flags."
    ),
)
def test_entry_parity_over_the_population(card, units):
    """Both public Hencky entries commit the same ``ep`` on every admissible state."""

    coeffs = _J2_COEFFS if card == "exact_j2" else _ANISO_COEFFS
    scale = 1.0 if units == "Pa" else 1.0e-6
    rows = _sweep_entry_parity(_make_block(coeffs, scale))

    divergent = []
    catastrophic = []
    worst = 0.0
    for index, (ep_stress, ep_diag, converged) in enumerate(rows):
        if ep_stress != ep_diag:
            divergent.append(index)
            span = max(abs(ep_stress), abs(ep_diag), 1.0e-300)
            worst = max(worst, abs(ep_stress - ep_diag) / span)
            if (ep_stress == 0.0) != (ep_diag == 0.0):
                catastrophic.append((index, ep_stress, ep_diag, converged))

    tag = f"{card}/{units}"

    assert not divergent, (
        f"{len(divergent)}/{len(rows)} states commit a different ep between "
        f"eval_pk1_stress_state and eval_pk1_state_diagnostics on the {tag} card "
        f"({len(catastrophic)} catastrophic); worst relative difference {worst:.6e}"
    )
