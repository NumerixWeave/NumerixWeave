"""Generic finite-strain Hencky associative plasticity brick (``HenckyAssociativePlasticityBlock``).

Criteria see the Kirchhoff stress ``tau`` (conjugate to ``ln b_e``), raw tensorial Voigt order;
``tau = C_bar : ln b_e`` with ``C_bar = C4e/2`` and plastic increment ``2 dgamma n`` (J2 limit =
``LogStrainJ2``). Reuses the small-strain local-system seams (INV-IMP-4). Flagless entries return a
finite placeholder on rejection: use ``eval_pk1_state_diagnostics`` and gate on ``converged``.
"""

# No ``from __future__ import annotations``: it breaks ``ti.template()`` parameters.
from collections.abc import Mapping
from numbers import Real

import numpy as np
import taichi as ti

from ticonstit.criteria import (
    is_scalar_placeholder,
    make_criterion_param_field,
    validate_criterion_type,
)
from ticonstit.registry import LawSpec, register

from .. import _nw_engine
from ..utils.exact_zero import exact_zero_like
from ..utils.math_utils import R4
from ..utils.tensor_spectral import (
    I4rt,
    I4s,
    _idx,
    _select_spectral_path,
    dlog_spd,
    spd_exp,
    spd_exp_nw,
    spd_log,
    spd_log_dlog_nw,
    spd_log_nw,
    use_native_spectral,
    voigt6_to_r4,
)

# Private sibling seams composed, not re-implemented (INV-IMP-4).
from .anisotropic_plasticity import (
    _algorithmic_tangent,
    _assemble_local_residual,
    _assemble_local_system,
    _coupled_return,
    _criterion_value,
    _criterion_value_grad,
    _max_abs6,
    _numpy_float_dtype,
    _require_hardening_derivatives,
    _require_piecewise_peeq_surface,
    _scaled_residual_norm,
    build_raw_voigt_elastic_matrix,
    convergence_tolerance_floor,
    default_convergence_tolerances,
    raw_voigt_metric,
)
from .behaviour_contracts import (
    FINITE_STRAIN_BEHAVIOUR_CONTRACT,
    BehaviourCompatibility,
    component_name,
)
from .runtime_hardening import BAKED, runtime_hardening

# Raw tensorial Voigt order (xx, yy, zz, xy, xz, yz).
_SYM = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))

# Same criterion set as the small-strain block; see lesson L086
_FINITE_STRAIN_CRITERIA = frozenset({"j2", "hill48", "yld2004_18p", "yld2011_27p", "nixon_j2j3"})

# Orientation is applied outside the law; a material-frame criterion must not own it.
_ORIENTATION_STATE = ("orientation", "orientation_matrix", "rotation_matrix")

_MAX_NEWTON_ITERATIONS = 128
_MAX_LINE_SEARCH_STEPS = 64

# Former opt-in switches; the constants and the hardening row are always runtime now.
_RETIRED_OPTIONS = ("runtime_constants", "runtime_hardening")

# Kinematic admissibility band: ``spd_log`` clamps eigenvalues, so a near-singular F would
# "converge" while ``F.inverse()`` overflows; non-finite input and det F outside the band
# (incl. det F <= 0) are rejected up front. A plausibility screen, NOT a finiteness proof:
# ``sym_eig3`` defects (ulp-missed isotropy, e.g. F = 1.01 I; spectra spanning 1e12) still give
# NaN inside it (issue #769), so the postcondition in ``eval_pk1_state_diagnostics`` is load-bearing.
_MIN_DET_F = 1.0e-8
_MAX_DET_F = 1.0e8
# Input screen: F, F_t and be_t are dimensionless.
_MAX_ABS_ENTRY = 1.0e15

# Output finiteness bound for dimensional quantities (unit-agnostic). 1e30, not 1e300: a bare
# literal is default_fp, and under f32 1e300 is inf, so ``|inf| <= 1e300`` would pass.
# see lesson L124
_MAX_ABS_OUTPUT = 1.0e30


# Round-off that the certificate allows on top of the solver tolerance, in units of eps times the
# condition numbers named in ``_certify``. Measured over elastic and plastic states with steps of up
# to 10 %, stretches of up to 30 and J2 and Hill criteria: at most 18 for the residuals and the
# elastic strain, and at most 4.4 for a trial state that is evaluated a second time.
_CERT_ROUND_OFF = 32.0
_CERT_TRIAL_ROUND_OFF = 6.0
# No state is accepted with an allowance above this share of its stress scale, however
# ill-conditioned F is.
_MAX_CERT_ROUND_OFF = 1.0e-3


# Reason bits (OR-mask) of ``certify_pk1_stress_state``, a pure algebraic check of a candidate
# (no Newton iteration); callers print them in rejection messages.
CERT_OK = 0
# Kinematics inadmissible, or a non-finite candidate stress/history entry.
CERT_NONFINITE = 1
# Structural violation: candidate ``τ``/``be`` not symmetric, or ``be`` not SPD.
CERT_STRUCTURE = 2
# dgamma = ep_c - ep_t < 0, or a frozen-segment ceiling overrun.
CERT_HISTORY = 4
# Plastic stress residual ``R_τ = τ − τ^tr + 2Δγ C̄ n`` above tolerance.
CERT_STRESS_RESIDUAL = 8
# Yield residual; for an elastic candidate, the trial gate ``q(tau^tr) - sigma_y > tol``.
CERT_YIELD_RESIDUAL = 16
# Objective history relation ``be ≠ exp(ln be^tr − 2Δγ n)`` above tolerance.
CERT_FLOW_HISTORY = 32
# Elastic candidate that does not reproduce the elastic trial stress.
CERT_ELASTIC_MISMATCH = 64

# Slot names of the 8-entry certificate metric vector.
CERT_METRIC_NAMES = (
    "plastic",
    "dgamma",
    "stress_residual",
    "yield_residual",
    "history_error",
    "be_leading_minor2",
    "be_determinant",
    "gate_margin",
)


@ti.func
def _condition_squared(F, Finv):
    """``(|F| |F^-1| / 3)^2`` in the Frobenius norm: 1 for a rotation, about the rounding of ``F S F^T``."""

    return F.norm_sqr() * Finv.norm_sqr() / 9.0


# GooseFFT 4-tensor contractions on the flat R4 layout. Free indices stay dynamic ndrange
# loops: a fully static 81-iteration unroll blows up WholeKernelCSE compile time.
@ti.func
def _dot42(A, B):
    """GooseFFT ``dot42(A4, B2) = A_ijkl B_lm -> ijkm`` (R4)."""

    C = R4(0.0)
    for i, j, k, m in ti.ndrange(3, 3, 3, 3):
        s = 0.0
        for l in ti.static(range(3)):
            s += A[_idx(i, j, k, l)] * B[l, m]
        C[_idx(i, j, k, m)] = s
    return C


@ti.func
def _dot24(A, B):
    """GooseFFT ``dot24(A2, B4) = A_ij B_jkmn -> ikmn`` (R4)."""

    C = R4(0.0)
    for i, k, m, n in ti.ndrange(3, 3, 3, 3):
        s = 0.0
        for j in ti.static(range(3)):
            s += A[i, j] * B[_idx(j, k, m, n)]
        C[_idx(i, k, m, n)] = s
    return C


@ti.func
def _ddot44(A, B):
    """GooseFFT ``ddot44(A4, B4) = A_ijkl B_lkmn -> ijmn`` (R4)."""

    C = R4(0.0)
    for i, j, m, n in ti.ndrange(3, 3, 3, 3):
        s = 0.0
        for k in ti.static(range(3)):
            for l in ti.static(range(3)):
                s += A[_idx(i, j, k, l)] * B[_idx(l, k, m, n)]
        C[_idx(i, j, m, n)] = s
    return C


# PK1 tangent chain on the NW_Engine inline tensor helpers (``ti.nw.tensors``).
#
# The default on the engine in f64 on x64, arm64 and CUDA. It replaces only the 4th-order
# algebra of ``_tangent_from_converged`` (from the converged 6x6 operator to ``dP/dF``); the local
# solve, the trial log derivative and the spectral switch above are untouched, so the two
# switches combine freely. Same tangent to rounding: the helpers sum in a different order.
# Measured on one GB10 in f64 only: faster warm and a slightly shorter first launch on CUDA
# and on the CPU; not yet run on an A100 or on x86_64.
HENCKY_TANGENT_CHAIN_OPERATIONS = (
    "tensors.voigt_to_mandel",
    "tensors.flat81_to_t4",
    "tensors.t4_to_flat81",
    "tensors.tensor4_compose",
    "tensors.tensor4_mode",
)

# (operation, dtype, backend) triples that take the native path by default: f64 (the ``R4``
# layout of the chain) on x64, arm64 and CUDA.
HENCKY_TANGENT_CHAIN_QUALIFIED = frozenset(
    (operation, "f64", arch)
    for operation in HENCKY_TANGENT_CHAIN_OPERATIONS
    for arch in ("x64", "arm64", "cuda")
)

# Capabilities version the chain is written against (the inline helpers and mixed layouts).
HENCKY_TANGENT_CHAIN_MIN_CAPABILITIES_VERSION = 19


def tangent_chain_selected_path(dtype=ti.f64) -> str:
    """``"native"`` when every operation of ``HENCKY_TANGENT_CHAIN_OPERATIONS`` takes the
    native path, else ``"reference"``.

    Call it while the kernel is compiled: the choice is fixed per compilation. The chain
    computes in f64 (the ``R4`` layout), so ``dtype`` is f64. An engine older than
    ``HENCKY_TANGENT_CHAIN_MIN_CAPABILITIES_VERSION`` takes the reference, and raises
    ``RuntimeError`` when the native path is forced. Independent of
    ``tensor_spectral.spectral_selected_path`` except under a global path override.
    """
    return _select_spectral_path(
        HENCKY_TANGENT_CHAIN_OPERATIONS,
        HENCKY_TANGENT_CHAIN_QUALIFIED,
        dtype,
        "Hencky tangent chain helpers",
        min_version=HENCKY_TANGENT_CHAIN_MIN_CAPABILITIES_VERSION,
    )


def use_native_tangent_chain() -> bool:
    """Compile-time switch of the Hencky PK1 tangent chain (see
    :func:`tangent_chain_selected_path`)."""
    return tangent_chain_selected_path(ti.f64) == _nw_engine.NATIVE


@ti.func
def _pk1_tangent_chain_nw(Cep6, dlnbe4_s, be_s, tau, Finv) -> R4:
    """``dP/dF`` (R4) of ``_tangent_from_converged`` on ``ti.nw.tensors``, in f64.

    ``K = C4ep : dlog(be^tr) : 2 I4s be^tr - I4rt tau`` and ``K = F^-1 K F^-T`` as 9x9 ``T4``
    values (``M[3i+j, 3k+l] = K[i,j,k,l]``), then ``dP_ij/dF_kl = K[j, i, k, l]``.

    - ``voigt_to_mandel`` then ``mandel_to_t4`` gives ``voigt6_to_r4`` of the raw tensorial
      Voigt operator, including the half weight on its shear columns.
    - Mode products on leg 3 with a transposed matrix are the ``_dot42`` right products.
    - ``_ddot44`` contracts with the right pair reversed; ``tensor4_compose`` does not. The
      two agree here because each right operand (``2 I4s be^tr`` and the product it enters)
      is symmetric in that pair through ``I4s`` or ``C4ep``, also for a non-symmetric ``F``.
    - The two-sided push is a mode product with ``F^-1`` on legs 0 and 3.
    """
    C4ep = ti.nw.tensors.mandel_to_t4(ti.nw.tensors.voigt_to_mandel(ti.cast(Cep6, ti.f64)))
    D = ti.nw.tensors.flat81_to_t4(dlnbe4_s)
    dbe = 2.0 * ti.nw.tensors.tensor4_mode(
        ti.nw.tensors.sym_projector_t4(ti.f64), ti.cast(be_s, ti.f64).transpose(), 3
    )
    K = ti.nw.tensors.tensor4_compose(C4ep, ti.nw.tensors.tensor4_compose(D, dbe))
    K = K - ti.nw.tensors.tensor4_mode(
        ti.nw.tensors.identity_t4(ti.f64), ti.cast(tau, ti.f64).transpose(), 3
    )
    Finv64 = ti.cast(Finv, ti.f64)
    K = ti.nw.tensors.tensor4_mode(ti.nw.tensors.tensor4_mode(K, Finv64, 0), Finv64, 3)
    dPdF = R4(0.0)
    for i, j in ti.static(ti.ndrange(3, 3)):
        for c in ti.static(range(9)):
            dPdF[27 * i + 9 * j + c] = K[3 * j + i, c]
    return dPdF


def isotropic_hencky_raw_voigt_matrix(K: float, mu: float):
    """Raw tensorial Voigt operator of ``C4e = K II + 2 mu (I4s - II/3)`` (shear diagonal 2 mu)."""

    raw = np.zeros((6, 6), dtype=float)
    raw[:3, :3] = K - 2.0 * mu / 3.0
    for i in range(3):
        raw[i, i] += 2.0 * mu
        raw[3 + i, 3 + i] = 2.0 * mu
    return raw


class _IsotropicHenckyElastic:
    """Isotropic Hencky elastic carrier with ``raw_voigt_matrix`` (anisotropy lives in the criterion)."""

    def __init__(self, K: float, mu: float) -> None:
        self.K = float(K)
        self.mu = float(mu)

    def raw_voigt_matrix(self):
        return isotropic_hencky_raw_voigt_matrix(self.K, self.mu)


def _positive_float(config, key: str, *, allow_zero: bool = False) -> float:
    """Read a strictly positive (or non-negative) real from ``model_config``."""

    if key not in config or config[key] is None:
        raise ValueError(
            f"HenckyAssociativePlasticity requires {key!r} in model_config "
            "(the elastic constants travel inside the model configuration)."
        )
    value = config[key]
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"HenckyAssociativePlasticity {key!r} must be a real number.")
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"HenckyAssociativePlasticity {key!r} must be finite.")
    if value < 0.0 or (value == 0.0 and not allow_zero):
        bound = "non-negative" if allow_zero else "positive"
        raise ValueError(f"HenckyAssociativePlasticity {key!r} must be {bound}.")
    return value


@ti.data_oriented
class HenckyAssociativePlasticityBlock:
    """Registered generic finite-strain Hencky associative plasticity brick.

    Stateless: entries are pure functions of ``(F, F_t, be_t, ep_t)`` plus rate/temperature; the
    caller owns ``be``/``ep``. ``model_config``: ``K``, ``mu`` (> 0), ``stress_measure`` (``pk1``
    default / ``pk2``), optional Newton controls; other keys are ignored (the whole
    ``HyperElastic`` block is forwarded), except the retired ``runtime_constants`` and
    ``runtime_hardening`` switches, which raise. ``ti_type`` governs the local algebra only; the
    spectral path is always f64. Its functions (``ln be``, ``exp``, ``d ln be``) come from
    the path ``tensor_spectral.spectral_selected_path`` picks when the kernel is compiled: the
    NW_Engine adapters by default on the engine, which in the tangent entries take
    ``ln be^tr`` and its derivative from one decomposition, else the ``tensor_spectral``
    reference. Independently, :func:`tangent_chain_selected_path` (NW_Engine capabilities 19
    or later) computes the 4th-order chain from the converged operator to ``dP/dF`` on the
    inline ``ti.nw.tensors`` helpers by default on the engine, else on the R4 contractions.

    Parameter values are read at run time, so a new card reuses the compiled kernels: the
    elastic operators ``C``/``Cbar`` live in 0-D fields (:meth:`set_elastic_constants`), the
    criterion row in ``criterion_params`` (:meth:`set_criterion_params`), and the hardening of
    a typed law (JohnsonCook, PowerLawModel, PowerLawSimp, VoceHardeningModel) in a one-row
    field (:meth:`set_hardening_constants`). A carrier with ``runtime_twin()`` runs as its
    field-backed twin. Any other hardening carrier stays baked (``hardening_kind == "baked"``).
    Every entry's ``params`` is the criterion row; the scalar placeholder ``0.0`` selects the
    block's own ``criterion_params``. The fields die with ``ti.reset()``.
    """

    contract = FINITE_STRAIN_BEHAVIOUR_CONTRACT
    compatibility = BehaviourCompatibility(
        criteria=_FINITE_STRAIN_CRITERIA,
        requires_stress_model=False,
        requires_hardening=True,
    )

    # History-dependent: ``eval*`` take ``(F, F_t, be_t, ep_t)`` and return a 4-tuple.
    requires_history = True

    plastic_implemented = True

    def __init__(
        self,
        *,
        model_config: object,
        criterion: object,
        hardening: object,
        context: object,
    ) -> None:
        if not isinstance(model_config, Mapping):
            raise TypeError(
                "HenckyAssociativePlasticity model_config must be a mapping, got "
                f"{type(model_config).__name__}."
            )
        if criterion is None:
            raise ValueError("HenckyAssociativePlasticity requires a criterion component.")
        if hardening is None:
            raise ValueError("HenckyAssociativePlasticity requires a hardening component.")

        criterion_name = component_name(criterion, role="criterion")
        if criterion_name not in _FINITE_STRAIN_CRITERIA:
            raise ValueError(
                "HenckyAssociativePlasticity does not support criterion "
                f"{criterion_name!r}; supported={sorted(_FINITE_STRAIN_CRITERIA)}."
            )
        validate_criterion_type(type(criterion))
        if criterion.associative is not True:
            raise ValueError(
                "HenckyAssociativePlasticity v1 requires an associative criterion "
                "(the flow rule is associative, n = dq/dtau)."
            )
        for state_name in _ORIENTATION_STATE:
            if hasattr(criterion, state_name):
                raise ValueError(
                    f"Criterion orientation state {state_name!r} is forbidden; "
                    "orientation is owned outside the behaviour."
                )
        # Piecewise-in-peeq criterion (nixon_j2j3): the segment is frozen at the forward ceiling
        # of ``peeq_n`` for the whole solve; a step that crosses a knot is rejected (elastic
        # revert, ``converged == 0``), not split, since extrapolating off-segment errs ~9e-2.
        piecewise = getattr(criterion, "piecewise_peeq", False) is True
        if piecewise:
            _require_piecewise_peeq_surface(criterion)
        # Host bool: every knot-seam branch is ti.static-gated.
        self.frozen_segment_criterion = piecewise

        # ``hardening`` stays the caller's carrier. This validates it; ``flow`` is replaced
        # below by its runtime form (row, twin, or the validated baked carrier).
        self.hardening = hardening
        self.flow = _require_hardening_derivatives(hardening)
        self.criterion = criterion
        self.context = context
        self.model_config = model_config

        ti_type = getattr(context, "ti_type", None)
        if ti_type is None:
            ti_type = model_config.get("ti_type")
        if ti_type is None:
            ti_type = ti.f64
        if ti_type not in (ti.f32, ti.f64):
            raise TypeError(
                f"HenckyAssociativePlasticity ti_type must be ti.f32 or ti.f64; got {ti_type!r}."
            )
        self.float_ti = ti_type

        self.K = _positive_float(model_config, "K")
        self.mu = _positive_float(model_config, "mu")

        stress_measure = model_config.get("stress_measure", "pk1")
        if stress_measure not in ("pk1", "pk2"):
            raise ValueError("stress_measure must be 'pk1' or 'pk2'.")
        self.stress_measure = stress_measure
        # Host bool: the pk1/pk2 arms return different tangents, so branch at compile time.
        self.is_pk1 = stress_measure == "pk1"

        max_iter = model_config.get("max_iter", 30)
        if isinstance(max_iter, bool) or int(max_iter) != max_iter or int(max_iter) < 0:
            raise ValueError("max_iter must be a non-negative integer.")
        if int(max_iter) > _MAX_NEWTON_ITERATIONS:
            raise ValueError(f"max_iter must not exceed {_MAX_NEWTON_ITERATIONS}.")
        self.max_iter = int(max_iter)

        line_search_steps = model_config.get("line_search_steps", 8)
        if (
            isinstance(line_search_steps, bool)
            or int(line_search_steps) != line_search_steps
            or int(line_search_steps) < 0
        ):
            raise ValueError("line_search_steps must be a non-negative integer.")
        if int(line_search_steps) > _MAX_LINE_SEARCH_STEPS:
            raise ValueError(f"line_search_steps must not exceed {_MAX_LINE_SEARCH_STEPS}.")
        self.line_search_steps = int(line_search_steps)

        rel_default, abs_default = default_convergence_tolerances(ti_type)
        rel_tol = model_config.get("rel_tol")
        abs_tol = model_config.get("abs_tol")
        if rel_tol is None:
            rel_tol = rel_default
        if abs_tol is None:
            abs_tol = abs_default
        rel_tol_value = float(rel_tol)
        abs_tol_value = float(abs_tol)
        if (
            isinstance(rel_tol, bool)
            or isinstance(abs_tol, bool)
            or not np.isfinite(rel_tol_value)
            or not np.isfinite(abs_tol_value)
            or rel_tol_value <= 0.0
            or abs_tol_value <= 0.0
        ):
            raise ValueError("rel_tol and abs_tol must be finite positive numbers.")
        self._tol_floor = convergence_tolerance_floor(ti_type)
        self._eps = float(np.finfo(_numpy_float_dtype(ti_type)).eps)
        self.rel_tol = max(rel_tol_value, self._tol_floor)
        self.abs_tol = abs_tol_value

        retired = [key for key in _RETIRED_OPTIONS if key in model_config]
        if retired:
            raise ValueError(
                f"HenckyAssociativePlasticity no longer takes {retired}: elastic constants "
                "and typed hardening laws are always read at run time."
            )

        # ``C`` is the raw operator of C4e = 2 C_bar, so ``2 dgamma C_bar = dgamma C`` and the
        # small-strain seams reproduce the residual verbatim; ``Cbar`` is the tangent RHS and the
        # trial-stress operator. The host matrices stay for host use; kernels read the fields.
        self.elastic = _IsotropicHenckyElastic(self.K, self.mu)
        self.C = build_raw_voigt_elastic_matrix(self.elastic, ti_type)
        # Built explicitly, not ``self.C * 0.5``: host numpy promotion could upcast an f32 constant.
        self.Cbar = ti.Matrix(
            (0.5 * isotropic_hencky_raw_voigt_matrix(self.K, self.mu)).tolist(),
            ti_type,
        )
        self.G = raw_voigt_metric(ti_type)
        matrix66 = ti.types.matrix(6, 6, ti_type)
        self._C_field = matrix66.field(shape=())
        self._Cbar_field = matrix66.field(shape=())
        self._C_field[None] = self.C
        self._Cbar_field[None] = self.Cbar

        self.flow, self.hardening_kind = runtime_hardening(hardening, ti_type)
        self.flow = _require_hardening_derivatives(self.flow)
        self.criterion_params = make_criterion_param_field(criterion, ti_type)

        # Kernel-built input bundle; the four-argument entries use dt=1, T=0, yield_scale=1.
        matrix3 = ti.types.matrix(3, 3, ti_type)
        self.state_type = ti.types.struct(
            F=matrix3,
            F_t=matrix3,
            be_t=matrix3,
            ep_t=ti_type,
            dt=ti_type,
            temperature=ti_type,
            yield_scale=ti_type,
        )

    @ti.func
    def _C_op(self):
        """Raw-Voigt ``C4e`` operator, read from its 0-D field."""

        return self._C_field[None]

    @ti.func
    def _Cbar_op(self):
        """Raw-Voigt ``Cbar = C4e/2`` operator, read from its 0-D field."""

        return self._Cbar_field[None]

    @ti.func
    def _criterion_params(self, params):
        """``params``, or the block's own criterion row for the scalar placeholder."""

        if ti.static(self._uses_own_row(params)):
            return self.criterion_params[None]
        else:
            return params

    @property
    def _criterion_has_row(self):
        return hasattr(self.criterion.make_param_type(self.float_ti), "field")

    def _uses_own_row(self, params):
        """Trace-time test: a scalar placeholder given to a criterion with a row."""

        return self._criterion_has_row and is_scalar_placeholder(params)

    def set_elastic_constants(self, K, mu):
        """Re-card ``K``, ``mu`` without recompiling (a field write)."""

        constants = (
            _positive_float({"K": K, "mu": mu}, "K"),
            _positive_float({"K": K, "mu": mu}, "mu"),
        )
        self.K, self.mu = constants
        self.elastic = _IsotropicHenckyElastic(self.K, self.mu)
        self.C = build_raw_voigt_elastic_matrix(self.elastic, self.float_ti)
        self.Cbar = ti.Matrix(
            (0.5 * isotropic_hencky_raw_voigt_matrix(self.K, self.mu)).tolist(),
            self.float_ti,
        )
        self._C_field[None] = self.C
        self._Cbar_field[None] = self.Cbar

    def set_hardening_constants(self, **constants):
        """Re-card hardening values (e.g. ``sigma0``, or ``tauy0``/``H``) without recompiling.

        Works for a typed law and for a ``runtime_twin()`` carrier; omitted names keep their
        values. A baked carrier raises: its values are kernel constants.
        """

        if self.hardening_kind == BAKED:
            raise RuntimeError(
                "set_hardening_constants needs a typed hardening law (JohnsonCook, "
                "PowerLawModel, PowerLawSimp, VoceHardeningModel) or a carrier with "
                f"runtime_twin(); {type(self.hardening).__name__} is baked into the kernel."
            )
        self.flow.set_constants(**constants)

    def set_criterion_params(self, row):
        """Re-card the criterion row without recompiling.

        ``row`` is validated by the criterion's ``encode_palette_row`` (a schema-named
        mapping or a sequence in ``CRITERION_PARAM_SCHEMAS`` order).
        """

        encode = getattr(self.criterion, "encode_palette_row", None)
        if not callable(encode) or not self._criterion_has_row:
            raise RuntimeError(
                f"criterion {type(self.criterion).__name__} has no runtime parameter row."
            )
        self.criterion_params[None] = [float(v) for v in encode(row)]

    @ti.func
    def _t2v(self, T):
        """Symmetric 3x3 -> raw Voigt-6 (no shear doubling)."""

        return ti.Vector([T[0, 0], T[1, 1], T[2, 2], T[0, 1], T[0, 2], T[1, 2]], self.float_ti)

    @ti.func
    def _v2t(self, v):
        """Raw Voigt-6 -> symmetric 3x3."""

        T = ti.Matrix.zero(self.float_ti, 3, 3)
        T[0, 0] = v[0]
        T[1, 1] = v[1]
        T[2, 2] = v[2]
        T[0, 1] = v[3]
        T[1, 0] = v[3]
        T[0, 2] = v[4]
        T[2, 0] = v[4]
        T[1, 2] = v[5]
        T[2, 1] = v[5]
        return T

    # Spectral path, fixed when the kernel is compiled (``use_native_spectral``): the
    # NW_Engine adapters where ``SPECTRAL_QUALIFIED`` selects them, else the
    # ``tensor_spectral`` reference.
    @ti.func
    def _spd_log(self, A):
        if ti.static(use_native_spectral()):
            return spd_log_nw(A)
        else:
            return spd_log(A)

    @ti.func
    def _spd_exp(self, A):
        if ti.static(use_native_spectral()):
            return spd_exp_nw(A)
        else:
            return spd_exp(A)

    @ti.func
    def _trial_log_derivative(self, be_s, dlnbe4_trial):
        """``d ln be^tr / d be^tr`` (R4): ``dlnbe4_trial`` on the native path, else ``dlog_spd``.

        On the native path ``dlnbe4_trial`` must come from ``_trial_state(..., True)``.
        """
        if ti.static(use_native_spectral()):
            return dlnbe4_trial
        else:
            return dlog_spd(be_s)

    @ti.func
    def trial_kirchhoff(self, F, F_t, be_t):
        """Trial state ``(be^tr, ln be^tr, tau^tr (Voigt), F^-1)``, ``be^tr = Fd be_t Fd^T``, ``Fd = F F_t^-1``."""

        Finv = F.inverse()
        Fdelta = F @ F_t.inverse()
        be_s = Fdelta @ be_t @ Fdelta.transpose()
        lnbe_s = self._spd_log(be_s)
        tau_trial = self._Cbar_op() @ self._t2v(lnbe_s)
        return be_s, lnbe_s, tau_trial, Finv

    @ti.func
    def _trial_kirchhoff_dlog(self, F, F_t, be_t):
        """:meth:`trial_kirchhoff` plus ``d ln be^tr / d be^tr`` (R4) from one decomposition (native path)."""

        Finv = F.inverse()
        Fdelta = F @ F_t.inverse()
        be_s = Fdelta @ be_t @ Fdelta.transpose()
        lnbe_s, dlnbe4_s = spd_log_dlog_nw(be_s)
        tau_trial = self._Cbar_op() @ self._t2v(lnbe_s)
        return be_s, lnbe_s, tau_trial, Finv, dlnbe4_s

    @ti.func
    def _trial_state(self, F, F_t, be_t, want_dlog: ti.template()):
        """:meth:`trial_kirchhoff` plus the trial log derivative for a tangent entry.

        The derivative is computed here only on the native path with ``want_dlog``, where it
        shares the decomposition of ``ln be^tr``; otherwise the fifth value is a zero
        placeholder and the reference tangent computes ``dlog_spd`` itself.
        """
        if ti.static(want_dlog and use_native_spectral()):
            return self._trial_kirchhoff_dlog(F, F_t, be_t)
        else:
            be_s, lnbe_s, tau_trial, Finv = self.trial_kirchhoff(F, F_t, be_t)
            return be_s, lnbe_s, tau_trial, Finv, R4(0.0)

    @ti.func
    def _finite_scalar(self, value):
        """1 if ``|value| <= _MAX_ABS_ENTRY`` (catches NaN and Inf).

        Never ``value != value``: Taichi 1.7.4/arm64 folds it to false.
        see lesson L094
        """

        ok = ti.cast(0, ti.i32)
        if ti.abs(value) <= _MAX_ABS_ENTRY:
            ok = ti.cast(1, ti.i32)
        return ok

    @ti.func
    def _finite_matrix(self, M):
        """1 when every entry of a 3x3 passes the input screen."""

        ok = ti.cast(1, ti.i32)
        for i, j in ti.static(ti.ndrange(3, 3)):
            if self._finite_scalar(M[i, j]) == 0:
                ok = ti.cast(0, ti.i32)
        return ok

    @ti.func
    def _finite_output_scalar(self, value):
        """1 when a dimensional output scalar is finite (unit-agnostic bound ``_MAX_ABS_OUTPUT``)."""

        ok = ti.cast(0, ti.i32)
        if ti.abs(value) <= _MAX_ABS_OUTPUT:
            ok = ti.cast(1, ti.i32)
        return ok

    @ti.func
    def _finite_output_matrix(self, M):
        """1 when every entry of a dimensional 3x3 is finite."""

        ok = ti.cast(1, ti.i32)
        for i, j in ti.static(ti.ndrange(3, 3)):
            if self._finite_output_scalar(M[i, j]) == 0:
                ok = ti.cast(0, ti.i32)
        return ok

    @ti.func
    def _finite_r4(self, T):
        """1 when every component of an ``R4`` tangent is finite."""

        ok = ti.cast(1, ti.i32)
        for n in range(81):
            if not (ti.abs(T[n]) <= _MAX_ABS_OUTPUT):
                ok = ti.cast(0, ti.i32)
        return ok

    @ti.func
    def _admissible_kinematics(self, F, F_t, be_t, ep_t):
        """1 when ``(F, F_t, be_t, ep_t)`` is finite with ``det F``, ``det F_t`` in the admissible band.

        Rejects inversion and zero volume before ``F.inverse()``/``spd_log`` can overflow.
        """

        ok = self._finite_matrix(F)
        if self._finite_matrix(F_t) == 0:
            ok = ti.cast(0, ti.i32)
        if self._finite_matrix(be_t) == 0:
            ok = ti.cast(0, ti.i32)
        if self._finite_scalar(ep_t) == 0:
            ok = ti.cast(0, ti.i32)
        # A NaN determinant fails both inequalities.
        det_F = F.determinant()
        det_F_t = F_t.determinant()
        if not ((det_F >= _MIN_DET_F) and (det_F <= _MAX_DET_F)):
            ok = ti.cast(0, ti.i32)
        if not ((det_F_t >= _MIN_DET_F) and (det_F_t <= _MAX_DET_F)):
            ok = ti.cast(0, ti.i32)
        return ok

    @ti.func
    def segment_ceiling(self, ep_t):
        """Return ``(active_peeq, has_ceiling)``: the frozen segment, or ``(ep_t, 0)`` (static-gated)."""

        active = ti.cast(ep_t, self.float_ti)
        has_ceiling = ti.cast(0, ti.i32)
        if ti.static(self.frozen_segment_criterion):
            active, has_ceiling = self.criterion.peeq_segment_ceiling(ep_t)
        return active, has_ceiling

    @ti.func
    def local_residual(self, tau, tau_trial, dgamma, ep_t, dt, temperature, yield_scale, params):
        """Residual ``(R_tau, R_f)``: ``R_tau = tau - tau^tr + 2 dgamma C_bar n``, ``R_f = q - sigma_y``."""

        row = self._criterion_params(params)
        active, _has_ceiling = self.segment_ceiling(ep_t)
        R_tau, R_f, _q, _flow = _assemble_local_residual(
            self._C_op(),
            tau,
            tau_trial,
            dgamma,
            ep_t,
            temperature,
            dt,
            yield_scale,
            self.criterion,
            self.flow,
            row,
            active,
            self.frozen_segment_criterion,
        )
        return R_tau, R_f

    @ti.func
    def local_jacobian(self, tau, tau_trial, dgamma, ep_t, dt, temperature, yield_scale, params):
        """Residual and Jacobian blocks ``(R_tau, R_f, A, b, c, d)`` at ``(tau, dgamma)``.

        ``A = I + 2 dgamma C_bar H`` (H the criterion stress Hessian), ``b = 2 C_bar (n + dgamma n_p)``,
        ``c = G n``, ``d = q_p - dsigma_y/ddgamma``.
        """

        row = self._criterion_params(params)
        active, _has_ceiling = self.segment_ceiling(ep_t)
        R_tau, R_f, A, b, c, d, _q, _flow = _assemble_local_system(
            self._C_op(),
            self.G,
            tau,
            tau_trial,
            dgamma,
            ep_t,
            temperature,
            dt,
            yield_scale,
            self.criterion,
            self.flow,
            row,
            active,
            self.frozen_segment_criterion,
        )
        return R_tau, R_f, A, b, c, d

    @ti.func
    def update(self, tau_trial, ep_t, dt, temperature, yield_scale, params):
        """Local return on the Kirchhoff stress: ``(tau, dgamma, iterations, converged, plastic, A, b, c, d)``.

        Bounded Newton with backtracking on ``(tau, dgamma)``; the blocks are assembled at the
        converged point. A local failure (or a knot-ceiling overrun of a piecewise criterion)
        reverts to ``tau = tau^tr``, ``dgamma = 0``, ``converged == 0``. ``converged`` says nothing
        about the finiteness of ``P`` or ``dP/dF``.
        """

        row = self._criterion_params(params)
        tol_eff = ti.cast(self.rel_tol + self.abs_tol, self.float_ti)
        tol_eff = ti.max(tol_eff, ti.cast(self._tol_floor, self.float_ti))
        active, has_ceiling = self.segment_ceiling(ep_t)
        q_trial = _criterion_value(
            self.criterion,
            self.frozen_segment_criterion,
            tau_trial,
            ep_t,
            active,
            row,
        )
        tau, dgamma, iterations, raw_converged, plastic, A, b, c, d = _coupled_return(
            self._C_op(),
            self.G,
            tau_trial,
            tau_trial,
            q_trial,
            ep_t,
            dt,
            temperature,
            yield_scale,
            self.criterion,
            self.flow,
            row,
            ti.cast(self.max_iter, ti.i32),
            tol_eff,
            self.line_search_steps,
            self.criterion.sigma_ref,
            active,
            self.frozen_segment_criterion,
        )
        converged = ti.cast(1, ti.i32)
        if not raw_converged:
            converged = ti.cast(0, ti.i32)
        if ti.static(self.frozen_segment_criterion):
            if (has_ceiling == 1) and ((ep_t + dgamma) > active):
                tau = tau_trial
                dgamma = exact_zero_like(dgamma)
                converged = ti.cast(0, ti.i32)
        return tau, dgamma, iterations, converged, plastic, A, b, c, d

    @ti.func
    def _converged_state(
        self, F, F_t, be_t, ep_t, dt, temperature, yield_scale, params, want_dlog: ti.template()
    ):
        """Return map and objective state evolution; no tangent is assembled.

        ``ln be = ln be^tr - 2 dgamma n``, ``be = exp(ln be)`` (SPD), ``ep = ep_t + dgamma``,
        ``P = tau F^-T``; returns everything ``_tangent_from_converged`` and the certificate need (a tangent entry
        passes ``want_dlog=True``, see :meth:`_trial_state`). Inadmissible
        kinematics give a finite placeholder (``P = 0``, elastic tangent, ``converged = 0``) with the
        incoming finite ``be``/``ep`` passed through unchanged, because the tifem TL force pass
        commits history unconditionally through a flagless entry.
        """

        row = self._criterion_params(params)
        admissible = self._admissible_kinematics(F, F_t, be_t, ep_t)
        # History is screened separately: an inadmissible F says nothing about be_t/ep_t.
        history_ok = ti.cast(1, ti.i32)
        if self._finite_matrix(be_t) == 0:
            history_ok = ti.cast(0, ti.i32)
        if self._finite_scalar(ep_t) == 0:
            history_ok = ti.cast(0, ti.i32)
        F_use = F
        F_t_use = F_t
        be_t_use = be_t
        ep_t_use = ep_t
        if admissible == 0:
            identity = ti.Matrix.identity(self.float_ti, 3)
            F_use = identity
            F_t_use = identity
            be_t_use = identity
            ep_t_use = ti.cast(0.0, self.float_ti)

        be_s, lnbe_s, tau_trial, Finv, dlnbe4_s = self._trial_state(
            F_use, F_t_use, be_t_use, want_dlog
        )
        tau_v, dgamma, iterations, converged, plastic, A, b, c, d = self.update(
            tau_trial, ep_t_use, dt, temperature, yield_scale, row
        )
        if admissible == 0:
            converged = ti.cast(0, ti.i32)
        ep_new = ep_t_use + dgamma
        # n at the converged (tau, p); below yield dgamma == 0 so lnbe == lnbe_s bit-for-bit.
        active, _has_ceiling = self.segment_ceiling(ep_t_use)
        _q, normal, _q_p = _criterion_value_grad(
            self.criterion, self.frozen_segment_criterion, tau_v, ep_new, active, row
        )
        lnbe = lnbe_s - 2.0 * dgamma * self._v2t(normal)
        be_new = self._spd_exp(lnbe)
        tau = self._v2t(tau_v)
        P = tau @ Finv.transpose()
        # Rejection: hand back the caller's own history (I/0 only if that is itself inadmissible).
        if admissible == 0:
            if history_ok == 1:
                be_new = be_t
                ep_new = ep_t
        return (
            P,
            tau,
            be_new,
            ep_new,
            dgamma,
            iterations,
            converged,
            plastic,
            A,
            b,
            c,
            d,
            be_s,
            Finv,
            dlnbe4_s,
            self._pack_trial(lnbe_s, tau_trial, dgamma),
        )

    @ti.func
    def _pack_trial(self, lnbe_trial, tau_trial, dgamma):
        """``(ln be^tr, tau^tr, dgamma)`` in one 13-vector: what the certificate reuses of a return."""

        ln_v = self._t2v(lnbe_trial)
        trial = ti.Vector.zero(self.float_ti, 13)
        for i in ti.static(range(6)):
            trial[i] = ln_v[i]
            trial[6 + i] = tau_trial[i]
        trial[12] = dgamma
        return trial

    @ti.func
    def _tangent_from_converged(
        self, plastic, converged, A, b, c, d, be_s, tau, Finv, dlnbe4_trial
    ):
        """``dP/dF`` from the converged local system, without replaying the return map.

        ``C4ep = dtau/dln be^tr`` is one solve of ``[[A, b], [c^T, d]]`` against ``[C_bar; 0]``
        (exactly ``C_bar`` below yield or on failure); then ``K4 = C4ep : dlog(be^tr) : 2 I4s be^tr
        - I4rt tau``, ``K4 = F^-1 K4 F^-T``, ``dP_ij/dF_kl = K4[j, i, k, l]``.

        The 4th-order chain after ``Cep6`` is fixed when the kernel is compiled
        (``use_native_tangent_chain``): the R4 contractions below by default, else
        :func:`_pk1_tangent_chain_nw`.
        """

        Cep6 = self._Cbar_op()
        if plastic and (converged == 1):
            Cep_plastic, tangent_ok, _pivot = _algorithmic_tangent(self._Cbar_op(), A, b, c, d)
            if tangent_ok == 1:
                Cep6 = Cep_plastic
        if ti.static(use_native_tangent_chain()):
            dlnbe4_s = self._trial_log_derivative(be_s, dlnbe4_trial)
            return _pk1_tangent_chain_nw(Cep6, dlnbe4_s, be_s, tau, Finv)
        else:
            # voigt6_to_r4 removes the work-metric factor 2 of the raw operator's shear columns.
            C4ep = voigt6_to_r4(Cep6)
            dlnbe4_s = self._trial_log_derivative(be_s, dlnbe4_trial)
            dbe4_s = _dot42(I4s(), be_s) * 2.0
            K4 = _ddot44(C4ep, _ddot44(dlnbe4_s, dbe4_s))
            K4 = _dot42(I4rt(), tau) * (-1.0) + K4
            K4 = _dot42(_dot24(Finv, K4), Finv.transpose())
            dPdF = R4(0.0)
            for i, j, k, l in ti.ndrange(3, 3, 3, 3):
                dPdF[_idx(i, j, k, l)] = K4[_idx(j, i, k, l)]
            return dPdF

    @ti.func
    def _pk2_from_pk1(self, P, dPdF, Finv):
        """``(S, dS/dF)`` from ``(P, dP/dF)``: ``dS_ij/dF_kl = F^-1_im dP_mj/dF_kl - F^-1_ik S_lj``.

        Free indices stay dynamic (WholeKernelCSE compile blowup otherwise).
        """

        S = Finv @ P
        dSdF = R4(0.0)
        for i, j, k, l in ti.ndrange(3, 3, 3, 3):
            s = 0.0
            for m in ti.static(range(3)):
                s += Finv[i, m] * dPdF[_idx(m, j, k, l)]
            dSdF[_idx(i, j, k, l)] = s - Finv[i, k] * S[l, j]
        return S, dSdF

    @ti.func
    def eval_pk1_state(self, state: ti.template(), params):
        """Preferred PK1 entry ``(P, dP/dF as R4 ijkl, be, ep)``; FLAGLESS (see module docstring).

        ``state`` is a ``state_type`` bundle; ``params`` the criterion's per-point carrier.
        """

        (
            P,
            tau,
            be_new,
            ep_new,
            _dgamma,
            _iterations,
            converged,
            plastic,
            A,
            b,
            c,
            d,
            be_s,
            Finv,
            dlnbe4_s,
            _trial,
        ) = self._converged_state(
            state.F,
            state.F_t,
            state.be_t,
            state.ep_t,
            state.dt,
            state.temperature,
            state.yield_scale,
            params,
            True,
        )
        dPdF = self._tangent_from_converged(
            plastic, converged, A, b, c, d, be_s, tau, Finv, dlnbe4_s
        )
        return P, dPdF, be_new, ep_new

    @ti.func
    def eval_pk2_state(self, state: ti.template(), params):
        """Preferred PK2 entry ``(S, dS/dF as R4, be, ep)`` from the same update; FLAGLESS."""

        (
            P,
            tau,
            be_new,
            ep_new,
            _dgamma,
            _iterations,
            converged,
            plastic,
            A,
            b,
            c,
            d,
            be_s,
            Finv,
            dlnbe4_s,
            _trial,
        ) = self._converged_state(
            state.F,
            state.F_t,
            state.be_t,
            state.ep_t,
            state.dt,
            state.temperature,
            state.yield_scale,
            params,
            True,
        )
        dPdF = self._tangent_from_converged(
            plastic, converged, A, b, c, d, be_s, tau, Finv, dlnbe4_s
        )
        S, dSdF = self._pk2_from_pk1(P, dPdF, Finv)
        return S, dSdF, be_new, ep_new

    @ti.func
    def eval_pk1_stress_state(self, state: ti.template(), params):
        """Tangent-free PK1 entry ``(P, be, ep)`` for explicit dynamics; FLAGLESS."""

        (
            P,
            _tau,
            be_new,
            ep_new,
            _dgamma,
            _iterations,
            _converged,
            _plastic,
            _A,
            _b,
            _c,
            _d,
            _be_s,
            _Finv,
            _dlnbe4_s,
            _trial,
        ) = self._converged_state(
            state.F,
            state.F_t,
            state.be_t,
            state.ep_t,
            state.dt,
            state.temperature,
            state.yield_scale,
            params,
            False,
        )
        return P, be_new, ep_new

    @ti.func
    def eval_pk1_state_diagnostics(
        self, state: ti.template(), params, with_trial: ti.template() = False
    ):
        """``eval_pk1_state`` plus ``(tau, dgamma, iterations, converged, plastic)``.

        ``converged == 1`` guarantees admissible kinematics, a converged local return, and finite
        ``P``, ``be``, ``ep`` and ``dP/dF`` (an explicit postcondition, since the band is no proof).
        ``with_trial`` appends the trial vector that :meth:`certify_returned_pk1_stress_state` takes.
        """

        (
            P,
            tau,
            be_new,
            ep_new,
            dgamma,
            iterations,
            converged,
            plastic,
            A,
            b,
            c,
            d,
            be_s,
            Finv,
            dlnbe4_s,
            trial,
        ) = self._converged_state(
            state.F,
            state.F_t,
            state.be_t,
            state.ep_t,
            state.dt,
            state.temperature,
            state.yield_scale,
            params,
            True,
        )
        dPdF = self._tangent_from_converged(
            plastic, converged, A, b, c, d, be_s, tau, Finv, dlnbe4_s
        )
        # Postcondition with the dimensional output bound (independent of the stress unit).
        reported = converged
        if self._finite_output_matrix(P) == 0:
            reported = ti.cast(0, ti.i32)
        if self._finite_output_matrix(be_new) == 0:
            reported = ti.cast(0, ti.i32)
        if self._finite_output_scalar(ep_new) == 0:
            reported = ti.cast(0, ti.i32)
        if self._finite_r4(dPdF) == 0:
            reported = ti.cast(0, ti.i32)
        if ti.static(with_trial):
            return P, dPdF, be_new, ep_new, tau, dgamma, iterations, reported, plastic, trial
        else:
            return P, dPdF, be_new, ep_new, tau, dgamma, iterations, reported, plastic

    @ti.func
    def eval_pk1_stress_state_diagnostics(
        self, state: ti.template(), params, with_trial: ti.template() = False
    ):
        """Tangent-free ``eval_pk1_state_diagnostics``: ``(P, be, ep, tau, dgamma, iterations, converged, plastic)``.

        For explicit residual assembly: no modulus, no push-forward. ``converged == 1`` certifies
        admissibility, convergence and finite ``P``, ``be``, ``ep``. ``with_trial`` as in
        :meth:`eval_pk1_state_diagnostics`.
        """

        (
            P,
            tau,
            be_new,
            ep_new,
            dgamma,
            iterations,
            converged,
            plastic,
            _A,
            _b,
            _c,
            _d,
            _be_s,
            _Finv,
            _dlnbe4_s,
            trial,
        ) = self._converged_state(
            state.F,
            state.F_t,
            state.be_t,
            state.ep_t,
            state.dt,
            state.temperature,
            state.yield_scale,
            params,
            False,
        )
        reported = converged
        if self._finite_output_matrix(P) == 0:
            reported = ti.cast(0, ti.i32)
        if self._finite_output_matrix(be_new) == 0:
            reported = ti.cast(0, ti.i32)
        if self._finite_output_scalar(ep_new) == 0:
            reported = ti.cast(0, ti.i32)
        if ti.static(with_trial):
            return P, be_new, ep_new, tau, dgamma, iterations, reported, plastic, trial
        else:
            return P, be_new, ep_new, tau, dgamma, iterations, reported, plastic

    @ti.func
    def certify_pk1_stress_state(
        self, state: ti.template(), P_candidate, be_candidate, ep_candidate, params
    ):
        """Certificate of any candidate, see :meth:`_certify`; evaluates the trial state itself.

        For a state that a return map of this block has just produced, prefer
        :meth:`certify_returned_pk1_stress_state`: a second evaluation of the trial state rounds
        differently, by up to about ``4 eps |Cbar|``. For steel in f32 that is ``5e-4`` of the yield
        stress, and has to be allowed here.
        """

        _be_trial, lnbe_trial, tau_trial, _Finv = self.trial_kirchhoff(
            state.F, state.F_t, state.be_t
        )
        trial = self._pack_trial(lnbe_trial, tau_trial, ep_candidate - state.ep_t)
        return self._certify(state, trial, True, P_candidate, be_candidate, ep_candidate, params)

    @ti.func
    def certify_returned_pk1_stress_state(
        self, state: ti.template(), trial, P_candidate, be_candidate, ep_candidate, params
    ):
        """Certificate of a state returned with its ``trial`` vector (``with_trial``), see :meth:`_certify`."""

        return self._certify(state, trial, False, P_candidate, be_candidate, ep_candidate, params)

    @ti.func
    def _certify(
        self,
        state: ti.template(),
        trial,
        own_trial: ti.template(),
        P_candidate,
        be_candidate,
        ep_candidate,
        params,
    ):
        """Algebraic certificate of a candidate: ``(accepted, plastic, reason, metrics)``; no iteration.

        Branch from ``dgamma``: plastic needs ``R_tau``, ``R_f`` within the block's own tolerance
        and ``be = exp(ln be^tr - 2 dgamma n)``; elastic needs ``tau = tau^tr``, ``be = be^tr`` and a
        trial state inside the surface, which catches a reverted non-converged return committed as
        elastic. ``metrics`` follow ``CERT_METRIC_NAMES``.

        The solver stops at ``tol``, so its accepted residual may equal ``tol``, and evaluating it
        again rounds differently. Each comparison allows ``tol`` plus that rounding, relative to
        the scale ``s`` of the residual. With ``k = |F| |F^-1| / 3``:

        - ``tau`` comes back from the stress through ``F``, with the error ``eps k^2 |tau|``;
        - it turns the normal ``n``, which changes ``dgamma C n`` by ``dgamma |C n| / q`` times that
          error. Large steps and high pressures make this the largest part.

        With ``own_trial`` the trial state and ``dgamma`` were not those of the solver:

        - ``ln be^tr`` has the error ``eps k^2`` (``k`` of ``F`` or ``F_t``), ``tau^tr`` this
          times ``|Cbar|``;
        - ``dgamma = ep_c - ep_t`` has the rounding ``eps ep_c`` of the stored strain.
        """

        row = self._criterion_params(params)
        float_ti = self.float_ti
        zero = ti.cast(0.0, float_ti)
        reason = ti.cast(CERT_OK, ti.i32)
        accepted = ti.cast(1, ti.i32)

        if self._admissible_kinematics(state.F, state.F_t, state.be_t, state.ep_t) == 0:
            accepted = ti.cast(0, ti.i32)
            reason = reason | ti.cast(CERT_NONFINITE, ti.i32)
        if self._finite_output_matrix(P_candidate) == 0:
            accepted = ti.cast(0, ti.i32)
            reason = reason | ti.cast(CERT_NONFINITE, ti.i32)
        if self._finite_matrix(be_candidate) == 0:
            accepted = ti.cast(0, ti.i32)
            reason = reason | ti.cast(CERT_NONFINITE, ti.i32)
        if self._finite_output_scalar(ep_candidate) == 0:
            accepted = ti.cast(0, ti.i32)
            reason = reason | ti.cast(CERT_NONFINITE, ti.i32)

        lnbe_trial = self._v2t(ti.Vector([trial[i] for i in range(6)], float_ti))
        tau_trial = ti.Vector([trial[6 + i] for i in range(6)], float_ti)
        dgamma = trial[12]
        eps = ti.cast(self._eps, float_ti)
        unit = ti.cast(_CERT_ROUND_OFF, float_ti) * eps
        max_round_off = ti.cast(_MAX_CERT_ROUND_OFF, float_ti)
        cond2 = ti.cast(1.0, float_ti)
        cond2_be = ti.cast(1.0, float_ti)
        if reason == 0:  # the inverses are finite only then
            cond2 = _condition_squared(state.F, state.F.inverse())
            cond2_be = cond2
            if ti.static(own_trial):
                cond2_be = ti.max(cond2, _condition_squared(state.F_t, state.F_t.inverse()))
        # Stress error of a trial state that is not the solver's; Cbar_norm is the row-sum norm, 3K/2.
        Cbar = self._Cbar_op()
        Cbar_norm = Cbar[0, 0] + Cbar[0, 1] + Cbar[0, 2]
        trial_error = zero
        if ti.static(own_trial):
            trial_error = ti.cast(_CERT_TRIAL_ROUND_OFF, float_ti) * eps * cond2_be * Cbar_norm
        tau_candidate = P_candidate @ state.F.transpose()
        tau_v = self._t2v(tau_candidate)
        active, has_ceiling = self.segment_ceiling(state.ep_t)
        q_trial = _criterion_value(
            self.criterion,
            self.frozen_segment_criterion,
            tau_trial,
            state.ep_t,
            active,
            row,
        )
        flow_trial, _dflow_trial = self.flow.static_yield(
            state.ep_t, state.temperature, state.yield_scale
        )
        tol_eff = ti.cast(self.rel_tol + self.abs_tol, float_ti)
        tol_eff = ti.max(tol_eff, ti.cast(self._tol_floor, float_ti))
        trial_scale = ti.max(ti.abs(q_trial), ti.abs(flow_trial))
        trial_scale = ti.max(trial_scale, self.criterion.sigma_ref)
        gate_margin = (q_trial - flow_trial) / trial_scale
        gate_tol = tol_eff + ti.min(unit + trial_error / trial_scale, max_round_off)
        struct_tol = tol_eff + ti.min(unit * cond2, max_round_off)

        plastic = ti.cast(0, ti.i32)
        if dgamma > zero:
            plastic = ti.cast(1, ti.i32)
        # The stored strain must be the start value plus the increment that the residual uses.
        ep_error = ti.abs(ep_candidate - (state.ep_t + dgamma))
        if (dgamma < zero) or not (ep_error <= unit * ti.max(ep_candidate, dgamma)):
            accepted = ti.cast(0, ti.i32)
            reason = reason | ti.cast(CERT_HISTORY, ti.i32)
        if ti.static(self.frozen_segment_criterion):
            if (has_ceiling == 1) and (ep_candidate > active):
                accepted = ti.cast(0, ti.i32)
                reason = reason | ti.cast(CERT_HISTORY, ti.i32)

        # Scales first, in their own pass, so the comparison does not depend on loop order.
        struct_scale = ti.cast(1.0, float_ti)
        for i, j in ti.static(ti.ndrange(3, 3)):
            struct_scale = ti.max(struct_scale, ti.abs(be_candidate[i, j]))
        tau_scale = ti.max(ti.cast(1.0, float_ti), self.criterion.sigma_ref)
        for i, j in ti.static(ti.ndrange(3, 3)):
            tau_scale = ti.max(tau_scale, ti.abs(tau_candidate[i, j]))
        for i, j in ti.static(ti.ndrange(3, 3)):
            if ti.abs(be_candidate[i, j] - be_candidate[j, i]) > struct_tol * struct_scale:
                accepted = ti.cast(0, ti.i32)
                reason = reason | ti.cast(CERT_STRUCTURE, ti.i32)
            if ti.abs(tau_candidate[i, j] - tau_candidate[j, i]) > struct_tol * tau_scale:
                accepted = ti.cast(0, ti.i32)
                reason = reason | ti.cast(CERT_STRUCTURE, ti.i32)
        leading2 = be_candidate[0, 0] * be_candidate[1, 1] - be_candidate[0, 1] * be_candidate[1, 0]
        be_det = be_candidate.determinant()
        if not ((be_candidate[0, 0] > zero) and (leading2 > zero) and (be_det > zero)):
            accepted = ti.cast(0, ti.i32)
            reason = reason | ti.cast(CERT_STRUCTURE, ti.i32)

        # Hoisted: a name first bound inside a runtime ``if`` is branch-scoped in Taichi.
        r_tau_norm = zero
        r_f_norm = zero
        be_error_norm = zero
        expected_lnbe = lnbe_trial
        history_tol = tol_eff + ti.min(unit * cond2_be, max_round_off)
        if reason == 0:
            if plastic == 1:
                R_tau, R_f, q_c, flow_c = _assemble_local_residual(
                    self._C_op(),
                    tau_v,
                    tau_trial,
                    dgamma,
                    state.ep_t,
                    state.temperature,
                    state.dt,
                    state.yield_scale,
                    self.criterion,
                    self.flow,
                    row,
                    active,
                    self.frozen_segment_criterion,
                )
                _rnorm, stress_scale = _scaled_residual_norm(
                    R_tau, R_f, tau_trial, q_c, flow_c, self.criterion.sigma_ref
                )
                _q, normal, _q_p = _criterion_value_grad(
                    self.criterion,
                    self.frozen_segment_criterion,
                    tau_v,
                    ep_candidate,
                    active,
                    row,
                )
                Cn = _max_abs6(self._C_op() @ normal)
                # The larger of the two keeps the quotient finite for a candidate without stress.
                turn = dgamma * _max_abs6(tau_v) / ti.max(ti.abs(q_c), ti.abs(flow_c))
                if ti.static(own_trial):
                    trial_error += (
                        ti.cast(_CERT_TRIAL_ROUND_OFF, float_ti) * eps * ep_candidate * Cn
                    )
                stress_tol = tol_eff + ti.min(
                    unit * cond2 * (1.0 + turn * Cn / stress_scale) + trial_error / stress_scale,
                    max_round_off,
                )
                history_tol = tol_eff + ti.min(
                    unit * cond2_be * (1.0 + turn * _max_abs6(normal)), max_round_off
                )
                for i in ti.static(range(6)):
                    r_tau_norm = ti.max(r_tau_norm, ti.abs(R_tau[i]) / stress_scale)
                r_f_norm = ti.abs(R_f) / stress_scale
                if not (r_tau_norm <= stress_tol):
                    accepted = ti.cast(0, ti.i32)
                    reason = reason | ti.cast(CERT_STRESS_RESIDUAL, ti.i32)
                if not (r_f_norm <= stress_tol):
                    accepted = ti.cast(0, ti.i32)
                    reason = reason | ti.cast(CERT_YIELD_RESIDUAL, ti.i32)
                expected_lnbe = lnbe_trial - 2.0 * dgamma * self._v2t(normal)
            else:
                stress_error = tau_v - tau_trial
                elastic_norm, elastic_scale = _scaled_residual_norm(
                    stress_error,
                    zero,
                    tau_trial,
                    q_trial,
                    flow_trial,
                    self.criterion.sigma_ref,
                )
                r_tau_norm = elastic_norm
                elastic_tol = tol_eff + ti.min(
                    unit * cond2 + trial_error / elastic_scale, max_round_off
                )
                if not (elastic_norm <= elastic_tol):
                    accepted = ti.cast(0, ti.i32)
                    reason = reason | ti.cast(CERT_ELASTIC_MISMATCH, ti.i32)
                # The trial state must be inside the surface (refuses a reverted failed return).
                r_f_norm = gate_margin
                if not (gate_margin <= gate_tol):
                    accepted = ti.cast(0, ti.i32)
                    reason = reason | ti.cast(CERT_YIELD_RESIDUAL, ti.i32)

            # History relation, both branches (dgamma = 0 gives be = be^tr).
            expected_be = self._spd_exp(expected_lnbe)
            be_scale = ti.cast(1.0, float_ti)
            be_error = zero
            for i, j in ti.static(ti.ndrange(3, 3)):
                be_scale = ti.max(be_scale, ti.abs(expected_be[i, j]))
            for i, j in ti.static(ti.ndrange(3, 3)):
                be_error = ti.max(be_error, ti.abs(be_candidate[i, j] - expected_be[i, j]))
            be_error_norm = be_error / be_scale
            if not (be_error_norm <= history_tol):
                accepted = ti.cast(0, ti.i32)
                reason = reason | ti.cast(CERT_FLOW_HISTORY, ti.i32)

        metrics = ti.Vector(
            [
                ti.cast(plastic, float_ti),
                dgamma,
                r_tau_norm,
                r_f_norm,
                be_error_norm,
                leading2,
                be_det,
                gate_margin,
            ],
            float_ti,
        )
        return accepted, plastic, reason, metrics

    @ti.func
    def eval_state(self, state: ti.template(), params):
        """Entry for the configured ``stress_measure`` (static branch); FLAGLESS."""

        if ti.static(self.is_pk1):
            return self.eval_pk1_state(state, params)
        else:
            return self.eval_pk2_state(state, params)

    @ti.func
    def _default_state(self, F, F_t, be_t, ep_t):
        """State bundle with ``dt = 1``, ``T = 0``, ``yield_scale = 1`` (well posed for rate laws)."""

        return self.state_type(
            F=F,
            F_t=F_t,
            be_t=be_t,
            ep_t=ep_t,
            dt=ti.cast(1.0, self.float_ti),
            temperature=ti.cast(0.0, self.float_ti),
            yield_scale=ti.cast(1.0, self.float_ti),
        )

    @ti.func
    def eval_pk1(self, F, F_t, be_t, ep_t, params=0.0):
        """Four-argument PK1 entry ``(P, dP/dF, be, ep)`` (``LogStrainJ2`` shape); FLAGLESS."""

        return self.eval_pk1_state(self._default_state(F, F_t, be_t, ep_t), params)

    @ti.func
    def eval_pk2(self, F, F_t, be_t, ep_t, params=0.0):
        """Four-argument PK2 entry ``(S, dS/dF, be, ep)``; FLAGLESS."""

        return self.eval_pk2_state(self._default_state(F, F_t, be_t, ep_t), params)

    @ti.func
    def eval_pk1_stress(self, F, F_t, be_t, ep_t, params=0.0):
        """Four-argument tangent-free PK1 entry ``(P, be, ep)``; FLAGLESS."""

        return self.eval_pk1_stress_state(self._default_state(F, F_t, be_t, ep_t), params)

    @ti.func
    def eval_pk1_stress_diagnostics(
        self, F, F_t, be_t, ep_t, params=0.0, with_trial: ti.template() = False
    ):
        """Four-argument ``eval_pk1_stress_state_diagnostics``."""

        return self.eval_pk1_stress_state_diagnostics(
            self._default_state(F, F_t, be_t, ep_t), params, with_trial
        )

    @ti.func
    def certify_pk1_stress(
        self,
        F,
        F_t,
        be_t,
        ep_t,
        P_candidate,
        be_candidate,
        ep_candidate,
        params=0.0,
    ):
        """Compatibility four-argument shape of :meth:`certify_pk1_stress_state`."""

        return self.certify_pk1_stress_state(
            self._default_state(F, F_t, be_t, ep_t),
            P_candidate,
            be_candidate,
            ep_candidate,
            params,
        )

    @ti.func
    def certify_returned_pk1_stress(
        self, F, F_t, be_t, ep_t, trial, P_candidate, be_candidate, ep_candidate, params=0.0
    ):
        """Four-argument shape of :meth:`certify_returned_pk1_stress_state`."""

        return self.certify_returned_pk1_stress_state(
            self._default_state(F, F_t, be_t, ep_t),
            trial,
            P_candidate,
            be_candidate,
            ep_candidate,
            params,
        )

    @ti.func
    def eval(self, F, F_t, be_t, ep_t, params=0.0):
        """Four-argument entry for the configured ``stress_measure``; FLAGLESS."""

        return self.eval_state(self._default_state(F, F_t, be_t, ep_t), params)


register(
    LawSpec(
        name="HenckyAssociativePlasticity",
        kind="brick",
        cls=HenckyAssociativePlasticityBlock,
        required=("model_config", "criterion", "hardening", "context"),
        optional=(),
        contract=FINITE_STRAIN_BEHAVIOUR_CONTRACT,
    )
)

__all__ = [
    "CERT_ELASTIC_MISMATCH",
    "CERT_FLOW_HISTORY",
    "CERT_HISTORY",
    "CERT_METRIC_NAMES",
    "CERT_NONFINITE",
    "CERT_OK",
    "CERT_STRESS_RESIDUAL",
    "CERT_STRUCTURE",
    "CERT_YIELD_RESIDUAL",
    "HENCKY_TANGENT_CHAIN_MIN_CAPABILITIES_VERSION",
    "HENCKY_TANGENT_CHAIN_OPERATIONS",
    "HENCKY_TANGENT_CHAIN_QUALIFIED",
    "HenckyAssociativePlasticityBlock",
    "isotropic_hencky_raw_voigt_matrix",
    "tangent_chain_selected_path",
    "use_native_tangent_chain",
]
