"""Generalized anisotropic GTN full stress-space return (nine unknowns, exact Jacobian).

``GeneralizedGTNReturn`` solves ``z = [sigma_1..6, lambda, Delta_alpha, f]`` by
bounded damped Newton with coefficient-knot splitting and physical-failure
localization. Voigt order is raw tensorial (xx, yy, zz, xy, xz, yz). A negative
``status`` returns the exact old state with ``converged = 0``; never commit it.
"""

import math
from inspect import Parameter, signature

import numpy as np
import taichi as ti
from taichi.lang.expr import Expr

from ticonstit import _nw_engine
from ticonstit.bricks.anisotropic_plasticity import (
    _require_piecewise_peeq_surface,
    build_raw_voigt_elastic_matrix,
    knot_landing_probe_budget,
)
from ticonstit.criteria import criterion_param_values
from ticonstit.GTN.generalized_anisotropic import (
    GENERALIZED_GTN_PARAM_NAMES,
    GeneralizedAnisotropicGTNPotential,
    GeneralizedGTNParams,
)
from ticonstit.utils.exact_zero import exact_zero_like
from ticonstit.utils.finiteness import finite_as, isnan_as

STATUS_ELASTIC = 0
STATUS_PLASTIC = 1
STATUS_PHYSICAL_FAILURE = 2
STATUS_ALREADY_FAILED = 3
STATUS_NUMERICAL_FAILURE = -1
STATUS_INADMISSIBLE_INPUT = -2

#: State history carried by :meth:`GeneralizedGTNReturn.integrate_step`.
STATE_FIELDS = ("alpha", "f", "alphadot", "T", "W", "chi_max", "isnuc", "material_failed")

_ROW_INDEX = {name: index for index, name in enumerate(GENERALIZED_GTN_PARAM_NAMES)}
_ROW_SIZE = len(GENERALIZED_GTN_PARAM_NAMES)


@ti.func
def _host_criterion_params(crit_in: ti.template(), n_crit: ti.template(), ft: ti.template()):
    """Criterion row of the host entry: a vector of ``n_crit`` entries, or the scalar placeholder."""

    if ti.static(n_crit > 0):
        row = ti.Vector.zero(ft, n_crit)
        for k in ti.static(range(n_crit)):
            row[k] = crit_in[k]
        return row
    else:
        return ti.cast(0.0, ft)


_MAX_NEWTON_ITERATIONS = 128
_MAX_LINE_SEARCH_STEPS = 64
_MAX_FAILURE_PARTITION = 1024
_MAX_FAILURE_BISECTIONS = 256
_TOL_EPS_MULTIPLE = 64.0  # tol_R = max(configured, 64 eps_dtype)
_PIVOT_EPS_MULTIPLE = 16.0
_ARMIJO = 2.0e-4  # M(z + t dz) <= (1 - 2e-4 t) M(z), M = ||r||^2
_SHEAR_EPS_FACTOR = 32.0  # NH shear cut q_VM <= 32 eps S
_GAUSS_EXP_FLOOR = -350.0  # Gaussian nucleation exponent floor
_PROJECTION_BAND = 64.0  # band_f = 64 eps max(1, f_0)
_KNOT_JUMP_MARGIN = 16.0  # no-root detector margin
_KNOT_COLLAPSE_EPS = 16.0  # bracket collapse: width <= 16 eps max(1, |w_hi|)
_KNOT_REFINE_EPS = 1024.0  # landing polish band min(1024 eps, tolerance)
_FAILURE_TOL_EPS = 32.0  # 32 eps floors of tol_f and tol_beta
_DEFAULT_REL_TOL = {"f32": 1.0e-5, "f64": 1.0e-10}


def _numpy_dtype(ti_type):
    if ti_type == ti.f64:
        return np.float64
    if ti_type == ti.f32:
        return np.float32
    raise TypeError("GeneralizedGTNReturn ti_type must be ti.f32 or ti.f64.")


def residual_tolerance(ti_type=ti.f64, rel_tol=None, abs_tol=None) -> float:
    """``tol_R = max(rel_tol + abs_tol, 64 eps_dtype)``; defaults 1e-10 (f64) / 1e-5 (f32), 0."""

    key = "f32" if ti_type == ti.f32 else "f64"
    eps = float(np.finfo(_numpy_dtype(ti_type)).eps)
    rel = _DEFAULT_REL_TOL[key] if rel_tol is None else float(rel_tol)
    slack = 0.0 if abs_tol is None else float(abs_tol)
    return max(rel + slack, _TOL_EPS_MULTIPLE * eps)


def _positional_arity(method) -> int | None:
    try:
        parameters = tuple(signature(method).parameters.values())
    except (TypeError, ValueError):
        return None
    kinds = (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD)
    if not all(p.kind in kinds for p in parameters):
        return None
    return len(parameters)


class _RawMatrixCarrier:
    """Wrap a host 6x6 raw matrix so it passes ``build_raw_voigt_elastic_matrix``."""

    def __init__(self, raw):
        self._raw = np.asarray(raw, dtype=float)

    def raw_voigt_matrix(self):
        return self._raw


def _non_negative_int(name, value, maximum):
    if isinstance(value, bool) or int(value) != value or int(value) < 0:
        raise ValueError(f"{name} must be a non-negative integer.")
    if int(value) > maximum:
        raise ValueError(f"{name} must not exceed {maximum}.")
    return int(value)


def _positive_finite(name, value):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite positive number.")
    value = float(value)
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError(f"{name} must be a finite positive number.")
    return value


_LU_FACTOR_OPERATION = "solvers.lu_factor"
_LU_SOLVE_OPERATION = "solvers.lu_solve"
# (operation, dtype, backend) triples that take the native path by default: f32 and f64 on
# x64, arm64 and CUDA.
_LU_QUALIFIED = frozenset(
    (operation, dtype, arch)
    for operation in (_LU_FACTOR_OPERATION, _LU_SOLVE_OPERATION)
    for dtype in ("f32", "f64")
    for arch in ("x64", "arm64", "cuda")
)
# Capabilities version 8 fixes the CUDA alignment of an f64 LU factor that is used across
# a parallel loop (here the factor members outlive the factor call: lu9_solve rebuilds the
# factor from them); earlier engines (LU of order 9 exists from 7) take the reference.
_LU_MIN_CAPABILITIES_VERSION = 8


def _element_type(value):
    return Expr(value).element_type()


def _lu_engine_ready() -> bool:
    nw = _nw_engine.engine()
    return nw is not None and nw.CAPABILITIES_VERSION >= _LU_MIN_CAPABILITIES_VERSION


def _lu9_path(value, opt_in=False) -> str:
    """One path for both :func:`lu9_factor` and :func:`lu9_solve` on ``value``'s dtype."""
    return _lu9_selected_path(_element_type(value), opt_in)


def _lu9_selected_path(dtype, opt_in=False) -> str:
    """``"native"`` only when the factor and the solve both take the native path.

    Both functions of the pair use this one choice, so they never mix paths. Call it while
    the kernel is compiled. An engine older than ``_LU_MIN_CAPABILITIES_VERSION`` takes the
    reference, and raises ``RuntimeError`` when the native path is forced.

    ``opt_in`` is the user opt-in of :class:`GeneralizedGTNReturn` (``native_lu9``): the
    current (dtype, backend) counts as qualified, so the native pair is taken whenever the
    engine provides both operations and the reference otherwise. The global override of
    ``_nw_engine`` still takes precedence, and differentiated kernels take the reference.
    """
    ready = _lu_engine_ready()
    arch = _nw_engine.current_arch_name()
    qualified = _LU_QUALIFIED
    if opt_in:
        qualified = qualified | {
            (_LU_FACTOR_OPERATION, str(dtype), arch),
            (_LU_SOLVE_OPERATION, str(dtype), arch),
        }
    if not ready:
        qualified = frozenset()
    query = {
        "dtype": str(dtype),
        "arch": arch,
        "differentiated": _nw_engine.compiling_differentiated_kernel(),
    }
    factor = _nw_engine.select_path(_LU_FACTOR_OPERATION, qualified, **query)
    solve = _nw_engine.select_path(_LU_SOLVE_OPERATION, qualified, **query)
    native = factor == _nw_engine.NATIVE and solve == _nw_engine.NATIVE
    if native and not ready:
        raise RuntimeError(
            f"native 9x9 LU was requested but needs NW_Engine capabilities version "
            f">= {_LU_MIN_CAPABILITIES_VERSION}"
        )
    return _nw_engine.NATIVE if native else _nw_engine.REFERENCE


@ti.func
def _lu9_factor_native(J, tol):
    factor = ti.nw.solvers.lu_factor(J, pivot_tol=ti.cast(tol, _element_type(J)))
    success = 1
    if factor.status != ti.nw.solvers.STATUS_OK:
        success = 0
    return (
        factor.lu,
        factor.perm,
        factor.row_scale,
        factor.col_scale,
        success,
        factor.min_scaled_pivot,
    )


@ti.func
def _lu9_solve_native(lu, perm, row_scale, col_scale, rhs):
    # Callers solve only with a successful factor, so the status member is STATUS_OK; the
    # smallest-pivot member is not read by the solve.
    factor = ti.nw.solvers.LUFactor.from_tuple(
        (lu, perm, row_scale, col_scale, ti.nw.solvers.STATUS_OK, 1.0),
        9,
        _element_type(lu),
    )
    return ti.nw.solvers.lu_solve(factor, rhs)


@ti.func
def lu9_factor(J, tol, opt_in: ti.template() = False):
    """Equilibrated, partially pivoted 9x9 LU of ``P R^-1 J C^-1``.

    Returns ``(lu, perm, row_scale, col_scale, success, min_scaled_pivot)``;
    ``perm[k]`` is the original row in position ``k``. A pivot is accepted only
    when its ratio to the equilibrated row scale exceeds ``tol``; on
    ``success == 0`` the factors must not be used.

    The native path (``_lu9_path``, shared with :func:`lu9_solve`) returns the NW_Engine
    factor's members, which have this layout and meaning. After a failed native factor only
    ``success`` and ``min_scaled_pivot`` are meaningful; the reference returns its partly
    eliminated matrix. After a failure the smallest pivot keeps its meaning (at or below
    ``tol``) but its value may differ between the paths. ``opt_in`` is the user opt-in of
    :func:`_lu9_selected_path`; pass the same value to :func:`lu9_solve`.
    """
    if ti.static(_lu9_path(J, opt_in) == _nw_engine.NATIVE):
        return _lu9_factor_native(J, tol)
    else:
        return _lu9_factor_reference(J, tol)


@ti.func
def lu9_solve(lu, perm, row_scale, col_scale, rhs, opt_in: ti.template() = False):
    """Solve ``J x = rhs`` from :func:`lu9_factor` output (one right-hand side)."""
    if ti.static(_lu9_path(lu, opt_in) == _nw_engine.NATIVE):
        return _lu9_solve_native(lu, perm, row_scale, col_scale, rhs)
    else:
        return _lu9_solve_reference(lu, perm, row_scale, col_scale, rhs)


@ti.func
def _lu9_factor_reference(J, tol):
    zero = exact_zero_like(J[0, 0])
    one = zero + 1
    row_scale = ti.Vector([zero for _ in range(9)])
    for row in ti.static(range(9)):
        scale = ti.abs(J[row, 0])
        for col in ti.static(range(1, 9)):
            scale = ti.max(scale, ti.abs(J[row, col]))
        row_scale[row] = scale
    col_scale = ti.Vector([zero for _ in range(9)])
    for col in ti.static(range(9)):
        scale = zero
        for row in ti.static(range(9)):
            if row_scale[row] > zero:
                scale = ti.max(scale, ti.abs(J[row, col]) / row_scale[row])
        col_scale[col] = scale
    for row in ti.static(range(9)):
        if row_scale[row] <= zero:
            row_scale[row] = one
    for col in ti.static(range(9)):
        if col_scale[col] <= zero:
            col_scale[col] = one

    work = J
    for row in ti.static(range(9)):
        for col in ti.static(range(9)):
            work[row, col] = J[row, col] / (row_scale[row] * col_scale[col])
    eq_scale = ti.Vector([zero for _ in range(9)])
    for row in ti.static(range(9)):
        scale = ti.abs(work[row, 0])
        for col in ti.static(range(1, 9)):
            scale = ti.max(scale, ti.abs(work[row, col]))
        eq_scale[row] = scale

    perm = ti.Vector([0, 1, 2, 3, 4, 5, 6, 7, 8], ti.i32)
    success = 1
    min_scaled_pivot = one
    for column in ti.static(range(9)):
        if success == 1:
            pivot_row = column
            best_ratio = zero
            for row in ti.static(range(column, 9)):
                ratio = zero
                if eq_scale[row] > zero:
                    ratio = ti.abs(work[row, column]) / eq_scale[row]
                if ratio > best_ratio:
                    best_ratio = ratio
                    pivot_row = row
            # Static-index row swap; a dynamically indexed local matrix hits a
            # Taichi CFG hazard, see lesson L126.
            for candidate in ti.static(range(column + 1, 9)):
                if pivot_row == candidate:
                    for entry in ti.static(range(9)):
                        temporary = work[column, entry]
                        work[column, entry] = work[candidate, entry]
                        work[candidate, entry] = temporary
                    temporary_scale = eq_scale[column]
                    eq_scale[column] = eq_scale[candidate]
                    eq_scale[candidate] = temporary_scale
                    temporary_index = perm[column]
                    perm[column] = perm[candidate]
                    perm[candidate] = temporary_index
            scaled_pivot = zero
            if eq_scale[column] > zero:
                scaled_pivot = ti.abs(work[column, column]) / eq_scale[column]
            min_scaled_pivot = ti.min(min_scaled_pivot, scaled_pivot)
            # ``not (x > tol)`` also rejects a NaN pivot.
            if not (scaled_pivot > tol):
                success = 0
            else:
                pivot = work[column, column]
                for row in ti.static(range(column + 1, 9)):
                    factor = work[row, column] / pivot
                    work[row, column] = factor
                    for entry in ti.static(range(column + 1, 9)):
                        work[row, entry] -= factor * work[column, entry]
    return work, perm, row_scale, col_scale, success, min_scaled_pivot


@ti.func
def _lu9_solve_reference(lu, perm, row_scale, col_scale, rhs):
    zero = exact_zero_like(rhs[0])
    scaled = ti.Vector([zero for _ in range(9)])
    for row in ti.static(range(9)):
        scaled[row] = rhs[row] / row_scale[row]
    y = ti.Vector([zero for _ in range(9)])
    for k in ti.static(range(9)):
        for source in ti.static(range(9)):
            if perm[k] == source:
                y[k] = scaled[source]
    for i in ti.static(range(9)):
        acc = y[i]
        for j in ti.static(range(i)):
            acc -= lu[i, j] * y[j]
        y[i] = acc
    x = ti.Vector([zero for _ in range(9)])
    for reverse in ti.static(range(9)):
        i = ti.static(8 - reverse)
        acc = y[i]
        for j in ti.static(range(i + 1, 9)):
            acc -= lu[i, j] * x[j]
        x[i] = acc / lu[i, i]
    for col in ti.static(range(9)):
        x[col] = x[col] / col_scale[col]
    return x


@ti.data_oriented
class GeneralizedGTNReturn:
    """Full nine-unknown stress-space return of the generalized GTN family.

    Args:
        potential: generalized GTN potential; a ``piecewise_peeq`` criterion must
            expose the full frozen-segment knot API and is integrated with knot splitting.
        hardening: carrier with device ``eval_components(alpha, alphadot, T, w_s)
            -> (R, H, Q, R_alpha, H_alphadot, Q_T)`` and ``static_yield(alpha, T, w_s)
            -> (S, dS)``; ``S = (R H) Q``.
        elastic: carrier with ``raw_voigt_matrix()`` or a host 6x6 raw Voigt matrix.
        rate_floor: rate floor for the old-strength reconstruction and the second
            Newton seed ``Delta_alpha = rate_floor dt``; read from the carrier if omitted.
        tol_phi: elastic gate ``Phi_trial <= tol_phi``; must be ``>= tol_R``.
        parameter_payload: compile-time mode where ``crit_params`` is the typed
            struct gathered by ``GeneralizedGTNPalette``: the criterion row, the elastic
            matrix, the rate floor and, for a hardening adapter with row support, the
            hardening row come from it, so no material value is a kernel constant.
        native_lu9: compile-time user opt-in for the NW_Engine 9x9 LU (``solvers.lu_factor``
            and ``solvers.lu_solve``) in the local Newton and in the tangent's solves, on
            every backend the engine provides it for; otherwise the reference LU. Off by
            default. The ``_nw_engine`` path override takes precedence. It may also be set
            on the instance before the first kernel that uses it is compiled.
    """

    def __init__(
        self,
        potential,
        hardening,
        elastic,
        params=None,
        ti_type=ti.f64,
        max_iter=50,
        rel_tol=None,
        abs_tol=None,
        line_search_steps=30,
        failure_partition_K=8,
        failure_residual_tol=None,
        failure_fraction_tol=None,
        failure_max_bisections=64,
        rate_floor=None,
        tol_phi=None,
        parameter_payload=False,
        native_lu9=False,
    ):
        npdt = _numpy_dtype(ti_type)
        if not isinstance(native_lu9, bool):
            raise TypeError("native_lu9 must be a compile-time bool.")
        self.native_lu9 = native_lu9
        if not isinstance(potential, GeneralizedAnisotropicGTNPotential):
            raise TypeError("potential must be a GeneralizedAnisotropicGTNPotential.")
        if potential.float_ti != ti_type:
            raise ValueError(
                f"potential dtype {potential.float_ti} does not match return dtype {ti_type}."
            )
        if params is None:
            params = potential.params
        if not isinstance(params, GeneralizedGTNParams):
            raise TypeError("params must be a GeneralizedGTNParams instance.")
        if params != potential.params:
            raise ValueError("params must be the potential's own parameter card.")
        for method, arity in (("eval_components", 4), ("static_yield", 3)):
            bound = getattr(hardening, method, None)
            if not callable(bound) or _positional_arity(bound) != arity:
                raise TypeError(
                    f"hardening carrier must provide device {method} with {arity} "
                    "positional arguments (spec § 4.1)."
                )
        carrier_dtype = getattr(hardening, "float_ti", ti_type)
        if carrier_dtype != ti_type:
            raise ValueError(f"hardening dtype {carrier_dtype} does not match {ti_type}.")
        if hasattr(elastic, "raw_voigt_matrix"):
            carrier = elastic
        else:
            raw = np.asarray(elastic, dtype=float)
            if raw.shape != (6, 6):
                raise ValueError("elastic must be a carrier or a 6x6 raw Voigt matrix.")
            carrier = _RawMatrixCarrier(raw)

        criterion = potential.criterion
        self.piecewise = getattr(criterion, "piecewise_peeq", False) is True
        segment_count = 1
        if self.piecewise:
            segment_count = _require_piecewise_peeq_surface(criterion)

        self.want_tangent = False
        if not isinstance(parameter_payload, bool):
            raise TypeError("parameter_payload must be a compile-time bool.")
        self.parameter_payload = parameter_payload
        # A hardening adapter with row support reads its values from the payload; any other
        # carrier keeps its values compiled into the kernel.
        self.hardening_rows = parameter_payload and bool(
            getattr(hardening, "supports_param_rows", False)
        )
        # The explicit subclass opts into residual-first Newton evaluation.
        self.explicit_global = False
        self.potential = potential
        self.criterion = criterion
        self.hardening = hardening
        self.params = params
        self.float_ti = ti_type
        self.eps = float(np.finfo(npdt).eps)
        self.max_iter = _non_negative_int("max_iter", max_iter, _MAX_NEWTON_ITERATIONS)
        self.line_search_steps = _non_negative_int(
            "line_search_steps", line_search_steps, _MAX_LINE_SEARCH_STEPS
        )
        for name, value in (("rel_tol", rel_tol), ("abs_tol", abs_tol)):
            if value is not None and (
                isinstance(value, bool) or not math.isfinite(float(value)) or float(value) < 0.0
            ):
                raise ValueError(f"{name} must be a finite non-negative number.")
        self.tol_floor = _TOL_EPS_MULTIPLE * self.eps
        self.tol_R = residual_tolerance(ti_type, rel_tol, abs_tol)
        # A gate tighter than tol_R would send to Newton a trial already
        # satisfying |R_Phi| <= tol_R at lambda = 0, which KKT then rejects.
        self.tol_phi_explicit = tol_phi is not None
        self.tol_phi = self.tol_R if tol_phi is None else _positive_finite("tol_phi", tol_phi)
        if self.tol_phi < self.tol_R:
            raise ValueError("tol_phi must not be below tol_R (the Newton tolerance).")
        self.failure_K = _non_negative_int(
            "failure_partition_K", failure_partition_K, _MAX_FAILURE_PARTITION
        )
        if self.failure_K < 1:
            raise ValueError("failure_partition_K must be >= 1.")
        self.failure_max_bisections = _non_negative_int(
            "failure_max_bisections", failure_max_bisections, _MAX_FAILURE_BISECTIONS
        )
        self.failure_residual_tol = (
            10.0 * self.tol_R
            if failure_residual_tol is None
            else _positive_finite("failure_residual_tol", failure_residual_tol)
        )
        self.failure_fraction_tol = (
            1.0e-8
            if failure_fraction_tol is None
            else _positive_finite("failure_fraction_tol", failure_fraction_tol)
        )
        if rate_floor is None:
            rate_floor = getattr(
                hardening, "peeq_rate_floor", getattr(hardening, "rate_floor", 0.0)
            )
        rate_floor = float(rate_floor)
        if not (math.isfinite(rate_floor) and rate_floor >= 0.0):
            raise ValueError("rate_floor must be finite and non-negative.")
        self.rate_floor = rate_floor

        # Knot landing: guaranteed band tol_R, polish band min(1024 eps, tol_R).
        self.segment_count = segment_count
        self.knot_probe_budget = knot_landing_probe_budget(ti_type)
        self.knot_landing_tol = self.tol_R
        self.knot_refine_tol = min(_KNOT_REFINE_EPS * self.eps, self.tol_R)
        self.knot_trip_bound = 2
        if self.piecewise:
            self.knot_trip_bound = (segment_count + 1) * (self.knot_probe_budget + 2) + 2
        self.newton_trip_bound = 2 * (self.max_iter * (self.line_search_steps + 1) + 1) + 2
        self.failure_trip_bound = self.failure_K + self.failure_max_bisections + 2

        self.C_raw_host = np.asarray(carrier.raw_voigt_matrix(), dtype=float).copy()
        self.C = build_raw_voigt_elastic_matrix(carrier, ti_type)
        self._c_entries = tuple(tuple(float(x) for x in row) for row in self.C_raw_host)
        self.row_host = params.row()
        # Structure that payload mode compiles in (the values themselves stay data): the
        # nonzero pattern of the constructor's elastic matrix, and whether its card has
        # strain nucleation, stress nucleation and Nahshon-Hutchinson shear. Zero entries
        # and absent terms are compile-time zeros, as they are when the card is baked, so
        # an isotropic or orthotropic matrix costs 12 products per C x, not 36. Every
        # palette card must fit this structure (GeneralizedGTNPalette refuses one that
        # does not); a card that changes it needs a new behaviour and compiles a new
        # kernel. Without payload mode the row may come from any card, so all is compiled.
        payload = parameter_payload
        self.elastic_pattern = tuple(
            tuple(bool(x != 0.0) or not payload for x in row) for row in self.C_raw_host
        )
        self.strain_nucleation = params.f_N_strain > 0.0 or not payload
        self.stress_nucleation = params.f_N_stress > 0.0 or not payload
        self.shear_damage = params.k_w > 0.0 or not payload

        ft = ti_type
        vec6 = ti.types.vector(6, ft)
        vec9 = ti.types.vector(9, ft)
        mat9 = ti.types.matrix(9, 9, ft)
        self.state_type = ti.types.struct(
            alpha=ft,
            f=ft,
            alphadot=ft,
            T=ft,
            W=ft,
            chi_max=ft,
            isnuc=ti.i32,
            material_failed=ti.i32,
        )
        self.eval_type = ti.types.struct(
            R=vec9,
            J=mat9,
            dR_dS=vec9,
            dR_dalpha0=vec9,
            dR_dchi0=ft,
            S=ft,
            S_alpha=ft,
            S_r=ft,
            p=ft,
            Phi=ft,
            psi=ft,
            tau=ft,
            growth=ft,
            strain=ft,
            stress=ft,
            shear=ft,
            D=ft,
            B=ft,
            admissible=ti.i32,
            apex=ti.i32,
            shear_cut=ti.i32,
        )
        self.piece_type = ti.types.struct(
            z=vec9,
            R=vec9,
            J=mat9,
            lu=mat9,
            perm=ti.types.vector(9, ti.i32),
            row_scale=vec9,
            col_scale=vec9,
            dR_dS=vec9,
            dR_dalpha0=vec9,
            dR_dchi0=ft,
            S=ft,
            S_alpha=ft,
            S_r=ft,
            p=ft,
            Phi=ft,
            psi=ft,
            tau=ft,
            growth=ft,
            strain=ft,
            stress=ft,
            shear=ft,
            D=ft,
            B=ft,
            sigma_trial=vec6,
            sigma_ref=ft,
            S_trial=ft,
            phi_trial=ft,
            dt=ft,
            fraction=ft,
            min_pivot=ft,
            fraction_slope=ft,
            lu_ok=ti.i32,
            elastic=ti.i32,
            converged=ti.i32,
            valid=ti.i32,
            iterations=ti.i32,
            evaluations=ti.i32,
            attempt=ti.i32,
            apex=ti.i32,
            shear_cut=ti.i32,
            stress_kink=ti.i32,
        )
        self.step_type = ti.types.struct(
            Cep=ti.types.matrix(6, 6, ft),
            tangent_ok=ti.i32,
            tangent_valid=ti.i32,
            sigma=vec6,
            dalpha=ft,
            alpha=ft,
            f=ft,
            w_inc=ft,
            chi=ft,
            lam=ft,
            converged=ti.i32,
            plastic=ti.i32,
            valid=ti.i32,
            projected=ti.i32,
            iterations=ti.i32,
            evaluations=ti.i32,
            knot_skips=ti.i32,
            knot_probes=ti.i32,
            knot_landings=ti.i32,
            apex=ti.i32,
            shear_cut=ti.i32,
            stress_kink=ti.i32,
            last=self.piece_type,
            first_S_trial=ft,
            first_phi_trial=ft,
            first_p_trial=ft,
        )
        self.result_type = ti.types.struct(
            Cep=ti.types.matrix(6, 6, ft),
            sigma=vec6,
            alpha=ft,
            f=ft,
            alphadot=ft,
            T=ft,
            W=ft,
            chi_max=ft,
            isnuc=ti.i32,
            material_failed=ti.i32,
            lam=ft,
            dalpha=ft,
            chi=ft,
            S_trial=ft,
            phi_trial=ft,
            beta=ft,
            fstar=ft,
            converged=ti.i32,
            plastic=ti.i32,
            status=ti.i32,
            porosity_projected=ti.i32,
            tangent_ok=ti.i32,
            iterations=ti.i32,
            newton_evaluations=ti.i32,
            knot_skips=ti.i32,
            knot_probes=ti.i32,
            knot_landings=ti.i32,
            localization_probes=ti.i32,
            localization_bisections=ti.i32,
            full_converged=ti.i32,
            apex=ti.i32,
            shear_cut=ti.i32,
            stress_kink=ti.i32,
            last=self.piece_type,
        )
        self._host_kernel = None

    @ti.func
    def _c(self, value):
        return ti.cast(value, self.float_ti)

    @ti.func
    def _finite(self, x):
        return finite_as(x, self.float_ti)

    @ti.func
    def stiffness(self):
        """``C_raw`` cast entrywise to ``float_ti``; use this, not ``self.C``, in device code.

        ``self.C`` is typed by ``default_fp`` as a device constant and leaks f64
        into f32 kernels; see lesson L441.
        """

        C = ti.Matrix.zero(self.float_ti, 6, 6)
        for i, j in ti.static(ti.ndrange(6, 6)):
            C[i, j] = ti.cast(self._c_entries[i][j], self.float_ti)
        return C

    @ti.func
    def stiffness_p(self, crit_params):
        """Raw Voigt elastic matrix: the payload's ``C`` in payload mode, else :meth:`stiffness`.

        In payload mode the entries outside :attr:`elastic_pattern` are compile-time zeros,
        so products with them fold away as they do for a baked matrix.
        """

        if ti.static(self.parameter_payload):
            C = ti.Matrix.zero(self.float_ti, 6, 6)
            for i, j in ti.static(ti.ndrange(6, 6)):
                if ti.static(self.elastic_pattern[i][j]):
                    C[i, j] = crit_params.C[i, j]
            return C
        else:
            return self.stiffness()

    @ti.func
    def _strain_nucleation(self, alpha, row):
        """Strain-controlled nucleation rate and slope; compile-time zeros when compiled out."""

        if ti.static(self.strain_nucleation):
            return self._gauss(
                alpha,
                row[_ROW_INDEX["f_N_strain"]],
                row[_ROW_INDEX["s_N_strain"]],
                row[_ROW_INDEX["eps_N"]],
            )
        else:
            return self._c(0.0), self._c(0.0)

    @ti.func
    def _stress_nucleation(self, u, row):
        """Stress-controlled nucleation rate and slope; compile-time zeros when compiled out."""

        if ti.static(self.stress_nucleation):
            return self._gauss(
                u,
                row[_ROW_INDEX["f_N_stress"]],
                row[_ROW_INDEX["s_N_stress"]],
                row[_ROW_INDEX["sig_N"]],
            )
        else:
            return self._c(0.0), self._c(0.0)

    @ti.func
    def _shear_weight(self, row):
        """Nahshon-Hutchinson ``k_w``; a compile-time zero when the shear term is compiled out."""

        if ti.static(self.shear_damage):
            return row[_ROW_INDEX["k_w"]]
        else:
            return self._c(0.0)

    @ti.func
    def _gv(self, v):
        """``G v`` (shear slots doubled)."""

        out = v
        for i in ti.static(range(3, 6)):
            out[i] = v[i] + v[i]
        return out

    @ti.func
    def baked_row(self):
        """The constructor card as a device row in ``GENERALIZED_GTN_PARAM_NAMES`` order."""

        row = ti.Vector.zero(self.float_ti, _ROW_SIZE)
        for k in ti.static(range(_ROW_SIZE)):
            row[k] = ti.cast(self.row_host[k], self.float_ti)
        return row

    @ti.func
    def _gauss(self, x, amp, width, mean):
        """``amp/(width sqrt(2 pi)) exp(max(-(x-mean)^2/(2 width^2), -350))`` and slope."""

        two_pi = self._c(2.0) * self._c(math.pi)
        prefactor = amp / (width * ti.sqrt(two_pi))
        dev = (x - mean) / width
        arg = ti.max(-self._c(0.5) * dev * dev, self._c(_GAUSS_EXP_FLOOR))
        val = prefactor * ti.exp(arg)
        return val, -(x - mean) / (width * width) * val

    @ti.func
    def _criterion_params(self, params):
        if ti.static(self.parameter_payload):
            return params.criterion
        else:
            return params

    @ti.func
    def _rate_floor_p(self, params):
        # A static if/else, not evaluate-then-overwrite: a constant evaluated and then
        # replaced still enters the offline-cache key.
        if ti.static(self.parameter_payload):
            return params.rate_floor
        else:
            return ti.cast(self.rate_floor, self.float_ti)

    @ti.func
    def _hardening_components_p(self, alpha, rate, temperature, yield_scale, params):
        if ti.static(self.hardening_rows):
            return self.hardening.eval_components_params(
                alpha, rate, temperature, yield_scale, params.hardening, params.rate_floor
            )
        else:
            return self.hardening.eval_components(alpha, rate, temperature, yield_scale)

    @ti.func
    def _static_strength_p(self, alpha, temperature, yield_scale, params):
        if ti.static(self.hardening_rows):
            return self.hardening.static_yield_params(
                alpha, temperature, yield_scale, params.hardening, params.rate_floor
            )
        else:
            return self.hardening.static_yield(alpha, temperature, yield_scale)

    @ti.func
    def _old_strength_p(self, alpha, rate, temperature, yield_scale, params):
        strength, _slope = self._static_strength_p(alpha, temperature, yield_scale, params)
        if rate > self._rate_floor_p(params):
            R, H, Q, _Ra, _Hr, _Qt = self._hardening_components_p(
                alpha, rate, temperature, yield_scale, params
            )
            strength = (R * H) * Q
        return strength

    @ti.func
    def _criterion_value(self, sigma, alpha, active, crit_params):
        params = self._criterion_params(crit_params)
        q = exact_zero_like(sigma[0])
        if ti.static(self.piecewise):
            q = self.criterion.value_frozen_segment(sigma, alpha, active, params)
        else:
            q = self.criterion.value(sigma, alpha, params)
        return q

    @ti.func
    def _criterion_vgh(self, sigma, alpha, active, crit_params):
        params = self._criterion_params(crit_params)
        if ti.static(self.piecewise):
            return self.criterion.value_grad_hess_frozen_segment(sigma, alpha, active, params)
        else:
            return self.criterion.value_grad_hess(sigma, alpha, params)

    @ti.func
    def _segment_ceiling(self, alpha):
        ceiling = alpha
        has_ceiling = 0
        if ti.static(self.piecewise):
            ceiling, has_ceiling = self.criterion.peeq_segment_ceiling(alpha)
        return ceiling, has_ceiling

    @ti.func
    def _eval_system(
        self,
        z,
        sigma_trial,
        alpha0,
        f0,
        chi0,
        dt_k,
        isnuc,
        active,
        temperature,
        yield_scale,
        crit_params,
        row,
    ):
        """Residual ``R(z)``, exact ``J = dR/dz`` and the partials in ``S``, ``alpha_0``, ``chi_0``.

        ``psi`` and ``tau`` are contracted through ``G``, not via the identities
        ``psi = Phi_q q + Phi_p p`` / ``tau = Phi_p``.
        """

        zero = self._c(0.0)
        one = self._c(1.0)
        two = self._c(2.0)
        three = self._c(3.0)
        third = one / three
        half = self._c(0.5)

        q1 = row[_ROW_INDEX["q1"]]
        q2 = row[_ROW_INDEX["q2"]]
        fc = row[_ROW_INDEX["fc"]]
        xk = row[_ROW_INDEX["xk"]]
        k_w = self._shear_weight(row)

        C = self.stiffness_p(crit_params)
        sigma = ti.Vector([z[i] for i in range(6)])
        lam = z[6]
        da = z[7]
        f = z[8]
        alpha = alpha0 + da
        rate = da / dt_k

        # Matrix strength S = (R H) Q; the product order is fixed.
        R_h, H_h, Q_h, R_a, H_r, _Q_T = self._hardening_components_p(
            alpha, rate, temperature, yield_scale, crit_params
        )
        S = (R_h * H_h) * Q_h
        S_alpha = (R_a * H_h) * Q_h
        S_r = (R_h * H_r) * Q_h
        S_tot = S_alpha + S_r / dt_k

        q, n, hn, q_a, n_a = self._criterion_vgh(sigma, alpha, active, crit_params)
        p = self.potential.pressure(sigma)
        N, N_sig, N_a, N_S, N_f, apex, admissible, partials = self.potential.flow_terms_p(
            q, n, hn, q_a, n_a, p, S, f, q1, q2, fc, xk
        )
        phi = partials[0]
        phi_q = partials[1]
        phi_s = partials[3]
        phi_f = partials[4]
        # At the apex select BEFORE any product: an evolving criterion may return
        # q_alpha = 0/0 at q = 0, and Phi_q * NaN would poison J and R.
        q_a = ti.select(apex == 1, zero, q_a)

        delta = ti.Vector([one, one, one, zero, zero, zero])
        m_vec = delta * third
        gs = self._gv(sigma)
        gN = self._gv(N)

        psi = gs.dot(N)
        psi_sig = gN + N_sig.transpose() @ gs
        psi_a = gs.dot(N_a)
        psi_S = gs.dot(N_S)
        psi_f = gs.dot(N_f)

        tau = N[0] + N[1] + N[2]
        tau_sig = N_sig.transpose() @ delta
        tau_a = N_a[0] + N_a[1] + N_a[2]
        tau_S = N_S[0] + N_S[1] + N_S[2]
        tau_f = N_f[0] + N_f[1] + N_f[2]

        # Nahshon-Hutchinson shear on the J2 invariants of the Cauchy deviator.
        s_dev = sigma - p * delta
        gsd = self._gv(s_dev)
        j2 = half * s_dev.dot(gsd)
        qvm = ti.sqrt(ti.max(three * j2, zero))
        shear_on = (k_w > zero) and (qvm > self._c(_SHEAR_EPS_FACTOR * self.eps) * S)
        shear_cut = 0
        if k_w > zero and not shear_on:
            shear_cut = 1
        Z = zero
        Z_sig = ti.Vector.zero(self.float_ti, 6)
        Z_a = zero
        Z_S = zero
        Z_f = zero
        omega = zero
        omega_sig = ti.Vector.zero(self.float_ti, 6)
        if ti.static(self.shear_damage):
            if shear_on:
                s0, s1, s2 = s_dev[0], s_dev[1], s_dev[2]
                s3, s4, s5 = s_dev[3], s_dev[4], s_dev[5]
                j3 = s0 * (s1 * s2 - s5 * s5) - s3 * (s3 * s2 - s5 * s4) + s4 * (s3 * s5 - s1 * s4)
                t_vec = ti.Vector(
                    [
                        s0 * s0 + s3 * s3 + s4 * s4,
                        s3 * s3 + s1 * s1 + s5 * s5,
                        s4 * s4 + s5 * s5 + s2 * s2,
                        s0 * s3 + s3 * s1 + s4 * s5,
                        s0 * s4 + s3 * s5 + s4 * s2,
                        s3 * s4 + s1 * s5 + s5 * s2,
                    ]
                )
                t_vec -= (two * third) * j2 * delta
                Z = gsd.dot(N)
                # P^T G N = G N - delta (delta^T G N)/3 and delta^T G N = tau.
                Z_sig = gN - (tau * third) * delta + N_sig.transpose() @ gsd
                Z_a = gsd.dot(N_a)
                Z_S = gsd.dot(N_S)
                Z_f = gsd.dot(N_f)
                c135 = self._c(13.5)
                qvm2 = qvm * qvm
                qvm3 = qvm2 * qvm
                qvm_sig = (self._c(1.5) / qvm) * gsd
                xi = c135 * j3 / qvm3
                xi_sig = c135 * (self._gv(t_vec) / qvm3 - (three * j3 / (qvm3 * qvm)) * qvm_sig)
                w = one - xi * xi
                w_sig = -two * xi * xi_sig
                omega = w / qvm
                omega_sig = w_sig / qvm - (w / qvm2) * qvm_sig

        a_val, a_der = self._strain_nucleation(alpha, row)
        u = S + p
        b_val, b_der = self._stress_nucleation(u, row)
        isnuc_f = ti.cast(isnuc, self.float_ti)
        b_val *= isnuc_f
        b_der *= isnuc_f
        d_load = u - chi0
        d_plus = zero
        bd = zero
        bc = zero
        if d_load > zero:
            d_plus = d_load
            bd = b_der * d_load + b_val
            bc = b_val

        growth = (one - f) * lam * tau
        strain = a_val * da
        stress = b_val * d_plus
        shear = k_w * f * lam * omega * Z

        KN = C @ N
        R = ti.Vector.zero(self.float_ti, 9)
        R_sig = sigma - sigma_trial + lam * KN
        for i in ti.static(range(6)):
            R[i] = R_sig[i]
        R[6] = phi
        R[7] = (one - f) * S * da - lam * psi
        R[8] = f - f0 - growth - strain - stress - shear

        J = ti.Matrix.zero(self.float_ti, 9, 9)
        block = lam * (C @ N_sig)
        col_a = lam * (C @ (N_a + S_tot * N_S))
        col_f = lam * (C @ N_f)
        row_f_sig = (
            -(one - f) * lam * tau_sig
            - bd * m_vec
            - k_w * f * lam * (Z * omega_sig + omega * Z_sig)
        )
        row_w_sig = -lam * psi_sig
        for i in ti.static(range(6)):
            for j in ti.static(range(6)):
                J[i, j] = block[i, j]
            J[i, i] += one
            J[i, 6] = KN[i]
            J[i, 7] = col_a[i]
            J[i, 8] = col_f[i]
            J[6, i] = gN[i]
            J[7, i] = row_w_sig[i]
            J[8, i] = row_f_sig[i]
        J[6, 7] = phi_q * q_a + phi_s * S_tot
        J[6, 8] = phi_f
        J[7, 6] = -psi
        J[7, 7] = (one - f) * (S + da * S_tot) - lam * (psi_a + S_tot * psi_S)
        J[7, 8] = -S * da - lam * psi_f
        J[8, 6] = -(one - f) * tau - k_w * f * omega * Z
        J[8, 7] = (
            -(one - f) * lam * (tau_a + S_tot * tau_S)
            - (a_val + a_der * da)
            - bd * S_tot
            - k_w * f * lam * omega * (Z_a + S_tot * Z_S)
        )
        J[8, 8] = (
            one
            + lam * tau
            - (one - f) * lam * tau_f
            - k_w * lam * omega * Z
            - k_w * f * lam * omega * Z_f
        )

        # Piece-data partials, Delta_alpha held fixed.
        dR_dS = ti.Vector.zero(self.float_ti, 9)
        dR_da0 = ti.Vector.zero(self.float_ti, 9)
        KNS = lam * (C @ N_S)
        KNa0 = lam * (C @ (N_a + S_alpha * N_S))
        for i in ti.static(range(6)):
            dR_dS[i] = KNS[i]
            dR_da0[i] = KNa0[i]
        dR_dS[6] = phi_s
        dR_dS[7] = (one - f) * da - lam * psi_S
        dR_dS[8] = -(one - f) * lam * tau_S - bd - k_w * f * lam * omega * Z_S
        dR_da0[6] = phi_q * q_a + phi_s * S_alpha
        dR_da0[7] = (one - f) * da * S_alpha - lam * (psi_a + S_alpha * psi_S)
        dR_da0[8] = (
            -(one - f) * lam * (tau_a + S_alpha * tau_S)
            - a_der * da
            - bd * S_alpha
            - k_w * f * lam * omega * (Z_a + S_alpha * Z_S)
        )

        ok = admissible
        if not (zero < S):  # also rejects NaN
            ok = 0
        return self.eval_type(
            R=R,
            J=J,
            dR_dS=dR_dS,
            dR_dalpha0=dR_da0,
            dR_dchi0=bc,
            S=S,
            S_alpha=S_alpha,
            S_r=S_r,
            p=p,
            Phi=phi,
            psi=psi,
            tau=tau,
            growth=growth,
            strain=strain,
            stress=stress,
            shear=shear,
            D=d_load,
            B=b_val,
            admissible=ok,
            apex=apex,
            shear_cut=shear_cut,
        )

    @ti.func
    def _scaled_residual(self, R, da, sigma_ref, deps_norm):
        """``r = (|R_sigma|/sigma_ref, |R_Phi|, |R_W|/(sigma_ref eps_ref), |R_f|)``."""

        eps_ref = ti.max(ti.max(deps_norm, da), self._c(self.eps))
        r_sig = ti.abs(R[0])
        for i in ti.static(range(1, 6)):
            r_sig = ti.max(r_sig, ti.abs(R[i]))
        return ti.Vector(
            [
                r_sig / sigma_ref,
                ti.abs(R[6]),
                ti.abs(R[7]) / (sigma_ref * eps_ref),
                ti.abs(R[8]),
            ]
        )

    @ti.func
    def _admissible_point(self, z, ev, band_f):
        ok = ev.admissible == 1
        for i in ti.static(range(9)):
            ok = ok and self._finite(z[i]) and self._finite(ev.R[i])
        ok = ok and z[6] >= self._c(0.0) and z[7] >= self._c(0.0)
        ok = ok and z[8] >= -band_f and z[8] < self._c(1.0)
        return ok

    @ti.func
    def _piece_solve(
        self,
        sigma_c,
        alpha_c,
        f_c,
        chi_c,
        isnuc,
        deps_piece,
        dt_k,
        fraction,
        active,
        temperature,
        yield_scale,
        crit_params,
        row,
        max_iter,
        tol,
        tol_phi,
        knot_search,
        has_ceiling,
        c_deps,
        dt_beta,
    ):
        """One piece on ``(deps_piece, dt_k)``: elastic gate, then bounded damped Newton.

        ``knot_search``, ``has_ceiling``, ``c_deps`` (``C beta Delta eps``) and
        ``dt_beta`` describe the knot slope ``d Delta_alpha / d fraction``, which a
        converged plastic piece solves with its final LU on the Newton solve's single call
        site: ``J x = [C deps; 0; 0; 0] - dR/dS S_fraction``. The explicit core factors
        its final J only when :meth:`_complete_step` will read the slope, i.e. during a
        knot search or when the piece crosses its ceiling.
        """

        zero = self._c(0.0)
        one = self._c(1.0)
        half = self._c(0.5)
        out = self.piece_type()
        out.dt = dt_k
        out.fraction = fraction

        sigma_trial = sigma_c + self.stiffness_p(crit_params) @ deps_piece
        S_trial, _slope = self._static_strength_p(alpha_c, temperature, yield_scale, crit_params)
        q_trial = self._criterion_value(sigma_trial, alpha_c, active, crit_params)
        p_trial = self.potential.pressure(sigma_trial)
        phi_trial = self.potential.phi_p(
            q_trial,
            p_trial,
            S_trial,
            f_c,
            row[_ROW_INDEX["q1"]],
            row[_ROW_INDEX["q2"]],
            row[_ROW_INDEX["fc"]],
            row[_ROW_INDEX["xk"]],
        )
        deps_norm = ti.abs(deps_piece[0])
        trial_max = ti.abs(sigma_trial[0])
        valid = (dt_k > zero) and self._finite(dt_k) and (S_trial > zero)
        valid = valid and self._finite(S_trial) and self._finite(q_trial)
        for i in ti.static(range(6)):
            deps_norm = ti.max(deps_norm, ti.abs(deps_piece[i]))
            trial_max = ti.max(trial_max, ti.abs(sigma_trial[i]))
            valid = valid and self._finite(sigma_trial[i])
        sigma_ref = ti.max(trial_max, S_trial)
        out.sigma_trial = sigma_trial
        out.sigma_ref = sigma_ref
        out.S_trial = S_trial
        out.phi_trial = phi_trial
        out.valid = 1 if valid else 0
        out.z = ti.Vector([zero for _ in range(9)])
        for i in ti.static(range(6)):
            out.z[i] = sigma_trial[i]
        out.z[8] = f_c

        ordered_trial = valid and not isnan_as(phi_trial, self.float_ti)
        elastic = ordered_trial and (phi_trial <= tol_phi)
        if elastic:
            out.S_alpha = _slope
            out.elastic = 1
            out.converged = 1
        elif ordered_trial:
            band_f = self._c(_PROJECTION_BAND * self.eps) * ti.max(one, f_c)
            seed_da = self._rate_floor_p(crit_params) * dt_k
            pivot_tol = self._c(_PIVOT_EPS_MULTIPLE * self.eps)
            armijo = self._c(_ARMIJO)

            attempt = 0
            z = out.z
            cand = z
            dz = ti.Vector([zero for _ in range(9)])
            t = one
            mode = 0  # 0: evaluate a seed; 1: evaluate a line-search candidate
            merit = zero
            iterations = 0
            ls_count = 0
            evaluations = 0
            done = False
            converged = False
            cur = self.eval_type()
            lu = cur.J
            perm = ti.Vector([0, 1, 2, 3, 4, 5, 6, 7, 8], ti.i32)
            rs = cur.R
            cs = cur.R
            lu_ok = 0
            min_pivot = zero
            fraction_slope = zero

            ti.loop_config(serialize=True)
            for _trip in range(self.newton_trip_bound):
                if done:
                    break
                point = z
                if mode == 1:
                    point = cand
                # Declared before the ti.static branch so it is in scope after it;
                # see lesson L443
                ev = self.eval_type()
                if ti.static(self.explicit_global):
                    ev = self._eval_residual(
                        point,
                        sigma_trial,
                        alpha_c,
                        f_c,
                        chi_c,
                        dt_k,
                        isnuc,
                        active,
                        temperature,
                        yield_scale,
                        crit_params,
                        row,
                    )
                else:
                    ev = self._eval_system(
                        point,
                        sigma_trial,
                        alpha_c,
                        f_c,
                        chi_c,
                        dt_k,
                        isnuc,
                        active,
                        temperature,
                        yield_scale,
                        crit_params,
                        row,
                    )
                evaluations += 1
                r = self._scaled_residual(ev.R, point[7], sigma_ref, deps_norm)
                admissible = self._admissible_point(point, ev, band_f)
                accept = False
                failed_attempt = False
                if mode == 0:
                    if admissible:
                        accept = True
                    else:
                        failed_attempt = True
                else:
                    m_c = r.dot(r)
                    if admissible and self._finite(m_c) and m_c <= (one - armijo * t) * merit:
                        accept = True
                    else:
                        ls_count += 1
                        t *= half
                        if ls_count > self.line_search_steps:
                            failed_attempt = True
                        else:
                            cand = z + t * dz
                if accept:
                    z = point
                    need_factor = True
                    if ti.static(self.explicit_global):
                        # An unconverged point needs J for the Newton step; a converged one
                        # only when the knot slope will be read. The commit data (R, S, p,
                        # ...) stay those of the residual evaluation.
                        need_step = r.max() > tol and iterations < max_iter
                        want_slope = (
                            r.max() <= tol
                            and point[6] > zero
                            and point[7] > zero
                            and (knot_search or (has_ceiling == 1 and alpha_c + point[7] > active))
                        )
                        need_factor = need_step or want_slope
                        if need_factor:
                            full = self._eval_system(
                                point,
                                sigma_trial,
                                alpha_c,
                                f_c,
                                chi_c,
                                dt_k,
                                isnuc,
                                active,
                                temperature,
                                yield_scale,
                                crit_params,
                                row,
                            )
                            if need_step:
                                ev = full
                            else:
                                ev.J = full.J
                                ev.dR_dS = full.dR_dS
                                ev.dR_dalpha0 = full.dR_dalpha0
                                ev.dR_dchi0 = full.dR_dchi0
                    cur = ev
                    merit = r.dot(r)
                    lu_ok = 0
                    if ti.static(self.explicit_global):
                        if not need_factor:
                            lu = ev.J
                            rs = ti.Vector.zero(self.float_ti, 9)
                            cs = ti.Vector.zero(self.float_ti, 9)
                            min_pivot = zero
                    if need_factor:
                        finite_j = True
                        for i, j in ti.static(ti.ndrange(9, 9)):
                            finite_j = finite_j and self._finite(ev.J[i, j])
                        if finite_j:
                            lu, perm, rs, cs, lu_ok, min_pivot = lu9_factor(
                                ev.J, pivot_tol, self.native_lu9
                            )
                    # One solve site serves the Newton step and the converged knot slope.
                    rhs = -ev.R
                    newton_step = False
                    slope_step = False
                    if r.max() <= tol:
                        converged = True
                        done = True
                        if lu_ok == 1 and point[6] > zero and point[7] > zero:
                            s_frac = -ev.S_r * point[7] / (dt_k * dt_k) * dt_beta
                            rhs = -s_frac * ev.dR_dS
                            for i in ti.static(range(6)):
                                rhs[i] += c_deps[i]
                            slope_step = True
                    elif iterations >= max_iter or lu_ok == 0:
                        failed_attempt = True
                    else:
                        newton_step = True
                    if newton_step or slope_step:
                        dz = lu9_solve(lu, perm, rs, cs, rhs, self.native_lu9)
                        if slope_step:
                            fraction_slope = dz[7]
                        else:
                            finite_dz = True
                            for i in ti.static(range(9)):
                                finite_dz = finite_dz and self._finite(dz[i])
                            if finite_dz:
                                iterations += 1
                                ls_count = 0
                                t = one
                                cand = z + dz
                                mode = 1
                            else:
                                failed_attempt = True
                if failed_attempt and not done:
                    if attempt == 0 and max_iter > 1 and seed_da > zero:
                        attempt = 1
                        z = out.z
                        z[7] = seed_da
                        mode = 0
                        iterations = 0
                        ls_count = 0
                    else:
                        done = True

            out.evaluations = evaluations
            out.attempt = attempt
            if converged and z[6] > zero and z[7] > zero:
                out.converged = 1
                out.z = z
                out.R = cur.R
                out.J = cur.J
                out.lu = lu
                out.perm = perm
                out.row_scale = rs
                out.col_scale = cs
                out.lu_ok = lu_ok
                out.min_pivot = min_pivot
                out.fraction_slope = fraction_slope
                out.dR_dS = cur.dR_dS
                out.dR_dalpha0 = cur.dR_dalpha0
                out.dR_dchi0 = cur.dR_dchi0
                out.S = cur.S
                out.S_alpha = cur.S_alpha
                out.S_r = cur.S_r
                out.p = cur.p
                out.Phi = cur.Phi
                out.psi = cur.psi
                out.tau = cur.tau
                out.growth = cur.growth
                out.strain = cur.strain
                out.stress = cur.stress
                out.shear = cur.shear
                out.D = cur.D
                out.B = cur.B
                out.iterations = iterations
                out.apex = cur.apex
                out.shear_cut = cur.shear_cut
                if ti.static(self.stress_nucleation):
                    kink = (isnuc == 1) and (row[_ROW_INDEX["f_N_stress"]] > zero)
                    kink = kink and (ti.abs(cur.D) <= tol * sigma_ref)
                    out.stress_kink = 1 if kink else 0
        return out

    @ti.func
    def _complete_step(
        self,
        sigma_n,
        alpha_n,
        f_n,
        chi_n,
        isnuc,
        beta,
        delta_eps,
        dt,
        temperature,
        yield_scale,
        crit_params,
        row,
        max_iter,
        tol,
        tol_phi,
    ):
        """Complete step on ``(beta Delta eps, beta dt)`` from the committed old state, with knot splitting.

        A crossing of a coefficient knot is bracketed and landed by safeguarded
        Newton on the fraction; a no-root crossing is skipped and counted. Any
        non-converged piece or exhausted landing fails the whole step.
        """

        zero = self._c(0.0)
        one = self._c(1.0)
        half = self._c(0.5)
        step = self.step_type()
        step.sigma = sigma_n
        step.alpha = alpha_n
        step.f = f_n
        step.valid = 1
        step.tangent_valid = 1
        sensitivity = ti.Matrix.zero(self.float_ti, 10, 6)
        if ti.static(self.want_tangent):
            step.tangent_ok = 1

        deps = beta * delta_eps
        dt_beta = beta * dt
        c_deps = self.stiffness_p(crit_params) @ deps
        landing_tol = ti.max(tol, ti.cast(self.tol_floor, self.float_ti))
        refine_tol = ti.min(ti.cast(self.knot_refine_tol, self.float_ti), landing_tol)
        jump_margin = self._c(_KNOT_JUMP_MARGIN)
        collapse = self._c(_KNOT_COLLAPSE_EPS * self.eps)

        ceiling, has_ceiling = self._segment_ceiling(alpha_n)
        sigma_c = sigma_n
        alpha_c = alpha_n
        f_c = f_n
        chi_c = chi_n
        consumed = zero
        searching = False
        probes = 0
        fraction_lo = zero
        fraction_hi = zero
        dlam_hi = zero
        previous_residual = zero
        newton_fraction = zero
        newton_ready = False
        # Try the bracket endpoint with the smaller residual first: for convex
        # Delta_alpha(w) the lower-side candidate overshoots and degrades to bisection.
        newton_hi = zero
        newton_hi_ready = False
        residual_hi = zero
        newton_lo = zero
        newton_lo_ready = False
        residual_lo = zero
        force_bisect = False
        done = False
        failed = False
        first = True

        ti.loop_config(serialize=True)
        for _trip in range(self.knot_trip_bound):
            if done or failed:
                break
            target = ceiling - alpha_c
            fraction = one - consumed
            width = fraction_hi - fraction_lo
            if searching:
                fraction = half * (fraction_lo + fraction_hi)
                if not force_bisect:
                    hi_inside = (
                        newton_hi_ready and newton_hi > fraction_lo and newton_hi < fraction_hi
                    )
                    lo_inside = (
                        newton_lo_ready and newton_lo > fraction_lo and newton_lo < fraction_hi
                    )
                    if hi_inside and (not lo_inside or residual_hi <= residual_lo):
                        fraction = newton_hi
                    elif lo_inside:
                        fraction = newton_lo
            pc = self._piece_solve(
                sigma_c,
                alpha_c,
                f_c,
                chi_c,
                isnuc,
                fraction * deps,
                fraction * dt_beta,
                fraction,
                ceiling,
                temperature,
                yield_scale,
                crit_params,
                row,
                max_iter,
                tol,
                tol_phi,
                searching,
                has_ceiling,
                c_deps,
                dt_beta,
            )
            step.knot_probes += 1
            step.evaluations += pc.evaluations
            if first:
                step.first_S_trial = pc.S_trial
                step.first_phi_trial = pc.phi_trial
                step.first_p_trial = self.potential.pressure(pc.sigma_trial)
                first = False
            if pc.valid == 0:
                step.valid = 0
            dlam = pc.z[7]
            plastic = pc.elastic == 0
            # d Delta_alpha / d fraction, solved by _piece_solve with the final LU.
            fraction_slope = zero
            usable_slope = False
            if plastic and pc.converged == 1 and pc.lu_ok == 1:
                fraction_slope = pc.fraction_slope
                usable_slope = self._finite(fraction_slope) and fraction_slope > zero

            action = 0  # 0: bracket/detect, 1: commit a landing, 2: commit the final piece
            skip_knot = False
            if pc.converged == 0:
                failed = True
            elif searching:
                residual = dlam - target
                residual_abs = ti.abs(residual)
                stagnated = (residual_abs <= landing_tol * target) and (
                    residual_abs >= half * previous_residual
                )
                if plastic and (residual_abs <= refine_tol * target or stagnated):
                    action = 1
                elif (
                    plastic
                    and residual > zero
                    and usable_slope
                    and residual > jump_margin * fraction_slope * width
                ) or (width <= collapse * ti.max(one, ti.abs(fraction_hi))):
                    skip_knot = True
                else:
                    if residual < zero:
                        fraction_lo = fraction
                    else:
                        fraction_hi = fraction
                        dlam_hi = dlam
                    force_bisect = (fraction_hi - fraction_lo) > half * width
                    previous_residual = residual_abs
                    newton_ready = False
                    if plastic and usable_slope:
                        newton_fraction = fraction - residual / fraction_slope
                        newton_ready = True
                    if residual < zero:
                        newton_lo = newton_fraction
                        newton_lo_ready = newton_ready
                        residual_lo = residual_abs
                    else:
                        newton_hi = newton_fraction
                        newton_hi_ready = newton_ready
                        residual_hi = residual_abs
                    probes += 1
                    if probes >= self.knot_probe_budget:
                        failed = True
            elif has_ceiling == 1 and plastic and alpha_c + dlam > ceiling:
                fraction_lo = zero
                fraction_hi = fraction
                dlam_hi = dlam
                previous_residual = ti.abs(dlam - target)
                searching = True
                probes = 0
                force_bisect = False
                newton_ready = False
                if usable_slope:
                    newton_fraction = fraction - (dlam - target) / fraction_slope
                    newton_ready = True
                newton_hi = newton_fraction
                newton_hi_ready = newton_ready
                residual_hi = previous_residual
                newton_lo_ready = False
            else:
                action = 2

            if skip_knot:
                jump_dlam = dlam_hi
                if plastic and dlam > target and dlam < dlam_hi:
                    jump_dlam = dlam
                ceiling, has_ceiling = self._segment_ceiling(alpha_c + jump_dlam)
                step.knot_skips += 1
                searching = False
                probes = 0
                newton_ready = False
                newton_hi_ready = False
                newton_lo_ready = False
                force_bisect = False

            if action != 0:
                committed_da = dlam
                alpha_next = alpha_c + dlam
                if action == 1:
                    committed_da = target
                    alpha_next = ceiling
                f_next = f_c
                sigma_next = pc.sigma_trial
                chi_next = pc.S_trial + self.potential.pressure(pc.sigma_trial)
                if plastic:
                    sigma_next = ti.Vector([pc.z[i] for i in range(6)])
                    f_next = pc.z[8]
                    if f_next < zero:
                        # In-band negative root (f >= -band_f): project and report.
                        f_next = zero
                        step.projected = 1
                    chi_next = pc.S + pc.p
                    step.w_inc += (one - f_next) * pc.S * committed_da
                    step.plastic = 1
                    step.lam = pc.z[6]
                    step.iterations += pc.iterations
                    if pc.apex == 1:
                        step.apex = 1
                    if pc.shear_cut == 1:
                        step.shear_cut = 1
                    if pc.stress_kink == 1:
                        step.stress_kink = 1
                if ti.static(self.want_tangent):
                    sensitivity, tangent_valid = self.compose_piece_tangent(
                        pc,
                        sensitivity,
                        beta,
                        delta_eps,
                        dt,
                        1 if action == 1 else 0,
                        alpha_c,
                        temperature,
                        yield_scale,
                        crit_params,
                    )
                    if tangent_valid == 0:
                        # A singular required factor fails the step; not a physical failure.
                        failed = True
                        step.valid = 0
                        step.tangent_valid = 0
                    if pc.apex == 1 or pc.shear_cut == 1 or pc.stress_kink == 1:
                        step.tangent_ok = 0
                    if plastic and pc.z[8] < zero:
                        # Projection is an active bound; history f is clamped.
                        for j in ti.static(range(6)):
                            sensitivity[7, j] = zero
                sigma_c = sigma_next
                alpha_c = alpha_next
                f_c = f_next
                chi_c = chi_next
                consumed += fraction
                step.dalpha += committed_da
                step.last = pc
                if action == 1:
                    step.knot_landings += 1
                    searching = False
                    probes = 0
                    ceiling, has_ceiling = self._segment_ceiling(ceiling)
                    if (one - consumed) <= zero:
                        done = True
                else:
                    done = True

        if done and not failed:
            step.converged = 1
            step.valid = 1
            step.sigma = sigma_c
            step.alpha = alpha_c
            step.f = f_c
            step.chi = chi_c
            if ti.static(self.want_tangent):
                if step.knot_skips > 0:
                    step.tangent_ok = 0
                if step.tangent_ok == 1:
                    for i, j in ti.static(ti.ndrange(6, 6)):
                        step.Cep[i, j] = sensitivity[i, j]
        else:
            step.converged = 0
            step.tangent_ok = 0
            step.sigma = sigma_n
            step.alpha = alpha_n
            step.f = f_n
            step.dalpha = zero
            step.w_inc = zero
            step.lam = zero
            step.plastic = 0
            step.projected = 0
            step.knot_skips = 0
            step.knot_landings = 0
        return step

    @ti.func
    def integrate_step(self, sigma_n, delta_eps, state_n, dt, yield_scale, crit_params):
        """One constitutive step with the constructor card and configured controls."""

        return self.integrate_step_p(
            sigma_n,
            delta_eps,
            state_n,
            dt,
            yield_scale,
            crit_params,
            self.baked_row(),
            -1,
            self._c(-1.0),
        )

    @ti.func
    def integrate_step_p(
        self,
        sigma_n,
        delta_eps,
        state_n,
        dt,
        yield_scale,
        crit_params,
        row,
        max_iter_override,
        tol_override,
    ):
        """One constitutive step with an explicit parameter row and runtime overrides.

        ``row`` must be ``GeneralizedGTNParams.row()`` of a validated card (not
        checked on device). Non-negative ``max_iter_override`` (<= configured) and
        ``tol_override`` (>= tol floor) replace the configured controls.
        Isothermal: the carrier is evaluated at ``state_n.T`` and ``T`` is unchanged.
        """

        zero = self._c(0.0)
        one = self._c(1.0)
        half = self._c(0.5)
        max_iter = self.max_iter
        if max_iter_override >= 0 and max_iter_override <= self.max_iter:
            max_iter = max_iter_override
        tol = ti.cast(self.tol_R, self.float_ti)
        if tol_override >= zero:
            tol = ti.max(tol_override, ti.cast(self.tol_floor, self.float_ti))
        tol_phi = tol
        if ti.static(self.tol_phi_explicit):
            tol_phi = ti.max(ti.cast(self.tol_phi, self.float_ti), tol)
        temperature = state_n.T
        fstar_fail = row[_ROW_INDEX["fstar_fail"]]
        fc = row[_ROW_INDEX["fc"]]
        xk = row[_ROW_INDEX["xk"]]

        res = self.result_type()
        res.sigma = sigma_n
        res.alpha = state_n.alpha
        res.f = state_n.f
        res.alphadot = state_n.alphadot
        res.T = state_n.T
        res.W = state_n.W
        res.chi_max = state_n.chi_max
        res.isnuc = state_n.isnuc
        res.material_failed = state_n.material_failed
        res.beta = zero
        fs_n, _dfs_n = self.potential.fstar_p(state_n.f, fc, xk)
        res.fstar = fs_n

        valid = (dt > zero) and self._finite(dt)
        valid = valid and self._finite(yield_scale)
        valid = valid and self._finite(state_n.alpha) and state_n.alpha >= zero
        valid = valid and self._finite(state_n.f) and state_n.f >= zero and state_n.f < one
        valid = valid and self._finite(state_n.alphadot) and self._finite(state_n.W)
        valid = valid and self._finite(state_n.chi_max) and self._finite(state_n.T)
        for i in ti.static(range(6)):
            valid = valid and self._finite(sigma_n[i]) and self._finite(delta_eps[i])

        if state_n.material_failed == 1:
            # No return: the committed boundary state, converged, zero tangent.
            res.converged = 1
            res.status = STATUS_ALREADY_FAILED
        elif not valid or not (fs_n < fstar_fail):
            res.status = STATUS_INADMISSIBLE_INPUT
        else:
            S_n = self._old_strength_p(
                state_n.alpha, state_n.alphadot, temperature, yield_scale, crit_params
            )
            chi0 = S_n + self.potential.pressure(sigma_n)
            if not (self._finite(S_n) and S_n > zero):
                res.status = STATUS_INADMISSIBLE_INPUT
            else:
                eps_f = self._c(_FAILURE_TOL_EPS * self.eps)
                tol_f = ti.max(
                    ti.cast(self.failure_residual_tol, self.float_ti) * ti.max(one, xk),
                    eps_f * ti.max(one, fstar_fail),
                )
                tol_beta = ti.max(ti.cast(self.failure_fraction_tol, self.float_ti), eps_f)
                k_cells = ti.cast(self.failure_K, self.float_ti)

                # Localization phase 0: full step; 1: forward march; 2: bisection; 3: done.
                phase = 0
                march = 1
                full_converged = 0
                full_g = zero
                full_sigma = sigma_n
                full_da = zero
                full_f = zero
                full_w = zero
                full_lam = zero
                lo = zero
                g_lo = fs_n - fstar_fail
                lo_sigma = sigma_n
                lo_da = zero
                lo_f = state_n.f
                lo_w = zero
                lo_lam = zero
                hi = one
                g_hi = zero
                hi_sigma = sigma_n
                hi_da = zero
                hi_f = zero
                hi_w = zero
                hi_lam = zero
                best_beta = zero
                best_g = zero
                best_sigma = sigma_n
                best_da = zero
                best_f = zero
                best_w = zero
                best_lam = zero
                accepted = False
                failed = False

                ti.loop_config(serialize=True)
                for _trip in range(self.failure_trip_bound):
                    if phase == 3:
                        break
                    beta = one
                    run_probe = True
                    if phase == 1:
                        beta = ti.cast(march, self.float_ti) / k_cells
                        if march >= self.failure_K:
                            beta = one
                            run_probe = False
                    elif phase == 2:
                        beta = lo + half * (hi - lo)

                    p_conv = full_converged
                    p_sigma = full_sigma
                    p_da = full_da
                    p_f = full_f
                    p_w = full_w
                    p_lam = full_lam
                    p_g = full_g
                    if run_probe:
                        st = self._complete_step(
                            sigma_n,
                            state_n.alpha,
                            state_n.f,
                            chi0,
                            state_n.isnuc,
                            beta,
                            delta_eps,
                            dt,
                            temperature,
                            yield_scale,
                            crit_params,
                            row,
                            max_iter,
                            tol,
                            tol_phi,
                        )
                        res.newton_evaluations += st.evaluations
                        if phase > 0:
                            res.localization_probes += 1
                        fs_p, _dfs_p = self.potential.fstar_p(st.f, fc, xk)
                        p_conv = st.converged
                        p_sigma = st.sigma
                        p_da = st.dalpha
                        p_f = st.f
                        p_w = st.w_inc
                        p_lam = st.lam
                        p_g = fs_p - fstar_fail
                        if phase == 0:
                            res.full_converged = p_conv
                            full_converged = p_conv
                            full_sigma = p_sigma
                            full_da = p_da
                            full_f = p_f
                            full_w = p_w
                            full_lam = p_lam
                            full_g = p_g
                            res.S_trial = st.first_S_trial
                            res.phi_trial = st.first_phi_trial
                            if st.converged == 1 and (st.plastic == 0 or p_g < zero):
                                res.sigma = st.sigma
                                res.alpha = st.alpha
                                res.f = st.f
                                res.W = state_n.W + st.w_inc
                                res.lam = st.lam
                                res.dalpha = st.dalpha
                                res.beta = one
                                res.converged = 1
                                res.iterations = st.iterations
                                res.knot_skips = st.knot_skips
                                res.knot_probes = st.knot_probes
                                res.knot_landings = st.knot_landings
                                res.porosity_projected = st.projected
                                res.apex = st.apex
                                res.shear_cut = st.shear_cut
                                res.stress_kink = st.stress_kink
                                res.last = st.last
                                if ti.static(self.want_tangent):
                                    res.Cep = st.Cep
                                    res.tangent_ok = st.tangent_ok
                                fs_c, _dfs_c = self.potential.fstar_p(st.f, fc, xk)
                                res.fstar = fs_c
                                chi = zero
                                if st.plastic == 1:
                                    res.plastic = 1
                                    res.status = STATUS_PLASTIC
                                    res.alphadot = st.dalpha / dt
                                    S_new = self._old_strength_p(
                                        st.alpha,
                                        res.alphadot,
                                        temperature,
                                        yield_scale,
                                        crit_params,
                                    )
                                    chi = S_new + self.potential.pressure(st.sigma)
                                else:
                                    res.status = STATUS_ELASTIC
                                    res.alphadot = zero
                                    chi = st.first_S_trial + st.first_p_trial
                                res.chi = chi
                                res.isnuc = 1 if chi > state_n.chi_max else 0
                                res.chi_max = ti.max(state_n.chi_max, chi)
                                phase = 3
                            elif st.valid == 0:
                                failed = True
                            else:
                                # Converged past fstar_fail, or not converged: localize.
                                phase = 1
                                march = 1
                    if phase == 1 and not (run_probe and _trip == 0):
                        if p_conv == 0:
                            failed = True
                        elif g_lo < zero and p_g >= zero:
                            hi = beta
                            g_hi = p_g
                            hi_sigma = p_sigma
                            hi_da = p_da
                            hi_f = p_f
                            hi_w = p_w
                            hi_lam = p_lam
                            phase = 2
                            best_beta = lo
                            best_g = g_lo
                            best_sigma = lo_sigma
                            best_da = lo_da
                            best_f = lo_f
                            best_w = lo_w
                            best_lam = lo_lam
                            if ti.abs(g_hi) < ti.abs(best_g):
                                best_beta = hi
                                best_g = g_hi
                                best_sigma = hi_sigma
                                best_da = hi_da
                                best_f = hi_f
                                best_w = hi_w
                                best_lam = hi_lam
                        else:
                            lo = beta
                            g_lo = p_g
                            lo_sigma = p_sigma
                            lo_da = p_da
                            lo_f = p_f
                            lo_w = p_w
                            lo_lam = p_lam
                            march += 1
                            if march > self.failure_K:
                                failed = True
                    elif phase == 2 and run_probe and _trip > 0 and beta < hi and beta > lo:
                        if p_conv == 0:
                            failed = True
                        else:
                            res.localization_bisections += 1
                            if ti.abs(p_g) < ti.abs(best_g):
                                best_beta = beta
                                best_g = p_g
                                best_sigma = p_sigma
                                best_da = p_da
                                best_f = p_f
                                best_w = p_w
                                best_lam = p_lam
                            if p_g < zero:
                                lo = beta
                                g_lo = p_g
                            else:
                                hi = beta
                                g_hi = p_g
                    if phase == 2 and not failed:
                        if ti.abs(best_g) <= tol_f and (hi - lo) <= tol_beta * ti.max(
                            one, ti.abs(hi)
                        ):
                            accepted = True
                            phase = 3
                        elif res.localization_bisections >= self.failure_max_bisections:
                            failed = True
                    if failed:
                        phase = 3

                if accepted:
                    # Failure commit: boundary probe's f, frozen nucleation history, zero tangent.
                    res.sigma = best_sigma
                    res.alpha = state_n.alpha + best_da
                    res.f = best_f
                    res.alphadot = zero
                    if best_beta > zero:
                        res.alphadot = best_da / (best_beta * dt)
                    res.W = state_n.W + best_w
                    res.lam = best_lam
                    res.dalpha = best_da
                    res.beta = best_beta
                    res.fstar = best_g + fstar_fail
                    res.chi_max = state_n.chi_max
                    res.isnuc = state_n.isnuc
                    res.converged = 1
                    res.plastic = 1
                    res.material_failed = 1
                    res.status = STATUS_PHYSICAL_FAILURE
                elif res.converged == 0:
                    res.status = STATUS_NUMERICAL_FAILURE
                    res.sigma = sigma_n
                    res.alpha = state_n.alpha
                    res.f = state_n.f
                    res.alphadot = state_n.alphadot
                    res.W = state_n.W
                    res.chi_max = state_n.chi_max
                    res.isnuc = state_n.isnuc
                    res.fstar = fs_n
                    res.lam = zero
                    res.dalpha = zero
                    res.plastic = 0
                    res.last = self.piece_type()
        return res

    RESULT_SCALAR_FIELDS = (
        "alpha",
        "f",
        "alphadot",
        "T",
        "W",
        "chi_max",
        "lam",
        "dalpha",
        "chi",
        "S_trial",
        "phi_trial",
        "beta",
        "fstar",
    )
    RESULT_INT_FIELDS = (
        "isnuc",
        "material_failed",
        "converged",
        "plastic",
        "status",
        "porosity_projected",
        "tangent_ok",
        "iterations",
        "newton_evaluations",
        "knot_skips",
        "knot_probes",
        "knot_landings",
        "localization_probes",
        "localization_bisections",
        "full_converged",
        "apex",
        "shear_cut",
        "stress_kink",
    )
    PIECE_SCALAR_FIELDS = (
        "dR_dchi0",
        "S",
        "S_alpha",
        "S_r",
        "p",
        "Phi",
        "psi",
        "tau",
        "growth",
        "strain",
        "stress",
        "shear",
        "D",
        "B",
        "S_trial",
        "phi_trial",
        "sigma_ref",
        "dt",
        "fraction",
        "min_pivot",
    )
    PIECE_INT_FIELDS = ("lu_ok", "elastic", "converged", "iterations", "evaluations", "attempt")
    PIECE_VECTOR_FIELDS = ("z", "R", "row_scale", "col_scale", "dR_dS", "dR_dalpha0")
    PIECE_MATRIX_FIELDS = ("J", "lu")

    def _layout(self):
        floats = [("sigma", 6), ("Cep", 36)] + [(name, 1) for name in self.RESULT_SCALAR_FIELDS]
        floats += [("last." + name, 1) for name in self.PIECE_SCALAR_FIELDS]
        floats += [("last.sigma_trial", 6)]
        floats += [("last." + name, 9) for name in self.PIECE_VECTOR_FIELDS]
        floats += [("last." + name, 81) for name in self.PIECE_MATRIX_FIELDS]
        ints = [(name, 1) for name in self.RESULT_INT_FIELDS]
        ints += [("last." + name, 1) for name in self.PIECE_INT_FIELDS]
        ints += [("last.perm", 9)]
        return floats, ints

    def _build_host_kernel(self):
        ft = self.float_ti
        floats, ints = self._layout()
        float_offsets = []
        offset = 0
        for name, size in floats:
            float_offsets.append((name, size, offset))
            offset += size
        n_float = offset
        int_offsets = []
        offset = 0
        for name, size in ints:
            int_offsets.append((name, size, offset))
            offset += size
        n_int = offset
        state_type = self.state_type
        # The criterion row (Hill48, Yld) travels as a kernel argument; J2 and Nixon take
        # the scalar placeholder.
        crit_row = criterion_param_values(self.criterion)
        n_crit = 0 if crit_row is None else len(crit_row)

        def _get(res, dotted):
            obj = res
            for part in dotted.split("."):
                obj = getattr(obj, part)
            return obj

        @ti.kernel
        def run(
            sig_in: ti.types.ndarray(dtype=ft, ndim=2),
            deps_in: ti.types.ndarray(dtype=ft, ndim=2),
            state_f: ti.types.ndarray(dtype=ft, ndim=2),
            state_i: ti.types.ndarray(dtype=ti.i32, ndim=2),
            ctrl: ti.types.ndarray(dtype=ft, ndim=2),
            row_in: ti.types.ndarray(dtype=ft, ndim=1),
            crit_in: ti.types.ndarray(dtype=ft, ndim=1),
            max_iter_override: ti.i32,
            tol_override: ft,
            out_f: ti.types.ndarray(dtype=ft, ndim=2),
            out_i: ti.types.ndarray(dtype=ti.i32, ndim=2),
        ):
            for point in range(sig_in.shape[0]):
                sigma_n = ti.Vector.zero(ft, 6)
                deps = ti.Vector.zero(ft, 6)
                for k in ti.static(range(6)):
                    sigma_n[k] = sig_in[point, k]
                    deps[k] = deps_in[point, k]
                state = state_type(
                    alpha=state_f[point, 0],
                    f=state_f[point, 1],
                    alphadot=state_f[point, 2],
                    T=state_f[point, 3],
                    W=state_f[point, 4],
                    chi_max=state_f[point, 5],
                    isnuc=state_i[point, 0],
                    material_failed=state_i[point, 1],
                )
                row = ti.Vector.zero(ft, _ROW_SIZE)
                for k in ti.static(range(_ROW_SIZE)):
                    row[k] = row_in[k]
                res = self.integrate_step_p(
                    sigma_n,
                    deps,
                    state,
                    ctrl[point, 0],
                    ctrl[point, 1],
                    _host_criterion_params(crit_in, n_crit, ft),
                    row,
                    max_iter_override,
                    tol_override,
                )
                for name, size, base in ti.static(float_offsets):
                    value = _get(res, name)
                    if ti.static(size == 1):
                        out_f[point, base] = value
                    elif ti.static(size == 36):
                        for i, j in ti.static(ti.ndrange(6, 6)):
                            out_f[point, base + 6 * i + j] = value[i, j]
                    elif ti.static(size == 81):
                        for i, j in ti.static(ti.ndrange(9, 9)):
                            out_f[point, base + 9 * i + j] = value[i, j]
                    else:
                        for k in ti.static(range(size)):
                            out_f[point, base + k] = value[k]
                for name, size, base in ti.static(int_offsets):
                    value = _get(res, name)
                    if ti.static(size == 1):
                        out_i[point, base] = value
                    else:
                        for k in ti.static(range(size)):
                            out_i[point, base + k] = value[k]

        return run, float_offsets, int_offsets, n_float, n_int

    def integrate_steps_host(
        self,
        sigma_n,
        delta_eps,
        states,
        dt,
        yield_scale=1.0,
        *,
        params=None,
        max_iter=None,
        tol=None,
    ):
        """Run ``n`` independent material points through one kernel; returns a list of dicts.

        ``states`` holds mappings with :data:`STATE_FIELDS`; ``params`` must be a
        :class:`GeneralizedGTNParams` (raw rows are refused).
        """

        if self.parameter_payload:
            raise ValueError(
                "Typed palette cores require the device palette gather entry; "
                "integrate_steps_host supplies the criterion row, not a palette payload."
            )
        card = self.params if params is None else params
        if not isinstance(card, GeneralizedGTNParams):
            raise TypeError(
                "params must be a GeneralizedGTNParams instance; the device row is "
                "only ever built from GeneralizedGTNParams.row()."
            )

        npdt = _numpy_dtype(self.float_ti)
        sig = np.ascontiguousarray(np.atleast_2d(sigma_n), dtype=npdt)
        deps = np.ascontiguousarray(np.atleast_2d(delta_eps), dtype=npdt)
        if isinstance(states, dict):
            states = [states]
        n = len(states)
        if sig.shape != (n, 6) or deps.shape != (n, 6):
            raise ValueError("sigma_n and delta_eps must be (n, 6) with n == len(states).")
        state_f = np.zeros((n, 6), dtype=npdt)
        state_i = np.zeros((n, 2), dtype=np.int32)
        ctrl = np.zeros((n, 2), dtype=npdt)
        for k, st in enumerate(states):
            state_f[k] = [st["alpha"], st["f"], st["alphadot"], st["T"], st["W"], st["chi_max"]]
            state_i[k] = [int(st["isnuc"]), int(st["material_failed"])]
            ctrl[k, 0] = np.resize(np.asarray(dt, dtype=float), n)[k]
            ctrl[k, 1] = np.resize(np.asarray(yield_scale, dtype=float), n)[k]
        row = np.asarray(card.row(), dtype=npdt)
        if row.shape != (_ROW_SIZE,):
            raise ValueError(f"GeneralizedGTNParams.row() must have {_ROW_SIZE} columns.")
        if self._host_kernel is None:
            self._host_kernel = self._build_host_kernel()
        run, float_offsets, int_offsets, n_float, n_int = self._host_kernel
        out_f = np.zeros((n, n_float), dtype=npdt)
        out_i = np.zeros((n, n_int), dtype=np.int32)
        mi = -1 if max_iter is None else _non_negative_int("max_iter", max_iter, self.max_iter)
        tl = -1.0 if tol is None else _positive_finite("tol", tol)
        crit_row = criterion_param_values(self.criterion)
        crit = np.asarray(crit_row if crit_row is not None else (0.0,), dtype=npdt)
        run(sig, deps, state_f, state_i, ctrl, row, crit, mi, tl, out_f, out_i)
        results = []
        for k in range(n):
            res = {}
            for name, size, base in float_offsets:
                block = out_f[k, base : base + size].astype(float)
                if size == 1:
                    res[name] = float(block[0])
                elif size == 36:
                    res[name] = block.reshape(6, 6)
                elif size == 81:
                    res[name] = block.reshape(9, 9)
                else:
                    res[name] = block
            for name, size, base in int_offsets:
                block = out_i[k, base : base + size].astype(int)
                res[name] = int(block[0]) if size == 1 else block
            results.append(res)
        return results

    def integrate_step_host(self, sigma_n, delta_eps, state_n, dt, **kwargs):
        """Single material point through :meth:`integrate_steps_host`; returns one dict."""

        return self.integrate_steps_host(
            np.asarray(sigma_n, dtype=float)[None, :],
            np.asarray(delta_eps, dtype=float)[None, :],
            [state_n],
            dt,
            **kwargs,
        )[0]


__all__ = [
    "STATE_FIELDS",
    "STATUS_ALREADY_FAILED",
    "STATUS_ELASTIC",
    "STATUS_INADMISSIBLE_INPUT",
    "STATUS_NUMERICAL_FAILURE",
    "STATUS_PHYSICAL_FAILURE",
    "STATUS_PLASTIC",
    "GeneralizedGTNReturn",
    "lu9_factor",
    "lu9_solve",
    "residual_tolerance",
]
