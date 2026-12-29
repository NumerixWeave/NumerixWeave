"""Phase-field sub-solver: bounded (or linear) damage update at frozen mechanics.

Entry point: :class:`PFFSubSolver`. Its inner stagger re-linearises the constitutive PF
operator at the current phi between bounded solves; the mechanics <-> phi stagger belongs
to :class:`MacroStrainStrategy`. Residuals are reported in units of the PF scale ``a0``.
"""

# No ``from __future__ import annotations``: module-level kernels take ``ti.template()``.

import inspect
import math
from collections.abc import Callable
from typing import Any

import numpy as np
import taichi as ti

from tifft.Sim_managers.config.schema import DamageSolverConfig
from tifft.Sim_managers.factories.solver_factory import SolverBundle
from tifft.Sim_managers.wiring.damage_majorizer import DamageMajorizer
from tisolvers.utils import native_field
from tisolvers.utils.reductions import finite_as, isnan_as

OperatorKernel = Callable[[Any, Any], None]
OperatorBuilder = Callable[[Any, Any, Any], OperatorKernel]
RhsBuilder = Callable[[Any, Any, Any], Any]
LipschitzProvider = Callable[[Any, Any, Any], float]


def _field_ndof(phi: Any) -> int:
    """Number of entries in a scalar field or array."""
    if hasattr(phi, "shape"):
        n = 1
        for size in phi.shape:
            n *= int(size)
        return int(n)
    return int(np.asarray(phi).size)


def _any_nonfinite(*arrays: np.ndarray) -> bool:
    """Whether an array holds a NaN or an infinity (``np.clip`` hides an infinity)."""
    return not all(bool(np.all(np.isfinite(a))) for a in arrays)


def _float_or_none(value: Any) -> float | None:
    """``float(value)`` or None — telemetry coercion, never a control-flow test."""
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def _kkt_certificate_verdict(
    probe: dict[str, Any] | None, tolerance: float | None, *, tighten_max_to_requested: bool = False
) -> dict[str, Any]:
    """:func:`_kkt_certificate_satisfied` plus the thresholds it actually compared.

    In ``combined`` mode the max is compared against the injected gate ``kkt_max_tolerance``,
    not the requested ``kkt_tol``. see lesson L288
    """
    verdict: dict[str, Any] = {
        "satisfied": False,
        "policy": "none",
        "requested": _float_or_none(tolerance),
        "maximum": None,
        "max_tolerance": None,
        "rms": None,
        "rms_tolerance": None,
    }
    if probe is None or tolerance is None:
        return verdict
    combined = "kkt_rms_tolerance" in probe or "kkt_max_tolerance" in probe
    maximum = probe["kkt_over_a0"]
    if combined:
        verdict["policy"] = "combined"
        values = [
            maximum,
            probe.get("kkt_max_tolerance"),
            probe.get("kkt_rms_over_a0"),
            probe.get("kkt_rms_tolerance"),
        ]
        if tighten_max_to_requested and values[1] is not None:
            # Channel-loop stop only: tighten the max to the requested tol, or the committed state
            # has no margin below the acceptance gate. Entry/acceptance certificates keep the gate.
            # see lesson L293
            verdict["max_tolerance_injected"] = _float_or_none(values[1])
            values[1] = min(float(values[1]), float(tolerance))
        verdict["maximum"] = _float_or_none(values[0])
        verdict["max_tolerance"] = _float_or_none(values[1])
        verdict["rms"] = _float_or_none(values[2])
        verdict["rms_tolerance"] = _float_or_none(values[3])
        if any(v is None or not math.isfinite(float(v)) for v in values):
            return verdict
        maximum, max_tol, rms, rms_tol = map(float, values)
        verdict["satisfied"] = 0 <= maximum < max_tol and 0 <= rms < rms_tol
        return verdict
    verdict["policy"] = "scalar"
    verdict["maximum"] = _float_or_none(maximum)
    verdict["max_tolerance"] = float(tolerance)
    verdict["satisfied"] = math.isfinite(float(maximum)) and 0 <= maximum < tolerance
    return verdict


def _kkt_certificate_satisfied(probe: dict[str, Any] | None, tolerance: float | None) -> bool:
    """Certify an entry state; the optional RMS policy requires both explicit norms."""
    return _kkt_certificate_verdict(probe, tolerance)["satisfied"]


def _stamp_certificate(
    probe: dict[str, Any], verdict: dict[str, Any], *, probe_kind: str
) -> dict[str, Any]:
    """Record which threshold decided this build (keys appended, existing order unchanged)."""
    probe["certified"] = bool(verdict["satisfied"])
    probe["certificate_policy"] = verdict["policy"]
    probe["certificate_tolerance"] = verdict["max_tolerance"]
    probe["certificate_rms_tolerance"] = verdict["rms_tolerance"]
    probe["requested_kkt_tol"] = verdict["requested"]
    probe["probe_kind"] = probe_kind
    return probe


def _stamp_inner_exit(
    probe: dict[str, Any],
    raw: dict[str, Any],
    normalized: dict[str, Any],
    call_kwargs: dict[str, Any],
) -> None:
    """Record the inner solve's exit; ``exit_kkt_over_a0`` is its natural-map max, not an L2."""
    probe["solve_certificate_tol"] = _float_or_none(call_kwargs.get("certificate_tol"))
    probe["solve_atol_state"] = _float_or_none(call_kwargs.get("atol_state"))
    probe["exit_kkt_over_a0"] = _float_or_none(raw.get("projected_residual_inf"))
    probe["exit_kkt_rms_over_a0"] = _float_or_none(raw.get("projected_residual_rms"))
    probe["exit_kkt_l2_over_a0"] = _float_or_none(raw.get("projected_residual_l2"))
    probe["exit_stop_reason"] = normalized.get("stop_reason")
    probe["exit_iterations"] = int(normalized.get("iterations", 0))
    probe["exit_converged"] = bool(normalized.get("converged", False))


@ti.kernel
def _max_abs_delta_kernel(a: ti.template(), b: ti.template(), out: ti.template()):
    """``out[0] = max |a - b|``; ``out[1]`` (raw delta sum) goes nonfinite on NaN/inf entries.

    ``atomic_max`` drops NaN operands, so the max alone could falsely report 0.
    """
    out[0] = 0.0
    out[1] = 0.0
    for I in ti.grouped(a):
        delta = a[I] - b[I]
        ti.atomic_max(out[0], ti.abs(delta))
        ti.atomic_add(out[1], delta)


@ti.func
def _finite_at(x: ti.template(), I):
    return finite_as(x[I], x.dtype)


@ti.kernel
def _natural_map_kernel(
    phi: ti.template(),
    lb: ti.template(),
    Ad: ti.template(),
    rhs: ti.template(),
    inv_a0: float,
    ub: float,
    out: ti.template(),
):
    """``N = phi - proj_[lb, ub](phi - (A phi - b) / a0)``; ``out = (max|N|, sum N^2, n_bad)``.

    Zeros of the fixed-step natural map are the KKT points of the bounded problem.

    ``n_bad`` counts the entries whose inputs are not finite; the other two slots mean
    nothing unless it is zero. It cannot be read off ``N``: ``ti.max`` and ``ti.min`` return
    the finite operand when the other is NaN, so a NaN residual at a bound gives ``N = 0``,
    and an infinite one is clipped to the bound. The stored values are tested, not their
    difference, so large finite values that overflow in ``r`` are not counted.
    """
    out[0] = 0.0
    out[1] = 0.0
    out[2] = 0.0
    for I in ti.grouped(phi):
        r = Ad[I] - rhs[I]
        trial = phi[I] - r * inv_a0
        target = ti.min(ti.max(trial, lb[I]), ub)
        n = phi[I] - target
        ti.atomic_max(out[0], ti.abs(n))
        ti.atomic_add(out[1], n * n)
        usable = (
            _finite_at(phi, I)
            and _finite_at(lb, I)
            and _finite_at(Ad, I)
            and _finite_at(rhs, I)
            and not isnan_as(trial, phi.dtype)
        )
        if not usable:
            ti.atomic_add(out[2], 1.0)


@ti.kernel
def _natural_map_field_ub_kernel(
    phi: ti.template(),
    lb: ti.template(),
    Ad: ti.template(),
    rhs: ti.template(),
    inv_a0: float,
    ub: ti.template(),
    out: ti.template(),
):
    """:func:`_natural_map_kernel` against a per-dof upper bound ``ub(x)`` (capped problem)."""
    out[0] = 0.0
    out[1] = 0.0
    out[2] = 0.0
    for I in ti.grouped(phi):
        r = Ad[I] - rhs[I]
        trial = phi[I] - r * inv_a0
        target = ti.min(ti.max(trial, lb[I]), ub[I])
        n = phi[I] - target
        ti.atomic_max(out[0], ti.abs(n))
        ti.atomic_add(out[1], n * n)
        usable = (
            _finite_at(phi, I)
            and _finite_at(lb, I)
            and _finite_at(ub, I)
            and _finite_at(Ad, I)
            and _finite_at(rhs, I)
            and not isnan_as(trial, phi.dtype)
        )
        if not usable:
            ti.atomic_add(out[2], 1.0)


@ti.kernel
def _natural_map_both_kernel(
    phi: ti.template(),
    lb: ti.template(),
    Ad: ti.template(),
    rhs: ti.template(),
    anchor: ti.template(),
    mu: float,
    inv_a0: float,
    ub: float,
    out: ti.template(),
):
    """Regularised (``out[0:3]``) and unregularised (``out[3:5]``) natural maps in one launch.

    Serial top-level loops keep each accumulator's float sequence of the separate launches.
    """
    out[0] = 0.0
    out[1] = 0.0
    out[2] = 0.0
    for I in ti.grouped(phi):
        r = Ad[I] - rhs[I]
        trial = phi[I] - r * inv_a0
        target = ti.min(ti.max(trial, lb[I]), ub)
        n = phi[I] - target
        ti.atomic_max(out[0], ti.abs(n))
        ti.atomic_add(out[1], n * n)
        usable = (
            _finite_at(phi, I)
            and _finite_at(lb, I)
            and _finite_at(Ad, I)
            and _finite_at(rhs, I)
            and not isnan_as(trial, phi.dtype)
        )
        if not usable:
            ti.atomic_add(out[2], 1.0)
    out[3] = 0.0
    out[4] = 0.0
    for I in ti.grouped(phi):
        r = Ad[I] - rhs[I] - mu * (phi[I] - anchor[I])
        trial = phi[I] - r * inv_a0
        target = ti.min(ti.max(trial, lb[I]), ub)
        n = phi[I] - target
        ti.atomic_max(out[3], ti.abs(n))
        usable = (
            _finite_at(phi, I)
            and _finite_at(lb, I)
            and _finite_at(anchor, I)
            and _finite_at(Ad, I)
            and _finite_at(rhs, I)
            and not isnan_as(trial, phi.dtype)
        )
        if not usable:
            ti.atomic_add(out[4], 1.0)


@ti.kernel
def _natural_map_prox_kernel(
    phi: ti.template(),
    lb: ti.template(),
    Ad: ti.template(),
    rhs: ti.template(),
    anchor: ti.template(),
    mu: float,
    inv_a0: float,
    ub: float,
    out: ti.template(),
):
    """:func:`_natural_map_kernel` on the UNREGULARISED residual ``A phi - b - mu (phi - anchor)``."""
    out[0] = 0.0
    out[1] = 0.0
    out[2] = 0.0
    for I in ti.grouped(phi):
        r = Ad[I] - rhs[I] - mu * (phi[I] - anchor[I])
        trial = phi[I] - r * inv_a0
        target = ti.min(ti.max(trial, lb[I]), ub)
        n = phi[I] - target
        ti.atomic_max(out[0], ti.abs(n))
        ti.atomic_add(out[1], n * n)
        usable = (
            _finite_at(phi, I)
            and _finite_at(lb, I)
            and _finite_at(anchor, I)
            and _finite_at(Ad, I)
            and _finite_at(rhs, I)
            and not isnan_as(trial, phi.dtype)
        )
        if not usable:
            ti.atomic_add(out[2], 1.0)


@ti.kernel
def _dot_kernel(a: ti.template(), b: ti.template(), out: ti.template()):
    out[0] = 0.0
    for I in ti.grouped(a):
        ti.atomic_add(out[0], a[I] * b[I])


@ti.kernel
def _residual_dot_kernel(
    Ad: ti.template(), rhs: ti.template(), s: ti.template(), out: ti.template()
):
    """``out[0] = <A phi - b, s>`` — the directional derivative of the model energy."""
    out[0] = 0.0
    for I in ti.grouped(s):
        ti.atomic_add(out[0], (Ad[I] - rhs[I]) * s[I])


@ti.kernel
def _sq_dist_kernel(a: ti.template(), b: ti.template(), out: ti.template()):
    out[0] = 0.0
    for I in ti.grouped(a):
        d = a[I] - b[I]
        ti.atomic_add(out[0], d * d)


@ti.kernel
def _energy_quadratic_kernel(
    phi: ti.template(),
    Ad: ti.template(),
    anchor: ti.template(),
    has_anchor: ti.template(),
    out: ti.template(),
):
    """``out = (<phi, A phi>, |phi - anchor|^2 or 0, 0)``; ``out[2]`` is the local-energy slot."""
    out[0] = 0.0
    out[1] = 0.0
    out[2] = 0.0
    for I in ti.grouped(phi):
        ti.atomic_add(out[0], phi[I] * Ad[I])
    if ti.static(has_anchor):
        for I in ti.grouped(phi):
            d = phi[I] - anchor[I]
            ti.atomic_add(out[1], d * d)


@ti.kernel
def _dot_and_sq_dist_kernel(
    phi: ti.template(), Ad: ti.template(), anchor: ti.template(), out: ti.template()
):
    """``out = (<phi, Ad>, |phi - anchor|^2)`` in two serial loops (bit-identical sums)."""
    out[0] = 0.0
    for I in ti.grouped(phi):
        ti.atomic_add(out[0], phi[I] * Ad[I])
    out[1] = 0.0
    for I in ti.grouped(phi):
        d = phi[I] - anchor[I]
        ti.atomic_add(out[1], d * d)


@ti.kernel
def _sub_kernel(dst: ti.template(), a: ti.template(), b: ti.template()):
    for I in ti.grouped(dst):
        dst[I] = a[I] - b[I]


@ti.kernel
def _blend_kernel(phi: ti.template(), base: ti.template(), s: ti.template(), theta: float):
    """``phi = base + theta s`` (convex combination of feasible points stays feasible)."""
    for I in ti.grouped(phi):
        phi[I] = base[I] + theta * s[I]


@ti.kernel
def _copy_lane_kernel(dst: ti.template(), i: int, src: ti.template(), j: int):
    dst[i] = src[j]


class PFFSubSolver:
    """Phase-field staggered sub-solver around a :class:`SolverBundle` damage solver.

    The owner registers ``builder(stress, strain, phi)`` callables for the operator and RHS
    (and optional providers); they are invoked once per re-linearisation.

    ``slab`` is the :class:`~tifft.domains.slab_state.SlabState` of a run on x slabs. :meth:`solve`
    and :meth:`evaluate_kkt` are then collectives, and every number they decide on or report covers
    the whole grid: the increment, the certificate, the energies and the slope of the line search.
    ``n_dof`` is the number of unknowns on all ranks, for a channel that does not live on every voxel;
    the RMS of the certificate divides by it.
    """

    def __init__(
        self,
        solver_bundle: SolverBundle,
        cfg: DamageSolverConfig,
        *,
        slab: Any = None,
        n_dof: int | None = None,
    ) -> None:
        if cfg.phi_solver.type != solver_bundle.solver_kind:
            raise ValueError(
                "DamageSolverConfig.phi_solver.type="
                f"{cfg.phi_solver.type!r} does not match "
                f"SolverBundle.solver_kind={solver_bundle.solver_kind!r}; "
                "build the bundle via SolverFactory.build_damage("
                "cfg.phi_solver) to keep them in sync."
            )
        self._solver = solver_bundle.solver
        self._bundle_kwargs = dict(solver_bundle.solve_kwargs)
        self._cfg = cfg
        self._slab = slab
        self._global_n_dof = n_dof
        self._operator_builder: OperatorBuilder | None = None
        self._rhs_builder: RhsBuilder | None = None
        self._coefficient_refresh: Callable[[], None] | None = None
        self._lipschitz_provider: LipschitzProvider | None = None
        self._residual_scale_provider: LipschitzProvider | None = None
        self._last_residual_scale: float | None = None
        self._last_diagnostics: dict[str, Any] = {}
        # Telemetry identity and cross-call chain link (host floats only, no control effect).
        self._channel: str | None = None
        self._material: Any = None
        self._solve_serial: int = 0
        self._chain_exit: float | None = None
        # Device snapshot + max-abs reduction for ``final_delta``; NumPy doubles use the host path.
        self._phi_snapshot_field: Any = None
        self._phi_newton_snapshot_field: Any = None
        self._phi_delta_out: Any = None
        self._phi_snapshot_shape: tuple[int, ...] | None = None
        # KKT / line-search workspace, allocated on first use on a finalized FieldsBuilder.
        # see lesson L235
        self._minimiser_energy: Callable[[], None] | None = None
        self._minimiser_gradient: Callable[[], None] | None = None
        self._minimiser_g: Any = None
        self._minimiser_loss: Any = None
        self._minimiser_prepare: Callable[[Any, Any, Any], None] | None = None
        self._minimiser_bound = False
        self._local_energy_provider: Callable[..., Any] | None = None
        self._local_energy_accumulates: bool = True
        self._host_energy_out = np.zeros(3, dtype=np.float64)
        self._proximal_term_provider: Callable[[], tuple[float, Any]] | None = None
        self._sync_fn: Callable[[], None] | None = None
        self._Ad_field: Any = None
        self._ls_base_field: Any = None
        self._ls_dir_field: Any = None
        self._scalar_out: Any = None
        self._square_out: Any = None
        self._ws_shape: tuple[int, ...] | None = None

    def set_preconditioner(self, preconditioner: Any) -> None:
        """Install a tisolvers-protocol preconditioner for the unconstrained ``cg`` phase solve."""
        if self._cfg.phi_solver.type != "cg":
            raise ValueError(
                "PFFSubSolver.set_preconditioner applies to phi_solver.type='cg' only; got "
                f"{self._cfg.phi_solver.type!r}."
            )
        self._bundle_kwargs["precond"] = preconditioner

    def set_operator_builder(self, builder: OperatorBuilder) -> None:
        """Register ``builder(stress, strain, phi) -> apply_A(y, x)`` (writes ``y = A x``)."""
        self._operator_builder = builder

    def set_rhs_builder(self, builder: RhsBuilder) -> None:
        """Register ``builder(stress, strain, phi) -> rhs_field``."""
        self._rhs_builder = builder

    def set_coefficient_refresh(self, refresh: Callable[[], None] | None) -> None:
        """Register the owner's coupled-coefficient refresh (run before the builders).

        Rebuilds the cohesive coefficients (``a1``) at the same iterate as the operator; must be
        idempotent at a frozen endpoint so the entry certificate is unchanged, and is never called
        from ``evaluate_kkt`` or the probes. ``None`` disables it.
        see lesson L300
        """
        if refresh is not None and not callable(refresh):
            raise TypeError("PFFSubSolver.set_coefficient_refresh requires a callable or None.")
        self._coefficient_refresh = refresh

    def set_lipschitz_provider(self, provider: LipschitzProvider) -> None:
        """Register the analytic FISTA Lipschitz bound, re-evaluated before every inner call."""
        if not callable(provider):
            raise TypeError("PFFSubSolver.set_lipschitz_provider requires a callable.")
        self._lipschitz_provider = provider

    def set_residual_scale_provider(self, provider: LipschitzProvider) -> None:
        """Register the PF residual scale ``a0`` (scales tolerances when units are ``'a0'``)."""
        if not callable(provider):
            raise TypeError("PFFSubSolver.set_residual_scale_provider requires a callable.")
        self._residual_scale_provider = provider

    def set_local_energy_provider(self, provider: Callable[..., Any]) -> None:
        """Register the channel's local energy minus its frozen quadratic mass (line search only).

        Device form ``provider(stress, strain, phi, out, slot)`` adds it into ``out[slot]``; the
        3-argument form returns a float.
        """
        if not callable(provider):
            raise TypeError("PFFSubSolver.set_local_energy_provider requires a callable.")
        self._local_energy_provider = provider
        try:
            n_params = len(inspect.signature(provider).parameters)
        except (TypeError, ValueError):  # builtins / callables without a signature
            n_params = 5
        self._local_energy_accumulates = n_params >= 5

    def set_proximal_term_provider(self, provider: Callable[[], tuple[float, Any]]) -> None:
        """Register ``() -> (mu, anchor)`` of the proximal term; ``anchor`` may be ``None``."""
        if not callable(provider):
            raise TypeError("PFFSubSolver.set_proximal_term_provider requires a callable.")
        self._proximal_term_provider = provider

    def set_energy_minimiser(
        self,
        energy_fn: Callable[[], None],
        gradient_fn: Callable[[], None],
        g_field: Any,
        loss_field: Any,
        prepare_fn: Callable[[Any, Any, Any], None] | None = None,
    ) -> None:
        """Register physical energy/gradient closures for ``phi_solver.type='lbfgs_b'``.

        ``energy_fn()`` adds ``E_c(x)`` into ``loss_field[None]``; ``gradient_fn()`` writes
        ``R_c(x) = a0 + s0 + K_grad x`` into ``g_field`` (frozen mechanics, no floor).
        """
        for name, fn in (("energy_fn", energy_fn), ("gradient_fn", gradient_fn)):
            if not callable(fn):
                raise TypeError(f"PFFSubSolver.set_energy_minimiser: {name} must be callable.")
        self._minimiser_energy = energy_fn
        self._minimiser_gradient = gradient_fn
        self._minimiser_g = g_field
        self._minimiser_loss = loss_field
        self._minimiser_prepare = prepare_fn
        self._minimiser_bound = False

    def set_sync_fn(self, fn: Callable[[], None]) -> None:
        """Register the owner's hook run after every accepted damage update in :meth:`solve`."""
        if not callable(fn):
            raise TypeError("PFFSubSolver.set_sync_fn requires a callable.")
        self._sync_fn = fn

    def _allocate(self, what: str, factory: Callable[[], Any]) -> Any:
        """``factory()``; on x slabs a rank without room for it fails every rank."""
        return factory() if self._slab is None else self._slab.build(what, factory)

    def _read_lanes(self, field: Any, lanes: int, op: str) -> list[float]:
        """The first ``lanes`` entries of ``field``, reduced over the slabs with ``op`` before the
        host reads them."""
        if self._slab is not None:
            self._slab.reduce_lanes(field, lanes, op)
        return [float(value) for value in field.to_numpy()[:lanes]]

    def _read_map(self, lanes: int) -> list[float]:
        """The lanes of a natural-map kernel over the whole grid: maximum, sum of squares and count of
        bad entries, then with five lanes another maximum and count.

        A count is only compared with zero, so over the slabs its maximum serves as well as its sum.
        """
        out = self._scalar_out
        if self._slab is None:
            return self._read_lanes(out, lanes, "max")
        _copy_lane_kernel(self._square_out, 0, out, 1)
        self._slab.reduce_lanes(self._square_out, 1, "sum")
        self._slab.reduce_lanes(out, lanes, "max")
        _copy_lane_kernel(out, 1, self._square_out, 0)
        return [float(value) for value in out.to_numpy()[:lanes]]

    @staticmethod
    def _map_norms(maximum: float, square: float, n_bad: float) -> tuple[float, float]:
        """Maximum and L2 norm of a natural map; NaN with a bad entry."""
        if n_bad != 0.0:
            return float("nan"), float("nan")
        return maximum, math.sqrt(square)

    def _n_dof(self, phi: Any) -> int:
        """Entries of ``phi`` over the whole grid."""
        if self._slab is None:
            return _field_ndof(phi)
        return math.prod(self._slab.dims) if self._global_n_dof is None else self._global_n_dof

    @staticmethod
    def _is_device_scalar_field(phi: Any) -> bool:
        """True for non-empty scalar Taichi fields (numpy doubles fall through)."""
        return (
            hasattr(phi, "snode")
            and hasattr(phi, "shape")
            and not hasattr(phi, "n")  # Matrix/Vector fields keep the host path
            and all(int(s) > 0 for s in phi.shape)
        )

    def _ensure_delta_buffers(self, phi: Any, *, newton: bool) -> None:
        # see lesson L235 (no root-placed fields mid-session)
        shape = tuple(int(v) for v in phi.shape)
        snapshot = self._phi_snapshot_shape == shape and self._phi_snapshot_field is not None
        if snapshot and not (newton and self._phi_newton_snapshot_field is None):
            return
        self._allocate(
            "the phase increment", lambda: self._place_delta_buffers(phi, shape, newton, snapshot)
        )

    def _place_delta_buffers(
        self, phi: Any, shape: tuple[int, ...], newton: bool, snapshot: bool
    ) -> None:
        axes = ti.axes(*range(len(shape)))
        if not snapshot:
            self._phi_snapshot_field = ti.field(dtype=phi.dtype)
            # ``phi.dtype``: Metal/Vulkan have no f64.
            self._phi_delta_out = ti.field(dtype=phi.dtype)
            builder = ti.FieldsBuilder()
            builder.dense(axes, shape).place(self._phi_snapshot_field)
            builder.dense(ti.i, 2).place(self._phi_delta_out)
            builder.finalize()
            self._phi_snapshot_shape = shape
            self._phi_newton_snapshot_field = None
        if newton and self._phi_newton_snapshot_field is None:
            self._phi_newton_snapshot_field = ti.field(dtype=phi.dtype)
            builder = ti.FieldsBuilder()
            builder.dense(axes, shape).place(self._phi_newton_snapshot_field)
            builder.finalize()

    def _device_delta(self, phi: Any, snapshot: Any) -> float:
        """``max |phi - snapshot|`` on device, over the whole grid; NaN if any delta is nonfinite."""
        _max_abs_delta_kernel(phi, snapshot, self._phi_delta_out)
        # Over the slabs the largest of the sums is NaN if one of them is. An infinite entry shows
        # in the maximum itself, also where the sum of its slab is the smaller, ``-inf``.
        max_abs, delta_sum = self._read_lanes(self._phi_delta_out, 2, "max")
        return max_abs if math.isfinite(max_abs) and math.isfinite(delta_sum) else float("nan")

    def set_identity(self, *, channel: str | None = None, material: Any = None) -> None:
        """Tag diagnostics with the channel and material (telemetry only)."""
        self._channel = None if channel is None else str(channel)
        self._material = material

    @property
    def identity(self) -> dict[str, Any]:
        """``{'channel': ..., 'material': ...}`` as set by :meth:`set_identity`."""
        return {"channel": self._channel, "material": self._material}

    @property
    def diagnostics(self) -> dict[str, Any]:
        """Diagnostics from the most recent :meth:`solve` invocation."""
        return self._last_diagnostics

    @property
    def cfg(self) -> DamageSolverConfig:
        """Active damage-solver configuration (read-only view)."""
        return self._cfg

    @property
    def solver(self) -> Any:
        """The inner damage solver (typically a FISTASolver instance)."""
        return self._solver

    def solve(
        self,
        *,
        stress: Any,
        strain: Any,
        phi: Any,
        phi_prev: Any,
    ) -> dict[str, Any]:
        """Run the phase-field update at frozen ``(stress, strain)``; ``phi`` is updated in place.

        ``phi_prev`` is the lower bound (bounded solvers). ``converged`` = ``solver_converged`` and
        ``stagger_converged``; ``kkt_tol`` / ``line_search`` add certificate and Armijo keys.
        """
        cfg = self._cfg
        if cfg.phi_solver.type == "lbfgs_b":
            return self._solve_energy_minimiser(stress, strain, phi, phi_prev)
        if self._operator_builder is None or self._rhs_builder is None:
            raise RuntimeError(
                "PFFSubSolver.solve requires set_operator_builder and "
                "set_rhs_builder to be called first."
            )

        solve_kwargs = self._solve_kwargs_for_inner()
        solve_kwargs_history: list[dict[str, Any]] = []

        # One phase solve per call (the strategy owns the outer stagger); CG is the linear AT2 path
        # and never re-linearises.
        use_newton = cfg.pff_lhs_mode == "newton" and cfg.phi_solver.type != "cg"
        # One bounded nonlinear loop per call; ``max_stagger`` is the strategy's cap, not a
        # multiplier of the channel budget.
        stagger_limit = 1
        probe_on = self._kkt_probe_active()
        ls_on = self._line_search_active()

        use_device_delta = self._is_device_scalar_field(phi)
        prev_snapshot: np.ndarray | None = None
        if use_device_delta:
            self._ensure_delta_buffers(phi, newton=use_newton)
            native_field.copy(self._phi_snapshot_field, phi)
            if probe_on or ls_on:
                self._ensure_workspace(phi)
        elif self._slab is not None:
            raise TypeError("a phase solve on x slabs needs a Taichi field")
        else:
            prev_snapshot = _to_numpy_copy(phi)
        raw_history: list[dict[str, Any]] = []
        solver_history: list[dict[str, Any]] = []
        ctx: dict[str, Any] = {
            "kkt_history": [],
            "line_search_history": [],
            "relinearisations": 0,
            "bounded_solves": 0,
            "coefficient_refreshes": 0,
        }
        stagger_converged = False
        final_delta = float("inf")
        stagger_iterations = 0
        stalled = False

        for stagger_iter in range(1, stagger_limit + 1):
            stagger_iterations = stagger_iter
            if use_newton:
                current, stationary, stalled = self._solve_newton_stagger(
                    stress,
                    strain,
                    phi,
                    phi_prev,
                    solve_kwargs,
                    raw_history,
                    solver_history,
                    solve_kwargs_history,
                    cfg,
                    ctx,
                    use_device_delta,
                )
            else:
                stationary = self._relinearise_once(
                    stress,
                    strain,
                    phi,
                    phi_prev,
                    solve_kwargs,
                    raw_history,
                    solver_history,
                    solve_kwargs_history,
                    ctx,
                    use_device_delta,
                )
                current = None if use_device_delta else _to_numpy_copy(phi)

            if use_device_delta:
                final_delta = self._device_delta(phi, self._phi_snapshot_field)
                native_field.copy(self._phi_snapshot_field, phi)
            else:
                assert prev_snapshot is not None and current is not None
                final_delta = _max_abs_delta(prev_snapshot, current)
                prev_snapshot = current

            if probe_on:
                # With a certificate, only it implies convergence; a small step is stagnation.
                stagger_converged = bool(stationary)
            elif final_delta < cfg.stagger_phi_tol or stationary:
                stagger_converged = True
            if stagger_converged:
                break
        if use_newton:
            # Inner pass count (builds).
            stagger_iterations = max(1, int(ctx["relinearisations"]))

        kkt_history = ctx["kkt_history"]
        if solver_history:
            final_solver = solver_history[-1]
            solver_converged = all(item["converged"] for item in solver_history)
        else:
            # Every build certified the entry state: nothing was solved.
            assert kkt_history, "no solve and no certificate: impossible"
            final_solver = {
                "converged": True,
                "iterations": 0,
                "residual_norm": float(kkt_history[-1]["kkt_over_a0"]),
                "kkt_residual": float(kkt_history[-1]["kkt_over_a0"]),
                "linear_residual": None,
                "stop_reason": "kkt_converged",
            }
            solver_converged = True
        converged = solver_converged and stagger_converged
        phase_solve_failure = _phase_solve_failure(
            cfg, solver_history, newton_capped=bool(ctx.get("newton_budget_exhausted"))
        )
        if probe_on and not stagger_converged:
            # Stalled below newton_inner_tol, out of builds, or one uncertified QP.
            uncertified = (
                "kkt_stalled" if stalled else ("kkt_budget" if use_newton else "kkt_unverified")
            )
        else:
            uncertified = "stagger_not_converged"
        stop_reason = next(
            (item["stop_reason"] for item in solver_history if not item["converged"]),
            uncertified if not stagger_converged else final_solver["stop_reason"],
        )
        result = {
            "solver_kind": cfg.phi_solver.type,
            "converged": converged,
            "solver_converged": solver_converged,
            "iterations": sum(item["iterations"] for item in solver_history),
            "residual_norm": final_solver["residual_norm"],
            "kkt_residual": final_solver["kkt_residual"],
            "linear_residual": final_solver["linear_residual"],
            "stop_reason": stop_reason,
            "stagger_iterations": stagger_iterations,
            "residual_scale": self._last_residual_scale,
            "stagger_converged": stagger_converged,
            "final_delta": final_delta,
            "solver_diagnostics": solver_history,
            "fista_diagnostics": raw_history,
            "solve_kwargs": (solve_kwargs_history[-1] if solve_kwargs_history else solve_kwargs),
            "phase_solve_converged": phase_solve_failure is None,
            "phase_solve_failure": phase_solve_failure,
        }
        if probe_on or ls_on:
            # Present only with the knobs, so the legacy payload stays key-identical.
            tol = float(cfg.kkt_tol) if cfg.kkt_tol is not None else None
            first = kkt_history[0] if kkt_history else None
            last = kkt_history[-1] if kkt_history else None
            result["kkt_start_over_a0"] = None if first is None else first["kkt_over_a0"]
            result["kkt_end_over_a0"] = None if last is None else last["kkt_over_a0"]
            result["kkt_unreg_start_over_a0"] = (
                None if first is None else first.get("kkt_unreg_over_a0")
            )
            result["kkt_converged_at_start"] = bool(_kkt_certificate_satisfied(first, tol))
            result["kkt_converged"] = bool(_kkt_certificate_satisfied(last, tol))
            result["kkt_stalled"] = bool(stalled)
            result["kkt_history"] = kkt_history
            result["relinearisations"] = int(ctx["relinearisations"])
            result["coefficient_refreshes"] = int(ctx.get("coefficient_refreshes", 0))
            result["bounded_solves"] = int(ctx["bounded_solves"])
            ls_hist = ctx["line_search_history"]
            result["line_search_history"] = ls_hist
            result["line_search_failures"] = sum(1 for e in ls_hist if not e["accepted"])
            result["line_search_theta_min"] = (
                min((e["theta"] for e in ls_hist if e["accepted"]), default=None)
                if ls_hist
                else None
            )
            self._record_residual_chain(
                result,
                ctx,
                kkt_history,
                probe_on=probe_on,
                use_newton=use_newton,
                stalled=stalled,
                stagger_converged=stagger_converged,
                solver_converged=solver_converged,
            )
        self._last_diagnostics = result
        return result

    def _record_residual_chain(
        self,
        result: dict[str, Any],
        ctx: dict[str, Any],
        kkt_history: list[dict[str, Any]],
        *,
        probe_on: bool,
        use_newton: bool,
        stalled: bool,
        stagger_converged: bool,
        solver_converged: bool,
    ) -> None:
        """Tag the payload and close the residual chain of one damage solve (telemetry only).

        Decisions: (1) the frozen subproblem's ``certificate_tol``; (2) the channel loop on the
        rebuilt residual (injected gate in ``combined`` mode); (3) coupled acceptance.
        """
        self._solve_serial += 1
        terminal = ctx.get("terminal_probe") or (kkt_history[-1] if kkt_history else None)
        last_solved = next((e for e in reversed(kkt_history) if "exit_kkt_over_a0" in e), None)
        previous_exit = self._chain_exit

        if not probe_on:
            ended = "stagger_tol" if stagger_converged else "budget"
        elif ctx.get("ended_by") is not None:
            ended = str(ctx["ended_by"])
        elif not solver_converged:
            ended = "inner_failure"
        elif stalled:
            ended = "inner_stall"
        elif use_newton:
            ended = "inner_budget"
        else:
            ended = "uncertified"

        certificate_max = terminal.get("certificate_tolerance") if terminal else None
        requested = float(self._cfg.kkt_tol) if self._cfg.kkt_tol is not None else None
        final_max = _float_or_none(terminal.get("kkt_over_a0")) if terminal else None
        certified = bool(terminal.get("certified")) if terminal else False

        result["channel"] = self._channel
        result["material"] = self._material
        result["solve_serial"] = int(self._solve_serial)
        result["ended_by"] = ended
        result["ended_by_decision"] = (
            2 if ended in ("entry_certificate", "channel_certificate") else 1
        )
        # Decision 3 contribution: certified at entry and nothing iterated.
        result["acceptance_eligible"] = bool(result.get("kkt_converged_at_start")) and (
            int(result.get("iterations", 0)) == 0
        )
        result["decision_tolerances"] = {
            "frozen_subproblem": (
                _float_or_none(last_solved.get("solve_certificate_tol")) if last_solved else None
            ),
            "frozen_subproblem_atol_state": (
                _float_or_none(last_solved.get("solve_atol_state")) if last_solved else None
            ),
            "channel_max": _float_or_none(certificate_max),
            "channel_rms": (
                _float_or_none(terminal.get("certificate_rms_tolerance")) if terminal else None
            ),
            "requested_kkt_tol": requested,
            "policy": (terminal.get("certificate_policy") if terminal else "none"),
            "acceptance_gate_injected": bool(
                terminal is not None and terminal.get("certificate_policy") == "combined"
            ),
        }
        result["kkt_exit_over_a0"] = (
            _float_or_none(last_solved.get("exit_kkt_over_a0")) if last_solved else None
        )
        gate = _float_or_none(certificate_max)
        result["kkt_gate_ratio"] = (
            final_max / gate if final_max is not None and gate not in (None, 0.0) else None
        )
        result["kkt_tol_ratio"] = (
            final_max / requested
            if final_max is not None and requested not in (None, 0.0)
            else None
        )
        # Passed the injected gate but not the requested tol: decision 2 ended the solve.
        result["kkt_decision2_binding"] = bool(
            certified
            and result["decision_tolerances"]["acceptance_gate_injected"]
            and final_max is not None
            and requested is not None
            and not (final_max < requested)
        )
        result["kkt_previous_exit_over_a0"] = previous_exit
        entry = _float_or_none(result.get("kkt_start_over_a0"))
        result["kkt_mechanics_growth"] = (
            entry / previous_exit
            if entry is not None and previous_exit not in (None, 0.0)
            else None
        )
        self._chain_exit = final_max

    def _solve_energy_minimiser(
        self, stress: Any, strain: Any, phi: Any, phi_prev: Any
    ) -> dict[str, Any]:
        """One bounded minimisation of the channel energy on ``[phi_prev, 1]`` (fresh history).

        The entry state is certified by the minimiser's natural map; diagnostics reuse the QP
        path's keys (``relinearisations`` = iterations, ``bounded_solves`` = 1).
        """
        cfg = self._cfg
        if cfg.kkt_tol is None:
            raise RuntimeError("phi_solver.type='lbfgs_b' requires DamageSolverConfig.kkt_tol.")
        if self._minimiser_energy is None or self._minimiser_gradient is None:
            raise RuntimeError(
                "PFFSubSolver: phi_solver.type='lbfgs_b' requires set_energy_minimiser(...) "
                "(the production fiber channels / SimDataBridge provide it)."
            )
        if not self._is_device_scalar_field(phi):
            raise RuntimeError("phi_solver.type='lbfgs_b' requires a device (Taichi) phi field.")
        solver = self._solver
        if not self._minimiser_bound:
            solver.set_objective(self._minimiser_energy, self._minimiser_gradient)
            self._minimiser_bound = True
        # Once per frozen subproblem: refresh the frozen coefficients (ell ratio, k0).
        if self._minimiser_prepare is not None:
            self._minimiser_prepare(stress, strain, phi)
        a0 = self._residual_scale(stress, strain, phi)
        ps = cfg.phi_solver
        rms_tol = cfg.kkt_rms_tol
        root_n = math.sqrt(max(1, self._n_dof(phi)))
        out = solver.solve(
            phi,
            self._minimiser_g,
            self._minimiser_loss,
            phi_prev,
            ub=1.0,
            residual_scale=a0,
            max_iters=int(ps.maxiter),
            kkt_tol=float(cfg.kkt_tol),
            kkt_l2_tol=None if rms_tol is None else float(rms_tol) * root_n,
            dtol=(float(ps.dtol) if ps.dtol is not None else None),
            reset_history=True,
        )
        if self._sync_fn is not None:
            self._sync_fn()
        status = str(out["status"])
        converged = status == "converged"
        history = [float(v) for v in out["kkt_history"]]
        rms_history = [float(v) / root_n for v in out["kkt_l2_history"]]
        kkt_start = history[0] if history else float("nan")
        skipped_at_entry = out["iterations"] == 0 and converged
        stop_reason = "kkt_converged" if skipped_at_entry else status
        normalized = {
            "converged": converged,
            "iterations": int(out["iterations"]),
            "residual_norm": float(out["kkt_over_a0"]),
            "kkt_residual": float(out["kkt_over_a0"]),
            "linear_residual": None,
            "stop_reason": stop_reason,
            "energy_evals": int(out["energy_evals"]),
            "gradient_evals": int(out["gradient_evals"]),
            "skipped_pairs": int(out["skipped_pairs"]),
            "n_active": int(out["n_active"]),
            "energy": float(out["f"]),
        }
        result = {
            "solver_kind": ps.type,
            "converged": converged,
            "solver_converged": converged,
            "iterations": int(out["iterations"]),
            "residual_norm": float(out["kkt_over_a0"]),
            "kkt_residual": float(out["kkt_over_a0"]),
            "linear_residual": None,
            "stop_reason": stop_reason,
            "stagger_iterations": max(1, int(out["iterations"])),
            "residual_scale": float(a0),
            "stagger_converged": converged,
            "final_delta": float(out["step_inf"]) if math.isfinite(out["step_inf"]) else 0.0,
            "solver_diagnostics": [normalized],
            "fista_diagnostics": [dict(out, kkt_history=history)],
            "solve_kwargs": {"max_iters": int(ps.maxiter), "kkt_tol": float(cfg.kkt_tol)},
            "kkt_start_over_a0": kkt_start,
            "kkt_end_over_a0": float(out["kkt_over_a0"]),
            "kkt_unreg_start_over_a0": None,
            "kkt_converged_at_start": bool(
                kkt_start < float(cfg.kkt_tol)
                and (rms_tol is None or rms_history[0] < float(rms_tol))
            ),
            "kkt_converged": converged,
            "kkt_stalled": status == "stalled",
            "kkt_history": [
                {"kkt_over_a0": v, "kkt_rms_over_a0": rms, "relinearisation": i + 1}
                for i, (v, rms) in enumerate(zip(history, rms_history, strict=True))
            ],
            "relinearisations": int(out["iterations"]),
            "bounded_solves": 1,
            "line_search_history": [],
            "line_search_failures": 1 if status == "line_search_failed" else 0,
            "line_search_theta_min": None,
            "energy_evals": int(out["energy_evals"]),
            "skipped_pairs": int(out["skipped_pairs"]),
        }
        normalized["tested_residual"] = float(out["kkt_over_a0"])
        normalized["tolerance"] = float(cfg.kkt_tol)
        normalized["test"] = "KKT residual / a0 against kkt_tol"
        if rms_tol is not None:
            normalized["test"] += f", and its RMS {rms_history[-1]:.3e} against kkt_rms_tol"
        # A dtol stop is a configured relief exit, as on the bounded QP solvers.
        relief = status == "stalled" and ps.dtol is not None
        failure = None if (converged or relief) else _failure_record(cfg, normalized, 1)
        result["phase_solve_converged"] = failure is None
        result["phase_solve_failure"] = failure
        # Same residual-chain tags as the QP path; the minimiser's certificate is decision 1.
        self._solve_serial += 1
        previous_exit = self._chain_exit
        final_max = float(out["kkt_over_a0"])
        result["channel"] = self._channel
        result["material"] = self._material
        result["solve_serial"] = int(self._solve_serial)
        result["ended_by"] = (
            "entry_certificate"
            if skipped_at_entry
            else ("channel_certificate" if converged else status)
        )
        result["ended_by_decision"] = 2 if converged else 1
        result["acceptance_eligible"] = bool(result["kkt_converged_at_start"]) and (
            int(out["iterations"]) == 0
        )
        result["decision_tolerances"] = {
            "frozen_subproblem": float(cfg.kkt_tol),
            "frozen_subproblem_atol_state": None,
            "channel_max": float(cfg.kkt_tol),
            "channel_rms": None if rms_tol is None else float(rms_tol),
            "requested_kkt_tol": float(cfg.kkt_tol),
            "policy": "scalar",
            "acceptance_gate_injected": False,
        }
        result["kkt_exit_over_a0"] = final_max
        result["kkt_gate_ratio"] = final_max / float(cfg.kkt_tol)
        result["kkt_tol_ratio"] = result["kkt_gate_ratio"]
        result["kkt_decision2_binding"] = False
        result["kkt_previous_exit_over_a0"] = previous_exit
        result["kkt_mechanics_growth"] = (
            kkt_start / previous_exit if previous_exit not in (None, 0.0) else None
        )
        self._chain_exit = final_max
        self._last_diagnostics = result
        return result

    def _kkt_probe_active(self) -> bool:
        return self._cfg.kkt_tol is not None and self._cfg.phi_solver.type != "cg"

    def _line_search_active(self) -> bool:
        return self._cfg.line_search != "none" and self._cfg.phi_solver.type != "cg"

    def _ensure_workspace(self, phi: Any) -> None:
        shape = tuple(int(v) for v in phi.shape)
        if self._ws_shape == shape and self._Ad_field is not None:
            return
        self._allocate("the certificate workspace", lambda: self._place_workspace(phi, shape))

    def _place_workspace(self, phi: Any, shape: tuple[int, ...]) -> None:
        axes = ti.axes(*range(len(shape)))
        self._Ad_field = ti.field(dtype=phi.dtype)
        self._ls_base_field = ti.field(dtype=phi.dtype)
        self._ls_dir_field = ti.field(dtype=phi.dtype)
        from tisolvers.utils.backend import resolve_reduce_dtype

        self._scalar_out = ti.field(dtype=resolve_reduce_dtype(phi.dtype))
        self._square_out = ti.field(dtype=resolve_reduce_dtype(phi.dtype))
        builder = ti.FieldsBuilder()
        builder.dense(axes, shape).place(self._Ad_field, self._ls_base_field, self._ls_dir_field)
        # 5 slots: regularised natural map in 0-2, unregularised (max, n_bad) in 3-4.
        builder.dense(ti.i, 5).place(self._scalar_out)
        builder.dense(ti.i, 1).place(self._square_out)
        builder.finalize()
        self._ws_shape = shape

    def _proximal_term(self) -> tuple[float, Any]:
        if self._proximal_term_provider is None:
            return 0.0, None
        mu, anchor = self._proximal_term_provider()
        mu = float(mu)
        if not math.isfinite(mu) or mu < 0.0:
            raise ValueError(f"PFFSubSolver proximal-term provider returned mu={mu!r}.")
        return mu, anchor

    def _residual_scale(self, stress: Any, strain: Any, phi: Any) -> float:
        if self._residual_scale_provider is None:
            raise RuntimeError(
                "PFFSubSolver: kkt_tol requires set_residual_scale_provider(...) before "
                "solve() (the production SimDataBridge / fiber channels provide it)."
            )
        scale = float(self._residual_scale_provider(stress, strain, phi))
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError(
                f"PFFSubSolver residual-scale provider must return a finite positive float; got {scale!r}."
            )
        return scale

    @staticmethod
    def _as_array(x: Any) -> np.ndarray:
        return np.asarray(x.to_numpy() if hasattr(x, "to_numpy") else x, dtype=np.float64)

    def _apply_operator(self, apply_A: OperatorKernel, phi: Any, use_device: bool) -> Any:
        """``A phi`` into the workspace (device) or a fresh array (host)."""
        if use_device:
            apply_A(self._Ad_field, phi)
            return self._Ad_field
        x = self._as_array(phi)
        y = np.zeros_like(x)
        apply_A(y, x)
        return y

    def set_effective_upper_bound(self, ub_field: Any) -> None:
        """Install (``None`` clears) the per-dof upper bound used by both solve and certificate.

        Solve projection and natural map always see the same admissible set.
        """
        self._effective_ub = ub_field

    @property
    def effective_upper_bound(self) -> Any:
        return getattr(self, "_effective_ub", None)

    def _natural_map(
        self, phi: Any, phi_prev: Any, Ad: Any, rhs: Any, a0: float, use_device: bool
    ) -> dict[str, float]:
        """Natural-map residual in ``a0`` units on ``[phi_prev, 1]`` or ``[phi_prev, ub(x)]``.

        With ``kkt_rms_tol`` configured the result also carries the RMS of the map
        (``kkt_l2_over_a0 / sqrt(n_dof)``) and both gates, which switches the KKT certificate to
        the combined policy: the max must stay below ``kkt_tol`` and the RMS below
        ``kkt_rms_tol``.
        """
        out = self._natural_map_norms(phi, phi_prev, Ad, rhs, a0, use_device)
        rms_tol = getattr(self._cfg, "kkt_rms_tol", None)
        if rms_tol is not None:
            n_dof = max(1, self._n_dof(phi))
            out["kkt_rms_over_a0"] = out["kkt_l2_over_a0"] / math.sqrt(n_dof)
            out["kkt_rms_tolerance"] = float(rms_tol)
            out["kkt_max_tolerance"] = float(self._cfg.kkt_tol)
        return out

    def _natural_map_norms(
        self, phi: Any, phi_prev: Any, Ad: Any, rhs: Any, a0: float, use_device: bool
    ) -> dict[str, float]:
        """Max and L2 norms of the natural map (see :meth:`_natural_map`).

        NaN when an input is not finite, on the device and on the host path alike.
        """
        mu, anchor = self._proximal_term()
        ub_field = self.effective_upper_bound
        out: dict[str, float] = {}
        if ub_field is not None:
            # Per-dof bound and proximal anchor are not fused: only the scalar-bound kernel is.
            if use_device:
                _natural_map_field_ub_kernel(
                    phi, phi_prev, Ad, rhs, 1.0 / a0, ub_field, self._scalar_out
                )
                out["kkt_over_a0"], out["kkt_l2_over_a0"] = self._map_norms(*self._read_map(3))
            else:
                d = self._as_array(phi)
                lb = self._as_array(phi_prev)
                ub = self._as_array(ub_field)
                Ad, rhs = self._as_array(Ad), self._as_array(rhs)
                r = Ad - rhs
                n = d - np.clip(d - r / a0, lb, ub)
                out["kkt_over_a0"] = float(np.max(np.abs(n))) if n.size else 0.0
                out["kkt_l2_over_a0"] = float(np.sqrt(np.sum(n * n)))
                if _any_nonfinite(d, lb, ub, Ad, rhs) or np.any(np.isnan(n)):
                    out["kkt_over_a0"] = out["kkt_l2_over_a0"] = float("nan")
            return out
        if use_device:
            unreg: float | None = None
            if anchor is not None and mu > 0.0:
                _natural_map_both_kernel(
                    phi, phi_prev, Ad, rhs, anchor, mu, 1.0 / a0, 1.0, self._scalar_out
                )
                m, s2, n_bad, m_u, n_bad_u = self._read_map(5)
                unreg = self._map_norms(m_u, 0.0, n_bad_u)[0]
            else:
                _natural_map_kernel(phi, phi_prev, Ad, rhs, 1.0 / a0, 1.0, self._scalar_out)
                m, s2, n_bad = self._read_map(3)
            # Key insertion order feeds the diagnostics CSV column order.
            out["kkt_over_a0"], out["kkt_l2_over_a0"] = self._map_norms(m, s2, n_bad)
            if unreg is not None:
                out["kkt_unreg_over_a0"] = unreg
        else:
            d = self._as_array(phi)
            lb = self._as_array(phi_prev)
            Ad, rhs = self._as_array(Ad), self._as_array(rhs)
            r = Ad - rhs
            n = d - np.clip(d - r / a0, lb, 1.0)
            out["kkt_over_a0"] = float(np.max(np.abs(n))) if n.size else 0.0
            out["kkt_l2_over_a0"] = float(np.sqrt(np.sum(n * n)))
            bad = _any_nonfinite(d, lb, Ad, rhs)
            if anchor is not None and mu > 0.0:
                anchor = self._as_array(anchor)
                ru = r - mu * (d - anchor)
                nu = d - np.clip(d - ru / a0, lb, 1.0)
                out["kkt_unreg_over_a0"] = float(np.max(np.abs(nu))) if nu.size else 0.0
                if bad or _any_nonfinite(anchor) or np.any(np.isnan(nu)):
                    out["kkt_unreg_over_a0"] = float("nan")
            if bad or np.any(np.isnan(n)):
                out["kkt_over_a0"] = out["kkt_l2_over_a0"] = float("nan")
        return out

    def _energy(self, stress: Any, strain: Any, phi: Any, Ad: Any, use_device: bool) -> float:
        """``E_loc + 1/2 <phi, A phi>`` (+ ``1/2 mu |phi - anchor|^2``), one device read-back."""
        if self._local_energy_provider is None:
            raise RuntimeError(
                "PFFSubSolver: line_search requires set_local_energy_provider(...) before "
                "solve() (the production SimDataBridge / fiber channels provide it)."
            )
        mu, anchor = self._proximal_term()
        has_anchor = anchor is not None and mu > 0.0
        if use_device:
            out = self._scalar_out
            _energy_quadratic_kernel(phi, Ad, anchor if has_anchor else phi, has_anchor, out)
            if self._local_energy_accumulates:
                self._local_energy_provider(stress, strain, phi, out, 2)
                quad, sq, e_loc = self._read_lanes(out, 3, "sum")
            else:
                e_loc = float(self._local_energy_provider(stress, strain, phi))
                if self._slab is not None:
                    (e_loc,) = self._slab.sum(e_loc)
                quad, sq = self._read_lanes(out, 2, "sum")
        else:
            d = self._as_array(phi)
            quad = float(np.dot(d.ravel(), self._as_array(Ad).ravel()))
            sq = 0.0
            if has_anchor:
                diff = d - self._as_array(anchor)
                sq = float(np.dot(diff.ravel(), diff.ravel()))
            if self._local_energy_accumulates:
                out_np = self._host_energy_out
                out_np[...] = 0.0
                self._local_energy_provider(stress, strain, phi, out_np, 2)
                e_loc = float(out_np[2])
            else:
                e_loc = float(self._local_energy_provider(stress, strain, phi))
        e = e_loc
        e += 0.5 * quad
        if has_anchor:
            e += 0.5 * mu * sq
        return e

    def _relinearise_once(
        self,
        stress: Any,
        strain: Any,
        phi: Any,
        phi_prev: Any,
        solve_kwargs: dict[str, Any],
        raw_history: list[dict[str, Any]],
        solver_history: list[dict[str, Any]],
        solve_kwargs_history: list[dict[str, Any]],
        ctx: dict[str, Any],
        use_device: bool,
    ) -> bool:
        """Build at ``phi``, certify, and unless certified (returns True) run one bounded solve."""
        cfg = self._cfg
        probe_on = self._kkt_probe_active()
        ls_on = self._line_search_active()
        # Coefficients before the builders (they read them); idempotent at a frozen endpoint.
        # see lesson L300
        if self._coefficient_refresh is not None:
            self._coefficient_refresh()
            ctx["coefficient_refreshes"] = ctx.get("coefficient_refreshes", 0) + 1
        apply_A = self._operator_builder(stress, strain, phi)
        rhs = self._rhs_builder(stress, strain, phi)
        ctx["relinearisations"] += 1
        Ad = None
        if probe_on or ls_on:
            Ad = self._apply_operator(apply_A, phi, use_device)
        chain: dict[str, Any] | None = None
        if probe_on:
            a0 = self._residual_scale(stress, strain, phi)
            kkt = self._natural_map(phi, phi_prev, Ad, rhs, a0, use_device)
            kkt["relinearisation"] = int(ctx["relinearisations"])
            # The first probe is the entry certificate: never tighten it, or an acceptable state is
            # solved and loses acceptance (zero iterations). see lesson L293
            verdict = _kkt_certificate_verdict(
                kkt,
                float(cfg.kkt_tol),
                tighten_max_to_requested=bool(ctx["bounded_solves"]),
            )
            _stamp_certificate(kkt, verdict, probe_kind="build")
            ctx["kkt_history"].append(kkt)
            if verdict["satisfied"]:
                ctx["terminal_probe"] = kkt
                ctx["ended_by"] = (
                    "channel_certificate" if ctx["bounded_solves"] else "entry_certificate"
                )
                return True
            chain = kkt
        call_kwargs = self._solve_kwargs_for_call(
            solve_kwargs, stress=stress, strain=strain, phi=phi
        )
        solve_kwargs_history.append(call_kwargs)
        energy_before: float | None = None
        base_host: np.ndarray | None = None
        if ls_on:
            energy_before = self._energy(stress, strain, phi, Ad, use_device)
            if use_device:
                native_field.copy(self._ls_base_field, phi)
            else:
                base_host = self._as_array(phi)
        raw, normalized = self._solve_once(apply_A, rhs, phi, phi_prev, call_kwargs)
        ctx["bounded_solves"] += 1
        if probe_on and normalized.get("stop_reason") in ("dtol", "atol_state"):
            # Under a KKT gate, dtol/atol_state exits stay explicitly uncertified.
            reason = str(normalized["stop_reason"])
            normalized = {
                **normalized,
                "converged": False,
                "stop_reason": f"{reason}_uncertified",
            }
        if chain is not None:
            _stamp_inner_exit(chain, raw, normalized, call_kwargs)
        raw_history.append(raw)
        solver_history.append(normalized)
        if ls_on:
            assert energy_before is not None
            ctx["line_search_history"].append(
                self._line_search(
                    apply_A, rhs, phi, energy_before, Ad, base_host, stress, strain, use_device
                )
            )
        if self._sync_fn is not None:
            self._sync_fn()
        return False

    def evaluate_kkt(
        self,
        *,
        stress: Any,
        strain: Any,
        phi: Any,
        phi_prev: Any,
    ) -> dict[str, Any]:
        """Return the certificate of the rebuilt residual without solving or writing ``phi``."""
        cfg = self._cfg
        use_device = self._is_device_scalar_field(phi)
        if use_device:
            self._ensure_workspace(phi)
        if cfg.phi_solver.type == "lbfgs_b":
            if self._minimiser_energy is None or self._minimiser_gradient is None:
                raise RuntimeError(
                    "PFFSubSolver.evaluate_kkt: phi_solver.type='lbfgs_b' requires "
                    "set_energy_minimiser(...) before evaluation."
                )
            if not use_device:
                raise RuntimeError(
                    "phi_solver.type='lbfgs_b' requires a device (Taichi) phi field."
                )
            if self._minimiser_prepare is not None:
                self._minimiser_prepare(stress, strain, phi)
            a0 = self._residual_scale(stress, strain, phi)
            self._minimiser_gradient()
            self._ls_dir_field.fill(0.0)
            kkt = self._natural_map(phi, phi_prev, self._minimiser_g, self._ls_dir_field, a0, True)
        else:
            if self._operator_builder is None or self._rhs_builder is None:
                raise RuntimeError(
                    "PFFSubSolver.evaluate_kkt requires set_operator_builder and "
                    "set_rhs_builder to be called first."
                )
            apply_A = self._operator_builder(stress, strain, phi)
            rhs = self._rhs_builder(stress, strain, phi)
            Ad = self._apply_operator(apply_A, phi, use_device)
            a0 = self._residual_scale(stress, strain, phi)
            kkt = self._natural_map(phi, phi_prev, Ad, rhs, a0, use_device)
        ndof = self._n_dof(phi)
        l2 = float(kkt.get("kkt_l2_over_a0", float("nan")))
        rms = (
            l2 / math.sqrt(ndof)
            if ndof > 0 and math.isfinite(l2)
            else (0.0 if ndof == 0 else float("nan"))
        )
        kkt_over = float(kkt.get("kkt_over_a0", float("nan")))
        tol = float(cfg.kkt_tol) if cfg.kkt_tol is not None else None
        verdict = _kkt_certificate_verdict(kkt, tol)
        result = {
            "kkt_over_a0": kkt_over,
            "kkt_l2_over_a0": l2,
            "kkt_rms_over_a0": rms,
            "residual_scale": float(a0),
            "ndof": ndof,
            "bounded_solves": 0,
            "relinearisations": 1,
            "iterations": 0,
            "kkt_converged_at_start": bool(verdict["satisfied"]),
            # Threshold this verdict used (read by the coupled acceptance).
            "channel": self._channel,
            "material": self._material,
            "certificate_policy": verdict["policy"],
            "certificate_tolerance": verdict["max_tolerance"],
            "certificate_rms_tolerance": verdict["rms_tolerance"],
            "requested_kkt_tol": verdict["requested"],
        }
        if "kkt_unreg_over_a0" in kkt:
            result["kkt_unreg_over_a0"] = float(kkt["kkt_unreg_over_a0"])
        return result

    def _line_search(
        self,
        apply_A: OperatorKernel,
        rhs: Any,
        phi: Any,
        energy_before: float,
        Ad_base: Any,
        base_host: np.ndarray | None,
        stress: Any,
        strain: Any,
        use_device: bool,
    ) -> dict[str, Any]:
        """Armijo backtracking along ``s = phi_trial - phi_base`` on the channel energy.

        Accepts ``E(base + theta s) <= E(base) + c1 theta <R(base), s>`` for some
        ``theta >= 2^-max_halvings``; otherwise ``phi`` is reset to ``phi_base``.
        """
        cfg = self._cfg
        c1 = float(cfg.line_search_c1)
        if use_device:
            _sub_kernel(self._ls_dir_field, phi, self._ls_base_field)
            _residual_dot_kernel(Ad_base, rhs, self._ls_dir_field, self._scalar_out)
            (g,) = self._read_lanes(self._scalar_out, 1, "sum")
        else:
            assert base_host is not None
            s_host = self._as_array(phi) - base_host
            r = self._as_array(Ad_base) - self._as_array(rhs)
            g = float(np.dot(r.ravel(), s_host.ravel()))
        theta = 1.0
        halvings = 0
        accepted = False
        energy = float("nan")
        reason = "budget"
        # Non-descent trials (<R, s> >= 0) are reverted: Armijo would admit an energy increase.
        if not (math.isfinite(energy_before) and math.isfinite(g)):
            reason = "nonfinite"
        elif g >= 0.0:
            reason = "not_descent"
        budget = int(cfg.line_search_max_halvings) + 1 if reason == "budget" else 0
        for h in range(budget):
            if h > 0:
                theta *= 0.5
                halvings = h
                if use_device:
                    _blend_kernel(phi, self._ls_base_field, self._ls_dir_field, theta)
                else:
                    phi.assign(base_host + theta * s_host)
            Ad = self._apply_operator(apply_A, phi, use_device)
            energy = self._energy(stress, strain, phi, Ad, use_device)
            if math.isfinite(energy) and energy <= energy_before + c1 * theta * g:
                accepted = True
                reason = "armijo"
                break
        if not accepted:
            if use_device:
                native_field.copy(phi, self._ls_base_field)
            else:
                phi.assign(base_host)
            theta = 0.0
        return {
            "theta": theta,
            "halvings": halvings,
            "accepted": accepted,
            "energy_before": energy_before,
            "energy_after": energy if accepted else energy_before,
            "directional_derivative": g,
            "descent_direction": bool(math.isfinite(g) and g < 0.0),
            "reason": reason,
        }

    def frozen_probe(
        self,
        *,
        stress: Any = None,
        strain: Any = None,
        phi: Any,
        phi_prev: Any,
        relin_maxiter: int | None = None,
        label: str = "",
    ) -> dict[str, Any]:
        """Diagnostic probes on one frozen channel subproblem; restores ``phi``, commits nothing.

        (1) frozen QP with and without ``dtol``, independently re-measured; (2) re-linearisation
        certificates; (3) their Armijo records. Requires ``kkt_tol``.
        """
        if self._slab is not None:
            raise NotImplementedError("the frozen probe is not available on x slabs")
        if self._cfg.kkt_tol is None:
            raise RuntimeError("frozen_probe requires damage_solver.kkt_tol to be set.")
        use_device = self._is_device_scalar_field(phi)
        if not use_device:
            raise RuntimeError("frozen_probe requires a device (Taichi) phi field.")
        self._ensure_workspace(phi)
        entry = _to_numpy_copy(phi)

        def restore() -> None:
            # ``entry`` has the field's own dtype: the round trip is exact.
            phi.from_numpy(entry)

        def measure(apply_A: OperatorKernel, rhs: Any, a0: float) -> dict[str, float]:
            """Natural-map residual at the current iterate on the given frozen system."""
            Ad = self._apply_operator(apply_A, phi, True)
            return self._natural_map(phi, phi_prev, Ad, rhs, a0, True)

        report: dict[str, Any] = {"label": label, "ndof": self._n_dof(phi)}

        a0 = self._residual_scale(stress, strain, phi)
        apply_A = self._operator_builder(stress, strain, phi)
        rhs = self._rhs_builder(stress, strain, phi)
        report["a0"] = float(a0)
        report["kkt_at_entry"] = measure(apply_A, rhs, a0)

        base_kwargs = self._solve_kwargs_for_call(
            self._solve_kwargs_for_inner(), stress=stress, strain=strain, phi=phi
        )
        no_dtol = dict(base_kwargs)
        no_dtol["dtol"] = None
        probe1: dict[str, Any] = {}
        for name, kwargs in (("production", base_kwargs), ("dtol_disabled", no_dtol)):
            restore()
            raw, normalized = self._solve_once(apply_A, rhs, phi, phi_prev, kwargs)
            probe1[name] = {
                "stop_reason": normalized.get("stop_reason", raw.get("stop_reason")),
                "iterations": int(normalized.get("iterations", raw.get("iterations", 0))),
                "solver_converged": bool(normalized.get("converged", raw.get("converged", False))),
                "solver_reported_residual": normalized.get("residual_norm"),
                # Independent measurement on the same frozen system.
                "kkt_at_returned_iterate": measure(apply_A, rhs, a0),
                "dtol": kwargs.get("dtol"),
            }
        report["probe1_frozen_qp"] = probe1

        restore()
        ctx: dict[str, Any] = {
            "kkt_history": [],
            "line_search_history": [],
            "relinearisations": 0,
            "bounded_solves": 0,
            "coefficient_refreshes": 0,
        }
        raw_history: list[dict[str, Any]] = []
        solver_history: list[dict[str, Any]] = []
        kwargs_history: list[dict[str, Any]] = []
        limit = int(relin_maxiter or self._cfg.newton_inner_maxiter)
        certified_at = None
        for k in range(limit):
            if self._relinearise_once(
                stress,
                strain,
                phi,
                phi_prev,
                self._solve_kwargs_for_inner(),
                raw_history,
                solver_history,
                kwargs_history,
                ctx,
                True,
            ):
                certified_at = k
                break
        report["probe2_relinearisation"] = {
            "relinearisations": int(ctx["relinearisations"]),
            "bounded_solves": int(ctx["bounded_solves"]),
            "certified_at": certified_at,
            "kkt_history": ctx["kkt_history"],
            "solver_history": solver_history,
        }
        report["probe3_line_search"] = ctx["line_search_history"]
        restore()
        return report

    def _solve_newton_stagger(
        self,
        stress: Any,
        strain: Any,
        phi: Any,
        phi_prev: Any,
        solve_kwargs: dict[str, Any],
        raw_history: list[dict[str, Any]],
        solver_history: list[dict[str, Any]],
        solve_kwargs_history: list[dict[str, Any]],
        cfg: Any,
        ctx: dict[str, Any],
        use_device_delta: bool = False,
    ) -> tuple[np.ndarray | None, bool, bool]:
        """Bounded nonlinear loop of up to ``newton_inner_maxiter`` re-linearised solves.

        Returns ``(host phi or None, certified, stalled)``. see lesson L270
        """
        if use_device_delta:
            snap = self._phi_newton_snapshot_field
            native_field.copy(snap, phi)
        else:
            prev_newton = _to_numpy_copy(phi)
            current = prev_newton
        stationary = False
        stalled = False
        probe_on = self._kkt_probe_active()
        for _ in range(cfg.newton_inner_maxiter):
            stationary = self._relinearise_once(
                stress,
                strain,
                phi,
                phi_prev,
                solve_kwargs,
                raw_history,
                solver_history,
                solve_kwargs_history,
                ctx,
                use_device_delta,
            )
            if stationary:
                if not use_device_delta:
                    current = _to_numpy_copy(phi)
                break
            if use_device_delta:
                moved = self._device_delta(phi, snap)
                native_field.copy(snap, phi)
            else:
                current = _to_numpy_copy(phi)
                moved = _max_abs_delta(prev_newton, current)
                prev_newton = current
            if not (moved >= cfg.newton_inner_tol):  # NaN counts as "did not move"
                if probe_on:
                    # The installed iterate may certify where the last build did not: rebuild.
                    apply_A = self._operator_builder(stress, strain, phi)
                    rhs = self._rhs_builder(stress, strain, phi)
                    ctx["relinearisations"] += 1
                    Ad = self._apply_operator(apply_A, phi, use_device_delta)
                    a0 = self._residual_scale(stress, strain, phi)
                    kkt = self._natural_map(phi, phi_prev, Ad, rhs, a0, use_device_delta)
                    kkt["relinearisation"] = int(ctx["relinearisations"])
                    # After a solve, so a channel-loop check. see lesson L293
                    verdict = _kkt_certificate_verdict(
                        kkt, float(cfg.kkt_tol), tighten_max_to_requested=True
                    )
                    _stamp_certificate(kkt, verdict, probe_kind="final")
                    ctx["kkt_history"].append(kkt)
                    kkt["increment_finite"] = bool(math.isfinite(moved))
                    stationary = math.isfinite(moved) and verdict["satisfied"]
                    stalled = not stationary
                    ctx["terminal_probe"] = kkt
                    if stationary:
                        ctx["ended_by"] = "channel_certificate"
                break
        else:
            # Neither certified nor settled below newton_inner_tol: the loop's cap ended it.
            ctx["newton_budget_exhausted"] = True
        return (None if use_device_delta else current), stationary, stalled

    def _solve_once(
        self,
        apply_A: OperatorKernel,
        rhs: Any,
        phi: Any,
        phi_prev: Any,
        solve_kwargs: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if self._cfg.phi_solver.type == "cg":
            return self._solve_linear(apply_A, rhs, phi, solve_kwargs)
        return self._solve_bounded(apply_A, rhs, phi, phi_prev, solve_kwargs)

    def _solve_bounded(
        self,
        apply_A: OperatorKernel,
        rhs: Any,
        phi: Any,
        phi_prev: Any,
        solve_kwargs: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Solve on ``phi in [phi_prev, u]``; ``u`` is 1 or the installed per-dof bound."""
        self._solver.set_operator(apply_A)
        self._solver.set_rhs(rhs)
        ub_field = self.effective_upper_bound
        if ub_field is not None:
            solve_kwargs = dict(solve_kwargs)
            solve_kwargs["ub_field"] = ub_field
        if self._cfg.phi_solver.diagonal_preconditioner:
            if not hasattr(self, "_diagonal_assembly"):
                self._diagonal_assembly = self._allocate(
                    "the damage majorizer", lambda: DamageMajorizer(phi, slab=self._slab)
                )
            solve_kwargs = dict(solve_kwargs)
            solve_kwargs["diagonal_majorizer"] = self._diagonal_assembly.build(
                apply_A, solve_kwargs["lipschitz"], self._cfg.phi_solver.lipschitz_safety
            )
        result = self._solver.solve(phi, phi_prev, **solve_kwargs)
        reports = self._slab is None or self._slab.geometry.x_range[0] == 0
        if self._cfg.phi_solver.diagonal_preconditioner and reports:
            print(
                f"[damage:{self._solver.name}] iterations={result.get('iterations')} "
                f"pg_inf={result.get('projected_residual_inf')} "
                f"certificate_scale={result.get('certificate_scale')} "
                f"converged={result.get('converged')} "
                f"seconds={result.get('wall_time'):.3f}",
                flush=True,
            )
        raw = result if isinstance(result, dict) else {}
        return raw, _normalize_bounded_diagnostics(self._cfg.phi_solver.type, raw, solve_kwargs)

    def _solve_linear(
        self,
        apply_A: OperatorKernel,
        rhs: Any,
        phi: Any,
        solve_kwargs: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Solve unconstrained ``A phi = rhs``; history supplies irreversibility."""
        self._solver.set_operator(apply_A)
        kwargs = dict(solve_kwargs)
        precond = kwargs.pop("precond", None)
        info, iterations, residual = self._solver.solve(
            rhs,
            phi,
            rtol=kwargs.pop("rtol"),
            atol=kwargs.pop("atol"),
            maxiter=kwargs.pop("maxiter"),
            precond=precond,
            **kwargs,
        )
        raw = {
            "info": int(info),
            "converged": int(info) == 0,
            "iterations": int(iterations),
            "residual_norm": float(residual),
            "linear_residual": float(residual),
            "stop_reason": _linear_stop_reason(int(info)),
            "rtol": float(solve_kwargs["rtol"]),
            "atol": float(solve_kwargs["atol"]),
        }
        return raw, _normalize_linear_diagnostics(raw)

    def _solve_kwargs_for_inner(self) -> dict[str, Any]:
        """Map ``phi_solver`` ``rtol`` / ``maxiter`` onto the inner solver's own keyword names."""
        ps = self._cfg.phi_solver
        solver_kind = ps.type
        rtol = ps.rtol
        maxiter = ps.maxiter
        # Inner Krylov knobs of the active-set solvers default to the outer pair.
        inner_maxiter = maxiter if ps.inner_maxiter is None else int(ps.inner_maxiter)
        inner_rtol = rtol if ps.inner_rtol is None else float(ps.inner_rtol)
        if solver_kind == "cg":
            kwargs = {
                "rtol": rtol,
                "atol": self._bundle_kwargs.get("atol", 1e-12),
                "maxiter": maxiter,
                "precond": self._bundle_kwargs.get("precond"),
            }
        elif solver_kind == "pdas_cg":
            kwargs: dict[str, Any] = {
                "max_pdas_iter": maxiter,
                "max_cg_iter": inner_maxiter,
                "tol_pdas": rtol,
                "tol_cg": inner_rtol,
                "verbose": 0,
            }
            if ps.inner_atol is not None:
                kwargs["inner_atol"] = float(ps.inner_atol)
        elif solver_kind == "pdas_vi":
            kwargs = {
                "max_pdas_iter": maxiter,
                "inner_maxiter": inner_maxiter,
                "tol_pdas": rtol,
                "inner_rtol": inner_rtol,
                "verbose": 0,
            }
            if ps.inner_atol is not None:
                kwargs["inner_atol"] = float(ps.inner_atol)
        elif solver_kind == "hybrid":
            kwargs = {
                "fista_iters": maxiter if ps.warmup_iters is None else int(ps.warmup_iters),
                "pdas_max_iter": maxiter,
                "pdas_tol": rtol,
                "cg_max_iter": inner_maxiter,
                "cg_tol": inner_rtol,
                "verbose": 0,
            }
            if ps.inner_atol is not None:
                kwargs["inner_atol"] = float(ps.inner_atol)
            if ps.stop_units != "step":
                kwargs["stop_units"] = str(ps.stop_units)
        else:
            kwargs = {
                "max_iter": maxiter,
                "tol": rtol,
                "verbose": 0,
            }
            if ps.stop_units != "step":
                kwargs["stop_units"] = str(ps.stop_units)
        for key, value in self._bundle_kwargs.items():
            if key in ("rtol", "atol", "maxiter", "precond"):
                continue
            kwargs.setdefault(key, value)
        return kwargs

    def _solve_kwargs_for_call(
        self,
        base_kwargs: dict[str, Any],
        *,
        stress: Any,
        strain: Any,
        phi: Any,
    ) -> dict[str, Any]:
        """Per-call kwargs: ``a0`` scaling of state tolerances and the FISTA Lipschitz policy.

        ``power`` passes ``None`` (tisolvers' power estimate), ``fixed`` the configured constant,
        ``analytic`` the owner's live bound.
        """
        kwargs = dict(base_kwargs)
        scale: float | None = None
        if self._cfg.phi_solver.atol_state_units == "a0":
            if self._residual_scale_provider is None:
                raise RuntimeError(
                    "PFFSubSolver: phi_solver.atol_state_units='a0' requires "
                    "set_residual_scale_provider(...) before solve() (the production "
                    "SimDataBridge provides it; override mode must use 'absolute')."
                )
            try:
                scale = float(self._residual_scale_provider(stress, strain, phi))
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "PFFSubSolver residual-scale provider must return a finite positive float."
                ) from exc
            if not math.isfinite(scale) or scale <= 0.0:
                raise ValueError(
                    "PFFSubSolver residual-scale provider must return a finite positive "
                    f"float; got {scale!r}."
                )
            self._last_residual_scale = scale
        if self._cfg.phi_solver.type != "fista":
            if scale is not None:
                for key in ("atol_state", "inner_atol"):
                    if kwargs.get(key) is not None:
                        kwargs[key] = float(kwargs[key]) * scale
            return kwargs

        if self._cfg.kkt_tol is not None:
            # With a KKT certificate atol_state is already dimensionless: do not scale by a0 again.
            # see lesson L304
            kwargs["certificate_scale"] = (
                scale if scale is not None else self._residual_scale(stress, strain, phi)
            )
            kwargs["certificate_tol"] = float(self._cfg.kkt_tol * self._cfg.phi_inner_gate_ratio)
        elif scale is not None and kwargs.get("atol_state") is not None:
            kwargs["atol_state"] = float(kwargs["atol_state"]) * scale

        policy = self._cfg.phi_solver.lipschitz_mode
        if policy == "power":
            kwargs["lipschitz"] = None
            return kwargs
        if policy == "fixed":
            # PhiSolverConfig validates presence and positivity.
            kwargs["lipschitz"] = float(self._cfg.phi_solver.lipschitz_value)
            return kwargs
        if self._lipschitz_provider is None:
            raise RuntimeError(
                "PFFSubSolver analytic Lipschitz mode requires "
                "set_lipschitz_provider(...) before solve()."
            )
        try:
            lipschitz = float(self._lipschitz_provider(stress, strain, phi))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "PFFSubSolver analytic Lipschitz provider must return a finite positive float."
            ) from exc
        if not math.isfinite(lipschitz) or lipschitz <= 0.0:
            raise ValueError(
                "PFFSubSolver analytic Lipschitz provider must return a "
                f"finite positive float; got {lipschitz!r}."
            )
        kwargs["lipschitz"] = lipschitz
        return kwargs


# Exits a deck opts into to stop a bounded solve early (FISTA's ``active_frac_cap``, and the
# ``dtol`` / ``atol_state`` limits under a KKT certificate). They end the solve unconverged by
# design, so they do not count as a failed phase solve.
_RELIEF_STOP_REASONS = frozenset({"active_frac_cap", "atol_state_uncertified", "dtol_uncertified"})


def _failure_record(cfg: Any, item: dict[str, Any], solve_index: int) -> dict[str, Any]:
    """What a failed stagger pass reports about the phase solve that failed it."""
    return {
        "solver": str(cfg.phi_solver.type),
        "stop_reason": str(item.get("stop_reason")),
        "iterations": int(item.get("iterations", 0)),
        "maxiter": int(cfg.phi_solver.maxiter),
        "residual": float(item.get("tested_residual", item.get("residual_norm", float("nan")))),
        "tolerance": float(item.get("tolerance", float("nan"))),
        "test": str(item.get("test", "residual")),
        "bounded_solve": int(solve_index),
    }


def _phase_solve_failure(
    cfg: Any, solver_history: list[dict[str, Any]], *, newton_capped: bool
) -> dict[str, Any] | None:
    """``None`` when the phase solve converged by its own measure, else what stopped it.

    A solve fails when one of its inner solves stopped without meeting its own tolerance (at
    its iteration cap, or on a breakdown, an infeasible or a non-finite state), except on the
    relief exits above; with ``pff_lhs_mode='newton'`` it also fails when the re-linearisation
    loop used all ``newton_inner_maxiter`` builds without settling. With
    ``newton_inner_maxiter = 1`` the loop is one build, as on the Picard route, and its move is
    not a convergence test. A solver that meets its tolerance on its last allowed iteration
    reports converged and does not fail.
    """
    for index, item in enumerate(solver_history, start=1):
        if not item["converged"] and item.get("stop_reason") not in _RELIEF_STOP_REASONS:
            return _failure_record(cfg, item, index)
    if newton_capped and int(cfg.newton_inner_maxiter) > 1:
        last = solver_history[-1] if solver_history else {}
        record = _failure_record(cfg, last, len(solver_history))
        record["stop_reason"] = "newton_inner_maxiter"
        record["test"] = (
            f"re-linearisation loop: {int(cfg.newton_inner_maxiter)} builds without an iterate "
            f"change below newton_inner_tol={float(cfg.newton_inner_tol):.1e}"
        )
        return record
    return None


def _bounded_test(
    solver_kind: str, raw: dict[str, Any], call_kwargs: dict[str, Any]
) -> tuple[float, float, str]:
    """The residual a bounded solver tested last, the tolerance it tested against, and a label.

    These are the numbers behind the solver's own ``converged`` flag, so a solve that stopped
    unconverged can be reported against what it was asked to meet.
    """

    def num(value: Any) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return float("nan")

    if solver_kind == "fista":
        if raw.get("certificate_tol") is not None:
            return (
                num(raw.get("projected_residual_inf")),
                num(raw["certificate_tol"]),
                "projected residual (inf) against certificate_tol",
            )
        if raw.get("atol_state") is not None:
            return (
                num(raw.get("state_residual")),
                num(raw["atol_state"]),
                "state-aware residual against atol_state",
            )
        return (
            num(raw.get("residual_norm")),
            num(raw.get("stop_thresh")),
            "projected-gradient residual against max(atol, rtol*r0, tol)",
        )
    if solver_kind == "pdas_cg":
        return (
            num(raw.get("outer_residual")),
            num(raw.get("outer_tolerance")),
            "outer PDAS residual against its tolerance (and a stable, feasible active set)",
        )
    if solver_kind == "pdas_vi":
        return (
            num(raw.get("pg_metric")),
            num(raw.get("pg_thresh")),
            "projected-gradient metric against its threshold (and a stable active set)",
        )
    if solver_kind == "hybrid":
        atol_state = call_kwargs.get("atol_state")
        tolerance = atol_state if atol_state is not None else call_kwargs.get("pdas_tol")
        return (
            num(raw.get("residual_norm")),
            num(tolerance),
            "final free-set gradient norm; tolerance pdas_tol (atol_state when set)",
        )
    return num(raw.get("residual_norm")), float("nan"), "residual"


def _normalize_bounded_diagnostics(
    solver_kind: str, raw: dict[str, Any], call_kwargs: dict[str, Any] | None = None
) -> dict[str, Any]:
    status = raw.get("status")
    converged = bool(raw.get("converged", status == "converged"))
    iterations = raw.get("iterations")
    # Hybrid reports its two stages separately; sum them so FISTA warm-up work is counted.
    if solver_kind == "hybrid" and "iterations" not in raw:
        iterations = raw.get("fista_iterations", 0) + raw.get("pdas_iterations", 0)
    elif iterations is None:
        iterations = raw.get("pdas_iters", raw.get("pdas_iterations", 0))
    residual = raw.get("residual_norm", raw.get("pg_norm", raw.get("residual", float("nan"))))
    stop_reason = raw.get("stop_reason") or status
    if stop_reason is None:
        stop_reason = "converged" if converged else "maxiter"
    tested, tolerance, test = _bounded_test(solver_kind, raw, call_kwargs or {})
    return {
        "solver_kind": solver_kind,
        "converged": converged,
        "iterations": int(iterations),
        "residual_norm": float(residual),
        "kkt_residual": float(residual),
        "linear_residual": None,
        "stop_reason": str(stop_reason),
        "tested_residual": tested,
        "tolerance": tolerance,
        "test": test,
    }


def _normalize_linear_diagnostics(raw: dict[str, Any]) -> dict[str, Any]:
    residual = float(raw["residual_norm"])
    return {
        "solver_kind": "cg",
        "converged": bool(raw["converged"]),
        "iterations": int(raw["iterations"]),
        "residual_norm": residual,
        "kkt_residual": None,
        "linear_residual": residual,
        "stop_reason": str(raw["stop_reason"]),
        "tested_residual": residual,
        "tolerance": float("nan"),
        "test": f"CG residual against max(atol={raw.get('atol')}, rtol={raw.get('rtol')} * ||b||)",
    }


def _linear_stop_reason(info: int) -> str:
    return {
        0: "converged",
        1: "maxiter",
        2: "breakdown",
        -1: "operator_not_set",
    }.get(info, f"info_{info}")


def _to_numpy_copy(field: Any) -> np.ndarray:
    """Copy a Taichi field (or any array-like) to a NumPy array."""
    if hasattr(field, "to_numpy"):
        return np.asarray(field.to_numpy()).copy()
    return np.asarray(field).copy()


def _max_abs_delta(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        raise ValueError(f"phi snapshot shape changed across staggers: {a.shape} -> {b.shape}")
    if a.size == 0:
        return 0.0
    return float(np.max(np.abs(a - b)))


__all__ = ["PFFSubSolver"]
