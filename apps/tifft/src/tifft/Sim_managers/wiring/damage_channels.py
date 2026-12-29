"""Damage channels: one solver contract for the primary damage field and per-family fiber fields.

:class:`PrimaryDamageChannel` adapts the shipped full-lattice field (solved by the strategy
as before). :class:`FiberDamageChannel` owns one fiber family's compact dofs, the compact FD
Neumann gradient and a ``PFFSubSolver`` with channel 0's config, solving
``K_mass d_{k+1} + K_grad(k0) d_{k+1} = K_mass d_k - (a0 + s0)``, with
``k0 = gc_scale 2 G_Ic,F ell_F / c_alpha``. With viscosity the proximal term
``mu (d - d_n)`` is added and the mass floor applies after ``mu``; the bridge supplies
``mu = tau a0 dt_ref / dt`` via :meth:`FiberDamageChannel.set_viscous_dt`.

On x slabs a fiber channel exists on every rank, also on one without a voxel of the yarn, and its
solves are collectives: the operator fetches the neighbours' unknowns, and every maximum and sum
that a decision or a diagnostic rests on is reduced over the ranks.
"""

# No ``from __future__ import annotations``: Taichi kernels below.

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import taichi as ti

__all__ = ["FISTA_FLOOR", "FiberDamageChannel", "PrimaryDamageChannel"]

# Initial value of the running ``min_k K_raw`` (``_visc[1]``): finite, above any real tangent.
_K_RAW_MIN_INIT = 1.0e300

# Numerical floor applied before a FISTA power iteration (as channel 0); never a seed.
FISTA_FLOOR = 1.0e-6

# ``PFFSubSolver`` diagnostics forwarded verbatim when present.
_SUBSOLVER_PASSTHROUGH_KEYS = (
    "kkt_start_over_a0",
    "kkt_end_over_a0",
    "kkt_unreg_start_over_a0",
    "kkt_converged_at_start",
    "kkt_converged",
    "relinearisations",
    "bounded_solves",
    "line_search_failures",
    "line_search_theta_min",
    # lbfgs_b only
    "kkt_stalled",
    "energy_evals",
    "skipped_pairs",
)


class PrimaryDamageChannel:
    """Adapter over the shipped single damage field (channel 0)."""

    name = "primary"
    kind = "primary"
    gradient_operator = "spectral"
    output_field = "damage_full"

    def __init__(self, bridge: Any) -> None:
        self._bridge = bridge

    @property
    def ndof(self) -> int:
        dm = self._bridge.domain_manager
        return int(dm.pff_dof_map.ndof) if dm.pff_dof_map is not None else 0

    @property
    def coverage(self) -> dict[str, Any]:
        return {"n_active": self.ndof, "n_active_stencils": None, "n_isolated": 0}

    @property
    def transaction_fields(self) -> tuple[tuple[str, Any], ...]:
        return ()


@ti.data_oriented
class FiberDamageChannel:
    """The fiber-rupture damage channel of ONE yarn domain."""

    kind = "fiber"
    gradient_operator = "compact_fd_neumann"

    def __init__(self, state: Any) -> None:
        # ``state``: the family's ``FiberFamilyState`` over the union of its participants.
        self.record = state
        self.participants = list(getattr(state, "participants", ()))
        self.name = str(state.name)
        self.output_field = f"damage_{self.name}_full"
        self.ndof = int(state.n_dof)
        self.grad = state.grad
        if self.grad is None:
            raise RuntimeError(
                f"fiber channel {self.name}: the plane record has no gradient operator"
            )
        self.slab = state.slab
        self._subsolver: Any = None
        self._damage_cfg: Any = None
        # ``viscosity_enabled`` is baked into kernels via ``ti.static`` at first launch.
        self.viscosity_enabled: bool = False
        self._tau: float = 0.0
        self._tau_auto: bool = False
        self._tau_margin: float = 0.0
        self._tau_geo: float = 0.0  # exact geometric part 2 (xi - 1), >= 0
        self._anchor_iterate: bool = False
        self._visc_dt: float | None = None
        self._visc_dt_ref: float = 1.0
        self._a0_cache: float | None = None
        self._mu_host: float = 0.0
        self._visc_host_stale: bool = False
        # One finalized FieldsBuilder, never root-placed fields mid-session.
        # see lesson L235
        self._rhs = ti.field(state.damage.dtype)
        # ``_kmass``: tangent mass frozen at the last coefficient build; evaluating it at the live
        # FISTA iterate would make the operator drift and break the fixed-quadratic Lipschitz bound.
        self._kmass = ti.field(state.damage.dtype)
        # Its first entry is ``max K_mass``, the second the row bound of the gradient operator.
        self._mass_max = ti.field(state.damage.dtype)
        self._before = ti.field(state.damage.dtype)
        self._metrics = ti.field(state.damage.dtype)
        # ``_visc``: [0] mu, [1] min_k K_raw, [2] floor-hit count, [3] effective tau.
        self._visc = ti.field(state.damage.dtype)
        self._relax = ti.field(state.damage.dtype)
        builder = ti.FieldsBuilder()
        builder.dense(ti.i, max(self.ndof, 1)).place(self._rhs, self._before, self._kmass)
        builder.dense(ti.i, 2).place(self._mass_max)
        builder.dense(ti.i, 5).place(self._metrics)
        builder.dense(ti.i, 4).place(self._visc)
        builder.dense(ti.i, 3).place(self._relax)
        builder.finalize()
        self._visc.fill(0.0)
        self._relax.fill(0.0)
        self._last_diagnostics: dict[str, Any] = {}
        self._phase_op_count: int = 0

    @property
    def coverage(self) -> dict[str, Any]:
        return dict(self.record.coverage)

    @property
    def transaction_fields(self) -> tuple[tuple[str, Any], ...]:
        return self.record.transaction_fields

    def _over_ranks(self, op: str, *values: float) -> tuple[float, ...]:
        """``values`` reduced over the slabs with ``sum`` or ``max``; unchanged in a serial run."""
        return values if self.slab is None else getattr(self.slab, op)(*values)

    @property
    def subsolver(self) -> Any:
        return self._subsolver

    def configure_solver(self, damage_cfg: Any, dtype: Any) -> None:
        """Build the bounded solver over the compact 1-D layout with channel 0's config.

        Must run before any kernel launch of this channel: ``viscosity_enabled`` is read through
        ``ti.static`` at first compilation. Allocates; no collective.
        """
        from tifft.Sim_managers.factories.solver_factory import SolverFactory
        from tifft.Sim_managers.strategies.sub_solvers import PFFSubSolver
        from tisolvers.utils.layout import Layout

        visc_cfg = getattr(damage_cfg, "viscosity", None)
        if self.slab is not None and visc_cfg is not None:
            raise NotImplementedError("the damage viscosity is not available on x slabs")
        self.viscosity_enabled = visc_cfg is not None
        if visc_cfg is not None:
            tau = visc_cfg.tau
            self._tau_auto = isinstance(tau, str)
            self._tau_margin = float(getattr(visc_cfg, "tau_auto_margin", 0.5))
            # Geometric part of -min K_raw / a0 at the max-gc_scale voxel: 2 (xi - 1); 0 for AT1.
            self._tau_geo = max(0.0, 2.0 * (float(self.record.pf.Params.xi) - 1.0))
            self._tau = self._tau_geo + self._tau_margin if self._tau_auto else float(tau)
            self._anchor_iterate = (
                str(getattr(visc_cfg, "anchor", "step_start")) == "previous_iterate"
            )
        else:
            self._tau = 0.0
        # Host mirrors of ``_visc[0]`` (mu) and ``_visc[3]`` (tau); under ``tau='auto'`` the kernel
        # writes them and ``_visc_host_stale`` marks the mirrors dirty.
        self._mu_host = 0.0
        self._visc_host_stale = False
        if visc_cfg is not None:
            self._visc[3] = float(self._tau)
        layout = Layout(ndim=1, dims=(max(self.ndof, 1),), kind="scalar")
        space = (
            None
            if self.slab is None
            else self.slab.space(layout, dtype, f"{self.name}_space", owned=self.ndof)
        )
        bundle = SolverFactory.build_damage(
            damage_cfg.phi_solver,
            layout,
            dtype=dtype,
            space=space,
            first_index=self.grad.first_dof,
        )
        solver_obj = bundle.solver if hasattr(bundle, "solver") else bundle
        sub = PFFSubSolver(
            bundle, damage_cfg, slab=self.slab, n_dof=int(self.record.coverage["n_active"])
        )
        if damage_cfg.phi_solver.type == "lbfgs_b":
            # lbfgs_b: true-energy closures on the adapter's builder (placed before finalize);
            # no frozen mass, no floor.
            self._min_g = solver_obj.build_field("g")
            solver_obj.place_fields(self._min_g)
            # Loss in the adapter's reduction dtype (no f64 on Metal).
            self._min_loss = ti.field(dtype=solver_obj._reduce_dtype, name=f"{self.name}_loss")
            solver_obj.builder.place(self._min_loss)
            solver_obj.finalize()
            sub.set_energy_minimiser(
                self._minimiser_energy,
                self._minimiser_gradient,
                self._min_g,
                self._min_loss,
                prepare_fn=self._minimiser_prepare,
            )
            sub.set_residual_scale_provider(self._residual_scale_provider)
        else:
            if hasattr(solver_obj, "finalize"):
                solver_obj.finalize()
            sub.set_operator_builder(self._operator_builder)
            sub.set_rhs_builder(self._rhs_builder)
        if damage_cfg.phi_solver.type == "fista" and (
            damage_cfg.phi_solver.lipschitz_mode == "analytic"
        ):
            sub.set_lipschitz_provider(self._lipschitz_provider)
        if getattr(damage_cfg.phi_solver, "atol_state_units", "absolute") == "a0":
            sub.set_residual_scale_provider(self._residual_scale_provider)
        # The KKT natural map needs the residual scale regardless of atol_state units.
        if getattr(damage_cfg, "kkt_tol", None) is not None:
            sub.set_residual_scale_provider(self._residual_scale_provider)
        sub.set_local_energy_provider(self._local_energy_provider)
        sub.set_proximal_term_provider(self._proximal_term_provider)
        self._subsolver = sub
        self._damage_cfg = damage_cfg

    def set_viscous_mu(self, mu: float) -> None:
        """Proximal coefficient ``mu`` of the current load (sub)step (energy/volume)."""
        self._sync_visc_host()
        self._visc[0] = float(mu)
        self._mu_host = float(mu)

    def set_viscous_dt(self, dt: float, dt_ref: float = 1.0) -> None:
        """Set the step and reference pseudo-times; ``mu = tau_eff a0 dt_ref / dt``."""
        dt_f = float(dt)
        if not (dt_f > 0.0):
            raise ValueError(f"fiber channel {self.name}: dt must be > 0, got {dt!r}")
        dt_ref_f = float(dt_ref)
        if not (dt_ref_f > 0.0):
            raise ValueError(f"fiber channel {self.name}: dt_ref must be > 0, got {dt_ref!r}")
        self._visc_dt = dt_f
        self._visc_dt_ref = dt_ref_f
        self._apply_mu()

    def _sync_visc_host(self) -> None:
        """Refresh the ``(mu, tau)`` host mirrors after a device write (``tau='auto'`` only; one
        read).
        """
        if not self._visc_host_stale:
            return
        v = self._visc.to_numpy()
        self._mu_host = float(v[0])
        self._tau = float(v[3])
        self._visc_host_stale = False

    def _apply_mu(self) -> None:
        self._sync_visc_host()
        if self._visc_dt is not None:
            mu = float(self._tau) * self.residual_scale * self._visc_dt_ref / self._visc_dt
            self._visc[0] = mu
            # Host mirror written in lockstep, so no read-back is needed off the auto path.
            self._mu_host = mu

    @property
    def viscous_mu(self) -> float:
        self._sync_visc_host()
        return float(self._mu_host)

    @property
    def viscous_tau(self) -> float:
        """Effective ``tau`` (the fixed value, or the last auto value)."""
        self._sync_visc_host()
        return float(self._tau)

    @property
    def residual_scale(self) -> float:
        """This family's ``a0`` (cached after the first solve; uncached before it)."""
        if self._a0_cache is not None:
            return self._a0_cache
        return self._residual_scale_uncached()

    @property
    def viscosity_diagnostics(self) -> dict[str, Any] | None:
        """Per-stagger viscous record, or ``None`` when viscosity is off.

        ``k_mass_raw_min_over_a0`` is ``-tau_conv`` (viscosity that just convexifies the channel);
        ``floor_hits`` counts dofs where ``K_raw + mu`` still fell under the floor.
        """
        if not self.viscosity_enabled:
            return None
        v = self._visc.to_numpy()
        # One transfer for all four slots.
        self._mu_host = float(v[0])
        self._tau = float(v[3])
        self._visc_host_stale = False
        return {
            "visc_mu": float(v[0]),
            "tau": float(v[3]),
            "tau_auto": bool(self._tau_auto),
            "anchor": "previous_iterate" if self._anchor_iterate else "step_start",
            "k_mass_raw_min_over_a0": float(v[1]) / self.residual_scale,
            "floor_hits": int(v[2]),
        }

    @ti.kernel
    def _refresh_k0(self):
        """``k0 = gc_scale 2 Gc ell / c_alpha`` into the gradient operator (d-independent)."""
        rec = self.record
        for k in range(self.ndof):
            _a0, k0, _s0 = rec.pf.phase_coeffs_local(
                0.0, 0.0, rec.gc_scale[k], rec.a1[k], rec.kappa_Gamma, rec.phase_ell_ratio_at(k)
            )
            self.grad.q[k] = k0

    @ti.kernel
    def _energy_reduce(self, loss: ti.template(), Kd: ti.template()):
        """``loss += sum_k [E_loc(d_k) + 1/2 d_k (K_grad d)_k]`` at the live ``rec.damage``."""
        rec = self.record
        for k in range(self.ndof):
            d = rec.damage[k]
            e = rec.pf.local_energy_density_local(
                d,
                rec.history[k],
                rec.gc_scale[k],
                rec.a1[k],
                rec.kappa_Gamma,
                rec.phase_ell_ratio_at(k),
            )
            if ti.static(rec.phase_mass_reduced):
                feedback = rec.pf.cohesive_phase_feedback(
                    rec.phase_mass_anchor[k],
                    rec.a1[k],
                    rec.kappa_Gamma,
                    rec.drive_derivative[k],
                    rec.phase_ell_ratio_at(k),
                )
                delta = d - rec.phase_mass_anchor[k]
                e += 0.5 * feedback * delta * delta
            loss[None] += e + 0.5 * d * Kd[k]

    @ti.kernel
    def _gradient_local_add(self, g: ti.template()):
        """``g += a0(d) + s0(d)`` — the local part of the channel residual at the live iterate."""
        rec = self.record
        for k in range(self.ndof):
            a0, _k0, s0 = rec.pf.phase_coeffs_local(
                rec.damage[k],
                rec.history[k],
                rec.gc_scale[k],
                rec.a1[k],
                rec.kappa_Gamma,
                rec.phase_ell_ratio_at(k),
            )
            g[k] += a0 + s0
            if ti.static(rec.phase_mass_reduced):
                feedback = rec.pf.cohesive_phase_feedback(
                    rec.phase_mass_anchor[k],
                    rec.a1[k],
                    rec.kappa_Gamma,
                    rec.drive_derivative[k],
                    rec.phase_ell_ratio_at(k),
                )
                g[k] += feedback * (rec.damage[k] - rec.phase_mass_anchor[k])

    def _minimiser_prepare(self, stress, strain, phi) -> None:
        """Once per frozen subproblem: ``k0`` into the gradient operator (frozen for the solve)."""
        self.record.refresh_ell_ratio()
        self._refresh_k0()
        self.grad.refresh_coefficient()

    def _minimiser_energy(self) -> None:
        """``loss[None] += E_c(rec.damage)``. see lesson L255 (work
        accounting)
        """
        self._phase_op_count += 1
        self.grad.apply(self._rhs, self.record.damage)  # ``_rhs`` doubles as the K_grad d scratch
        self._energy_reduce(self._min_loss, self._rhs)

    def _minimiser_gradient(self) -> None:
        """``g = R_c(rec.damage) = a0 + s0 + K_grad d``."""
        self._phase_op_count += 1
        self.grad.apply(self._min_g, self.record.damage)
        self._gradient_local_add(self._min_g)

    @ti.kernel
    def _reduce_local_energy(self, out: ti.template(), slot: ti.i32):
        """``out[slot] += sum_k [E_loc(d_k) - 1/2 K_mass,k d_k^2]`` at the live ``rec.damage``.

        Subtracting the frozen mass makes ``+ 1/2 <d, A d>`` equal the channel energy
        ``E_loc + 1/2 <d, K_grad d>`` (uniform voxel volume factored out). Atomic float sum.
        """
        rec = self.record
        for k in range(self.ndof):
            d = rec.damage[k]
            e = rec.pf.local_energy_density_local(
                d,
                rec.history[k],
                rec.gc_scale[k],
                rec.a1[k],
                rec.kappa_Gamma,
                rec.phase_ell_ratio_at(k),
            )
            if ti.static(rec.phase_mass_reduced):
                feedback = rec.pf.cohesive_phase_feedback(
                    rec.phase_mass_anchor[k],
                    rec.a1[k],
                    rec.kappa_Gamma,
                    rec.drive_derivative[k],
                    rec.phase_ell_ratio_at(k),
                )
                delta = d - rec.phase_mass_anchor[k]
                e += 0.5 * feedback * delta * delta
            out[slot] += e - 0.5 * self._kmass[k] * d * d

    def _local_energy_provider(self, stress, strain, phi, out, slot) -> None:
        """Add the local channel energy minus the frozen quadratic mass into ``out[slot]``."""
        self._reduce_local_energy(out, int(slot))

    def _proximal_term_provider(self) -> tuple[float, Any]:
        """``(mu, anchor)`` of the proximal term; ``anchor`` is ``d_n`` under ``step_start``, else
        ``None``.
        """
        if not self.viscosity_enabled:
            return 0.0, None
        self._sync_visc_host()
        mu = float(self._mu_host)
        return mu, (None if self._anchor_iterate else self.record.damage_prev)

    @ti.kernel
    def _reduce_relaxation(self):
        rec = self.record
        for i in range(3):
            self._relax[i] = 0.0
        for k in range(self.ndof):
            a = rec.damage[k]
            dl = a - rec.damage_prev[k]
            ti.atomic_max(self._relax[0], ti.abs(dl))
            self._relax[1] += dl * dl
            self._relax[2] += a * a

    def relaxation_increment(self) -> tuple[float, float, float]:
        """``(max|d - d_n|, sum (d - d_n)^2, sum d^2)`` on device for the pseudo-transient stop
        test.
        """
        self._reduce_relaxation()
        r = [float(v) for v in self._relax.to_numpy()]
        return (*self._over_ranks("max", r[0]), *self._over_ranks("sum", *r[1:]))

    @ti.kernel
    def _refresh_coefficients(
        self,
        a0_scale: ti.f64,
        dt_ref: ti.f64,
        dt: ti.f64,
        tau_geo: ti.f64,
        tau_margin: ti.f64,
        set_mu: ti.i32,
    ):
        """Build ``k0``, the RHS and ``max K_mass`` once per stagger.

        Viscous path: mass = ``max(K_raw + mu, floor)``, RHS gains ``-mu (d - anchor)``, and
        ``min K_raw`` / floor hits go to ``_visc[1:2]``. ``tau='auto'``: a first loop reduces
        ``min K_raw`` at the live iterate and sets ``tau = max(tau_geo, -min K_raw / a0) + margin``,
        ``mu = tau a0 dt_ref / dt`` device-side (not lagged); ``set_mu = 0`` before the first
        :meth:`set_viscous_dt`. The scalar arguments are ignored off the auto path.
        """
        rec = self.record
        mu = 0.0
        if ti.static(self.viscosity_enabled):
            if ti.static(self._tau_auto):
                self._visc[1] = _K_RAW_MIN_INIT
                for k in range(self.ndof):
                    K_raw = 0.0
                    if ti.static(rec.phase_mass_reduced):
                        K_raw, _a0, _k0, _s0 = rec.pf.phase_tangent_coeffs_local_reduced_raw(
                            rec.damage[k],
                            rec.history[k],
                            rec.gc_scale[k],
                            rec.a1[k],
                            rec.kappa_Gamma,
                            rec.drive_derivative[k],
                            rec.phase_ell_ratio_at(k),
                        )
                    else:
                        K_raw, _a0, _k0, _s0 = rec.pf.phase_tangent_coeffs_local_raw(
                            rec.damage[k],
                            rec.history[k],
                            rec.gc_scale[k],
                            rec.a1[k],
                            rec.kappa_Gamma,
                            rec.phase_ell_ratio_at(k),
                        )
                    ti.atomic_min(self._visc[1], K_raw)
                # Same expression order as the host rule, so the bits match.
                k_raw_min = self._visc[1]
                measured = 0.0
                if k_raw_min < _K_RAW_MIN_INIT:
                    measured = -k_raw_min / a0_scale
                tau = ti.max(tau_geo, measured) + tau_margin
                self._visc[3] = tau
                if set_mu != 0:
                    self._visc[0] = tau * a0_scale * dt_ref / dt
            self._visc[1] = _K_RAW_MIN_INIT
            self._visc[2] = 0.0
            # Read ``mu`` once, serially, before the parallel loop.
            mu = self._visc[0]
        self._mass_max[0] = 0.0
        for k in range(self.ndof):
            d = rec.damage[k]
            H = rec.history[k]
            if ti.static(self.viscosity_enabled):
                # One tangent evaluation per dof: raw mass + mu, floored after.
                K_raw = 0.0
                a0 = 0.0
                k0 = 0.0
                s0 = 0.0
                if ti.static(rec.phase_mass_reduced):
                    K_raw, a0, k0, s0 = rec.pf.phase_tangent_coeffs_local_reduced_raw(
                        d,
                        H,
                        rec.gc_scale[k],
                        rec.a1[k],
                        rec.kappa_Gamma,
                        rec.drive_derivative[k],
                        rec.phase_ell_ratio_at(k),
                    )
                else:
                    K_raw, a0, k0, s0 = rec.pf.phase_tangent_coeffs_local_raw(
                        d,
                        H,
                        rec.gc_scale[k],
                        rec.a1[k],
                        rec.kappa_Gamma,
                        rec.phase_ell_ratio_at(k),
                    )
                K_visc = K_raw + mu
                K_mass = ti.max(K_visc, rec.pf.k_mass_floor)
                self.grad.q[k] = k0
                # Same floored mass on both sides: a fixed point solves R(d) + mu (d - anchor) = 0.
                # see lesson L237
                # Anchor (compile-time): d_n (Duvaut-Lions) or d^k (proximal Picard; zero at build).
                anchor = d
                if ti.static(not self._anchor_iterate):
                    anchor = rec.damage_prev[k]
                self._rhs[k] = K_mass * d - (a0 + s0) - mu * (d - anchor)
                self._kmass[k] = K_mass
                ti.atomic_max(self._mass_max[0], K_mass)
                ti.atomic_min(self._visc[1], K_raw)
                # Atomic only on the rare hits.
                if K_visc < rec.pf.k_mass_floor:
                    self._visc[2] += 1.0
            else:
                K_mass = 0.0
                a0 = 0.0
                k0 = 0.0
                s0 = 0.0
                if ti.static(rec.phase_mass_reduced):
                    K_mass, a0, k0, s0 = rec.pf.phase_tangent_coeffs_local_reduced(
                        d,
                        H,
                        rec.gc_scale[k],
                        rec.a1[k],
                        rec.kappa_Gamma,
                        rec.drive_derivative[k],
                        rec.phase_ell_ratio_at(k),
                    )
                else:
                    K_mass, a0, k0, s0 = rec.pf.phase_tangent_coeffs_local(
                        d,
                        H,
                        rec.gc_scale[k],
                        rec.a1[k],
                        rec.kappa_Gamma,
                        rec.phase_ell_ratio_at(k),
                    )
                self.grad.q[k] = k0
                self._rhs[k] = K_mass * d - (a0 + s0)
                self._kmass[k] = K_mass
                ti.atomic_max(self._mass_max[0], K_mass)

    @ti.kernel
    def _apply_mass(self, y: ti.template(), x: ti.template()):
        """``y = diag(K_mass) x`` with the mass frozen at the last coefficient build."""
        for k in range(self.ndof):
            y[k] = self._kmass[k] * x[k]

    def apply_A(self, y, x) -> None:
        """``y = diag(K_mass) x + K_grad x`` (the compact twin of ``PF_LHS_Het``)."""
        self._apply_mass(y, x)
        self.grad.apply_add(y, x)

    @ti.kernel
    def _apply_A_fused(self, y: ti.template(), x: ti.template()):
        """One-launch, bit-identical twin of :meth:`apply_A` for the FISTA hot loop.

        The caller refreshes ``x`` on the gradient operator first.
        """
        for k in range(self.ndof):
            y[k] = self._kmass[k] * x[k]
        ny = ti.static(self.grad._ny)
        nz = ti.static(self.grad._nz)
        for dd in range(self.ndof):
            f = self.grad.dof_to_flat[dd]
            i = f // (ny * nz)
            j = (f // nz) % ny
            kk = f % nz
            acc = 0.0
            for a in ti.static(range(3)):
                for step in ti.static((-1, 1)):
                    dj = self.grad._neighbor_dof(i, j, kk, a, step)
                    if dj >= 0:
                        w = 0.5 * (self.grad.q[dd] + self.grad._coefficient_at(dj))
                        difference = x[dd] - self.grad._unknown_at(x, dj)
                        acc += w * difference * ti.static(self.grad._inv_h2[a])
            y[dd] += acc

    def _operator_builder(self, stress, strain, phi):
        self.record.refresh_ell_ratio()
        if self._tau_auto and self.viscosity_enabled:
            # ``tau='auto'``: decided device-side in the build kernel at this iterate, one launch.
            dt = self._visc_dt
            self._refresh_coefficients(
                self.residual_scale,
                self._visc_dt_ref,
                dt if dt is not None else 1.0,
                self._tau_geo,
                self._tau_margin,
                0 if dt is None else 1,
            )
            # The kernel owns ``_visc[0]`` / ``_visc[3]``; host mirrors refresh on demand.
            self._visc_host_stale = True
        else:
            self._refresh_coefficients(0.0, 1.0, 1.0, 0.0, 0.0, 0)
        self.grad.refresh_coefficient()
        apply = self._apply_A_fused

        def counted(y, x):
            self._phase_op_count += 1
            self.grad.refresh(x)
            apply(y, x)
            if self.ndof == 0:
                y.fill(0.0)  # the unused entry has to stay out of every norm

        return counted

    def _rhs_builder(self, stress, strain, phi):
        return self._rhs

    def _residual_scale_uncached(self) -> float:
        params = self.record.pf.Params
        base = float(params.Gc) / (float(params.c_alpha) * float(params.ell))
        own = self.record.gc_scale.to_numpy()[: self.ndof]
        (largest,) = self._over_ranks("max", float(np.max(own)) if own.size else 0.0)
        return base * largest

    def _residual_scale_provider(self, stress, strain, phi) -> float:
        """``max_k gc_scale[k] G_Ic / (c_alpha ell_F)``: the family's ``a0``, cached after the first
        solve.
        """
        if self._a0_cache is None:
            self._a0_cache = self._residual_scale_uncached()
        return self._a0_cache

    @ti.kernel
    def _reduce_row_sums(self):
        self._mass_max[1] = 0.0
        for k in range(self.ndof):
            ti.atomic_max(self._mass_max[1], self.grad.row_sum(k))

    def _lipschitz_provider(self, stress, strain, phi) -> float:
        """``safety * (max K_mass + ||K_grad||)`` with a Gershgorin bound on ``K_grad``."""
        safety = float(getattr(self._damage_cfg.phi_solver, "lipschitz_safety", 1.0) or 1.0)
        self._reduce_row_sums()
        if self.slab is not None:
            self.slab.reduce_lanes(self._mass_max, 2, "max")
        mass, row_sum = self._mass_max.to_numpy()
        base = float(mass) + float(row_sum)
        return max(safety, 1.0) * base

    @ti.kernel
    def _floor(self, floor: ti.template()):
        rec = self.record
        for k in range(self.ndof):
            rec.damage[k] = ti.max(rec.damage[k], floor)

    @ti.kernel
    def _snapshot_before(self):
        rec = self.record
        for k in range(self.ndof):
            self._before[k] = rec.damage[k]

    @ti.kernel
    def _reduce_metrics(self):
        """``(max|delta|, sum delta^2, sum after^2, sum before^2, max after)`` in one read-back.

        The sums are atomic (reduction-order tolerance class); the maxima are exact.
        """
        rec = self.record
        for i in range(5):
            self._metrics[i] = 0.0
        for k in range(self.ndof):
            a = rec.damage[k]
            b = self._before[k]
            dl = a - b
            ti.atomic_max(self._metrics[0], ti.abs(dl))
            self._metrics[1] += dl * dl
            self._metrics[2] += a * a
            self._metrics[3] += b * b
            ti.atomic_max(self._metrics[4], a)

    @ti.kernel
    def _scatter_to_full(self):
        rec = self.record
        nz = ti.static(int(self.grad.dims[2]))
        ny = ti.static(int(self.grad.dims[1]))
        for k in range(self.ndof):
            f = self.grad.dof_to_flat[k]
            i = f // (ny * nz)
            j = (f // nz) % ny
            l = f % nz
            rec.damage_full[i, j, l] = rec.damage[k]

    def scatter_to_full(self) -> None:
        """Refresh the full-lattice output carrier (inactive voxels stay 0)."""
        self.record.damage_full.fill(0.0)
        self._scatter_to_full()

    def arm_frozen_probe(
        self,
        steps: "set[int] | None",
        out_dir: Any,
        stagger: int = 1,
        relin_maxiter: int | None = None,
    ) -> None:
        """Fire :meth:`PFFSubSolver.frozen_probe` once per listed step at stagger ``stagger``.

        Non-committal: the probe restores the iterate, so armed and unarmed runs match.
        """
        self._probe_steps = set(steps or ())
        self._probe_dir = out_dir
        self._probe_stagger = int(stagger)
        self._probe_relin = relin_maxiter
        self._probe_calls: dict[int, int] = {}
        self._probe_fired: set[int] = set()

    def _maybe_frozen_probe(self, step_idx: int) -> None:
        """Run the frozen probe if this step/stagger is the armed one."""
        steps = getattr(self, "_probe_steps", None)
        if not steps or step_idx not in steps or step_idx in self._probe_fired:
            return
        n = self._probe_calls.get(step_idx, 0) + 1
        self._probe_calls[step_idx] = n
        if n != self._probe_stagger:
            return
        self._probe_fired.add(step_idx)
        rec = self.record
        report = self._subsolver.frozen_probe(
            phi=rec.damage,
            phi_prev=rec.damage_prev,
            relin_maxiter=self._probe_relin,
            label=f"{self.name}@step{step_idx}.stagger{n}",
        )
        report["channel"] = self.name
        report["step"] = int(step_idx)
        report["stagger"] = int(n)
        path = Path(self._probe_dir) / f"frozen_probe_{self.name}_step{step_idx}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
        print(f"      frozen probe -> {path}", flush=True)
        # Also dump the frozen subproblem for offline solver comparisons.
        self.dump_frozen_state(path.with_suffix(".npz"))

    def dump_frozen_state(self, path: Any) -> None:
        """Write the channel's frozen subproblem (compact state, geometry, PF params) to an NPZ.

        ``kappa_Gamma`` (not the bulk ``kappa``) drives ``(1 - kappa_Gamma) omega'(d) H``.
        see lesson L311
        """
        rec = self.record
        P = rec.pf.Params
        np.savez_compressed(
            Path(path),
            channel=str(self.name),
            damage=rec.damage.to_numpy(),
            damage_prev=rec.damage_prev.to_numpy(),
            history=rec.history.to_numpy(),
            a1=rec.a1.to_numpy(),
            gc_scale=rec.gc_scale.to_numpy(),
            dof_to_flat=self.grad.dof_to_flat.to_numpy(),
            shape=np.asarray(self.grad.dims, dtype=np.int64),
            spacing=np.asarray(self.grad.spacing, dtype=np.float64),
            periodic=np.asarray(self.grad.periodic, dtype=bool),
            Gc=float(P.Gc),
            ell=float(P.ell),
            c_alpha=float(P.c_alpha),
            xi=float(P.xi),
            m=float(P.m),
            a1_params=float(P.a1),
            a2=float(P.a2),
            a3=float(P.a3),
            kappa=float(P.kappa),
            kappa_Gamma=float(rec.kappa_Gamma),
            residual_scale=float(self.residual_scale),
            k_mass_floor=float(rec.pf.k_mass_floor),
        )

    def solve(self, step_idx: int) -> dict[str, Any]:
        """One bounded solve of ``phi_F`` at frozen mechanics and history."""
        if self._subsolver is None:
            raise RuntimeError(
                f"fiber channel {self.name}: configure_solver() was not called "
                "(UnifiedSimManager wires it after the primary PFF sub-solver)."
            )
        rec = self.record
        cfg = self._damage_cfg
        # Measure the increment before the FISTA floor, or a quiescent channel reports ~1e24.
        self._snapshot_before()
        if cfg.phi_solver.type == "fista" and cfg.phi_solver.lipschitz_mode == "power":
            self._floor(FISTA_FLOOR)
        # After the floor: probe the exact iterate the bounded solve starts from.
        self._maybe_frozen_probe(step_idx)
        diag = self._subsolver.solve(
            stress=None, strain=None, phi=rec.damage, phi_prev=rec.damage_prev
        )
        self._reduce_metrics()
        m = [float(v) for v in self._metrics.to_numpy()]
        m[0], m[4] = self._over_ranks("max", m[0], m[4])
        m[1:4] = self._over_ranks("sum", *m[1:4])
        max_abs = m[0]
        norm_delta = float(np.sqrt(m[1]))
        # Relative to the larger state: 0 for a channel staying at 0, 1 when nucleating from 0.
        denom = max(float(np.sqrt(m[2])), float(np.sqrt(m[3])))
        rel = 0.0 if norm_delta == 0.0 else norm_delta / max(denom, 1e-30)
        out = {
            "channel": self.name,
            "converged": bool(diag.get("solver_converged", diag.get("converged", False))),
            "iterations": int(diag.get("iterations", 0)),
            "stop_reason": diag.get("stop_reason"),
            "max_abs": max_abs,
            "relative_l2": rel,
            "phi_max": m[4],
            "n_active": self.record.coverage["n_active"],
        }
        # The device maximum drops a NaN entry; the sum keeps it.
        if not math.isfinite(max_abs) or math.isnan(norm_delta):
            raise RuntimeError(f"fiber channel {self.name}: non-finite damage after the solve")
        if diag.get("phase_solve_failure") is not None:
            # Present only for a failed solve; the strategy applies on_stagger_failure to it.
            out["phase_solve_failure"] = diag["phase_solve_failure"]
        # Present only when ``kkt_tol`` / ``line_search`` are configured.
        for key in _SUBSOLVER_PASSTHROUGH_KEYS:
            if key in diag:
                out[key] = diag[key]
        if self.viscosity_enabled:
            # Disabled path keeps the diag key set unchanged (goldens, CSV columns).
            out.update(self.viscosity_diagnostics)
        self._last_diagnostics = out
        return out

    def evaluate_kkt(self, step_idx: int | None = None) -> dict[str, Any]:
        """Rebuild this channel's nonlinear residual without mutating damage."""
        if self._subsolver is None:
            raise RuntimeError(
                f"fiber channel {self.name}: configure_solver() was not called "
                "(UnifiedSimManager wires it after the primary PFF sub-solver)."
            )
        rec = self.record
        diag = self._subsolver.evaluate_kkt(
            stress=None, strain=None, phi=rec.damage, phi_prev=rec.damage_prev
        )
        out = {
            "channel": self.name,
            "converged": bool(diag.get("kkt_converged_at_start", False)),
            "iterations": 0,
            "bounded_solves": 0,
            "stop_reason": "evaluate_kkt",
            "max_abs": 0.0,
            "relative_l2": 0.0,
            "n_active": self.record.coverage["n_active"],
            "kkt_start_over_a0": diag.get("kkt_over_a0"),
            "kkt_over_a0": diag.get("kkt_over_a0"),
            "kkt_l2_over_a0": diag.get("kkt_l2_over_a0"),
            "kkt_rms_over_a0": diag.get("kkt_rms_over_a0"),
            "kkt_converged_at_start": diag.get("kkt_converged_at_start"),
            "residual_scale": diag.get("residual_scale"),
        }
        if "kkt_unreg_over_a0" in diag:
            out["kkt_unreg_over_a0"] = diag["kkt_unreg_over_a0"]
        return out
