"""Mechanical integrator for elastic materials (no plastic GP fields): ``MechanicalIntegrator``.

Small strain: sigma = C : eps from the total strain. Total Lagrangian: SVK with the
constant C, or a finite-strain law through ``eval_pk2`` rotated in/out by the per-element
``R_palette[orient_id[e]]``; history-dependent laws (LogStrainHill / LogStrainJ2) update
GP history in a staged, all-or-nothing transaction when the law can certify convergence; their
tangent is the PK2 (B + BNL)^T C6 (B + BNL) + K_geo form, or with ``_tl_tangent_symmetric=False``
the exact, unsymmetric grad(N)^T (dP/dF) grad(N) form.
With ``enable_hourglass_control`` the one-point HEX8 uses the element mean gradient and adds
the stabilisation from its stored factors (``HourglassAssemblerMixin``): K_h on the small-strain
route, the objective rotated-amplitude form on the SVK total-Lagrangian route. On the
small-strain route ``enable_hourglass_factored_tangent`` keeps K_h out of ``Sim.Ktangent`` and
applies it from the factors (opt-in; see that method for its status).

Eigenstrains (``bind_eigenstrain``, ``_eigenstrain.py``): the small-strain routes give the law
``eps - eps*(T)``; the SVK and stateless finite-strain routes give it ``F F*^-1(T)`` and map its
PK2 stress and tangent back to the reference configuration
(``EigenstrainCoupling.pk2_from_mechanical`` / ``pk2_tangent_from_mechanical``). ``T`` is the
nodal temperature at the Gauss point when the pass runs. The hourglass, per-point stiffness
field on TL and finite-strain history routes refuse an eigenstrain.
"""

import taichi as ti

from ticonstit.bricks.hencky_anisotropic import CERT_METRIC_NAMES
from ticonstit.utils.math_utils import R4_rotate
from ticonstit.utils.tensor_spectral import r4_to_voigt6, voigt6_to_r4
from tisolvers.utils.reductions import finite_as

from ._abs_force import AbsForceMixin
from ._block_jacobi_assembly import (
    BlockJacobiAssemblerMixin,
    DiagonalJacobiPreconditionerMixin,
)
from ._eigenstrain import EigenstrainKinematicsMixin
from ._hourglass_assembly import HourglassAssemblerMixin
from ._tl_assembly import TLAssemblerMixin

# Rejected GPs listed in the transaction error; the full arrays are kept on
# ``last_hist_transaction_failure``.
_MAX_REPORTED_FAILED_GPS = 4


@ti.data_oriented
class MechanicalIntegrator(
    AbsForceMixin,
    BlockJacobiAssemblerMixin,
    DiagonalJacobiPreconditionerMixin,
    TLAssemblerMixin,
    HourglassAssemblerMixin,
    EigenstrainKinematicsMixin,
):
    """Elastic mechanical FE integrator (small strain or TL); ``Precon_Ku`` comes from the mixin."""

    ABS_FORCE_SCATTER = True

    CONSISTENT_TL_TANGENT_REFUSAL = (
        "the elastic integrator has no corotational closest-point step; its TL tangents are "
        "the 'symmetric' and 'exact' variants"
    )

    def __init__(self, Sim):
        self.Sim = Sim
        # Read at JIT time for loop bounds and matrix sizes.
        self.dim = Sim.dim
        self.float_ti = Sim.default_fp
        self.NELM = Sim.NELM
        self.nverts = Sim.nverts
        self._grouped = False
        self._group_constit = None
        self._group_elem = None
        self._owned_count = self.NELM
        element = getattr(Sim, "element", None)
        self.nGP_full = getattr(element, "nGP_full", getattr(element, "nGP", 0))
        self.GPs_Full = getattr(element, "GPs_Full", getattr(element, "GPs", None))
        self.has_rho_by_mat = hasattr(Sim, "rho_by_mat") and hasattr(Sim, "mat_id_ti")
        # Kinematics and constitutive-route switches; the factory sets them before JIT.
        self._formulation = "small_strain"
        self._geometric_stiffness = False
        # TL + a stateless finite-strain law: rotate F into the material frame by
        # R_palette[orient_id[e]] (an indexed gather, not a branch), call Constit.eval_pk2, rotate
        # (S, C) back. The identity palette makes this an exact no-op.
        self._oriented_eval_pk2 = False
        self._checked_stateless_tl = False
        self._tl_kinematic_status = None
        # St.-Venant–Kirchhoff force pass that skips and flags invalid points (enable_tl_jacobian_guard).
        self._tl_jacobian_guard = False
        # Same route, but the law takes (F, element, gp): Elastic.model "field".
        self._gp_indexed_eval_pk2 = False
        # Small strain with a per-(element, GP) stiffness Constit.get_Lmat_gp (Elastic.model "field").
        self._gp_indexed_small_strain = False
        # TL + a history-dependent law: history be_t / ep_t is kept un-rotated in the material
        # frame (exact under TL, where R is constant). Exclusive with _oriented_eval_pk2.
        self._oriented_eval_pk1_hist = False
        # Tangent variant of the history route (physics.mechanics.tl_tangent, set by the operator
        # factory). True: PK2 path, K = (B + BNL)^T C6 (B + BNL) + K_geo. False (with
        # geometric_stiffness): PK1 path, K = grad(N)^T A grad(N) with A = dP/dF, the exact and
        # unsymmetric linearisation. The Hill-Hencky law has a fixed spatial metric, so dS/dE is
        # not minor-symmetric once plastic and no 6x6 PK2 tangent is consistent.
        self._tl_tangent_symmetric = True
        # Per-(element, GP) cache of (S_voigt, S_pk2) and C6 (PK2 path) or A (PK1 path), filled by
        # a flat (element, GP) kernel: unrolling the heavy law over the GP loop hangs the Taichi
        # 1.7.4 JIT.
        self._tl_hist_Svoigt = None
        self._tl_hist_Spk2 = None
        self._tl_hist_C6 = None
        self._tl_hist_A = None
        # Staging fields of the history transaction; allocated only for transactional laws.
        self._tl_hist_be_stage = None
        self._tl_hist_ep_stage = None
        self._tl_hist_status = None
        self._tl_hist_reason = None
        self._tl_hist_metrics = None
        self._tl_hist_failures = None
        # Host-side diagnostics of the latest rejection.
        self.last_hist_transaction_failure = None
        # One-point HEX8 hourglass control (HourglassAssemblerMixin), bound before the first JIT.
        self._hg_init()
        # Eigenstrain coupling (EigenstrainKinematicsMixin); pass-through until bound.
        self._eig_init()
        # The transaction needs a tangent-free, a full-tangent and a certificate entry on the law
        # (LogStrainHill has all three). Other laws (e.g. LogStrainJ2) commit unconditionally
        # through _oriented_hist_store_kernel, since they cannot report a local failure.
        constit = getattr(Sim, "Constit", None)
        self._oriented_hist_transactional = bool(
            callable(getattr(constit, "eval_pk2_stress_diagnostics", None))
            and callable(getattr(constit, "eval_pk2_diagnostics", None))
            and callable(getattr(constit, "certify_pk2_stress_diagnostics", None))
        )

    def set_constitutive_group(self, constitutive, element_ids):
        """Bind the stateless elastic object and original-element map before kernel compilation.

        See lesson L20261111-0mty.
        """
        import numpy as np

        if self._grouped:
            raise ValueError("The elastic material group is already bound")
        # The constant (small-strain or St.-Venant-Kirchhoff) and stateless PK2 paths read
        # the group law; the history and per-point stiffness paths read Sim.Constit.
        if (
            self._formulation not in ("small_strain", "total_lagrangian")
            or self._oriented_eval_pk1_hist
            or self._gp_indexed_eval_pk2
            or self._gp_indexed_small_strain
        ):
            raise ValueError("Elastic material groups require a stateless law bound per group")
        ids = np.asarray(element_ids, dtype=np.int32)
        if ids.ndim != 1 or not ids.size:
            raise ValueError("An elastic material group must own at least one element")
        self._group_constit = constitutive
        self._group_elem = ti.field(dtype=ti.i32, shape=ids.size)
        self._group_elem.from_numpy(ids)
        self._owned_count = int(ids.size)
        self._grouped = True

    def bind_eigenstrain(self, coupling, *, adiabatic=False, adiabatic_live=False):
        """Bind this integrator's eigenstrain coupling; call after the route flags, before JIT.

        Refuses the routes that would drop it: hourglass control, the finite-strain history
        laws (their trial F_t would need the start-of-step stretch and the PK1 tangent its own
        pull-back) and the per-point stiffness field under TL. ``adiabatic`` (thermal PDE off,
        beside rate-form groups) reads the adiabatic Gauss-point temperature ``El_Temp0``, or
        with ``adiabatic_live`` (explicit dynamics) ``El_Temp``; this integrator never heats
        it, so its elements see their initial temperature.
        """
        if coupling.has_eigenstrain:
            route = None
            if getattr(self, "_hourglass_control", False):
                route = "one-point HEX8 hourglass control"
            elif self._oriented_eval_pk1_hist:
                route = "the finite-strain history route (LogStrainHill / LogStrainJ2)"
            elif self._gp_indexed_eval_pk2:
                route = "the per-point stiffness field (Elastic.model='field') under TL"
            if route is not None:
                raise NotImplementedError(
                    f"physics.mechanics.eigenstrains is not wired for {route}; the elastic "
                    "integrator applies it on the small-strain, St. Venant-Kirchhoff and "
                    "stateless finite-strain routes only."
                )
        super().bind_eigenstrain(coupling, adiabatic=adiabatic, adiabatic_live=adiabatic_live)

    def enable_checked_stateless_tl(self, status):
        """Bind the shared trial flag for an identity-oriented hyperelastic group."""
        self._oriented_eval_pk2 = True
        # Resolve the switch before Taichi parses the kernel. See lesson L101.
        self._checked_stateless_tl = True
        self._tl_kinematic_status = status

    def enable_tl_jacobian_guard(self, status):
        """Guard the St.-Venant–Kirchhoff force pass of a constant-stiffness group with ``status``.

        A Gauss point with a nonpositive or nonfinite Jacobian, or a nonfinite strain or
        stress, adds no force, writes no stress or strain and raises ``status``, the same
        check the checked stateless route makes. Valid points are evaluated exactly as without
        the guard. Only the force pass is guarded: explicit dynamics, which reads ``status``
        once per trial, assembles no tangent. Call before the first JIT.
        """
        if (
            self._formulation != "total_lagrangian"
            or self._oriented_eval_pk2
            or self._oriented_eval_pk1_hist
            or self._gp_indexed_eval_pk2
            or getattr(self, "_hourglass_control", False)
        ):
            raise ValueError(
                "The TL Jacobian guard applies to the constant-stiffness St.-Venant–Kirchhoff route"
            )
        self._tl_jacobian_guard = True
        self._tl_kinematic_status = status

    @property
    def _constant_law(self):
        if self._group_constit is not None:
            return self._group_constit
        return self.Sim.Constit

    @ti.func
    def _element_from_range(self, index):
        element = index
        if ti.static(self._grouped):
            element = self._group_elem[index]
        return element

    def _hist_pk1_tangent(self) -> bool:
        """True when the history route assembles the PK1 tangent (read before the first JIT).

        ``geometric_stiffness=False`` keeps the PK2 path: dP/dF carries the initial-stress part,
        which that switch removes.
        """
        return (not self._tl_tangent_symmetric) and bool(self._geometric_stiffness)

    def _setup_hist_scratch(self):
        """Allocate the per-(element, GP) oriented-history scratch fields (idempotent).

        The tangent cache is C6 (6x6) on the PK2 path and A = dP/dF (81) on the PK1 path.
        """
        if self._tl_hist_Svoigt is not None:
            return
        ngp = self.Sim.element.nGP
        self._tl_hist_Svoigt = ti.Vector.field(6, self.float_ti, shape=(self.NELM, ngp))
        self._tl_hist_Spk2 = ti.Matrix.field(3, 3, self.float_ti, shape=(self.NELM, ngp))
        if self._hist_pk1_tangent():
            self._tl_hist_A = ti.Vector.field(81, self.float_ti, shape=(self.NELM, ngp))
        else:
            self._tl_hist_C6 = ti.Matrix.field(6, 6, self.float_ti, shape=(self.NELM, ngp))
        if self._oriented_hist_transactional:
            self._tl_hist_be_stage = ti.Vector.field(6, self.float_ti, shape=(self.NELM, ngp))
            self._tl_hist_ep_stage = ti.field(self.float_ti, shape=(self.NELM, ngp))
            self._tl_hist_status = ti.field(ti.i32, shape=(self.NELM, ngp))
            self._tl_hist_reason = ti.field(ti.i32, shape=(self.NELM, ngp))
            self._tl_hist_metrics = ti.Vector.field(8, self.float_ti, shape=(self.NELM, ngp))
            self._tl_hist_failures = ti.field(ti.i32, shape=())

    @ti.kernel
    def _oriented_hist_store_kernel(self):
        """Evaluate the oriented history response per (element, GP), commit be_t / ep_t and cache (S, C).

        Starts from the archived ``be_t0`` / ``ep_t0``, so repeating it within a Newton step is
        idempotent. see lesson L004
        """
        ti.loop_config(block_dim=256)
        for element, GPi in ti.ndrange(self.NELM, self.Sim.element.nGP):
            Nodes_xyz = self.Sim.get_el_pos(element)
            dU = self.Sim.getU(element)
            dU0 = self.Sim.getU0(element)
            _Jd, _dN, F, _dF = self.Sim.element.get_DefGrad(GPi, Nodes_xyz, dU)
            _Jt, _dNt, F_t, _dFt = self.Sim.element.get_DefGrad(GPi, Nodes_xyz, dU0)
            if ti.static(not self._tl_tangent_symmetric and self._geometric_stiffness):
                S_voigt, S_pk2, A = self._oriented_pk1_hist(element, GPi, F, F_t)
                self._tl_hist_Svoigt[element, GPi] = S_voigt
                self._tl_hist_Spk2[element, GPi] = S_pk2
                self._tl_hist_A[element, GPi] = A
            else:
                S_voigt, S_pk2, C6 = self._oriented_pk2_hist(element, GPi, F, F_t, True)
                self._tl_hist_Svoigt[element, GPi] = S_voigt
                self._tl_hist_Spk2[element, GPi] = S_pk2
                self._tl_hist_C6[element, GPi] = C6

    @ti.func
    def _oriented_hist_stage(self, element, GPi, F, F_t, want_tangent: ti.template()):
        """Evaluate one GP through the oriented history route and stage the result; no committed field is written.

        Stress goes to the assembly cache (and the tangent only if ``want_tangent``: C6, or A on
        the PK1 path), history to the staging fields, and the verdict (solver flag and
        certificate) to the status fields. ``want_tangent`` is compile-time, so the residual
        kernel contains no tangent code. Orientation is applied once, here.
        """
        R = self.Sim.R_palette[self.Sim.orient_id[element]]
        F_mat = R.transpose() @ F @ R
        F_t_mat = R.transpose() @ F_t @ R
        be0_mat = self.Sim.element.from_voigt(self.Sim.be_t0[element, GPi])
        ep_t0 = self.Sim.ep_t0[element, GPi]

        # Bound before the static branch: Taichi needs every name read after an `if` bound before it.
        S_mat = ti.Matrix.zero(self.float_ti, 3, 3)
        be_new_mat = ti.Matrix.zero(self.float_ti, 3, 3)
        ep_new = ti.cast(0.0, self.float_ti)
        converged = ti.cast(0, ti.i32)
        if ti.static(want_tangent and not self._tl_tangent_symmetric and self._geometric_stiffness):
            # PK1 path: one return map gives the verdict, S = F^-1 P, the history and dP/dF
            # (``eval_pk1_diagnostics``); the tangent is rotated as a 4-tensor, never via a 6x6.
            S_mat, A_mat, be_new_mat, ep_new, converged, _plastic = (
                self.Sim.Constit.eval_pk1_diagnostics(F_mat, F_t_mat, be0_mat, ep_t0)
            )
            self._tl_hist_A[element, GPi] = R4_rotate(A_mat, R)
        elif ti.static(want_tangent):
            C6_mat = ti.Matrix.zero(self.float_ti, 6, 6)
            S_mat, C6_mat, be_new_mat, ep_new, converged, _plastic = (
                self.Sim.Constit.eval_pk2_diagnostics(F_mat, F_t_mat, be0_mat, ep_t0)
            )
            C_r4 = R4_rotate(voigt6_to_r4(C6_mat), R)
            self._tl_hist_C6[element, GPi] = r4_to_voigt6(C_r4)
        else:
            S_mat, be_new_mat, ep_new, converged, _plastic = (
                self.Sim.Constit.eval_pk2_stress_diagnostics(F_mat, F_t_mat, be0_mat, ep_t0)
            )

        S = R @ S_mat @ R.transpose()
        self._tl_hist_Svoigt[element, GPi] = self.Sim.element.to_voigt(S)
        self._tl_hist_Spk2[element, GPi] = S
        # History is staged un-rotated, in the material frame.
        self._tl_hist_be_stage[element, GPi] = self.Sim.element.to_voigt(be_new_mat)
        self._tl_hist_ep_stage[element, GPi] = ep_new

        # Algebraic certificate on top of the solver's flag (it never iterates). It runs in the
        # material frame on the law's own inputs and outputs: the law carries no rotation, so
        # passing global-frame quantities would rotate a second time.
        accepted, _pl_c, reason, metrics = self.Sim.Constit.certify_pk2_stress_diagnostics(
            F_mat, F_t_mat, be0_mat, ep_t0, S_mat, be_new_mat, ep_new
        )
        status = ti.cast(0, ti.i32)
        if (converged == 1) and (accepted == 1):
            status = ti.cast(1, ti.i32)
        self._tl_hist_status[element, GPi] = status
        self._tl_hist_reason[element, GPi] = reason
        self._tl_hist_metrics[element, GPi] = metrics
        if status == 0:
            ti.atomic_add(self._tl_hist_failures[None], 1)

    @ti.kernel
    def _oriented_hist_stage_stress_kernel(self):
        """Tangent-free staging pass (residual / explicit route): no R4, no tangent, no Ktangent access."""
        ti.loop_config(block_dim=256)
        for element, GPi in ti.ndrange(self.NELM, self.Sim.element.nGP):
            Nodes_xyz = self.Sim.get_el_pos(element)
            dU = self.Sim.getU(element)
            dU0 = self.Sim.getU0(element)
            _Jd, _dN, F, _dF = self.Sim.element.get_DefGrad(GPi, Nodes_xyz, dU)
            _Jt, _dNt, F_t, _dFt = self.Sim.element.get_DefGrad(GPi, Nodes_xyz, dU0)
            self._oriented_hist_stage(element, GPi, F, F_t, False)

    @ti.kernel
    def _oriented_hist_stage_tangent_kernel(self):
        """Full-tangent staging pass for the stiffness route (same state policy as the stress pass)."""
        ti.loop_config(block_dim=256)
        for element, GPi in ti.ndrange(self.NELM, self.Sim.element.nGP):
            Nodes_xyz = self.Sim.get_el_pos(element)
            dU = self.Sim.getU(element)
            dU0 = self.Sim.getU0(element)
            _Jd, _dN, F, _dF = self.Sim.element.get_DefGrad(GPi, Nodes_xyz, dU)
            _Jt, _dNt, F_t, _dFt = self.Sim.element.get_DefGrad(GPi, Nodes_xyz, dU0)
            self._oriented_hist_stage(element, GPi, F, F_t, True)

    @ti.kernel
    def _oriented_hist_commit_kernel(self):
        """Commit the staged history; the transaction's only write to be_t / ep_t."""
        ti.loop_config(block_dim=256)
        for element, GPi in ti.ndrange(self.NELM, self.Sim.element.nGP):
            self.Sim.be_t[element, GPi] = self._tl_hist_be_stage[element, GPi]
            self.Sim.ep_t[element, GPi] = self._tl_hist_ep_stage[element, GPi]

    def _clear_hist_transaction_scratch(self):
        """Zero the transaction scratch fields (never a committed field)."""
        self._tl_hist_Svoigt.fill(0.0)
        self._tl_hist_Spk2.fill(0.0)
        if self._tl_hist_C6 is not None:
            self._tl_hist_C6.fill(0.0)
        if self._tl_hist_A is not None:
            self._tl_hist_A.fill(0.0)
        self._tl_hist_be_stage.fill(0.0)
        self._tl_hist_ep_stage.fill(0.0)
        self._tl_hist_status.fill(0)
        self._tl_hist_reason.fill(0)
        self._tl_hist_metrics.fill(0.0)
        self._tl_hist_failures[None] = 0

    def _run_oriented_hist_transaction(self, want_tangent: bool, caller: str):
        """Stage every GP, then commit all of them or none.

        On rejection, ``Sim.Force`` and the scratch are cleared, so the next increment restarts
        from the untouched archived history, and a ``RuntimeError`` names the failed
        (element, GP) pairs, the ticonstit CERT_* reason bits and the metrics (kernels cannot
        raise, so the verdict is read back on the host).
        """
        self._setup_hist_scratch()
        self._tl_hist_failures[None] = 0
        if want_tangent:
            self._oriented_hist_stage_tangent_kernel()
        else:
            self._oriented_hist_stage_stress_kernel()
        failures = int(self._tl_hist_failures[None])
        if failures:
            reasons = self._tl_hist_reason.to_numpy()
            metrics = self._tl_hist_metrics.to_numpy()
            status = self._tl_hist_status.to_numpy()
            failed = list(zip(*(status == 0).nonzero()))
            details = []
            for idx in failed[:_MAX_REPORTED_FAILED_GPS]:
                key = tuple(int(i) for i in idx)
                details.append(
                    {
                        "element_gp": key,
                        "reason_bits": int(reasons[key]),
                        "metrics": dict(zip(CERT_METRIC_NAMES, [float(v) for v in metrics[key]])),
                    }
                )
            self.last_hist_transaction_failure = {
                "caller": caller,
                "failed_gp_count": failures,
                "reason_bits": reasons.copy(),
                "status": status.copy(),
                "metrics": metrics.copy(),
                "details": details,
            }
            self.Sim.Force.fill(0.0)
            self._clear_hist_transaction_scratch()
            raise RuntimeError(
                f"MechanicalIntegrator.{caller}: the oriented finite-strain "
                f"history transaction REJECTED {failures} of "
                f"{self.NELM * int(self.Sim.element.nGP)} Gauss point(s); no "
                "stress, strain or history was committed and the internal force "
                "was cleared. Reason bits are the ticonstit CERT_* mask "
                "(1 non-finite, 2 structure, 4 history, 8 stress residual, "
                "16 yield residual, 32 flow history, 64 elastic mismatch). "
                f"First {len(details)} failure(s): {details}."
            )
        self.last_hist_transaction_failure = None
        self._oriented_hist_commit_kernel()

    def _hourglass_route_error(self):
        """Hourglass control needs the constant-stiffness route (small strain or SVK total Lagrangian)."""
        if self._formulation not in ("small_strain", "total_lagrangian"):
            return f"formulation '{self._formulation}' is not supported"
        if (
            self._gp_indexed_small_strain
            or self._oriented_eval_pk2
            or self._gp_indexed_eval_pk2
            or self._oriented_eval_pk1_hist
        ):
            return (
                "only the constant isotropic stiffness routes (small strain, SVK total "
                "Lagrangian) are supported, not the oriented / field / history routes"
            )
        return ""

    def _hourglass_factored_tangent_error(self):
        """The factored tangent covers the small-strain route, whose K_h does not depend on the state."""
        if self._formulation != "small_strain":
            return (
                f"formulation '{self._formulation}' is not supported; the total-Lagrangian "
                "stabilisation tangent depends on the element rotation and is assembled"
            )
        return ""

    def assemble_block_jacobi(self, D):
        """Scatter the nodal 3x3 diagonal blocks of the tangent into ``D`` (pre-zeroed by the caller).

        With the factored hourglass tangent, ``Sim.Ktangent`` lacks K_h and its blocks are added
        from the factors.
        """
        super().assemble_block_jacobi(D)
        if self._hg_factored_tangent:
            self._hg_add_block_diagonal(D)

    @ti.func
    def _hg_base_energy(self, element, U):
        """Mean-point stored energy: 1/2 V0 eps^T M C eps (small strain) or 1/2 V0 E^T M C E (SVK)."""
        C_el = self.Sim.Constit.StressModel.elastic.get_Lmat(self.Sim.Constit.is_eng)
        eps = ti.Vector.zero(self.float_ti, 6)
        if ti.static(self._formulation == "total_lagrangian"):
            eps = self.Sim.element.green_strain_from_F(self._hg_mean_F(element, U))
        else:
            B = self.Sim.element.get_B_from_grad(self._hg_gbar[element])
            eps = B @ self._hg_nodal_vector(U)
        work = self.Sim.Constit._voigt_metric() @ (C_el @ eps)
        return 0.5 * self._hg_vol[element] * eps.dot(work)

    def lumped_mass_matrix(self):
        """Assemble the HRZ-lumped nodal mass for explicit dynamics.

        The diagonal N_i^2 rho dV over the full-integration rule is rescaled per element to the
        element's total mass. The Jacobian is rebuilt from ``get_dN`` at each point because
        ``Jacobian_mat`` reads the reduced-rule table (out of range for HEX20, nGP=8 < 27).
        """
        self._lumped_mass_range(self._owned_count)

    @ti.kernel
    def _lumped_mass_range(self, stop: ti.i32):
        if ti.static(not self._grouped):
            self.Sim.Mass.fill(0.0)
        for index in range(stop):
            element = self._element_from_range(index)
            el_mass = self.Sim.element.Nvec(0.0)
            tot_mass = 0.0
            nodes_xyz = self.Sim.get_el_pos(element)
            # ti.static if/else rather than assign-then-overwrite: the StressModel attribute chain is
            # resolved at AST build, so an unconditional read breaks rho_by_mat blocks whose law has
            # no StressModel (log_strain_hill / log_strain_j2 / hgo / stvenant_kirchhoff).
            rho = 0.0
            if ti.static(self.has_rho_by_mat):
                rho = self.Sim.rho_by_mat[self.Sim.mat_id_ti[element]]
            else:
                rho = self._constant_law.StressModel.elastic.rho

            for GPi in range(self.nGP_full):
                xi = self.GPs_Full[GPi][0]
                eta = self.GPs_Full[GPi][1]
                zeta = self.GPs_Full[GPi][2]
                SF = self.Sim.element.SF(xi, eta, zeta)
                # Jacobian at (xi, eta, zeta), not the reduced-rule dN_qp table.
                dN_dxi = self.Sim.element.get_dN(xi, eta, zeta)
                J = nodes_xyz.transpose() @ dN_dxi
                gp_vol = self.GPs_Full[GPi][3] * ti.abs(J.determinant())
                tot_mass += gp_vol * rho
                for vert in range(self.nverts):
                    el_mass[vert] += SF[vert] * SF[vert] * gp_vol * rho

            alpha = 1.0
            if el_mass.sum() > 0.0:
                alpha = tot_mass / el_mass.sum()

            for vert in range(self.nverts):
                self.Sim.Mass[self.Sim.ICON[element, vert]] += el_mass[vert] * alpha

    @ti.func
    def _material_pk2(self, element, GPi, F_mat):
        """Material-frame PK2 response from the bound law or per-point stiffness field.

        See lesson L20261111-bf1n.
        """
        S_mat = ti.Matrix.zero(self.float_ti, 3, 3)
        C6_mat = ti.Matrix.zero(self.float_ti, 6, 6)
        if ti.static(self._gp_indexed_eval_pk2):
            S_mat, C6_mat = self.Sim.Constit.eval_pk2_gp(F_mat, element, GPi)
        else:
            S_mat, C6_mat = self._constant_law.eval_pk2(F_mat)
        return S_mat, C6_mat

    @ti.func
    def _oriented_pk2(self, element, GPi, F):
        """Oriented PK2 stress and tangent at one GP: rotate F in, call the material-frame law, rotate out.

        R = R_palette[orient_id[e]], F_mat = R^T F R, S = R S_mat R^T, and the tangent is rotated
        as a 4-tensor (``voigt6_to_r4`` -> ``R4_rotate`` -> ``r4_to_voigt6``), never as a 6x6.
        C6 is "Pattern-2" (is_eng=2, shear columns x2), which ``TLAssemblerMixin`` takes raw; its
        Voigt metric M is a separate factor, not a double count. Returns (S_voigt, S_pk2, C6) in
        the global frame.
        """
        R = self.Sim.R_palette[self.Sim.orient_id[element]]
        F_law = F
        # Driver and eigenstrain frame, read once (placeholders when no eigenstrain is bound).
        x = ti.Vector([0.0], self.float_ti)
        Q = ti.Matrix.identity(self.float_ti, 3)
        if ti.static(self._eig_on):
            x = self._eig_x(element, GPi)
            Q = self._eig_Q(element)
            F_law = self._eig.deformation_gradient(F, x, Q)
        F_mat = R.transpose() @ F_law @ R
        S_mat, C6_mat = self._material_pk2(element, GPi, F_mat)
        S = R @ S_mat @ R.transpose()
        # Tangent rotated as a 4-tensor, as in OrientedModel.eval_pk2.
        C_r4 = R4_rotate(voigt6_to_r4(C6_mat), R)
        C6 = r4_to_voigt6(C_r4)
        if ti.static(self._eig_on):
            S = self._eig.pk2_from_mechanical(S, x, Q)
            C6 = self._eig.pk2_tangent_from_mechanical(C6, x, Q)
        S_voigt = self.Sim.element.to_voigt(S)
        return S_voigt, S, C6

    @ti.func
    def _oriented_pk2_stress(self, element, GPi, F):
        """Stress-only ``_oriented_pk2`` for the force pass; returns (S_voigt, S_pk2)."""
        R = self.Sim.R_palette[self.Sim.orient_id[element]]
        F_law = F
        x = ti.Vector([0.0], self.float_ti)
        Q = ti.Matrix.identity(self.float_ti, 3)
        if ti.static(self._eig_on):
            x = self._eig_x(element, GPi)
            Q = self._eig_Q(element)
            F_law = self._eig.deformation_gradient(F, x, Q)
        F_mat = R.transpose() @ F_law @ R
        S_mat, _C6_mat = self._material_pk2(element, GPi, F_mat)
        S = R @ S_mat @ R.transpose()
        if ti.static(self._eig_on):
            S = self._eig.pk2_from_mechanical(S, x, Q)
        S_voigt = self.Sim.element.to_voigt(S)
        return S_voigt, S

    @ti.func
    def _checked_pk2(self, element, GPi, F, J, with_tangent: ti.template()):
        """Check the signed Jacobian before the law uses FᵀF. See lesson L20261111-89zv.

        With an eigenstrain the law sees ``F_mech`` (``det F* > 0``, so the sign check on ``J``
        still decides) and its response is pulled back to the reference configuration.
        """
        S = ti.Matrix.zero(self.float_ti, 3, 3)
        C6 = ti.Matrix.zero(self.float_ti, 6, 6)
        valid = finite_as(J, self.float_ti) and J > 0.0
        if valid:
            if ti.static(self._eig_on):
                x = self._eig_x(element, GPi)
                Q = self._eig_Q(element)
                S, C6 = self._constant_law.eval_pk2(self._eig.deformation_gradient(F, x, Q))
                S = self._eig.pk2_from_mechanical(S, x, Q)
                if ti.static(with_tangent):
                    C6 = self._eig.pk2_tangent_from_mechanical(C6, x, Q)
            else:
                S, C6 = self._constant_law.eval_pk2(F)
            for i, j in ti.ndrange(3, 3):
                valid = valid and finite_as(S[i, j], self.float_ti)
            if ti.static(with_tangent):
                for i, j in ti.ndrange(6, 6):
                    valid = valid and finite_as(C6[i, j], self.float_ti)
        return S, C6, valid

    @ti.func
    def _oriented_pk2_hist(self, element, GPi, F, F_t, write_back: ti.template()):
        """Oriented PK2 and tangent for a history-dependent law (LogStrainHill / LogStrainJ2).

        Same rotate-in/out as ``_oriented_pk2``, with F_t also rotated in. Both the residual and
        the tangent start from the archived ``be_t0`` / ``ep_t0``, never the live history (see
        lesson L005); only ``write_back=True`` commits ``be_t`` / ``ep_t``.
        History stays un-rotated in the material frame (exact under TL).
        """
        R = self.Sim.R_palette[self.Sim.orient_id[element]]
        F_mat = R.transpose() @ F @ R
        F_t_mat = R.transpose() @ F_t @ R
        # Archived (step-start) history, material frame.
        be0_mat = self.Sim.element.from_voigt(self.Sim.be_t0[element, GPi])
        ep_t0 = self.Sim.ep_t0[element, GPi]
        S_mat, C6_mat, be_new_mat, ep_new = self.Sim.Constit.eval_pk2(
            F_mat, F_t_mat, be0_mat, ep_t0
        )
        # Stress rotated out; tangent rotated as a 4-tensor.
        S = R @ S_mat @ R.transpose()
        C_r4 = R4_rotate(voigt6_to_r4(C6_mat), R)
        C6 = r4_to_voigt6(C_r4)
        # Commit history on the force pass only (compile-time gated).
        if ti.static(write_back):
            self.Sim.be_t[element, GPi] = self.Sim.element.to_voigt(be_new_mat)
            self.Sim.ep_t[element, GPi] = ep_new
        S_voigt = self.Sim.element.to_voigt(S)
        return S_voigt, S, C6

    @ti.func
    def _oriented_pk1_hist(self, element, GPi, F, F_t):
        """PK1-path twin of ``_oriented_pk2_hist`` for laws without a transaction; commits be_t / ep_t.

        Returns global-frame (S_voigt, S, A) with S = R (F_mat^-1 P_mat) R^T and A = dP/dF rotated
        as a 4-tensor, A_ijkl = R_im R_jn R_ko R_lp A_mat,mnop (``R4_rotate``).
        """
        R = self.Sim.R_palette[self.Sim.orient_id[element]]
        F_mat = R.transpose() @ F @ R
        F_t_mat = R.transpose() @ F_t @ R
        be0_mat = self.Sim.element.from_voigt(self.Sim.be_t0[element, GPi])
        ep_t0 = self.Sim.ep_t0[element, GPi]
        P_mat, A_mat, be_new_mat, ep_new = self.Sim.Constit.eval_pk1(F_mat, F_t_mat, be0_mat, ep_t0)
        S = R @ (F_mat.inverse() @ P_mat) @ R.transpose()
        A = R4_rotate(A_mat, R)
        self.Sim.be_t[element, GPi] = self.Sim.element.to_voigt(be_new_mat)
        self.Sim.ep_t[element, GPi] = ep_new
        S_voigt = self.Sim.element.to_voigt(S)
        return S_voigt, S, A

    def Calc_Element_Stiffness(self):
        """Assemble element tangents and the raw global diagonal ``Sim.GlobalDiag`` (zeroed per assembly).

        ``Sim.debug.assemble_full_K`` fills both triangles instead of mirroring, for symmetry
        diagnostics. On the oriented history route the per-GP response is refreshed first.
        """
        if not self._grouped:
            self.Sim.GlobalDiag.fill(0.0)
        # Refresh the cached history response (idempotent: same archived state), so the tangent
        # kernel only reads it.
        if self._oriented_eval_pk1_hist:
            if self._oriented_hist_transactional:
                self._run_oriented_hist_transaction(True, "Calc_Element_Stiffness")
            else:
                self._setup_hist_scratch()
                self._oriented_hist_store_kernel()
        # mirror is a template argument: each value compiles to its own kernel.
        if self.Sim.debug.assemble_full_K:
            self._calc_element_stiffness_kernel(False)
        else:
            self._calc_element_stiffness_kernel(True)

    def _calc_element_stiffness_kernel(self, mirror):
        self._calc_element_stiffness_range(self._owned_count, mirror)

    @ti.kernel
    def _calc_element_stiffness_range(self, stop: ti.i32, mirror: ti.template()):
        """Assemble owned tangents. With mirror disabled, compute both triangles."""
        ti.loop_config(block_dim=256)
        for index in range(stop):
            element = self._element_from_range(index)
            Nodes_xyz = self.Sim.get_el_pos(element)
            self.get_E_tangent(element, Nodes_xyz, mirror)
            for v in range(self.nverts):
                node = self.Sim.ICON[element, v]
                for c in ti.static(range(self.dim)):
                    ti.atomic_add(
                        self.Sim.GlobalDiag[node][c],
                        self.Sim.Ktangent[element, v * self.dim + c, v * self.dim + c],
                    )
            # Factored hourglass tangent: Ktangent holds no K_h, so its diagonal is added here.
            if ti.static(self._hg_factored_tangent):
                H = self._hg_H[element]
                for row in range(24):
                    ti.atomic_add(
                        self.Sim.GlobalDiag[self.Sim.ICON[element, row // 3]][row % 3],
                        self._hg_stiffness_entry(element, H, row, row),
                    )

    def Calc_Inner_Force(self):
        """Assemble the internal force; also writes Sim.Stress (Cauchy) and Sim.Strain.

        On the oriented history route the GP update runs first in a flat kernel. With a
        transactional law it is tangent-free and a single rejected GP raises before any force
        is assembled, leaving history, stress and strain untouched.
        """
        if self._oriented_eval_pk1_hist:
            if self._oriented_hist_transactional:
                self._run_oriented_hist_transaction(False, "Calc_Inner_Force")
            else:
                self._setup_hist_scratch()
                self._oriented_hist_store_kernel()
        self._calc_inner_force_kernel()

    def _calc_inner_force_kernel(self):
        self._calc_inner_force_range(self._owned_count)

    @ti.kernel
    def _calc_inner_force_range(self, stop: ti.i32):
        """Accumulate force over the range and write the owned stress and strain rows."""
        ti.loop_config(block_dim=256)
        for index in range(stop):
            element = self._element_from_range(index)
            Nodes_xyz = self.Sim.get_el_pos(element)
            dU = self.Sim.getU(element)
            Forc_mat = self.Sim.element.NvecU(0.0)

            # Constant C_el, compiled out on the oriented / field routes (those laws have no
            # StressModel). The zero sentinel keeps C_el bound for Taichi 1.7.4, which resolves
            # names across all ti.static branches.
            C_el = ti.Matrix.zero(self.float_ti, 6, 6)
            if ti.static(
                not self._oriented_eval_pk2
                and not self._oriented_eval_pk1_hist
                and not self._gp_indexed_small_strain
            ):
                C_el = self._constant_law.StressModel.elastic.get_Lmat(self._constant_law.is_eng)

            for GPi in ti.ndrange(self.Sim.element.nGP):
                if ti.static(self._formulation == "total_lagrangian"):
                    if ti.static(self._oriented_eval_pk1_hist):
                        # Oriented history route: read the cached (S_voigt, S_pk2).
                        E, F, _Jdet = self.Sim.element.get_E(GPi, Nodes_xyz, dU)
                        B = self.Sim.element.get_B(GPi, Nodes_xyz)
                        BNL = self.Sim.element.get_BNL(GPi, Nodes_xyz, dU)
                        S_voigt = self._tl_hist_Svoigt[element, GPi]
                        S_pk2 = self._tl_hist_Spk2[element, GPi]
                        vol0 = self.Sim.Vol0[element, GPi] * self.Sim.element.GPs[GPi][3]
                        Forc_mat += self._tl_internal_force(S_voigt, B, BNL, vol0)

                        # Outputs: Cauchy stress in Sim.Stress, Green-Lagrange strain in Sim.Strain.
                        Jf = F.determinant()
                        sigma = (1.0 / Jf) * (F @ S_pk2 @ F.transpose())
                        self.Sim.Stress[element, GPi] = self.Sim.element.to_voigt(sigma)
                        self.Sim.Strain[element, GPi] = E
                    elif ti.static(self._oriented_eval_pk2):
                        E, F, _Jdet = self.Sim.element.get_E(GPi, Nodes_xyz, dU)
                        B = self.Sim.element.get_B(GPi, Nodes_xyz)
                        BNL = self.Sim.element.get_BNL(GPi, Nodes_xyz, dU)
                        Jf = F.determinant()
                        valid = True
                        S_pk2 = ti.Matrix.zero(self.float_ti, 3, 3)
                        if ti.static(self._checked_stateless_tl):
                            S_pk2, _C6, valid = self._checked_pk2(element, GPi, F, Jf, False)
                        else:
                            _S_voigt, S_pk2 = self._oriented_pk2_stress(element, GPi, F)
                        if valid:
                            sigma = (1.0 / Jf) * (F @ S_pk2 @ F.transpose())
                            if ti.static(self._checked_stateless_tl):
                                for i, j in ti.ndrange(3, 3):
                                    valid = valid and finite_as(sigma[i, j], self.float_ti)
                                for i in range(6):
                                    valid = valid and finite_as(E[i], self.float_ti)
                            if valid:
                                vol0 = self.Sim.Vol0[element, GPi] * self.Sim.element.GPs[GPi][3]
                                S_voigt = self.Sim.element.to_voigt(S_pk2)
                                Forc_mat += self._tl_internal_force(S_voigt, B, BNL, vol0)
                                self.Sim.Stress[element, GPi] = self.Sim.element.to_voigt(sigma)
                                self.Sim.Strain[element, GPi] = E
                        if ti.static(self._checked_stateless_tl):
                            if not valid:
                                ti.atomic_max(self._tl_kinematic_status[None], 1)
                    elif ti.static(self._hourglass_control):
                        # Stabilised one-point HEX8, SVK at the mean deformation gradient over V0.
                        gbar = self._hg_gbar[element]
                        F = self._hg_mean_F(element, dU)
                        E = self.Sim.element.green_strain_from_F(F)
                        B = self.Sim.element.get_B_from_grad(gbar)
                        BNL = self.Sim.element.get_BNL_from_grad(gbar, dU)
                        S = C_el @ E
                        Forc_mat += self._tl_internal_force(S, B, BNL, self._hg_vol[element])

                        Jf = F.determinant()
                        sigma = (1.0 / Jf) * (F @ self.Sim.element.from_voigt(S) @ F.transpose())
                        self.Sim.Stress[element, GPi] = self.Sim.element.to_voigt(sigma)
                        self.Sim.Strain[element, GPi] = E
                    else:
                        # St. Venant-Kirchhoff: S = C_el : E, with raw S / C handed to the mixin (it applies the
                        # Voigt metric; pre-multiplying would weight the shear 4x).
                        E, F, _Jdet = self.Sim.element.get_E(GPi, Nodes_xyz, dU)
                        B = self.Sim.element.get_B(GPi, Nodes_xyz)
                        BNL = self.Sim.element.get_BNL(GPi, Nodes_xyz, dU)
                        S = C_el @ E
                        if ti.static(self._eig_on):
                            S = self._eig_svk_pk2(element, GPi, F, C_el)
                        # The mixin does not apply the quadrature weight (unlike Domain_B_Tensor_voigt).
                        vol0 = self.Sim.Vol0[element, GPi] * self.Sim.element.GPs[GPi][3]
                        if ti.static(self._tl_jacobian_guard):
                            Jf = F.determinant()
                            sigma = (1.0 / Jf) * (
                                F @ self.Sim.element.from_voigt(S) @ F.transpose()
                            )
                            valid = finite_as(Jf, self.float_ti) and Jf > 0.0
                            for i, j in ti.ndrange(3, 3):
                                valid = valid and finite_as(sigma[i, j], self.float_ti)
                            for i in range(6):
                                valid = valid and finite_as(E[i], self.float_ti)
                            if valid:
                                Forc_mat += self._tl_internal_force(S, B, BNL, vol0)
                                self.Sim.Stress[element, GPi] = self.Sim.element.to_voigt(sigma)
                                self.Sim.Strain[element, GPi] = E
                            else:
                                ti.atomic_max(self._tl_kinematic_status[None], 1)
                        else:
                            Forc_mat += self._tl_internal_force(S, B, BNL, vol0)

                            Jf = F.determinant()
                            sigma = (1.0 / Jf) * (
                                F @ self.Sim.element.from_voigt(S) @ F.transpose()
                            )
                            self.Sim.Stress[element, GPi] = self.Sim.element.to_voigt(sigma)
                            self.Sim.Strain[element, GPi] = E
                elif ti.static(self._hourglass_control):
                    # Stabilised one-point HEX8: mean-gradient strain over the reference volume V0.
                    B = self.Sim.element.get_B_from_grad(self._hg_gbar[element])
                    total_strain = B @ self._hg_nodal_vector(dU)
                    stress_new = C_el @ total_strain
                    self.Sim.Strain[element, GPi] = total_strain
                    self.Sim.Stress[element, GPi] = stress_new
                    Forc_mat += self.Sim.element.Volume_B_Tensor_voigt(
                        B, stress_new, self._hg_vol[element]
                    )
                else:
                    # sigma = C_el : eps_total, recomputed each step; adding to Stress0 grew the stress like
                    # N * C_el * eps over N explicit substeps.
                    B, total_strain = self.Sim.element.get_small_strain(GPi, Nodes_xyz, dU)

                    # Per-(element, GP) stiffness field, else the constant C_el.
                    C_gp = C_el
                    if ti.static(self._gp_indexed_small_strain):
                        C_gp = self.Sim.Constit.get_Lmat_gp(element, GPi)
                    mech_strain = total_strain
                    if ti.static(self._eig_on):
                        mech_strain = self._eig.small_strain(
                            total_strain, self._eig_x(element, GPi), self._eig_Q(element)
                        )
                    stress_new = C_gp @ mech_strain

                    self.Sim.Strain[element, GPi] = total_strain
                    self.Sim.Stress[element, GPi] = stress_new

                    vol0 = self.Sim.Vol0[element, GPi]
                    Forc_mat += self.Sim.element.Domain_B_Tensor_voigt(GPi, B, stress_new, vol0)

            # Stabilisation force, once per element (objective form under TL).
            if ti.static(self._hourglass_control):
                if ti.static(self._formulation == "total_lagrangian"):
                    Forc_mat += self._hg_tl_force(element, dU)
                else:
                    Forc_mat += self._hg_stabilisation_force(element, dU)

            for i in range(self.nverts):
                node = self.Sim.ICON[element, i]
                for c in ti.static(range(self.dim)):
                    ti.atomic_add(self.Sim.Force[node][c], Forc_mat[i * self.dim + c])
                    if ti.static(self._track_abs_force):
                        ti.atomic_add(self._abs_force[node][c], ti.abs(Forc_mat[i * self.dim + c]))

    def Mat_Vec_Ku(self, x, Ax):
        """Apply the owned element stiffnesses to the nodal vector.

        With the factored hourglass tangent the stabilisation product is added from the factors.
        """
        self._matvec_range(self._owned_count, x, Ax)
        if self._hg_factored_tangent:
            self._hg_factored_matvec_range(self._owned_count, x, Ax)

    @ti.kernel
    def _matvec_range(self, stop: ti.i32, x: ti.template(), Ax: ti.template()):
        if ti.static(not self._grouped):
            Ax.fill(0.0)
        ti.loop_config(block_dim=256)
        for index, vi in ti.ndrange(stop, self.nverts * self.dim):
            element = self._element_from_range(index)
            node_i = self.Sim.ICON[element, vi // self.dim]
            comp_i = vi % self.dim
            temp_res = 0.0
            for vj in range(self.nverts * self.dim):
                node_j = self.Sim.ICON[element, vj // self.dim]
                comp_j = vj % self.dim
                temp_res += self.Sim.Ktangent[element, vi, vj] * x[node_j][comp_j]

            ti.atomic_add(Ax[node_i][comp_i], temp_res)

    @ti.kernel
    def _hg_factored_matvec_range(self, stop: ti.i32, x: ti.template(), Ax: ti.template()):
        """Add K_h x of the owned elements to ``Ax`` as H (A (H^T x_e)); ``Ax`` is not zeroed."""
        ti.loop_config(block_dim=256)
        for index in range(stop):
            element = self._element_from_range(index)
            x_e = ti.Matrix.zero(self.float_ti, 8, 3)
            for a in ti.static(range(8)):
                node = self.Sim.ICON[element, a]
                for c in ti.static(range(3)):
                    x_e[a, c] = x[node][c]
            f = self._hg_stabilisation_force(element, x_e)
            for a in ti.static(range(8)):
                node = self.Sim.ICON[element, a]
                for c in ti.static(range(3)):
                    ti.atomic_add(Ax[node][c], f[3 * a + c])

    # Precon_Ku comes from the mixin.

    @ti.func
    def get_E_tangent(self, element, Nodes_xyz, mirror: ti.template() = False):
        """Element tangent: K_e = sum_gp B^T (M C) B dV (small strain) or the TL route's consistent tangent.

        ``mirror=True`` fills one triangle and mirrors it; ``mirror=False`` fills both and must
        agree to f64 precision under a symmetric tangent.
        """
        # Constant C_el, compiled out on the oriented / field routes; the zero sentinel keeps it
        # bound for Taichi 1.7.4.
        C_el = ti.Matrix.zero(self.float_ti, 6, 6)
        if ti.static(
            not self._oriented_eval_pk2
            and not self._oriented_eval_pk1_hist
            and not self._gp_indexed_small_strain
        ):
            C_el = self._constant_law.StressModel.elastic.get_Lmat(self._constant_law.is_eng)

        if ti.static(
            self._formulation == "total_lagrangian"
            and self._oriented_eval_pk1_hist
            and not self._tl_tangent_symmetric
            and self._geometric_stiffness
        ):
            # Oriented history route, PK1 path: grad(N)^T A grad(N) vol0 from the cached dP/dF
            # (archived state). A holds the initial-stress part, so there is no separate K_geo.
            for _zi, _zj in ti.ndrange(self.nverts * self.dim, self.nverts * self.dim):
                self.Sim.Ktangent[element, _zi, _zj] = 0.0
            for GPi in ti.ndrange(self.Sim.element.nGP):
                vol0 = self.Sim.Vol0[element, GPi] * self.Sim.element.GPs[GPi][3]
                _J, dN_dX = self.Sim.element.Jacobian_mat(GPi, Nodes_xyz)
                self._tl_accumulate_pk1(element, self._tl_hist_A[element, GPi], dN_dX, vol0)
        elif ti.static(self._formulation == "total_lagrangian" and self._oriented_eval_pk1_hist):
            # Oriented history route, PK2 path: accumulate the cached tangent and PK2 (computed
            # from the archived state, so the history is not stepped twice).
            for _zi, _zj in ti.ndrange(self.nverts * self.dim, self.nverts * self.dim):
                self.Sim.Ktangent[element, _zi, _zj] = 0.0
            dU = self.Sim.getU(element)
            for GPi in ti.ndrange(self.Sim.element.nGP):
                vol0 = self.Sim.Vol0[element, GPi] * self.Sim.element.GPs[GPi][3]
                B = self.Sim.element.get_B(GPi, Nodes_xyz)
                BNL = self.Sim.element.get_BNL(GPi, Nodes_xyz, dU)
                C6 = self._tl_hist_C6[element, GPi]
                self._tl_accumulate_material(element, C6, B, BNL, vol0)
                if ti.static(self._geometric_stiffness):
                    # Off-toggle path skips the PK2 read and get_G (#338).
                    S_pk2 = self._tl_hist_Spk2[element, GPi]
                    G = self.Sim.element.get_G(GPi, Nodes_xyz)
                    self._tl_accumulate_geometric(element, S_pk2, G, vol0)
        elif ti.static(self._formulation == "total_lagrangian" and self._oriented_eval_pk2):
            # Oriented stateless route; accumulated straight into Ktangent to keep the compile bounded.
            for _zi, _zj in ti.ndrange(self.nverts * self.dim, self.nverts * self.dim):
                self.Sim.Ktangent[element, _zi, _zj] = 0.0
            dU = self.Sim.getU(element)
            for GPi in ti.ndrange(self.Sim.element.nGP):
                vol0 = self.Sim.Vol0[element, GPi] * self.Sim.element.GPs[GPi][3]
                _Jd, _dN, F, _dF = self.Sim.element.get_DefGrad(GPi, Nodes_xyz, dU)
                B = self.Sim.element.get_B(GPi, Nodes_xyz)
                BNL = self.Sim.element.get_BNL(GPi, Nodes_xyz, dU)
                S_pk2 = ti.Matrix.zero(self.float_ti, 3, 3)
                C6 = ti.Matrix.zero(self.float_ti, 6, 6)
                valid = True
                if ti.static(self._checked_stateless_tl):
                    S_pk2, C6, valid = self._checked_pk2(element, GPi, F, F.determinant(), True)
                else:
                    _S_voigt, S_pk2, C6 = self._oriented_pk2(element, GPi, F)
                if valid:
                    self._tl_accumulate_material(element, C6, B, BNL, vol0)
                    if ti.static(self._geometric_stiffness):
                        G = self.Sim.element.get_G(GPi, Nodes_xyz)
                        self._tl_accumulate_geometric(element, S_pk2, G, vol0)
                if ti.static(self._checked_stateless_tl):
                    if not valid:
                        ti.atomic_max(self._tl_kinematic_status[None], 1)
        elif ti.static(self._formulation == "total_lagrangian"):
            # SVK tangent, accumulated straight into Ktangent: a local (ndof, ndof) matrix or a chained
            # matmul hangs the Taichi 1.7.4 compile at HEX8/HEX20.
            for _zi, _zj in ti.ndrange(self.nverts * self.dim, self.nverts * self.dim):
                self.Sim.Ktangent[element, _zi, _zj] = 0.0
            dU = self.Sim.getU(element)
            if ti.static(self._hourglass_control):
                # Stabilised one-point HEX8: SVK at Fbar over V0, then the objective
                # stabilisation tangent once per element.
                gbar = self._hg_gbar[element]
                B = self.Sim.element.get_B_from_grad(gbar)
                BNL = self.Sim.element.get_BNL_from_grad(gbar, dU)
                self._tl_accumulate_material(element, C_el, B, BNL, self._hg_vol[element])
                if ti.static(self._geometric_stiffness):
                    E = self.Sim.element.green_strain_from_F(self._hg_mean_F(element, dU))
                    S_pk2 = self.Sim.element.from_voigt(C_el @ E)
                    G = self.Sim.element.get_G_from_grad(gbar)
                    self._tl_accumulate_geometric(element, S_pk2, G, self._hg_vol[element])
                self._hg_tl_add_tangent(element, dU)
            else:
                for GPi in ti.ndrange(self.Sim.element.nGP):
                    vol0 = self.Sim.Vol0[element, GPi] * self.Sim.element.GPs[GPi][3]
                    B = self.Sim.element.get_B(GPi, Nodes_xyz)
                    BNL = self.Sim.element.get_BNL(GPi, Nodes_xyz, dU)
                    self._tl_accumulate_material(
                        element, self._eig_svk_tangent(element, GPi, C_el), B, BNL, vol0
                    )
                    if ti.static(self._geometric_stiffness):
                        # Off-toggle path skips get_E, the PK2 conversion and get_G (#338).
                        E, F_gp, _J = self.Sim.element.get_E(GPi, Nodes_xyz, dU)
                        S = C_el @ E
                        if ti.static(self._eig_on):
                            S = self._eig_svk_pk2(element, GPi, F_gp, C_el)
                        S_pk2 = self.Sim.element.from_voigt(S)
                        G = self.Sim.element.get_G(GPi, Nodes_xyz)
                        self._tl_accumulate_geometric(element, S_pk2, G, vol0)
        else:
            K_local = ti.Matrix.zero(self.float_ti, self.nverts * self.dim, self.nverts * self.dim)
            # Fold the Voigt metric into C_el so the tangent is work-conjugate under tensorial-Voigt B.
            GC_el = self._constant_law._voigt_metric() @ C_el

            for GPi in ti.ndrange(self.Sim.element.nGP):
                Vwgt = self.Sim.Vol0[element, GPi] * self.Sim.element.GPs[GPi][3]
                B = self.Sim.element.Btype(0.0)
                if ti.static(self._hourglass_control):
                    # Mean-gradient operator over the reference volume V0 (one point).
                    Vwgt = self._hg_vol[element]
                    B = self.Sim.element.get_B_from_grad(self._hg_gbar[element])
                else:
                    B = self.Sim.element.get_B(GPi, Nodes_xyz)
                GC_gp = GC_el
                if ti.static(self._gp_indexed_small_strain):
                    GC_gp = self.Sim.Constit._voigt_metric() @ self.Sim.Constit.get_Lmat_gp(
                        element, GPi
                    )

                BTC = ti.Matrix.zero(self.float_ti, self.nverts * self.dim, 6)
                for i in range(self.nverts * self.dim):
                    for k in ti.static(range(6)):
                        for l in ti.static(range(6)):
                            BTC[i, l] += B[k, i] * GC_gp[k, l]

                if ti.static(mirror):
                    for i in range(self.nverts * self.dim):
                        for j in range(i):
                            temp_sum = 0.0
                            for l in ti.static(range(6)):
                                temp_sum += BTC[i, l] * B[l, j]

                            val = temp_sum * Vwgt
                            K_local[i, j] += val
                            K_local[j, i] += val

                        diag_sum = 0.0
                        for l in ti.static(range(6)):
                            diag_sum += BTC[i, l] * B[l, i]
                        K_local[i, i] += diag_sum * Vwgt
                else:
                    for i in range(self.nverts * self.dim):
                        for j in range(self.nverts * self.dim):
                            temp_sum = 0.0
                            for l in ti.static(range(6)):
                                temp_sum += BTC[i, l] * B[l, j]
                            K_local[i, j] += temp_sum * Vwgt

            # Stabilisation stiffness, once per element, formed in registers from the factors:
            # K_h[3a + i, 3b + j] = sum_{k, l} H[a, k] A[3k + i, 3l + j] H[b, l]. Left out with
            # the factored tangent, which applies it from the factors.
            if ti.static(self._hourglass_control and not self._hg_factored_tangent):
                H = self._hg_H[element]
                for _i in range(self.nverts * self.dim):
                    for _j in range(self.nverts * self.dim):
                        K_local[_i, _j] += self._hg_stiffness_entry(element, H, _i, _j)

            for _i in range(self.nverts * self.dim):
                for _j in range(self.nverts * self.dim):
                    self.Sim.Ktangent[element, _i, _j] = K_local[_i, _j]
