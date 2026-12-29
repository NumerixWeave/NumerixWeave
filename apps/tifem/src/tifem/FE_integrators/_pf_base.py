"""Shared phase-field kernels (residual, energy change, stiffness, matvec, preconditioner, damage lump): ``PFIntegratorBase``.

Per-driver model: each instance assembles a single driver into its bound Phi / Force / KPF
fields; the coupled spall + shear case uses two integrator instances. The bindings and the
``_drive_*`` / ``_uses_history`` / ``_pf_coupling_combined`` flags are Python attributes
resolved at JIT, so they must be set before the first kernel call.

Erosion (``_erosion`` with the mechanics' latch bound to ``_f_eroded``): an eroded element
drops out of ``PF_R``, ``PF_K``, the damage lump and ``drive_at_gp``, so its nodes shared with
live elements see the natural condition grad(phi) . n = 0 of a free surface and no damage
diffuses from the eroded element into its neighbours.
"""

import numpy as np
import taichi as ti

from tifem.FE_integrators._block_jacobi_assembly import (
    assemble_nodal_diagonal_blocks_1d,
)
from tifem.FE_integrators._eigenstrain import EigenstrainKinematicsMixin
from tifem.FE_integrators._fbar_kinematics import FBarKinematicsMixin
from tisolvers.utils.reductions import finite, finite_as

# Room to the upper clamp below which a node counts as saturated for the forward-Euler reaction
# limit (``enable_reaction_max``). The sweep ``phi <- clamp(max(phi0 - dt R / M, phi0), 0, 1)``
# cannot oscillate: irreversibility keeps every node at or above its old value and the clamp at
# or below 1. What the reaction limit prevents is a node overshooting the stationary value d* of
# its residual, which irreversibility then keeps; that overshoot is at most the node's room
# 1 - phi. A Gauss point's reaction tangent reaches only the nodes of its element (the
# N_i N_j coupling), so when every one of them has room <= this value, the error that tangent
# can cause is at most this value in d, whatever the step. Room only shrinks during a step,
# so a decision taken where PF_R assembles still holds for the sweeps that follow. For the
# degradations in use (exponent m >= 2, omega'(1) = 0) a damage error of 1e-3 next to
# d = 1 changes the degraded stiffness by at most max(omega'') / 2 * 1e-6 of the undamaged
# one (2.5e-6 for the ASB degradation, omega'' <= 5), of the order of the residual kappa,
# while the reaction tangent there can be many orders of magnitude above the bulk value.
_REACTION_SATURATION_ROOM = 1.0e-3


@ti.kernel
def _nonfinite_count_kernel(field: ti.template()) -> ti.i32:
    """Number of nonfinite entries of ``field`` (exponent test, safe under fast math; lesson L392)."""
    count = 0
    for I in ti.grouped(field):
        if not finite(ti.cast(field[I], ti.f64)):
            count += 1
    return count


@ti.data_oriented
class PFIntegratorBase(FBarKinematicsMixin, EigenstrainKinematicsMixin):
    """Phase-field integration kernels; ``get_state`` returns stress for CZM, strain otherwise."""

    # If True, PF_R / PF_K use the instantaneous drive (psi_drive_instant) instead of
    # max(psi, H_old); irreversibility then comes only from the box constraint d >= d_old
    # of the constrained damage solver. Set by the operator factory before the first JIT.
    _pf_use_instant_drive = False

    def __init__(self, Sim, *, constitutive=None, element_ids=None, phase_support=None):
        self.Sim = Sim
        # Only attributes used in kernel loop bounds / matrix sizes; resolved at JIT.
        self.dim = Sim.dim
        self.float_ti = Sim.default_fp
        self.NELM = Sim.NELM
        self.nverts = Sim.nverts
        self._bound_constit = constitutive
        self._phase_support = phase_support
        self._compact_phase = phase_support is not None
        self._phase_conn = None if phase_support is None else phase_support.connectivity
        self._phase_nelem = (
            self.NELM if phase_support is None else len(phase_support.storage_original_element_ids)
        )
        self._owned = element_ids is not None
        self._owned_ids = None
        self._owned_count = self.NELM
        if self._owned:
            if constitutive is None or not len(element_ids):
                raise ValueError("An owned phase-field group needs a law and element IDs")
            self._owned_ids = ti.field(ti.i32, shape=len(element_ids))
            self._owned_ids.from_numpy(np.ascontiguousarray(element_ids, dtype=np.int32))
            self._owned_count = len(element_ids)
        # Full quadrature set for the damage lump, so reduced-integration elements (HEX8 nGP=1)
        # still lump well; falls back to the regular set for elements without one.
        element = getattr(Sim, "element", None)
        self.nGP_full = getattr(element, "nGP_full", getattr(element, "nGP", 0))
        self.GPs_Full = getattr(element, "GPs_Full", getattr(element, "GPs", None))
        # Serendipity HEX20 has int N_i dV < 0 at the corners, so the consistent reaction load
        # int (a0 + s0) N_i dV pushes corner nodes into damage at zero drive under the d >= 0 box
        # (AT1 / PF-CZM threshold a0 > 0). HEX20 therefore evaluates the reaction term at the
        # nodes with positive per-point HRZ weights (``_hrz_point_scale``), which is the exact
        # gradient of a lumped energy with a diagonal Hessian (see ``_pf_r_range``); other
        # elements stay consistent.
        self._lump_reaction = self.nverts == 20
        pf_type = getattr(self._constitutive, "PFtype", None)
        if pf_type == "CZM":
            self.get_state = self.Get_stress
        else:
            self.get_state = self.Get_strain

        # Per-instance field bindings and driver/history flags (Python values, resolved at JIT;
        # must be set before the first kernel JIT). History is absent (None) under damage_solver
        # without initial damage; the factory then sets _uses_history = False.
        self._f_phi = Sim.Phi
        # Trial increment of the Newton / box solves; None on the forward-Euler sweep, where it
        # is identically zero and PF_R / PF_K assemble at Phi (``_reads_dphi`` folds the read).
        self._f_dphi = getattr(Sim, "dPhi", None)
        self._f_hist = getattr(Sim, "History", None)
        # Committed copy of the history (``History0``; the live field itself on a route that
        # updates it in place). The coupled shear instance is rebound to ``History0_shear``.
        self._f_hist0 = getattr(Sim, "History0", None)
        self._f_force = Sim.Force_phi
        # K_phi element matrices; None where the route assembles none (forward-Euler sweep).
        self._f_kpf = getattr(Sim, "KPF", None)
        # Global nodal diagonal of K_phi for the tisolvers DiagonalPreconditioner; the factory
        # rebinds the shear instance to Sim.PF_GlobalDiag_shear. Built lazily.
        self._f_gdiag = getattr(Sim, "PF_GlobalDiag", None)
        self._tis_precond = None
        self._drive_spall = True
        self._drive_shear = True
        self._uses_history = self._f_hist is not None

        # Dual-damage cross-coupling (Zhang 2023 Eq. 11). When _pf_coupling_combined is True,
        # omega'(d) H is evaluated at d = 1-(1-d_t)(1-d_s) and scaled by (1 - d_other), with
        # _f_phi_other the other driver's nodal phase field; when False the branch folds away.
        self._pf_coupling_combined = False
        self._f_phi_other = None

        # Forward-Euler damage CFL: PF_R also reduces the largest local reaction tangent K2 of the
        # residual it assembled into this 1-slot field, on device. Off (folded away) unless
        # ``enable_reaction_max`` ran before the first PF_R JIT.
        self._track_reaction_max = False
        self._f_reaction_max = None
        self._reaction_trial_failure = None
        self._checked_reaction = False
        self._reaction_scale = 1.0

        # Element erosion: the mechanics' (NELM,) i8 latch, bound by the factory before the JIT.
        self._erosion = False
        self._f_eroded = None

        # Spall drive measure. Sim.Strain is the Green-Lagrange strain on the total-Lagrangian
        # route, and tr(E) = (tr C - 3)/2 > 0 under isochoric plastic flow even in compression, so
        # it would drive spall wherever the metal yields. On that route the spall drive takes the
        # logarithmic volumetric strain ln J instead, the measure the corotational pressure
        # follows.
        mechanics = getattr(
            getattr(getattr(Sim, "config", None), "physics", None), "mechanics", None
        )
        self._spall_log_volumetric = getattr(mechanics, "formulation", None) == "total_lagrangian"
        # The mechanics' volume seam (an object with the ``@ti.func tl_volume_ratio``, the
        # MechanicalVPFIntegrator), bound by the factory before the first JIT so the TL spall
        # drive reads the J the mechanics uses (mean gradient under hourglass control, J_bar
        # under F-bar). None: the drive's own det F at the GP, or J_bar under F-bar.
        self._volume_seam = None
        # Effective stress the plastic mechanics carries (Sim.Stress_eff); the plastic PF integrators
        # bind it before the first JIT. None (elastic PF route): the ASB drive undoes g instead.
        self._bind_effective_stress(None)
        self._bind_pf_drives(Sim)
        # Eigenstrain coupling of the mechanics this instance drives; when bound, the spall drive
        # removes it from the strain it reads (the degraded-elastic route shares one integrator
        # for the mechanics and the PF kernels, so the binding covers both).
        self._eig_init()

    @property
    def _constitutive(self):
        if self._bound_constit is not None:
            return self._bound_constit
        return self.Sim.Constit

    @ti.func
    def _element_from_range(self, index):
        element = index
        if ti.static(self._owned):
            element = self._owned_ids[index]
        return element

    @ti.func
    def _phase_element_row(self, element):
        row = element
        if ti.static(self._compact_phase):
            row = self._phase_support.original_to_storage[element]
        return row

    @ti.func
    def _phase_node(self, row, vertex):
        if ti.static(self._compact_phase):
            return self._phase_conn[row, vertex]
        else:
            return self.Sim.ICON[row, vertex]

    @ti.func
    def _gather_phase(self, element, row, field: ti.template()):
        if ti.static(not self._compact_phase):
            return self.Sim.map_scalar_node_to_elem(element, field)
        else:
            return ti.Vector([field[self._phase_conn[row, i]] for i in range(self.nverts)])

    def enable_reaction_max(self, *, shared=None, trial_failure=None, scale=1.0):
        """Make ``PF_R`` record ``max(0, max_gp K2)`` in ``_f_reaction_max[0]``; call before its first JIT.

        ``K2 = d(a0 + s0)/dphi`` at frozen ``H`` is the local reaction tangent of the residual
        ``PF_R`` assembles, summed over the families this driver assembles:
        ``K2 = Gc/(c_alpha ell) alpha''(d) + (1 - d_o)^2 (1 - kappa) omega''(d_c) H``, with
        ``d_c = 1 - (1 - d)(1 - d_o)`` and ``d_o`` the other driver's damage in combined coupling
        (``d_o = 0``, ``d_c = d`` otherwise). The maximum runs over the Gauss points of the last
        ``PF_R``; eroded elements and elements whose nodes are all saturated
        (``1 - phi <= _REACTION_SATURATION_ROOM``, held by the clamp and irreversibility; the
        constant's comment gives the argument) are skipped. Below saturation the maximum is the
        plain one over every live Gauss point. The caller zeroes the field between sweeps. Read
        by the forward-Euler damage step limit and its sub-sweep count
        (``ExplicitForwardEulerPFFStrategy``).
        """
        if shared is not None:
            self._f_reaction_max = shared
        elif self._f_reaction_max is None:
            self._f_reaction_max = ti.field(self.float_ti, shape=1)
        self._reaction_trial_failure = trial_failure
        self._checked_reaction = trial_failure is not None
        self._reaction_scale = scale
        self._track_reaction_max = True

    @property
    def _reads_dphi(self):
        """True when ``_f_dphi`` is bound (a Python bool for ``ti.static``)."""
        return self._f_dphi is not None

    @property
    def _reads_mechanics_volume(self):
        """True when ``_volume_seam`` is bound (a Python bool for ``ti.static``)."""
        return self._volume_seam is not None

    def _bind_effective_stress(self, field):
        """Bind the mechanics' effective-stress field (or ``None``) for the ASB drive; pre-JIT only."""
        self._f_stress_eff = field
        self._drive_reads_stress_eff = field is not None

    def _bind_pf_drives(self, Sim):
        """Resolve the per-driver drive terms (``PFDrive`` on the PF models) into JIT constants.

        A PF model without a ``drive`` (built outside ``Mat_Obj_builder``) keeps the legacy
        elastic-only drive. A term whose per-GP field is not allocated raises here instead of
        assembling a silently zero drive.
        """
        constit = self._constitutive
        self._drive_asb = getattr(getattr(constit, "PF_ASB", None), "drive", None)
        self._drive_sp = getattr(getattr(constit, "PF_Spall", None), "drive", None)
        self._asb_elastic = self._drive_asb is None or self._drive_asb.elastic
        self._asb_plastic = self._drive_asb is not None and self._drive_asb.plastic
        self._sp_elastic = self._drive_sp is None or self._drive_sp.elastic
        self._sp_plastic = self._drive_sp is not None and self._drive_sp.plastic
        self._sp_eos = None if self._drive_sp is None else self._drive_sp.eos_energy
        self._has_drive_asb = self._drive_asb is not None
        self._has_drive_sp = self._drive_sp is not None
        # Modal-Amor with dev_degradation_beta != 1: the drive weights the traceless energy by
        # omega_dev'/omega' at the mechanical damage (``psi_drive_instant_dev``).
        self._sp_dev_split = bool(
            getattr(getattr(constit, "PF_Spall", None), "has_dev_degradation", False)
        )
        self._f_wp_dev = getattr(Sim, "W_p_dev", None)
        self._f_wp_vol = getattr(Sim, "W_p_vol_tensile", None)
        self._f_psi_eos = getattr(Sim, "psi_vol_eos_full", None)
        needed = (
            (self._asb_plastic, self._f_wp_dev, "W_p_dev"),
            (self._sp_plastic, self._f_wp_vol, "W_p_vol_tensile"),
            (self._sp_elastic and self._sp_eos == "full", self._f_psi_eos, "psi_vol_eos_full"),
        )
        missing = [name for used, field, name in needed if used and field is None]
        if missing:
            raise RuntimeError(
                f"PF drive needs the per-GP field(s) {missing}, which the sim did not allocate; "
                "plastic-work and EOS path-integral drive terms need a plastic PF route."
            )

    @ti.func
    def _shear_drive(self, element, GPi, K_el, mu_el, g_mech, Hold):
        """ASB drive ``H_s``: effective deviatoric energy and/or stored deviatoric plastic work.

        The elastic term uses the UNDEGRADED stress: the mechanics' own ``Stress_eff`` when bound
        (the plastic routes, whose deviator also carries any spall closure factor), else
        ``Sim.Stress / g_mech``. ``W_p_dev`` is accumulated from the effective flow stress by the
        mechanics. Irreversibility as in ``PF_R``: history max unless the drive is instantaneous.
        """
        psi_e = 0.0
        if ti.static(self._asb_elastic):
            if ti.static(self._drive_reads_stress_eff):
                psi_e = self._constitutive.PF_ASB.psi_drive_instant(
                    K_el, mu_el, self._f_stress_eff[element, GPi], 1.0
                )
            else:
                psi_e = self._constitutive.PF_ASB.psi_drive_instant_effective(
                    K_el, mu_el, self.Sim.Stress[element, GPi], 1.0, g_mech
                )
        H = psi_e
        if ti.static(self._has_drive_asb):
            W_p = 0.0
            if ti.static(self._asb_plastic):
                W_p = self._f_wp_dev[element, GPi]
            H = self._drive_asb.combine(psi_e, W_p)
        if ti.static(self._uses_history and not self._pf_use_instant_drive):
            H = ti.max(H, Hold)
        return H

    @ti.func
    def _spall_drive(self, element, GPi, Nodes_xyz, K_el, mu_el, Hold, d_mech):
        """Spall drive ``H_t``: tensile volumetric energy and/or tensile volumetric plastic work.

        Elastic term: ``K/2 <ln J>+^2`` without an EOS (``tr eps`` on small strain); with an EOS
        the ``cold`` closed form at the calibration modulus or the ``full`` path integral the
        mechanics accumulates. Already undegraded (strain is kinematic). A spectral or modal-Amor
        law reads its own ``psi+`` from the strain through the same adapter call; with a second
        deviatoric degradation the traceless part is weighted at ``d_mech``, the damage without
        the trial increment.
        """
        psi_e = 0.0
        if ti.static(self._sp_elastic):
            if ti.static(self._sp_eos == "full"):
                psi_e = self._f_psi_eos[element, GPi]
            elif ti.static(self._sp_eos == "cold"):
                strain = self._spall_drive_strain(element, GPi, Nodes_xyz)
                psi_e = self._drive_sp.eos_cold_energy(strain[0] + strain[1] + strain[2])
            elif ti.static(self._sp_dev_split):
                strain = self._spall_drive_strain(element, GPi, Nodes_xyz)
                psi_e = self._constitutive.PF_Spall.psi_drive_instant_dev(
                    K_el, mu_el, strain, 1.0, d_mech
                )
            else:
                # mu is interface-required but unused.
                strain = self._spall_drive_strain(element, GPi, Nodes_xyz)
                psi_e = self._constitutive.PF_Spall.psi_drive_instant(K_el, mu_el, strain, 1.0)
        H = psi_e
        if ti.static(self._has_drive_sp):
            W_p = 0.0
            if ti.static(self._sp_plastic):
                W_p = self._f_wp_vol[element, GPi]
            H = self._drive_sp.combine(psi_e, W_p)
        if ti.static(self._uses_history and not self._pf_use_instant_drive):
            H = ti.max(H, Hold)
        return H

    @ti.func
    def _spall_drive_strain(self, element, GPi, Nodes_xyz):
        """Strain fed to the spall drive: ``Sim.Strain``, or on the TL route ``(ln J / 3) I``.

        With a bound eigenstrain both are mechanical: ``Sim.Strain - eps*(T)`` on small strain,
        ``ln J - tr eps*(T)`` on TL (``Sim.Strain`` keeps the total strain for output).

        The spall adapter reads only the trace, so the isotropic tensor carries exactly the
        logarithmic volumetric strain ``ln J`` of the current configuration. With a bound
        ``_volume_seam`` ``J`` is the mechanics' own (``tl_volume_ratio``: the element mean-
        gradient J of the one-point HEX8, ``J_bar`` under F-bar); unbound, under F-bar
        (``_fbar_mode``, set with the mechanics') the element ``J_bar``, else det F at the GP.
        See lesson L20261106-01rm.
        """
        if ti.static(self._spall_log_volumetric):
            detF = 1.0
            if ti.static(self._reads_mechanics_volume):
                detF = self._volume_seam.tl_volume_ratio(
                    element, GPi, Nodes_xyz, self.Sim.getU(element)
                )
            elif ti.static(self._fbar):
                detF, _g_bar = self._fbar_element(element, Nodes_xyz, self.Sim.getU(element))
            else:
                _Jd, _dN, _F, detF = self.Sim.element.get_DefGrad(
                    GPi, Nodes_xyz, self.Sim.getU(element)
                )
            # An inverted GP (det F <= 0) is in compression: no tensile drive.
            log_j = ti.log(ti.max(detF, 1.0e-12))
            if ti.static(self._eig_on):
                log_j = self._eig.log_volume_ratio(
                    log_j, self._eig_x(element, GPi), self._eig_Q(element)
                )
            ev = log_j / 3.0
            zero = ev * 0.0
            return ti.Vector([ev, ev, ev, zero, zero, zero])
        else:
            strain = self.Sim.Strain[element, GPi]
            if ti.static(self._eig_on):
                strain = self._eig.small_strain(
                    strain, self._eig_x(element, GPi), self._eig_Q(element)
                )
            return strain

    @ti.func
    def _reaction_tangent(self, pf: ti.template(), d, d_comb, d_other, H):
        """``d(a0 + s0)/dd`` at frozen ``H`` of one family's ``PF_R`` local residual.

        ``a0 = Gc/(c_alpha ell) alpha'(d)`` and ``s0 = (1 - d_o) (1 - kappa) omega'(d_c) H`` with
        ``d_c = 1 - (1 - d)(1 - d_o)`` (``d_o = 0``, ``d_c = d`` outside combined coupling), so
        ``K2 = Gc/(c_alpha ell) alpha'' + (1 - d_o)^2 (1 - kappa) omega''(d_c) H``.
        """
        one_minus_do = 1.0 - d_other
        return pf.ddalpha(d) * pf.Params.Gc / (pf.Params.c_alpha * pf.Params.ell) + (
            one_minus_do * one_minus_do * (1.0 - pf.Params.kappa) * pf.ddomega(d_comb) * H
        )

    @ti.func
    def _nodal_reaction(self, pf: ti.template(), d, d_comb, d_other, m, h_sum):
        """HEX20 nodal reaction ``m a0(d) + (1 - d_o) s0(d_c; h_sum)`` of one family.

        ``m`` is the node's HRZ weight and ``h_sum`` its weighted drive (``s0`` is linear in H);
        ``d_o = 0``, ``d_c = d`` outside combined coupling.
        """
        a0, _k0, s0 = pf.phase_coeffs(d, h_sum)
        if ti.static(self._pf_coupling_combined):
            _a0, _k0c, s0_comb = pf.phase_coeffs(d_comb, h_sum)
            s0 = (1.0 - d_other) * s0_comb
        return m * a0 + s0

    @ti.func
    def _nodal_reaction_tangent(self, pf: ti.template(), d, d_comb, d_other, m, h_sum):
        """d/dd of ``_nodal_reaction``: ``m Gc/(c_alpha ell) alpha''(d) + (1 - d_o)^2 (1 - kappa) omega''(d_c) h_sum``."""
        one_minus_do = 1.0 - d_other
        return m * pf.ddalpha(d) * pf.Params.Gc / (pf.Params.c_alpha * pf.Params.ell) + (
            one_minus_do * one_minus_do * (1.0 - pf.Params.kappa) * pf.ddomega(d_comb) * h_sum
        )

    @ti.func
    def _lump_point_weights(self, element, GPi):
        """``w_g Vol0_g N_i^2 / sum_j N_j^2`` at one Gauss point: the HEX20 nodal reaction weights."""
        SF = self.Sim.element.SF_at_GP(GPi)
        wV = self.Sim.Vol0[element, GPi] * self.Sim.element.GPs[GPi][3]
        weights = self.Sim.element.Nvec(0.0)
        scale = wV * self._hrz_point_scale(SF)
        for i in ti.static(range(self.nverts)):
            weights[i] = SF[i] * SF[i] * scale
        return weights

    @ti.func
    def _track_k2(self, k2_max, K2):
        """``max(k2_max, K2)``; a non-finite ``K2`` flags the trial instead (checked route)."""
        out = k2_max
        if ti.static(self._checked_reaction):
            if finite_as(K2 * self._reaction_scale, self.float_ti):
                out = ti.max(k2_max, K2)
            else:
                ti.atomic_max(self._reaction_trial_failure[None], 1)
        else:
            out = ti.max(k2_max, K2)
        return out

    def PF_R(self):
        """Accumulate the residual of this driver into its bound nodal field."""
        self._pf_r_range(self._owned_count)

    @ti.kernel
    def _pf_r_range(self, stop: ti.i32):
        """Assemble the phase-field residual of this instance's driver into ``self._f_force``.

        R_i = int (a0 + s0) N_i + k0 B_i^T grad(phi) dV, with (a0, k0, s0) from
        ``UniPF_Frac.phase_coeffs(d, H)``: a0 = Gc/(c_alpha ell) alpha'(d), k0 = 2 Gc ell / c_alpha,
        s0 = (1 - kappa) omega'(d) H. H = e psi_e + p f W_p per the driver's ``PFDrive``
        (``_shear_drive`` / ``_spall_drive``), maxed with H_old on the history route. The elastic
        parts (ASB: deviatoric stress energy; spall: tensile volumetric energy) are UNDEGRADED.
        Driver selection is per-driver (``_drive_spall`` / ``_drive_shear``), so the coupled case
        uses two integrator instances.

        With H frozen at the Gauss points, R = dE/dphi for the energy
        E = sum_g w_g [Vol0_g f_g + k0/2 |grad phi|^2 det J_g], f(d; H) = Gc/(c_alpha ell) alpha(d)
        + (1 - kappa) omega(d) H. Consistent elements take f_g = f(phi(x_g); H_g). HEX20 takes
        f_g = sum_i W_gi f(phi_i; H_g), W_gi = N_i^2 / sum_j N_j^2 > 0 (reaction at the nodes), so
        R_i = m_i a0(phi_i) + s0(phi_i; Hbar_i) with m_i = sum_g w_g Vol0_g W_gi and
        Hbar_i = sum_g w_g Vol0_g W_gi H_g (s0 is linear in H), and the reaction Hessian is
        diagonal (``_pf_k_range``).
        """
        ti.loop_config(block_dim=256)
        for index in range(stop):
            element = self._element_from_range(index)
            phase_row = self._phase_element_row(element)
            if ti.static(self._erosion):
                if self._f_eroded[element] != 0:
                    continue
            Rpf_op = self.Sim.element.Nvec(0.0)

            Nodes_xyz = self.Sim.get_el_pos(element)
            # Phase field without the trial increment dPhi: the damage the mechanics used to degrade
            # Sim.Stress, needed to undo that degradation in the ASB drive.
            PhiVec_mech = self._gather_phase(element, phase_row, self._f_phi)
            PhiVec = PhiVec_mech
            if ti.static(self._reads_dphi):
                PhiVec = PhiVec_mech + self._gather_phase(element, phase_row, self._f_dphi)
            # Element maximum of the local reaction tangent, clipped at 0 (``_track_reaction_max``).
            k2_max = 0.0
            # HEX20 nodal reaction: weights m_i and weighted drives Hbar_i per family.
            m_lump = self.Sim.element.Nvec(0.0)
            h_asb = self.Sim.element.Nvec(0.0)
            h_spall = self.Sim.element.Nvec(0.0)

            for GPi in ti.ndrange(self.Sim.element.nGP):
                # Per-material moduli, indexed by element material id.
                K_el = self.Sim.K_by_mat[self.Sim.mat_id_ti[element]]
                mu_el = self.Sim.mu_by_mat[self.Sim.mat_id_ti[element]]

                PhiGP = self.Sim.element.val_at_GP(GPi, PhiVec)
                w_lump = self.Sim.element.Nvec(0.0)
                if ti.static(self._lump_reaction):
                    w_lump = self._lump_point_weights(element, GPi)
                    m_lump += w_lump

                # Coupled mode: d_comb = 1-(1-d_own)(1-d_other); pre-declared so values escape ti.static.
                d_other = 0.0
                d_comb = PhiGP
                if ti.static(self._pf_coupling_combined):
                    PhiVec_other = self._gather_phase(element, phase_row, self._f_phi_other)
                    d_other = self.Sim.element.val_at_GP(GPi, PhiVec_other)
                    d_comb = 1.0 - (1.0 - PhiGP) * (1.0 - d_other)

                # History gate, folded at JIT.
                Hold = 0.0
                if ti.static(self._uses_history):
                    Hold = self._f_hist[phase_row, GPi]

                R1 = 0.0
                R2 = 0.0
                K2 = 0.0

                if ti.static(self._drive_shear and self._constitutive.has_asb):
                    # Drive with the UNDEGRADED deviatoric energy: Sim.Stress is degraded by ws = g(d_s)
                    # and the energy is quadratic in it, so a degraded drive would give omega'(d) ws^2 psi
                    # and damage would suppress its own driving force. The plastic routes read Stress_eff;
                    # otherwise ws is taken at the mechanical damage (no dPhi; combined in coupled mode).
                    # Either way H is frozen for PF_K's tangent.
                    phi_mech_asb = self.Sim.element.val_at_GP(GPi, PhiVec_mech)
                    d_mech_asb = phi_mech_asb
                    if ti.static(self._pf_coupling_combined):
                        d_mech_asb = 1.0 - (1.0 - phi_mech_asb) * (1.0 - d_other)
                    g_mech_asb = self._constitutive.PF_ASB.degradation(d_mech_asb)
                    # Instantaneous drive (damage_solver / no history): irreversibility comes from
                    # the box constraint; otherwise max(H, H_old).
                    H_asb = self._shear_drive(element, GPi, K_el, mu_el, g_mech_asb, Hold)
                    if ti.static(self._lump_reaction):
                        h_asb += w_lump * H_asb
                    if ti.static(self._track_reaction_max and not self._lump_reaction):
                        K2 += self._reaction_tangent(
                            self._constitutive.PF_ASB, PhiGP, d_comb, d_other, H_asb
                        )
                    # Coupled: a0 stays at d_own; omega'(d) H is evaluated at d_comb and scaled by (1-d_other).
                    a0_asb, k0_asb, s0_asb = self._constitutive.PF_ASB.phase_coeffs(PhiGP, H_asb)
                    if ti.static(self._pf_coupling_combined):
                        _, _, s0_asb_comb = self._constitutive.PF_ASB.phase_coeffs(d_comb, H_asb)
                        s0_asb = (1.0 - d_other) * s0_asb_comb
                    R1 += a0_asb + s0_asb
                    R2 += k0_asb

                if ti.static(self._drive_spall and self._constitutive.has_spall):
                    # Spall: tensile volumetric drive; already undegraded (strain is kinematic and
                    # J2 flow is isochoric).
                    H_spall = self._spall_drive(
                        element,
                        GPi,
                        Nodes_xyz,
                        K_el,
                        mu_el,
                        Hold,
                        self.Sim.element.val_at_GP(GPi, PhiVec_mech),
                    )
                    if ti.static(self._lump_reaction):
                        h_spall += w_lump * H_spall
                    if ti.static(self._track_reaction_max and not self._lump_reaction):
                        K2 += self._reaction_tangent(
                            self._constitutive.PF_Spall, PhiGP, d_comb, d_other, H_spall
                        )
                    a0_spall, k0_spall, s0_spall = self._constitutive.PF_Spall.phase_coeffs(
                        PhiGP, H_spall
                    )
                    if ti.static(self._pf_coupling_combined):
                        _, _, s0_spall_comb = self._constitutive.PF_Spall.phase_coeffs(
                            d_comb, H_spall
                        )
                        s0_spall = (1.0 - d_other) * s0_spall_comb
                    R1 += a0_spall + s0_spall
                    R2 += k0_spall

                if ti.static(self._track_reaction_max and not self._lump_reaction):
                    k2_max = self._track_k2(k2_max, K2)
                gradPhi = self.Sim.element.valGrad_at_GP(GPi, Nodes_xyz, PhiVec)
                if ti.static(not self._lump_reaction):
                    Rpf_op += self.Sim.element.Domain_SF_GScalar(
                        GPi, R1, self.Sim.Vol0[element, GPi]
                    )
                # Gradient term on the reference volume Vol0 (det J of the reference positions), as
                # in PF_K and the energy.
                _J, dN_dxyz = self.Sim.element.Jacobian_mat(GPi, Nodes_xyz)
                Rpf_op += (
                    dN_dxyz
                    @ (R2 * gradPhi)
                    * self.Sim.Vol0[element, GPi]
                    * self.Sim.element.GPs[GPi][3]
                )
            if ti.static(self._lump_reaction):
                PhiVec_o = self.Sim.element.Nvec(0.0)
                if ti.static(self._pf_coupling_combined):
                    PhiVec_o = self._gather_phase(element, phase_row, self._f_phi_other)
                for i in range(self.nverts):
                    d_i = PhiVec[i]
                    d_o = PhiVec_o[i]
                    d_c = d_i
                    if ti.static(self._pf_coupling_combined):
                        d_c = 1.0 - (1.0 - d_i) * (1.0 - d_o)
                    K2_i = 0.0
                    if ti.static(self._drive_shear and self._constitutive.has_asb):
                        Rpf_op[i] += self._nodal_reaction(
                            self._constitutive.PF_ASB, d_i, d_c, d_o, m_lump[i], h_asb[i]
                        )
                        if ti.static(self._track_reaction_max):
                            K2_i += self._nodal_reaction_tangent(
                                self._constitutive.PF_ASB, d_i, d_c, d_o, m_lump[i], h_asb[i]
                            )
                    if ti.static(self._drive_spall and self._constitutive.has_spall):
                        Rpf_op[i] += self._nodal_reaction(
                            self._constitutive.PF_Spall, d_i, d_c, d_o, m_lump[i], h_spall[i]
                        )
                        if ti.static(self._track_reaction_max):
                            K2_i += self._nodal_reaction_tangent(
                                self._constitutive.PF_Spall, d_i, d_c, d_o, m_lump[i], h_spall[i]
                            )
                    if ti.static(self._track_reaction_max):
                        # Per unit weight: the local reaction tangent at the node.
                        k2_max = self._track_k2(k2_max, K2_i / m_lump[i])
            for i in range(self.nverts):
                node = self._phase_node(phase_row, i)
                ti.atomic_add(self._f_force[node], Rpf_op[i])
            if ti.static(self._track_reaction_max):
                # An element whose nodes are all saturated (room to 1 at most
                # _REACTION_SATURATION_ROOM) is held by the clamp and irreversibility, so its
                # reaction tangent does not bound the sweep.
                if PhiVec.min() < 1.0 - _REACTION_SATURATION_ROOM:
                    ti.atomic_max(self._f_reaction_max[0], k2_max)

    def PF_dE(self, phi_new, phi_old, out):
        """Add this driver's energy change ``E(phi_new) - E(phi_old)`` into ``out`` (f64).

        The energy is the one whose gradient ``PF_R`` assembles (see ``_pf_r_range``), with the
        drive frozen at ``phi_old``: the field the box solve assembled its model at. Neither
        field reads ``dPhi``. ``out[0]`` receives the change, ``out[1]`` the sum of
        ``|E_e(phi_new)| + |E_e(phi_old)|`` over the elements whose nodal values differ (the
        scale of the change's round-off) and ``out[2]`` the number of elements with a
        non-finite nodal value, which are skipped.
        """
        self._pf_de_range(self._owned_count, phi_new, phi_old, out)

    @ti.func
    def _density_f64(self, pf: ti.template(), d, d_comb, H):
        """``Gc/(c_alpha ell) alpha(d) + (1 - kappa) omega(d_c) H`` with f64 arguments.

        Its d-derivative is one family's ``a0 + s0`` of ``PF_R``, the ``(1 - d_o)`` factor of
        combined coupling included (``d_c = 1 - (1 - d)(1 - d_o)``, ``d_c = d`` otherwise).
        """
        crack = ti.cast(pf.Params.Gc, ti.f64) / (
            ti.cast(pf.Params.c_alpha, ti.f64) * ti.cast(pf.Params.ell, ti.f64)
        )
        one_minus_kappa = ti.f64(1.0) - ti.cast(pf.Params.kappa, ti.f64)
        return crack * pf.alpha(d) + one_minus_kappa * H * pf.omega_a1(d_comb, pf.Params.a1)

    @ti.kernel
    def _pf_de_range(
        self, stop: ti.i32, phi_new: ti.template(), phi_old: ti.template(), out: ti.template()
    ):
        """Per element, the energy at both fields evaluated in f64 from the stored values.

        The nodal values, shape functions, drive and volumes are read in the field precision
        and cast to f64 before the density is formed, so in an f32 run the difference keeps
        the accuracy of f64 arithmetic instead of losing it to the cancellation of two f32
        energies. Unchanged elements are skipped and add exactly zero.
        """
        for index in range(stop):
            element = self._element_from_range(index)
            phase_row = self._phase_element_row(element)
            if ti.static(self._erosion):
                if self._f_eroded[element] != 0:
                    continue
            Pn = self._gather_phase(element, phase_row, phi_new)
            Po = self._gather_phase(element, phase_row, phi_old)
            finite_nodes = True
            moved = ti.f64(0.0)
            for i in ti.static(range(self.nverts)):
                if not (finite_as(Pn[i], self.float_ti) and finite_as(Po[i], self.float_ti)):
                    finite_nodes = False
                moved = ti.max(moved, ti.abs(ti.cast(Pn[i], ti.f64) - ti.cast(Po[i], ti.f64)))
            if not finite_nodes:
                ti.atomic_add(out[2], ti.f64(1.0))
                continue
            if moved == ti.f64(0.0):
                continue
            Pn64 = Pn.cast(ti.f64)
            Po64 = Po.cast(ti.f64)
            Pother64 = Pn64 * ti.f64(0.0)
            if ti.static(self._pf_coupling_combined):
                Pother64 = self._gather_phase(element, phase_row, self._f_phi_other).cast(ti.f64)
            Nodes_xyz = self.Sim.get_el_pos(element)
            e_new = ti.f64(0.0)
            e_old = ti.f64(0.0)
            de = ti.f64(0.0)
            for GPi in ti.ndrange(self.Sim.element.nGP):
                K_el = self.Sim.K_by_mat[self.Sim.mat_id_ti[element]]
                mu_el = self.Sim.mu_by_mat[self.Sim.mat_id_ti[element]]
                SF = self.Sim.element.SF_at_GP(GPi)
                SF64 = SF.cast(ti.f64)
                d_new = (SF64 * Pn64).sum()
                d_old = (SF64 * Po64).sum()
                d_other = (SF64 * Pother64).sum()
                dc_new = d_new
                dc_old = d_old
                if ti.static(self._pf_coupling_combined):
                    dc_new = ti.f64(1.0) - (ti.f64(1.0) - d_new) * (ti.f64(1.0) - d_other)
                    dc_old = ti.f64(1.0) - (ti.f64(1.0) - d_old) * (ti.f64(1.0) - d_other)
                Hold = ti.cast(ti.f64(0.0), self.float_ti)
                if ti.static(self._uses_history):
                    Hold = self._f_hist[phase_row, GPi]
                # The drive at the mechanical damage phi_old, in the field precision as in PF_R.
                d_mech = self.Sim.element.val_at_GP(GPi, Po)
                f_new = ti.f64(0.0)
                f_old = ti.f64(0.0)
                k0 = ti.f64(0.0)
                lump_w = SF64 * ti.f64(0.0)
                if ti.static(self._lump_reaction):
                    s2 = (SF64 * SF64).sum()
                    lump_w = SF64 * SF64 / s2
                if ti.static(self._drive_shear and self._constitutive.has_asb):
                    pf = self._constitutive.PF_ASB
                    d_mech_asb = d_mech
                    if ti.static(self._pf_coupling_combined):
                        one = ti.cast(ti.f64(1.0), self.float_ti)
                        d_other_mech = self.Sim.element.val_at_GP(
                            GPi, self._gather_phase(element, phase_row, self._f_phi_other)
                        )
                        d_mech_asb = one - (one - d_mech) * (one - d_other_mech)
                    g_mech = pf.degradation(d_mech_asb)
                    H = ti.cast(self._shear_drive(element, GPi, K_el, mu_el, g_mech, Hold), ti.f64)
                    f_new += self._reaction_energy(pf, d_new, dc_new, Pn64, Pother64, lump_w, H)
                    f_old += self._reaction_energy(pf, d_old, dc_old, Po64, Pother64, lump_w, H)
                    k0 += self._k0_f64(pf)
                if ti.static(self._drive_spall and self._constitutive.has_spall):
                    pf = self._constitutive.PF_Spall
                    H = ti.cast(
                        self._spall_drive(element, GPi, Nodes_xyz, K_el, mu_el, Hold, d_mech),
                        ti.f64,
                    )
                    f_new += self._reaction_energy(pf, d_new, dc_new, Pn64, Pother64, lump_w, H)
                    f_old += self._reaction_energy(pf, d_old, dc_old, Po64, Pother64, lump_w, H)
                    k0 += self._k0_f64(pf)
                _J, dN_dxyz = self.Sim.element.Jacobian_mat(GPi, Nodes_xyz)
                dN64 = dN_dxyz.cast(ti.f64)
                g_new = dN64.transpose() @ Pn64
                g_old = dN64.transpose() @ Po64
                wV = ti.cast(self.Sim.Vol0[element, GPi], ti.f64) * ti.cast(
                    self.Sim.element.GPs[GPi][3], ti.f64
                )
                half_k0 = ti.f64(0.5) * k0
                e_new += wV * (f_new + half_k0 * g_new.dot(g_new))
                e_old += wV * (f_old + half_k0 * g_old.dot(g_old))
                de += wV * ((f_new - f_old) + half_k0 * (g_new - g_old).dot(g_new + g_old))
            ti.atomic_add(out[0], de)
            ti.atomic_add(out[1], ti.abs(e_new) + ti.abs(e_old))

    @ti.func
    def _k0_f64(self, pf: ti.template()):
        """``k0 = 2 Gc ell / c_alpha`` of one family (the ``PF_R`` gradient coefficient), f64."""
        return (
            ti.f64(2.0)
            * ti.cast(pf.Params.Gc, ti.f64)
            * ti.cast(pf.Params.ell, ti.f64)
            / ti.cast(pf.Params.c_alpha, ti.f64)
        )

    @ti.func
    def _reaction_energy(self, pf: ti.template(), d, d_comb, P64, Pother64, lump_w, H):
        """One family's reaction density at a Gauss point, f64.

        Consistent elements: ``f(d_g; H_g)``. HEX20 (``_lump_reaction``): the reaction at the
        nodes with the HRZ weights ``W_gi = N_i^2 / sum_j N_j^2``, ``sum_i W_gi f(phi_i; H_g)``,
        the energy whose gradient is the lumped ``PF_R`` reaction.
        """
        value = ti.f64(0.0)
        if ti.static(self._lump_reaction):
            for i in range(self.nverts):
                d_i = P64[i]
                dc_i = d_i
                if ti.static(self._pf_coupling_combined):
                    dc_i = ti.f64(1.0) - (ti.f64(1.0) - d_i) * (ti.f64(1.0) - Pother64[i])
                value += lump_w[i] * self._density_f64(pf, d_i, dc_i, H)
        else:
            value = self._density_f64(pf, d, d_comb, H)
        return value

    def PF_K(self):
        """Write the tangent rows owned by this driver."""
        self._pf_k_range(self._owned_count, not self._owned)

    @ti.kernel
    def _pf_k_range(self, stop: ti.i32, clear: ti.template()):
        """Assemble per-element phase-field stiffness into ``self._f_kpf`` (same gating as ``PF_R``).

        K_ij = int K2_a N_i N_j + K2_b B_i^T B_j dV, with K2_b = k0 and K2_a = d(a0 + s0)/dd at
        frozen H from the law's second derivatives (``_reaction_tangent``), so K is the Hessian
        of the energy ``PF_R`` is the gradient of. HEX20 replaces the reaction part by the
        diagonal ``K_ii = sum_families _nodal_reaction_tangent`` of its nodal reaction. The
        diagonal preconditioner is assembled separately in ``assemble_global_diag``.
        """
        if ti.static(clear):
            self._f_kpf.fill(0.0)
        ti.loop_config(block_dim=256)
        for index in range(stop):
            element = self._element_from_range(index)
            phase_row = self._phase_element_row(element)
            if ti.static(self._erosion):
                if self._f_eroded[element] != 0:
                    continue
            Nodes_xyz = self.Sim.get_el_pos(element)
            # Mechanical damage (no trial increment), as in PF_R.
            PhiVec_mech = self._gather_phase(element, phase_row, self._f_phi)
            PhiVec = PhiVec_mech
            if ti.static(self._reads_dphi):
                PhiVec = PhiVec_mech + self._gather_phase(element, phase_row, self._f_dphi)

            K_local = ti.Matrix.zero(self.float_ti, self.nverts, self.nverts)
            m_lump = self.Sim.element.Nvec(0.0)
            h_asb = self.Sim.element.Nvec(0.0)
            h_spall = self.Sim.element.Nvec(0.0)

            for GPi in ti.ndrange(self.Sim.element.nGP):
                # Per-material moduli, as in PF_R.
                K_el = self.Sim.K_by_mat[self.Sim.mat_id_ti[element]]
                mu_el = self.Sim.mu_by_mat[self.Sim.mat_id_ti[element]]
                w_lump = self.Sim.element.Nvec(0.0)
                if ti.static(self._lump_reaction):
                    w_lump = self._lump_point_weights(element, GPi)
                    m_lump += w_lump

                SF = self.Sim.element.SF_at_GP(GPi)
                _J, dN_dxyz = self.Sim.element.Jacobian_mat(GPi, Nodes_xyz)
                PhiGP = self.Sim.element.val_at_GP(GPi, PhiVec)

                # Coupled mode: combined damage, so the tangent matches the coupled residual.
                d_other = 0.0
                d_comb = PhiGP
                if ti.static(self._pf_coupling_combined):
                    PhiVec_other = self._gather_phase(element, phase_row, self._f_phi_other)
                    d_other = self.Sim.element.val_at_GP(GPi, PhiVec_other)
                    d_comb = 1.0 - (1.0 - PhiGP) * (1.0 - d_other)

                # History gate, as in PF_R.
                Hold = 0.0
                if ti.static(self._uses_history):
                    Hold = self._f_hist[phase_row, GPi]

                K2_a = 0.0
                K2_b = 0.0

                if ti.static(self._drive_shear and self._constitutive.has_asb):
                    # Undegraded ASB drive as in PF_R, read at the mechanical damage so H stays frozen.
                    phi_mech_asb = self.Sim.element.val_at_GP(GPi, PhiVec_mech)
                    d_mech_asb = phi_mech_asb
                    if ti.static(self._pf_coupling_combined):
                        d_mech_asb = 1.0 - (1.0 - phi_mech_asb) * (1.0 - d_other)
                    g_mech_asb = self._constitutive.PF_ASB.degradation(d_mech_asb)
                    # Same drive as PF_R, or the tangent and residual disagree.
                    H_asb = self._shear_drive(element, GPi, K_el, mu_el, g_mech_asb, Hold)
                    _a0_asb, k0_asb, _s0_asb = self._constitutive.PF_ASB.phase_coeffs(PhiGP, H_asb)
                    if ti.static(self._lump_reaction):
                        h_asb += w_lump * H_asb
                    else:
                        K2_a += self._reaction_tangent(
                            self._constitutive.PF_ASB, PhiGP, d_comb, d_other, H_asb
                        )
                    K2_b += k0_asb

                if ti.static(self._drive_spall and self._constitutive.has_spall):
                    # Same drive as PF_R, or the tangent and residual disagree.
                    H_spall = self._spall_drive(
                        element,
                        GPi,
                        Nodes_xyz,
                        K_el,
                        mu_el,
                        Hold,
                        self.Sim.element.val_at_GP(GPi, PhiVec_mech),
                    )
                    _a0_sp, k0_sp, _s0_sp = self._constitutive.PF_Spall.phase_coeffs(PhiGP, H_spall)
                    if ti.static(self._lump_reaction):
                        h_spall += w_lump * H_spall
                    else:
                        K2_a += self._reaction_tangent(
                            self._constitutive.PF_Spall, PhiGP, d_comb, d_other, H_spall
                        )
                    K2_b += k0_sp

                self.KPF_op(K_local, GPi, K2_a, K2_b, SF, dN_dxyz, self.Sim.Vol0[element, GPi])

            if ti.static(self._lump_reaction):
                # Diagonal Hessian of the nodal reaction of PF_R.
                PhiVec_o = self.Sim.element.Nvec(0.0)
                if ti.static(self._pf_coupling_combined):
                    PhiVec_o = self._gather_phase(element, phase_row, self._f_phi_other)
                for i in range(self.nverts):
                    d_i = PhiVec[i]
                    d_o = PhiVec_o[i]
                    d_c = d_i
                    if ti.static(self._pf_coupling_combined):
                        d_c = 1.0 - (1.0 - d_i) * (1.0 - d_o)
                    if ti.static(self._drive_shear and self._constitutive.has_asb):
                        K_local[i, i] += self._nodal_reaction_tangent(
                            self._constitutive.PF_ASB, d_i, d_c, d_o, m_lump[i], h_asb[i]
                        )
                    if ti.static(self._drive_spall and self._constitutive.has_spall):
                        K_local[i, i] += self._nodal_reaction_tangent(
                            self._constitutive.PF_Spall, d_i, d_c, d_o, m_lump[i], h_spall[i]
                        )

            for i, j in ti.ndrange(self.nverts, self.nverts):
                self._f_kpf[phase_row, i, j] = K_local[i, j]

    @ti.func
    def _gp_drive(self, element, phase_row, GPi, Nodes_xyz, PhiVec_mech, Hold):
        """This instance's drive ``H`` at one GP, at the mechanical damage (the ``PF_R`` value)."""
        K_el = self.Sim.K_by_mat[self.Sim.mat_id_ti[element]]
        mu_el = self.Sim.mu_by_mat[self.Sim.mat_id_ti[element]]
        H = 0.0
        if ti.static(self._drive_shear and self._constitutive.has_asb):
            d_mech = self.Sim.element.val_at_GP(GPi, PhiVec_mech)
            if ti.static(self._pf_coupling_combined):
                PhiVec_other = self._gather_phase(element, phase_row, self._f_phi_other)
                d_other = self.Sim.element.val_at_GP(GPi, PhiVec_other)
                d_mech = 1.0 - (1.0 - d_mech) * (1.0 - d_other)
            g_mech = self._constitutive.PF_ASB.degradation(d_mech)
            H = self._shear_drive(element, GPi, K_el, mu_el, g_mech, Hold)
        if ti.static(self._drive_spall and self._constitutive.has_spall):
            H = self._spall_drive(
                element,
                GPi,
                Nodes_xyz,
                K_el,
                mu_el,
                Hold,
                self.Sim.element.val_at_GP(GPi, PhiVec_mech),
            )
        return H

    def drive_at_gp(self, out):
        """Write the active drive on the owned rows of a diagnostic output field."""
        self._drive_at_gp_range(out, self._owned_count)

    @ti.kernel
    def _drive_at_gp_range(self, out: ti.template(), stop: ti.i32):
        """Write this instance's drive ``H`` per (element, GP) into ``out`` (the ``PF_R`` value).

        Diagnostic / output: at the mechanical damage (no ``dPhi``), so it equals the ``H`` the
        next ``PF_R`` assembles. A single-mode instance writes its one active driver.
        """
        for index in range(stop):
            element = self._element_from_range(index)
            phase_row = self._phase_element_row(element)
            if ti.static(self._erosion):
                if self._f_eroded[element] != 0:
                    for GPi in range(self.Sim.element.nGP):
                        out[element, GPi] = 0.0
                    continue
            Nodes_xyz = self.Sim.get_el_pos(element)
            PhiVec_mech = self._gather_phase(element, phase_row, self._f_phi)
            for GPi in ti.ndrange(self.Sim.element.nGP):
                Hold = 0.0
                if ti.static(self._uses_history):
                    Hold = self._f_hist[phase_row, GPi]
                out[element, GPi] = self._gp_drive(
                    element, phase_row, GPi, Nodes_xyz, PhiVec_mech, Hold
                )

    def update_history(self):
        """History route: ``H <- max(H0, drive)`` per GP, on device.

        ``H0`` is the committed history (``_f_hist0``): the strategy copies ``H`` into it when
        it accepts a step and restores both on a rollback. Each PF pass therefore replaces the
        previous pass's value, and only the drive of the last iterate of an accepted step
        enters the irreversible maximum; a pass of a rejected step or an unconverged stagger
        iterate leaves nothing behind. On a route that updates the history in place (no step
        archive: ``H0`` is ``H``) this is the running maximum ``H <- max(H, drive)``, correct
        where every accepted step evaluates the drive once.

        The drive is the one ``PF_R`` assembles (``_gp_drive`` at the mechanical damage), read
        from the current mechanical state (``Sim.Strain`` / ``Sim.Stress`` / the displacement and
        temperature), so the caller runs it after that state's mechanical solve. Eroded
        elements keep their history. See lessons L20261106-s84w and L20261114-cm2r.

        Raises:
            RuntimeError: no history field or no committed copy is bound, i.e. the route did
                not allocate the ``History`` group it needs.
        """
        if self._f_hist is None or self._f_hist0 is None or not self._uses_history:
            raise RuntimeError(
                "PFIntegratorBase.update_history: no history field is bound "
                f"(_f_hist={self._f_hist!r}, _f_hist0={self._f_hist0!r}, "
                f"_uses_history={self._uses_history}). The history route needs the History / "
                "History_shear group and its committed copy History0 / History0_shear, which "
                "the field registry allocates for solver_approach='history' or initial_damage."
            )
        self._update_history_kernel(self._owned_count)

    @ti.kernel
    def _update_history_kernel(self, stop: ti.i32):
        for index in range(stop):
            element = self._element_from_range(index)
            phase_row = self._phase_element_row(element)
            if ti.static(self._erosion):
                if self._f_eroded[element] != 0:
                    continue
            Nodes_xyz = self.Sim.get_el_pos(element)
            PhiVec_mech = self._gather_phase(element, phase_row, self._f_phi)
            for GPi in ti.ndrange(self.Sim.element.nGP):
                H0 = self._f_hist0[phase_row, GPi]
                H = self._gp_drive(element, phase_row, GPi, Nodes_xyz, PhiVec_mech, H0)
                self._f_hist[phase_row, GPi] = ti.max(H, H0)

    @ti.kernel
    def Mat_Vec_KPhi(self, x: ti.template(), Ax: ti.template()):
        """Matrix-vector product: Ax = KPF * x (phase-field stiffness matvec)."""
        Ax.fill(0.0)
        ti.loop_config(block_dim=256)
        for element, vi in ti.ndrange(self._phase_nelem, self.nverts):
            node_i = self._phase_node(element, vi)
            temp_res = 0.0
            for vj in range(self.nverts):
                node_j = self._phase_node(element, vj)
                temp_res += self._f_kpf[element, vi, vj] * x[node_j]
            ti.atomic_add(Ax[node_i], temp_res)

    def diagonal_preconditioner(self):
        """Return the preconditioner bound to the shared nodal diagonal field."""
        if self._f_gdiag is None:
            raise RuntimeError(
                "PFIntegratorBase.assemble_global_diag: no global-diagonal "
                "field bound (_f_gdiag is None). The operator factory must "
                "bind Sim.PF_GlobalDiag (or PF_GlobalDiag_shear) before the "
                "first preconditioner assembly."
            )
        if self._tis_precond is None:
            # Lazy import (app -> lib, INV-DG-safe).
            from tisolvers.linear import DiagonalPreconditioner, LayoutSpec

            ndof = self._f_gdiag.shape[0]
            layout = LayoutSpec(ndim=1, dims=(ndof,), kind="scalar")
            # eps guards zero diagonals at constrained / disconnected nodes.
            self._tis_precond = DiagonalPreconditioner(layout, self._f_gdiag, eps=1e-10)
        return self._tis_precond

    def assemble_global_diag(self):
        """Sum the assembled element diagonals at each shared node after ``PF_K``."""
        self.diagonal_preconditioner()
        self._f_gdiag.fill(0.0)
        connectivity = self._phase_conn if self._compact_phase else self.Sim.ICON
        assemble_nodal_diagonal_blocks_1d(
            self._f_kpf, connectivity, self._phase_nelem, self.nverts, self._f_gdiag
        )

    def Precon_KPhi(self, r: ti.template(), z: ti.template()):
        """Apply z = D^{-1} r with the assembled global nodal diagonal of K_phi."""
        if self._tis_precond is None:
            # Not assembled yet (called before the first update_operator).
            self.assemble_global_diag()
        # tisolvers signature is apply(z_out, r_in).
        self._tis_precond.apply(z, r)

    def lumped_damage_mass(self, viscosity, target_field=None, *, validate=True):
        """Assemble the nodal lumped damage mass m_kk = int eta N_k dOmega into ``target_field``.

        Row-sum lump rescaled to preserve int eta dOmega per element. ``viscosity`` is the
        time-dimensioned PF viscosity (c_alpha b / G-scaled eta_bar), so the lump has units of
        time x volume and the forward-Euler update phi <- phi - dt R / m is dimensionless.
        ``target_field`` defaults to ``Sim.Mass_phi`` (spall); pass ``Sim.Mass_phi_shear`` for ASB.
        ``validate`` counts the nonfinite entries of the assembled lump on the device (one scalar
        read); a caller that checks the lump itself passes ``False``.

        Raises:
            ValueError: non-positive or non-finite viscosity, or (``validate``) a non-finite
                assembled lump.
            AttributeError: no ``target_field`` and no ``Sim.Mass_phi``.
        """
        if self._phase_support is not None:
            raise NotImplementedError("Compact spall supports the history solve only")

        # INVARIANT(units): viscosity is TIME-dimensioned (cα·b/G-scaled η̄)
        eta = float(viscosity)
        if eta <= 0.0:
            raise ValueError(
                "lumped_damage_mass requires viscosity (eta) > 0 to keep the "
                f"damage-mass strictly positive per node; got viscosity={eta}"
            )
        if not np.isfinite(eta):
            raise ValueError(
                "lumped_damage_mass requires a finite viscosity (eta); got "
                f"viscosity={eta}. A non-finite value is a symptom of a violated "
                "units contract (pf_viscosity must be the time-dimensioned, "
                "cα·b/G-scaled η̄ — never a raw Pa·s value or an unscaled ratio)."
            )
        if target_field is None:
            target_field = getattr(self.Sim, "Mass_phi", None)
            if target_field is None:
                raise AttributeError(
                    "lumped_damage_mass: Sim has no 'Mass_phi' field — allocate "
                    "it (solver_approach='explicit') or pass target_field "
                    "explicitly (e.g. Sim.Mass_phi_shear for the ASB driver)."
                )
        self._lumped_damage_mass_kernel(eta, target_field, self.NELM, True)

        if not validate:
            return
        # A non-finite lump (degenerate |det J| or bad viscosity) would give NaN damage.
        n_bad = int(_nonfinite_count_kernel(target_field))
        if n_bad:
            raise ValueError(
                "lumped_damage_mass produced a non-finite damage-mass "
                f"({n_bad} entr{'y' if n_bad == 1 else 'ies'} NaN/inf) for "
                f"viscosity={eta}. Check the mesh for degenerate elements and "
                "confirm pf_viscosity honours the time-dimensioned units "
                "contract (cα·b/G-scaled η̄)."
            )

    def accumulate_damage_mass(self, eta, target_field):
        """Add owned lumped phase mass without clearing the global destination."""
        self._lumped_damage_mass_kernel(eta, target_field, self._owned_count, False)

    @ti.kernel
    def _lumped_damage_mass_kernel(
        self, eta_t: ti.f64, mass: ti.template(), stop: ti.i32, clear: ti.template()
    ):
        """HRZ-style row-sum damage lump over the full quadrature set (body of ``lumped_damage_mass``).

        The Jacobian is rebuilt from ``get_dN`` at each full-set point, because the reduced-set
        ``Jacobian_mat`` table is out of bounds for GPi >= nGP (e.g. HEX20). Only a zero-volume
        element reaches the ``alpha = 1`` fallback.
        """
        if ti.static(clear):
            mass.fill(0.0)
        for index in range(stop):
            element = self._element_from_range(index)
            if ti.static(self._erosion):
                if self._f_eroded[element] != 0:
                    continue
            el_lump = self.Sim.element.Nvec(0.0)
            tot_mass = 0.0  # int eta_t dOmega over this element
            nodes_xyz = self.Sim.get_el_pos(element)

            for GPi in range(self.nGP_full):
                xi = self.GPs_Full[GPi][0]
                eta = self.GPs_Full[GPi][1]
                zeta = self.GPs_Full[GPi][2]
                SF = self.Sim.element.SF(xi, eta, zeta)
                # Inline Jacobian: the dN_qp table only covers the reduced set.
                dN_dxi = self.Sim.element.get_dN(xi, eta, zeta)
                J = nodes_xyz.transpose() @ dN_dxi
                gp_vol = self.GPs_Full[GPi][3] * ti.abs(J.determinant())
                tot_mass += gp_vol * eta_t
                # HRZ diagonal proxy: int eta_t N_i^2.
                for vert in range(self.nverts):
                    el_lump[vert] += SF[vert] * SF[vert] * gp_vol * eta_t

            # Rescale so the nodal masses sum to int eta_t dOmega.
            alpha = 1.0
            if el_lump.sum() > 0.0:
                alpha = tot_mass / el_lump.sum()

            for vert in range(self.nverts):
                ti.atomic_add(mass[self.Sim.ICON[element, vert]], el_lump[vert] * alpha)

    @ti.func
    def _hrz_point_scale(self, SF):
        """Per-point HRZ scale ``1 / sum_i N_i^2`` of the HEX20 nodal reaction weights at one GP.

        The weights ``N_i^2 / sum_j N_j^2`` are positive and sum to 1 at every point, so the
        nodal weights ``m_i = sum_g w_g dV_g N_i^2 / sum_j N_j^2`` are positive and sum to the
        element volume: at a uniform phase field the nodal reaction totals the consistent
        ``sum_i int (a0 + s0) N_i dV``.
        """
        n2 = SF[0] * SF[0]
        for i in ti.static(range(1, self.nverts)):
            n2 += SF[i] * SF[i]
        return 1.0 / n2

    @ti.func
    def KPF_op(self, mat: ti.template(), GPi, K2_a, K2_b, SF, dN_dxyz, Vol0):
        """Accumulate K_ij += (K2_a N_i N_j + K2_b B_i^T B_j) Vol0 w_gp at one Gauss point."""
        Vwgt_a = K2_a * Vol0 * self.Sim.element.GPs[GPi][3]
        Vwgt_b = K2_b * Vol0 * self.Sim.element.GPs[GPi][3]
        for i, j in ti.ndrange(self.nverts, self.nverts):
            mass = SF[i] * SF[j] * Vwgt_a
            stiff = 0.0
            for k in ti.static(range(self.dim)):
                stiff += dN_dxyz[i, k] * dN_dxyz[j, k]
            stiff *= Vwgt_b
            mat[i, j] += mass + stiff

    @ti.func
    def Get_stress(self, element, GPi):
        """Gauss-point stress, Voigt (xx, yy, zz, xy, xz, yz): Cauchy (small strain) or PK2 (TL)."""
        return self.Sim.Stress[element, GPi]

    @ti.func
    def Get_strain(self, element, GPi):
        """Gauss-point strain, Voigt (xx, yy, zz, xy, xz, yz): small strain or Green-Lagrange E (TL)."""
        return self.Sim.Strain[element, GPi]
