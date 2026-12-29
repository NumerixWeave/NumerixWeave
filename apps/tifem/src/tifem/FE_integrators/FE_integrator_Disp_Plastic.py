"""Mechanical integrator for elasto-viscoplastic materials: ``MechanicalIntegrator``.

Small-strain and corotational (Hughes-Winget) TL paths delegate the stress update and tangent
to ``Closest_Point_Projection`` / ``get_Cep_cpp*`` (INV-IMP-4); ``Sim.dt`` must be set
before each assembly. ``FiniteStrainMechanicalIntegrator`` adds a multiplicative TL route
driven by a registered ``FiniteStrainBehaviour_v1`` brick (see its docstring).

Eigenstrains (``bind_eigenstrain``, ``_eigenstrain.py``): the return map receives the mechanical
rate ``D - (eps*(T) - eps*(T_c)) / dt``, with ``T`` the current temperature at the Gauss point
(the nodal temperature, or without the thermal PDE the adiabatic temperature accepted at the end
of the previous step: ``El_Temp0`` on the implicit routes, the live ``El_Temp`` read before the
return map on explicit dynamics) and ``T_c`` the committed per-point field ``EigTemp0`` (the
temperature the accepted stress was computed with, initially the stress-free temperature).
Every residual writes ``T`` into ``EigTemp``; step acceptance commits it. The tangent kernels read the same ``T`` and ``T_c`` and
write nothing. On small strain ``Q`` is the element orientation. On the corotational TL route
``Q_n`` is the per-point material rotation ``EigRot0``, carried like the stress
(``EigRot = R_half R_half Q_n`` written by every residual, committed on acceptance, started at
the element orientation); an orthotropic increment is expressed in the frame of the midpoint
rate ``D_mid`` the law receives, ``R_half Q_n``. The ``symmetric`` and ``exact`` tangents omit
the derivative of ``R_half`` in that rotated increment, as they omit it for the rotated stress
carry; ``tl_tangent='consistent'`` (``_tl_store_pk1_range_kernel``) keeps both. The
finite-strain-state and hourglass routes refuse an eigenstrain.

With ``enable_quadrature_tangent`` no element matrix is stored. The same point tangents are
evaluated once per update, kept per point and applied by ``_quadrature_tangent.py``.
"""

import taichi as ti
import taichi.math as tm

from ticonstit.bricks.eos_coupling import EOSCoupling
from ticonstit.utils.math_utils import R4, R4_rotate
from ticonstit.utils.tensor_spectral import _idx, r4_to_voigt6

from ..Elements.Kinematics import TLCorotated
from ._abs_force import AbsForceMixin
from ._block_jacobi_assembly import (
    BlockJacobiAssemblerMixin,
    DiagonalJacobiPreconditionerMixin,
)
from ._consistent_tl_tangent import (
    ConsistentTLTangentMixin,
    consistent_tl_tangent_class_refusal,
    consistent_tl_tangent_law_refusal,
)
from ._eigenstrain import EigenstrainKinematicsMixin
from ._hourglass_assembly import HourglassAssemblerMixin
from ._plastic_heat_source import PlasticHeatSourceMixin
from ._quadrature_tangent import POINT_VALUES, QuadratureTangentMixin
from ._tl_assembly import TLAssemblerMixin
from ._tl_dump_mixin import _TLDumpMixin


def _default_isothermal_temperature():
    """Isothermal fallback temperature in K: the schema's ``ROOM_TEMPERATURE_K`` (one shared constant).

    Imported lazily because ``tifem.Sim_managers`` imports this module.
    """
    from tifem.Sim_managers.config.predicates import ROOM_TEMPERATURE_K

    return ROOM_TEMPERATURE_K


def _live_taichi_optimizer_settings():
    """Return the live Taichi ``(cfg_optimization, advanced_optimization, opt_level)``, or None if unknown.

    Read from the running program's config, since ``ti.init`` can override the environment.
    """
    try:
        from taichi.lang import impl

        cfg = impl.current_cfg()
        return (
            bool(cfg.cfg_optimization),
            bool(cfg.advanced_optimization),
            int(cfg.opt_level),
        )
    except Exception:  # pragma: no cover - defensive: Taichi not initialised
        return None


#: Formulations the schema accepts but this integrator does not implement. Every kinematic
#: branch is ``ti.static(self._formulation == "total_lagrangian")`` with an unguarded else,
#: so these would silently assemble small-strain force and tangent; the ``_formulation``
#: setter rejects them instead. Kept equal to operator_factory._UNIMPLEMENTED_FORMULATIONS
#: (pinned by a test).
_UNIMPLEMENTED_FORMULATIONS = frozenset({"updated_lagrangian"})


@ti.data_oriented
class MechanicalIntegrator(
    AbsForceMixin,
    QuadratureTangentMixin,
    BlockJacobiAssemblerMixin,
    DiagonalJacobiPreconditionerMixin,
    TLAssemblerMixin,
    ConsistentTLTangentMixin,
    _TLDumpMixin,
    HourglassAssemblerMixin,
    PlasticHeatSourceMixin,
    EigenstrainKinematicsMixin,
):
    """Mechanical FE integrator for elasto-viscoplastic materials (small strain or TL).

    Kernels: ``Calc_Element_Stiffness`` (K = B^T C_ep B), ``Calc_Inner_Force``
    (F_int = B^T sigma), ``Mat_Vec_Ku`` (y = K v) and the inherited diagonal ``Precon_Ku``.
    ``_formulation`` is a validating property (see ``_UNIMPLEMENTED_FORMULATIONS``).
    """

    ABS_FORCE_SCATTER = True

    #: This class's corotational closest-point residual has a consistent TL tangent.
    CONSISTENT_TL_TANGENT_REFUSAL = ""

    @property
    def _formulation(self):
        """Kinematic formulation ("small_strain" / "total_lagrangian") read by ``ti.static`` at JIT."""
        return self.__formulation

    @_formulation.setter
    def _formulation(self, value):
        """Reject an unimplemented formulation at assignment, before any kernel JIT."""
        if value in _UNIMPLEMENTED_FORMULATIONS:
            raise NotImplementedError(
                f"{type(self).__name__}: formulation '{value}' is not implemented by "
                "tifem. The Updated Lagrangian element class "
                "(tifem.Elements.Element_class_UL) does not exist, so "
                "ElementFactory.create already refuses this formulation for any "
                "config-driven run (ComponentFactory re-raises it as RuntimeError). "
                "Refusing it here as well because THIS integrator gates its "
                'kinematics on `_formulation == "total_lagrangian"` with an '
                "unguarded else: accepting the assignment would silently assemble "
                "the SMALL-STRAIN internal force and tangent under a finite-strain "
                "formulation, with no runtime diagnostic. Use 'total_lagrangian' "
                "for finite strain, or 'small_strain' for linear kinematics."
            )
        self.__formulation = value

    def __init__(self, Sim, *, tl_scratch=None, allocate_tl_scratch=True):
        self.Sim = Sim
        # Cached for kernel loop bounds and matrix sizes (resolved at JIT).
        self.dim = Sim.dim
        self.float_ti = Sim.default_fp
        self.NELM = Sim.NELM
        self.nverts = Sim.nverts
        element = getattr(Sim, "element", None)
        self.nGP_full = getattr(element, "nGP_full", getattr(element, "nGP", 0))
        self.GPs_Full = getattr(element, "GPs_Full", getattr(element, "GPs", None))
        from tifem.Sim_managers.allocation.field_allocator import FieldSet

        fields = getattr(Sim, "fields", None)
        gp_view = fields.gp_view("PEEQ") if isinstance(fields, FieldSet) else None
        self._plastic_gp_view = gp_view
        self._plastic_gp_indices = None if gp_view is None else gp_view.original_to_storage
        self._mapped_plastic_state = gp_view is not None  # see lesson L101
        # Set by set_constitutive_group when the group's elements occupy one contiguous block
        # of plastic rows in launch order: the k-th element then reads row base + k.
        self._plastic_group_rows = False
        self._plastic_row_base = 0
        self.has_rho_by_mat = hasattr(Sim, "rho_by_mat") and hasattr(Sim, "mat_id_ti")
        # PEEQ0 / EPrate0 / El_Temp0 exist only on the implicit path, where the return map reads the
        # archived state; the explicit path reads the live state, which is the start-of-step value.
        self.has_plastic_archive = (
            hasattr(Sim, "PEEQ0") and hasattr(Sim, "EPrate0") and hasattr(Sim, "El_Temp0")
        )
        # Overwritten pre-JIT by the factory; defaults keep direct construction on small strain.
        self._formulation = "small_strain"
        self._geometric_stiffness = False
        # Pre-JIT bool for the corotational TL tangent's pull-back stress modulus (compiled in with
        # geometric_stiffness, #929): True assembles its major-symmetric part (CG-safe, the shipped
        # path); False the exact, unsymmetric stretch linearisation, for nonsymmetric Krylov solvers.
        # The operator factory sets it from physics.mechanics.tl_tangent. Symmetric is not definite:
        # under plastic flow the tangent goes indefinite; see lesson L20261112-njx6.
        self._tl_tangent_symmetric = True
        # The derivative of the discrete Hughes-Winget step, instead of the two variants above.
        self._init_consistent_tl_tangent()
        # Pre-JIT bool for the multiplicative finite-strain route (see
        # FiniteStrainMechanicalIntegrator); only meaningful with "total_lagrangian".
        self._finite_strain_state_hist = False
        self._defer_finite_strain_failure = False
        # Isothermal temperature (K) for that route, always set by enable_finite_strain_state_route
        # before arming. None means "never armed"; 0.0 would not be neutral (JohnsonCook would
        # report no softening, Voce would blow up).
        self._fs_temperature = None
        # Constitutive grouping. Ungrouped, every kernel iterates all NELM elements with
        # Sim.Constit. set_constitutive_group scopes the integrator to one group's block and
        # disjoint element set (each kernel sees one concrete block); nodal writes stay atomic, so
        # groups sharing a node sum correctly. All set before the first JIT. Sim.Constit may be
        # absent in light test stubs; EOSCoupling.from_constitutive(None) is a no-op adapter.
        self._constit = getattr(Sim, "Constit", None)
        self._grouped = False
        self._group_nelm = self.NELM
        self._group_elem = None
        self._group_elem_host = None
        # EOS-composition adapter (INV-IMP-4): the ticonstit EOSCoupling brick owns the hydrostatic
        # split and EOS bulk tangent; rebuilt per group in set_constitutive_group.
        self._eos_coupling = EOSCoupling.from_constitutive(self._constit)
        # Compile-time flag; False keeps the non-EOS-aware CPP calls. True needs volumetric-state
        # history fields (Jn, internal energy) that are not wired yet.
        self._compose_eos = False
        # Hughes-Winget corotational helper, built in the element float type.
        self._kinematics = TLCorotated(float_ti=self.float_ti)
        # One-point HEX8 hourglass control (HourglassAssemblerMixin), small strain only.
        self._hg_init()
        # Eigenstrain coupling (EigenstrainKinematicsMixin); pass-through until bound.
        self._eig_init()
        # Materialize C_mat once per Gauss point before contraction to keep the
        # heavy push-back expression out of the contraction kernel.
        _nGP = getattr(element, "nGP", 0)
        if allocate_tl_scratch and self.NELM > 0 and _nGP > 0:
            shape = (self.NELM, _nGP)
            if tl_scratch is None:
                from tifem.Sim_managers.allocation.execution_storage import TLAssemblyScratch

                tl_scratch = TLAssemblyScratch.allocate(shape, self.float_ti)
            tl_scratch.require_layout(shape, self.float_ti)
            self._tl_Cmat = tl_scratch.cmat
            self._tl_Spk2 = tl_scratch.spk2
        # Failure counter for the finite-strain route, allocated before the first JIT (later SNode
        # creation is unsafe on Taichi 1.7 arm64) and outside the guard above, since _run_fs_store
        # always writes it.
        self._tl_fs_status = ti.field(ti.i32, shape=())

    def consistent_tl_tangent_refusal(self) -> str:
        """Why this integrator cannot assemble the consistent TL tangent ("" when it can).

        The tangent differentiates the corotational closest-point residual of this class
        only, with the law supplying the Jacobians of its stress update.
        """
        reason = consistent_tl_tangent_class_refusal(type(self))
        if reason:
            return reason
        if self._formulation != "total_lagrangian" or self._finite_strain_state_hist:
            return "the route is not the corotational total-Lagrangian one"
        if not self._geometric_stiffness:
            return "geometric_stiffness is off, and the tangent always holds the stress terms"
        if self._compose_eos:
            return "the stress is composed with an equation of state"
        if not self.has_plastic_archive:
            return "the start-of-step plastic state is not archived (explicit analysis)"
        return consistent_tl_tangent_law_refusal(self._constit)

    @ti.func
    def _plastic_state_index(self, element, k, base):
        """Row of the plastic state of ``element``, the ``k``-th element of the launch.

        The element itself when the state covers every element in original order. On compact
        rows a group whose elements occupy one block reads ``base + k``; any other launch
        looks the row up in the device map.
        """
        index = element
        if ti.static(self._plastic_group_rows):
            index = base + k
        elif ti.static(self._mapped_plastic_state):
            index = self._plastic_gp_indices[element]
        return index

    def set_constitutive_group(self, constitutive, element_ids):
        """Scope this integrator to one constitutive group: its block and disjoint global element ids.

        Call after construction and before any kernel JIT (single SNode placement). ``constitutive``
        exposes the EVP CPP interface on the default routes, or a ``FiniteStrainBehaviour_v1`` brick
        on the finite-strain route; that brick has no ``StressModel``, so ``lumped_mass_matrix``
        then needs ``Sim.rho_by_mat``. Each kernel then launches once over the group's element map.
        """
        import numpy as np

        ids = np.array(element_ids, dtype=np.int32, order="C", copy=True).reshape(-1)
        if ids.shape[0] == 0:
            raise ValueError(
                "set_constitutive_group: element_ids is empty. An empty "
                "constitutive group would leave self._group_elem=None while "
                "self._grouped=True, which crashes every grouped kernel's "
                "ti.static(self._grouped) element gather at JIT time. Callers "
                "must not construct/bind a group with zero owned elements."
            )
        size = int(ids.shape[0])
        self._constit = constitutive
        self._group_nelm = size
        self._grouped = True
        self._group_elem = ti.field(ti.i32, shape=(self._group_nelm,))
        ids.setflags(write=False)
        self._group_elem_host = ids
        self._group_elem.from_numpy(ids)
        base = getattr(self._plastic_gp_view, "group_base", lambda _ids: None)(ids)
        self._plastic_group_rows = base is not None
        self._plastic_row_base = 0 if base is None else base
        # Per-group EOS adapter (a group may carry its own EOS or none).
        self._eos_coupling = EOSCoupling.from_constitutive(constitutive)

    def bind_eigenstrain(self, coupling, *, adiabatic=False):
        """Bind this integrator's eigenstrain coupling; call after the route flags, before JIT.

        The rate form reads and writes the per-point start temperature (``EigTemp0`` /
        ``EigTemp``); an orthotropic expansion on the corotational route also the per-point
        material rotation (``EigRot0`` / ``EigRot``). ``adiabatic`` (thermal PDE off): the
        driving temperature is the adiabatic temperature accepted at the end of the previous
        step, so the expansion of a step follows the plastic heating accepted up to then (a
        one-step lag). The implicit routes read the committed ``El_Temp0`` (the current iterate
        ``El_Temp`` moves with the plastic multiplier and is not read); explicit dynamics, which
        has no ``El_Temp0``, reads the live ``El_Temp`` before its single return map of the step
        overwrites it. Call :meth:`init_eigenstrain_state` once the coupling is bound.
        """
        rotating = False
        if coupling.has_eigenstrain:
            route = None
            if self._finite_strain_state_hist:
                route = "the registered finite-strain behaviour route (isothermal)"
            elif getattr(self, "_hourglass_control", False):
                route = "one-point HEX8 hourglass control"
            if route is not None:
                raise NotImplementedError(
                    f"physics.mechanics.eigenstrains is not wired for {route}; the plastic "
                    "integrator applies it on the small-strain and corotational TL return maps."
                )
            rotating = self._formulation == "total_lagrangian" and not all(
                c.is_isotropic for c in coupling.bundle.contributions
            )
            missing = [n for n in ("EigRot", "EigRot0") if getattr(self.Sim, n, None) is None]
            if rotating and missing:
                raise RuntimeError(
                    "orthotropic thermal expansion on the corotational plastic route carries "
                    f"the material rotation of each Gauss point, but {missing} are not "
                    "allocated (predicates.uses_rate_form_eigenstrain_rotation)."
                )
        super().bind_eigenstrain(
            coupling,
            rate_form=True,
            adiabatic=adiabatic,
            adiabatic_live=not self.has_plastic_archive,
        )
        self._eig_rotating = rotating

    @ti.func
    def _eig_state_row(self, element):
        # Called per element without its position in the launch: use the device map.
        index = element
        if ti.static(self._mapped_plastic_state):
            index = self._plastic_gp_indices[element]
        return index

    def init_eigenstrain_state(self):
        """Start the rate-form eigenstrain state of this integrator's elements.

        ``EigTemp0`` / ``EigTemp`` take the stress-free temperature; on the corotational route
        with orthotropic expansion ``EigRot0`` / ``EigRot`` take the element orientation
        ``R_palette[orient_id[e]]`` (identity without a palette). Host writes only (no kernel
        launch at build time). A restart overwrites all of them from the checkpoint afterwards.
        No-op without an eigenstrain.
        """
        if not self._eig_on:
            return
        import numpy as np

        rows = self._group_elem_host if self._grouped else np.arange(self.NELM, dtype=np.int32)
        t_sf = self.eigenstrain_reference_temperature()
        for name in ("EigTemp0", "EigTemp"):
            field = getattr(self.Sim, name)
            values = field.to_numpy()
            values[rows] = t_sf
            field.from_numpy(values)
        if not self._eig_rotating:
            return
        start = np.broadcast_to(np.eye(3), (len(rows), 3, 3))
        if self._eig_has_palette:
            palette = self.Sim.R_palette.to_numpy()
            start = palette[self.Sim.orient_id.to_numpy()[rows]]
        for name in ("EigRot0", "EigRot"):
            field = getattr(self.Sim, name)
            values = field.to_numpy()
            values[rows] = start[:, None, :, :]
            field.from_numpy(values)

    @ti.func
    def _eig_rate_Q(self, element, GPi, R_half):
        """Material -> law frame of the increment (identity ``R_half`` is passed on small strain).

        Small strain: the element orientation. Corotational route with orthotropic expansion:
        the law receives ``D_mid``, the rate on the midpoint configuration, unrotated; its
        material frame is the midpoint one, ``R_half Q_n`` (``rate_frame``), ``Q_n = EigRot0``,
        the same frame as the carried stress inside the law.
        """
        Q = self._eig_Q(element)
        if ti.static(self._eig_rotating):
            Q = self._eig.rate_frame(R_half, self.Sim.EigRot0[element, GPi])
        return Q

    @ti.func
    def _eig_driver(self, element, GPi):
        """Driving temperature ``T`` at the point (0 without an eigenstrain).

        Read before the return map: on explicit dynamics the adiabatic driver is the live
        ``El_Temp``, which the return map of the same point then overwrites.
        """
        T = ti.cast(0.0, self.float_ti)
        if ti.static(self._eig_on):
            T = self._eig_x(element, GPi)[0]
        return T

    @ti.func
    def _eig_record(self, element, GPi, R_half, T):
        """Write the state this residual used: ``EigTemp = T`` and ``EigRot = R_half R_half Q_n``.

        ``T`` is the driver read by :meth:`_eig_driver` before the return map. Both are
        committed on step acceptance.
        """
        if ti.static(self._eig_on):
            self.Sim.EigTemp[element, GPi] = T
            if ti.static(self._eig_rotating):
                self.Sim.EigRot[element, GPi] = self._eig.advance_rate_frame(
                    R_half, self.Sim.EigRot0[element, GPi]
                )

    @ti.func
    def _eig_mech_rate(self, element, GPi, rate_voigt, R_half):
        """Mechanical Voigt rate for the return map: ``rate - (eps*(T) - eps*(T_c)) / dt``."""
        out = rate_voigt
        if ti.static(self._eig_on):
            out = self._eig.rate_of_deformation(
                rate_voigt,
                self._eig_x0(element, GPi),
                self._eig_x(element, GPi),
                self.Sim.dt_field[None],
                self._eig_rate_Q(element, GPi, R_half),
            )
        return out

    def _launch_ranges(self, kernel, *args) -> None:
        """Launch ``kernel`` once over the group's element map (all elements when ungrouped)."""
        # The range is a runtime argument, so groups share one kernel specialization.
        # See lesson L20261111-6t3d.
        kernel(self._group_nelm, *args)

    def _launch_state_ranges(self, kernel, *args) -> None:
        """Launch a kernel that reads the plastic state, with the group's first state row.

        The row base is a runtime argument like the range, so it adds no specialization.
        """
        kernel(self._group_nelm, self._plastic_row_base, *args)

    @ti.func
    def _fs_pk2_state(self, element, GPi, F, F_t, write_back: ti.template()):
        """One group-scoped registered-behaviour update at a Gauss point; returns (S_pk2, C6, converged).

        S and C6 are global-frame; C6 is the raw Pattern-2 dS/dE that ``TLAssemblerMixin`` scales by
        the Voigt metric itself. R = R_palette[orient_id[e]] is a gather, not a branch; history is
        material-frame and unrotated (R is constant under TL). Residual and tangent passes both
        start from the archived be_t0 / ep_t0; only ``write_back`` commits. A non-converged point
        returns zeros, restores its archive and skips the F^-1 pull-back (no inf/NaN leaks).
        """
        R = self.Sim.R_palette[self.Sim.orient_id[element]]
        F_mat = R.transpose() @ F @ R
        F_t_mat = R.transpose() @ F_t @ R
        be0_v = self.Sim.be_t0[element, GPi]
        be0_mat = self.Sim.element.from_voigt(be0_v)
        ep_t0 = self.Sim.ep_t0[element, GPi]
        state = self._constit.state_type(
            F=F_mat,
            F_t=F_t_mat,
            be_t=be0_mat,
            ep_t=ep_t0,
            dt=self.Sim.dt_field[None],
            temperature=self._fs_temperature,
            yield_scale=1.0,
        )
        # eval_pk1_state_diagnostics is the only entry that reports convergence; the flagless entries
        # return an elastic-looking placeholder on failure. The tangent comes from the same call.
        (
            P_mat,
            dPdF_mat,
            be_new_mat,
            ep_new,
            _tau,
            _dgamma,
            _iterations,
            converged,
            _plastic,
        ) = self._constit.eval_pk1_state_diagnostics(state, self._constit.criterion_params[None])
        # Gated on the brick's integer converged flag (immune to the float fold, see
        # lesson L124); it also certifies F as safe to invert.
        S = ti.Matrix.zero(self.float_ti, 3, 3)
        C6 = ti.types.matrix(6, 6, ti.f64)(0.0)
        if converged == 1:
            # PK1 -> PK2 pull-back, delegated to the brick.
            Finv = F_mat.inverse()
            S_mat, dSdF_mat = self._constit._pk2_from_pk1(P_mat, dPdF_mat, Finv)
            # Rotate out: stress by congruence, tangent as a 4-tensor, then project once to 6x6.
            S = R @ S_mat @ R.transpose()
            # The residual of the quadrature-point tangent has no use for the moduli.
            if ti.static(not (write_back and self._quadrature_tangent)):
                # Strain-measure chain rule (kinematics): dS_ij/dF_kl = C_ij,lN F_kN with C
                # minor-symmetric, so C_ij,lM = sum_k dS_ij/dF_kl Finv_Mk. Free indices stay
                # dynamic and only the k-sum is ti.static, since a full unroll blows up HEX8
                # compile time. This dynamically indexed R4 loop is also the surface of the CFG
                # miscompile in lesson L126. s is f64 because R4 and r4_to_voigt6 are hard-coded
                # f64.
                C4_mat = R4(0.0)
                for i, j, ll, M in ti.ndrange(3, 3, 3, 3):
                    s = ti.cast(0.0, ti.f64)
                    for k in ti.static(range(3)):
                        s += Finv[M, k] * dSdF_mat[_idx(i, j, k, ll)]
                    C4_mat[_idx(i, j, ll, M)] = s
                C6 = r4_to_voigt6(R4_rotate(C4_mat, R))
        if ti.static(write_back):
            if converged == 1:
                self.Sim.be_t[element, GPi] = self.Sim.element.to_voigt(be_new_mat)
                self.Sim.ep_t[element, GPi] = ep_new
            else:
                self.Sim.be_t[element, GPi] = be0_v
                self.Sim.ep_t[element, GPi] = ep_t0
        return S, C6, converged

    def _fs_store_kernel(self, write_back):
        """Evaluate the registered behaviour over the bound elements."""
        self._launch_ranges(self._fs_store_range_kernel, write_back)

    @ti.kernel
    def _fs_store_range_kernel(self, stop: ti.i32, write_back: ti.template()):
        """Evaluate and cache the registered-behaviour response for every (grouped) Gauss point.

        A flat (element, GP) loop keeps the heavy body out of an nGP unroll
        (lesson L004); results go to the global-id-indexed ``_tl_Cmat`` /
        ``_tl_Spk2`` scratch shared with ``_tl_contract_kernel``. ``write_back=True`` also commits
        be_t / ep_t and writes ``Sim.Stress`` (Cauchy) / ``Sim.Strain`` (Green-Lagrange);
        ``write_back=False`` writes the scratch only. A failed point restores its history and
        increments the status counter. Deferred trials clear its scratch before rejecting the group.
        With the quadrature-point tangent the scratch holds the residual's stress alone, and the
        tangent pass writes the response to the values kept per point instead (zero at a failed
        point), so a residual at another state leaves the held tangent as it is.
        """
        # block_dim=256 is unmeasured for this heavy kernel (large per-thread footprint; may spill on CUDA).
        ti.loop_config(block_dim=256)
        for _k, GPi in ti.ndrange(stop, self.Sim.element.nGP):
            element = _k
            if ti.static(self._grouped):
                element = self._group_elem[_k]
            Nodes_xyz = self.Sim.get_el_pos(element)
            dU = self.Sim.getU(element)
            dU0 = self.Sim.getU0(element)
            _Jd, _dN, F, _dF = self.Sim.element.get_DefGrad(GPi, Nodes_xyz, dU)
            _Jt, _dNt, F_t, _dFt = self.Sim.element.get_DefGrad(GPi, Nodes_xyz, dU0)
            S_pk2, C6, converged = self._fs_pk2_state(element, GPi, F, F_t, write_back)
            if converged == 1:
                if ti.static(self._quadrature_tangent and not write_back):
                    self._qt_keep_point(_k, GPi, S_pk2, C6)
                else:
                    if ti.static(not self._quadrature_tangent):
                        self._tl_Cmat[element, GPi] = C6
                    self._tl_Spk2[element, GPi] = S_pk2
                if ti.static(write_back):
                    # Cauchy stress in Sim.Stress, Green-Lagrange strain in Sim.Strain.
                    Jf = F.determinant()
                    sigma = (1.0 / Jf) * (F @ S_pk2 @ F.transpose())
                    self.Sim.Stress[element, GPi] = self.Sim.element.to_voigt(sigma)
                    self.Sim.Strain[element, GPi] = self.Sim.element.green_strain_from_F(F)
            else:
                if ti.static(self._quadrature_tangent and not write_back):
                    self._qt_points[_k, GPi] = ti.Vector.zero(
                        self.float_ti, POINT_VALUES[self._qt_form]
                    )
                elif ti.static(self._defer_finite_strain_failure):
                    if ti.static(not self._quadrature_tangent):
                        self._tl_Cmat[element, GPi] = ti.Matrix.zero(self.float_ti, 6, 6)
                    self._tl_Spk2[element, GPi] = ti.Matrix.zero(self.float_ti, 3, 3)
                ti.atomic_add(self._tl_fs_status[None], 1)

    def _run_fs_store(self, write_back):
        """Store the response and observe failures unless the trial owns the status read."""
        if self._defer_finite_strain_failure:
            self._fs_store_kernel(write_back)
            return
        self._tl_fs_status[None] = 0
        self._fs_store_kernel(write_back)
        failed = int(self._tl_fs_status[None])
        if failed:
            raise RuntimeError(
                "Finite-strain constitutive update FAILED at "
                f"{failed} Gauss point(s) (converged != 1 from "
                "eval_pk1_state_diagnostics): the kinematic state was "
                "inadmissible or the local return map did not converge. The TL "
                "assembly refuses to use that step's residual/tangent; the "
                "affected points' be_t/ep_t history was restored from their "
                "archive (nothing committed). Reduce the load increment or check "
                "for inverted elements."
            )

    def lumped_mass_matrix(self):
        """Assemble row-sum lumped nodal mass."""
        self._launch_ranges(self._lumped_mass_range_kernel)

    @ti.kernel
    def _lumped_mass_range_kernel(self, stop: ti.i32):
        """Assemble the row-sum lumped nodal mass (density from ``rho_by_mat`` or this block's ``StressModel``).

        Grouped, the integrator atomic-adds only its own elements into the shared ``Sim.Mass``, which
        the composite operator zeroes once; the fallback density is this group's block, not
        ``Sim.Constit``.
        """
        if ti.static(not self._grouped):
            self.Sim.Mass.fill(0.0)
        for _k in range(stop):
            element = _k
            if ti.static(self._grouped):
                element = self._group_elem[_k]
            el_mass = self.Sim.element.Nvec(0.0)
            tot_mass = 0.0
            nodes_xyz = self.Sim.get_el_pos(element)
            # ti.static if/else: the StressModel.elastic.rho chain is resolved at AST build, so it must not
            # be walked when rho_by_mat supersedes it (finite-strain bricks have no StressModel).
            rho = 0.0
            if ti.static(self.has_rho_by_mat):
                rho = self.Sim.rho_by_mat[self.Sim.mat_id_ti[element]]
            else:
                rho = self._constit.StressModel.elastic.rho

            for GPi in range(self.nGP_full):
                xi = self.GPs_Full[GPi][0]
                eta = self.GPs_Full[GPi][1]
                zeta = self.GPs_Full[GPi][2]
                SF = self.Sim.element.SF(xi, eta, zeta)
                # Inline Jacobian at the full-set point: the Jacobian_mat / dN_qp table covers the
                # regular set only and is out of bounds for GPi >= nGP (HEX20: 27 > 8).
                J = nodes_xyz.transpose() @ self.Sim.element.get_dN(xi, eta, zeta)
                # |det J|: a reversed element orientation must still give positive mass.
                gp_vol = self.GPs_Full[GPi][3] * ti.abs(J.determinant())
                tot_mass += gp_vol * rho
                for vert in range(self.nverts):
                    el_mass[vert] += SF[vert] * SF[vert] * gp_vol * rho

            alpha = 1.0
            if el_mass.sum() > 0.0:
                alpha = tot_mass / el_mass.sum()

            for vert in range(self.nverts):
                self.Sim.Mass[self.Sim.ICON[element, vert]] += el_mass[vert] * alpha

    def Calc_Element_Stiffness(self):
        """Assemble element tangents K = B^T C_ep B and accumulate the raw diagonal into ``Sim.GlobalDiag``.

        ``GlobalDiag`` is zeroed per reassembly here, except when grouped (the composite operator
        zeroes the shared buffer once). ``Sim.debug.assemble_full_K`` fills both triangles of
        K_local without mirroring, for the tangent-symmetry diagnostic.
        """
        if not self._grouped:
            self.Sim.GlobalDiag.fill(0.0)
        if self._quadrature_tangent:
            self._qt_update()
            return
        # TL uses the two-kernel assembly so HEX8/HEX20 compile; small strain keeps the fused kernel.
        if self._formulation == "total_lagrangian" and self._tl_tangent_consistent:
            self._launch_state_ranges(self._tl_store_pk1_range_kernel)
            self._launch_ranges(self._tl_contract_pk1_range)
        elif self._formulation == "total_lagrangian":
            self._tl_store_cmat_kernel()
            self._tl_contract_kernel()
        elif self.Sim.debug.assemble_full_K:
            # See FE_integrator_Disp_Elastic for the mirror-template contract.
            self._calc_element_stiffness_kernel(False)
        else:
            self._calc_element_stiffness_kernel(True)

    def _qt_point_form(self) -> str:
        """The form of the point tangent the stored route assembles.

        Small strain and the default tangent under total Lagrangian are symmetric. The stretch
        term of ``tl_tangent='exact'`` is not, and ``'consistent'`` is a ``dP/dF``.
        """
        if type(self) is not MechanicalIntegrator:
            # A subclass brings its own point response and residual.
            return super()._qt_point_form()
        if self._tl_tangent_consistent:
            return "pk1"
        exact = not self._tl_tangent_symmetric and self._geometric_stiffness
        if self._formulation == "total_lagrangian" and exact:
            return "unsymmetric"
        return "symmetric"

    def _qt_store_points(self):
        """Evaluate the point tangents of the stored route, one return map per point."""
        if self._qt_form == "pk1":
            self._launch_state_ranges(self._tl_store_pk1_range_kernel)
        elif self._formulation == "total_lagrangian":
            self._tl_store_cmat_kernel()
        else:
            self._launch_state_ranges(self._qt_small_strain_range_kernel)

    @ti.kernel
    def _qt_small_strain_range_kernel(self, stop: ti.i32, base: ti.i32):
        """Keep the small-strain algorithmic tangent of every owned point; no stress enters it."""
        ti.loop_config(block_dim=256)
        for _k, GPi in ti.ndrange(stop, self.Sim.element.nGP):
            element = self._element_from_range(_k)
            dU = self.Sim.getU(element)
            total_strain = ti.Vector.zero(self.float_ti, 6)
            if ti.static(self._hourglass_control):
                B = self.Sim.element.get_B_from_grad(self._hg_gbar[element])
                total_strain = B @ self._hg_nodal_vector(dU)
            else:
                _B, total_strain = self.Sim.element.get_small_strain(
                    GPi, self.Sim.get_el_pos(element), dU
                )
            Cep = self._small_strain_cep(
                element, GPi, total_strain, self._plastic_state_index(element, _k, base)
            )
            S = ti.Matrix.zero(self.float_ti, 3, 3)
            self._qt_keep_point(_k, GPi, S, Cep)

    @ti.func
    def _tl_store_point(self, index, element, GPi, C: ti.template(), S: ti.template()):
        """Hand over the tangent and PK2 stress of one point of the ``index``-th element.

        They go to the scratch of the contraction pass, or are kept for the applications.
        """
        if ti.static(self._quadrature_tangent):
            self._qt_keep_point(index, GPi, S, C)
        else:
            self._tl_Cmat[element, GPi] = C
            self._tl_Spk2[element, GPi] = S

    def _calc_element_stiffness_kernel(self, mirror):
        """Assemble the small-strain tangents over the bound elements."""
        self._launch_state_ranges(self._calc_element_stiffness_range_kernel, mirror)

    @ti.kernel
    def _calc_element_stiffness_range_kernel(
        self, stop: ti.i32, base: ti.i32, mirror: ti.template()
    ):
        """Kernel body of ``Calc_Element_Stiffness``; ``mirror=False`` fills both triangles (debug)."""
        ti.loop_config(block_dim=256)
        for _k in ti.ndrange(stop):
            # Grouped: iterate only the group's disjoint global element ids (ti.static branch).
            element = _k
            if ti.static(self._grouped):
                element = self._group_elem[_k]
            Nodes_xyz = self.Sim.get_el_pos(element)
            self.get_E_tangent(
                element, Nodes_xyz, mirror, self._plastic_state_index(element, _k, base)
            )
            for v in range(self.nverts):
                node = self.Sim.ICON[element, v]
                for c in ti.static(range(self.dim)):
                    ti.atomic_add(
                        self.Sim.GlobalDiag[node][c],
                        self.Sim.Ktangent[element, v * self.dim + c, v * self.dim + c],
                    )

    def _tl_store_cmat_kernel(self):
        """Store corotational tangents over the bound elements."""
        self._launch_state_ranges(self._tl_store_cmat_range_kernel)

    @ti.kernel
    def _tl_store_cmat_range_kernel(self, stop: ti.i32, base: ti.i32):
        """TL tangent pass 1: per-GP corotational chain into the C_mat / S_pk2 scratch.

        Cep at the archived state, rotated mid -> end, then pushed back to the material frame; with
        ``geometric_stiffness`` also the pull-back stress modulus of the last residual's PK2 (#929).
        All 3x3 / 6x6 work, stored whole so the ``@ti.func`` results are materialised once.
        """
        # Flat (element, GP) loop: the heavy body appears once in the IR, so compile cost does not
        # grow with nGP (8 on HEX8, 27 on HEX20).
        ti.loop_config(block_dim=256)
        for _k, GPi in ti.ndrange(stop, self.Sim.element.nGP):
            element = _k
            if ti.static(self._grouped):
                element = self._group_elem[_k]
            Nodes_xyz = self.Sim.get_el_pos(element)
            D2 = self.Sim.getU(element)
            D1 = self.Sim.getU0(element)
            xyz_mid = Nodes_xyz + 0.5 * (D1 + D2)
            dUdt = (D2 - D1) / self.Sim.dt_field[None]
            _Jd, _dN, F, _detF = self.Sim.element.get_DefGrad(GPi, Nodes_xyz, D2)
            _Jm, dN_dxyz_mid = self.Sim.element.Jacobian_mat(GPi, xyz_mid)
            _L, D, _dR, R_half = self._kinematics.kinematics_and_rotation(
                dUdt, dN_dxyz_mid, self.Sim.dt_field[None]
            )
            # Algorithmic CPP tangent: re-solves the return map at the archived state and applies the
            # deviatoric shrink factor VM/(VM + 3 mu dlambda); about 5x fewer Newton iterations than
            # the continuum get_Cep_cpp.
            state_element = self._plastic_state_index(element, _k, base)
            peeq_in = self.Sim.PEEQ[state_element, GPi]
            temp_in = self.Sim.El_Temp[state_element, GPi]
            if ti.static(self.has_plastic_archive):
                peeq_in = self.Sim.PEEQ0[state_element, GPi]
                temp_in = self.Sim.El_Temp0[state_element, GPi]
            sigv_mid_prev, Dv = self._kinematics.stress_to_voigt_MID(
                self.Sim.Stress0[element, GPi], D, R_half
            )
            Dv = self._eig_mech_rate(element, GPi, Dv, R_half)
            Cep_mid = self._constit.get_Cep_cpp_alg(
                Dv, sigv_mid_prev, peeq_in, temp_in, self.Sim.dt_field[None]
            )
            Cep_end = self._rotate_store_tangent(Cep_mid, R_half)
            C_mat = self._push_store_tangent(Cep_end, F)
            sigma_end = self.Sim.element.from_voigt(self.Sim.Stress[element, GPi])
            S_pk2 = self._kinematics.spatial_to_PK2(sigma_end, F)
            if ti.static(self._geometric_stiffness):
                # Pull-back stress modulus, the material-side partner of K_geo (#929).
                C_mat = C_mat + self._kinematics.pullback_stress_modulus(
                    S_pk2, F, self._tl_tangent_symmetric
                )
            self._tl_store_point(_k, element, GPi, C_mat, S_pk2)

    def _tl_store_cmat_continuum_kernel(self):
        """Store continuum tangents over the bound elements."""
        self._launch_state_ranges(self._tl_store_cmat_continuum_range_kernel)

    @ti.kernel
    def _tl_store_cmat_continuum_range_kernel(self, stop: ti.i32, base: ti.i32):
        """TL tangent, continuum variant (``get_Cep_cpp`` at the end-of-step state) for the element dump.

        Evaluated in the end frame, so no mid -> end rotation; runs only at dump steps when
        ``tangent_kind == 'continuum'``. Newton assembly always uses the algorithmic kernel.
        """
        ti.loop_config(block_dim=256)
        for _k, GPi in ti.ndrange(stop, self.Sim.element.nGP):
            element = _k
            if ti.static(self._grouped):
                element = self._group_elem[_k]
            Nodes_xyz = self.Sim.get_el_pos(element)
            D2 = self.Sim.getU(element)
            D1 = self.Sim.getU0(element)
            xyz_mid = Nodes_xyz + 0.5 * (D1 + D2)
            dUdt = (D2 - D1) / self.Sim.dt_field[None]
            _Jd, _dN, F, _detF = self.Sim.element.get_DefGrad(GPi, Nodes_xyz, D2)
            _Jm, dN_dxyz_mid = self.Sim.element.Jacobian_mat(GPi, xyz_mid)
            _L, D, _dR, _R_half = self._kinematics.kinematics_and_rotation(
                dUdt, dN_dxyz_mid, self.Sim.dt_field[None]
            )
            # End-of-step live fields; edot_eq = sqrt(2/3) |D| (J2 convention).
            state_element = self._plastic_state_index(element, _k, base)
            peeq_end = self.Sim.PEEQ[state_element, GPi]
            temp_end = self.Sim.El_Temp[state_element, GPi]
            edot_eq = ti.sqrt(2.0 / 3.0) * D.norm()
            if ti.static(self._eig_on):
                # The rate of the mechanical deformation, as the return map saw it.
                d = self._eig_mech_rate(
                    element, GPi, self._kinematics.to_voigt_tensorial_2nd(D), _R_half
                )
                edot_eq = ti.sqrt(
                    2.0
                    / 3.0
                    * (
                        d[0] * d[0]
                        + d[1] * d[1]
                        + d[2] * d[2]
                        + 2.0 * (d[3] * d[3] + d[4] * d[4] + d[5] * d[5])
                    )
                )
            Cep_end = self._constit.get_Cep_cpp(
                self.Sim.Stress[element, GPi],
                peeq_end,
                temp_end,
                edot_eq,
                self.Sim.dt_field[None],
            )
            # dS/dE in tensorial Voigt (metric diag(1,1,1,2,2,2)).
            C_mat = self._push_store_tangent(Cep_end, F)
            sigma_end = self.Sim.element.from_voigt(self.Sim.Stress[element, GPi])
            S_pk2 = self._kinematics.spatial_to_PK2(sigma_end, F)
            if ti.static(self._geometric_stiffness):
                # Same pull-back stress modulus as the algorithmic kernel, so the two kinds differ
                # only in Cep.
                C_mat = C_mat + self._kinematics.pullback_stress_modulus(
                    S_pk2, F, self._tl_tangent_symmetric
                )
            self._tl_Cmat[element, GPi] = C_mat
            self._tl_Spk2[element, GPi] = S_pk2

    def _tl_contract_kernel(self):
        """Contract the TL tangents over the bound elements."""
        self._launch_ranges(self._tl_contract_range)

    def _tl_contract_range(self, stop):
        """TL tangent pass 2 over range entries ``[0, stop)``, in the split form where selected."""
        if self._split_selected(pk1=False):
            self._tl_assemble_split(stop, pk1=False)
        else:
            self._tl_contract_range_kernel(stop)

    @ti.func
    def _tl_assembly_rejected(self):
        """The deferred finite-strain failure count; ``_tl_contract_range_kernel`` skips on it too."""
        rejected = 0
        if ti.static(self._defer_finite_strain_failure):
            rejected = self._tl_fs_status[None]
        return rejected

    @ti.kernel
    def _tl_contract_range_kernel(self, stop: ti.i32):
        """TL tangent pass 2: contract the cached C_mat / S_pk2 into ``Sim.Ktangent`` and the diagonal."""
        ti.loop_config(block_dim=256)
        for _k in ti.ndrange(stop):
            if ti.static(self._defer_finite_strain_failure):
                if self._tl_fs_status[None] != 0:
                    continue
            element = _k
            if ti.static(self._grouped):
                element = self._group_elem[_k]
            Nodes_xyz = self.Sim.get_el_pos(element)
            D2 = self.Sim.getU(element)
            K_local = ti.Matrix.zero(self.float_ti, self.nverts * self.dim, self.nverts * self.dim)
            for GPi in ti.ndrange(self.Sim.element.nGP):
                vol0 = self.Sim.Vol0[element, GPi] * self.Sim.element.GPs[GPi][3]
                _J, grad = self.Sim.element.Jacobian_mat(GPi, Nodes_xyz)
                C_mat = self._tl_Cmat[element, GPi]
                self._tl_accumulate_material(K_local, C_mat, grad, D2, vol0)
                if ti.static(self._geometric_stiffness):
                    S_pk2 = self._tl_Spk2[element, GPi]
                    self._tl_accumulate_geometric(K_local, S_pk2, grad, vol0)
            self._store_tangent(element, K_local)
            for v in range(self.nverts):
                node = self.Sim.ICON[element, v]
                for c in ti.static(range(self.dim)):
                    ti.atomic_add(
                        self.Sim.GlobalDiag[node][c],
                        self.Sim.Ktangent[element, v * self.dim + c, v * self.dim + c],
                    )

    @ti.kernel
    def _tl_store_pk1_range_kernel(self, stop: ti.i32, base: ti.i32):
        """Consistent TL tangent pass 1: dP/dF of the discrete corotational step per Gauss point.

        Repeats the residual's step from the archived state (U0, Stress0, PEEQ0, El_Temp0, and
        with an eigenstrain EigTemp0 / EigRot0) at the current displacement, with one return
        solve, and differentiates it along the nine ``dF`` basis directions. Reads no trial
        field and writes only the point's ``dP/dF`` (``_tl_store_pk1_directions``).
        """
        ti.loop_config(block_dim=256)
        for _k, GPi in ti.ndrange(stop, self.Sim.element.nGP):
            element = _k
            if ti.static(self._grouped):
                element = self._group_elem[_k]
            Nodes_xyz = self.Sim.get_el_pos(element)
            dt = self.Sim.dt_field[None]
            _Jd, _dN, F, _detF = self.Sim.element.get_DefGrad(
                GPi, Nodes_xyz, self.Sim.getU(element)
            )
            _Jn, _dNn, F_n, _detFn = self.Sim.element.get_DefGrad(
                GPi, Nodes_xyz, self.Sim.getU0(element)
            )
            H, E, R, A_inv, Fm_inv = self._kinematics.hw_increment(F_n, F)
            sigma_n = self._kinematics.from_voigt_tensorial_2nd(self.Sim.Stress0[element, GPi])
            sigma_n_mid = R @ sigma_n @ R.transpose()
            # The law's rate is the unrotated midpoint one less the eigenstrain increment, as in
            # the residual. Only an orthotropic increment turns with R and has a derivative.
            rate_total = self._kinematics.to_voigt_tensorial_2nd(E) / dt
            rate_mech = self._eig_mech_rate(element, GPi, rate_total, R)
            eig_inc_mid = ti.Matrix.zero(self.float_ti, 3, 3)
            if ti.static(self._eig_rotating):
                eig_inc_mid = self._kinematics.from_voigt_tensorial_2nd(
                    (rate_total - rate_mech) * dt
                )
            state_element = self._plastic_state_index(element, _k, base)
            peeq_in = self.Sim.PEEQ0[state_element, GPi]
            temp_in = self.Sim.El_Temp0[state_element, GPi]
            sigv_mid, dsig_dsig_n, dsig_dstrain, _converged = self._constit.cpp_update_jacobians(
                rate_mech,
                self._kinematics.to_voigt_tensorial_2nd(sigma_n_mid),
                peeq_in,
                temp_in,
                dt,
            )
            sigma_mid = self._kinematics.from_voigt_tensorial_2nd(sigv_mid)
            sigma_end = R @ sigma_mid @ R.transpose()
            self._tl_store_pk1_directions(
                _k,
                element,
                GPi,
                F,
                H,
                R,
                A_inv,
                Fm_inv,
                sigma_n_mid,
                eig_inc_mid,
                sigma_end,
                dsig_dsig_n,
                dsig_dstrain,
            )

    def Calc_Inner_Force(self):
        """Assemble the internal force and update the trial Gauss-point state."""
        self._launch_state_ranges(self._calc_inner_force_range_kernel)

    @ti.kernel
    def _calc_inner_force_range_kernel(self, stop: ti.i32, base: ti.i32):
        """Assemble F_int = int B^T sigma dV, updating Stress / PEEQ / EPrate / El_Temp in place.

        Small strain and corotational TL call ``Closest_Point_Projection``. The finite-strain branch
        (live only on ``FiniteStrainMechanicalIntegrator``) just reads the PK2 cached by
        ``_fs_store_kernel``.
        """
        ti.loop_config(block_dim=256)
        for _k in ti.ndrange(stop):
            if ti.static(self._defer_finite_strain_failure):
                if self._tl_fs_status[None] != 0:
                    continue
            # Grouped: only the group's elements; the atomic nodal scatter lets groups share nodes, and
            # the composite operator zeroes Sim.Force once.
            element = _k
            if ti.static(self._grouped):
                element = self._group_elem[_k]
            Nodes_xyz = self.Sim.get_el_pos(element)
            dU = self.Sim.getU(element)
            Forc_mat = self.Sim.element.NvecU(0.0)

            if ti.static(
                self._formulation == "total_lagrangian" and self._finite_strain_state_hist
            ):
                # Finite-strain route: contract the cached PK2 against (B + BNL) over Vol0.
                D2 = dU
                for GPi in ti.ndrange(self.Sim.element.nGP):
                    B = self.Sim.element.get_B(GPi, Nodes_xyz)
                    BNL = self.Sim.element.get_BNL(GPi, Nodes_xyz, D2)
                    S_voigt = self.Sim.element.to_voigt(self._tl_Spk2[element, GPi])
                    vol0 = self.Sim.Vol0[element, GPi] * self.Sim.element.GPs[GPi][3]
                    Forc_mat += self._tl_internal_force(S_voigt, B, BNL, vol0)
            elif ti.static(self._formulation == "total_lagrangian"):
                # Corotational Hughes-Winget route: grad_x v at the mid config X + (D1 + D2)/2 with
                # D1 = U_n, D2 = U_n+1; the return map reads the archived Stress0 / PEEQ0 / El_Temp0.
                D2 = dU
                D1 = self.Sim.getU0(element)
                xyz_mid = Nodes_xyz + 0.5 * (D1 + D2)
                dUdt = (D2 - D1) / self.Sim.dt_field[None]
                for GPi in ti.ndrange(self.Sim.element.nGP):
                    # End-config F (push-backs); mid-config dN/dx gives grad_x v at mid.
                    _Jd, _dN, F, _detF = self.Sim.element.get_DefGrad(GPi, Nodes_xyz, D2)
                    _Jm, dN_dxyz_mid = self.Sim.element.Jacobian_mat(GPi, xyz_mid)
                    _L, D, _dR, R_half = self._kinematics.kinematics_and_rotation(
                        dUdt, dN_dxyz_mid, self.Sim.dt_field[None]
                    )
                    # sigma_n (end frame of the last converged step) to the mid frame; D, the
                    # midpoint rate, is already there.
                    sigv_prev, Dv = self._kinematics.stress_to_voigt_MID(
                        self.Sim.Stress0[element, GPi], D, R_half
                    )
                    eig_T = self._eig_driver(element, GPi)
                    Dv = self._eig_mech_rate(element, GPi, Dv, R_half)
                    state_element = self._plastic_state_index(element, _k, base)
                    peeq_in = self.Sim.PEEQ[state_element, GPi]
                    temp_in = self.Sim.El_Temp[state_element, GPi]
                    if ti.static(self.has_plastic_archive):
                        peeq_in = self.Sim.PEEQ0[state_element, GPi]
                        temp_in = self.Sim.El_Temp0[state_element, GPi]
                    sigv_mid_np1, peeq_new, edot_new, temp_new, _vm_new, _dep_new = (
                        self._constit.Closest_Point_Projection(
                            Dv,
                            sigv_prev,
                            peeq_in,
                            temp_in,
                            self.Sim.dt_field[None],
                            d_s=0.0,
                            d_t=0.0,
                        )
                    )
                    sigv_end = self._kinematics.update_stress_voigt_from_MID(sigv_mid_np1, R_half)
                    # Raw PK2 to the mixin, which applies the Voigt metric itself.
                    sigma_end = self.Sim.element.from_voigt(sigv_end)
                    S_pk2 = self._kinematics.spatial_to_PK2(sigma_end, F)
                    S_voigt = self.Sim.element.to_voigt(S_pk2)
                    B = self.Sim.element.get_B(GPi, Nodes_xyz)
                    BNL = self.Sim.element.get_BNL(GPi, Nodes_xyz, D2)
                    vol0 = self.Sim.Vol0[element, GPi] * self.Sim.element.GPs[GPi][3]
                    Forc_mat += self._tl_internal_force(S_voigt, B, BNL, vol0)

                    # Sim.Stress holds end-frame Cauchy, Sim.Strain the Green-Lagrange strain.
                    self.Sim.Stress[element, GPi] = sigv_end
                    self.Sim.PEEQ[state_element, GPi] = peeq_new
                    self.Sim.EPrate[state_element, GPi] = edot_new
                    self.Sim.El_Temp[state_element, GPi] = temp_new
                    self._publish_plastic_heat(element, GPi, temp_in, temp_new)
                    self._eig_record(element, GPi, R_half, eig_T)
                    self.Sim.Strain[element, GPi] = self.Sim.element.green_strain_from_F(F)
            else:
                for GPi in ti.ndrange(self.Sim.element.nGP):
                    # get_small_strain returns the total strain B @ U; the CPP needs the increment
                    # eps(U) - eps(U_archived). Feeding the total strain would over-count the elastic predictor
                    # by a factor k+1 at step k and the residual would diverge.
                    B = self.Sim.element.Btype(0.0)
                    total_strain = ti.Vector.zero(self.float_ti, 6)
                    if ti.static(self._hourglass_control):
                        # Stabilised one-point HEX8: the return map sees the mean-gradient strain.
                        B = self.Sim.element.get_B_from_grad(self._hg_gbar[element])
                        total_strain = B @ self._hg_nodal_vector(dU)
                    else:
                        B, total_strain = self.Sim.element.get_small_strain(GPi, Nodes_xyz, dU)
                    dstrain = total_strain - self.Sim.Strain0[element, GPi]

                    # Strain holds the total strain for output.
                    self.Sim.Strain[element, GPi] = self.Sim.Strain0[element, GPi] + dstrain

                    # Implicit paths feed the archived PEEQ0 / El_Temp0 (Newton may perturb the live fields);
                    # the explicit path feeds the live state, which is the previous converged state. The
                    # predictor multiplies its first argument by dt, so every path passes the strain rate
                    # (the quasi-static strategy's dt = 1 makes it the increment); see lesson L20261108-5gyp.
                    state_element = self._plastic_state_index(element, _k, base)
                    peeq_in = self.Sim.PEEQ[state_element, GPi]
                    temp_in = self.Sim.El_Temp[state_element, GPi]
                    eig_T = self._eig_driver(element, GPi)
                    cpp_strain = self._eig_mech_rate(
                        element, GPi, dstrain / self.Sim.dt_field[None], self._kinematics.I3
                    )
                    if ti.static(self.has_plastic_archive):
                        peeq_in = self.Sim.PEEQ0[state_element, GPi]
                        temp_in = self.Sim.El_Temp0[state_element, GPi]
                    stress_new, peeq_new, edot_new, temp_new, _vm_new, _dep_new = (
                        self._constit.Closest_Point_Projection(
                            cpp_strain,
                            self.Sim.Stress0[element, GPi],
                            peeq_in,
                            temp_in,
                            self.Sim.dt_field[None],
                            d_s=0.0,
                            d_t=0.0,
                        )
                    )

                    self.Sim.Stress[element, GPi] = stress_new
                    self.Sim.PEEQ[state_element, GPi] = peeq_new
                    self.Sim.EPrate[state_element, GPi] = edot_new
                    self.Sim.El_Temp[state_element, GPi] = temp_new
                    self._publish_plastic_heat(element, GPi, temp_in, temp_new)
                    self._eig_record(element, GPi, self._kinematics.I3, eig_T)

                    dstress = stress_new - self.Sim.Stress0[element, GPi]

                    if ti.static(self._hourglass_control):
                        Forc_mat += self.Sim.element.Volume_B_Tensor_voigt(
                            B, self.Sim.Stress0[element, GPi] + dstress, self._hg_vol[element]
                        )
                    else:
                        vol0 = self.Sim.Vol0[element, GPi]
                        Forc_mat += self.Sim.element.Domain_B_Tensor_voigt(
                            GPi, B, self.Sim.Stress0[element, GPi] + dstress, vol0
                        )
                # Elastic stabilisation force, once per element (stateless in u).
                if ti.static(self._hourglass_control):
                    Forc_mat += self._hg_stabilisation_force(element, dU)

            for i in range(self.nverts):
                node = self.Sim.ICON[element, i]
                for c in ti.static(range(self.dim)):
                    ti.atomic_add(self.Sim.Force[node][c], Forc_mat[i * self.dim + c])
                    if ti.static(self._track_abs_force):
                        ti.atomic_add(self._abs_force[node][c], ti.abs(Forc_mat[i * self.dim + c]))

    def Mat_Vec_Ku(self, x, Ax):
        """Apply the tangent to ``x``, from the element matrices or at the quadrature points."""
        if self._quadrature_tangent:
            self._qt_matvec_range(self._qt_count, x, Ax)
            return
        self._launch_ranges(self._mat_vec_ku_range_kernel, x, Ax)

    @ti.kernel
    def _mat_vec_ku_range_kernel(self, stop: ti.i32, x: ti.template(), Ax: ti.template()):
        """Matvec Ax = Ktangent x; grouped calls accumulate into an ``Ax`` the composite operator zeroes once."""
        if ti.static(not self._grouped):
            Ax.fill(0.0)
        ti.loop_config(block_dim=256)
        for _k, vi in ti.ndrange(stop, self.nverts * self.dim):
            if ti.static(self._defer_finite_strain_failure):
                if self._tl_fs_status[None] != 0:
                    continue
            element = _k
            if ti.static(self._grouped):
                element = self._group_elem[_k]
            node_i = self.Sim.ICON[element, vi // self.dim]
            comp_i = vi % self.dim
            temp_res = 0.0
            for vj in range(self.nverts * self.dim):
                node_j = self.Sim.ICON[element, vj // self.dim]
                comp_j = vj % self.dim
                temp_res += self.Sim.Ktangent[element, vi, vj] * x[node_j][comp_j]

            ti.atomic_add(Ax[node_i][comp_i], temp_res)

    # Precon_Ku is inherited (tisolvers DiagonalPreconditioner over Sim.GlobalDiag).

    def assemble_block_jacobi(self, D):
        """Add the nodal 3x3 diagonal blocks of the tangent to ``D`` (zeroed by the caller).

        At the quadrature points each group adds the blocks of its own elements only.
        """
        if self._quadrature_tangent:
            self._qt_diagonal_range(self._qt_count, D, True)
            return
        super().assemble_block_jacobi(D)

    @ti.func
    def _small_strain_cep(self, element, GPi, total_strain, state_element):
        """Algorithmic closest-point tangent of one small-strain point, from the archived state.

        The deviatoric block is scaled by the return-mapping shrink factor. The history source
        is that of the small-strain branch of ``Calc_Inner_Force``.
        """
        peeq_in = self.Sim.PEEQ[state_element, GPi]
        temp_in = self.Sim.El_Temp[state_element, GPi]
        # Strain rate, as in Calc_Inner_Force (the return map multiplies it by dt).
        cpp_arg = self._eig_mech_rate(
            element,
            GPi,
            (total_strain - self.Sim.Strain0[element, GPi]) / self.Sim.dt_field[None],
            self._kinematics.I3,
        )
        if ti.static(self.has_plastic_archive):
            peeq_in = self.Sim.PEEQ0[state_element, GPi]
            temp_in = self.Sim.El_Temp0[state_element, GPi]
        return self._constit.get_Cep_cpp_alg(
            cpp_arg,
            self.Sim.Stress0[element, GPi],
            peeq_in,
            temp_in,
            self.Sim.dt_field[None],
        )

    @ti.func
    def get_E_tangent(self, element, Nodes_xyz, mirror: ti.template(), state_element):
        """Element tangent K_e = sum_gp B^T (G C_ep) B dV into ``Sim.Ktangent`` (algorithmic CPP tangent).

        ``mirror=True`` fills one triangle and mirrors it; ``False`` fills both (debug), which agrees
        to f64 precision because G C_ep is symmetric. ``state_element`` is the element's row in
        the plastic state fields.
        """
        K_local = ti.Matrix.zero(self.float_ti, self.nverts * self.dim, self.nverts * self.dim)

        if ti.static(self._formulation == "total_lagrangian"):
            # Corotational tangent: Cep at the archived state (old and new coincide at convergence), a
            # mid-frame spatial tangent that must be rotated mid -> end before the material push-back.
            D2 = self.Sim.getU(element)
            D1 = self.Sim.getU0(element)
            xyz_mid = Nodes_xyz + 0.5 * (D1 + D2)
            dUdt = (D2 - D1) / self.Sim.dt_field[None]
            for GPi in ti.ndrange(self.Sim.element.nGP):
                vol0 = self.Sim.Vol0[element, GPi] * self.Sim.element.GPs[GPi][3]
                _Jd, _dN, F, _detF = self.Sim.element.get_DefGrad(GPi, Nodes_xyz, D2)
                _Jm, dN_dxyz_mid = self.Sim.element.Jacobian_mat(GPi, xyz_mid)
                _L, D, _dR, R_half = self._kinematics.kinematics_and_rotation(
                    dUdt, dN_dxyz_mid, self.Sim.dt_field[None]
                )

                peeq_in = self.Sim.PEEQ[state_element, GPi]
                temp_in = self.Sim.El_Temp[state_element, GPi]
                if ti.static(self.has_plastic_archive):
                    peeq_in = self.Sim.PEEQ0[state_element, GPi]
                    temp_in = self.Sim.El_Temp0[state_element, GPi]
                # Algorithmic CPP tangent on the mid-frame rate, as in Calc_Inner_Force's TL branch.
                sigv_mid_prev, Dv = self._kinematics.stress_to_voigt_MID(
                    self.Sim.Stress0[element, GPi], D, R_half
                )
                Dv = self._eig_mech_rate(element, GPi, Dv, R_half)
                Cep_mid = self._constit.get_Cep_cpp_alg(
                    Dv, sigv_mid_prev, peeq_in, temp_in, self.Sim.dt_field[None]
                )
                Cep_end = self._rotate_store_tangent(Cep_mid, R_half)
                C_mat = self._push_store_tangent(Cep_end, F)

                if ti.static(self._geometric_stiffness):
                    # PK2 for the stress terms from the Sim.Stress of the last residual (Newton-Krylov
                    # evaluates the residual before rebuilding the tangent).
                    sigma_end = self.Sim.element.from_voigt(self.Sim.Stress[element, GPi])
                    S_pk2 = self._kinematics.spatial_to_PK2(sigma_end, F)
                    C_mat = C_mat + self._kinematics.pullback_stress_modulus(
                        S_pk2, F, self._tl_tangent_symmetric
                    )
                    self._tl_accumulate_geometric(K_local, S_pk2, _dN, vol0)
                self._tl_accumulate_material(K_local, C_mat, _dN, D2, vol0)
        else:
            dU = self.Sim.getU(element)
            for GPi in ti.ndrange(self.Sim.element.nGP):
                Vwgt = self.Sim.Vol0[element, GPi] * self.Sim.element.GPs[GPi][3]
                B = self.Sim.element.Btype(0.0)
                total_strain = ti.Vector.zero(self.float_ti, 6)
                if ti.static(self._hourglass_control):
                    Vwgt = self._hg_vol[element]
                    B = self.Sim.element.get_B_from_grad(self._hg_gbar[element])
                    total_strain = B @ self._hg_nodal_vector(dU)
                else:
                    B, total_strain = self.Sim.element.get_small_strain(GPi, Nodes_xyz, dU)
                Cep = self._small_strain_cep(element, GPi, total_strain, state_element)
                self._small_strain_point(K_local, Cep, B, Vwgt, mirror)
            # Elastic stabilisation stiffness, once per element, formed in registers.
            if ti.static(self._hourglass_control):
                H = self._hg_H[element]
                for _i in range(self.nverts * self.dim):
                    for _j in range(self.nverts * self.dim):
                        K_local[_i, _j] += self._hg_stiffness_entry(element, H, _i, _j)

        self._store_tangent(element, K_local)

    def _hourglass_route_error(self):
        """Hourglass control on this integrator: small-strain, ungrouped, J2 return map only."""
        if self._formulation != "small_strain":
            return (
                f"the plastic integrator supports it on small strain only (formulation="
                f"'{self._formulation}'); the corotational / finite-strain TL plastic tangent "
                "passes (_tl_store_cmat_kernel / _tl_contract_kernel) are not wired"
            )
        if self._grouped or self._finite_strain_state_hist or self._compose_eos:
            return "grouped, finite-strain-state and EOS-composed plastic routes are not wired"
        return ""

    @ti.func
    def _hg_base_energy(self, element, U):
        """No stored base potential on the plastic route (path dependent): NaN."""
        return U[0, 0] * 0 + tm.nan

    @ti.func
    def _compose_eos_stress(self, stress_intact, mu_np1, int_energy_np1):
        """Replace the hydrostatic part of a deviatoric behaviour's stress with the EOS pressure (ticonstit brick).

        Unused while ``self._compose_eos`` is False.
        """
        return self._eos_coupling.compose_stress(stress_intact, mu_np1, int_energy_np1)

    @ti.func
    def _compose_eos_tangent(self, Cep_intact, K_el, v, mu_np1, e_np1):
        """Replace the intact elastic bulk block of the tangent with the EOS bulk tangent (ticonstit brick)."""
        return self._eos_coupling.compose_tangent(Cep_intact, K_el, v, mu_np1, e_np1)


@ti.data_oriented
class FiniteStrainMechanicalIntegrator(MechanicalIntegrator):
    """TL integrator driving a registered finite-strain behaviour brick (multiplicative route).

    Per GP: rotate F, F_t into the material frame (R = R_palette[orient_id[e]]), call
    ``eval_pk1_state_diagnostics`` once (it reports convergence; the flagless entries do not),
    pull back PK1 -> PK2 via the brick, apply dS/dE = (dS/dF) F^-1 (Green-Lagrange chain rule,
    kinematics only), rotate out and assemble over Vol0. A failed point restores its archived
    history. Direct assembly reports the failure immediately. A deferred trial reports it at
    the residual norm observation.
    """

    CONSISTENT_TL_TANGENT_REFUSAL = (
        "it runs the registered finite-strain behaviour (multiplicative) route, whose "
        "tangent is the behaviour's own, not the corotational closest-point step"
    )

    def enable_finite_strain_state_route(self, *, temperature=None, defer_failure=False):
        """Arm the finite-strain route before the first JIT, after ``_formulation`` and grouping are set.

        Refuses (host-side, each a silent wrong-answer mode otherwise): a block without the state
        seam or its criterion row (``TypeError``); enabled thermal coupling
        (``NotImplementedError``); Taichi CFG optimization on, which returns a near-zero but finite
        dP/dF with converged == 1 (see lesson L126), or a non-f64 sim, since
        the R4 helpers are f64-only (``RuntimeError``). ``temperature`` (K) defaults to the
        configured initial temperature.
        """
        if defer_failure and not self._grouped:
            raise ValueError("Deferred finite-strain failure requires a bound group")
        self._require_safe_cfg_optimization()
        if self.float_ti != ti.f64:
            raise RuntimeError(
                "enable_finite_strain_state_route: this route is certified at "
                f"ti.f64 only, but the sim runs {self.float_ti!r}. Two reasons. "
                "(1) The R4 tangent helpers this route consumes "
                "(ticonstit.utils.math_utils.R4, "
                "ticonstit.utils.tensor_spectral.r4_to_voigt6) declare ti.f64 in "
                "their type definitions, so an f32 sim would mix f32 kinematics "
                "with an f64 tangent carrier inside this route. (2) The "
                "cfg_optimization corruption matrix guarding the R4 tangent "
                "was measured at f64 only, so the accepted "
                "optimizer lane is not certified at f32. The carriers for this "
                "route's law (log_strain_associative) are f32-correct, with the "
                "return map in the f32 tolerance band (rel 1e-5 / abs 1e-6), but "
                "that lane is not baselined here, and the other five hyperelastic "
                "models are not f32-correct (#768). Run this material at f64."
            )
        self._fs_temperature = self._resolve_isothermal_temperature(temperature)
        block = self._constit
        missing = [
            name
            for name in (
                "state_type",
                "eval_pk1_state_diagnostics",
                "_pk2_from_pk1",
                "criterion_params",
            )
            if getattr(block, name, None) is None
        ]
        if missing:
            raise TypeError(
                "enable_finite_strain_state_route: the bound constitutive object "
                f"({type(block).__name__}) is missing {missing}. This route drives a "
                "registered FiniteStrainBehaviour_v1 brick (state_type and state "
                "diagnostics entries); a four-tuple-only law such as LogStrainJ2 / LogStrainHill "
                "belongs on FE_integrator_Disp_Elastic's _oriented_pk1_hist route."
            )
        self._defer_finite_strain_failure = defer_failure
        self._finite_strain_state_hist = True

    @staticmethod
    def _require_safe_cfg_optimization():
        """Refuse Taichi configs that silently corrupt the R4 tangent (see lesson L126).

        Measured (Taichi 1.7.4 / LLVM 15 / arm64 / f64): only advanced_optimization=1, opt_level>=1,
        cfg_optimization=1 is wrong; set ``TI_CFG_OPTIMIZATION=0`` or
        ``ti.init(..., cfg_optimization=False)``. Unknown settings are refused too.
        """
        settings = _live_taichi_optimizer_settings()
        if settings is None:
            raise RuntimeError(
                "enable_finite_strain_state_route: could not read the live Taichi "
                "compile config, so it cannot be proven that the finite-strain R4 "
                "tangent will be computed correctly (see "
                "lesson L126). Initialise Taichi with "
                "ti.init(..., cfg_optimization=False) — or set TI_CFG_OPTIMIZATION=0 "
                "before ti.init — and arm this route afterwards."
            )
        cfg_opt, advanced, opt_level = settings
        if cfg_opt and advanced and opt_level >= 1:
            raise RuntimeError(
                "enable_finite_strain_state_route: refusing to arm the registered "
                "finite-strain TL route under Taichi's CFG optimization "
                f"(cfg_optimization={cfg_opt}, advanced_optimization={advanced}, "
                f"opt_level={opt_level}). In that configuration the fused "
                "finite-strain dP/dF is returned near-zero but FINITE together "
                "with converged == 1, so the wrong tangent is undetectable at "
                "runtime: the assembled stiffness is silently wrong and the global "
                "Newton either stalls or converges to the wrong equilibrium. "
                "See lesson L126. Run with "
                "TI_CFG_OPTIMIZATION=0 (equivalently ti.init(..., "
                "cfg_optimization=False)); whole-kernel CSE and the remaining "
                "advanced optimizer passes stay enabled."
            )

    def _resolve_isothermal_temperature(self, temperature=None):
        """Absolute uniform temperature (K) for the route: argument, else the thermal initial temperature, else room temperature.

        Raises ``NotImplementedError`` when thermal physics is enabled: the state seam returns no
        updated temperature, so the route cannot take part in a thermal solve.
        """
        if temperature is not None:
            return float(temperature)
        config = getattr(self.Sim, "config", None)
        physics = getattr(config, "physics", None)
        thermal = getattr(physics, "thermal", None)
        if thermal is None:
            return _default_isothermal_temperature()
        if bool(getattr(thermal, "enabled", False)):
            raise NotImplementedError(
                "enable_finite_strain_state_route: physics.thermal.enabled is "
                "True, but the registered finite-strain behaviour route is "
                "ISOTHERMAL. Its state seam (eval_pk1_state_diagnostics) returns "
                "no updated temperature, so the route cannot close a "
                "thermo-mechanical loop, and running it at a single uniform "
                "temperature would mis-predict the flow stress of any thermally "
                "softening hardening card (a JohnsonCook card at T = 1000 K with "
                "T_ref = 293 / T_melt = 1800 / m = 1 softens by ~47%). Disable "
                "physics.thermal for this material, or use the rate-form "
                "corotational plastic route, which threads El_Temp per Gauss "
                "point."
            )
        return float(getattr(thermal, "initial_temperature", _default_isothermal_temperature()))

    def Calc_Inner_Force(self):
        """Store the trial history, then assemble the force from cached stress."""
        if self._formulation == "total_lagrangian" and self._finite_strain_state_hist:
            self._run_fs_store(True)
        super().Calc_Inner_Force()

    def Calc_Element_Stiffness(self):
        """Pure store pass (``write_back=False``, from the archived history), then the shared TL contraction.

        ``GlobalDiag`` is zeroed here only when ungrouped, as in the base class, which also
        runs the quadrature-point tangent.
        """
        if self._quadrature_tangent or not (
            self._formulation == "total_lagrangian" and self._finite_strain_state_hist
        ):
            super().Calc_Element_Stiffness()
            return
        if not self._grouped:
            self.Sim.GlobalDiag.fill(0.0)
        self._run_fs_store(False)
        self._tl_contract_kernel()

    def _qt_point_form(self) -> str:
        """The stress and the whole ``dS/dE`` of the behaviour, which need not be symmetric."""
        if not (self._formulation == "total_lagrangian" and self._finite_strain_state_hist):
            raise NotImplementedError(
                "FiniteStrainMechanicalIntegrator has a quadrature-point tangent on its registered "
                "total-Lagrangian route only; call enable_finite_strain_state_route first"
            )
        return "unsymmetric"

    def _qt_store_points(self):
        """Evaluate the behaviour from the archived history; no history or stress is written."""
        self._run_fs_store(False)
