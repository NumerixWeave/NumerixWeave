"""Adapters wrapping the mechanical, phase-field and thermal integrators as :class:`FEOperatorBase`.

Entry points: :class:`MechanicalOperatorPartial`, :class:`PhaseFieldOperatorPartial`,
:class:`ThermalOperatorPartial`, :func:`create_thermal_operator`. Residuals follow
``r = f_int - f_ext``; work buffers are preallocated at construction.
"""

from contextlib import contextmanager
from typing import Any

import numpy as np
import taichi as ti
from taichi.lang.field import ScalarField

from tifem.Sim_managers.allocation.thermal_support import ThermalSupport

from .base import FEOperatorBase
from .residual_scale import ResidualAbsScale, supports_abs_force

try:
    from tifem.bc_loads import subtract_fields

    HAS_SUBTRACT = True
except ImportError:
    HAS_SUBTRACT = False


def _make_field_like_force(ref) -> "ti.Field | None":
    """Clone a sim force field's structure (vector, matrix or scalar); ``None`` if ``ref`` is not a Taichi field."""
    try:
        if (
            hasattr(ref, "m")
            and hasattr(ref, "n")
            and hasattr(ref, "dtype")
            and hasattr(ref, "shape")
        ):
            n = int(ref.n)
            m = int(ref.m)
            shape = tuple(ref.shape)
            dtype = ref.dtype
            if m == 1:
                return ti.Vector.field(n, dtype=dtype, shape=shape)
            return ti.Matrix.field(n, m, dtype=dtype, shape=shape)
        elif hasattr(ref, "dtype") and hasattr(ref, "shape"):
            shape = tuple(ref.shape)
            dtype = ref.dtype
            return ti.field(dtype=dtype, shape=shape)
    except (TypeError, ValueError):
        pass
    return None


def _backend_has_f64() -> bool:
    """Whether the active Taichi backend has ``f64`` (Metal and Vulkan do not)."""
    from tisolvers.utils.backend import resolve_reduce_dtype

    return resolve_reduce_dtype(ti.f32) == ti.f64


def _cohesive_is_matrix_free(coh) -> bool:
    """True when the cohesive element keeps per-Gauss-point moduli instead of ``Ktangent``."""
    return getattr(coh, "matrix_free_tangent", False) is True


def _resolve_cohesive_element(sim) -> "Any | None":
    """Return ``sim.cohesive_element`` only when it is a real cohesive element, else ``None``.

    An element in the matrix-free tangent form has no dense ``Ktangent``; its per-Gauss-point
    store ``tangent_gp`` identifies it instead.
    see lesson L042
    """
    coh = getattr(sim, "cohesive_element", None)
    if coh is None:
        return None
    # A MagicMock (non-tuple shape, missing seam methods) is not a cohesive element.
    try:
        if _cohesive_is_matrix_free(coh):
            if len(tuple(coh.tangent_gp.shape)) != 2:
                return None
            if not callable(getattr(coh, "Calc_Tangent_Points_Cohesive", None)):
                return None
        elif len(tuple(coh.Ktangent.shape)) != 3:
            return None
        if not hasattr(coh, "connectivity") or not isinstance(coh.nnodes, int):
            return None
        if not callable(getattr(coh, "Calc_Inner_Force_Cohesive", None)):
            return None
        if not callable(getattr(coh, "Calc_Element_Stiffness_Cohesive", None)):
            return None
    except (TypeError, ValueError, AttributeError):
        return None
    return coh


class _LazyLikeForce:
    """A ``_make_field_like_force`` clone of ``ref`` built on the first ``get()``.

    Only a run with ``bc_context.loads`` reads the external-load buffer, so the others never
    allocate it.
    """

    def __init__(self, ref) -> None:
        self._ref = ref
        self._field = None
        self._built = False

    def get(self):
        if not self._built:
            self._field = _make_field_like_force(self._ref)
            self._built = True
        return self._field


class ThermalOperatorPartial(FEOperatorBase):
    """Partial-assembly thermal operator: element ``K_thermal`` (and capacity) assembled per update, fast matvec.

    Steady by default: ``A = K``, ``r = K T - Q - f_ext``. Between
    :meth:`begin_backward_euler_step` and :meth:`use_steady` it is the backward-Euler
    operator ``A = C/dt + K`` with ``r = C (T - T_n)/dt + K T - Q - f_ext``, ``T_n`` the
    temperature when the step began. ``C`` is the row-sum lumped capacity of the explicit
    route when every node has a positive one (HEX8 / TET4), else the consistent capacity
    (serendipity HEX20 / TET10 row sums go non-positive); see lesson L20261107-k7z2.
    """

    def __init__(self, sim, integrator):
        """Wrap a ThermalIntegrator over the active thermal nodes."""
        super().__init__()
        self.sim = sim
        self.integrator = integrator
        support = ThermalSupport.for_sim(sim)
        self._ndof = sim.Nnodes if support is None else support.dofs.ndof
        self._compact = support is not None

        self._work_fext = ti.field(dtype=ti.f64, shape=(self._ndof,))
        self._work_Kext = ti.field(dtype=ti.f64, shape=(self._ndof,))
        # Backward-Euler state: T_n and 1/dt (0 = steady); capacity form fixed at first use.
        self._T_old = ti.field(dtype=ti.f64, shape=(self._ndof,))
        self._inv_dt = 0.0
        self._lumped_capacity: bool | None = None

    def ndof(self) -> int:
        """Return number of thermal DOFs (nodes)."""
        return self._ndof

    @property
    def is_transient(self) -> bool:
        """True between :meth:`begin_backward_euler_step` and :meth:`use_steady`."""
        return self._inv_dt > 0.0

    @property
    def lumped_capacity(self) -> bool | None:
        """Capacity form of the transient operator (``None`` until the first transient update)."""
        return self._lumped_capacity

    def begin_backward_euler_step(self, dt: float) -> None:
        """Archive ``T_n = sim.Temperature`` and switch to ``A = C/dt + K``; call before new Dirichlet values."""
        if not dt > 0.0:
            raise ValueError(f"backward-Euler thermal step needs dt > 0, got {dt!r}")
        self._T_old.copy_from(self.sim.Temperature)
        self._inv_dt = 1.0 / float(dt)

    def use_steady(self) -> None:
        """Return to the steady operator ``A = K``."""
        self._inv_dt = 0.0

    def assemble_residual(self, x, state, out_r) -> None:
        """Thermal residual ``r = [C (T - T_n)/dt] + f_int - f_ext``; ``x`` must be ``sim.Temperature`` (no defensive copy)."""
        if x is not self.sim.Temperature:
            raise ValueError(
                f"Contract violation: x must be sim.Temperature. "
                f"Got x={type(x)} at {id(x)}, expected sim.Temperature at {id(self.sim.Temperature)}. "
                f"Defensive copies are not allowed in the hot path."
            )

        self.integrator.assemble_residual()

        if not self._compact or out_r is not self.sim.Residual_T:
            out_r.copy_from(self.sim.Residual_T)

        if self.bc_context and self.bc_context.loads and HAS_SUBTRACT:
            self.assemble_external_loads(state, self._work_fext, add=False)
            subtract_fields(out_r, self._work_fext, out_r)

        if self.is_transient:
            self._require_capacity()
            self.integrator.add_capacity_rate(
                out_r, self._T_old, self._inv_dt, self._lumped_capacity
            )

    def apply_A(self, v, state, out_y) -> None:
        """Matvec ``y = ([C/dt] + K_int - K_ext) v``; needs :meth:`update_operator` first."""
        self.integrator.apply_K_thermal(v, out_y)

        if self.bc_context and HAS_SUBTRACT:
            self.apply_external_tangent(v, state, self._work_Kext, add=False)
            subtract_fields(out_y, self._work_Kext, out_y)

        if self.is_transient:
            self._require_capacity()
            self.integrator.add_capacity_matvec(v, out_y, self._inv_dt, self._lumped_capacity)

    def update_operator(self, state, policy: dict[str, Any] | None = None) -> None:
        """Reassemble element ``K_thermal`` (and, when transient, the capacity) and the nodal diagonal of ``A``."""
        self.integrator.assemble_conductivity_matrix()
        self.integrator.assemble_global_diag()
        if self.is_transient:
            self.integrator.assemble_capacity_matrix()
            if self._lumped_capacity is None:
                self._lumped_capacity = bool(self.integrator.min_lumped_capacity() > 0.0)
            self.integrator.add_capacity_to_global_diag(self._inv_dt, self._lumped_capacity)

        super().update_operator(state, policy)

    def _require_capacity(self) -> None:
        if self._lumped_capacity is None:
            raise RuntimeError(
                "ThermalOperatorPartial: transient residual/matvec before update_operator(); "
                "the capacity is not assembled."
            )

    def diagonal_preconditioner(self) -> Any:
        """The tisolvers Jacobi preconditioner on diag(A), current after :meth:`update_operator`."""
        return self.integrator.diagonal_preconditioner

    def apply_precond(self, r, state, out_z) -> None:
        """Diagonal (Jacobi) preconditioner from the assembled diagonal of ``A``."""
        self.integrator.apply_preconditioner(r, out_z)


class ThermalOperatorMatrixFree(FEOperatorBase):
    """Matrix-free thermal operator interface; never selected in production (no matrix-free K yet)."""

    def __init__(self, sim, integrator):
        """Wrap a ThermalIntegrator."""
        super().__init__()
        self.sim = sim
        self.integrator = integrator
        self._ndof = sim.Nnodes

        self._work_fext = ti.field(dtype=ti.f64, shape=(self._ndof,))
        self._work_Kext = ti.field(dtype=ti.f64, shape=(self._ndof,))

    def ndof(self) -> int:
        """Return number of thermal DOFs."""
        return self._ndof

    def assemble_residual(self, x, state, out_r) -> None:
        """Thermal residual ``r = f_int - f_ext``; ``x`` must be ``sim.Temperature``."""
        if x is not self.sim.Temperature:
            raise ValueError(
                f"Contract violation: x must be sim.Temperature. "
                f"Got x={type(x)} at {id(x)}, expected sim.Temperature at {id(self.sim.Temperature)}. "
                f"Defensive copies are not allowed in the hot path."
            )

        self.integrator.assemble_residual()

        out_r.copy_from(self.sim.Residual_T)

        if self.bc_context and self.bc_context.loads and HAS_SUBTRACT:
            self.assemble_external_loads(state, self._work_fext, add=False)
            subtract_fields(out_r, self._work_fext, out_r)

    def apply_A(self, v, state, out_y) -> None:
        """Tangent matvec, matrix-free when the integrator provides it, else partial assembly; minus ``K_ext v``."""
        if hasattr(self.integrator, "apply_K_thermal_mf"):
            self.integrator.apply_K_thermal_mf(v, out_y)
        else:
            self.integrator.apply_K_thermal(v, out_y)

        if self.bc_context and HAS_SUBTRACT:
            self.apply_external_tangent(v, state, self._work_Kext, add=False)
            subtract_fields(out_y, self._work_Kext, out_y)

    def update_operator(self, state, policy: dict[str, Any] | None = None) -> None:
        """Count the update only; no ``K`` assembly in this mode."""

        super().update_operator(state, policy)

    def apply_precond(self, r, state, out_z) -> None:
        """Identity preconditioner: no ``K`` diagonal exists in this mode."""
        if out_z is not r:
            out_z.copy_from(r)


@ti.kernel
def _cohesive_matvec_accumulate(
    Ktangent: ti.template(),
    connectivity: ti.template(),
    x: ti.template(),
    out_y: ti.template(),
    nnodes: ti.template(),
):
    """Add the cohesive per-element tangent matvec into ``out_y`` (on top of the bulk ``K v``).

    ``Ktangent[elem, a*3+ci, b*3+cj]`` over local nodes ``a, b`` (3 DOF/node), mapped
    through the cohesive element's own ``connectivity``. The matrix may be unsymmetric: rows
    are ``a``, columns ``b``.
    """
    n_elem = Ktangent.shape[0]
    for elem in range(n_elem):
        for a in range(nnodes):
            node_i = connectivity[elem, a]
            for ci in ti.static(range(3)):
                vi = a * 3 + ci
                temp_res = 0.0
                for b in range(nnodes):
                    node_j = connectivity[elem, b]
                    for cj in ti.static(range(3)):
                        temp_res += Ktangent[elem, vi, b * 3 + cj] * x[node_j][cj]
                ti.atomic_add(out_y[node_i][ci], temp_res)


@ti.kernel
def _cohesive_diag_accumulate(
    Ktangent: ti.template(),
    connectivity: ti.template(),
    global_diag: ti.template(),
    nnodes: ti.template(),
):
    """Add the cohesive tangent diagonal into ``global_diag`` after the bulk fill.

    Without it the Jacobi preconditioner misses the stiff interface penalty rows and
    CG stalls. Uses the same DOF map as :func:`_cohesive_matvec_accumulate`.
    """
    n_elem = Ktangent.shape[0]
    for elem in range(n_elem):
        for a in ti.static(range(nnodes)):
            node = connectivity[elem, a]
            for ci in ti.static(range(3)):
                ti.atomic_add(global_diag[node][ci], Ktangent[elem, a * 3 + ci, a * 3 + ci])


@ti.kernel
def _cohesive_block_diag_accumulate(
    Ktangent: ti.template(),
    connectivity: ti.template(),
    blocks: ti.template(),
    nnodes: ti.template(),
):
    """Add the nodal 3x3 diagonal blocks of the cohesive element tangents into ``blocks``.

    The block-Jacobi counterpart of :func:`_cohesive_diag_accumulate`, same DOF map.
    """
    n_elem = Ktangent.shape[0]
    for elem in range(n_elem):
        for a in ti.static(range(nnodes)):
            node = connectivity[elem, a]
            for ci in ti.static(range(3)):
                for cj in ti.static(range(3)):
                    ti.atomic_add(blocks[node][ci, cj], Ktangent[elem, a * 3 + ci, a * 3 + cj])


class _PieceExchange:
    """An operator on one rank's piece of a decomposed mesh, with the node exchange it is bound to."""

    #: Node exchange of the piece; ``None`` on one rank.
    _nodes: Any = None

    @contextmanager
    def _between_exchanges(self, what: str):
        """End the job if this rank fails where its peers wait for its messages."""
        try:
            yield
        except Exception:
            from tidist.status import abort_entered_exchange

            abort_entered_exchange(self._nodes.transport, what)


#: Smallest share of the intact penalty the secant preconditioner matrix keeps at a failed
#: cohesive point, so the two faces stay coupled there and no pivot is zero.
SECANT_FLOOR = 1.0e-3


class MechanicalOperatorPartial(_PieceExchange, FEOperatorBase):
    """Mechanical integrator wrapped as :class:`FEOperatorBase` (residual, matvec, stiffness updates).

    ``formulation`` is ``"total_lagrangian"`` or ``"small_strain"`` (constant linear-elastic
    tangent, assembled once). It is stored unvalidated: the integrator and the factories
    reject unimplemented values, a direct caller here is unguarded.

    ``preconditioner_matrix`` selects the matrix block Jacobi and hp_multigrid are built from;
    :meth:`apply_A` always applies the consistent tangent. ``"consistent"`` hands them that
    tangent. ``"secant"`` replaces the cohesive tangent by the secant (unloading) stiffness
    ``max(1 - d, SECANT_FLOOR) K`` (full penalty in contact) and the roller blocks by their
    positive part ``k n n^T``, so the matrix stays positive definite while the interface
    softens, which a smoother and coarse solve need. It is the default with a cohesive
    interface.

    On one rank's piece of a decomposed mesh, :meth:`bind_exchange` completes the nodal sums
    over the ranks.
    """

    def __init__(self, sim: Any, integrator: Any, formulation: str = "total_lagrangian") -> None:
        super().__init__()
        self.sim = sim
        self.integrator = integrator
        self._ndof = sim.Nnodes
        self._formulation = formulation
        self._tangent_assembled = False
        # Stiffness-field revision at the last tangent assembly (see stiffness_revision).
        self._assembled_stiffness_revision: int | None = None
        self._tangent_revision = 0

        # External-load buffer, built on the first residual with loads (None for MagicMock sims).
        self._work_fext = _LazyLikeForce(sim.Force)
        # Scratch for the load-tangent matvec, built on the first matvec with a tangent load.
        self._work_Kext = _LazyLikeForce(sim.Force)

        self._cohesive = _resolve_cohesive_element(sim)
        self.preconditioner_matrix = "secant" if self._cohesive is not None else "consistent"
        self._abs_scale: ResidualAbsScale | None = None
        # Time increment of the current step for the cohesive law (see set_time_increment).
        self._time_increment = 0.0
        self._node_blocks: Any = None  # exchange of 3x3 node rows (see bind_exchange)

    def bind_exchange(self, nodes: Any, *, blocks: Any = None) -> None:
        """Complete the nodal sums over the ranks through ``nodes``.

        The sim holds one piece of a decomposed mesh, and ``nodes`` is the piece's tidist
        schedule of 3-vector node rows (``schedules.nodes(piece, components=(3,))``). Every
        rank integrates its own elements only, so a row shared with another rank holds a part
        of its sum until the parts are added at the owner. After this call, on every rank:

        - :meth:`apply_A` overwrites the ghost rows of ``v`` with their owners' values and
          adds the ghost rows of ``out_y`` into their owners: two exchanges, and no status
          collective, which a Krylov iteration could not afford;
        - :meth:`assemble_residual` does the same with ``sim.Displacement`` and ``sim.Force``;
        - :meth:`update_operator`, when it assembles, with ``sim.Displacement`` and
          ``sim.GlobalDiag``;
        - :meth:`assemble_block_jacobi` completes the nodal blocks through ``blocks``, the
          schedule of 3x3 node rows (``components=(3, 3)``), and :meth:`compute_lumped_mass`
          the nodal mass. Both also overwrite the ghost rows with their owners' values, so a
          factor or a quotient formed row by row is the same on every rank that holds the node.

        The owned rows of the results are then complete. The ghost rows of a force, a diagonal
        or an action keep partial sums and
        are not read: take dots and norms over the owned rows (``CollectiveSpace`` of
        tisolvers). All ranks must make the same calls in the same order. A rank that raises
        between the exchanges ends the job, because its peers already wait for its messages.

        Under total Lagrangian an inverted point, or one with a non-finite response, does not
        raise here: it sets ``kinematic_failure`` of :meth:`trial_state_fields` on its own rank.
        The caller resets that flag at the start of a trial and agrees on it over the ranks
        before it accepts or rejects the trial, for example with the residual norm in
        ``CollectiveSpace.norm_checked``. The checks are compiled into the kernels, so such an
        operator is bound before its first residual or tangent. A tangent assembled before the
        binding is not reused.

        With a rate-form plastic card the flag is the law's ``return_map_failure``: every trial
        starts from the archived state, which the elements of a rank hold alone, so the history
        needs no exchange, only the flag has to be agreed on. Inverted elements are not checked
        there, as in a serial run. With a classical GTN card :meth:`accepted_return_failed`
        agrees on the flag of the accepted state. :meth:`local_failure_report` gives the count
        of all ranks with a plastic card; GTN records none.

        With one rank nothing is exchanged. Implemented for the stateless laws of the elastic
        integrator, for J2 plasticity and for the implicit classical GTN route, with the stored
        and the quadrature-point tangent, and for the degraded elasticity of the phase-field
        integrator, which has no check for inverted elements: such an element keeps its finite St.
        Venant-Kirchhoff response there, on ranks as in a serial run. It reads the phase field at
        the ghosts, which :class:`PhaseFieldOperatorPartial` keeps current. Cohesive elements,
        load tangents, a thermal eigenstrain (the nodal temperature is not exchanged), the
        residual scale and, without ``blocks``, the block-Jacobi blocks are refused. A refused
        binding leaves the operator as it was.
        """
        if nodes.transport.size() == 1:
            return
        integrator = self.integrator
        elastic = self._route_on_ranks() == "elastic"
        if self._cohesive is not None:
            raise self._not_on_ranks("a cohesive interface")
        if self._abs_scale is not None:
            raise self._not_on_ranks("the residual scale")
        if integrator._eig_on:
            raise self._not_on_ranks("a thermal eigenstrain (its temperature is not exchanged)")
        unchecked = (
            elastic
            and integrator._formulation == "total_lagrangian"
            and integrator._tl_kinematic_status is None
        )
        if unchecked:
            if self._stats["n_residual_evals"] or self._stats["n_operator_updates"]:
                raise RuntimeError(
                    "MechanicalOperatorPartial: bind the exchange of a total-Lagrangian operator "
                    "before its first residual or tangent; the checks for inverted points are "
                    "compiled into those kernels"
                )
            integrator.enable_tl_point_checks(ti.field(ti.i32, shape=()))
        self._nodes, self._node_blocks = nodes, blocks
        # A diagonal assembled so far holds this rank's part of the sums only.
        self._tangent_assembled = False
        self._assembled_stiffness_revision = None

    def _route_on_ranks(self) -> str:
        """``"elastic"``, ``"degraded"``, ``"plastic"`` or ``"gtn"``; raises for any other
        integrator or law."""
        from tifem.FE_integrators.FE_integrator_Disp_Elastic import (
            MechanicalIntegrator as Elastic,
        )
        from tifem.FE_integrators.FE_integrator_Disp_GTN import MechanicalIntegrator as Porous
        from tifem.FE_integrators.FE_integrator_Disp_PF_Elastic import MechanicalPFIntegrator
        from tifem.FE_integrators.FE_integrator_Disp_Plastic import (
            MechanicalIntegrator as Plastic,
        )

        integrator = self.integrator
        kind = type(integrator)
        if kind is Elastic and not integrator._oriented_eval_pk1_hist:
            return "elastic"
        if kind is MechanicalPFIntegrator:
            return "degraded"
        # The flag of a failed return is what the ranks agree on, so a law without one is refused.
        if kind is Plastic and self._local_return_law() is not None:
            return "plastic"
        if kind is Porous and self.accepted_return_flag() is not None:
            return "gtn"
        raise NotImplementedError(
            "MechanicalOperatorPartial runs on several ranks with the stateless laws of the "
            "elastic integrator, with degraded elasticity, with J2 plasticity and with implicit "
            "classical GTN only"
        )

    @staticmethod
    def _not_on_ranks(what: str) -> NotImplementedError:
        return NotImplementedError(
            f"MechanicalOperatorPartial: {what} is not implemented on several ranks"
        )

    def _refuse_on_ranks(self, what: str) -> None:
        """Raise when an exchange is bound: ``what`` would use partial sums."""
        if self._nodes is not None:
            raise self._not_on_ranks(what)

    def set_time_increment(self, dt: float) -> None:
        """Set the time increment the cohesive law sees in force, tangent and history commit.

        The quasi-static strategy sets it for each step attempt to the length of that attempt
        (the reduced one of a cut-back retry), so residual, tangent and commit of the attempt
        use the same value, and sets it back to 0.0 when the attempt ends. Only a viscous
        cohesive law (``eta_visc > 0``) reads it; 0.0, also the initial value, means no time
        passes and the law then keeps its committed damage.
        """
        self._time_increment = float(dt)

    def enable_residual_scale(self) -> bool:
        """Scatter ``|f^e|`` with the force; not with a cohesive element or an integrator without it."""
        if self._abs_scale is not None:
            return True
        self._refuse_on_ranks("the residual scale")
        if self._cohesive is not None or not supports_abs_force((self.integrator,)):
            return False
        self._abs_scale = ResidualAbsScale(self.sim.Force, (self.integrator,))
        return True

    def residual_scale(self, constraints: Any = None) -> float | None:
        """``||sum_e |f^e| + |f_ext|||_2`` of the last residual over the free DOFs, or ``None``."""
        if self._abs_scale is None:
            return None
        return self._abs_scale.norm(constraints)

    @property
    def formulation(self) -> str:
        """The kinematic formulation exactly as passed to ``__init__`` (not validated)."""
        return self._formulation

    @property
    def is_small_strain(self) -> bool:
        """True iff ``formulation == "small_strain"``; any other value reads as finite strain."""
        return self._formulation == "small_strain"

    def ndof(self) -> int:
        return self._ndof

    def _local_return_law(self) -> Any:
        """The integrator's ``EVP_Uni`` law, whose flag marks only failed local returns.

        Other laws are left out on purpose: ``GTN_Uni`` also sets its flag for points of
        coalesced (frozen) material, which is not a failed update, and the grouped route
        reads EVP groups only for the same reason.
        """
        from ticonstit.EVP_Uni import constitutive_model

        law = getattr(self.integrator, "_constit", None)
        if not isinstance(law, constitutive_model):
            return None
        return law if isinstance(law.simulation_failed_flag, ScalarField) else None

    def trial_state_fields(self) -> dict[str, Any]:
        """Device fields a failed trial writes: those of the law, and the kinematic flag.

        ``return_map_failure`` is the law's flag; ``EVP_Uni`` also counts the failed returns and
        keeps their largest relative residual. An implicit strategy resets these fields at the
        start of each trial and reads the flag with the residual norm, failing the step when it
        is set, as it does for the per-material flags of a grouped operator. The flag comes
        first, so a failure is reported under its name. A Law card gives its one flag over
        every point's status (``user_law_failure``). ``kinematic_failure`` is present when the
        elastic integrator checks its points, which :meth:`bind_exchange` turns on: it is set by
        an inverted point or a non-finite response among the elements of this rank.
        """
        law_fields = getattr(self.integrator, "law_failure_fields", None)
        if callable(law_fields):
            return dict(law_fields())
        kinematic = getattr(self.integrator, "_tl_kinematic_status", None)
        if isinstance(kinematic, ScalarField):
            return {"kinematic_failure": kinematic}
        law = self._local_return_law()
        if law is None:
            return {}
        fields = {"return_map_failure": law.simulation_failed_flag}
        count = getattr(law, "failed_point_count", None)
        residual = getattr(law, "failed_point_residual", None)
        if isinstance(count, ScalarField) and isinstance(residual, ScalarField):
            fields["return_map_failure_count"] = count
            fields["return_map_failure_residual"] = residual
        return fields

    def local_failure_report(self) -> str:
        """Count and largest relative residual ``|g| / flow`` of the failed local returns of the
        current trial, or ``""`` when the law does not record them. Read it before a rollback,
        which restores these fields. With an exchange bound it covers the points of all ranks,
        in one gather, so every rank calls it."""
        fields = self.trial_state_fields()
        if "return_map_failure_count" not in fields:
            return ""
        count = int(fields["return_map_failure_count"][None])
        residual = float(fields["return_map_failure_residual"][None])
        if self._nodes is not None:
            values = np.array([count, residual], dtype=np.float64)
            counts, residuals = np.transpose(self._nodes.transport.allgather_array(values))
            count, residual = int(counts.sum()), float(residuals.max())
        return (
            f"{count} local return(s) did not converge, largest relative residual "
            f"|g|/flow = {residual:.3e}"
        )

    def accepted_return_flag(self) -> Any:
        """Flag of the failed local returns of the last residual assembly, or ``None``.

        The implicit GTN integrator sets it anew in every assembly. A strategy reads it once,
        when the solve has accepted an iterate; iterates on the way may fail. It is therefore
        not one of the ``trial_state_fields``, which reject the solve at any iterate.
        """
        read = getattr(self.integrator, "accepted_return_flag", None)
        flag = read() if callable(read) else None
        return flag if isinstance(flag, ScalarField) else None

    def accepted_return_failed(self) -> bool:
        """Whether :meth:`accepted_return_flag` is set, on any rank when an exchange is bound.

        One scalar read, and one gather with an exchange; neither without the flag.
        """
        flag = self.accepted_return_flag()
        if flag is None:
            return False
        failed = int(flag[None]) != 0
        if self._nodes is None:
            return failed
        return bool(
            np.any(self._nodes.transport.allgather_array(np.array([failed], dtype=np.int8)))
        )

    def explicit_local_failure_fields(self) -> dict[str, Any]:
        """Device fields an ungrouped explicit step reads after its stress update.

        The ``EVP_Uni`` return-map fields (``trial_state_fields``) or those of a Law card. The
        flags of the ``GTN_Uni`` law are left out: they are also set by an attempt that smaller
        sub-steps recover, and ``simulation_failed_flag`` by coalesced points. The GTN integrator
        keeps the failures of its last updates instead (``read_failed_return``).
        """
        law_fields = getattr(self.integrator, "law_failure_fields", None)
        if callable(law_fields):
            # A Law card: one flag over every point's status.
            return law_fields()
        return self.trial_state_fields()

    def explicit_local_failure_report(self, index: int) -> str:
        """Describe the failure of flag ``index`` of ``explicit_local_failure_fields``."""
        names = tuple(self.explicit_local_failure_fields())
        if names[index] == "user_law_failure":
            return self.integrator.law_failure_report()
        report = self.local_failure_report()
        return "the local return map failed" + (f" ({report})" if report else "")

    def compute_lumped_mass(self) -> np.ndarray:
        """Lumped mass from ``sim.Mass``, repeated per displacement component (``nnodes * dim``).

        With an exchange bound, ``sim.Mass`` and the result hold the sums over the ranks.
        """
        if hasattr(self.integrator, "lumped_mass_matrix"):
            self.integrator.lumped_mass_matrix()
        elif hasattr(self.sim, "lumped_mass_matrix"):
            self.sim.lumped_mass_matrix()
        else:
            raise AttributeError(
                "Mechanical operator cannot compute lumped mass: neither the "
                "integrator nor sim object provides lumped_mass_matrix()."
            )

        if not hasattr(self.sim, "Mass") or not hasattr(self.sim.Mass, "to_numpy"):
            raise RuntimeError(
                "Mechanical operator cannot expose lumped mass: sim.Mass is missing "
                "or lacks to_numpy()."
            )

        nodal_mass = np.asarray(self.sim.Mass.to_numpy(), dtype=np.float64).reshape(-1)
        try:
            dim = int(self.sim.Displacement.n)
        except Exception:
            disp_np = np.asarray(self.sim.Displacement.to_numpy())
            dim = int(disp_np.shape[1]) if disp_np.ndim > 1 else 1
        mass = np.repeat(nodal_mass, dim)
        if self._nodes is not None:
            rows = mass.reshape(-1, dim)
            with self._between_exchanges("lumped mass"):
                self._nodes.reduce_to_owners(rows)
                self._nodes.refresh_ghosts(rows)
                self.sim.Mass.from_numpy(np.ascontiguousarray(rows[:, 0]))
        return mass

    def assemble_residual(self, x: Any, state: Any, out_r: Any) -> None:
        """Mechanical residual ``r = f_int - f_ext`` (bulk plus cohesive internal force).

        A rejected Gauss point on the staged finite-strain route raises ``RuntimeError``
        without committing state; the operator stays reusable but ``out_r`` must not be read.
        See lesson L20261112-wb7c.
        """
        self._stats["n_residual_evals"] += 1
        self.sim.Force.fill(0.0)
        if self._abs_scale is not None:
            self._abs_scale.begin()
        if self._nodes is None:
            self.integrator.Calc_Inner_Force()
        else:
            # Before the external loads, which are whole nodal values and not partial sums.
            with self._between_exchanges("residual"):
                self._nodes.refresh(self.sim.Displacement)
                self.integrator.Calc_Inner_Force()
                self._nodes.assemble(self.sim.Force)
        # Cohesive f_int adds into the same sim.Force before the copy.
        if self._cohesive is not None:
            # commit=False: trial residuals (line search, JVP) must not advance the irreversible history.
            self._cohesive.Calc_Inner_Force_Cohesive(
                self.sim.position,
                self.sim.Displacement,
                self.sim.Force,
                self._time_increment,
                commit=False,
            )
        if out_r is not None:
            out_r.copy_from(self.sim.Force)

        if self.bc_context and self.bc_context.loads and HAS_SUBTRACT:
            work_fext = self._work_fext.get()
            if work_fext is not None:
                residual = self.sim.Force if out_r is None else out_r
                self.assemble_external_loads(state, work_fext, add=False)
                subtract_fields(residual, work_fext, residual)
                if self._abs_scale is not None:
                    self._abs_scale.add_abs(work_fext)

    def apply_A(self, v: Any, state: Any, out_y: Any) -> None:
        """Apply tangent stiffness: out_y = K * v.

        With an exchange bound the ghost rows of ``v`` are overwritten and only the owned rows
        of ``out_y`` are complete (:meth:`bind_exchange`).
        """
        self._stats["n_matvec_evals"] += 1
        if self._nodes is None:
            self.integrator.Mat_Vec_Ku(v, out_y)
        else:
            with self._between_exchanges("tangent action"):
                self._nodes.refresh(v)
                self.integrator.Mat_Vec_Ku(v, out_y)
                self._nodes.assemble(out_y)
        if self._cohesive is not None:
            if _cohesive_is_matrix_free(self._cohesive):
                self._cohesive.tangent_matvec_accumulate(v, out_y)
            else:
                _cohesive_matvec_accumulate(
                    self._cohesive.Ktangent,
                    self._cohesive.connectivity,
                    v,
                    out_y,
                    self._cohesive.nnodes,
                )
        if self._tangent_loads():
            self._subtract_load_tangent(v, self.sim, out_y, self._work_Kext.get())

    def update_operator(self, state: Any, policy: dict[str, Any] | None = None) -> None:
        """Reassemble element stiffness ``K = B^T C B`` (plus the cohesive tangent and diagonal).

        Small-strain bulk-only operators skip re-assembly unless ``policy={"force": True}``
        or the bound stiffness field was refilled; a cohesive element always re-assembles
        (its tangent depends on opening/damage), as the dense element matrix or, in its
        matrix-free form, as the per-Gauss-point moduli. A rejected Gauss point raises before any
        bookkeeping changes.

        With an exchange bound and a stiffness field, the ranks first agree (one gather): a
        field refilled on one rank makes every rank assemble.
        """
        force = (policy or {}).get("force", False)
        revision = self.stiffness_revision
        # Tangent loads (rollers) disable the skip: their terms are added after the bulk
        # assembly zeroes GlobalDiag, so they enter once per update.
        tangent_loads = bool(self._tangent_loads())
        if tangent_loads:
            self._refuse_on_ranks("a load with a tangent")
        if (
            self.is_small_strain
            and not force
            and self._cohesive is None
            and not tangent_loads
            and self._tangent_is_current(revision)
        ):
            super().update_operator(state, policy)
            return
        if self._nodes is None:
            self.integrator.Calc_Element_Stiffness()
        else:
            with self._between_exchanges("tangent update"):
                self._nodes.refresh(self.sim.Displacement)
                self.integrator.Calc_Element_Stiffness()
                self._nodes.assemble(self.sim.GlobalDiag)
        if self._cohesive is not None:
            matrix_free = _cohesive_is_matrix_free(self._cohesive)
            if matrix_free:
                self._cohesive.Calc_Tangent_Points_Cohesive(
                    self.sim.position, self.sim.Displacement, self._time_increment
                )
            else:
                self._cohesive.Calc_Element_Stiffness_Cohesive(
                    self.sim.position, self.sim.Displacement, self._time_increment
                )
            global_diag = getattr(self.sim, "GlobalDiag", None)
            if global_diag is not None and hasattr(global_diag, "shape"):
                if matrix_free:
                    self._cohesive.tangent_diag_accumulate(global_diag)
                else:
                    _cohesive_diag_accumulate(
                        self._cohesive.Ktangent,
                        self._cohesive.connectivity,
                        global_diag,
                        self._cohesive.nnodes,
                    )
            if self._positive_preconditioner:
                self._cohesive.Calc_Secant_Points_Cohesive(
                    self.sim.position, self.sim.Displacement, self._time_increment, SECANT_FLOOR
                )
        if tangent_loads:
            self._refresh_load_tangents(self.sim, getattr(self.sim, "GlobalDiag", None))
        # Bumped only once bulk, cohesive and load tangents are all assembled, so a failed
        # assembly does not advertise a new tangent to hp_multigrid.
        self._tangent_revision += 1
        self._tangent_assembled = True
        self._assembled_stiffness_revision = revision
        super().update_operator(state, policy)

    def cohesive_element_tangents(self) -> "tuple[np.ndarray, np.ndarray] | None":
        """Host ``(element tangents, connectivity)`` of the cohesive part of :meth:`apply_A`.

        The tangents of the last :meth:`update_operator`, 3 DOF per node in connectivity order;
        ``None`` without a cohesive element. The matrix-free form is expanded from its moduli.
        """
        coh = self._cohesive
        if coh is None:
            return None
        if _cohesive_is_matrix_free(coh):
            blocks = coh.tangent_element_matrices()
        else:
            blocks = coh.Ktangent.to_numpy()
        return blocks, coh.connectivity.to_numpy()

    def preconditioner_interface_parts(self) -> list:
        """Interface parts of the matrix hp_multigrid is built from, as ``(blocks, conn)`` pairs.

        The cohesive element tangents (secant under ``preconditioner_matrix == "secant"``) and
        the tangent-load node blocks, each when present, as of the last :meth:`update_operator`.
        """
        parts = []
        coh = self._cohesive
        if coh is not None:
            if self._positive_preconditioner:
                parts.append((coh.secant_element_matrices(), coh.connectivity.to_numpy()))
            else:
                parts.append(self.cohesive_element_tangents())
        loads = self.load_tangent_node_blocks()
        if loads is not None:
            parts.append(loads)
        return parts

    @property
    def tangent_revision(self) -> int:
        """Count of real tangent assemblies (the small-strain skip does not bump it); keys hp_multigrid setup."""
        return self._tangent_revision

    @property
    def stiffness_revision(self) -> int | None:
        """Fill counter of the bound per-(element, GP) stiffness field, or ``None``.

        A refill forces the small-strain skip to re-assemble; see lesson L387
        """
        constit = getattr(self.sim, "Constit", None)
        law = getattr(getattr(constit, "StressModel", None), "elastic", None)
        if law is None or not getattr(law, "requires_gp_index", False):
            return None
        return int(getattr(law, "n_fills", 0))

    def _tangent_is_current(self, revision: int | None) -> bool:
        """Whether the last assembly still holds for the stiffness ``revision``, on every rank.

        Assembling exchanges, so the ranks must decide alike. A constant stiffness needs no
        gather: the answer then follows from the calls, which are the same on every rank.
        """
        current = self._tangent_assembled and revision == self._assembled_stiffness_revision
        if self._nodes is None or revision is None:
            return current
        answers = self._nodes.transport.allgather_array(np.array([current], dtype=np.int8))
        return bool(np.all(answers))

    def assemble_block_jacobi(self, D: Any) -> None:
        """Scatter the nodal 3x3 diagonal blocks of the :meth:`apply_A` tangent into ``D``.

        ``D`` is zeroed by the caller (tisolvers' ``BlockJacobiPreconditioner``). Bulk blocks
        come from the integrator; the cohesive and roller blocks of the last
        :meth:`update_operator` are added (in the form ``preconditioner_matrix`` selects),
        since both carry penalty stiffnesses that a bulk-only block would miss. With an exchange
        bound every row of ``D`` holds the sum over the ranks (:meth:`bind_exchange`).
        """
        if self._nodes is not None:
            if self._node_blocks is None:
                raise self._not_on_ranks("block Jacobi without the schedule of nodal blocks")
            with self._between_exchanges("nodal blocks"):
                self.integrator.assemble_block_jacobi(D)
                self._node_blocks.assemble_and_refresh(D)
            return
        self.integrator.assemble_block_jacobi(D)
        coh = self._cohesive
        if coh is not None:
            if self._positive_preconditioner:
                coh.secant_block_diag_accumulate(D)
            elif _cohesive_is_matrix_free(coh):
                coh.tangent_block_diag_accumulate(D)
            else:
                _cohesive_block_diag_accumulate(coh.Ktangent, coh.connectivity, D, coh.nnodes)
        self._add_load_tangent_blocks(D)

    def apply_precond(self, r: Any, state: Any, out_z: Any) -> None:
        """Apply block-Jacobi preconditioner from integrator: z = diag(K)^{-1} * r."""
        self.integrator.Precon_Ku(r, out_z)

    def commit_step(self, state: Any = None) -> None:
        """Commit cohesive history (max_delta / damage) and a Law card's trial values at an accepted step.

        ``state`` must share the operator's mesh; ``None`` falls back to ``self.sim``. The
        history is re-evaluated with the step's time increment (``set_time_increment``).
        see lesson L001
        """
        sim = state if state is not None else self.sim
        if self._cohesive is not None:
            self._cohesive.commit_history(sim.position, sim.Displacement, self._time_increment)
        commit_law = getattr(self.integrator, "commit_law_state", None)
        if callable(commit_law):
            commit_law()

    def committed_history_fields(self) -> tuple[Any, ...]:
        """The fields :meth:`commit_step` overwrites (cohesive ``max_delta``, ``damage`` and the
        committed opening, the committed values of a Law card). A caller that must undo a
        commit saves these."""
        coh = self._cohesive
        fields = () if coh is None else (coh.max_delta, coh.damage, coh.opening_n, coh.opening_s)
        law_fields = getattr(self.integrator, "law_committed_fields", None)
        if callable(law_fields):
            fields += tuple(law_fields())
        return fields


class PhaseFieldOperatorPartial(_PieceExchange, FEOperatorBase):
    """Phase-field integrator (``PF_R``, ``PF_K``, ``Mat_Vec_KPhi``, ``Precon_KPhi``) wrapped as :class:`FEOperatorBase`.

    On one rank's piece of a decomposed mesh, :meth:`bind_exchange` completes the nodal sums
    over the ranks.
    """

    # ``solve_phase_field`` reports the energy change of a box solve through
    # ``energy_reference`` / ``energy_change``.
    reports_energy_change = True
    # It makes a solved field current at the ghosts of a piece (``publish_phase``, ``largest``).
    publishes_phase = True

    def __init__(
        self,
        sim: Any,
        integrator: Any,
        *,
        owned_integrators: tuple[Any, ...] = (),
        ndof: int | None = None,
    ) -> None:
        super().__init__()
        self.sim = sim
        self.integrator = integrator
        self._assembly_integrators = owned_integrators or (integrator,)
        self._ndof = sim.Nnodes if ndof is None else ndof

        self._work_fext = _LazyLikeForce(sim.Force_phi)

    def bind_exchange(self, nodes: Any) -> None:
        """Complete the nodal sums over the ranks through ``nodes``, the piece's tidist schedule
        of scalar node rows (``schedules.nodes(piece, components=())``).

        After this call, on every rank:

        - :meth:`apply_A` overwrites the ghost rows of ``v`` with their owners' values and adds
          the ghost rows of ``out_y`` into their owners;
        - :meth:`update_operator` and :meth:`assemble_residual` do the same with the phase field
          and with the nodal diagonal or the residual;
        - :meth:`publish_phase` overwrites the ghost rows of a solved phase field, which the
          mechanics, the history drive and the energy read;
        - :meth:`energy_change` and :meth:`largest` give the value of the whole mesh.

        The rest is as for :meth:`MechanicalOperatorPartial.bind_exchange`: only the owned rows of
        a residual, a diagonal or an action are complete, the ranks make the same calls in the
        same order, and a rank that raises between the exchanges ends the job. With one rank
        nothing is exchanged. Several phase-field integrators and a compact support are refused.
        """
        if nodes.transport.size() == 1:
            return
        if len(self._assembly_integrators) > 1 or self.integrator._compact_phase:
            raise NotImplementedError(
                "PhaseFieldOperatorPartial runs on several ranks with one phase-field integrator "
                "on the whole mesh only"
            )
        self._nodes = nodes

    def _phase_field(self) -> Any:
        """The nodal damage this driver is bound to."""
        return self.integrator._f_phi

    def publish_phase(self, phi: Any) -> None:
        """Give the ghost rows of ``phi`` their owners' values; nothing on one rank."""
        if self._nodes is not None:
            with self._between_exchanges("phase field"):
                self._nodes.refresh(phi)

    def largest(self, value: float) -> float:
        """The largest ``value`` of all ranks, NaN when one is NaN (a collective when bound)."""
        if self._nodes is None:
            return float(value)
        rows = self._nodes.transport.allgather_array(np.array([value], dtype=np.float64))
        return float(np.max(rows))

    def ndof(self) -> int:
        return self._ndof

    @property
    def requires_converged_history(self) -> bool:
        return len(self._assembly_integrators) > 1

    def trial_state_fields(self) -> dict[str, Any]:
        if not self.requires_converged_history:
            return {}
        return {"force": self._force_field(), "increment": self.integrator._f_dphi}

    def _force_field(self) -> Any:
        """The nodal field this driver's ``PF_R`` assembles into (``sim.Force_phi`` if unbound).

        see lesson L20261107-mbc5
        """
        force = getattr(self.integrator, "_f_force", None)
        return self.sim.Force_phi if force is None else force

    def assemble_residual(self, x: Any, state: Any, out_r: Any) -> None:
        """Phase-field residual ``r = f_int - f_ext`` into this driver's force field, zeroed first.

        The field is the integrator's ``_f_force`` (``sim.Force_phi`` for the spall driver,
        ``sim.Force_phi_shear`` for the coupled shear one); ``PF_R`` accumulates into it.
        """
        self._stats["n_residual_evals"] += 1
        force = self._force_field()
        force.fill(0.0)
        if self._nodes is None:
            for integrator in self._assembly_integrators:
                integrator.PF_R()
        else:
            with self._between_exchanges("phase-field residual"):
                self._nodes.refresh(self._phase_field())
                self.integrator.PF_R()
                self._nodes.assemble(force)
        if out_r is not None:
            out_r.copy_from(force)

        if self.bc_context and self.bc_context.loads and HAS_SUBTRACT:
            work_fext = self._work_fext.get()
            if work_fext is not None:
                self.assemble_external_loads(state, work_fext, add=False)
                subtract_fields(out_r, work_fext, out_r)

    def apply_A(self, v: Any, state: Any, out_y: Any) -> None:
        """Apply phase-field stiffness: out_y = K_phi * v."""
        self._stats["n_matvec_evals"] += 1
        if self._nodes is None:
            self.integrator.Mat_Vec_KPhi(v, out_y)
            return
        with self._between_exchanges("phase-field action"):
            self._nodes.refresh(v)
            self.integrator.Mat_Vec_KPhi(v, out_y)
            self._nodes.assemble(out_y)

    def update_operator(self, state: Any, policy: dict[str, Any] | None = None) -> None:
        """Reassemble phase-field element stiffness matrices."""
        if self._nodes is not None:
            with self._between_exchanges("phase-field stiffness"):
                self._nodes.refresh(self._phase_field())
                self.integrator.PF_K()
                self.integrator.assemble_global_diag()
                self._nodes.assemble(self.integrator._f_gdiag)
            super().update_operator(state, policy)
            return
        if len(self._assembly_integrators) > 1:
            self.integrator._f_kpf.fill(0.0)
        for integrator in self._assembly_integrators:
            integrator.PF_K()
        self.integrator.assemble_global_diag()
        super().update_operator(state, policy)

    def apply_precond(self, r: Any, state: Any, out_z: Any) -> None:
        """Apply diagonal preconditioner: z = diag(K_phi_global)^{-1} * r."""
        self.integrator.Precon_KPhi(r, out_z)

    def update_history(self) -> None:
        """History route: ``H <- max(H0, drive)`` on the integrator's bound history field (device)."""
        for integrator in self._assembly_integrators:
            integrator.update_history()

    def energy_reference(self, phi: Any) -> Any | None:
        """Device copy of ``phi`` for a later :meth:`energy_change`; ``None`` without f64.

        Take it where the model is assembled: the drive of the change is frozen at this field.
        Reads ``phi`` only.
        """
        if not _backend_has_f64():
            return None
        ref = getattr(self, "_energy_ref", None)
        if ref is None or ref.shape != phi.shape or ref.dtype != phi.dtype:
            ref = ti.field(phi.dtype, shape=phi.shape)
            self._energy_ref = ref
            self._energy_out = ti.field(ti.f64, shape=3)
        ref.copy_from(phi)
        return ref

    def energy_change(self, phi_new: Any, reference: Any) -> dict[str, float]:
        """Phase-field energy change ``E(phi_new) - E(reference)``, drive frozen at ``reference``.

        The energy is the one whose gradient ``PF_R`` is (``PFIntegratorBase.PF_dE``), formed
        per Gauss point in f64 from the stored fields. Returns ``change``, ``scale`` (the sum
        of the absolute element energies of the changed elements, the scale of the change's
        round-off) and ``nonfinite`` (elements skipped for a non-finite nodal value). Reads
        the fields only. With an exchange bound the three are summed over the ranks, each of
        which holds its own elements; both fields must be current at the ghosts.
        """
        out = self._energy_out
        out.fill(0.0)
        for integrator in self._assembly_integrators:
            integrator.PF_dE(phi_new, reference, out)
        sums = out.to_numpy()
        if self._nodes is not None:
            # Rank order is the same everywhere, and so are the bits of the sums.
            sums = self._nodes.transport.allgather_array(sums).sum(axis=0)
        change, scale, nonfinite = (float(v) for v in sums)
        return {"change": change, "scale": scale, "nonfinite": int(nonfinite)}


class OwnedForwardEulerPhaseOperator(PhaseFieldOperatorPartial):
    """Assemble one explicit phase channel over its material-owned element spans."""

    def __init__(
        self,
        sim,
        integrators,
        *,
        length_scale,
        diffusion_viscosity,
        capacities,
        reaction_scale,
        trial_failure,
        supported_nodes=None,
    ):
        super().__init__(sim, integrators[0], owned_integrators=integrators)
        self.length_scale = length_scale
        self.diffusion_viscosity = diffusion_viscosity
        self.capacities = capacities
        self.reaction_scale = reaction_scale
        self.trial_failure = trial_failure
        self._supported_nodes = supported_nodes

    @property
    def partial_support(self) -> bool:
        return self._supported_nodes is not None

    @property
    def requires_converged_history(self) -> bool:
        return False

    def trial_state_fields(self) -> dict[str, Any]:
        return {
            "force": self._force_field(),
            "reaction_max": self.integrator._f_reaction_max,
            "phase_failure": self.trial_failure,
            "inversion_count": self.sim.element._detF_inv_count,
        }

    def checkpoint_state_fields(self) -> dict[str, Any]:
        # The last reaction tangent was measured before advancing Phi.
        return {"PF_Reaction_Max": self.integrator._f_reaction_max}

    def lumped_damage_mass(self, *, validate=True):
        """Lump the shared phase capacity from its owner-local coefficients."""
        mass = self.sim.Mass_phi
        mass.fill(0.0)
        for integrator, capacity in zip(self._assembly_integrators, self.capacities, strict=True):
            integrator.accumulate_damage_mass(capacity, mass)
        if validate:
            values = mass.to_numpy()
            if self._supported_nodes is None:
                if not np.all(np.isfinite(values) & (values > 0.0)):
                    raise ValueError(
                        "Shared spall requires finite positive phase mass at every node"
                    )
            else:
                active = values[self._supported_nodes]
                if not np.all(np.isfinite(active) & (active > 0.0)):
                    raise ValueError(
                        "Shared spall requires finite positive capacity on its support"
                    )
                if np.any(values[~self._supported_nodes] != 0.0):
                    raise ValueError("Shared spall capacity must be zero outside its support")


def create_thermal_operator(sim, integrator, mode: str = "partial"):
    """Create a thermal operator; ``mode`` is ``'partial'`` or ``'mf'``."""
    if mode == "partial":
        return ThermalOperatorPartial(sim, integrator)
    elif mode == "mf":
        return ThermalOperatorMatrixFree(sim, integrator)
    else:
        raise ValueError(f"Unknown mode: {mode}. Use 'partial' or 'mf'")
