"""Adapters wrapping the mechanical, phase-field and thermal integrators as :class:`FEOperatorBase`.

Entry points: :class:`MechanicalOperatorPartial`, :class:`PhaseFieldOperatorPartial`,
:class:`ThermalOperatorPartial`, :func:`create_thermal_operator`. Residuals follow
``r = f_int - f_ext``; work buffers are preallocated at construction.
"""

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
    through the cohesive element's own ``connectivity``; the stored tangent is symmetrised.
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


class MechanicalOperatorPartial(FEOperatorBase):
    """Mechanical integrator wrapped as :class:`FEOperatorBase` (residual, matvec, stiffness updates).

    ``formulation`` is ``"total_lagrangian"`` or ``"small_strain"`` (constant linear-elastic
    tangent, assembled once). It is stored unvalidated: the integrator and the factories
    reject unimplemented values, a direct caller here is unguarded.
    """

    def __init__(self, sim: Any, integrator: Any, formulation: str = "total_lagrangian") -> None:
        super().__init__()
        self.sim = sim
        self.integrator = integrator
        self._ndof = sim.Nnodes
        self._formulation = formulation
        self._tangent_assembled = False
        # Stiffness-field revision at the last tangent assembly (see _stiffness_revision).
        self._assembled_stiffness_revision: int | None = None
        self._tangent_revision = 0

        # External-load buffer, built on the first residual with loads (None for MagicMock sims).
        self._work_fext = _LazyLikeForce(sim.Force)

        self._cohesive = _resolve_cohesive_element(sim)
        self._abs_scale: ResidualAbsScale | None = None

    def enable_residual_scale(self) -> bool:
        """Scatter ``|f^e|`` with the force; not with a cohesive element or an integrator without it."""
        if self._abs_scale is not None:
            return True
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
        """Device fields a failed local return writes, if the law has them.

        ``return_map_failure`` is the law's flag; ``EVP_Uni`` also counts the failed returns and
        keeps their largest relative residual. An implicit strategy resets these fields at the
        start of each trial and reads the flag with the residual norm, failing the step when it
        is set, as it does for the per-material flags of a grouped operator. The flag comes
        first, so a failure is reported under its name.
        """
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
        which restores these fields."""
        fields = self.trial_state_fields()
        if "return_map_failure_count" not in fields:
            return ""
        count = int(fields["return_map_failure_count"][None])
        residual = float(fields["return_map_failure_residual"][None])
        return (
            f"{count} local return(s) did not converge, largest relative residual "
            f"|g|/flow = {residual:.3e}"
        )

    def explicit_local_failure_fields(self) -> dict[str, Any]:
        """Device fields an ungrouped explicit step reads after its stress update.

        The ``EVP_Uni`` return-map fields (``trial_state_fields``), or the ``GTN_Uni``
        rate-tangent flag, set when its Picard or ``newton_sbar`` corrector ends above its
        tolerance (the law's ``simulation_failed_flag`` is left out, see ``_local_return_law``).
        """
        fields = self.trial_state_fields()
        law = getattr(self.integrator, "_constit", None)
        flag = getattr(law, "rate_tangent_nonconv_flag", None)
        if not fields and isinstance(flag, ScalarField):
            # The largest |Phi| is written only at a failure; listed so the step resets it.
            fields = {
                "rate_tangent_failure": flag,
                "rate_tangent_worst_phi": law.rate_tangent_worst_phi,
            }
        return fields

    def explicit_local_failure_report(self, index: int) -> str:
        """Describe the failure of flag ``index`` of ``explicit_local_failure_fields``."""
        names = tuple(self.explicit_local_failure_fields())
        if names[index] == "rate_tangent_failure":
            law = self.integrator._constit
            return (
                "the GTN rate-tangent corrector did not converge (largest |Phi| = "
                f"{float(law.rate_tangent_worst_phi[None]):.3e}, tol = "
                f"{float(law.rate_tangent_nonconv_tol[None]):.3e})"
            )
        report = self.local_failure_report()
        return "the local return map failed" + (f" ({report})" if report else "")

    def compute_lumped_mass(self) -> np.ndarray:
        """Nodal lumped mass from ``sim.Mass`` repeated per displacement component (length ``nnodes * dim``)."""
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
        return np.repeat(nodal_mass, dim)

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
        self.integrator.Calc_Inner_Force()
        # Cohesive f_int adds into the same sim.Force before the copy; dt = 0.0 (inert viscosity hook).
        if self._cohesive is not None:
            # commit=False: trial residuals (line search, JVP) must not advance the irreversible history.
            self._cohesive.Calc_Inner_Force_Cohesive(
                self.sim.position, self.sim.Displacement, self.sim.Force, 0.0, commit=False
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
        """Apply tangent stiffness: out_y = K * v."""
        self._stats["n_matvec_evals"] += 1
        self.integrator.Mat_Vec_Ku(v, out_y)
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

    def update_operator(self, state: Any, policy: dict[str, Any] | None = None) -> None:
        """Reassemble element stiffness ``K = B^T C B`` (plus the cohesive tangent and diagonal).

        Small-strain bulk-only operators skip re-assembly unless ``policy={"force": True}``
        or the bound stiffness field was refilled; a cohesive element always re-assembles
        (its tangent depends on opening/damage), as the dense element matrix or, in its
        matrix-free form, as the per-Gauss-point moduli. A rejected Gauss point raises before any
        bookkeeping changes.
        """
        force = (policy or {}).get("force", False)
        revision = self._stiffness_revision()
        if (
            self.is_small_strain
            and self._tangent_assembled
            and not force
            and self._cohesive is None
            and revision == self._assembled_stiffness_revision
        ):
            super().update_operator(state, policy)
            return
        self.integrator.Calc_Element_Stiffness()
        self._tangent_revision += 1
        if self._cohesive is not None:
            matrix_free = _cohesive_is_matrix_free(self._cohesive)
            if matrix_free:
                self._cohesive.Calc_Tangent_Points_Cohesive(
                    self.sim.position, self.sim.Displacement, 0.0
                )
            else:
                self._cohesive.Calc_Element_Stiffness_Cohesive(
                    self.sim.position, self.sim.Displacement, 0.0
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
        self._tangent_assembled = True
        self._assembled_stiffness_revision = revision
        super().update_operator(state, policy)

    @property
    def tangent_revision(self) -> int:
        """Count of real tangent assemblies (the small-strain skip does not bump it); keys hp_multigrid setup."""
        return self._tangent_revision

    def _stiffness_revision(self) -> int | None:
        """Fill counter of the bound per-(element, GP) stiffness field, or ``None``.

        A refill forces the small-strain skip to re-assemble; see lesson L387
        """
        constit = getattr(self.sim, "Constit", None)
        law = getattr(getattr(constit, "StressModel", None), "elastic", None)
        if law is None or not getattr(law, "requires_gp_index", False):
            return None
        return int(getattr(law, "n_fills", 0))

    def apply_precond(self, r: Any, state: Any, out_z: Any) -> None:
        """Apply block-Jacobi preconditioner from integrator: z = diag(K)^{-1} * r."""
        self.integrator.Precon_Ku(r, out_z)

    def commit_step(self, state: Any = None) -> None:
        """Commit cohesive history (max_delta / damage) at an accepted load step; no-op without a cohesive element.

        ``state`` must share the operator's mesh; ``None`` falls back to ``self.sim``.
        see lesson L001
        """
        sim = state if state is not None else self.sim
        if self._cohesive is not None:
            self._cohesive.commit_history(sim.position, sim.Displacement, 0.0)


class PhaseFieldOperatorPartial(FEOperatorBase):
    """Phase-field integrator (``PF_R``, ``PF_K``, ``Mat_Vec_KPhi``, ``Precon_KPhi``) wrapped as :class:`FEOperatorBase`."""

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
        for integrator in self._assembly_integrators:
            integrator.PF_R()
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
        self.integrator.Mat_Vec_KPhi(v, out_y)

    def update_operator(self, state: Any, policy: dict[str, Any] | None = None) -> None:
        """Reassemble phase-field element stiffness matrices."""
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
