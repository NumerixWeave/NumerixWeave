"""Mechanical sub-solver ``MechanicalSubSolver`` for quasi-static, explicit and implicit dynamics.

Composed by multi-physics strategies (standalone quasi-static runs use
``QuasiStaticStrategy``); the owning strategy keeps time. Residuals follow
``r = f_int - f_ext``; Newton steps solve ``K du = -r``. Implicit dynamics is
Newmark-beta with all per-iteration state on Taichi fields. The quasi-static step here and
``QuasiStaticStrategy`` are separate implementations that a test checks converge to the same
answer.
"""

import logging
import time
from typing import TYPE_CHECKING, Any

import numpy as np
import taichi as ti

from tifem.Sim_managers.strategies._material_trial import grouped_failure_flags
from tifem.Sim_managers.strategies.base import copy_state_pairs
from tifem.Sim_managers.strategies.sub_solvers._result import SubSolveResult

if TYPE_CHECKING:
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.factories.solver_factory import SolverSet

logger = logging.getLogger(__name__)


# Kernels live at module scope and this module must not use
# ``from __future__ import annotations``: ``ti.template()`` has to resolve at
# decoration time.


@ti.kernel
def _axpy_vec_into(u: ti.template(), scale: ti.f64, du: ti.template()):
    """In place ``u[i] += scale * du[i]``."""
    for i in u:
        u[i] += scale * du[i]


@ti.kernel
def _scale_vec_in_place(v: ti.template(), alpha: ti.f64):
    """In place ``v[i] *= alpha``."""
    for i in v:
        v[i] = alpha * v[i]


@ti.kernel
def _K_eff_add_scaled_mass(
    out: ti.template(),
    alpha: ti.f64,
    m: ti.template(),
    v: ti.template(),
):
    """Add ``alpha * M * v`` to ``out`` (diagonal M); after ``apply_A`` gives ``K_eff v``."""
    for i in out:
        out[i] += alpha * m[i] * v[i]


@ti.kernel
def _add_scaled_mass_delta(
    out: ti.template(),
    alpha: ti.f64,
    m: ti.template(),
    u_curr: ti.template(),
    u_pred: ti.template(),
):
    """Add ``alpha * M * (u_curr - u_pred)`` to ``out``; after the static residual gives ``r_eff``."""
    for i in out:
        out[i] += alpha * m[i] * (u_curr[i] - u_pred[i])


@ti.kernel
def _newmark_predictor_u(
    u_pred: ti.template(),
    u: ti.template(),
    v: ti.template(),
    a: ti.template(),
    dt: ti.f64,
    coeff_a: ti.f64,
):
    """Newmark predictor ``u_pred = u + dt v + coeff_a a``, ``coeff_a = (1 - 2 beta) dt^2 / 2``."""
    for i in u_pred:
        u_pred[i] = u[i] + dt * v[i] + coeff_a * a[i]


@ti.kernel
def _newmark_predictor_v(
    v_pred: ti.template(),
    v: ti.template(),
    a: ti.template(),
    coeff: ti.f64,
):
    """Newmark predictor ``v_pred = v + coeff a``, ``coeff = (1 - gamma) dt``."""
    for i in v_pred:
        v_pred[i] = v[i] + coeff * a[i]


@ti.kernel
def _newmark_corrector_a(
    a_new: ti.template(),
    u_final: ti.template(),
    u_pred: ti.template(),
    coeff: ti.f64,
):
    """Newmark corrector ``a_new = coeff (u_final - u_pred)``, ``coeff = 1 / (beta dt^2)``."""
    for i in a_new:
        a_new[i] = coeff * (u_final[i] - u_pred[i])


@ti.kernel
def _newmark_corrector_v(
    v_new: ti.template(),
    v_pred: ti.template(),
    a_new: ti.template(),
    coeff: ti.f64,
):
    """Newmark corrector ``v_new = v_pred + coeff a_new``, ``coeff = gamma dt``."""
    for i in v_new:
        v_new[i] = v_pred[i] + coeff * a_new[i]


@ti.kernel
def _velocity_driven_dirichlet(
    mask: ti.template(),
    values: ti.template(),
    velocity_mask: ti.template(),
    velocity_values: ti.template(),
    displacement_mask: ti.template(),
    displacement_values: ti.template(),
    u_pred: ti.template(),
    v_pred: ti.template(),
    scale: ti.f64,
):
    """Merge the step's displacement and velocity Dirichlet values into one displacement set.

    A velocity-prescribed DOF gets ``u_pred + scale (v_bar - v_pred)``, ``scale = beta dt /
    gamma``, the displacement whose Newmark corrector returns ``v_bar``. Other DOFs copy the
    displacement constraint (the boundary factory refuses a DOF claimed by both).
    """
    for i in mask:
        for c in ti.static(range(mask.n)):
            if velocity_mask[i][c]:
                mask[i][c] = 1
                values[i][c] = u_pred[i][c] + scale * (velocity_values[i][c] - v_pred[i][c])
            elif displacement_mask[i][c]:
                mask[i][c] = 1
                values[i][c] = displacement_values[i][c]
            else:
                mask[i][c] = 0
                values[i][c] = 0.0


@ti.kernel
def _scaled_mass_delta_norm(
    alpha: ti.f64, m: ti.template(), u_a: ti.template(), u_b: ti.template()
) -> ti.f64:
    """Return ``||alpha * M * (u_a - u_b)||_2`` (diagonal M)."""
    total = ti.cast(0.0, ti.f64)
    for i in m:
        f = alpha * m[i] * (u_a[i] - u_b[i])
        total += ti.cast(f.dot(f), ti.f64)
    return ti.sqrt(total)


@ti.kernel
def _copy_vec_into(dst: ti.template(), src: ti.template()):
    """Copy ``src`` into ``dst`` (same shape)."""
    for i in dst:
        dst[i] = src[i]


def _mechanical_swap_pairs(config: "SimConfig") -> list[tuple[str, str]]:
    """Return old-state pairs relevant to mechanics from the field registry."""
    from tifem.Sim_managers.allocation.field_registry import get_old_state_pairs
    from tifem.Sim_managers.config.predicates import (
        has_finite_strain_plasticity,
        has_plasticity,
        pf_drive_field_names,
        uses_rate_form_eigenstrain_rotation,
    )

    return get_old_state_pairs(
        config.physics,
        has_plasticity=has_plasticity(config),
        has_finite_strain_plasticity=has_finite_strain_plasticity(config),
        pf_drive_fields=pf_drive_field_names(config),
        eigenstrain_rotation=uses_rate_form_eigenstrain_rotation(config),
    )


def _require_residual_solver(nonlinear: Any) -> None:
    """Refuse a nonlinear solver that has no residual interface.

    The Newton loops below drive ``set_residual``; a solver without it (an energy minimiser)
    would otherwise be skipped silently in favour of the linear-solver Newton fallback, which
    stays for solver sets built without a nonlinear solver.
    """
    if nonlinear is not None and not hasattr(nonlinear, "set_residual"):
        raise TypeError(
            f"{type(nonlinear).__name__} has no set_residual; the mechanical sub-solver drives "
            "residual-based Newton solvers only."
        )


class MechanicalSubSolver:
    """One mechanical step per call for the configured ``analysis_type``.

    Explicit dynamics needs the run's ``components`` (constraints, time-dependent BC updaters,
    loads, mesh): its step is the one of ``ExplicitDynamicStrategy`` (``ExplicitDynamicGTNStrategy``
    for GTN damage), held as ``_explicit`` and driven step by step through
    :meth:`advance_explicit`, so the thermo-mechanical stagger advances explicit mechanics, dt
    control included, exactly as a run without the thermal PDE does. With
    ``explicit_damage_step`` the stepper is the strategy class a run without the thermal PDE
    selects for the configuration (``SolveStrategyOrchestrator.mechanics_strategy_class``), so
    phase-field damage, its stagger iteration and element erosion are stepped there too
    (:attr:`advances_phase_field`).
    """

    def __init__(
        self,
        operator: Any,
        solver_set: "SolverSet",
        config: "SimConfig",
        sim: Any,
        *,
        components: Any = None,
        explicit_damage_step: bool = False,
    ) -> None:
        self._operator = operator
        self._explicit_damage_step = explicit_damage_step
        self._solver_set = solver_set
        self._config = config
        self._sim = sim
        self._components = components
        # Explicit dynamics: the explicit strategy that takes each step, and the end time of the
        # last step it took (its BC rates difference the prescribed values at the step ends).
        self._explicit: Any = None
        self._explicit_t_end = 0.0
        # Device flag of the per-step finite-state check of an ungrouped explicit step.
        self._explicit_status: Any = None

        mech = config.physics.mechanics
        self._analysis_type = mech.analysis_type
        self._formulation = mech.formulation
        self._material_flags = (
            grouped_failure_flags(operator) if self._analysis_type == "implicit_dynamic" else ()
        )
        set_flags = getattr(solver_set.nonlinear, "set_residual_failure_flags", None)
        if self._material_flags and callable(set_flags):
            set_flags(self._material_flags)

        mech_solver = config.solver.mechanical
        self._rtol = mech_solver.rtol
        self._atol = mech_solver.atol
        self._maxiter = mech_solver.maxiter

        self._gtn_enabled = (
            config.physics.damage is not None
            and config.physics.damage.enabled
            and config.physics.damage.model == "gtn"
        )

        self._cfl_factor = config.solver.time.cfl_factor
        self._lumped_mass: np.ndarray | None = None

        # Small strain + no plasticity => constant K (no geometric term): QS Newton
        # takes one iteration. has_plasticity is the shared predicate.
        from tifem.Sim_managers.config.predicates import has_plasticity

        self._is_small_strain = mech.formulation == "small_strain"
        self._has_plasticity = has_plasticity(config)
        self._constant_tangent = self._is_small_strain and not self._has_plasticity
        self._tangent_assembled = False

        # Work fields mirroring sim.Displacement: matvec input, Newton du, Newmark
        # predictors, accumulated du, and the Taichi mirror of the lumped mass.
        self._work_v = self._try_alloc_work_field(sim)
        self._work_du = self._try_alloc_work_field(sim)
        self._u_pred_field = self._try_alloc_work_field(sim)
        self._v_pred_field = self._try_alloc_work_field(sim)
        self._du_total_field = self._try_alloc_work_field(sim)
        self._lumped_mass_ti = self._try_alloc_work_field(sim)
        # Last accepted displacement u_n, the alternative Newton start of an implicit step.
        self._u_start_field = self._try_alloc_work_field(sim)
        # Implicit dynamics with velocity Dirichlet entries: the step's merged displacement
        # constraint, allocated at the first step that needs it.
        self._newmark_constraints: Any = None

        # Set by writers of _lumped_mass; the per-step hot path never syncs.
        # Missing mass is an error, never an identity default.
        self._lumped_mass_ti_dirty = False

    @staticmethod
    def _try_alloc_work_field(sim: Any) -> Any | None:
        """Allocate a 3-vector field matching ``sim.Displacement``, or ``None``."""
        try:
            import taichi as ti

            shape = sim.Displacement.shape
            dtype = sim.Displacement.dtype
            return ti.Vector.field(3, dtype=dtype, shape=(shape[0],))
        except Exception:
            return None

    def _eval_residual(self, x_np: np.ndarray) -> np.ndarray:
        """Evaluate the residual at ``x_np`` via ``sim.Force``; return it flat (numpy)."""
        sim = self._sim
        op = self._operator
        sim.Displacement.from_numpy(x_np.reshape(sim.Displacement.to_numpy().shape))
        op.assemble_residual(sim.Displacement, sim, sim.Force)
        return sim.Force.to_numpy().ravel()

    def _eval_matvec(self, v_np: np.ndarray) -> np.ndarray:
        """Evaluate ``K v`` via ``sim.Force``; return it flat (numpy)."""
        sim = self._sim
        op = self._operator
        u_shape = sim.Displacement.to_numpy().shape

        if self._work_v is not None:
            self._work_v.from_numpy(v_np.reshape(u_shape))
            op.apply_A(self._work_v, sim, sim.Force)
        else:
            u_save = sim.Displacement.to_numpy().copy()
            sim.Displacement.from_numpy(v_np.reshape(u_shape))
            op.apply_A(sim.Displacement, sim, sim.Force)
            sim.Displacement.from_numpy(u_save)
        return sim.Force.to_numpy().ravel()

    @property
    def analysis_type(self) -> str:
        return self._analysis_type

    @property
    def advances_time_bcs(self) -> bool:
        """True when the sub-solver evaluates the time-dependent BCs itself (explicit dynamics).

        The explicit step keeps the start-of-step prescribed values for its BC rates, so the
        owner must not evaluate the BC updaters at the step end before calling
        :meth:`advance_explicit`.
        """
        return self._explicit is not None

    @property
    def chooses_explicit_dt(self) -> bool:
        """True when each step takes its dt and end time from the explicit stepper.

        The owner then calls :meth:`advance_explicit` and reads the step's dt and end time from
        the result's ``metadata`` instead of fixing them itself.
        """
        return self._explicit is not None

    @property
    def explicit_stepper(self) -> Any:
        """The explicit strategy that takes each explicit step, or ``None``."""
        return self._explicit

    @property
    def advances_phase_field(self) -> bool:
        """True when the explicit step also advances the phase field (and erosion).

        The stepper is then the explicit phase-field strategy: each step runs its mechanics and
        phase-field stagger, the erosion pass and the history update, and the owner must not
        solve the phase field again.
        """
        from tifem.Sim_managers.strategies.explicit_dynamic_pff import (
            ExplicitDynamicPFFStrategy,
        )

        return isinstance(self._explicit, ExplicitDynamicPFFStrategy)

    @property
    def explicit_erosion(self) -> Any:
        """The stepper's erosion driver (``damage.erosion``), or ``None``."""
        return getattr(self._explicit, "_erosion", None)

    def finalize(self) -> None:
        """Run the explicit stepper's end-of-run hook (stagger report, erosion log)."""
        if self._explicit is not None:
            self._explicit.finalize()

    @property
    def is_small_strain(self) -> bool:
        """True when using linearised kinematics (no geometric stiffness)."""
        return self._is_small_strain

    @property
    def constant_tangent(self) -> bool:
        """True when K is constant (small-strain + linear elastic)."""
        return self._constant_tangent

    def _debug_solver_enabled(self) -> bool:
        """Return True when verbose solver diagnostics are enabled on the sim."""
        sim_dict = getattr(self._sim, "__dict__", {})
        debug_ns = sim_dict.get("debug") if isinstance(sim_dict, dict) else None
        return bool(getattr(debug_ns, "print_solver_diagnostics", False))

    def _emit_live_solver_progress(self, message: str) -> None:
        """Print live progress for long implicit-dynamic debug solves."""
        if not self._debug_solver_enabled():
            return
        step_hint = getattr(self, "_debug_step_hint", None)
        step_label = step_hint if step_hint is not None else "?"
        print(f"[solver live] step {step_label}: {message}", flush=True)

    def _refresh_implicit_tangent(self) -> None:
        """Reassemble the tangent for the next implicit iterate (once if constant).

        See lesson L011.
        """
        op = self._operator
        if not hasattr(op, "update_operator"):
            return
        if self._constant_tangent and self._tangent_assembled:
            return

        policy = {"force": True} if (self._is_small_strain and self._has_plasticity) else None
        if policy is None:
            op.update_operator(state=None)
        else:
            try:
                op.update_operator(state=None, policy=policy)
            except TypeError:
                op.update_operator(state=None)
        self._tangent_assembled = True

    def _get_constraints(self, field: str = "displacement") -> Any | None:
        """Return the active Dirichlet constraint policy for ``field``."""
        bc_ctx = getattr(self._operator, "bc_context", None)
        if bc_ctx is None:
            return None
        if hasattr(bc_ctx, "get_constraints"):
            return bc_ctx.get_constraints(field)
        if field == "displacement":
            return getattr(bc_ctx, "constraints", None)
        field_constraints = getattr(bc_ctx, "field_constraints", None)
        if field_constraints is None:
            return None
        return field_constraints.get(field)

    def _solver_norm(self, field: Any, *solvers: Any) -> float:
        """Return ``||field||_2`` using the first solver exposing ``norm2``."""
        for solver in solvers:
            norm2 = getattr(solver, "norm2", None)
            if callable(norm2):
                return float(norm2(field))
        arr = field.to_numpy() if hasattr(field, "to_numpy") else np.asarray(field)
        return float(np.linalg.norm(arr.ravel()))

    def _implicit_residual_norm(self, solver: Any) -> float:
        if self._material_flags:
            return solver.norm2_checked(self._sim.Force, self._material_flags)
        return self._solver_norm(self._sim.Force, solver)

    def _assemble_implicit_dynamic_residual(
        self,
        *,
        inv_beta_dt2: float,
        mass: Any,
        constraints: Any | None,
    ) -> None:
        """Assemble the effective Newmark residual into ``sim.Force``."""
        sim = self._sim
        op = self._operator

        op.assemble_residual(sim.Displacement, sim, sim.Force)
        _add_scaled_mass_delta(
            sim.Force,
            float(inv_beta_dt2),
            mass,
            sim.Displacement,
            self._u_pred_field,
        )
        if constraints is not None:
            constraints.project_free(sim.Force, sim.Force)

    def _implicit_dynamic_projected_jvp(
        self,
        out: Any,
        v: Any,
        *,
        inv_beta_dt2: float,
        mass: Any,
        constraints: Any | None,
    ) -> None:
        """Apply the effective tangent ``K_eff`` with constraint projection."""
        sim = self._sim
        op = self._operator

        if constraints is not None:
            constraints.project_free(v, v)
        op.apply_A(v, sim, out)
        _K_eff_add_scaled_mass(out, float(inv_beta_dt2), mass, v)
        if constraints is not None:
            constraints.project_free(out, out)

    def _eval_mass_matvec(self, v_np: np.ndarray) -> np.ndarray:
        """Return ``M v`` for the lumped mass (flat numpy)."""
        if self._lumped_mass is not None and self._lumped_mass.size == v_np.size:
            return self._lumped_mass * v_np
        raise RuntimeError(
            "MechanicalSubSolver: no valid operator-computed lumped mass is available "
            "for implicit dynamics. Call initialize() before stepping."
        )

    def _make_K_eff(self, dt: float, beta: float, gamma: float):
        """Return ``v -> K v + M v / (beta dt^2)``, the Newmark effective stiffness (no damping)."""
        inv_beta_dt2 = 1.0 / (beta * dt**2)

        def K_eff(v_np: np.ndarray) -> np.ndarray:
            Kv = self._eval_matvec(v_np)
            Mv = self._eval_mass_matvec(v_np)
            return inv_beta_dt2 * Mv + Kv

        return K_eff

    def _validate_lumped_mass(self, mass: Any, consumer: str) -> np.ndarray:
        """Validate the operator mass vector before a dynamic path can use it."""
        if mass is None:
            raise RuntimeError(
                f"MechanicalSubSolver: operator.compute_lumped_mass() returned None for {consumer}."
            )
        values = np.asarray(mass, dtype=np.float64).reshape(-1)
        expected_size = int(np.asarray(self._sim.Displacement.to_numpy()).size)
        if values.size != expected_size:
            raise RuntimeError(
                "MechanicalSubSolver: operator.compute_lumped_mass() returned "
                f"{values.size} entries, expected {expected_size} displacement DOFs "
                f"for {consumer}."
            )
        if not np.all(np.isfinite(values)):
            raise RuntimeError(
                "MechanicalSubSolver: operator.compute_lumped_mass() returned "
                f"non-finite mass values for {consumer}."
            )
        if not np.all(values > 0.0):
            raise RuntimeError(
                "MechanicalSubSolver: operator.compute_lumped_mass() returned "
                f"non-positive mass values for {consumer}."
            )
        return values

    def _require_operator_lumped_mass(self, consumer: str) -> np.ndarray:
        """Return the operator's validated lumped mass; raise if the operator has none."""
        compute_mass = getattr(self._operator, "compute_lumped_mass", None)
        if not callable(compute_mass):
            raise RuntimeError(
                "MechanicalSubSolver: the mechanical operator must implement "
                f"compute_lumped_mass() before {consumer}; refusing unit mass."
            )
        return self._validate_lumped_mass(compute_mass(), consumer)

    def initialize(self) -> float | None:
        """Prepare the analysis; return the CFL dt for explicit dynamics, else ``None``."""
        if self._analysis_type == "explicit_dynamic":
            return self._initialize_explicit()
        if self._analysis_type == "implicit_dynamic":
            self._initialize_implicit()
        return None

    def _initialize_implicit(self) -> None:
        """Fetch the operator lumped mass and sync its Taichi mirror once."""
        self._lumped_mass = self._require_operator_lumped_mass("implicit dynamics")

        self._lumped_mass_ti_dirty = True
        self._sync_lumped_mass_field()

    def start_implicit(
        self,
        *,
        dt: float,
        velocity: np.ndarray | None = None,
        time_bcs: Any = (),
    ) -> None:
        """Seed the Newmark start state: ``v_0`` and a consistent ``a_0``.

        ``velocity`` (``(nnodes, 3)``, or ``None`` for rest) is written to ``Velocity`` and its
        archived pair. The time-dependent BCs are evaluated at ``t = 0`` and the start
        acceleration is ``a_0 = M^-1 (f_ext(0) - f_int(u_0))`` with the lumped mass, so a body
        loaded at ``t = 0`` does not start from a zero acceleration that the trapezoidal rule
        would carry as an undamped error. On prescribed displacement DOFs ``a_0`` is the
        boundary value's own start acceleration (``bc_start_rates``): zero for constant values
        and linear ramps. On prescribed velocity DOFs ``v_0`` is the prescribed start velocity
        and ``a_0`` its start rate, so the first step continues that history instead of jumping
        to it. Also warns about an inconsistent undamped start
        (``warn_inconsistent_implicit_start``) and a kinked prescribed velocity history
        (``warn_velocity_kinks_implicit``). Call it once after ``initialize`` and before
        the first step.
        """
        from tifem.Sim_managers.strategies._initial_state import (
            apply_start_velocity_constraints,
            prescribed_start_acceleration,
            warn_inconsistent_implicit_start,
            warn_velocity_kinks_implicit,
            write_initial_velocity,
        )

        warn_inconsistent_implicit_start(self._config)
        warn_velocity_kinks_implicit(self._config)

        sim = self._sim
        sim.dt = float(dt)
        if velocity is not None:
            write_initial_velocity(sim, velocity)
        velocity_constraints = self._get_constraints("velocity")
        apply_start_velocity_constraints(velocity_constraints, sim)

        if not hasattr(sim, "Acceleration"):
            return
        time_bcs = list(time_bcs)
        for tbc in time_bcs:
            tbc(0.0)

        self._operator.assemble_residual(sim.Displacement, sim, sim.Force)
        residual = sim.Force.to_numpy()
        mass = np.asarray(self._lumped_mass, dtype=np.float64).reshape(residual.shape)
        acceleration = -residual.astype(np.float64) / mass

        prescribed_start_acceleration(acceleration, self._get_constraints("displacement"), time_bcs)
        prescribed_start_acceleration(acceleration, velocity_constraints, time_bcs, velocity=True)

        sim.Acceleration.from_numpy(acceleration.astype(residual.dtype))

    def start_explicit(self, *, velocity: np.ndarray | None = None) -> None:
        """Seed the central-difference start state from ``velocity`` (``(nnodes, 3)``).

        ``None`` keeps the body at rest. The step is velocity Verlet on whole-step velocities, so
        ``v_0`` goes to ``Velocity`` (and its archived pair) unchanged; the prescribed velocity
        Dirichlet values then overwrite their DOFs (``apply_start_velocity_constraints``, shared
        with ``ExplicitDynamicStrategy``). Last, the explicit stepper seeds the consistent start
        acceleration ``a_0 = M^-1 (f_ext(0) - f_int(u_0))`` from this complete start state, and
        an erosion driver starts its ledger from it
        (``ExplicitDynamicStrategy._complete_start_state``, the call its own ``initialize`` makes
        on a run without the thermal PDE): a free, unloaded body keeps ``a_0 = 0`` and moves by
        exactly ``dt v_0`` in the first step. Call it once after ``initialize`` and before the
        first step.

        see lesson L20261114-yhfv
        """
        from tifem.Sim_managers.strategies._initial_state import (
            apply_start_velocity_constraints,
            write_initial_velocity,
        )

        sim = self._sim
        if velocity is not None:
            write_initial_velocity(sim, velocity)
            acceleration = getattr(sim, "Acceleration", None)
            if acceleration is not None:
                acceleration.fill(0.0)
        apply_start_velocity_constraints(self._get_constraints("velocity"), sim)
        if self._explicit is not None:
            self._explicit._complete_start_state()

    def _sync_lumped_mass_field(self) -> None:
        """Copy ``_lumped_mass`` into the Taichi mirror if marked dirty.

        Raises:
            RuntimeError: mass is missing or its size is not ``3 * nnodes``.
        """
        if self._lumped_mass_ti is None:
            return
        if not self._lumped_mass_ti_dirty:
            return

        nnodes = int(self._lumped_mass_ti.shape[0])
        n_dofs = nnodes * 3
        if self._lumped_mass is None or self._lumped_mass.size != n_dofs:
            actual = None if self._lumped_mass is None else self._lumped_mass.size
            raise RuntimeError(
                "MechanicalSubSolver: operator.compute_lumped_mass() returned "
                f"{actual} entries, expected {n_dofs} displacement DOFs for implicit dynamics."
            )

        m_np = np.asarray(self._lumped_mass, dtype=np.float64).reshape(nnodes, 3)
        self._lumped_mass_ti.from_numpy(m_np)
        self._lumped_mass_ti_dirty = False

    def _set_lumped_mass(self, m_np: np.ndarray) -> None:
        """Set and validate the lumped mass, then sync the Taichi mirror."""
        self._lumped_mass = self._validate_lumped_mass(m_np, "implicit dynamics")
        self._lumped_mass_ti_dirty = True
        self._sync_lumped_mass_field()

    def step(self, t: float, dt: float) -> SubSolveResult:
        """Execute one quasi-static or implicit-dynamic step of size ``dt`` ending at ``t``.

        The GTN failure check runs afterwards. Explicit dynamics goes through
        :meth:`advance_explicit`, whose GTN step runs its own element-failure pass.
        """
        if self._analysis_type == "quasi_static":
            result = self._quasi_static_step(t, dt)
        elif self._analysis_type == "explicit_dynamic":
            raise RuntimeError(
                "MechanicalSubSolver: explicit dynamics chooses its own dt and step end; "
                "call advance_explicit(start, step) instead of step(t, dt)"
            )
        elif self._analysis_type == "implicit_dynamic":
            result = self._implicit_dynamic_step(t, dt)
        else:
            raise ValueError(f"Unknown analysis_type: {self._analysis_type}")

        if self._gtn_enabled and self._explicit is None:
            self._check_element_failure()

        return result

    def swap_state(self) -> None:
        """Copy the mechanics fields to their old-state pairs and commit element history."""
        sim = self._sim
        # The owning strategy archives other physics. See lesson L20261111-t1ah.
        _MECH_FIELDS = {
            "Displacement",
            "Velocity",
            "Stress",
            "Strain",
            "PEEQ",
            "EPrate",
            "El_Temp",
            "EigTemp",
            "EigRot",
            "Stress_eff",
            "W_p_dev",
            "W_p_vol_tensile",
            "psi_vol_eos_full",
            "E_int_eos",
        }
        pairs = [pair for pair in _mechanical_swap_pairs(self._config) if pair[0] in _MECH_FIELDS]
        copy_state_pairs(sim, pairs)

        # Commit trial-only element history (cohesive max_delta/damage).
        commit_step = getattr(self._operator, "commit_step", None)
        if callable(commit_step):
            commit_step(sim)

    def _quasi_static_step(self, t: float, dt: float) -> SubSolveResult:
        """Quasi-static Newton solve (nonlinear solver if configured, else Taichi fallback).

        A constant tangent (small strain, elastic) is assembled once and Newton
        is capped at one iteration.
        """
        op = self._operator
        sim = self._sim
        linear = self._solver_set.linear
        nonlinear = self._solver_set.nonlinear

        if hasattr(op, "apply_bcs"):
            op.apply_bcs(t, dt)

        if self._constant_tangent and self._tangent_assembled:
            logger.debug("small_strain fast path: reusing constant tangent K")
        else:
            if hasattr(op, "update_operator"):
                # Small strain + plasticity: C_ep changes, force reassembly.
                policy = (
                    {"force": True} if (self._is_small_strain and self._has_plasticity) else None
                )
                op.update_operator(state=None, policy=policy)
            self._tangent_assembled = True

        max_newton = 1 if self._constant_tangent else self._maxiter

        _require_residual_solver(nonlinear)
        if nonlinear is not None:
            nonlinear.set_residual(lambda: op.assemble_residual(sim.Displacement, sim, sim.Force))
            nonlinear.set_jacobian_vector_product(lambda out, v: op.apply_A(v, sim, out))
            tol = min(self._rtol, self._atol) if self._atol > 0 else self._rtol
            result_dict = nonlinear.solve(
                sim.Displacement,
                sim.Force,
                max_iters=max_newton,
                tol=tol,
                verbose=False,
            )
            status = result_dict.get("status", "converged")
            converged = status == "converged"
            iterations = result_dict.get("iters", 0)
            residual_norm = result_dict.get("F_norm", 0.0)

            return SubSolveResult(
                converged=converged,
                iterations=iterations,
                residual_norm=float(residual_norm),
                field_change=0.0,
            )

        return self._quasi_static_fallback_taichi(op, sim, linear, max_newton)

    def _quasi_static_fallback_taichi(
        self, op: Any, sim: Any, linear: Any, max_newton: int
    ) -> SubSolveResult:
        """Newton loop entirely on Taichi fields with the linear solver.

        ``sim.Force`` holds ``r = f_int - f_ext``; it is negated in place for
        ``K du = -r`` and ``u += du``. On a max-iter exit the sign is restored.
        """
        if self._work_du is None:
            raise RuntimeError(
                "Quasi-static Taichi fallback requires the work_du field to be "
                "allocated before solving."
            )

        linear.set_operator(lambda out, v: op.apply_A(v, sim, out))

        converged = False
        residual_norm = 0.0
        field_change = 0.0
        n_iters = 0

        for _iteration in range(max_newton):
            n_iters = _iteration + 1

            op.assemble_residual(sim.Displacement, sim, sim.Force)

            # Solver norm2 (pairwise/Kahan) matches the NK path's residual norm.
            residual_norm = linear.norm2(sim.Force)
            if residual_norm < self._atol:
                converged = True
                break

            _scale_vec_in_place(sim.Force, -1.0)

            self._work_du.fill(0)

            linear.solve(
                sim.Force,
                self._work_du,
                self._rtol,
                self._atol,
                self._maxiter,
            )

            _axpy_vec_into(sim.Displacement, 1.0, self._work_du)

        # Max-iter exit leaves sim.Force = -r; restore r.
        if not converged and n_iters > 0:
            _scale_vec_in_place(sim.Force, -1.0)

        # No Newton step was taken if the first residual already met atol.
        if n_iters > 0 and (not converged or n_iters > 1):
            field_change = linear.norm2(self._work_du)

        return SubSolveResult(
            converged=converged,
            iterations=n_iters,
            residual_norm=residual_norm,
            field_change=field_change,
        )

    def _initialize_explicit(self) -> float:
        """Build and initialise the explicit stepper; return its initial stable step.

        The stepper is the strategy a run without the thermal PDE uses: it computes the lumped
        mass, the CFL limit (capped by a numeric ``solver.time.dt``) and the ``t = 0`` velocity
        state, and each step resolves its own dt (deformed-mesh CFL, dt floor, landing on
        prescribed-motion ramp starts and ends and on the end time), applies the prescribed
        displacements and velocities, the follower loads and rigid-wall contacts, retries a
        failed grouped trial as that strategy does and, for GTN, runs one constitutive update
        and the element-failure pass. The owner keeps the clock, output, checkpoints and the
        archive of the state pairs, so the stepper's own checkpoint and element-dump managers
        are dropped and its archive is deferred to the owner (``defer_state_archive``).

        Raises:
            RuntimeError: built without ``components``.
        """
        if self._components is None:
            raise RuntimeError(
                "MechanicalSubSolver: explicit dynamics needs the run's components "
                "(constraints, time-dependent BCs, loads, mesh); pass components=..."
            )
        from tifem.Sim_managers.strategies.explicit_dynamic import ExplicitDynamicStrategy
        from tifem.Sim_managers.strategies.explicit_dynamic_gtn import (
            ExplicitDynamicGTNStrategy,
        )

        if self._explicit_damage_step:
            from tifem.Sim_managers.strategies import SolveStrategyOrchestrator

            cls = SolveStrategyOrchestrator.mechanics_strategy_class(self._config, self._components)
            if not issubclass(cls, ExplicitDynamicStrategy):
                raise RuntimeError(
                    f"MechanicalSubSolver: {cls.__name__} is not an explicit strategy"
                )
        else:
            cls = ExplicitDynamicGTNStrategy if self._gtn_enabled else ExplicitDynamicStrategy
        stepper = cls(self._config, self._components)
        stepper._checkpoint_mgr = None
        stepper._element_dump_mgr = None
        stepper.defer_state_archive = True
        stepper.defer_start_state = True
        stepper.initialize()
        self._explicit = stepper
        self._explicit_t_end = 0.0
        self._lumped_mass = np.asarray(stepper._lumped_mass, dtype=np.float64)
        if stepper._grouped_step_snapshot is None:
            import taichi as ti

            self._explicit_status = ti.field(dtype=ti.i32, shape=())
        return float(stepper._dt_base)

    def advance_explicit(self, start: float, step: int) -> SubSolveResult:
        """Take one explicit step from ``start``; ``step`` is its one-based number.

        The stepper's own ``_step`` resolves the dt (deformed-mesh CFL refreshed every few steps
        by step number, ``ExplicitDtCollapse`` below the dt floor, landing on ramp ends and the
        end time), evaluates the time-dependent BCs at the step end after keeping the start
        values for the BC rates, retries a failed grouped (per-material) trial with a smaller
        dt when ``solver.time.cutback`` allows it (and raises otherwise), and commits the
        trial-only element history; the owner archives the state pairs. The step's dt and end
        time are returned in ``metadata["dt"]`` and ``metadata["time"]``; an explicit
        phase-field stepper's stagger passes are the result's ``iterations`` and its stagger
        residual is in ``metadata["stagger_residual"]``. The step is always accepted
        (``converged``): an unconverged phase-field stagger is resolved by its
        ``on_stagger_failure`` policy inside the step. When the step does not
        start where the last one ended (the first step after a restart), the BCs are first
        evaluated at the step start. An ungrouped step that leaves a nonfinite nodal state
        raises (the grouped trial checks its own state).

        see lesson L20261114-9kdh
        """
        stepper = self._explicit
        if stepper is None:
            raise RuntimeError(
                "MechanicalSubSolver: explicit dynamics stepping before initialize()"
            )
        start = float(start)
        if start != self._explicit_t_end:
            stepper._update_bcs(start)
        stepper._time = start
        stepper._step_count = int(step)

        u_start = self._sim.Displacement.to_numpy()
        result = stepper._step()
        stepper._time = result.time
        self._explicit_t_end = result.time
        if stepper._grouped_step_snapshot is None:
            self._raise_on_nonfinite_nodal_state(int(step), result)
        field_change = float(np.linalg.norm(self._sim.Displacement.to_numpy() - u_start))

        # An explicit phase-field stepper reports its stagger passes and residual.
        iterations = int(result.iterations)
        metadata = {
            "history_rows": [
                {
                    "iter": iterations,
                    "residual_norm": 0.0,
                    "relative_residual": 0.0,
                    "field_change": field_change,
                    "status": "explicit",
                }
            ],
            "analysis_type": "explicit_dynamic",
            "dt": float(result.dt),
            "time": float(result.time),
        }
        for key, value in (result.metadata or {}).items():
            metadata.setdefault(key, value)
        return SubSolveResult(
            converged=True,
            iterations=iterations,
            residual_norm=0.0,
            field_change=field_change,
            metadata=metadata,
        )

    def _raise_on_nonfinite_nodal_state(self, step: int, result: Any) -> None:
        """Raise when the displacement, velocity, acceleration or force of the step is nonfinite.

        One device reduction (``reduce_explicit_nodal_status``) and one scalar read per step.
        An explicit update that has gone unstable spreads NaN through every later step, so
        the run stops at the first one instead of completing on a nonfinite state.
        """
        from tifem.Sim_managers.strategies._explicit_kernels import reduce_explicit_nodal_status
        from tifem.Sim_managers.strategies.base import is_device_field

        sim = self._sim
        fields = tuple(
            getattr(sim, name, None)
            for name in ("Displacement", "Velocity", "Acceleration", "Force")
        )
        if not all(is_device_field(field) for field in fields):
            return
        status = self._explicit_status
        status[None] = 0
        reduce_explicit_nodal_status(*fields, status)
        if int(status[None]) != 0:
            raise RuntimeError(
                f"Explicit step {step} ending at t={result.time:.6g} (dt={result.dt:.6g}) "
                "left a nonfinite nodal displacement, velocity, acceleration or force; the "
                "explicit update has gone unstable."
            )

    def _implicit_dynamic_step(self, t: float, dt: float) -> SubSolveResult:
        """Newmark-beta step with Newton iteration, Taichi-native (no to_numpy in the loop).

        ``beta``/``gamma`` from ``config.solver.newmark``. Predict u, v; solve
        ``r_eff = r_static + M (u - u_pred) / (beta dt^2) = 0`` with
        ``K_eff = K + M / (beta dt^2)``, starting from ``u_pred`` or, in an unresolved stiff
        regime, from ``u_n`` (``_start_from_previous_displacement``); then correct a and v by
        kernels. Velocity Dirichlet values enter as displacement values
        (``_with_velocity_constraints``).
        """
        sim = self._sim
        linear = self._solver_set.linear
        nonlinear = self._solver_set.nonlinear
        newmark = self._config.solver.newmark
        beta = newmark.beta
        gamma = newmark.gamma
        constraints = self._get_constraints("displacement")

        # Rate-aware integrators read Sim.dt inside kernels; set it before any operator call.
        sim.dt = float(dt)

        if beta <= 0.0:
            raise ValueError(
                f"Invalid Newmark beta={beta!r} for implicit dynamics; "
                "beta must be strictly positive (e.g. 0.25 for average acceleration)."
            )

        if (
            self._u_pred_field is None
            or self._v_pred_field is None
            or self._du_total_field is None
            or self._work_du is None
            or self._lumped_mass_ti is None
        ):
            raise RuntimeError(
                "Implicit-dynamic Taichi fallback requires all work fields "
                "(u_pred, v_pred, du_total, work_du, lumped_mass_ti) to be "
                "allocated. Did Taichi init happen before MechanicalSubSolver "
                "construction?"
            )

        # No per-step mass sync: the mirror is kept current by its writers.

        # Newmark predictors; _work_v is a zero buffer when Velocity/Acceleration
        # are absent (minimal sims).
        v_field = sim.Velocity if hasattr(sim, "Velocity") else None
        a_field = sim.Acceleration if hasattr(sim, "Acceleration") else None

        if v_field is None or a_field is None:
            if self._work_v is None:
                raise RuntimeError(
                    "Implicit dynamic step needs _work_v as a zero-buffer when "
                    "sim.Velocity or sim.Acceleration is absent."
                )
            self._work_v.fill(0)
        v_in = v_field if v_field is not None else self._work_v
        a_in = a_field if a_field is not None else self._work_v

        coeff_u = 0.5 * (1.0 - 2.0 * beta) * dt * dt
        _newmark_predictor_u(
            self._u_pred_field, sim.Displacement, v_in, a_in, float(dt), float(coeff_u)
        )
        coeff_v = (1.0 - gamma) * dt
        _newmark_predictor_v(self._v_pred_field, v_in, a_in, float(coeff_v))
        constraints = self._with_velocity_constraints(constraints, beta=beta, gamma=gamma, dt=dt)

        if self._u_start_field is not None:
            _copy_vec_into(self._u_start_field, sim.Displacement)
        _copy_vec_into(sim.Displacement, self._u_pred_field)
        if constraints is not None:
            constraints.apply_state(sim.Displacement, sim)

        self._du_total_field.fill(0)

        inv_beta_dt2 = 1.0 / (beta * dt * dt)
        mass = self._lumped_mass_ti

        _require_residual_solver(nonlinear)
        if nonlinear is not None:
            result = self._implicit_dynamic_step_with_nonlinear(
                nonlinear=nonlinear,
                linear=linear,
                constraints=constraints,
                inv_beta_dt2=inv_beta_dt2,
                mass=mass,
            )
        else:
            if linear is None:
                raise RuntimeError(
                    "Implicit dynamics requires either solver_set.nonlinear "
                    "or solver_set.linear to be configured."
                )
            result = self._implicit_dynamic_step_linear_fallback(
                linear=linear,
                constraints=constraints,
                inv_beta_dt2=inv_beta_dt2,
                mass=mass,
            )

        # Step 4: Newmark correctors (kernels); a before v.
        if constraints is not None:
            constraints.apply_state(sim.Displacement, sim)
        coeff_a = inv_beta_dt2
        if a_field is not None:
            _newmark_corrector_a(a_field, sim.Displacement, self._u_pred_field, float(coeff_a))
        coeff_v_corr = gamma * dt
        if v_field is not None:
            # Without Acceleration, _work_v (still zero) stands in for a_new.
            a_for_v = a_field if a_field is not None else self._work_v
            _newmark_corrector_v(v_field, self._v_pred_field, a_for_v, float(coeff_v_corr))

        return result

    def _with_velocity_constraints(
        self, constraints: Any | None, *, beta: float, gamma: float, dt: float
    ) -> Any | None:
        """Return the displacement constraint of this implicit step, velocity conditions included.

        Call after the Newmark predictors. Without a ``velocity`` constraint, ``constraints`` is
        returned unchanged. Otherwise a velocity-prescribed DOF is held at
        ``u = u_pred + scale (v_bar - v_pred)``, ``scale = beta dt / gamma``, with ``v_bar`` the
        prescribed velocity at the step end: the correctors ``a = (u - u_pred) / (beta dt^2)`` and
        ``v = v_pred + gamma dt a`` then give exactly ``v = v_bar`` and
        ``a = (v_bar - v_pred) / (gamma dt)``, the Newmark acceleration of that velocity history.
        The values depend only on the committed state and ``v_bar``, so a rolled-back step
        recomputes them, and a released velocity condition (cleared mask) frees its DOFs.
        """
        velocity = self._get_constraints("velocity")
        if velocity is None:
            return constraints
        if gamma <= 0.0:
            # The schema refuses this combination; kept for configs built without validation.
            raise ValueError(
                "A velocity Dirichlet condition under implicit dynamics needs "
                "solver.newmark.gamma > 0: with gamma = 0 the step velocity does not depend on "
                "the displacement, so it cannot be prescribed."
            )
        if self._newmark_constraints is None:
            from tifem.bc_loads import DirichletNodesVector

            mask = velocity.mask
            self._newmark_constraints = DirichletNodesVector(
                ti.Vector.field(mask.n, ti.i8, shape=mask.shape),
                ti.Vector.field(mask.n, self._sim.Displacement.dtype, shape=mask.shape),
                name="dirichlet_newmark",
            )
        merged = self._newmark_constraints
        source = velocity if constraints is None else constraints
        _velocity_driven_dirichlet(
            merged.mask,
            merged.xD,
            velocity.mask,
            velocity.xD,
            source.mask,
            source.xD,
            self._u_pred_field,
            self._v_pred_field,
            float(beta * dt / gamma),
        )
        return merged

    def _start_from_previous_displacement(
        self,
        *,
        r_pred_norm: float,
        inv_beta_dt2: float,
        mass: Any,
        constraints: Any | None,
        norm_solver: Any,
        assemble_tangent: Any,
    ) -> float | None:
        """Move the Newton start from the predictor ``u_pred`` to ``u_n`` when that lowers ``r_eff``.

        The predictor ``u_pred = u_n + dt v_n + (1/2 - beta) dt^2 a_n`` assumes ``a_{n+1} = 0``.
        A mode that the step does not resolve (``omega dt >> 1``) and that carries a large
        ``a_n`` makes it a poor start: a load applied at ``t = 0`` (an initial eigenstress, for
        instance) on a light body gives ``a_0 = M^-1 f``, so ``u_pred`` sits ``dt^2 a_0 / 4``
        away while the solution stays near the static displacement; the trapezoidal rule then
        answers with ``a_{n+1} ~ -a_n`` and the same happens every following step. Newton from
        there loses the solution to cancellation, and a return map evaluated at such a strain
        has no useful tangent.

        Call after the tangent and residual at ``u_pred``. Only when the predictor shift is
        nonzero and ``||r_eff(u_pred)||`` exceeds its whole inertia force,
        ``||M (u_pred - u_n)|| / (beta dt^2)`` (the stiffness reaction dominates, i.e. that
        mode is not resolved), the residual is evaluated at ``u_n`` (with the step's Dirichlet
        values). If it is strictly smaller, Newton starts there: the tangent is reassembled at
        ``u_n`` and its residual norm is returned. Otherwise the predictor is evaluated again, which restores the live
        state exactly (the residual is a function of the iterate and the committed state), and
        ``None`` is returned: the step then runs as if no comparison had been made.

        see lesson L20261114-c9s1
        """
        if self._u_start_field is None:
            return None
        sim = self._sim
        shift_norm = _scaled_mass_delta_norm(
            float(inv_beta_dt2), mass, self._u_pred_field, self._u_start_field
        )
        if shift_norm == 0.0 or not r_pred_norm > shift_norm:
            return None

        def evaluate_at(source: Any) -> float:
            _copy_vec_into(sim.Displacement, source)
            if constraints is not None:
                constraints.apply_state(sim.Displacement, sim)
            self._assemble_implicit_dynamic_residual(
                inv_beta_dt2=inv_beta_dt2, mass=mass, constraints=constraints
            )
            return self._implicit_residual_norm(norm_solver)

        r_prev_norm = evaluate_at(self._u_start_field)
        if r_prev_norm < r_pred_norm:
            assemble_tangent()
            return evaluate_at(self._u_start_field)
        evaluate_at(self._u_pred_field)
        return None

    def _implicit_dynamic_step_with_nonlinear(
        self,
        *,
        nonlinear: Any,
        linear: Any,
        constraints: Any | None,
        inv_beta_dt2: float,
        mass: Any,
    ) -> SubSolveResult:
        """Drive implicit dynamics through the configured nonlinear solver."""
        sim = self._sim
        if self._du_total_field is None:
            raise RuntimeError("Implicit-dynamic nonlinear solve requires the du_total work field.")
        history_rows: list[dict[str, float | int | str]] = []

        def assemble_tangent() -> None:
            self._refresh_implicit_tangent()

        def eval_residual() -> None:
            self._assemble_implicit_dynamic_residual(
                inv_beta_dt2=inv_beta_dt2,
                mass=mass,
                constraints=constraints,
            )

        def projected_jvp(out: Any, v: Any) -> None:
            self._implicit_dynamic_projected_jvp(
                out,
                v,
                inv_beta_dt2=inv_beta_dt2,
                mass=mass,
                constraints=constraints,
            )

        norm_solver = nonlinear if hasattr(nonlinear, "norm2") else linear

        assemble_tangent()
        eval_residual()
        r0_norm = self._implicit_residual_norm(norm_solver)
        start_norm = self._start_from_previous_displacement(
            r_pred_norm=r0_norm,
            inv_beta_dt2=inv_beta_dt2,
            mass=mass,
            constraints=constraints,
            norm_solver=norm_solver,
            assemble_tangent=assemble_tangent,
        )
        if start_norm is not None:
            r0_norm = start_norm
        if r0_norm < self._atol:
            history_rows.append(
                {
                    "iter": 1,
                    "residual_norm": float(r0_norm),
                    "relative_residual": 0.0,
                    "field_change": 0.0,
                    "status": "converged_atol",
                }
            )
            self._du_total_field.fill(0)
            return SubSolveResult(
                converged=True,
                iterations=1,
                residual_norm=float(r0_norm),
                field_change=0.0,
                metadata={
                    "history_rows": history_rows,
                    "analysis_type": "implicit_dynamic",
                },
            )

        nonlinear.set_residual(eval_residual)
        nonlinear.set_jacobian_vector_product(projected_jvp)
        if hasattr(nonlinear, "set_tangent_assembler"):
            nonlinear.set_tangent_assembler(assemble_tangent)

        tol = max(self._atol, self._rtol * max(r0_norm, 1.0e-30))
        nonlinear_dict = getattr(nonlinear, "__dict__", {})
        had_instance_step = "step" in nonlinear_dict
        original_instance_step = nonlinear_dict.get("step")
        original_bound_step = getattr(nonlinear, "step", None)
        wrapped_step_installed = False

        if callable(original_bound_step):

            def wrapped_step(x, F, iter_idx: int = 0, step_idx: int = 0):
                step_no = iter_idx + 1
                F_norm_old = self._solver_norm(F, norm_solver)
                self._emit_live_solver_progress(
                    "mechanical iter "
                    f"{step_no:02d}: entering nonlinear.step residual={F_norm_old:.6e}"
                )
                step_t0 = time.perf_counter()
                diags = original_bound_step(x, F, iter_idx=iter_idx, step_idx=step_idx)
                wall_s = time.perf_counter() - step_t0
                diags_get = getattr(diags, "get", lambda *_args, **_kwargs: float("nan"))
                F_norm_new = float(diags_get("F_norm", self._solver_norm(F, norm_solver)))
                alpha = float(diags_get("alpha", 1.0))
                delta = getattr(nonlinear, "delta", None)
                delta_norm = (
                    self._solver_norm(delta, norm_solver) if delta is not None else float("nan")
                )
                field_change = abs(alpha) * delta_norm if np.isfinite(delta_norm) else float("nan")
                relative_residual = F_norm_new / max(r0_norm, 1.0e-30) if r0_norm > 0.0 else 0.0
                history_rows.append(
                    {
                        "iter": step_no,
                        "residual_norm": F_norm_new,
                        "relative_residual": float(relative_residual),
                        "field_change": float(field_change),
                        "status": "continue",
                        "linear_wall_s": float(wall_s),
                        "linear_iters": int(diags_get("krylov_iters", 0)),
                        "linear_exit_flag": str(diags_get("krylov_info", "nan")),
                    }
                )
                self._emit_live_solver_progress(
                    "mechanical iter "
                    f"{step_no:02d}: nonlinear.step done wall_s={wall_s:.3f} "
                    f"residual={F_norm_new:.6e} du={field_change:.6e}"
                )
                return diags

            nonlinear.step = wrapped_step
            wrapped_step_installed = True

        try:
            result = nonlinear.solve(
                sim.Displacement,
                sim.Force,
                max_iters=self._maxiter,
                tol=tol,
                verbose=False,
            )
        finally:
            if wrapped_step_installed:
                if had_instance_step:
                    nonlinear.step = original_instance_step
                else:
                    try:
                        delattr(nonlinear, "step")
                    except AttributeError:
                        pass

        if constraints is not None:
            constraints.apply_state(sim.Displacement, sim)
        eval_residual()

        if isinstance(result, dict):
            status = str(result.get("status", "max_iters"))
            iterations = int(result.get("iters", 0))
        else:
            status = "converged" if bool(getattr(result, "converged", False)) else "max_iters"
            iterations = int(getattr(result, "iterations", 0))

        residual_norm = self._implicit_residual_norm(norm_solver)

        _copy_vec_into(self._du_total_field, sim.Displacement)
        _axpy_vec_into(self._du_total_field, -1.0, self._u_pred_field)
        field_change = self._solver_norm(self._du_total_field, norm_solver)

        if history_rows:
            history_rows[-1]["status"] = status
            history_rows[-1]["residual_norm"] = float(residual_norm)
            history_rows[-1]["relative_residual"] = (
                float(residual_norm / max(r0_norm, 1.0e-30)) if r0_norm > 0.0 else 0.0
            )
            history_rows[-1]["field_change"] = float(field_change)
        else:
            history_rows.append(
                {
                    "iter": max(iterations, 1),
                    "residual_norm": float(residual_norm),
                    "relative_residual": (
                        float(residual_norm / max(r0_norm, 1.0e-30)) if r0_norm > 0.0 else 0.0
                    ),
                    "field_change": float(field_change),
                    "status": status,
                }
            )

        return SubSolveResult(
            converged=status == "converged",
            iterations=iterations,
            residual_norm=float(residual_norm),
            field_change=float(field_change),
            metadata={
                "history_rows": history_rows,
                "analysis_type": "implicit_dynamic",
                "status": status,
            },
        )

    def _implicit_dynamic_step_linear_fallback(
        self,
        *,
        linear: Any,
        constraints: Any | None,
        inv_beta_dt2: float,
        mass: Any,
    ) -> SubSolveResult:
        """Fallback implicit-dynamic Newton loop driven by the linear solver."""
        sim = self._sim
        if self._work_du is None or self._du_total_field is None:
            raise RuntimeError(
                "Implicit-dynamic linear fallback requires work_du and du_total fields."
            )

        linear.set_operator(
            lambda out, v: self._implicit_dynamic_projected_jvp(
                out,
                v,
                inv_beta_dt2=inv_beta_dt2,
                mass=mass,
                constraints=constraints,
            )
        )

        converged = False
        residual_norm = 0.0
        r0_norm: float | None = None
        n_iters = 0
        history_rows: list[dict[str, float | int | str]] = []

        for _iteration in range(self._maxiter):
            n_iters = _iteration + 1

            self._refresh_implicit_tangent()
            self._assemble_implicit_dynamic_residual(
                inv_beta_dt2=inv_beta_dt2,
                mass=mass,
                constraints=constraints,
            )

            residual_norm = self._implicit_residual_norm(linear)
            if r0_norm is None:
                start_norm = self._start_from_previous_displacement(
                    r_pred_norm=residual_norm,
                    inv_beta_dt2=inv_beta_dt2,
                    mass=mass,
                    constraints=constraints,
                    norm_solver=linear,
                    assemble_tangent=self._refresh_implicit_tangent,
                )
                if start_norm is not None:
                    residual_norm = start_norm
                r0_norm = residual_norm
            relative_residual = residual_norm / max(r0_norm, 1.0e-30) if r0_norm > 0.0 else 0.0
            if residual_norm < self._atol:
                history_rows.append(
                    {
                        "iter": n_iters,
                        "residual_norm": float(residual_norm),
                        "relative_residual": float(relative_residual),
                        "field_change": 0.0,
                        "status": "converged_atol",
                    }
                )
                converged = True
                break
            if r0_norm > 0.0 and residual_norm < self._rtol * r0_norm:
                history_rows.append(
                    {
                        "iter": n_iters,
                        "residual_norm": float(residual_norm),
                        "relative_residual": float(relative_residual),
                        "field_change": 0.0,
                        "status": "converged_rtol",
                    }
                )
                converged = True
                break

            _scale_vec_in_place(sim.Force, -1.0)
            self._work_du.fill(0)
            if constraints is not None:
                constraints.project_free(self._work_du, self._work_du)
            self._emit_live_solver_progress(
                f"mechanical iter {n_iters:02d}: entering linear.solve residual={residual_norm:.6e}"
            )
            linear_t0 = time.perf_counter()
            linear.solve(
                sim.Force,
                self._work_du,
                self._rtol,
                self._atol,
                self._maxiter,
            )
            linear_wall_s = time.perf_counter() - linear_t0
            if constraints is not None:
                constraints.project_free(self._work_du, self._work_du)
            du_norm = self._solver_norm(self._work_du, linear)
            self._emit_live_solver_progress(
                "mechanical iter "
                f"{n_iters:02d}: linear.solve done wall_s={linear_wall_s:.3f} "
                f"du={du_norm:.6e}"
            )
            history_rows.append(
                {
                    "iter": n_iters,
                    "residual_norm": float(residual_norm),
                    "relative_residual": float(relative_residual),
                    "field_change": float(du_norm),
                    "status": "continue",
                    "linear_wall_s": float(linear_wall_s),
                }
            )

            _axpy_vec_into(self._du_total_field, 1.0, self._work_du)
            _axpy_vec_into(sim.Displacement, 1.0, self._work_du)
            if constraints is not None:
                constraints.apply_state(sim.Displacement, sim)

        if not converged and n_iters > 0:
            _scale_vec_in_place(sim.Force, -1.0)

        field_change = self._solver_norm(self._du_total_field, linear)

        return SubSolveResult(
            converged=converged,
            iterations=n_iters,
            residual_norm=residual_norm,
            field_change=field_change,
            metadata={
                "history_rows": history_rows,
                "analysis_type": "implicit_dynamic",
            },
        )

    def _check_element_failure(self) -> None:
        """Flag GPs whose void fraction exceeds GTN ``ff`` and deactivate their elements."""
        sim = self._sim
        if not hasattr(sim, "VoidFraction"):
            return

        gtn_params = None
        for mat in self._config.materials:
            if mat.GTN is not None:
                gtn_params = mat.GTN
                break

        if gtn_params is None:
            return

        vf = sim.VoidFraction.to_numpy()
        failed_mask = vf > gtn_params.ff

        if np.any(failed_mask):
            n_failed = int(np.sum(failed_mask))
            logger.info(
                "GTN: %d elements/GPs exceeded failure void fraction ff=%.4f",
                n_failed,
                gtn_params.ff,
            )

            if hasattr(sim, "ElementActive"):
                active = sim.ElementActive.to_numpy()
                active[failed_mask] = 0
                sim.ElementActive.from_numpy(active)
