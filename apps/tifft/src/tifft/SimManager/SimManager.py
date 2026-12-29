"""FFT-Galerkin load stepper (de Geus et al., Algorithm 1).

Frozen-damage small-strain elasticity takes one tisolvers Krylov solve; all other mechanics use
``tisolvers.NewtonKrylov`` (Armijo line search, Krylov inner solve) on ``G(sigma) = -b_mech``.
The app owns only residual/operator wiring (INV-IMP-4).
"""

import warnings

import numpy as np
import taichi as ti

from tisolvers.utils import native_field
from tisolvers.utils.snode_trees import finalize_tree


@ti.data_oriented
class SimManager:
    """Load stepper over one ``SimData``; ``mechanical_mode`` is "linear", "newton" or "fixed_point".

    ``fixed_point`` replaces the Krylov/Newton solve by ``fixed_point_solve()``, a callable the
    owner installs before the first step; it returns diagnostics in the
    :meth:`_record_mechanical_diagnostics` layout. Snapshot, restore and recording stay here.

    ``solver`` is the tisolvers inner Krylov solver, required by ``step``; ``sim_data.Mech_LHS`` must be
    the two-arg ``(out, v)`` adapter that ``SimDataBridge`` installs. ``tol_newton`` is the outer
    residual tolerance; the ``nk_*`` knobs are forwarded to ``NewtonKrylov`` (defaults: constant
    forcing ``1e-8``, ``krylov_maxiter=max_cg``).

    On x slabs (``sim_data.slab``) ``step`` is a collective of the linear and the newton mode. The
    linear mode takes a ``solver`` that reduces over the ranks (a tisolvers ``space``). The newton
    mode takes ``nk_inner`` instead, the arguments ``method``, ``krylov_restart``,
    ``krylov_restart_max`` and ``space`` of ``NewtonKrylov``, which has to build its inner solver
    itself there. The tangent product reads the constitutive state of the last residual
    evaluation; on slabs that is the state of the base iterate also for the retry after a rejected
    line search, while a serial run keeps that of the last trial. Every norm and decision of a step
    has the same value on every rank, and a local constitutive update that fails on one rank rejects
    the increment on all of them, before any rank commits history.
    """

    def __init__(
        self,
        sim_data,
        solver=None,
        tol_newton=1e-5,
        tol_cg=1e-8,
        max_newton=100,
        max_cg=500,
        mechanical_mode="newton",
        linear_solve_kwargs=None,
        nk_line_search=True,
        nk_armijo_c1=1e-4,
        nk_armijo_rho=0.5,
        nk_armijo_c1_adapt=False,
        nk_eta_choice="constant",
        nk_eta_constant=1e-8,
        nk_krylov_maxiter=None,
        nk_inner=None,
    ):
        # _correction lives on its own FieldsBuilder so SimData's SNode tree is sealed first.
        self.sim_data = sim_data
        self.solver = solver
        self.tol_newton = tol_newton
        self.tol_cg = tol_cg
        self.max_newton = max_newton
        self.max_cg = max_cg
        if mechanical_mode not in ("linear", "newton", "fixed_point"):
            raise ValueError(
                "SimManager mechanical_mode must be the resolved value "
                f"'linear', 'newton' or 'fixed_point'; got {mechanical_mode!r}."
            )
        if getattr(sim_data, "slab", None) is None:
            if nk_inner is not None:
                raise ValueError("SimManager takes nk_inner on x slabs only")
        elif mechanical_mode == "fixed_point":
            raise NotImplementedError("mechanical_mode='fixed_point' is not available on x slabs")
        elif (mechanical_mode == "newton") != (nk_inner is not None):
            raise ValueError(
                f"SimManager on x slabs: mechanical_mode={mechanical_mode!r} needs "
                f"{'nk_inner' if mechanical_mode == 'newton' else 'a solver, not nk_inner'}"
            )
        self.mechanical_mode = mechanical_mode
        self.fixed_point_solve = None
        self.linear_solve_kwargs = dict(linear_solve_kwargs or {})
        self.nk_line_search = bool(nk_line_search)
        self.nk_armijo_c1 = nk_armijo_c1
        self.nk_armijo_rho = nk_armijo_rho
        self.nk_armijo_c1_adapt = bool(nk_armijo_c1_adapt)
        self.nk_eta_choice = nk_eta_choice
        self.nk_eta_constant = nk_eta_constant
        self.nk_krylov_maxiter = nk_krylov_maxiter
        self.nk_inner = None if nk_inner is None else dict(nk_inner)

        self.ndim = sim_data.ndim
        self.dims = sim_data.dims
        self._converged = False

        # correction kept separate from b_mech: solvers assume rhs and output do not alias
        self._correction = ti.Matrix.field(self.ndim, self.ndim, dtype=sim_data.default_fp)
        self._strain_step_start = ti.Matrix.field(self.ndim, self.ndim, dtype=sim_data.default_fp)
        self._strain_nr_step_start = ti.Matrix.field(
            self.ndim, self.ndim, dtype=sim_data.default_fp
        )
        _correction_builder = ti.FieldsBuilder()
        _correction_builder.dense(sim_data.axis, self.dims).place(
            self._correction, self._strain_step_start, self._strain_nr_step_start
        )
        self._correction_snode = finalize_tree(_correction_builder)
        # built lazily, after the bridge installs the two-arg operator adapter
        self._nk = None
        self._nk_F = None  # residual field driven to 0

    def step(self, applied_strain, dt, *, reequilibrate=False, commit_plastic_state=True):
        """Execute one load increment with macro strain increment ``applied_strain`` (3x3) and time ``dt``.

        ``reequilibrate`` solves even for a zero increment (fixed-load re-equilibration after damage).
        ``commit_plastic_state=False`` keeps the small-strain start-of-increment state pinned across the
        staggers of one bridge-owned load step (see lesson L136).
        Returns whether the normalized true-residual gate passed.
        """
        applied_strain = np.asarray(applied_strain, dtype=np.float64)
        sd = self.sim_data
        sd.set_time_increment(dt)
        if (
            sd.has_plastic_small_strain
            or sd.has_plastic_finite_strain
            or getattr(sd, "has_composite_finite", False)
        ):
            sd.local_constitutive_failed[None] = 0

        if applied_strain.shape != (self.ndim, self.ndim):
            raise ValueError(
                f"applied_strain must be ({self.ndim},{self.ndim}), got {applied_strain.shape}"
            )

        strain_inc_norm = np.linalg.norm(applied_strain)
        if strain_inc_norm < 1e-30 and not reequilibrate:
            self._record_mechanical_diagnostics(
                {
                    "converged": True,
                    "status": "converged",
                    "mechanical_mode": self.mechanical_mode,
                    "operator_applications": 0,
                    "krylov_iterations": 0,
                    "newton_iterations": 0,
                    "krylov_info": 0,
                    "initial_true_residual": 0.0,
                    "final_true_residual": 0.0,
                    "relative_true_residual": 0.0,
                    "residual_threshold": 0.0,
                    "residual_reference_scale": 0.0,
                    "residual_reference_source": "zero_increment",
                }
            )
            return True

        # INV-IMP-4: an inner tisolvers solver is required.
        if self.solver is None and self.nk_inner is None:
            raise ValueError(
                "SimManager.step requires an inner linear solver. Construct "
                "SimManager(sim_data, solver=<tisolvers linear solver>) — the "
                "SimDataBridge wires a tisolvers MINRES/CG automatically. The "
                "in-app Neumann fixed-point fallback was removed (INV-IMP-4: "
                "apps consume solvers from tisolvers, never hand-roll them)."
            )

        if self.mechanical_mode == "newton":
            self._ensure_nk()
        if self.mechanical_mode == "fixed_point" and self.fixed_point_solve is None:
            raise RuntimeError("mechanical_mode='fixed_point' needs fixed_point_solve installed")

        # Snapshot, then apply the macro increment (zero for re-equilibration, lesson L134).
        self._copy_matrix_field(self._strain_step_start, sd.strain)
        if sd.staggered:
            self._copy_matrix_field(self._strain_nr_step_start, sd.strain_nr)
        self._apply_macro_strain(applied_strain)
        ti.sync()

        self._operator_applications_current = 0
        try:
            if self.mechanical_mode == "linear":
                diagnostics = self._solve_linear_equilibrium()
            elif self.mechanical_mode == "fixed_point":
                diagnostics = self.fixed_point_solve()
            else:
                diagnostics = self._solve_newton_equilibrium(
                    commit_plastic_state=commit_plastic_state
                )
        except BaseException:
            self._restore_step_iterate()
            raise

        converged = bool(diagnostics["converged"])
        status = str(diagnostics["status"])
        if not converged:
            self._restore_step_iterate()
        self._record_mechanical_diagnostics(diagnostics)
        if not converged:
            warnings.warn(
                f"Mechanical {self.mechanical_mode} solve did not converge "
                f"(status={status}, ‖F‖={self._last_residual:.3e}, "
                f"threshold={self._last_residual_threshold:.3e}).",
                RuntimeWarning,
                stacklevel=2,
            )
        return converged

    def run(self, n_steps, loading_fn, dt):
        """Run ``n_steps`` increments ``loading_fn(step) -> 3x3``; return per-step convergence."""
        convergence = []
        for step_idx in range(n_steps):
            applied_strain = loading_fn(step_idx)
            conv = self.step(applied_strain, dt)
            convergence.append(conv)
        return convergence

    def _solve_linear_equilibrium(self):
        """Solve the frozen-damage equilibrium ``G:[g(phi) C:delta_eps] = b_mech`` once.

        The true projected stress residual is evaluated before and after; the Krylov residual is diagnostic.
        """
        sd = self.sim_data
        if sd.staggered:
            self._sync_staggered_state()
        sd.Mech_RHS(capture_stress_norm=True)
        initial_residual = self._field_norm(sd.b_mech)

        rtol = float(self.linear_solve_kwargs.get("rtol", self.tol_cg))
        reference_scale, reference_source = self._mechanical_reference_scale(initial_residual)
        atol = self._absolute_residual_tolerance(reference_scale)
        maxiter = int(self.linear_solve_kwargs.get("maxiter", self.max_cg))
        threshold = max(atol, rtol * reference_scale)

        self.solver.set_operator(self._apply_mechanical_operator)
        self.solver.zero_fields(self._correction)
        preconditioner = getattr(self, "mechanical_preconditioner", None)
        precond_kwargs = {}
        if preconditioner is not None:
            preconditioner.assemble()
            precond_kwargs["precond"] = preconditioner
        info, iterations, recursive_residual = self.solver.solve(
            sd.b_mech,
            self._correction,
            rtol=rtol,
            atol=atol,
            maxiter=maxiter,
            **precond_kwargs,
        )
        gmres_work = getattr(self.solver, "last_solve_diagnostics", None)
        self._accept_linear_correction(sd.strain, self._correction)

        if sd.staggered:
            self._sync_staggered_state()
        sd.Mech_RHS()
        final_residual = self._field_norm(sd.b_mech)
        relative_residual = self._relative_residual(final_residual, initial_residual)
        # The gate is the true residual against ``threshold`` (relative to the stress norm). The
        # Krylov solver stops on its own residual against rtol * ||b_mech||, which is stricter
        # whenever ||b_mech|| is below the stress norm, so a solve can reach its iteration cap
        # (info 1) on a state that already passes the gate; such a state is accepted. A breakdown
        # (info 2) or an invalid setup (info -1) is never accepted.
        converged = int(info) in (0, 1) and final_residual <= threshold
        return {
            "converged": converged,
            "status": "converged" if converged else f"krylov_info_{int(info)}",
            "mechanical_mode": "linear",
            "operator_applications": int(self._operator_applications_current),
            "krylov_iterations": int(iterations),
            "newton_iterations": 0,
            "krylov_info": int(info),
            "initial_true_residual": float(initial_residual),
            "final_true_residual": float(final_residual),
            "relative_true_residual": float(relative_residual),
            "residual_threshold": float(threshold),
            "residual_reference_scale": float(reference_scale),
            "residual_reference_source": reference_source,
            "recursive_residual": float(recursive_residual),
            "gmres_work": None if gmres_work is None else dict(gmres_work),
        }

    def _solve_newton_equilibrium(self, *, commit_plastic_state):
        """Run the existing library NewtonKrylov equilibrium route."""
        sd = self.sim_data

        # normalize rtol against a true residual norm (fake Newton objects in tests skip this)
        if self._nk_F is None:
            initial_residual = float("nan")
            threshold = float(self.tol_newton)
            reference_scale = float("nan")
            reference_source = "legacy_absolute_tolerance"
        else:
            self._nk_residual(capture_stress_norm=True)
            initial_residual = self._field_norm(self._nk_F)
            rtol = float(self.linear_solve_kwargs.get("rtol", self.tol_newton))
            reference_scale, reference_source = self._mechanical_reference_scale(initial_residual)
            atol = self._absolute_residual_tolerance(reference_scale)
            threshold = max(atol, rtol * reference_scale)

        res = self._nk.solve(
            sd.strain,
            self._nk_F,
            max_iters=self.max_newton,
            tol=threshold,
        )
        status = str(res["status"])
        converged = status == "converged"
        if converged and (
            sd.has_plastic_small_strain
            or sd.has_plastic_finite_strain
            or getattr(sd, "has_composite_finite", False)
        ):
            # refresh stress/state/tangent at the final iterate before commit
            if sd.staggered:
                self._sync_staggered_state()
                ti.sync()
            sd.refresh_final_mechanical_constitutive()
            ti.sync()
            converged = not self._local_update_failed()
            if not converged:
                status = "local_constitutive_failed"
            elif sd.has_plastic_small_strain and commit_plastic_state:
                sd.commit_small_strain_state()
                ti.sync()

        final_residual = float(res["F_norm"])
        relative_residual = self._relative_residual(final_residual, initial_residual)
        return {
            "converged": converged,
            "status": status,
            "mechanical_mode": "newton",
            "operator_applications": int(self._operator_applications_current),
            "krylov_iterations": int(res.get("total_krylov_iters", 0)),
            "newton_iterations": int(res["iters"]),
            "krylov_info": 0 if converged else 1,
            "initial_true_residual": float(initial_residual),
            "final_true_residual": final_residual,
            "relative_true_residual": float(relative_residual),
            "residual_threshold": float(threshold),
            "residual_reference_scale": float(reference_scale),
            "residual_reference_source": reference_source,
            "gmres_work": res.get("linear_work"),
        }

    def _local_update_failed(self):
        """Whether a constitutive update failed in the last stress evaluation, on any rank."""
        failed = self.sim_data.local_constitutive_failed[None]
        slab = getattr(self.sim_data, "slab", None)
        if slab is not None:
            (failed,) = slab.max(failed)
        return failed != 0

    def _absolute_residual_tolerance(self, residual_scale):
        """Return explicit ``atol`` or a dtype-aware roundoff floor."""
        configured = self.linear_solve_kwargs.get("atol")
        if configured is not None:
            return float(configured)
        precision = (
            np.finfo(np.float64).eps
            if self.sim_data.default_fp is ti.f64
            else np.finfo(np.float32).eps
        )
        return 100.0 * precision * max(float(residual_scale), np.finfo(np.float64).tiny)

    def _mechanical_reference_scale(self, initial_residual):
        """Use the stress-field L2 norm for the projected-equilibrium gate."""
        stress_norm = float(getattr(self.sim_data, "_last_mechanical_stress_l2", 0.0))
        if np.isfinite(stress_norm) and stress_norm >= float(initial_residual):
            return stress_norm, "stress_l2"
        return max(float(initial_residual), 0.0), "initial_residual_l2"

    @staticmethod
    def _relative_residual(final_residual, initial_residual):
        if not np.isfinite(initial_residual):
            return float("nan")
        if initial_residual > 0.0:
            return final_residual / initial_residual
        return 0.0 if final_residual == 0.0 else float("inf")

    def _apply_mechanical_operator(self, out, vector):
        """Count and apply one matrix-free mechanical operator action."""
        self._operator_applications_current += 1
        self.sim_data.Mech_LHS(out, vector)

    @ti.kernel
    def _accept_linear_correction(self, strain: ti.template(), correction: ti.template()):
        """Apply ``strain += correction`` without a host reduction/sync."""
        for I in ti.grouped(strain):
            strain[I] += correction[I]

    def _restore_step_iterate(self):
        """Restore both active strain carriers to the pre-step snapshot."""
        sd = self.sim_data
        self._copy_matrix_field(sd.strain, self._strain_step_start)
        if sd.staggered:
            self._copy_matrix_field(sd.strain_nr, self._strain_nr_step_start)
        ti.sync()

    def _record_mechanical_diagnostics(self, diagnostics):
        """Store the mechanical diagnostics (with legacy aliases)."""
        self._converged = bool(diagnostics["converged"])
        self._last_mechanical_mode = str(diagnostics["mechanical_mode"])
        self._last_operator_applications = int(diagnostics["operator_applications"])
        self._last_krylov_iters = int(diagnostics["krylov_iterations"])
        self._last_newton_iters = int(diagnostics["newton_iterations"])
        self._last_initial_true_residual = float(diagnostics["initial_true_residual"])
        self._last_final_true_residual = float(diagnostics["final_true_residual"])
        self._last_relative_true_residual = float(diagnostics["relative_true_residual"])
        self._last_residual_threshold = float(diagnostics["residual_threshold"])
        self._last_residual_reference_scale = float(
            diagnostics.get("residual_reference_scale", float("nan"))
        )
        self._last_residual_reference_source = str(
            diagnostics.get("residual_reference_source", "unknown")
        )
        self._last_krylov_info = int(diagnostics["krylov_info"])
        gmres_work = diagnostics.get("gmres_work")
        self._last_gmres_work = None if gmres_work is None else dict(gmres_work)
        self._last_residual = self._last_final_true_residual

    def _ensure_nk(self):
        """Lazily build the ``NewtonKrylov`` driver once the bridge adapter and SNode trees are in place.

        Constant tight forcing by default: loose inexact-Newton directions stall on the plastic operator.
        On x slabs the first call is a collective, so a rank without room for the workspace raises on
        every rank.
        """
        if self._nk is not None:
            return
        slab = getattr(self.sim_data, "slab", None)
        if slab is None:
            self._build_nk()
        else:
            slab.build("the Newton solver", self._build_nk)

    def _build_nk(self):
        from tisolvers.nonlinear.newton_krylov import NewtonKrylov
        from tisolvers.utils.layout import Layout

        layout = Layout(ndim=self.ndim, dims=tuple(self.dims), kind="matrix", mat_dim=self.ndim)
        nk = NewtonKrylov(
            layout,
            dtype=self.sim_data.default_fp,
            jac_vec_product=self._apply_mechanical_operator,
            line_search=self.nk_line_search,
            armijo_c1=self.nk_armijo_c1,
            armijo_rho=self.nk_armijo_rho,
            armijo_c1_adapt=self.nk_armijo_c1_adapt,
            eta_choice=self.nk_eta_choice,
            eta_constant=self.nk_eta_constant,
            krylov_maxiter=(
                self.max_cg if self.nk_krylov_maxiter is None else self.nk_krylov_maxiter
            ),
            preconditioner=getattr(self, "mechanical_preconditioner", None),
            **(
                {"linear_solver": self.solver}
                if self.nk_inner is None
                else {**self.nk_inner, "reevaluate_before_retry": True}
            ),
        )
        self._nk_F = nk.build_field("nk_residual")
        nk.place_fields(self._nk_F)
        nk.finalize()
        if self.nk_inner is not None:
            nk.linear_solver.finalize()  # its basis too, while a failure still reaches every rank
        nk.set_residual(self._nk_residual)
        self._nk = nk

    def _nk_residual(self, *, capture_stress_norm: bool = False):
        """``NewtonKrylov`` residual ``F := G(P) = -b_mech`` at the current trial strain."""
        sd = self.sim_data
        if sd.staggered:
            self._sync_staggered_state()
            ti.sync()
        sd.Mech_RHS(capture_stress_norm=capture_stress_norm)
        ti.sync()
        self._neg_into(self._nk_F, sd.b_mech)

    @ti.kernel
    def _neg_into(self, dst: ti.template(), src: ti.template()):
        """``dst = -src`` over the grid (b_mech = -G(P) → residual F = G(P))."""
        for I in ti.grouped(dst):
            dst[I] = -src[I]

    def _copy_matrix_field(self, dst, src):
        """Copy a grid matrix field on the device (exact; same grid, element shape and dtype)."""
        native_field.copy(dst, src)

    def _apply_macro_strain(self, applied_strain):
        """Apply macroscopic strain increment ΔF̄ to the strain field."""
        eps_nd = ti.ndarray(dtype=self.sim_data.default_fp, shape=(self.ndim, self.ndim))
        np_dtype = np.float32 if self.sim_data.default_fp == ti.f32 else np.float64
        eps_nd.from_numpy(np.asarray(applied_strain, dtype=np_dtype))
        self._apply_macro_strain_kernel(self.sim_data.strain, eps_nd)

    @ti.kernel
    def _apply_macro_strain_kernel(self, strain: ti.template(), eps_np: ti.types.ndarray()):
        """Broadcast macroscopic strain increment to every grid point."""
        # local read-modify-write, no `strain[I][i, j] +=`: see lesson L502
        for I in ti.grouped(strain):
            e = strain[I]
            for i, j in ti.static(ti.ndrange(self.ndim, self.ndim)):
                e[i, j] += eps_np[i, j]
            strain[I] = e

    def _sync_staggered_state(self):
        """Copy strain -> strain_nr; staggered stress kernels read strain_nr."""
        self._copy_strain_to_strain_nr(self.sim_data.strain, self.sim_data.strain_nr)

    @ti.kernel
    def _copy_strain_to_strain_nr(self, strain: ti.template(), strain_nr: ti.template()):
        for I in ti.grouped(strain):
            strain_nr[I] = strain[I]

    def _update_strain_from_correction(self):
        """Update strain += _correction (solver output) and return ‖_correction‖."""
        norm_sq = self._add_field_to_strain_kernel(self.sim_data.strain, self._correction)
        return np.sqrt(norm_sq)

    @ti.kernel
    def _add_field_to_strain_kernel(
        self, strain: ti.template(), correction: ti.template()
    ) -> float:
        """Add correction field to strain and return ‖correction‖²."""
        norm_sq = 0.0
        for I in ti.grouped(strain):
            delta = correction[I]
            strain[I] += delta
            for i, j in ti.static(ti.ndrange(self.ndim, self.ndim)):
                norm_sq += delta[i, j] ** 2
        return norm_sq

    @ti.kernel
    def _field_norm_kernel(self, field: ti.template()) -> float:
        """Compute squared L2 norm of a matrix field."""
        norm_sq = 0.0
        for I in ti.grouped(field):
            for i, j in ti.static(ti.ndrange(self.ndim, self.ndim)):
                norm_sq += field[I][i, j] ** 2
        return norm_sq

    def _field_norm(self, field):
        """Return the L2 norm of a matrix field, over the whole grid also on x slabs."""
        square = self._field_norm_kernel(field)
        slab = getattr(self.sim_data, "slab", None)
        if slab is not None:
            (square,) = slab.sum(square)
        return np.sqrt(square)
