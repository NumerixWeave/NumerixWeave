"""Matrix-free generalized-alpha family of time integrators on Taichi fields.

``TimeIntegratorBase`` plus Newmark (average / linear acceleration), HHT-alpha,
generalized-alpha and central-difference schemes; the ``model`` object supplies
the FE operator actions.
"""
# No ``from __future__ import annotations``: it breaks Taichi kernel annotations.

from collections.abc import Sequence

import numpy as np
import taichi as ti

from tisolvers.utils import native_field

BLOCK_DIM: int = 256


@ti.data_oriented
class TimeIntegratorBase:
    """Generalized-alpha base integrator; FE operator actions come from ``model``.

    Fixed DOF indices are cached at construction; call ``rebuild_bc_indices()``
    after changing ``dof_manager.is_fixed``.
    """

    def __init__(
        self,
        model,
        dof_manager,
        dt: float,
        *,
        dtype=ti.f64,
    ):
        self.model = model
        self.dof = dof_manager
        self.dt = float(dt)
        self.t = 0.0
        self.dtype = dtype

        self.ndof = int(dof_manager.ndof)
        if self.ndof <= 0:
            raise ValueError("dof_manager.ndof must be positive")

        self.u_n = ti.field(dtype=dtype, shape=self.ndof)
        self.v_n = ti.field(dtype=dtype, shape=self.ndof)
        self.a_n = ti.field(dtype=dtype, shape=self.ndof)

        self.u_np1 = ti.field(dtype=dtype, shape=self.ndof)
        self.v_np1 = ti.field(dtype=dtype, shape=self.ndof)
        self.a_np1 = ti.field(dtype=dtype, shape=self.ndof)

        self.du = ti.field(dtype=dtype, shape=self.ndof)
        self.rhs = ti.field(dtype=dtype, shape=self.ndof)
        self.r = ti.field(dtype=dtype, shape=self.ndof)
        self.tmp0 = ti.field(dtype=dtype, shape=self.ndof)
        self.tmp1 = ti.field(dtype=dtype, shape=self.ndof)

        self.tmp_u_hat = ti.field(dtype=dtype, shape=self.ndof)
        self.tmp_v_hat = ti.field(dtype=dtype, shape=self.ndof)
        self.tmp_a_hat = ti.field(dtype=dtype, shape=self.ndof)

        if not hasattr(dof_manager, "is_fixed") or not hasattr(dof_manager, "u_prescribed"):
            raise AttributeError(
                "dof_manager must expose 'is_fixed' and 'u_prescribed' Taichi fields"
            )
        self.is_fixed = dof_manager.is_fixed
        self.u_bc = dof_manager.u_prescribed

        self.mass_diag = getattr(
            dof_manager,
            "mass",
            getattr(dof_manager, "lumped_mass", None),
        )
        self.mass_inv = getattr(
            dof_manager,
            "mass_inv",
            getattr(dof_manager, "lumped_mass_inv", None),
        )

        self.alpha_m = 0.0
        self.alpha_f = 0.0
        self.beta = 0.25
        self.gamma = 0.5

        self.cM = 0.0
        self.cD = 0.0
        self.cK = 0.0

        # Loop only over fixed DOFs in BC kernels (no warp divergence).
        self._build_fixed_dof_indices()

        self.set_scheme_params()
        self.precompute_step_constants()

    def _build_fixed_dof_indices(self):
        """Cache the fixed-DOF index list used by the BC kernels."""
        is_fixed_np = self.is_fixed.to_numpy()

        fixed_indices = np.where(is_fixed_np != 0)[0].astype(np.int32)

        self.num_fixed_dofs = len(fixed_indices)

        if self.num_fixed_dofs > 0:
            self.fixed_dof_indices = ti.field(dtype=ti.i32, shape=self.num_fixed_dofs)
            self.fixed_dof_indices.from_numpy(fixed_indices)
        else:
            # Dummy 1-entry field: Taichi cannot allocate a zero-size field.
            self.fixed_dof_indices = ti.field(dtype=ti.i32, shape=1)

    def rebuild_bc_indices(self):
        """Rebuild the fixed-DOF index list; required after any change to ``is_fixed``."""
        self._build_fixed_dof_indices()

    def set_scheme_params(self):
        """Override in derived classes to set alpha/beta/gamma."""

    def needs_solve(self) -> bool:
        return True

    def set_initial_state(
        self,
        u0: Sequence[float],
        v0: Sequence[float] | None = None,
        a0: Sequence[float] | None = None,
    ):
        """Populate state buffers from numpy/python arrays."""

        def _as_numpy(values: Sequence[float], name: str) -> np.ndarray:
            arr = np.asarray(values, dtype=np.float64)
            if arr.size != self.ndof:
                raise ValueError(f"{name} must have size {self.ndof}")
            return arr

        u_arr = _as_numpy(u0, "u0")
        v_arr = _as_numpy(v0 if v0 is not None else np.zeros_like(u_arr), "v0")
        a_arr = _as_numpy(a0 if a0 is not None else np.zeros_like(u_arr), "a0")

        self.u_n.from_numpy(u_arr)
        self.v_n.from_numpy(v_arr)
        self.a_n.from_numpy(a_arr)
        self.u_np1.from_numpy(u_arr)
        self.v_np1.from_numpy(v_arr)
        self.a_np1.from_numpy(a_arr)

        self.enforce_dirichlet(self.u_n, self.v_n, self.a_n)

    def step(self, dt: float | None = None):
        if dt is not None:
            self.dt = float(dt)
        self.precompute_step_constants()

        self.predictor()
        self.build_effective_rhs()

        if self.needs_solve():
            self.solve_for_du()
            self.apply_du_to_u()
        else:
            self.explicit_update()

        self.update_kinematics()
        self.enforce_dirichlet(self.u_np1, self.v_np1, self.a_np1)
        self.commit()

    def predictor(self):
        self._newmark_predict(self.dt, self.beta, self.gamma)

    def explicit_update(self):
        raise NotImplementedError("explicit_update only implemented by explicit schemes")

    def precompute_step_constants(self):
        if self.beta <= 0.0:
            raise ValueError("beta must be positive for implicit schemes")
        dt = self.dt
        self.cM = (1.0 - self.alpha_m) / (self.beta * dt * dt)
        self.cD = self.gamma * (1.0 - self.alpha_f) / (self.beta * dt)
        self.cK = 1.0 - self.alpha_f

    def build_effective_rhs(self):
        if not hasattr(self.model, "compute_external_force"):
            raise AttributeError("model must implement compute_external_force")
        if not hasattr(self.model, "compute_internal_force"):
            raise AttributeError("model must implement compute_internal_force")

        t_hat = self.t + (1.0 - self.alpha_f) * self.dt
        self.model.compute_external_force(t_hat, self.tmp0)
        self.compute_alpha_states()
        self.model.compute_internal_force(self.tmp_u_hat, self.tmp_v_hat, self.tmp1)
        self._sub(self.tmp0, self.tmp1, self.tmp0)
        self.assemble_rhs_from_known_parts()
        self.apply_dirichlet_to_rhs(self.rhs)

    def compute_alpha_states(self):
        self._alpha_mix_states()

    def assemble_rhs_from_known_parts(self):
        self._assemble_rhs_kernel()

    def solve_for_du(self):
        raise NotImplementedError("Provide a solver (CG/GMRES) in derived classes")

    def apply_du_to_u(self):
        native_field.axpy(1.0, self.du, self.u_np1)
        self.enforce_dirichlet_u(self.u_np1)

    def update_kinematics(self):
        self._newmark_update(self.dt, self.beta, self.gamma)

    def commit(self):
        self._swap_states()
        self.t += self.dt

    def apply_Keff(self, x, out, *, use_fused: bool = True):
        """Apply ``out = K_eff x = cM M x + cD D x + cK K x`` matrix-free, BC-projected.

        ``use_fused=False`` runs the separate-kernel reference path.
        """
        if not hasattr(self.model, "apply_M") or not hasattr(self.model, "apply_K_tangent"):
            raise AttributeError("model must implement apply_M and apply_K_tangent")

        has_damping = hasattr(self.model, "apply_D")

        self.model.apply_M(x, self.tmp0)
        if has_damping:
            self.model.apply_D(x, self.tmp1)
        else:
            native_field.fill(self.tmp1, 0.0)
        self.model.apply_K_tangent(x, self.r, self.tmp_u_hat, self.tmp_v_hat)

        if use_fused:
            self._fused_Keff_combine(
                self.tmp0,
                self.tmp1,
                self.r,
                out,
                self.cM,
                self.cD,
                self.cK,
                has_damping=has_damping,
            )
            # BC projection kept separate to avoid branch divergence.
            self.apply_dirichlet_to_operator_result(out)
        else:
            self._scale(self.tmp0, self.cM, self.tmp0)
            if has_damping:
                self._scale(self.tmp1, self.cD, self.tmp1)
                self._add(self.tmp0, self.tmp1, self.tmp0)
            self._scale(self.r, self.cK, self.r)
            self._add(self.tmp0, self.r, out)
            self.apply_dirichlet_to_operator_result(out)

    def enforce_dirichlet(self, u, v, a):
        self.enforce_dirichlet_u(u)
        self.enforce_dirichlet_v(v)
        self.enforce_dirichlet_a(a)

    def compute_rayleigh_damping(
        self,
        v: ti.Field,
        out: ti.Field,
        alpha_M: float,
        alpha_K: float,
    ):
        """Compute Rayleigh damping ``out = alpha_M M v + alpha_K K v`` matrix-free.

        Units: ``alpha_M`` [1/s], ``alpha_K`` [s]; damping ratio
        ``xi(omega) = alpha_M/(2 omega) + alpha_K omega/2``. ``K`` is the tangent
        at the step-n state.
        """
        if not hasattr(self.model, "apply_M"):
            raise AttributeError("model must implement apply_M for Rayleigh damping")
        if not hasattr(self.model, "apply_K_tangent") and alpha_K != 0.0:
            raise AttributeError(
                "model must implement apply_K_tangent for stiffness-proportional damping"
            )

        self.model.apply_M(v, self.tmp0)

        if alpha_K != 0.0:
            self.model.apply_K_tangent(v, self.tmp1, self.u_n, self.v_n)
            self._rayleigh_combine(self.tmp0, self.tmp1, out, alpha_M, alpha_K)
        else:
            self._scale(self.tmp0, alpha_M, out)

    @ti.kernel
    def _rayleigh_combine(
        self,
        M_v: ti.template(),
        K_v: ti.template(),
        out: ti.template(),
        alpha_M: ti.f64,
        alpha_K: ti.f64,
    ):
        """Compute ``out = alpha_M * M_v + alpha_K * K_v``."""
        ti.loop_config(block_dim=BLOCK_DIM)
        for i in out:
            out[i] = alpha_M * M_v[i] + alpha_K * K_v[i]

    def apply_dirichlet_to_rhs(self, rhs):
        self._project_dirichlet_rhs(rhs)

    def apply_dirichlet_to_operator_result(self, vec):
        self._project_dirichlet_operator(vec)

    @ti.func
    def _bc_project_value(self, i: ti.i32, val: ti.f64) -> ti.f64:
        """Return 0.0 if DOF i is fixed, otherwise return val."""
        return 0.0 if self.is_fixed[i] != 0 else val

    @ti.func
    def _bc_apply_prescribed(self, i: ti.i32, val: ti.f64) -> ti.f64:
        """Return prescribed BC value if DOF i is fixed, otherwise return val."""
        return self.u_bc[i] if self.is_fixed[i] != 0 else val

    @ti.kernel
    def _newmark_predict(self, dt: ti.f64, beta: ti.f64, gamma: ti.f64):
        ti.loop_config(block_dim=BLOCK_DIM)
        for i in self.u_n:
            self.u_np1[i] = (
                self.u_n[i] + dt * self.v_n[i] + 0.5 * dt * dt * (1.0 - 2.0 * beta) * self.a_n[i]
            )
            self.v_np1[i] = self.v_n[i] + dt * (1.0 - gamma) * self.a_n[i]
            self.a_np1[i] = self.a_n[i]

    @ti.kernel
    def _alpha_mix_states(self):
        ti.loop_config(block_dim=BLOCK_DIM)
        af = ti.f64(self.alpha_f)
        am = ti.f64(self.alpha_m)
        for i in self.u_n:
            self.tmp_u_hat[i] = (1.0 - af) * self.u_np1[i] + af * self.u_n[i]
            self.tmp_v_hat[i] = (1.0 - af) * self.v_np1[i] + af * self.v_n[i]
            self.tmp_a_hat[i] = (1.0 - am) * self.a_np1[i] + am * self.a_n[i]

    @ti.kernel
    def _assemble_rhs_kernel(self):
        ti.loop_config(block_dim=BLOCK_DIM)
        for i in self.rhs:
            self.rhs[i] = self.tmp0[i]

    @ti.kernel
    def _newmark_update(self, dt: ti.f64, beta: ti.f64, gamma: ti.f64):
        ti.loop_config(block_dim=BLOCK_DIM)
        for i in self.u_n:
            du = self.u_np1[i] - self.u_n[i]
            self.a_np1[i] = (du - dt * self.v_n[i]) / (beta * dt * dt) - (
                0.5 / beta - 1.0
            ) * self.a_n[i]
            self.v_np1[i] = self.v_n[i] + dt * ((1.0 - gamma) * self.a_n[i] + gamma * self.a_np1[i])

    @ti.kernel
    def enforce_dirichlet_u(self, u: ti.template()):
        """Set ``u = u_bc`` at fixed DOFs."""
        ti.loop_config(block_dim=BLOCK_DIM)
        for idx in range(self.num_fixed_dofs):
            i = self.fixed_dof_indices[idx]
            u[i] = self.u_bc[i]

    @ti.kernel
    def enforce_dirichlet_v(self, v: ti.template()):
        """Set ``v = 0`` at fixed DOFs."""
        ti.loop_config(block_dim=BLOCK_DIM)
        for idx in range(self.num_fixed_dofs):
            i = self.fixed_dof_indices[idx]
            v[i] = 0.0

    @ti.kernel
    def enforce_dirichlet_a(self, a: ti.template()):
        """Set ``a = 0`` at fixed DOFs."""
        ti.loop_config(block_dim=BLOCK_DIM)
        for idx in range(self.num_fixed_dofs):
            i = self.fixed_dof_indices[idx]
            a[i] = 0.0

    @ti.kernel
    def _swap_states(self):
        ti.loop_config(block_dim=BLOCK_DIM)
        for i in self.u_n:
            self.u_n[i] = self.u_np1[i]
            self.v_n[i] = self.v_np1[i]
            self.a_n[i] = self.a_np1[i]

    @ti.kernel
    def _add(self, a: ti.template(), b: ti.template(), out: ti.template()):
        ti.loop_config(block_dim=BLOCK_DIM)
        for i in out:
            out[i] = a[i] + b[i]

    @ti.kernel
    def _sub(self, a: ti.template(), b: ti.template(), out: ti.template()):
        ti.loop_config(block_dim=BLOCK_DIM)
        for i in out:
            out[i] = a[i] - b[i]

    @ti.kernel
    def _scale(self, a: ti.template(), s: ti.f64, out: ti.template()):
        ti.loop_config(block_dim=BLOCK_DIM)
        for i in out:
            out[i] = s * a[i]

    @ti.kernel
    def _axpy(self, y: ti.template(), a: ti.f64, x: ti.template()):
        # Not native_field.axpy: for an f32 y this rounds the f64 product a * x[i] to f32,
        # where the adapter multiplies by a rounded to f32. The two agree only when a is
        # representable in f32 (apply_du_to_u's a = 1 uses the adapter); dt**2 is not.
        ti.loop_config(block_dim=BLOCK_DIM)
        for i in y:
            y[i] += a * x[i]

    @ti.kernel
    def _project_dirichlet_rhs(self, rhs: ti.template()):
        """Zero the RHS at fixed DOFs."""
        ti.loop_config(block_dim=BLOCK_DIM)
        for idx in range(self.num_fixed_dofs):
            i = self.fixed_dof_indices[idx]
            rhs[i] = 0.0

    @ti.kernel
    def _project_dirichlet_operator(self, vec: ti.template()):
        """Zero an operator result at fixed DOFs."""
        ti.loop_config(block_dim=BLOCK_DIM)
        for idx in range(self.num_fixed_dofs):
            i = self.fixed_dof_indices[idx]
            vec[i] = 0.0

    @ti.kernel
    def _pointwise_divide(self, numerator: ti.template(), denom: ti.template(), out: ti.template()):
        """Pointwise division with a 1e-30 floor on the denominator."""
        ti.loop_config(block_dim=BLOCK_DIM)
        for i in out:
            out[i] = numerator[i] / ti.max(denom[i], 1e-30)

    @ti.kernel
    def _pointwise_multiply(self, a: ti.template(), b: ti.template(), out: ti.template()):
        ti.loop_config(block_dim=BLOCK_DIM)
        for i in out:
            out[i] = a[i] * b[i]

    @ti.kernel
    def _fused_Keff_combine(
        self,
        M_result: ti.template(),
        D_result: ti.template(),
        K_result: ti.template(),
        out: ti.template(),
        cM: ti.f64,
        cD: ti.f64,
        cK: ti.f64,
        has_damping: ti.template(),
    ):
        """Compute ``out = cM M + cK K (+ cD D)``; ``has_damping`` is a compile-time branch."""
        ti.loop_config(block_dim=BLOCK_DIM)
        for i in out:
            result = cM * M_result[i] + cK * K_result[i]
            if ti.static(has_damping):
                result += cD * D_result[i]
            out[i] = result


@ti.data_oriented
class CentralDifferenceIntegrator(TimeIntegratorBase):
    """Central-difference explicit scheme for lumped-mass dynamics."""

    def __init__(self, model, dof_manager, dt: float, *, dtype=ti.f64):
        super().__init__(model, dof_manager, dt, dtype=dtype)
        self.u_nm1 = ti.field(dtype=dtype, shape=self.ndof)
        self.a_tmp = ti.field(dtype=dtype, shape=self.ndof)
        self._init_history(dt)

    def set_scheme_params(self):
        self.alpha_m = 0.0
        self.alpha_f = 0.0
        self.beta = 0.0
        self.gamma = 0.5

    def precompute_step_constants(self):
        self.cM = 0.0
        self.cD = 0.0
        self.cK = 0.0

    def needs_solve(self) -> bool:
        return False

    def set_initial_state(
        self,
        u0: Sequence[float],
        v0: Sequence[float] | None = None,
        a0: Sequence[float] | None = None,
    ):
        super().set_initial_state(u0, v0, a0)
        self._init_history(self.dt)

    def predictor(self):
        self._predict_central_difference()

    def explicit_update(self):
        if self.mass_diag is None and self.mass_inv is None:
            raise RuntimeError(
                "CentralDifferenceIntegrator requires lumped mass or its inverse on the DOF manager"
            )
        # a_tmp: a_n is still needed after this call.
        self._compute_acceleration(self.u_n, self.v_n, self.t, self.a_tmp)
        dt2 = self.dt * self.dt
        self._axpy(self.u_np1, dt2, self.a_tmp)

    def update_kinematics(self):
        self._update_velocity_from_history(self.dt)
        self._compute_acceleration(self.u_np1, self.v_np1, self.t + self.dt, self.a_np1)

    def commit(self):
        self._roll_history()
        super().commit()

    def _compute_acceleration(self, u, v, t_eval, out):
        self.model.compute_external_force(t_eval, self.tmp0)
        self.model.compute_internal_force(u, v, self.tmp1)
        self._sub(self.tmp0, self.tmp1, self.tmp0)
        if hasattr(self.model, "apply_D"):
            self.model.apply_D(v, self.tmp1)
            self._sub(self.tmp0, self.tmp1, self.tmp0)
        if self.mass_inv is not None:
            self._pointwise_multiply(self.tmp0, self.mass_inv, out)
        elif self.mass_diag is not None:
            self._pointwise_divide(self.tmp0, self.mass_diag, out)
        else:
            raise RuntimeError("No lumped mass data available for explicit update")

    def _init_history(self, dt: float):
        self._initialize_history_kernel(dt)

    @ti.kernel
    def _initialize_history_kernel(self, dt: ti.f64):
        ti.loop_config(block_dim=BLOCK_DIM)
        for i in self.u_n:
            self.u_nm1[i] = self.u_n[i] - dt * self.v_n[i] + 0.5 * dt * dt * self.a_n[i]

    @ti.kernel
    def _predict_central_difference(self):
        ti.loop_config(block_dim=BLOCK_DIM)
        for i in self.u_n:
            self.u_np1[i] = 2.0 * self.u_n[i] - self.u_nm1[i]
            self.v_np1[i] = self.v_n[i]
            self.a_np1[i] = self.a_n[i]

    @ti.kernel
    def _update_velocity_from_history(self, dt: ti.f64):
        ti.loop_config(block_dim=BLOCK_DIM)
        for i in self.u_n:
            self.v_np1[i] = (self.u_np1[i] - self.u_nm1[i]) / (2.0 * dt)

    @ti.kernel
    def _roll_history(self):
        ti.loop_config(block_dim=BLOCK_DIM)
        for i in self.u_nm1:
            self.u_nm1[i] = self.u_n[i]


@ti.data_oriented
class NewmarkAverageAcceleration(TimeIntegratorBase):
    """Newmark average acceleration (beta = 1/4, gamma = 1/2), unconditionally stable."""

    def set_scheme_params(self):
        self.alpha_m = 0.0
        self.alpha_f = 0.0
        self.beta = 0.25
        self.gamma = 0.5


@ti.data_oriented
class NewmarkLinearAcceleration(TimeIntegratorBase):
    """Newmark linear acceleration (beta = 1/6, gamma = 1/2)."""

    def set_scheme_params(self):
        self.alpha_m = 0.0
        self.alpha_f = 0.0
        self.beta = 1.0 / 6.0
        self.gamma = 0.5


@ti.data_oriented
class HilberHughesTaylorAlpha(TimeIntegratorBase):
    """HHT-alpha method with ``alpha_f = alpha`` in [0, 1/3]."""

    def __init__(self, model, dof_manager, dt: float, alpha: float, *, dtype=ti.f64):
        self.alpha = float(alpha)
        if not 0.0 <= self.alpha <= 1.0 / 3.0:
            raise ValueError("HHT alpha must lie within [0, 1/3]")
        super().__init__(model, dof_manager, dt, dtype=dtype)

    def set_scheme_params(self):
        self.alpha_m = 0.0
        self.alpha_f = self.alpha
        self.beta = 0.25 * (1.0 + self.alpha) ** 2
        self.gamma = 0.5 + self.alpha


@ti.data_oriented
class GeneralizedAlphaIntegrator(TimeIntegratorBase):
    """Generalized-alpha method parameterized by the spectral radius rho_inf in (0, 1]."""

    def __init__(
        self,
        model,
        dof_manager,
        dt: float,
        spectral_radius: float,
        *,
        dtype=ti.f64,
    ):
        self.spectral_radius = float(spectral_radius)
        if not 0.0 < self.spectral_radius <= 1.0:
            raise ValueError("spectral_radius must be in (0, 1]")
        super().__init__(model, dof_manager, dt, dtype=dtype)

    def set_scheme_params(self):
        rho = self.spectral_radius
        self.alpha_f = rho / (1.0 + rho)
        self.alpha_m = (1.0 - 2.0 * rho) / (1.0 + rho)
        self.beta = 0.25 * (1.0 + self.alpha_m - self.alpha_f) ** 2
        self.gamma = 0.5 + self.alpha_m - self.alpha_f

    @classmethod
    def compute_spectral_radius(cls, vec_field: ti.Field) -> float:
        """Return the infinity norm of a Taichi field (used to set rho_inf)."""
        if vec_field is None:
            raise ValueError("vec_field must be a valid Taichi field")

        tmp = ti.field(dtype=vec_field.dtype, shape=())
        cls._spectral_radius_kernel(vec_field, tmp)
        return float(tmp[None])

    @staticmethod
    @ti.kernel
    def _spectral_radius_kernel(vec: ti.template(), out: ti.template()):
        out[None] = ti.cast(0.0, vec.dtype)
        ti.loop_config(block_dim=BLOCK_DIM)
        for i in vec:
            val = ti.abs(vec[i])
            ti.atomic_max(out[None], val)
