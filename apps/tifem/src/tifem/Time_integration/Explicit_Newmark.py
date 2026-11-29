"""Explicit Newmark (central-difference) integrator, ``ExplicitNewmark`` (beta = 0).

Per step: ``u_{n+1} = u_n + dt v_n + dt^2 a_n / 2``,
``a_{n+1} = M^-1 (F_ext - F_int - D v)``,
``v_{n+1} = v_n + dt ((1-gamma) a_n + gamma a_{n+1})``.
gamma = 0.5 conserves energy, gamma > 0.5 damps high frequencies; stable for dt <= 2/omega_max.
"""

import taichi as ti

from .integrators import BLOCK_DIM, TimeIntegratorBase


@ti.data_oriented
class ExplicitNewmark(TimeIntegratorBase):
    """Explicit Newmark integrator with configurable ``gamma`` in [0.5, 1.0]."""

    def __init__(
        self,
        model,
        dof_manager,
        dt: float,
        gamma: float = 0.5,
        *,
        dtype=ti.f64,
    ):
        """Create the integrator.

        Args:
            model: provides ``compute_internal_force`` / ``compute_external_force``.
            dof_manager: carries ``mass_inv`` or ``lumped_mass_inv``.

        Raises:
            ValueError: ``gamma`` outside [0.5, 1.0].
        """
        if not (0.5 <= gamma <= 1.0):
            raise ValueError(f"gamma must be in range [0.5, 1.0], got {gamma}")

        self.gamma_newmark = float(gamma)

        super().__init__(model, dof_manager, dt, dtype=dtype)

        # Selects the mass branch at compile time (ti.static).
        self._use_mass_inv = self.mass_inv is not None

    def set_scheme_params(self):
        """Set beta = 0 and the configured gamma."""
        self.alpha_m = 0.0
        self.alpha_f = 0.0
        self.beta = 0.0
        self.gamma = self.gamma_newmark

    def needs_solve(self) -> bool:
        """Explicit scheme requires no linear solve."""
        return False

    def precompute_step_constants(self):
        """No effective stiffness is formed for the explicit scheme."""
        self.cM = 0.0
        self.cD = 0.0
        self.cK = 0.0

    def predictor(self):
        """Predict ``u_{n+1} = u_n + dt v_n + dt^2 a_n / 2``."""
        self._explicit_predict(self.dt)

    def explicit_update(self):
        """Compute ``a_{n+1} = M^-1 (F_ext - F_int - D v)``."""
        if self.mass_diag is None and self.mass_inv is None:
            raise RuntimeError(
                "ExplicitNewmark requires lumped mass or its inverse "
                "on the DOF manager (mass_inv or lumped_mass_inv)"
            )
        self._compute_explicit_acceleration()

    def update_kinematics(self):
        """Update ``v_{n+1} = v_n + dt ((1-gamma) a_n + gamma a_{n+1})``."""
        self._newmark_velocity_update(self.dt, self.gamma)

    @staticmethod
    def compute_cfl_dt(
        h_min: float,
        c_max: float,
        safety: float = 0.8,
    ) -> float:
        """Return the CFL step ``safety * h_min / c_max`` (``c_max``: max wave speed).

        Raises:
            ValueError: any argument is non-positive.
        """
        if h_min <= 0:
            raise ValueError(f"h_min must be positive, got {h_min}")
        if c_max <= 0:
            raise ValueError(f"c_max must be positive, got {c_max}")
        if safety <= 0:
            raise ValueError(f"safety must be positive, got {safety}")

        return safety * h_min / c_max

    @ti.kernel
    def _explicit_predict(self, dt: ti.f64):
        """Predict ``u_{n+1}``; ``v_np1`` and ``a_np1`` start from the step-n values.

        ``dt`` is a kernel argument: read from ``self.dt`` inside the body it would be baked in at
        the first compile and ``step(dt=...)`` could never change it.
        """
        ti.loop_config(block_dim=BLOCK_DIM)
        for i in self.u_n:
            self.u_np1[i] = self.u_n[i] + dt * self.v_n[i] + 0.5 * dt * dt * self.a_n[i]
            self.v_np1[i] = self.v_n[i]
            self.a_np1[i] = self.a_n[i]

    def _compute_explicit_acceleration(self):
        """Compute ``a_{n+1}`` from ``mass_inv`` if available, else divide by ``mass_diag``."""
        if self._use_mass_inv:
            self._compute_acceleration_with_mass_inv()
        else:
            self._compute_acceleration_with_mass_diag()

    @ti.kernel
    def _compute_acceleration_with_mass_inv(self):
        """Compute ``a = mass_inv * F_net``."""
        ti.loop_config(block_dim=BLOCK_DIM)
        for i in self.a_np1:
            self.a_np1[i] = self.mass_inv[i] * self.tmp0[i]

    @ti.kernel
    def _compute_acceleration_with_mass_diag(self):
        """Compute ``a = F_net / mass``; the 1e-30 floor guards zero-mass (constrained/ghost) DOFs."""
        ti.loop_config(block_dim=BLOCK_DIM)
        for i in self.a_np1:
            self.a_np1[i] = self.tmp0[i] / ti.max(self.mass_diag[i], 1e-30)

    @ti.kernel
    def _newmark_velocity_update(self, dt: ti.f64, gamma: ti.f64):
        """Newmark velocity update (``dt`` and ``gamma`` are kernel arguments, not baked constants)."""
        ti.loop_config(block_dim=BLOCK_DIM)
        for i in self.v_n:
            self.v_np1[i] = self.v_n[i] + dt * ((1.0 - gamma) * self.a_n[i] + gamma * self.a_np1[i])

    def step(self, dt: float | None = None):
        """Advance one explicit step (predict, force, accelerate, velocity, BCs, commit)."""
        if dt is not None:
            self.dt = float(dt)

        self.predictor()

        # F_net = F_ext - F_int - D*v, stored in tmp0.
        self._compute_net_force()

        self.explicit_update()

        self.update_kinematics()

        self.enforce_dirichlet(self.u_np1, self.v_np1, self.a_np1)

        self.commit()

    def _compute_net_force(self):
        """Compute ``F_net = F_ext(t + dt) - F_int(u_{n+1}) - D v`` into ``tmp0``."""
        t_eval = self.t + self.dt
        self.model.compute_external_force(t_eval, self.tmp0)

        self.model.compute_internal_force(self.u_np1, self.v_np1, self.tmp1)

        self._sub(self.tmp0, self.tmp1, self.tmp0)

        if hasattr(self.model, "apply_D"):
            self.model.apply_D(self.v_np1, self.tmp1)
            self._sub(self.tmp0, self.tmp1, self.tmp0)
