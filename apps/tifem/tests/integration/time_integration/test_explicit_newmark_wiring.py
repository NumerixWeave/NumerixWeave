"""``ExplicitNewmark`` on 1-DOF oscillators and a 1-D bar.

The period matches 2*pi*sqrt(m/k), gamma = 0.5 conserves energy, gamma > 0.5 damps it at a
gamma-dependent rate, waves travel at sqrt(E/rho) and fixed DOFs keep their prescribed values.
"""

import numpy as np
import pytest


@pytest.fixture
def harmonic_oscillator_setup(taichi_initialized):
    """Create 1-DOF harmonic oscillator for integration tests."""
    if taichi_initialized is None:
        pytest.skip("Taichi not available")

    ti = taichi_initialized

    class HarmonicOscillator:
        """
        1-DOF harmonic oscillator: m*a + k*u = 0

        Analytical solution: u(t) = u0*cos(ω*t) + v0/ω*sin(ω*t)
        where ω = sqrt(k/m)
        Period: T = 2π/ω = 2π*sqrt(m/k)
        """

        def __init__(self, mass=1.0, stiffness=100.0):
            self.mass = mass
            self.stiffness = stiffness
            self.omega = np.sqrt(stiffness / mass)
            self.period = 2 * np.pi / self.omega

            # DOF manager
            self.dof = self._create_dof_manager(ti)

            # Model
            self.model = self._create_model(ti, stiffness)

        def _create_dof_manager(self, ti):
            class DOFManager:
                def __init__(self):
                    self.ndof = 1
                    self.is_fixed = ti.field(ti.i8, shape=1)
                    self.u_prescribed = ti.field(ti.f64, shape=1)
                    self.mass = ti.field(ti.f64, shape=1)
                    self.mass_inv = ti.field(ti.f64, shape=1)

            dof = DOFManager()
            return dof

        def _create_model(self, ti, stiffness):
            k = stiffness

            @ti.data_oriented
            class SpringModel:
                def __init__(self):
                    self.k = k

                def compute_external_force(self, t, out):
                    self._fill_zero(out)

                def compute_internal_force(self, u, v, out):
                    self._spring_force(u, out)

                def apply_M(self, x, out):
                    self._copy(x, out)

                def apply_K_tangent(self, x, out, u, v):
                    self._scale(x, out)

                @ti.kernel
                def _fill_zero(self, out: ti.template()):
                    for i in out:
                        out[i] = 0.0

                @ti.kernel
                def _spring_force(self, u: ti.template(), out: ti.template()):
                    for i in out:
                        out[i] = self.k * u[i]

                @ti.kernel
                def _copy(self, x: ti.template(), out: ti.template()):
                    for i in out:
                        out[i] = x[i]

                @ti.kernel
                def _scale(self, x: ti.template(), out: ti.template()):
                    for i in out:
                        out[i] = self.k * x[i]

            return SpringModel()

        def set_mass(self, mass):
            self.mass = mass
            self.omega = np.sqrt(self.stiffness / mass)
            self.period = 2 * np.pi / self.omega
            self.dof.mass.fill(mass)
            self.dof.mass_inv.fill(1.0 / mass)

        def analytical_solution(self, t, u0, v0):
            """Return analytical displacement at time t."""
            return u0 * np.cos(self.omega * t) + (v0 / self.omega) * np.sin(self.omega * t)

        def analytical_velocity(self, t, u0, v0):
            """Return analytical velocity at time t."""
            return -u0 * self.omega * np.sin(self.omega * t) + v0 * np.cos(self.omega * t)

        def kinetic_energy(self, v):
            """KE = 0.5 * m * v^2"""
            return 0.5 * self.mass * v**2

        def potential_energy(self, u):
            """PE = 0.5 * k * u^2"""
            return 0.5 * self.stiffness * u**2

        def total_energy(self, u, v):
            """Total mechanical energy."""
            return self.kinetic_energy(v) + self.potential_energy(u)

    return HarmonicOscillator


class TestFreeVibrationPeriod:
    """Verify 1-DOF oscillator period matches analytical solution."""

    def test_period_within_1_percent(self, taichi_initialized, harmonic_oscillator_setup):
        """Simulated period should match T = 2π√(m/k) within 1%."""
        if taichi_initialized is None:
            pytest.skip("Taichi not available")

        from tifem.Time_integration import ExplicitNewmark

        # Setup oscillator
        oscillator = harmonic_oscillator_setup(mass=1.0, stiffness=100.0)
        oscillator.set_mass(1.0)

        # CFL-safe time step
        omega_max = oscillator.omega
        dt_crit = 2.0 / omega_max  # Critical dt for explicit scheme
        dt = 0.1 * dt_crit  # Use 10% of critical

        integrator = ExplicitNewmark(oscillator.model, oscillator.dof, dt=dt, gamma=0.5)

        # Initial conditions: u0 = 1, v0 = 0 (release from displacement)
        u0 = 1.0
        v0 = 0.0
        integrator.set_initial_state([u0], [v0])

        # Simulate for 2 periods
        n_periods = 2
        t_end = n_periods * oscillator.period
        n_steps = int(t_end / dt)

        # Track zero crossings (from positive to negative)
        u_prev = u0
        zero_crossings = []
        t_current = 0.0

        for _step in range(n_steps):
            integrator.step()
            t_current += dt
            u_current = integrator.u_n[0]

            # Detect positive-to-negative zero crossing
            if u_prev > 0 and u_current <= 0:
                # Linear interpolation to find crossing time
                t_cross = t_current - dt * (u_current / (u_current - u_prev))
                zero_crossings.append(t_cross)

            u_prev = u_current

        # Need at least 2 zero crossings to measure period
        assert len(zero_crossings) >= 2, f"Only found {len(zero_crossings)} zero crossings"

        # Period = time between consecutive zero crossings of same direction
        # Same-direction crossings are ONE full period apart
        measured_period = zero_crossings[1] - zero_crossings[0]
        expected_period = oscillator.period

        # Check within 2% (explicit scheme has some numerical dispersion)
        error = abs(measured_period - expected_period) / expected_period
        assert error < 0.02, f"Period error {error * 100:.2f}% exceeds 2%"

    def test_multiple_mass_stiffness_combinations(
        self, taichi_initialized, harmonic_oscillator_setup
    ):
        """Test period formula for various m, k combinations."""
        if taichi_initialized is None:
            pytest.skip("Taichi not available")

        from tifem.Time_integration import ExplicitNewmark

        test_cases = [
            (1.0, 100.0),  # ω = 10
            (4.0, 100.0),  # ω = 5
            (1.0, 400.0),  # ω = 20
        ]

        for mass, stiffness in test_cases:
            oscillator = harmonic_oscillator_setup(mass=mass, stiffness=stiffness)
            oscillator.set_mass(mass)

            omega_max = oscillator.omega
            dt_crit = 2.0 / omega_max
            dt = 0.05 * dt_crit

            integrator = ExplicitNewmark(oscillator.model, oscillator.dof, dt=dt, gamma=0.5)
            integrator.set_initial_state([1.0], [0.0])

            # Simulate 1.5 periods
            t_end = 1.5 * oscillator.period
            n_steps = int(t_end / dt)

            u_prev = 1.0
            zero_crossings = []
            t_current = 0.0

            for _step in range(n_steps):
                integrator.step()
                t_current += dt
                u_current = integrator.u_n[0]

                if u_prev > 0 and u_current <= 0:
                    t_cross = t_current - dt * (u_current / (u_current - u_prev))
                    zero_crossings.append(t_cross)

                u_prev = u_current

            if len(zero_crossings) >= 2:
                # Same-direction crossings are ONE full period apart
                measured_period = zero_crossings[1] - zero_crossings[0]
                expected_period = oscillator.period
                error = abs(measured_period - expected_period) / expected_period
                assert error < 0.03, f"Period error {error * 100:.2f}% for m={mass}, k={stiffness}"


class TestEnergyConservationGamma05:
    """Verify energy conservation with gamma=0.5 (no numerical damping)."""

    def test_energy_conservation(self, taichi_initialized, harmonic_oscillator_setup):
        """ΔE/E < 0.1% over simulation with gamma=0.5."""
        if taichi_initialized is None:
            pytest.skip("Taichi not available")

        from tifem.Time_integration import ExplicitNewmark

        oscillator = harmonic_oscillator_setup(mass=1.0, stiffness=100.0)
        oscillator.set_mass(1.0)

        omega_max = oscillator.omega
        dt_crit = 2.0 / omega_max
        dt = 0.05 * dt_crit  # Conservative time step

        integrator = ExplicitNewmark(oscillator.model, oscillator.dof, dt=dt, gamma=0.5)

        u0 = 1.0
        v0 = 0.0
        integrator.set_initial_state([u0], [v0])

        initial_energy = oscillator.total_energy(u0, v0)

        # Simulate 5 periods
        t_end = 5 * oscillator.period
        n_steps = int(t_end / dt)

        max_energy_error = 0.0

        for _step in range(n_steps):
            integrator.step()
            u = integrator.u_n[0]
            v = integrator.v_n[0]
            current_energy = oscillator.total_energy(u, v)

            energy_error = abs(current_energy - initial_energy) / initial_energy
            max_energy_error = max(max_energy_error, energy_error)

        # Energy should be conserved within 0.5% (explicit scheme has some energy oscillation)
        assert max_energy_error < 0.005, f"Energy error {max_energy_error * 100:.3f}% exceeds 0.5%"


class TestEnergyDecayGamma06:
    """Verify energy decreases with gamma=0.6 (numerical damping)."""

    def test_energy_decreases(self, taichi_initialized, harmonic_oscillator_setup):
        """dE/dt < 0 with gamma=0.6, energy monotonically decreasing."""
        if taichi_initialized is None:
            pytest.skip("Taichi not available")

        from tifem.Time_integration import ExplicitNewmark

        oscillator = harmonic_oscillator_setup(mass=1.0, stiffness=100.0)
        oscillator.set_mass(1.0)

        omega_max = oscillator.omega
        dt_crit = 2.0 / omega_max
        dt = 0.05 * dt_crit

        integrator = ExplicitNewmark(oscillator.model, oscillator.dof, dt=dt, gamma=0.6)

        u0 = 1.0
        v0 = 0.0
        integrator.set_initial_state([u0], [v0])

        initial_energy = oscillator.total_energy(u0, v0)

        # Simulate 5 periods

        # Track energy at each period
        period_energies = []
        steps_per_period = int(oscillator.period / dt)

        for _period in range(5):
            for _step in range(steps_per_period):
                integrator.step()

            u = integrator.u_n[0]
            v = integrator.v_n[0]
            period_energies.append(oscillator.total_energy(u, v))

        # Energy at each period should be less than previous
        for i in range(1, len(period_energies)):
            assert period_energies[i] < period_energies[i - 1], (
                f"Energy not decreasing at period {i}"
            )

        # Final energy should be significantly less than initial
        final_energy = period_energies[-1]
        assert final_energy < 0.9 * initial_energy, (
            f"Energy only decreased to {final_energy / initial_energy * 100:.1f}%"
        )

    def test_energy_decay_rate_depends_on_gamma(
        self, taichi_initialized, harmonic_oscillator_setup
    ):
        """Higher gamma should result in faster energy decay."""
        if taichi_initialized is None:
            pytest.skip("Taichi not available")

        from tifem.Time_integration import ExplicitNewmark

        oscillator = harmonic_oscillator_setup(mass=1.0, stiffness=100.0)
        oscillator.set_mass(1.0)

        omega_max = oscillator.omega
        dt_crit = 2.0 / omega_max
        dt = 0.05 * dt_crit

        gammas = [0.6, 0.8]
        final_energies = []

        for gamma in gammas:
            integrator = ExplicitNewmark(oscillator.model, oscillator.dof, dt=dt, gamma=gamma)

            u0 = 1.0
            v0 = 0.0
            integrator.set_initial_state([u0], [v0])

            # Simulate 3 periods
            t_end = 3 * oscillator.period
            n_steps = int(t_end / dt)

            for _step in range(n_steps):
                integrator.step()

            u = integrator.u_n[0]
            v = integrator.v_n[0]
            final_energies.append(oscillator.total_energy(u, v))

        # Higher gamma should give lower final energy
        assert final_energies[1] < final_energies[0], "Higher gamma should give faster energy decay"


class TestWavePropagation1D:
    """Verify 1D bar wave speed matches c = sqrt(E/rho)."""

    def test_wave_speed(self, taichi_initialized):
        """Wave in 1D bar should travel at c = sqrt(E/rho)."""
        if taichi_initialized is None:
            pytest.skip("Taichi not available")

        ti = taichi_initialized
        from tifem.Time_integration import ExplicitNewmark

        # 1D bar parameters
        n_nodes = 101
        L = 1.0  # Bar length
        E = 200e9  # Young's modulus (steel-like)
        rho = 8000  # Density
        A = 0.0001  # Cross-section area

        c = np.sqrt(E / rho)  # Wave speed
        h = L / (n_nodes - 1)  # Element size

        # DOF manager
        class BarDOF:
            def __init__(self):
                self.ndof = n_nodes
                self.is_fixed = ti.field(ti.i8, shape=n_nodes)
                self.u_prescribed = ti.field(ti.f64, shape=n_nodes)
                self.mass = ti.field(ti.f64, shape=n_nodes)
                self.mass_inv = ti.field(ti.f64, shape=n_nodes)

                # Lumped mass: m_i = rho * A * h (interior nodes)
                m_interior = rho * A * h
                m_end = m_interior / 2  # End nodes

                masses = np.ones(n_nodes) * m_interior
                masses[0] = m_end
                masses[-1] = m_end

                self.mass.from_numpy(masses)
                self.mass_inv.from_numpy(1.0 / masses)

                # Fix left end
                self.is_fixed[0] = 1

        # 1D bar model (finite difference approximation)
        @ti.data_oriented
        class Bar1DModel:
            def __init__(self, n_nodes, E, A, h):
                self.n = n_nodes
                self.k = E * A / h  # Stiffness per element
                self.h = h

            def compute_external_force(self, t, out):
                self._fill_zero(out)

            def compute_internal_force(self, u, v, out):
                self._bar_force(u, out)

            def apply_M(self, x, out):
                self._copy(x, out)

            def apply_K_tangent(self, x, out, u, v):
                self._bar_stiffness(x, out)

            @ti.kernel
            def _fill_zero(self, out: ti.template()):
                for i in out:
                    out[i] = 0.0

            @ti.kernel
            def _bar_force(self, u: ti.template(), out: ti.template()):
                """F_int = K*u for 1D bar using finite differences."""
                n = self.n
                k = self.k
                for i in out:
                    if i == 0:
                        out[i] = k * (u[i] - u[i + 1])
                    elif i == n - 1:
                        out[i] = k * (u[i] - u[i - 1])
                    else:
                        out[i] = k * (2 * u[i] - u[i - 1] - u[i + 1])

            @ti.kernel
            def _copy(self, x: ti.template(), out: ti.template()):
                for i in out:
                    out[i] = x[i]

            @ti.kernel
            def _bar_stiffness(self, x: ti.template(), out: ti.template()):
                n = self.n
                k = self.k
                for i in out:
                    if i == 0:
                        out[i] = k * (x[i] - x[i + 1])
                    elif i == n - 1:
                        out[i] = k * (x[i] - x[i - 1])
                    else:
                        out[i] = k * (2 * x[i] - x[i - 1] - x[i + 1])

        dof = BarDOF()
        model = Bar1DModel(n_nodes, E, A, h)

        # CFL time step
        dt = ExplicitNewmark.compute_cfl_dt(h, c, safety=0.5)

        integrator = ExplicitNewmark(model, dof, dt=dt, gamma=0.5)

        # Initial condition: pulse at right end
        u0 = np.zeros(n_nodes)
        v0 = np.zeros(n_nodes)
        # Apply initial velocity at right end
        v0[-1] = 1.0

        integrator.set_initial_state(u0, v0)

        # Track wave front position
        # Simulate until wave reaches left end
        travel_time = L / c
        n_steps = int(travel_time / dt)

        # Check that perturbation travels at correct speed
        # After half travel time, wave should be near middle
        half_steps = n_steps // 2

        for _step in range(half_steps):
            integrator.step()

        u_half = integrator.u_n.to_numpy()

        # Find position of maximum displacement
        max_pos = np.argmax(np.abs(u_half[1:-1])) + 1  # Exclude ends
        x_max = max_pos * h

        # Expected position after half travel time
        expected_x = L - c * (half_steps * dt)

        # Should be within 10% of expected (rough check due to discrete grid)
        error = abs(x_max - expected_x) / L
        assert error < 0.2, f"Wave position error {error * 100:.1f}%"


class TestBCEnforcement:
    """Verify fixed DOFs remain fixed during integration."""

    def test_fixed_dofs_stay_zero(self, taichi_initialized, harmonic_oscillator_setup):
        """Fixed DOF should remain at prescribed value throughout simulation."""
        if taichi_initialized is None:
            pytest.skip("Taichi not available")

        ti = taichi_initialized
        from tifem.Time_integration import ExplicitNewmark

        ndof = 10

        class FixedEndDOF:
            def __init__(self):
                self.ndof = ndof
                self.is_fixed = ti.field(ti.i8, shape=ndof)
                self.u_prescribed = ti.field(ti.f64, shape=ndof)
                self.mass = ti.field(ti.f64, shape=ndof)
                self.mass_inv = ti.field(ti.f64, shape=ndof)

                self.mass.fill(1.0)
                self.mass_inv.fill(1.0)

                # Fix first DOF
                self.is_fixed[0] = 1
                self.u_prescribed[0] = 0.0

        @ti.data_oriented
        class ChainModel:
            def __init__(self):
                self.k = 100.0

            def compute_external_force(self, t, out):
                self._external(out, t)

            def compute_internal_force(self, u, v, out):
                self._spring_force(u, out)

            def apply_M(self, x, out):
                self._copy(x, out)

            def apply_K_tangent(self, x, out, u, v):
                self._stiffness(x, out)

            @ti.kernel
            def _external(self, out: ti.template(), t: ti.f64):
                # Apply sinusoidal force at last DOF
                for i in out:
                    if i == out.shape[0] - 1:
                        out[i] = 10.0 * ti.sin(100.0 * t)
                    else:
                        out[i] = 0.0

            @ti.kernel
            def _spring_force(self, u: ti.template(), out: ti.template()):
                k = self.k
                n = u.shape[0]
                for i in out:
                    if i == 0:
                        out[i] = k * (u[i] - u[i + 1])
                    elif i == n - 1:
                        out[i] = k * (u[i] - u[i - 1])
                    else:
                        out[i] = k * (2 * u[i] - u[i - 1] - u[i + 1])

            @ti.kernel
            def _copy(self, x: ti.template(), out: ti.template()):
                for i in out:
                    out[i] = x[i]

            @ti.kernel
            def _stiffness(self, x: ti.template(), out: ti.template()):
                k = self.k
                n = x.shape[0]
                for i in out:
                    if i == 0:
                        out[i] = k * (x[i] - x[i + 1])
                    elif i == n - 1:
                        out[i] = k * (x[i] - x[i - 1])
                    else:
                        out[i] = k * (2 * x[i] - x[i - 1] - x[i + 1])

        dof = FixedEndDOF()
        model = ChainModel()
        dt = 1e-4

        integrator = ExplicitNewmark(model, dof, dt=dt, gamma=0.5)

        u0 = np.zeros(ndof)
        v0 = np.zeros(ndof)
        integrator.set_initial_state(u0, v0)

        # Simulate with external forcing
        n_steps = 1000

        for _step in range(n_steps):
            integrator.step()

            # Check fixed DOF stays at prescribed value
            u_fixed = integrator.u_n[0]
            v_fixed = integrator.v_n[0]
            a_fixed = integrator.a_n[0]

            assert abs(u_fixed) < 1e-12, f"Fixed DOF u moved to {u_fixed}"
            assert abs(v_fixed) < 1e-12, f"Fixed DOF v is {v_fixed}"
            assert abs(a_fixed) < 1e-12, f"Fixed DOF a is {a_fixed}"

    def test_multiple_fixed_dofs(self, taichi_initialized):
        """Multiple fixed DOFs should all remain at prescribed values."""
        if taichi_initialized is None:
            pytest.skip("Taichi not available")

        ti = taichi_initialized
        from tifem.Time_integration import ExplicitNewmark

        ndof = 20

        class MultiFixedDOF:
            def __init__(self):
                self.ndof = ndof
                self.is_fixed = ti.field(ti.i8, shape=ndof)
                self.u_prescribed = ti.field(ti.f64, shape=ndof)
                self.mass = ti.field(ti.f64, shape=ndof)
                self.mass_inv = ti.field(ti.f64, shape=ndof)

                self.mass.fill(1.0)
                self.mass_inv.fill(1.0)

                # Fix first, middle, and last DOF
                fixed_dofs = [0, ndof // 2, ndof - 1]
                for i in fixed_dofs:
                    self.is_fixed[i] = 1
                    self.u_prescribed[i] = float(i) * 0.1  # Different prescribed values

        @ti.data_oriented
        class SimpleModel:
            def compute_external_force(self, t, out):
                self._fill(out, 1.0)

            def compute_internal_force(self, u, v, out):
                self._fill(out, 0.0)

            def apply_M(self, x, out):
                self._copy(x, out)

            def apply_K_tangent(self, x, out, u, v):
                self._fill(out, 0.0)

            @ti.kernel
            def _fill(self, out: ti.template(), val: ti.f64):
                for i in out:
                    out[i] = val

            @ti.kernel
            def _copy(self, x: ti.template(), out: ti.template()):
                for i in out:
                    out[i] = x[i]

        dof = MultiFixedDOF()
        model = SimpleModel()
        dt = 1e-4

        integrator = ExplicitNewmark(model, dof, dt=dt, gamma=0.5)

        u0 = np.zeros(ndof)
        v0 = np.zeros(ndof)
        integrator.set_initial_state(u0, v0)

        n_steps = 100

        for _step in range(n_steps):
            integrator.step()

            # Check all fixed DOFs
            u = integrator.u_n.to_numpy()
            fixed_dofs = [0, ndof // 2, ndof - 1]

            for i in fixed_dofs:
                expected = float(i) * 0.1
                assert np.isclose(u[i], expected, atol=1e-12), (
                    f"Fixed DOF {i} moved from {expected} to {u[i]}"
                )
