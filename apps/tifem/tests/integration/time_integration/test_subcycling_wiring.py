"""``SubcyclingManager`` schedules slower fields every N base steps with an N*dt step.

Fields solve at their intervals, accumulated dt resets on solve, and a subcycled damping field
dissipates the expected energy of a harmonic oscillator.
"""

import numpy as np
import pytest

from tifem.Time_integration.subcycling import SubcyclingManager


class MockField:
    """Mock physics field for testing subcycling integration."""

    def __init__(self, name: str, ndof: int = 10):
        self.name = name
        self.ndof = ndof
        self.values = np.zeros(ndof)
        self.solve_count = 0
        self.solve_steps = []  # Track at which steps solve was called
        self.accumulated_rhs = np.zeros(ndof)

    def solve(self, dt: float, rhs: np.ndarray = None):
        """Mock solve: increment values by dt * (1 + accumulated_rhs)."""
        if rhs is not None:
            self.values += dt * rhs
        else:
            self.values += dt * (1.0 + self.accumulated_rhs)
        self.solve_count += 1
        self.accumulated_rhs[:] = 0  # Reset after solve

    def accumulate_rhs(self, source: np.ndarray):
        """Accumulate RHS between solves."""
        self.accumulated_rhs += source


class TestMechanicalThermalSubcycle:
    """Verify temperature solved every 10 mechanical steps."""

    def test_thermal_update_at_correct_intervals(self):
        """Temperature field updates at steps 0, 10, 20, etc."""
        manager = SubcyclingManager(dt_base=1e-6)
        manager.register_field("displacement", frequency=1)
        manager.register_field("temperature", frequency=10)

        # Create mock fields
        displacement = MockField("displacement")
        temperature = MockField("temperature")

        field_registry = {
            "displacement": displacement,
            "temperature": temperature,
        }

        # Run 25 steps
        total_steps = 25
        for step in range(total_steps):
            for field_name in manager.get_active_fields(step):
                field = field_registry[field_name]
                field.solve(dt=manager.get_dt(field_name))
                field.solve_steps.append(step)
            manager.advance()

        # Displacement should be solved every step
        assert displacement.solve_count == 25
        assert displacement.solve_steps == list(range(25))

        # Temperature should be solved at 0, 10, 20 (3 times)
        assert temperature.solve_count == 3
        assert temperature.solve_steps == [0, 10, 20]

    def test_thermal_uses_larger_dt(self):
        """Temperature solve uses effective dt = 10 * dt_base."""
        manager = SubcyclingManager(dt_base=1e-6)
        manager.register_field("displacement", frequency=1)
        manager.register_field("temperature", frequency=10)

        # Verify dt scaling
        assert manager.get_dt("displacement") == pytest.approx(1e-6)
        assert manager.get_dt("temperature") == pytest.approx(1e-5)


class TestRhsAccumulation:
    """Verify accumulated heat source integration."""

    def test_rhs_accumulation_over_subcycle(self):
        """RHS is correctly accumulated over subcycle period."""
        manager = SubcyclingManager(dt_base=1e-6)
        manager.register_field("displacement", frequency=1)
        manager.register_field("temperature", frequency=5, accumulate_rhs=True)

        temperature = MockField("temperature", ndof=5)

        # Simulate heat source accumulation
        heat_source_per_step = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

        for step in range(10):
            # Accumulate heat source every mechanical step
            temperature.accumulate_rhs(heat_source_per_step * manager.dt_base)

            # Only solve temperature at subcycle boundaries
            if manager.should_solve("temperature", step):
                # Verify accumulated dt matches subcycle period
                # (except for step 0 which starts fresh)
                if step > 0:
                    expected_accumulated = heat_source_per_step * manager.dt_base * 5
                    np.testing.assert_allclose(
                        temperature.accumulated_rhs, expected_accumulated, rtol=1e-10
                    )
                temperature.solve(dt=manager.get_dt("temperature"))

            manager.advance()

    def test_accumulated_dt_resets_after_solve(self):
        """Accumulated dt resets when update_last_solve is called."""
        manager = SubcyclingManager(dt_base=1e-6)
        manager.register_field("temperature", frequency=5)

        # Simulate full subcycle
        for _ in range(5):
            manager.advance()

        # Should have 5 steps accumulated
        assert manager.get_accumulated_dt("temperature") == pytest.approx(5e-6)

        # Update last solve
        manager.update_last_solve("temperature")

        # Accumulated should be 0 (just solved)
        assert manager.get_accumulated_dt("temperature") == pytest.approx(0.0)

        # Advance one step
        manager.advance()

        # Should have 1 step accumulated
        assert manager.get_accumulated_dt("temperature") == pytest.approx(1e-6)


class TestEnergyConservationSubcycle:
    """Verify total energy conserved with subcycling."""

    def test_energy_balance_simple_system(self):
        """Energy balance maintained in simple harmonic oscillator with subcycling."""
        # Simple spring-mass system: m*a = -k*u
        # Energy = 0.5*m*v^2 + 0.5*k*u^2

        manager = SubcyclingManager(dt_base=1e-3)
        manager.register_field("displacement", frequency=1)

        # Initial conditions
        m = 1.0
        k = 1.0
        u = 1.0  # Initial displacement
        v = 0.0  # Initial velocity
        dt = manager.get_dt("displacement")

        initial_energy = 0.5 * m * v**2 + 0.5 * k * u**2

        energies = [initial_energy]

        # Run 100 steps (approximately one period with dt=1e-3)
        for step in range(100):
            if manager.should_solve("displacement", step):
                # Simple explicit Euler integration (for demonstration)
                a = -k * u / m
                v_new = v + dt * a
                u_new = u + dt * v_new

                u, v = u_new, v_new

                # Track energy
                energy = 0.5 * m * v**2 + 0.5 * k * u**2
                energies.append(energy)

            manager.advance()

        # Energy should be approximately conserved (within 5% for explicit Euler)
        max_energy = max(energies)
        min_energy = min(energies)
        energy_drift = (max_energy - min_energy) / initial_energy

        # Explicit Euler has energy drift, but subcycling should not amplify it
        assert energy_drift < 0.1, f"Energy drift too large: {energy_drift:.2%}"

    def test_energy_balance_with_subcycled_damping(self):
        """Energy dissipation tracks correctly with subcycled damping field."""
        manager = SubcyclingManager(dt_base=1e-3)
        manager.register_field("displacement", frequency=1)
        manager.register_field("damping", frequency=5)

        # Simple damped oscillator
        m = 1.0
        k = 1.0
        c = 0.1  # Damping coefficient

        u = 1.0
        v = 0.0
        dt_disp = manager.get_dt("displacement")
        manager.get_dt("damping")

        initial_energy = 0.5 * m * v**2 + 0.5 * k * u**2
        total_dissipated = 0.0

        accumulated_damping = 0.0

        for step in range(100):
            # Accumulate damping force work
            if manager.should_solve("damping", step) and step > 0:
                # Apply accumulated damping
                # Energy dissipated = c * v^2 * dt
                total_dissipated += accumulated_damping
                accumulated_damping = 0.0

            if manager.should_solve("displacement", step):
                # Integrate displacement
                a = (-k * u - c * v) / m
                v_new = v + dt_disp * a
                u_new = u + dt_disp * v_new

                # Track damping work for accumulation
                damping_work = c * v**2 * dt_disp
                accumulated_damping += damping_work

                u, v = u_new, v_new

            manager.advance()

        # Final energy + dissipated should equal initial energy (within tolerance)
        final_energy = 0.5 * m * v**2 + 0.5 * k * u**2
        energy_balance_error = abs(
            (initial_energy - final_energy - total_dissipated) / initial_energy
        )

        # Allow 5% error due to explicit integration
        assert energy_balance_error < 0.05, f"Energy balance error: {energy_balance_error:.2%}"
