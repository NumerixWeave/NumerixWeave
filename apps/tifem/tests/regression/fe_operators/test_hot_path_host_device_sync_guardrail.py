"""No host-device synchronization in the BC-application and damage-seeding hot paths.

``tifem.utils.sync_audit`` records every to_numpy / from_numpy / copy_from;
none may occur outside the setup/IO allow-lists, and the audit itself detects
transfers and ignores pure kernels.
"""

from contextlib import contextmanager

import numpy as np
import pytest
import taichi as ti

from tifem.utils.sync_audit import (
    disable_sync_audit,
    enable_sync_audit,
    get_hotspots,
    get_sync_counts,
    get_sync_report,
    reset_sync_counts,
)

# -----------------------------------------------------------------------------
# Allow-list of known acceptable sync calls (setup/IO only)
# -----------------------------------------------------------------------------

# Setup-only sync calls that are acceptable
SETUP_ALLOWLIST = {
    # BC setup (one-time initialization)
    "set_dirichlet_bc",
    "set_prescribed_values",
    "_build_fixed_node_indices",
    "_build_fixed_dof_indices",
    "__init__",
    # Mesh/field initialization
    "from_numpy",  # During setup phase only
    # UniformNodeGrid construction (one-time)
    "UniformNodeGrid",
    "load_gaussians",
}

# IO-only sync calls that are acceptable
IO_ALLOWLIST = {
    "get_temperature_numpy",
    "get_displacement_numpy",
    "get_stress_numpy",
    "write_vtk",
    "save_results",
    "callback",  # Output callbacks at sampling intervals
}


# -----------------------------------------------------------------------------
# Test Fixtures
# -----------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def reset_audit():
    """Reset audit state before each test."""
    disable_sync_audit()
    reset_sync_counts()
    yield
    disable_sync_audit()
    reset_sync_counts()


@contextmanager
def sync_tracking():
    """Context manager to track sync calls in a code block."""
    enable_sync_audit()
    reset_sync_counts()
    try:
        yield
    finally:
        pass  # Keep tracking enabled to check counts


def is_allowed_call_site(call_site: str) -> bool:
    """Check if a sync call is in the allowlist (setup or IO)."""
    return any(allowed in call_site for allowed in SETUP_ALLOWLIST | IO_ALLOWLIST)


def assert_no_hot_path_sync(phase_name: str = "hot path"):
    """Assert that no unexpected sync calls occurred.

    Raises AssertionError with detailed report if sync calls detected
    that are not in the allowlist.
    """
    counts = get_sync_counts()
    total = sum(counts.values())

    if total == 0:
        return  # No sync at all - perfect

    # Check if all sync calls are in allowlist
    hotspots = get_hotspots(top_n=100)
    violations = []

    for method, call_site, count in hotspots:
        if not is_allowed_call_site(call_site):
            violations.append((method, call_site, count))

    if violations:
        report = get_sync_report(verbose=True)
        violation_summary = "\n".join(
            f"  - {method}: {call_site} ({count}x)" for method, call_site, count in violations
        )
        pytest.fail(
            f"Host-device sync detected in {phase_name}!\n"
            f"Unexpected sync calls:\n{violation_summary}\n\n"
            f"Full report:\n{report}"
        )


# -----------------------------------------------------------------------------
# Hot paths
# -----------------------------------------------------------------------------


class TestBCHotPathSync:
    def test_apply_bc_kernel_no_sync(self):
        from tifem.fe_operators.bc import (
            apply_bc_kernel_prescribed_scalar,
            apply_bc_kernel_scalar,
        )

        # Create minimal test fields
        n = 10
        vec_scalar = ti.field(dtype=ti.f64, shape=(n,))
        bc_mask = ti.field(dtype=ti.i32, shape=(n,))
        bc_values = ti.field(dtype=ti.f64, shape=(n,))

        # Initialize (setup phase - sync allowed)
        vec_scalar.fill(1.0)
        bc_mask.from_numpy(np.array([1, 0, 0, 1, 0, 0, 1, 0, 0, 1], dtype=np.int32))
        bc_values.from_numpy(np.array([0.0, 0, 0, 0.5, 0, 0, 1.0, 0, 0, 1.5], dtype=np.float64))

        # Now track sync during hot-path operations
        with sync_tracking():
            # Hot path: apply BC kernels repeatedly
            for _ in range(10):
                apply_bc_kernel_scalar(vec_scalar, bc_mask)
                apply_bc_kernel_prescribed_scalar(vec_scalar, bc_mask, bc_values)

            assert_no_hot_path_sync("BC application kernels")


class TestDamageSeederHotPathSync:
    def test_accumulate_all_no_sync(self):
        from tiprpo.pre.damage_seeding import (
            DamageSeeder,
            UniformNodeGrid,
        )

        # Create minimal test mesh (cube with 8 nodes)
        n_nodes = 27  # 3x3x3 grid
        position = ti.Vector.field(3, dtype=ti.f32, shape=(n_nodes,))
        damage = ti.field(dtype=ti.f32, shape=(n_nodes,))

        # Initialize positions (setup phase)
        @ti.kernel
        def init_positions():
            for i in range(n_nodes):
                ix = i // 9
                iy = (i // 3) % 3
                iz = i % 3
                position[i] = ti.Vector([float(ix), float(iy), float(iz)])

        init_positions()

        # Setup grid and seeder (setup phase - sync allowed here)
        grid = UniformNodeGrid(position, cell_size=1.5, pad=0.5)
        seeder = DamageSeeder(position, damage, grid, max_K=5)

        # Load some Gaussian parameters
        params = np.array(
            [
                [
                    1.0,
                    1.0,
                    1.0,  # p0
                    0.5,
                    0.5,
                    0.5,  # cutoff
                    0.3,
                    0.3,
                    0.3,  # decay
                    15.0,
                ],  # steepness
                [2.0, 2.0, 2.0, 0.4, 0.4, 0.4, 0.2, 0.2, 0.2, 12.0],
            ],
            dtype=np.float32,
        )
        seeder.load_gaussians(params)

        # Now track sync during hot-path operations
        with sync_tracking():
            # Hot path: accumulate damage (would be per-step if dynamic damage)
            for _ in range(5):
                seeder.reset_damage()
                seeder.accumulate_all()

            assert_no_hot_path_sync("damage accumulation")


# -----------------------------------------------------------------------------
# Diagnostic Tests
# -----------------------------------------------------------------------------


class TestSyncAuditDiagnostics:
    def test_sync_audit_detects_host_transfers(self):
        field = ti.field(dtype=ti.f64, shape=(10,))
        field.fill(1.0)

        with sync_tracking():
            _ = field.to_numpy()
            field.from_numpy(np.ones(10))

        counts = get_sync_counts()
        assert counts.get("to_numpy", 0) >= 1
        assert counts.get("from_numpy", 0) >= 1

    def test_pure_kernel_no_sync(self):
        field_a = ti.field(dtype=ti.f64, shape=(10,))
        field_b = ti.field(dtype=ti.f64, shape=(10,))

        @ti.kernel
        def copy_kernel():
            for i in field_a:
                field_b[i] = field_a[i]

        # Setup (sync allowed)
        field_a.fill(42.0)

        with sync_tracking():
            # Pure kernel - no sync expected
            for _ in range(10):
                copy_kernel()

        counts = get_sync_counts()
        # Should have zero sync calls
        assert sum(counts.values()) == 0, f"Expected no sync, got: {counts}"
