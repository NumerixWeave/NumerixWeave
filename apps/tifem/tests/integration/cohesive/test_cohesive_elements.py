"""2-D ``CohesiveElements``: frame objectivity and secant unloading.

The Jacobian and local frame share the current configuration, so rigid rotation gives
no spurious traction; damage is frozen at the peak separation, so unloading follows
the secant to the origin with no energy recovery (modes I and II).
"""

import gc

import numpy as np
import pytest
import taichi as ti


@pytest.fixture
def taichi_f32():
    """Initialize Taichi for testing (CPU for deterministic results).

    Note: Resets and reinits at start, but reinitializes with session defaults
    at the end to not break subsequent tests.
    """
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f32)
    yield
    # Restore session defaults so subsequent tests work
    gc.collect()
    ti.reset()
    ti.init(default_fp=ti.f64, arch=ti.cpu)


def _rotation_matrix(angle_deg: float) -> np.ndarray:
    """Return a 2x2 rotation matrix for the given angle in degrees."""
    theta = np.radians(angle_deg)
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


class TestCohesiveJacobianFrameObjectivity:
    """CohesiveElements Jacobian/frame configuration consistency."""

    def test_rotating_body_no_spurious_traction(self, taichi_f32):
        """Objectivity — rotating body test shows no spurious traction under rigid rotation."""
        from tifem.Elements.CohesiveElements import CohesiveElements

        gap = 0.01  # 1% of element length — small but non-zero initial thickness

        for angle in [30.0, 45.0, 90.0, 135.0, 180.0]:
            R = _rotation_matrix(angle)

            cohesive = CohesiveElements(n_elements=1, n_gauss_points=2)
            cohesive.set_material(
                sigma_max_n=50e6,
                sigma_max_t=50e6,
                G_IC=200,
                G_IIC=600,
                K_penalty=1e9,
            )

            x = ti.Vector.field(2, dtype=ti.f32, shape=4)
            u = ti.Vector.field(2, dtype=ti.f32, shape=4)
            f = ti.Vector.field(2, dtype=ti.f32, shape=4)

            # Reference positions with non-zero thickness
            ref_positions = np.array(
                [
                    [0.0, 0.0],  # bottom left
                    [1.0, 0.0],  # bottom right
                    [1.0, gap],  # top right
                    [0.0, gap],  # top left
                ],
                dtype=np.float32,
            )

            # Apply rigid rotation: current = R * ref  =>  u = R * ref - ref
            for i in range(4):
                X_i = ref_positions[i]
                x_cur = R @ X_i
                u_i = x_cur - X_i
                x[i] = X_i.tolist()
                u[i] = u_i.astype(np.float32).tolist()

            connectivity = np.array([[0, 1, 2, 3]], dtype=np.int32)
            cohesive.set_connectivity(connectivity)

            f.fill(0.0)
            cohesive.compute_internal_forces(x, u, f)

            # --- Also compute forces for the unrotated case (angle=0) ---
            cohesive_ref = CohesiveElements(n_elements=1, n_gauss_points=2)
            cohesive_ref.set_material(
                sigma_max_n=50e6,
                sigma_max_t=50e6,
                G_IC=200,
                G_IIC=600,
                K_penalty=1e9,
            )

            x_ref = ti.Vector.field(2, dtype=ti.f32, shape=4)
            u_ref = ti.Vector.field(2, dtype=ti.f32, shape=4)
            f_ref = ti.Vector.field(2, dtype=ti.f32, shape=4)

            for i in range(4):
                x_ref[i] = ref_positions[i].tolist()
                u_ref[i] = [0.0, 0.0]

            cohesive_ref.set_connectivity(connectivity)

            f_ref.fill(0.0)
            cohesive_ref.compute_internal_forces(x_ref, u_ref, f_ref)

            # The force magnitudes should match (forces just rotate with the body)
            f_rot = f.to_numpy()
            f_unrot = f_ref.to_numpy()

            # Compare force magnitudes at each node
            for node in range(4):
                mag_rot = np.linalg.norm(f_rot[node])
                mag_unrot = np.linalg.norm(f_unrot[node])
                assert np.isclose(mag_rot, mag_unrot, rtol=1e-3, atol=1e-6), (
                    f"angle={angle}deg, node={node}: "
                    f"|F_rot|={mag_rot:.6e} vs |F_unrot|={mag_unrot:.6e}"
                )

            # Also verify total force magnitude is negligible relative to
            # individual nodal forces (global equilibrium).
            total_force = f_rot.sum(axis=0)
            max_nodal = np.max(np.linalg.norm(f_rot, axis=1))
            if max_nodal > 1e-10:
                assert np.linalg.norm(total_force) / max_nodal < 1e-3, (
                    f"angle={angle}deg: global equilibrium violated, "
                    f"total={total_force}, max_nodal={max_nodal:.6e}"
                )

    def test_rotating_body_zero_opening_negligible_traction(self, taichi_f32):
        """Additional objectivity test: for an initially zero-thickness element (coincident top/bottom), rigid rotation should produce zero forces regardless, because the separation is exactly zero."""
        from tifem.Elements.CohesiveElements import CohesiveElements

        for angle in [45.0, 90.0, 180.0]:
            R = _rotation_matrix(angle)

            cohesive = CohesiveElements(n_elements=1, n_gauss_points=2)
            cohesive.set_material(
                sigma_max_n=50e6,
                sigma_max_t=50e6,
                G_IC=200,
                G_IIC=600,
                K_penalty=1e9,
            )

            x = ti.Vector.field(2, dtype=ti.f32, shape=4)
            u = ti.Vector.field(2, dtype=ti.f32, shape=4)
            f = ti.Vector.field(2, dtype=ti.f32, shape=4)

            # Coincident geometry (zero gap)
            ref_positions = np.array(
                [
                    [0.0, 0.0],
                    [1.0, 0.0],
                    [1.0, 0.0],
                    [0.0, 0.0],
                ],
                dtype=np.float32,
            )

            for i in range(4):
                X_i = ref_positions[i]
                x_cur = R @ X_i
                u_i = x_cur - X_i
                x[i] = X_i.tolist()
                u[i] = u_i.astype(np.float32).tolist()

            connectivity = np.array([[0, 1, 2, 3]], dtype=np.int32)
            cohesive.set_connectivity(connectivity)

            f.fill(0.0)
            cohesive.compute_internal_forces(x, u, f)

            f_np = f.to_numpy()
            max_force = np.max(np.abs(f_np))
            assert max_force < 1e-3, (
                f"angle={angle}deg: non-negligible force {max_force:.6e} "
                f"for zero-gap rigid rotation"
            )

    def test_jacobian_frame_same_configuration(self, taichi_f32):
        """Jacobian and frame computed from same configuration."""
        from tifem.Elements.CohesiveElements import CohesiveElements

        K_pen = 1e9
        sigma_max_n = 50e6
        G_IC = 200

        # Compute elastic stiffness and threshold
        delta_n_f = 2.0 * G_IC / sigma_max_n
        shape_parameter = 0.25
        K_n = max(K_pen, sigma_max_n / (shape_parameter * delta_n_f))
        delta_n_0 = sigma_max_n / K_n

        # Small opening well within elastic regime
        opening = 0.05 * delta_n_0

        connectivity = np.array([[0, 1, 2, 3]], dtype=np.int32)

        # --- Case 1: reference length 1.0, stretch to current length 1.5 ---
        cohesive1 = CohesiveElements(n_elements=1, n_gauss_points=2)
        cohesive1.set_material(
            sigma_max_n=sigma_max_n,
            sigma_max_t=sigma_max_n,
            G_IC=G_IC,
            G_IIC=G_IC,
            K_penalty=K_pen,
        )

        x1 = ti.Vector.field(2, dtype=ti.f32, shape=4)
        u1 = ti.Vector.field(2, dtype=ti.f32, shape=4)
        f1 = ti.Vector.field(2, dtype=ti.f32, shape=4)

        # Coincident reference geometry, length 1.0
        x1[0] = [0.0, 0.0]
        x1[1] = [1.0, 0.0]
        x1[2] = [1.0, 0.0]
        x1[3] = [0.0, 0.0]

        # Stretch bottom by 0.5 in x, plus uniform small opening in y
        u1[0] = [0.0, 0.0]
        u1[1] = [0.5, 0.0]
        u1[2] = [0.5, opening]
        u1[3] = [0.0, opening]

        cohesive1.set_connectivity(connectivity)
        f1.fill(0.0)
        cohesive1.compute_internal_forces(x1, u1, f1)

        # --- Case 2: reference length 1.5 (= current), no stretch ---
        cohesive2 = CohesiveElements(n_elements=1, n_gauss_points=2)
        cohesive2.set_material(
            sigma_max_n=sigma_max_n,
            sigma_max_t=sigma_max_n,
            G_IC=G_IC,
            G_IIC=G_IC,
            K_penalty=K_pen,
        )

        x2 = ti.Vector.field(2, dtype=ti.f32, shape=4)
        u2 = ti.Vector.field(2, dtype=ti.f32, shape=4)
        f2 = ti.Vector.field(2, dtype=ti.f32, shape=4)

        # Coincident reference geometry, length 1.5 (matching case 1 current)
        x2[0] = [0.0, 0.0]
        x2[1] = [1.5, 0.0]
        x2[2] = [1.5, 0.0]
        x2[3] = [0.0, 0.0]

        # Same opening, no stretch
        u2[0] = [0.0, 0.0]
        u2[1] = [0.0, 0.0]
        u2[2] = [0.0, opening]
        u2[3] = [0.0, opening]

        cohesive2.set_connectivity(connectivity)
        f2.fill(0.0)
        cohesive2.compute_internal_forces(x2, u2, f2)

        # Both cases have identical current configurations:
        #   bottom: (0,0)-(1.5,0), top: (0,opening)-(1.5,opening)
        # If Jacobian uses current config in both: forces match
        # If Jacobian uses reference config: case 1 uses L=1.0, case 2 uses L=1.5

        f1_np = f1.to_numpy()
        f2_np = f2.to_numpy()

        total_fy_case1 = np.sum(np.abs(f1_np[:, 1]))
        total_fy_case2 = np.sum(np.abs(f2_np[:, 1]))

        assert total_fy_case1 > 0, "No forces generated in stretched case"
        assert total_fy_case2 > 0, "No forces generated in reference case"

        ratio = total_fy_case1 / total_fy_case2
        assert np.isclose(ratio, 1.0, rtol=0.05), (
            f"Jacobian config mismatch: force ratio = {ratio:.4f}, "
            f"expected ~1.0 (both use current-config Jacobian), "
            f"would be ~0.667 if case 1 used reference-config Jacobian"
        )

    def test_coincident_geometry_elastic_response_unchanged(self, taichi_f32):
        """Coincident initial geometry (zero gap) gives the expected elastic stiffness, damage onset and mixed-mode response; the reference and current lengths coincide when u=0 for the bottom nodes."""
        from tifem.Elements.CohesiveElements import CohesiveElements

        # --- test_1 equivalent: elastic stiffness ---
        cohesive = CohesiveElements(n_elements=1, n_gauss_points=2)
        K_pen = 1e9
        sigma_max_n = 50e6
        G_IC = 200
        cohesive.set_material(
            sigma_max_n=sigma_max_n,
            sigma_max_t=sigma_max_n,
            G_IC=G_IC,
            G_IIC=G_IC,
            K_penalty=K_pen,
        )

        x = ti.Vector.field(2, dtype=ti.f32, shape=4)
        u = ti.Vector.field(2, dtype=ti.f32, shape=4)
        f = ti.Vector.field(2, dtype=ti.f32, shape=4)

        x[0] = [0.0, 0.0]
        x[1] = [1.0, 0.0]
        x[2] = [1.0, 0.0]
        x[3] = [0.0, 0.0]

        delta_n_f = 2.0 * G_IC / sigma_max_n
        shape_parameter = 0.25
        K_n = max(K_pen, sigma_max_n / (shape_parameter * delta_n_f))
        delta_n_0 = sigma_max_n / K_n
        delta = 0.1 * delta_n_0

        u[0] = [0.0, 0.0]
        u[1] = [0.0, 0.0]
        u[2] = [0.0, delta]
        u[3] = [0.0, delta]

        connectivity = np.array([[0, 1, 2, 3]], dtype=np.int32)
        cohesive.set_connectivity(connectivity)

        f.fill(0.0)
        cohesive.compute_internal_forces(x, u, f)

        expected_force = K_n * delta * 1.0  # area = 1.0
        actual_force_top = f[2][1] + f[3][1]
        assert np.isclose(actual_force_top, expected_force, rtol=0.01), (
            f"Elastic stiffness check failed: {actual_force_top} vs {expected_force}"
        )

        # --- test_6 equivalent: compression no damage ---
        cohesive2 = CohesiveElements(n_elements=1, n_gauss_points=2)
        cohesive2.set_material(
            sigma_max_n=50e6,
            sigma_max_t=50e6,
            G_IC=200,
            G_IIC=600,
            K_penalty=1e9,
        )

        x2 = ti.Vector.field(2, dtype=ti.f32, shape=4)
        u2 = ti.Vector.field(2, dtype=ti.f32, shape=4)
        f2 = ti.Vector.field(2, dtype=ti.f32, shape=4)

        x2[0] = [0.0, 0.0]
        x2[1] = [1.0, 0.0]
        x2[2] = [1.0, 0.0]
        x2[3] = [0.0, 0.0]

        u2[0] = [0.0, 0.0]
        u2[1] = [0.0, 0.0]
        u2[2] = [0.0, -0.01]
        u2[3] = [0.0, -0.01]

        cohesive2.set_connectivity(connectivity)

        f2.fill(0.0)
        cohesive2.compute_internal_forces(x2, u2, f2)
        damage = cohesive2.get_damage_field()
        assert np.all(damage < 1e-10), f"Damage in compression: {damage}"

        # --- test_8 equivalent: initialization ---
        cohesive3 = CohesiveElements(n_elements=10, n_gauss_points=2)
        damage = cohesive3.get_damage_field()
        assert np.all(damage == 0.0), "Initial damage not zero"

        # --- test_9 equivalent: reset state ---
        cohesive4 = CohesiveElements(n_elements=1, n_gauss_points=2)
        cohesive4.set_material(50e6, 50e6, 200, 600, 1e9)

        x4 = ti.Vector.field(2, dtype=ti.f32, shape=4)
        u4 = ti.Vector.field(2, dtype=ti.f32, shape=4)
        f4 = ti.Vector.field(2, dtype=ti.f32, shape=4)

        x4[0] = [0.0, 0.0]
        x4[1] = [1.0, 0.0]
        x4[2] = [1.0, 0.0]
        x4[3] = [0.0, 0.0]
        u4[2] = [0.0, 0.1]
        u4[3] = [0.0, 0.1]

        cohesive4.set_connectivity(connectivity)

        f4.fill(0.0)
        cohesive4.compute_internal_forces(x4, u4, f4)
        assert np.any(cohesive4.get_damage_field() > 0.0), "No damage occurred"

        cohesive4.reset_state()
        assert np.all(cohesive4.get_damage_field() == 0.0), "Damage not reset"
        assert np.all(cohesive4.get_max_separation_field() == 0.0), "Max sep not reset"


@pytest.fixture
def taichi_f64():
    """Initialize Taichi for testing (CPU for deterministic results)."""
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    yield
    gc.collect()
    ti.reset()
    ti.init(default_fp=ti.f64, arch=ti.cpu)


def _make_single_element(dtype=ti.f64):
    """Helper: create a single cohesive element with unit-length geometry.

    Returns (cohesive, x, u, f, material_params) where material_params is a
    dict containing derived quantities useful for assertions.
    """
    from tifem.Elements.CohesiveElements import CohesiveElements

    cohesive = CohesiveElements(n_elements=1, n_gauss_points=1, dtype=dtype)

    sigma_max_n = 50e6  # Pa
    sigma_max_t = 50e6
    G_IC = 200.0  # J/m^2
    G_IIC = 600.0
    K_penalty = 1e9  # Pa/m

    cohesive.set_material(
        sigma_max_n=sigma_max_n,
        sigma_max_t=sigma_max_t,
        G_IC=G_IC,
        G_IIC=G_IIC,
        K_penalty=K_penalty,
    )

    # Fields
    x = ti.Vector.field(2, dtype=dtype, shape=4)
    u = ti.Vector.field(2, dtype=dtype, shape=4)
    f = ti.Vector.field(2, dtype=dtype, shape=4)

    # Unit-length cohesive element (zero-thickness interface)
    x[0] = [0.0, 0.0]  # bottom left
    x[1] = [1.0, 0.0]  # bottom right
    x[2] = [1.0, 0.0]  # top right  (initially coincident)
    x[3] = [0.0, 0.0]  # top left   (initially coincident)

    connectivity = np.array([[0, 1, 2, 3]], dtype=np.int32)
    cohesive.set_connectivity(connectivity)

    # Derived material parameters (mirrors logic in set_material)
    delta_n_f = 2.0 * G_IC / sigma_max_n
    delta_t_f = 2.0 * G_IIC / sigma_max_t
    shape_parameter = 0.25
    K_n = max(K_penalty, sigma_max_n / (shape_parameter * delta_n_f))
    K_t = max(K_penalty, sigma_max_t / (shape_parameter * delta_t_f))
    delta_n_0 = sigma_max_n / K_n

    params = {
        "sigma_max_n": sigma_max_n,
        "sigma_max_t": sigma_max_t,
        "G_IC": G_IC,
        "G_IIC": G_IIC,
        "K_penalty": K_penalty,
        "delta_n_f": delta_n_f,
        "delta_t_f": delta_t_f,
        "K_n": K_n,
        "K_t": K_t,
        "delta_n_0": delta_n_0,
    }

    return cohesive, x, u, f, params


def _apply_normal_opening(u, delta):
    """Set displacement field for uniform normal (y-direction) opening."""
    u[0] = [0.0, 0.0]
    u[1] = [0.0, 0.0]
    u[2] = [0.0, delta]
    u[3] = [0.0, delta]


def _apply_tangential_sliding(u, delta):
    """Set displacement field for uniform tangential (x-direction) sliding."""
    u[0] = [0.0, 0.0]
    u[1] = [0.0, 0.0]
    u[2] = [delta, 0.0]
    u[3] = [delta, 0.0]


def _total_top_force(f, direction):
    """Sum of forces on top surface nodes in the given direction (0=x, 1=y)."""
    return float(f[2][direction]) + float(f[3][direction])


class TestCohesiveSecantUnloading:
    """CohesiveElements secant unloading and history tracking."""

    # ------------------------------------------------------------------
    # Test 1: Loading-unloading cycle — energy dissipation is monotonic
    # ------------------------------------------------------------------
    def test_loading_unloading_cycle_no_energy_recovery(self, taichi_f64):
        """Loading-unloading cycle shows no energy recovery."""
        cohesive, x, u, f, params = _make_single_element()

        delta_n_f = params["delta_n_f"]

        # Phase 1: load to 50% of delta_n_f  (well into softening)
        n_load = 80
        peak_delta = 0.5 * delta_n_f
        load_deltas = np.linspace(0.0, peak_delta, n_load)

        # Phase 2: unload back to 10% of peak (not fully closed)
        n_unload = 60
        unload_deltas = np.linspace(peak_delta, 0.1 * peak_delta, n_unload)

        all_deltas = np.concatenate([load_deltas, unload_deltas[1:]])  # avoid duplicate peak

        # Track work and force for energy analysis
        prev_delta = 0.0
        prev_force = 0.0
        cumulative_work = 0.0
        work_history = []

        for delta in all_deltas:
            _apply_normal_opening(u, delta)
            f.fill(0.0)
            cohesive.compute_internal_forces(x, u, f)

            force = _total_top_force(f, 1)  # y-direction
            d_delta = delta - prev_delta

            # Trapezoidal integration of work
            cumulative_work += 0.5 * (force + prev_force) * d_delta
            work_history.append(cumulative_work)

            prev_delta = delta
            prev_force = force

        work_history = np.array(work_history)

        # During unloading, work decreases (force positive, d_delta negative)
        # but the DISSIPATED energy (= total work input minus recoverable
        # elastic energy) must never decrease.
        #
        # For secant unloading to the origin the recoverable energy at
        # separation delta with frozen damage d is:
        #   E_recoverable = 0.5 * (1-d) * K_n * delta^2
        #
        # Dissipated = cumulative_work - E_recoverable
        # This must be monotonically non-decreasing.

        damage_at_peak = cohesive.get_damage_field()[0, 0]
        assert damage_at_peak > 0.1, f"Expected significant damage at peak, got {damage_at_peak}"

        # Compute dissipated energy at each step
        K_n = params["K_n"]
        dissipated = []
        for i, delta in enumerate(all_deltas):
            # During unloading, damage is frozen (secant stiffness)
            # Recoverable elastic energy at current separation
            e_recoverable = 0.5 * (1.0 - damage_at_peak) * K_n * delta**2
            # For loading steps before peak, damage evolves — but we still
            # want monotonicity of dissipated energy overall.
            # Use the simple bound: dissipated = work - recoverable >= 0
            dissipated.append(work_history[i] - e_recoverable)

        dissipated = np.array(dissipated)

        # During unloading phase (after peak), dissipated energy must be
        # monotonically non-decreasing (within numerical tolerance).
        unload_start_idx = n_load - 1  # index of peak
        unload_dissipated = dissipated[unload_start_idx:]
        diffs = np.diff(unload_dissipated)

        # Allow tiny numerical tolerance for f64
        assert np.all(diffs >= -1e-6), (
            f"Energy recovery detected during unloading! "
            f"Min dissipation increment: {diffs.min():.6e}"
        )

        # Also verify total dissipated energy is positive
        assert dissipated[-1] > 0, "Total dissipated energy should be positive"

    # ------------------------------------------------------------------
    # Test 2: delta_max correctly tracks maximum separation
    # ------------------------------------------------------------------
    def test_delta_max_correctly_tracks_maximum_separation(self, taichi_f64):
        """delta_max correctly tracks maximum separation."""
        cohesive, x, u, f, params = _make_single_element()

        delta_n_f = params["delta_n_f"]
        params["delta_n_0"]

        # Phase 1: load up to 40% of delta_n_f
        peak1 = 0.4 * delta_n_f
        load_deltas = np.linspace(0.0, peak1, 30)

        max_delta_m_values = []

        for delta in load_deltas:
            _apply_normal_opening(u, delta)
            f.fill(0.0)
            cohesive.compute_internal_forces(x, u, f)
            mdm = cohesive.get_max_separation_field()[0, 0]
            max_delta_m_values.append(mdm)

        # max_delta_m should be monotonically non-decreasing during loading
        mdm_load = np.array(max_delta_m_values)
        diffs_load = np.diff(mdm_load)
        assert np.all(diffs_load >= -1e-12), (
            f"max_delta_m decreased during loading! Min diff: {diffs_load.min()}"
        )

        # Record the peak max_delta_m
        peak_mdm = mdm_load[-1]
        assert peak_mdm > 0, "max_delta_m should be positive after loading"

        # Phase 2: unload back to 20% of peak
        unload_deltas = np.linspace(peak1, 0.2 * peak1, 20)
        for delta in unload_deltas[1:]:
            _apply_normal_opening(u, delta)
            f.fill(0.0)
            cohesive.compute_internal_forces(x, u, f)
            mdm = cohesive.get_max_separation_field()[0, 0]

            # max_delta_m must NOT decrease during unloading
            assert mdm >= peak_mdm - 1e-12, (
                f"max_delta_m decreased during unloading: {mdm} < {peak_mdm}"
            )

        # Phase 3: reload past the previous peak to 60% of delta_n_f
        peak2 = 0.6 * delta_n_f
        reload_deltas = np.linspace(0.2 * peak1, peak2, 30)
        for delta in reload_deltas[1:]:
            _apply_normal_opening(u, delta)
            f.fill(0.0)
            cohesive.compute_internal_forces(x, u, f)

        final_mdm = cohesive.get_max_separation_field()[0, 0]

        # After loading past prior peak, max_delta_m should have increased
        assert final_mdm > peak_mdm + 1e-12, (
            f"max_delta_m did not increase on reload past peak: "
            f"final={final_mdm}, prior_peak={peak_mdm}"
        )

    # ------------------------------------------------------------------
    # Test 3: Secant stiffness applied correctly on unloading
    # ------------------------------------------------------------------
    def test_secant_stiffness_applied_correctly_on_unloading(self, taichi_f64):
        """Secant stiffness applied correctly on unloading path."""
        cohesive, x, u, f, params = _make_single_element()

        delta_n_f = params["delta_n_f"]
        K_n = params["K_n"]

        # Load to 50% of delta_n_f to create partial damage
        peak_delta = 0.5 * delta_n_f
        n_steps = 60
        load_deltas = np.linspace(0.0, peak_delta, n_steps)

        for delta in load_deltas:
            _apply_normal_opening(u, delta)
            f.fill(0.0)
            cohesive.compute_internal_forces(x, u, f)

        # Record damage at peak
        damage_at_peak = cohesive.get_damage_field()[0, 0]
        assert damage_at_peak > 0.05, f"Expected noticeable damage at peak, got {damage_at_peak}"
        assert damage_at_peak < 0.99, (
            f"Element nearly fully damaged, test not meaningful: d={damage_at_peak}"
        )

        # K_secant = (1 - d_peak) * K_n
        K_secant = (1.0 - damage_at_peak) * K_n

        # Unload to several intermediate points and check force linearity
        unload_fractions = [0.8, 0.6, 0.4, 0.2]
        for frac in unload_fractions:
            delta = frac * peak_delta
            _apply_normal_opening(u, delta)
            f.fill(0.0)
            cohesive.compute_internal_forces(x, u, f)

            measured_force = _total_top_force(f, 1)
            # For 1 GP (weight=2) on a unit-length element:
            #   detJ = L/2 = 0.5
            #   F = T * detJ * weight = T * 0.5 * 2 = T * 1
            #   T = K_secant * delta
            # So expected_force = K_secant * delta * 1.0
            expected_force = K_secant * delta

            # Check that the damage did NOT change (still frozen at peak)
            current_damage = cohesive.get_damage_field()[0, 0]
            assert abs(current_damage - damage_at_peak) < 1e-10, (
                f"Damage changed during unloading at frac={frac}: "
                f"{current_damage} vs {damage_at_peak}"
            )

            # Check force matches secant stiffness prediction
            rtol = 1e-4
            assert abs(measured_force - expected_force) < rtol * abs(expected_force) + 1e-10, (
                f"Force at delta={delta:.6e} (frac={frac}): "
                f"measured={measured_force:.6e}, expected={expected_force:.6e}, "
                f"rel_err={abs(measured_force - expected_force) / abs(expected_force):.6e}"
            )

    # ------------------------------------------------------------------
    # Test 4: Tangential secant stiffness on unloading (pure mode II)
    # ------------------------------------------------------------------
    def test_tangential_secant_stiffness_on_unloading(self, taichi_f64):
        """Mode-II unloading follows the tangential secant stiffness."""
        cohesive, x, u, f, params = _make_single_element()

        delta_t_f = params["delta_t_f"]
        K_t = params["K_t"]

        # Load in tangential direction to 50% of delta_t_f
        peak_delta = 0.5 * delta_t_f
        n_steps = 60
        load_deltas = np.linspace(0.0, peak_delta, n_steps)

        for delta in load_deltas:
            _apply_tangential_sliding(u, delta)
            f.fill(0.0)
            cohesive.compute_internal_forces(x, u, f)

        damage_at_peak = cohesive.get_damage_field()[0, 0]
        assert damage_at_peak > 0.05, (
            f"Expected noticeable damage at tangential peak, got {damage_at_peak}"
        )

        K_secant_t = (1.0 - damage_at_peak) * K_t

        # Unload and verify secant stiffness in tangential direction
        unload_fractions = [0.8, 0.6, 0.4, 0.2]
        for frac in unload_fractions:
            delta = frac * peak_delta
            _apply_tangential_sliding(u, delta)
            f.fill(0.0)
            cohesive.compute_internal_forces(x, u, f)

            # Tangential force is in x-direction
            measured_force = _total_top_force(f, 0)
            expected_force = K_secant_t * delta

            current_damage = cohesive.get_damage_field()[0, 0]
            assert abs(current_damage - damage_at_peak) < 1e-10, (
                f"Damage changed during tangential unloading at frac={frac}"
            )

            rtol = 1e-4
            assert abs(measured_force - expected_force) < rtol * abs(expected_force) + 1e-10, (
                f"Tangential force at frac={frac}: "
                f"measured={measured_force:.6e}, expected={expected_force:.6e}"
            )

    # ------------------------------------------------------------------
    # Test 5: Tangential loading-unloading energy monotonicity
    # ------------------------------------------------------------------
    def test_tangential_loading_unloading_energy_monotonic(self, taichi_f64):
        """Mode-II dissipation is monotonic over a loading-unloading cycle."""
        cohesive, x, u, f, params = _make_single_element()

        delta_t_f = params["delta_t_f"]

        peak_delta = 0.5 * delta_t_f
        n_load = 80
        n_unload = 60
        load_deltas = np.linspace(0.0, peak_delta, n_load)
        unload_deltas = np.linspace(peak_delta, 0.1 * peak_delta, n_unload)
        all_deltas = np.concatenate([load_deltas, unload_deltas[1:]])

        prev_delta = 0.0
        prev_force = 0.0
        cumulative_work = 0.0
        work_history = []

        for delta in all_deltas:
            _apply_tangential_sliding(u, delta)
            f.fill(0.0)
            cohesive.compute_internal_forces(x, u, f)

            force = _total_top_force(f, 0)  # x-direction for tangential
            d_delta = delta - prev_delta
            cumulative_work += 0.5 * (force + prev_force) * d_delta
            work_history.append(cumulative_work)

            prev_delta = delta
            prev_force = force

        work_history = np.array(work_history)

        # During unloading cumulative work decreases, but dissipated energy
        # (work minus stored elastic energy) should not decrease.
        damage_at_peak = cohesive.get_damage_field()[0, 0]
        K_t = params["K_t"]

        dissipated = []
        for i, delta in enumerate(all_deltas):
            e_recoverable = 0.5 * (1.0 - damage_at_peak) * K_t * delta**2
            dissipated.append(work_history[i] - e_recoverable)

        dissipated = np.array(dissipated)
        unload_start_idx = n_load - 1
        unload_dissipated = dissipated[unload_start_idx:]
        diffs = np.diff(unload_dissipated)

        assert np.all(diffs >= -1e-6), (
            f"Tangential energy recovery detected! Min diff: {diffs.min():.6e}"
        )
        assert dissipated[-1] > 0, "Total tangential dissipated energy should be positive"
