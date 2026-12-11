"""Anisotropic (per-axis) phase-field ``ell`` on the live PF operator.

Covers the assembly side of per-axis ``ell``: the isotropic-limit
regression, operator symmetry under a per-voxel ``ell`` ratio, the analytic
FISTA Lipschitz bound, and the fail-closed gates.

The host-side proof that this coefficient scheme keeps ``Gc_eff``
orientation independent lives in
``libs/ticonstit/tests/unit/pff/test_aniso_ell.py``; this file only checks
that tifft applies it consistently.
"""

from __future__ import annotations

import gc

import numpy as np
import pytest
import taichi as ti


@pytest.fixture(scope="module", autouse=True)
def _taichi_module_init() -> None:
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64)


DIMS = (6, 5, 4)
SPACING = (0.25, 0.25, 0.875)  # 3.5:1 through-thickness, like the ComBo grid
ELL_A = 0.5
ELL_Z = 1.37  # ~2.74 * ELL_A, the ADR's ratio


def _seed_state(bridge, *, seed: int = 20260901):
    """Give the lattice a non-trivial damage / history state.

    Both views must be seeded: the operator reads damage through the
    compact-DOF ``SimData.damage``, while the RHS kernel reads the
    full-lattice ``phi`` the solver mutates in place.
    """
    sd = bridge.sim_data
    rng = np.random.default_rng(seed)
    n = sd.damage.shape[0]
    compact = np.linspace(0.05, 0.9, n)
    sd.damage.from_numpy(compact)
    sd.History.from_numpy(rng.uniform(0.1, 2.0, size=n))
    phi = _phi_field(bridge)
    phi.from_numpy(rng.uniform(0.05, 0.9, size=DIMS))
    return phi


def _phi_field(bridge):
    """The full-lattice damage field the PF RHS builder expects."""
    return bridge._damage_full


def _scratch(sd, name: str):
    """Allocate a scratch lattice field for the calling test.

    Deliberately NOT cached across tests: ``make_two_pff_material_bridge``
    re-initializes the Taichi runtime per bridge, so a module-scoped field
    handle would dangle into a freed runtime and segfault on arm64 (see the
    pff-wiring-test-segfault-root-cause note). Allocating per call keeps each
    handle inside the runtime that created it; the count stays small because
    every assembly helper takes one pair.
    """
    del name
    return ti.field(sd.default_fp, shape=DIMS)


def _dense_from_lhs(bridge, sd) -> np.ndarray:
    """Materialize ``PF_LHS_Het`` column by column, without refreshing r."""
    x = _scratch(sd, "x")
    y = _scratch(sd, "y")
    n = int(np.prod(DIMS))
    basis = np.zeros(DIMS, dtype=np.float64)
    columns = []
    for j in range(n):
        basis.flat[:] = 0.0
        basis.flat[j] = 1.0
        x.from_numpy(basis)
        y.fill(0.0)
        sd.PF_LHS_Het(x)
        bridge._copy_scalar_field(y, sd.Ap_pf)
        columns.append(np.asarray(y.to_numpy(), dtype=np.float64).reshape(-1).copy())
    return np.stack(columns, axis=1)


def _dense_operator(bridge, sd, phi) -> np.ndarray:
    """Materialize the matrix-free PF operator through the production builder."""
    apply_A = bridge.pff_operator_builder(None, None, phi)
    x = _scratch(sd, "x")
    y = _scratch(sd, "y")
    n = int(np.prod(DIMS))
    basis = np.zeros(DIMS, dtype=np.float64)
    columns = []
    for j in range(n):
        basis.flat[:] = 0.0
        basis.flat[j] = 1.0
        x.from_numpy(basis)
        y.fill(0.0)
        apply_A(y, x)
        columns.append(np.asarray(y.to_numpy(), dtype=np.float64).reshape(-1).copy())
    return np.stack(columns, axis=1)


def _enable_z_widened(sd) -> None:
    sd.enable_anisotropic_pf_ell(ell_axes=(ELL_A, ELL_A, ELL_Z), ell_ref=ELL_A)


# ---------------------------------------------------------------------------
# Test 2 — isotropic-limit regression
# ---------------------------------------------------------------------------
@pytest.mark.bit_identity
def test_all_equal_axes_leave_the_scalar_path_bit_identical(make_two_pff_material_bridge):
    """``ell_axes = (ell, ell, ell)`` must not even allocate the ratio field.

    Bit-identity here is structural, not numerical: an all-equal triplet is
    normalized to ``None`` so the untouched original kernels run. Anything
    weaker would leave the isotropic campaign runs exposed to round-off drift
    from a feature they never asked for.
    """
    bridge = make_two_pff_material_bridge(dims=DIMS, ell_a=ELL_A, ell_b=ELL_A, Gc_b=2.0)
    sd = bridge.sim_data
    phi = _seed_state(bridge)

    before = _dense_operator(bridge, sd, phi)
    rhs_before = np.asarray(
        bridge.pff_rhs_builder(None, None, phi).to_numpy(), dtype=np.float64
    ).copy()
    lip_before = bridge.pff_lipschitz_provider(None, None, None)

    sd.enable_anisotropic_pf_ell(ell_axes=(ELL_A, ELL_A, ELL_A), ell_ref=ELL_A)
    assert sd.pf_ell_ratio is None, "all-equal axes must route back to the scalar path"
    assert sd.pf_ell_axes is None

    after = _dense_operator(bridge, sd, phi)
    rhs_after = np.asarray(bridge.pff_rhs_builder(None, None, phi).to_numpy(), dtype=np.float64)
    lip_after = bridge.pff_lipschitz_provider(None, None, None)

    assert np.array_equal(before, after)
    assert np.array_equal(rhs_before, rhs_after)
    assert lip_before == lip_after


def test_unit_ratio_field_reproduces_the_scalar_operator(make_two_pff_material_bridge):
    """A genuinely enabled aniso path with ``r == 1`` still equals the scalar one.

    Stronger than the routing check above: the ratio *kernels* are running, so
    this isolates a coefficient bug in ``_mult_q_domain_ratio`` /
    ``_compute_b_pf_domain_ratio`` from the dispatch decision.
    """
    bridge = make_two_pff_material_bridge(dims=DIMS, ell_a=ELL_A, ell_b=ELL_A, Gc_b=2.0)
    sd = bridge.sim_data
    phi = _seed_state(bridge)
    scalar = _dense_operator(bridge, sd, phi)
    scalar_rhs = np.asarray(
        bridge.pff_rhs_builder(None, None, phi).to_numpy(), dtype=np.float64
    ).copy()

    _enable_z_widened(sd)
    sd.set_pf_ell_ratio(np.ones(DIMS))
    # Assemble directly, NOT via pff_operator_builder: that would refresh the
    # closure and overwrite the unit ratio this test is forcing.
    unit = _dense_from_lhs(bridge, sd)
    unit_rhs = np.asarray(bridge.pff_rhs_builder(None, None, phi).to_numpy(), dtype=np.float64)

    assert np.allclose(unit, scalar, rtol=0.0, atol=1e-12)
    assert np.allclose(unit_rhs, scalar_rhs, rtol=0.0, atol=1e-12)


# ---------------------------------------------------------------------------
# Test 5 — operator structure under a per-voxel ell ratio
# ---------------------------------------------------------------------------
def test_operator_stays_symmetric_under_a_varying_ell_ratio(make_two_pff_material_bridge):
    """``D* diag(Q*r) D + diag(K_mass)`` must remain symmetric PSD.

    Symmetry is what every damage solver in the stack assumes (CG, MINRES,
    PDAS-CG, FISTA). It survives because the ratio multiplies in REAL space
    between the gradient and divergence legs; applying the same ratio after
    a constant-coefficient Laplacian would build the non-symmetric
    ``r * (-div grad)`` instead, which is why the homogeneous assembly is
    rejected outright.
    """
    bridge = make_two_pff_material_bridge(dims=DIMS, ell_a=ELL_A, ell_b=0.25, Gc_b=2.0)
    sd = bridge.sim_data
    _seed_state(bridge)
    _enable_z_widened(sd)

    rng = np.random.default_rng(7)
    ratio = rng.uniform(1.0, ELL_Z / ELL_A, size=DIMS)
    sd.set_pf_ell_ratio(ratio)

    A = _dense_from_lhs(bridge, sd)

    scale = float(np.abs(A).max())
    assert np.allclose(A, A.T, rtol=0.0, atol=1e-10 * scale)
    eigenvalues = np.linalg.eigvalsh(0.5 * (A + A.T))
    assert eigenvalues.min() > -1e-10 * scale, f"min eig {eigenvalues.min()!r}"


def test_ratio_scales_the_gradient_term_and_not_the_mass_term(make_two_pff_material_bridge):
    """A uniform ratio ``c`` must scale exactly the gradient block by ``c``.

    Written as a two-point check so it catches a ratio applied to the whole
    operator (which would also scale ``K_mass``) as well as one applied to
    neither.
    """
    bridge = make_two_pff_material_bridge(dims=DIMS, ell_a=ELL_A, ell_b=0.25, Gc_b=2.0)
    sd = bridge.sim_data
    _seed_state(bridge)
    _enable_z_widened(sd)

    def assemble(c: float) -> np.ndarray:
        sd.set_pf_ell_ratio(np.full(DIMS, c))
        return _dense_from_lhs(bridge, sd)

    a1 = assemble(1.0)
    a2 = assemble(2.0)
    # A(c) = diag(K_mass) + c * G  =>  A(2) - A(1) == G == A(1) - diag(K_mass)
    gradient_block = a2 - a1
    mass_block = a1 - gradient_block
    assert np.allclose(mass_block, np.diag(np.diag(mass_block)), atol=1e-10)
    a3 = assemble(3.0)
    assert np.allclose(a3, mass_block + 3.0 * gradient_block, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# Test 4 — analytic FISTA Lipschitz bound tracks the ratio
# ---------------------------------------------------------------------------
def test_analytic_lipschitz_bound_dominates_the_power_iteration_oracle(
    make_two_pff_material_bridge,
):
    """The analytic bound must stay an upper bound once ``r != 1``.

    ``power`` iteration on the assembled operator is the oracle. Without the
    ``max_x r`` factor the analytic bound would under-estimate by up to
    ``ell_z/ell0`` and FISTA would over-step.
    """
    bridge = make_two_pff_material_bridge(dims=DIMS, ell_a=ELL_A, ell_b=0.25, Gc_b=2.0)
    sd = bridge.sim_data
    _seed_state(bridge)
    _enable_z_widened(sd)

    rng = np.random.default_rng(11)
    ratio = rng.uniform(1.0, ELL_Z / ELL_A, size=DIMS)
    sd.set_pf_ell_ratio(ratio)

    A = _dense_from_lhs(bridge, sd)
    true_norm = float(np.abs(np.linalg.eigvalsh(0.5 * (A + A.T))).max())

    bound = sd.compute_pf_lipschitz_bound()
    components = sd._last_pf_lipschitz_components
    assert components["ell_ratio_max"] == pytest.approx(float(ratio.max()), rel=1e-13)
    assert bound >= true_norm, f"analytic bound {bound!r} under-estimates {true_norm!r}"

    # ... and it is not absurdly loose either: the same bound on the scalar
    # path is tight to the same relative factor, so the ratio term is not
    # hiding a missing contribution.
    assert bound < 50.0 * true_norm


def test_lipschitz_bound_grows_with_the_ell_ratio(make_two_pff_material_bridge):
    """A uniform ratio ``c`` scales the gradient part of the bound by ``c``."""
    bridge = make_two_pff_material_bridge(dims=DIMS, ell_a=ELL_A, ell_b=0.25, Gc_b=2.0)
    sd = bridge.sim_data
    _seed_state(bridge)
    _enable_z_widened(sd)

    sd.set_pf_ell_ratio(np.ones(DIMS))
    b1 = sd.compute_pf_lipschitz_bound()
    c1 = dict(sd._last_pf_lipschitz_components)

    sd.set_pf_ell_ratio(np.full(DIMS, 2.5))
    b25 = sd.compute_pf_lipschitz_bound()
    mass = c1["mass_max"] * c1["safety"]
    assert b25 - mass == pytest.approx(2.5 * (b1 - mass), rel=1e-12)


# ---------------------------------------------------------------------------
# Fail-closed gates
# ---------------------------------------------------------------------------
def test_homogeneous_assembly_is_rejected(make_single_pff_bridge):
    """The hom path cannot carry a per-voxel ratio symmetrically — reject it."""
    bridge = make_single_pff_bridge(dims=DIMS, ell=ELL_A)
    with pytest.raises(ValueError, match="heterogeneous PFF assembly"):
        bridge.sim_data.enable_anisotropic_pf_ell(ell_axes=(ELL_A, ELL_A, ELL_Z), ell_ref=ELL_A)


def test_set_ratio_rejects_non_positive_and_misshaped_input(make_two_pff_material_bridge):
    bridge = make_two_pff_material_bridge(dims=DIMS, ell_a=ELL_A, ell_b=0.25, Gc_b=2.0)
    sd = bridge.sim_data
    _enable_z_widened(sd)
    with pytest.raises(ValueError, match="strictly positive"):
        sd.set_pf_ell_ratio(np.zeros(DIMS))
    with pytest.raises(ValueError, match="does not match the lattice"):
        sd.set_pf_ell_ratio(np.ones((2, 2, 2)))


def test_set_ratio_before_enable_is_rejected(make_two_pff_material_bridge):
    bridge = make_two_pff_material_bridge(dims=DIMS, ell_a=ELL_A, ell_b=0.25, Gc_b=2.0)
    with pytest.raises(RuntimeError, match="not enabled"):
        bridge.sim_data.set_pf_ell_ratio(np.ones(DIMS))


def test_closure_refresh_is_a_noop_on_the_scalar_path(make_two_pff_material_bridge):
    bridge = make_two_pff_material_bridge(dims=DIMS, ell_a=ELL_A, ell_b=0.25, Gc_b=2.0)
    assert bridge.refresh_pf_ell_ratio(bridge._damage_full) == {}


# ---------------------------------------------------------------------------
# F1 — the RHS half. Every test above runs the RHS at r == 1, so mutating
# `a0 / ratio[I]` back to `a0` survived all of them. These pin the load-bearing
# half of the coefficient pair.
# ---------------------------------------------------------------------------
def _assemble_rhs(bridge, phi, ratio_value: float) -> np.ndarray:
    bridge.sim_data.set_pf_ell_ratio(np.full(DIMS, ratio_value))
    return np.asarray(bridge.pff_rhs_builder(None, None, phi).to_numpy(), dtype=np.float64).copy()


def test_rhs_divides_a0_by_the_ell_ratio(make_two_pff_material_bridge):
    """``b_pf = K_mass*d - (a0/r + s0)`` — the ``1/r`` law, exactly.

    Three ratios pin the functional form: ``b(r)`` must be affine in ``1/r``
    with the ``a0`` coefficient, so ``b`` at ``r=3`` is predicted from ``r=1``
    and ``r=2``. Reverting the kernel to a plain ``a0`` makes ``b`` constant in
    ``r`` and fails the very first assertion.
    """
    bridge = make_two_pff_material_bridge(dims=DIMS, ell_a=ELL_A, ell_b=0.25, Gc_b=2.0)
    phi = _seed_state(bridge)
    _enable_z_widened(bridge.sim_data)

    b1 = _assemble_rhs(bridge, phi, 1.0)
    b2 = _assemble_rhs(bridge, phi, 2.0)
    b3 = _assemble_rhs(bridge, phi, 3.0)

    # The RHS must actually depend on r at all.
    assert not np.allclose(b1, b2), "b_pf is independent of the ell ratio"

    # b(r) = C - a0/r  =>  a0 = 2*(b2 - b1),  C = b1 + a0
    a0 = 2.0 * (b2 - b1)
    assert np.any(np.abs(a0) > 1e-12)
    const = b1 + a0
    assert np.allclose(b3, const - a0 / 3.0, rtol=1e-12, atol=1e-12)

    # And the r-dependent part carries the sign of a division, not a
    # multiplication: a larger ell means a LOWER local threshold, so b rises.
    assert np.all(b2 >= b1 - 1e-15)


def test_rhs_at_unit_ratio_still_equals_the_scalar_path(make_two_pff_material_bridge):
    """Guards the above against being satisfied by a wrong-but-r-dependent form."""
    bridge = make_two_pff_material_bridge(dims=DIMS, ell_a=ELL_A, ell_b=0.25, Gc_b=2.0)
    phi = _seed_state(bridge)
    scalar = np.asarray(bridge.pff_rhs_builder(None, None, phi).to_numpy(), dtype=np.float64).copy()
    _enable_z_widened(bridge.sim_data)
    assert np.allclose(_assemble_rhs(bridge, phi, 1.0), scalar, rtol=0.0, atol=1e-12)


def test_operator_and_rhs_move_in_opposite_directions_with_r(make_two_pff_material_bridge):
    """The coefficient PAIR, not either half.

    ``r`` multiplies the gradient coefficient and divides the local one. If a
    future edit applied the same sense to both (or dropped one), the effective
    ``Gc`` would stop being orientation independent. Assert the opposing signs
    directly.
    """
    bridge = make_two_pff_material_bridge(dims=DIMS, ell_a=ELL_A, ell_b=0.25, Gc_b=2.0)
    phi = _seed_state(bridge)
    sd = bridge.sim_data
    _enable_z_widened(sd)

    def gradient_energy(c: float) -> float:
        sd.set_pf_ell_ratio(np.full(DIMS, c))
        x = _scratch(sd, "x")
        y = _scratch(sd, "y")
        x.from_numpy(np.asarray(phi.to_numpy(), dtype=np.float64))
        y.fill(0.0)
        sd.PF_LHS_Het(x)
        bridge._copy_scalar_field(y, sd.Ap_pf)
        return float(np.sum(np.asarray(y.to_numpy()) * np.asarray(x.to_numpy())))

    b1 = _assemble_rhs(bridge, phi, 1.0)
    b2 = _assemble_rhs(bridge, phi, 2.0)
    assert gradient_energy(2.0) > gradient_energy(1.0)  # gradient term scales UP
    assert float(np.sum(b2)) > float(np.sum(b1))  # local threshold scales DOWN


# ---------------------------------------------------------------------------
# F1 (M1) — the closure itself, end to end. Replacing ell_ratio_field with
# `ones` previously survived every test because nothing asserted that
# refresh_pf_ell_ratio produces a non-unit field.
# ---------------------------------------------------------------------------
def _z_band(shape: tuple[int, int, int], spacing_z: float, ell_z: float) -> np.ndarray:
    n = shape[2]
    z = (np.arange(n) - (n - 1) / 2.0) * spacing_z
    t = 1.0 - np.abs(z) / (2.0 * ell_z)
    profile = np.where(t > 0.0, t * t, 0.0)
    return np.broadcast_to(profile.reshape(1, 1, -1), shape).copy()


def test_refresh_pf_ell_ratio_produces_a_non_unit_field_from_a_real_band(
    make_two_pff_material_bridge,
):
    """A z-normal band must drive r towards ell_z/ell_ref, not stay at 1."""
    bridge = make_two_pff_material_bridge(dims=DIMS, ell_a=ELL_A, ell_b=0.25, Gc_b=2.0)
    sd = bridge.sim_data
    _enable_z_widened(sd)

    phi = bridge._damage_full
    spacing_z = float(bridge._grid.spacing[2])
    phi.from_numpy(_z_band(DIMS, spacing_z, ELL_Z))

    stats = bridge.refresh_pf_ell_ratio(phi)
    ratio = np.asarray(sd.pf_ell_ratio.to_numpy(), dtype=np.float64)

    assert stats, "refresh must report statistics on the anisotropic path"
    assert not np.allclose(ratio, 1.0), "closure returned a unit field for a real band"
    assert stats["ell_ratio_max"] == pytest.approx(float(ratio.max()), rel=1e-13)
    # The band is z-normal, so the closure must reach the z length, and must
    # never leave the bracket set by the configured axes.
    assert float(ratio.max()) == pytest.approx(ELL_Z / ELL_A, rel=1e-6)
    assert float(ratio.min()) >= 1.0 - 1e-12
    assert float(ratio.max()) <= ELL_Z / ELL_A + 1e-12


def test_operator_builder_refreshes_the_ratio_from_the_current_phi(
    make_two_pff_material_bridge,
):
    """The refresh must be reachable through the production entry point.

    ``pff_operator_builder`` is what ``PFFSubSolver`` calls once per stagger;
    if the refresh hook were dropped from it, ``r`` would stay at its
    initialization forever and the whole feature would be inert at runtime.
    """
    bridge = make_two_pff_material_bridge(dims=DIMS, ell_a=ELL_A, ell_b=0.25, Gc_b=2.0)
    sd = bridge.sim_data
    _enable_z_widened(sd)
    assert np.allclose(np.asarray(sd.pf_ell_ratio.to_numpy()), 1.0)

    phi = bridge._damage_full
    phi.from_numpy(_z_band(DIMS, float(bridge._grid.spacing[2]), ELL_Z))
    bridge.pff_operator_builder(None, None, phi)

    ratio = np.asarray(sd.pf_ell_ratio.to_numpy(), dtype=np.float64)
    assert not np.allclose(ratio, 1.0), "the builder did not refresh the ell ratio"


# ---------------------------------------------------------------------------
# F1 (M6) — the preconditioner rescale
# ---------------------------------------------------------------------------
def test_preconditioner_coefficients_track_the_mean_ratio(make_two_pff_material_bridge):
    """``<k0>`` must follow ``mean(r)``; dropping the rescale is detectable.

    This is a preconditioner, so a stale value costs iterations rather than
    correctness — but at the ComBo ratio it mis-scales every mode by up to
    2.74x, which is worth keeping and therefore worth a test.
    """
    bridge = make_two_pff_material_bridge(dims=DIMS, ell_a=ELL_A, ell_b=0.25, Gc_b=2.0)
    sd = bridge.sim_data
    _seed_state(bridge)
    base_mass, base_k0 = sd._compute_coeff_sums()

    _enable_z_widened(sd)
    sd.set_pf_ell_ratio(np.ones(DIMS))
    unit_mass, unit_k0 = sd._compute_coeff_sums()
    assert unit_k0 == pytest.approx(base_k0, rel=1e-13)
    assert unit_mass == pytest.approx(base_mass, rel=1e-13)

    sd.set_pf_ell_ratio(np.full(DIMS, 2.5))
    _, scaled_k0 = sd._compute_coeff_sums()
    assert scaled_k0 == pytest.approx(2.5 * base_k0, rel=1e-13)


# ---------------------------------------------------------------------------
# F2 — the AT1 gate at the single choke point
# ---------------------------------------------------------------------------
def test_non_at1_family_is_rejected_by_enable(make_two_pff_material_bridge):
    """``xi != 1`` must raise HERE, not silently run wrong.

    Callers that build ``UniPF_Frac`` params directly never construct a
    ``PFParams``, so the Pydantic validator cannot guard them. For ``xi != 1`` the mass coefficient carries
    ``alpha''*Gc/(c_alpha*ell)``, which this branch does not rescale, so
    accepting it would make the effective Gc orientation dependent.
    """
    bridge = make_two_pff_material_bridge(dims=DIMS, ell_a=ELL_A, ell_b=0.25, Gc_b=2.0)
    params = bridge._materials[0].PF_Spall.Params
    original_xi = float(params.xi)
    try:
        params.xi = 0.0  # AT2/Miehe
        with pytest.raises(ValueError, match="AT1 geometric family"):
            bridge.sim_data.enable_anisotropic_pf_ell(ell_axes=(ELL_A, ELL_A, ELL_Z), ell_ref=ELL_A)
    finally:
        # Restore: ticonstit material objects can outlive one bridge, and a
        # leaked xi=0 makes a LATER fixture build fail with a confusing
        # "c_alpha_by_mat[0] = 0.0" instead of anything about this test.
        params.xi = original_xi


def test_at1_family_is_accepted_by_enable(make_two_pff_material_bridge):
    """Companion to the gate above: the supported family must still pass."""
    bridge = make_two_pff_material_bridge(dims=DIMS, ell_a=ELL_A, ell_b=0.25, Gc_b=2.0)
    bridge.sim_data.enable_anisotropic_pf_ell(ell_axes=(ELL_A, ELL_A, ELL_Z), ell_ref=ELL_A)
    assert bridge.sim_data.pf_ell_ratio is not None
