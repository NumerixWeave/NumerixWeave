"""Global ``B`` and ``C`` lattice blocks of the reduced Schur route.

Each block is checked against central differences of the production residual
(``B`` against ``R_m`` at fixed strain, ``C`` against ``R_d`` at fixed damage)
on a lattice carrying pure, composite-pair and multiphase voxels; the
assertions are on the error decay with ``h``.
"""

# NOTE: no ``from __future__ import annotations`` -- Taichi kernels under test.

import numpy as np
import pytest
import taichi as ti
from schur_block_env import (
    BULK_PF,
    PHASES,
    TENSILE,
    Env,
    _decay,
    _pair_mask,
    _run_B,
    _sym_field,
    population_masks,
)

from tifft.domains.composite_bulk_pf import (
    CompositeBulkPFClosure,
    resolve_constituent_bulk_pf_profile,
)
from tifft.domains.composite_bulk_pf_drive import DeviceBulkPFClosure
from tifft.domains.composite_bulk_pf_schur import (
    BulkSchurCoupling,
    SchurUnsupportedPopulation,
)


# Function scope, deliberately: the tifft conftest re-runs ``ti.init()`` /
# ``ti.reset()`` around every test, so a module-scoped bridge would outlive
# the Taichi program that allocated its fields.
@pytest.fixture
def env():
    return Env(spectral=False)


@pytest.fixture
def spectral_env():
    return Env(spectral=True)


@pytest.fixture
def modal_env():
    return Env(modal=True)


def test_B_matches_central_differences_of_the_mechanical_residual(env):
    """``B v_d`` vs ``dR_m/dd v_d``, with every population live at once."""
    base = np.full(env.dims, 0.25)
    analytic, errors = _run_B(env, seed=77001, base_damage=base)
    assert float(np.max(np.abs(analytic))) > 0.0, "a zero B tests nothing"
    assert min(errors) < 5.0e-6, errors
    assert _decay(errors), errors


def test_B_matches_central_differences_on_a_spectral_deck(spectral_env):
    """Split-law pure voxels: the affine-in-g reconstruction converges like the scalar deck."""
    base = np.full(spectral_env.dims, 0.31)
    analytic, errors = _run_B(spectral_env, seed=77002, base_damage=base)
    assert float(np.max(np.abs(analytic))) > 0.0
    assert min(errors) < 5.0e-6, errors
    assert _decay(errors), errors


def test_B_is_linear_in_the_damage_direction(env):
    """It is an operator, not a residual: superposition has to hold to round-off."""
    rng = np.random.default_rng(77003)
    env.set_strain(_sym_field(rng, env.dims, 1.2e-3, tensile=TENSILE))
    env.install_damage(np.full(env.dims, 0.25))
    env.R_m()
    env.coupling.refresh()

    def apply(vec):
        env.v_d.from_numpy(np.ascontiguousarray(vec))
        env.coupling.apply_B(env.out_x, env.v_d)
        return np.asarray(env.out_x.to_numpy(), dtype=np.float64).copy()

    a = rng.normal(size=env.dims)
    b = rng.normal(size=env.dims)
    lhs = apply(3.0 * a - 1.5 * b)
    rhs = 3.0 * apply(a) - 1.5 * apply(b)
    scale = max(float(np.max(np.abs(lhs))), 1.0e-30)
    assert float(np.max(np.abs(lhs - rhs))) <= 1.0e-11 * scale


def test_B_leaves_the_fft_scratch_and_the_mechanical_residual_untouched(env):
    """The projector runs on ``res1``/``res2``; a Schur apply must put them back."""
    rng = np.random.default_rng(77004)
    env.set_strain(_sym_field(rng, env.dims, 1.2e-3, tensile=TENSILE))
    env.install_damage(np.full(env.dims, 0.25))
    before_b = env.R_m()
    res1 = env.sd.res1.detach().clone()
    res2 = env.sd.res2.detach().clone()
    env.coupling.refresh()
    env.v_d.from_numpy(np.ascontiguousarray(rng.normal(size=env.dims)))
    env.coupling.apply_B(env.out_x, env.v_d)
    assert bool((env.sd.res1 == res1).all()), "res1 was not restored"
    assert bool((env.sd.res2 == res2).all()), "res2 was not restored"
    after_b = -np.asarray(env.sd.b_mech.to_numpy(), dtype=np.float64)
    np.testing.assert_array_equal(after_b, before_b)


def test_C_is_linear_in_the_mechanical_direction(env):
    rng = np.random.default_rng(77011)
    env.set_strain(_sym_field(rng, env.dims, 1.2e-3, tensile=TENSILE))
    env.install_damage(np.full(env.dims, 0.25))
    env.R_d()
    env.coupling.refresh()

    def apply(vec):
        env.v_x.from_numpy(np.ascontiguousarray(vec))
        env.coupling.apply_C(env.out_d, env.v_x)
        return np.asarray(env.out_d.to_numpy(), dtype=np.float64).copy()

    a = _sym_field(rng, env.dims, 1.0)
    b = _sym_field(rng, env.dims, 1.0)
    lhs = apply(2.0 * a - 0.5 * b)
    rhs = 2.0 * apply(a) - 0.5 * apply(b)
    scale = max(float(np.max(np.abs(lhs))), 1.0e-30)
    assert float(np.max(np.abs(lhs - rhs))) <= 1.0e-11 * scale


def test_the_inventory_names_every_population(env):
    inv = env.coupling.inventory()
    kinds = {row["kind"] for row in inv["b_populations"]}
    assert {"pure_elastic", "composite_pair", "composite_multiphase"} <= kinds, kinds
    assert inv["pair_records"] > 0
    assert "project_stress_perturbation" in inv["projector"]


def test_a_plastic_population_is_refused_rather_than_silently_zero(env):
    """A derivative the coupling cannot form must raise, not vanish."""
    from tifft.domains import PHYS_PLASTIC

    domain = next(
        d
        for d in env.sd.domain_manager.domains
        if env.sd._composite_linear_c_eff(d) is None and env.sd._yarn_cohesive_for(d) is None
    )
    # ``VoxelDomain`` is a frozen dataclass, so the flag is flipped the only
    # way it can be: the point is to reach the classifier's plastic branch
    # with a real domain, not to test the dataclass.
    original = domain.phys_flags
    object.__setattr__(domain, "phys_flags", original | PHYS_PLASTIC)
    try:
        with pytest.raises(SchurUnsupportedPopulation, match="plastic"):
            BulkSchurCoupling(env.bridge, env.device_closure, env.drive)
    finally:
        object.__setattr__(domain, "phys_flags", original)


def test_a_finite_strain_bridge_is_refused(env):
    sd = env.sd
    original = sd.finite_strain
    sd.finite_strain = True
    try:
        with pytest.raises(SchurUnsupportedPopulation, match="small-strain only"):
            BulkSchurCoupling(env.bridge, env.device_closure, env.drive)
    finally:
        sd.finite_strain = original


def test_apply_drive_coupling_refuses_a_missing_delta_H():
    """No ``dH`` means no ``C``; refused before any field is touched (no bridge needed)."""
    profiles = tuple(
        resolve_constituent_bulk_pf_profile(f"phase{i}", i, dict(BULK_PF[i]), bulk_modulus=1.0e5)
        for i in PHASES
    )
    fractions = np.full((2, 2, 2, len(PHASES)), 1.0 / len(PHASES))
    closure = DeviceBulkPFClosure(CompositeBulkPFClosure(profiles, fractions), ti_type=ti.f64)
    with pytest.raises(ValueError, match="explicit dH"):
        closure.apply_drive_coupling(None, None, None)


# ---------------------------------------------------------------------------
# C by voxel population
# ---------------------------------------------------------------------------
#: Step ladder for C: at h = 1e-4 against a 1.2e-3 base strain the
#: perturbation is ~8% and some voxel crosses a held branch, which is a
#: property of the direction and not of the derivative.
H_LADDER = (1.0e-5, 1.0e-6, 1.0e-7)


def _base_state(env, seed):
    rng = np.random.default_rng(seed)
    eps = _sym_field(rng, env.dims, 1.2e-3, tensile=TENSILE)
    vx = _sym_field(rng, env.dims, 1.0)
    env.set_strain(eps)
    env.install_damage(np.full(env.dims, 0.25))
    env.R_d()
    env.coupling.refresh()
    env.v_x.from_numpy(np.ascontiguousarray(vx))
    env.coupling.apply_C(env.out_d, env.v_x)
    analytic = np.asarray(env.out_d.to_numpy(), dtype=np.float64).copy()
    return eps, vx, analytic


def _central_difference(env, eps, vx, h, residual):
    """``[R(eps + h vx) - R(eps - h vx)] / 2h``, restoring the base state between sides."""
    env.set_strain(eps)
    env.R_d()
    env.set_strain(eps + h * vx)
    plus = residual()
    env.set_strain(eps)
    env.R_d()
    env.set_strain(eps - h * vx)
    minus = residual()
    env.set_strain(eps)
    env.R_d()
    return (plus - minus) / (2.0 * h)


def test_C_converges_on_every_voxel_population_separately(env):
    """``C`` vs ``dR_d/dx`` on pure, pair and multiphase voxels, each at its own scale."""
    eps, vx, analytic = _base_state(env, seed=77110)
    masks = population_masks(env)
    assert np.array_equal(masks["pair"], _pair_mask(env)), (
        "the bundle's KIND_PAIR stamp and the live local-CZM domains disagree"
    )
    errors = {name: [] for name in masks}
    for h in H_LADDER:
        fd = _central_difference(env, eps, vx, h, env.R_d)
        for name, mask in masks.items():
            scale = float(np.max(np.abs(fd[mask])))
            assert scale > 0.0, (
                f"the {name} population's bulk residual does not move with strain at "
                "all, so this comparison would pass whatever C wrote there"
            )
            assert float(np.max(np.abs(analytic[mask]))) > 0.0, f"C is zero on {name}"
            errors[name].append(float(np.max(np.abs((analytic - fd)[mask]))) / scale)
    for name, ladder in errors.items():
        assert min(ladder) < 5.0e-6, (name, ladder)
        assert _decay(ladder), (name, ladder)


# ---------------------------------------------------------------------------
# Split (modal-Amor) drive
# ---------------------------------------------------------------------------
def test_C_on_the_pair_boxels_under_a_split_drive(modal_env):
    """Matched modal-Amor deck: the pair drive goes through the ``dpsi`` columns, whose
    shear slots are live, so a Voigt-convention slip would show as a factor of two."""
    env = modal_env
    sources = env.drive.sources
    assert sources and all(s.yarn_from_split and s.matrix_from_split for s in sources)
    for domain in env.bridge._dm.domains:
        local = getattr(domain, "local_czm", None)
        if local is not None:
            assert local.split_yarn == local.split_matrix == "modal_amor"
    rng = np.random.default_rng(77013)
    eps = _sym_field(rng, env.dims, 1.2e-3, tensile=TENSILE)
    vx = _sym_field(rng, env.dims, 1.0)
    env.set_strain(eps)
    env.install_damage(np.full(env.dims, 0.25))
    env.R_d()
    env.coupling.refresh()
    mask = _pair_mask(env)
    env.v_x.from_numpy(np.ascontiguousarray(vx))
    env.coupling.apply_C(env.out_d, env.v_x)
    analytic = np.asarray(env.out_d.to_numpy(), dtype=np.float64)
    errors = []
    for h in (1.0e-5, 1.0e-6, 1.0e-7):
        env.set_strain(eps + h * vx)
        plus = env.R_d()
        env.set_strain(eps - h * vx)
        minus = env.R_d()
        fd = (plus - minus) / (2.0 * h)
        scale = float(np.max(np.abs(fd[mask])))
        assert scale > 0.0, "the pair boxels' drive does not move with strain on this deck"
        errors.append(float(np.max(np.abs((analytic - fd)[mask]))) / scale)
    assert min(errors) < 5.0e-6, errors
    assert _decay(errors), errors


# ---------------------------------------------------------------------------
# Mechanical residual load
# ---------------------------------------------------------------------------
def _install(env, seed=17, damage=0.25):
    rng = np.random.default_rng(seed)
    env.set_strain(_sym_field(rng, env.dims, 1.2e-3, tensile=TENSILE))
    env.install_damage(np.full(env.dims, damage))


def test_load_mechanical_residual_loads_R_m_and_not_b_mech(env):
    """``SimData`` stores ``b_mech = -R_m``; the load must flip the sign."""
    _install(env)
    expected = env.R_m()
    env.coupling.load_mechanical_residual(env.out_x)
    got = np.asarray(env.out_x.to_numpy(), dtype=np.float64)

    scale = float(np.max(np.abs(expected)))
    assert scale > 0.0, "the fixture produced a zero residual and cannot discriminate"
    np.testing.assert_allclose(got, expected, rtol=1.0e-12, atol=1.0e-14 * scale)

    # And it is genuinely the FLIP, not a copy: b_mech and R_m differ by a
    # sign, so a kernel that forgot the negation would still be finite, still
    # the right shape, and wrong.
    b_mech = np.asarray(env.sd.b_mech.to_numpy(), dtype=np.float64)
    assert np.max(np.abs(got - b_mech)) > 0.5 * scale, (
        "the loaded residual is indistinguishable from b_mech, so this fixture "
        "cannot tell a correct flip from a missing one"
    )


def test_load_mechanical_residual_tracks_the_state(env):
    """A second load after the state moves must report the new residual."""
    _install(env, seed=17, damage=0.25)
    env.R_m()
    env.coupling.load_mechanical_residual(env.out_x)
    first = np.asarray(env.out_x.to_numpy(), dtype=np.float64).copy()

    _install(env, seed=23, damage=0.55)
    expected = env.R_m()
    env.coupling.load_mechanical_residual(env.out_x)
    second = np.asarray(env.out_x.to_numpy(), dtype=np.float64)

    assert np.max(np.abs(second - first)) > 0.0, "the load returned a stale residual"
    np.testing.assert_allclose(second, expected, rtol=1.0e-12, atol=0.0)
