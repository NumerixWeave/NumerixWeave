"""Finite composite-boxel stress/tangent dispatch on mixed 2x2x2 lattices.

Pair boxels against the ticonstit host twin ``eval_composite_pair`` and Taylor
boxels against ``finite_taylor_mixture`` plus the hand-written mixture rule;
Krylov actions replay the cached tangents without re-solving, and failure codes
propagate to ``local_constitutive_failed`` and un-latch on a healthy retry.
"""

# NOTE: no ``from __future__ import annotations`` -- ti.template() modules.

from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti
import torch
from finite_combo_simdata import (
    DIMS,
    F_BAR,
    attached_manager,
    finite_models,
    finite_simdata,
    four_phases,
    set_uniform_F,
)

from ticonstit.CompositeBoxel import (
    FINITE_LOCAL_FAILURE_REASONS,
    LocalSolverOptions,
    eval_composite_pair,
    finite_taylor_mixture,
)

RTOL = 1e-10

# ---------------------------------------------------------------------------
# Pair boxels: 4 voxels mat 0, 2 voxels mat 1, flats 6/7 pair(0,1) with distinct
# c+ and one oblique non-unit normal (exercises the attach-side normalisation).
# ---------------------------------------------------------------------------

PAIR_FLATS = (6, 7)
PAIR_C_PLUS = (0.3, 0.7)
PAIR_NORMALS = ((1.0, 0.0, 0.0), (2.0, 1.0, 2.0))


def _build_mixed_lattice():
    phys = four_phases()
    models = finite_models(phys)
    phases = np.zeros(DIMS, dtype=np.int32)
    phases.reshape(-1)[4:6] = 1
    phases.reshape(-1)[list(PAIR_FLATS)] = 4
    c_plus = np.full(DIMS, 0.5, dtype=np.float64)
    normals = np.zeros((*DIMS, 3), dtype=np.float64)
    for flat, c, n in zip(PAIR_FLATS, PAIR_C_PLUS, PAIR_NORMALS, strict=True):
        i, j, k = np.unravel_index(flat, DIMS)
        c_plus[i, j, k] = c
        normals[i, j, k] = n
    bundle = SimpleNamespace(c_plus=c_plus, normal_xyz=normals)
    dm = attached_manager(phys, models, phases, bundle)
    sd = finite_simdata(dm, models)
    pair_domain = next(d for d in dm.domains if d.constitutive_kind == "composite_pair")
    return SimpleNamespace(
        sd=sd,
        dm=dm,
        models=models,
        pair_domain=pair_domain,
        cache=pair_domain.composite_finite_cache,
        c_plus=c_plus,
        normals=normals,
    )


@pytest.fixture
def lattice():
    # Function scope: the autouse ``_taichi_clean`` reset kills live fields across tests.
    return _build_mixed_lattice()


def _host_reference(lat, flat, F=F_BAR, a_seed=None):
    i, j, k = np.unravel_index(flat, DIMS)
    return eval_composite_pair(
        F,
        lat.c_plus[i, j, k],
        lat.normals[i, j, k],
        a_seed,
        lat.models[0],
        lat.models[1],
        LocalSolverOptions(),
    )


def _calc_stress(lat, F=F_BAR):
    set_uniform_F(lat.sd, F)
    lat.sd.Calc_Stress(lat.sd.res1, lat.sd.res2)
    ti.sync()


def test_identical_phase_pair_reproduces_the_pure_law() -> None:
    """law+ == law- => P_eff == P(F_bar), zero jump, zero local iterations."""
    phys = four_phases()
    phys[1] = four_phases(((1.2, 0.8),) * 4)[1]
    models = finite_models(phys)
    phases = np.zeros(DIMS, dtype=np.int32)
    phases.reshape(-1)[6:8] = 4
    c_plus = np.full(DIMS, 0.37, dtype=np.float64)
    normals = np.zeros((*DIMS, 3), dtype=np.float64)
    normals.reshape(-1, 3)[:] = (0.0, 1.0, 0.0)
    dm = attached_manager(phys, models, phases, SimpleNamespace(c_plus=c_plus, normal_xyz=normals))
    sd = finite_simdata(dm, models)
    set_uniform_F(sd)
    sd.Calc_Stress(sd.res1, sd.res2)
    ti.sync()
    res1 = sd.res1.cpu().numpy()
    P_pure = models[0].stress_pk1(F_BAR)
    cache = next(
        d for d in dm.domains if d.constitutive_kind == "composite_pair"
    ).composite_finite_cache
    for flat in (6, 7):
        np.testing.assert_allclose(res1[np.unravel_index(flat, DIMS)], P_pure, rtol=1e-12)
    assert cache.local_iterations.to_numpy().tolist() == [0, 0]
    np.testing.assert_allclose(cache.a_cache.to_numpy(), 0.0, atol=1e-15)


def test_residual_dispatch_matches_reference_and_writes_caches(lattice) -> None:
    """Pair ``res1`` == host ``P_eff``; pure voxels untouched; unit normals, no linear C_eff."""
    _calc_stress(lattice)
    res1 = lattice.sd.res1.cpu().numpy()
    assert lattice.sd.local_constitutive_failed[None] == 0
    assert lattice.sd.composite_pair_solve_launches == 1

    iters = lattice.cache.local_iterations.to_numpy()
    for slot, flat in enumerate(lattice.pair_domain.voxel_indices.to_numpy()):
        i, j, k = np.unravel_index(int(flat), DIMS)
        ref = _host_reference(lattice, int(flat))
        assert ref.converged
        np.testing.assert_allclose(res1[i, j, k], ref.P_eff, rtol=RTOL)
        assert iters[slot] == ref.iterations
    assert lattice.cache.local_converged.to_numpy().tolist() == [1, 1]
    assert lattice.cache.failure_reason.to_numpy().tolist() == [0, 0]

    # Pure voxels: untouched by the composite branch.
    np.testing.assert_allclose(res1[0, 0, 0], lattice.models[0].stress_pk1(F_BAR), rtol=1e-12)
    np.testing.assert_allclose(  # flat 4 -> (1, 0, 0) is a mat-1 voxel
        res1[1, 0, 0], lattice.models[1].stress_pk1(F_BAR), rtol=1e-12
    )

    # Attach geometry: unit normals, no linear condensation for finite.
    data = lattice.pair_domain.composite_data
    assert data.C_eff_p2 is None
    stored = data.normal_xyz.to_numpy()
    np.testing.assert_allclose(np.linalg.norm(stored, axis=1), 1.0, rtol=1e-14)
    np.testing.assert_allclose(stored[1], np.array([2.0, 1.0, 2.0]) / 3.0, rtol=1e-14)


def test_warm_start_and_cached_tangent_replay(lattice) -> None:
    """Warm-started re-solve takes 0 steps; ``Apply_C_deps`` replays ``A_eff`` without solving."""
    _calc_stress(lattice)
    assert lattice.sd.composite_pair_solve_launches == 1

    a_after = lattice.cache.a_cache.to_numpy()
    for slot, flat in enumerate(lattice.pair_domain.voxel_indices.to_numpy()):
        ref = _host_reference(lattice, int(flat))
        np.testing.assert_allclose(a_after[slot], ref.a, rtol=1e-8, atol=1e-14)
    assert np.any(np.abs(a_after) > 0.0)

    _calc_stress(lattice)  # warm-started re-solve at the same state
    assert lattice.cache.local_iterations.to_numpy().tolist() == [0, 0]
    assert lattice.sd.composite_pair_solve_launches == 2

    launches_before = lattice.sd.composite_pair_solve_launches
    rng = np.random.default_rng(3)
    dF = rng.standard_normal((*DIMS, 3, 3))
    x = torch.from_numpy(dF).to(lattice.sd.res1.device).to(lattice.sd.res1.dtype)
    for _ in range(6):
        lattice.sd.Apply_C_deps(x, lattice.sd.res1, lattice.sd.res2)
    ti.sync()
    assert lattice.sd.composite_pair_solve_launches == launches_before, (
        "Apply_C_deps triggered a composite local solve: the cached tangent was not replayed"
    )

    res1 = lattice.sd.res1.cpu().numpy()
    for flat in PAIR_FLATS:
        i, j, k = np.unravel_index(flat, DIMS)
        A = _host_reference(lattice, flat).A_eff_flat81.reshape(3, 3, 3, 3)
        want = np.einsum("ijkl,kl->ij", A, dF[i, j, k])
        np.testing.assert_allclose(res1[i, j, k], want, rtol=1e-9, atol=1e-14)


def test_nonfinite_fbar_propagates_to_local_constitutive_failed(lattice) -> None:
    """A NaN ``F̄`` at one pair voxel flags it with ``nonfinite_input``; a healthy retry un-latches."""
    sd = lattice.sd
    Ffull = np.broadcast_to(F_BAR, (*DIMS, 3, 3)).copy()
    bad_flat = PAIR_FLATS[0]
    bi, bj, bk = np.unravel_index(bad_flat, DIMS)
    Ffull[bi, bj, bk, 0, 0] = np.nan
    sd.strain.from_numpy(Ffull)
    sd.Calc_Stress(sd.res1, sd.res2)
    ti.sync()

    assert sd.local_constitutive_failed[None] == 1
    assert sd.composite_failed_voxel[None] == bad_flat
    reasons = lattice.cache.failure_reason.to_numpy()
    assert reasons[0] == FINITE_LOCAL_FAILURE_REASONS["nonfinite_input"]
    assert reasons[1] == FINITE_LOCAL_FAILURE_REASONS["none"]
    assert lattice.cache.local_converged.to_numpy().tolist() == [0, 1]

    # The flag describes ONE residual evaluation: a healthy retry un-latches.
    _calc_stress(lattice)
    assert sd.local_constitutive_failed[None] == 0
    assert sd.composite_failed_voxel[None] == 2**31 - 1


# ---------------------------------------------------------------------------
# Taylor boxels: flat 5 pair(0,1), flats 6/7 multiphase -- one four-phase, one
# three-phase (zero weight) so the zero-weight branch runs on a live lattice.
# ---------------------------------------------------------------------------

TAYLOR_PAIR_FLAT = 5
TAYLOR_FLATS = (6, 7)
TAYLOR_FRACTIONS = ((0.4, 0.3, 0.2, 0.1), (0.5, 0.25, 0.25, 0.0))


def _build_taylor_lattice():
    phys = four_phases()
    models = finite_models(phys)
    phases = np.zeros(DIMS, dtype=np.int32)
    flat = phases.reshape(-1)
    flat[4] = 1
    flat[TAYLOR_PAIR_FLAT] = 4
    flat[list(TAYLOR_FLATS)] = 10
    c_plus = np.zeros(DIMS, dtype=np.float64)
    normals = np.zeros((*DIMS, 3), dtype=np.float64)
    c_plus.reshape(-1)[TAYLOR_PAIR_FLAT] = 0.35
    normals.reshape(-1, 3)[TAYLOR_PAIR_FLAT] = (1.0, 0.0, 0.0)
    fractions = np.zeros((*DIMS, 4), dtype=np.float64)
    fractions[..., 0] = 1.0  # inert rows on non-Taylor voxels
    for flat_idx, fracs in zip(TAYLOR_FLATS, TAYLOR_FRACTIONS, strict=True):
        fractions.reshape(-1, 4)[flat_idx] = fracs
    bundle = SimpleNamespace(c_plus=c_plus, normal_xyz=normals, physical_phase_fractions=fractions)
    dm = attached_manager(phys, models, phases, bundle)
    sd = finite_simdata(dm, models)
    set_uniform_F(sd)
    taylor_domain = next(d for d in dm.domains if d.constitutive_kind == "composite_multiphase")
    return SimpleNamespace(
        sd=sd,
        dm=dm,
        models=models,
        taylor_domain=taylor_domain,
        cache=taylor_domain.composite_finite_cache,
        fractions=fractions,
    )


@pytest.fixture
def taylor_lattice():
    return _build_taylor_lattice()


def _slot_fractions(lat):
    """``(slot, flat_index, c_p)`` for the Taylor domain, in compact order."""
    idx = np.asarray(lat.taylor_domain.voxel_indices.to_numpy(), dtype=np.int32)
    flat_fracs = lat.fractions.reshape(-1, 4)
    return [(slot, int(f), flat_fracs[int(f)]) for slot, f in enumerate(idx)]


def test_taylor_residual_matches_the_mixture_rule_and_writes_the_cache(taylor_lattice):
    """Cached ``P_T``/``A_T`` equal ``sum c_p P_p`` / ``sum c_p A_p`` at ``F_bar``."""
    lat = taylor_lattice
    sd = lat.sd
    sd.Calc_Stress(sd.res1, sd.res2)
    ti.sync()

    P_cache = lat.cache.P_cache.to_numpy()
    K4_cache = lat.cache.K4_cache.to_numpy()
    laws = [lat.models[p] for p in (0, 1, 2, 3)]
    res1 = sd.res1.cpu().numpy()

    for slot, flat_idx, c_p in _slot_fractions(lat):
        # Oracle 1 — ticonstit's NumPy twin of the same rule.
        ref = finite_taylor_mixture(F_BAR, c_p, laws)
        assert ref.converged is True
        np.testing.assert_allclose(P_cache[slot], ref.P_eff, rtol=RTOL, atol=1e-14)
        np.testing.assert_allclose(
            K4_cache[slot].reshape(81), ref.A_eff_flat81, rtol=RTOL, atol=1e-14
        )

        # Oracle 2 — the mixture rule written out from the four host laws,
        # so twin agreement alone cannot carry the test.
        P_hand = sum(w * law.stress_pk1(F_BAR) for w, law in zip(c_p, laws, strict=True))
        A_hand = sum(w * law.tangent_pk1_flat81(F_BAR) for w, law in zip(c_p, laws, strict=True))
        np.testing.assert_allclose(P_cache[slot], P_hand, rtol=RTOL, atol=1e-14)
        np.testing.assert_allclose(K4_cache[slot].reshape(81), A_hand, rtol=RTOL, atol=1e-14)

        # The cache is what reaches the FFT residual buffer.
        loc = np.unravel_index(flat_idx, DIMS)
        np.testing.assert_allclose(res1[loc], P_cache[slot], rtol=RTOL, atol=1e-14)

    # The three-phase slot really did carry a zero weight (the branch the
    # kernel takes unconditionally rather than skipping).
    assert any(np.any(c_p == 0.0) for _s, _f, c_p in _slot_fractions(lat))
    assert sd.local_constitutive_failed[None] == 0
    assert sd.composite_taylor_eval_launches == 1


def test_taylor_tangent_replays_the_cache_without_re_evaluating(taylor_lattice):
    """Krylov actions replay the cached ``A_T`` and never re-evaluate a law."""
    lat = taylor_lattice
    sd = lat.sd
    sd.Calc_Stress(sd.res1, sd.res2)
    ti.sync()
    K4_cache = lat.cache.K4_cache.to_numpy()

    # Count the pair and Taylor tangent replays SEPARATELY — the two named
    # launch sites exist precisely so neither proof borrows the other's.
    counts = {"pair": 0, "taylor": 0}
    orig_pair = sd._apply_C_deps_composite_pair_cache
    orig_taylor = sd._apply_C_deps_composite_multiphase_cache

    def counting_pair(*args):
        counts["pair"] += 1
        return orig_pair(*args)

    def counting_taylor(*args):
        counts["taylor"] += 1
        return orig_taylor(*args)

    sd._apply_C_deps_composite_pair_cache = counting_pair
    sd._apply_C_deps_composite_multiphase_cache = counting_taylor

    launches_before = sd.composite_taylor_eval_launches
    pair_solves_before = sd.composite_pair_solve_launches
    rng = np.random.default_rng(11)
    dF = rng.standard_normal((*DIMS, 3, 3))
    x = torch.from_numpy(dF).to(sd.res1.dtype)
    for _ in range(6):
        sd.Apply_C_deps(x, sd.res1, sd.res2)
    ti.sync()

    assert counts == {"pair": 6, "taylor": 6}
    assert sd.composite_taylor_eval_launches == launches_before, (
        "a pure Krylov action re-evaluated the Taylor mixture"
    )
    assert sd.composite_pair_solve_launches == pair_solves_before

    # The action really is the cached contraction δP = A_T : δF.
    out = sd.res1.cpu().numpy()
    for slot, flat_idx, _c in _slot_fractions(lat):
        loc = np.unravel_index(flat_idx, DIMS)
        expected = (K4_cache[slot] @ dF[loc].reshape(9)).reshape(3, 3)
        np.testing.assert_allclose(out[loc], expected, rtol=RTOL, atol=1e-13)


def test_taylor_input_gates_propagate_their_frozen_reason_codes(taylor_lattice):
    """``nonpositive_macro_J`` and ``nonfinite_input`` flag, record and un-latch."""
    lat = taylor_lattice
    sd = lat.sd
    healthy = np.zeros((*DIMS, 3, 3), dtype=np.float64)
    healthy[:] = F_BAR
    taylor_flat = min(TAYLOR_FLATS)

    for reason_name, bad_value in (
        ("nonpositive_macro_J", -np.eye(3)),
        ("nonfinite_input", np.full((3, 3), np.nan)),
    ):
        state = healthy.copy()
        state.reshape(-1, 3, 3)[taylor_flat] = bad_value
        sd.strain.from_numpy(state)
        sd.Calc_Stress(sd.res1, sd.res2)
        ti.sync()
        assert sd.local_constitutive_failed[None] == 1, reason_name
        assert sd.composite_failed_voxel[None] == taylor_flat, reason_name
        assert (
            sd.composite_taylor_failed_reason[None] == FINITE_LOCAL_FAILURE_REASONS[reason_name]
        ), reason_name
        # No silent fallback: the rejected boxel's cache is zeroed, not
        # quietly filled with a plausible pure-phase stress.
        slot = [f for _s, f, _c in _slot_fractions(lat)].index(taylor_flat)
        np.testing.assert_array_equal(lat.cache.P_cache.to_numpy()[slot], np.zeros((3, 3)))

        # A healthy retry un-latches everything (a Newton line search may
        # follow a rejected trial with a valid one).
        sd.strain.from_numpy(healthy)
        sd.Calc_Stress(sd.res1, sd.res2)
        ti.sync()
        assert sd.local_constitutive_failed[None] == 0, reason_name
        assert sd.composite_taylor_failed_reason[None] == 0, reason_name
