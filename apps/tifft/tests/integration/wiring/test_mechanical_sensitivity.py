"""``A`` and ``A^-1`` as a reusable operator, without advancing mechanics.

The reduced Schur complement ``S = D - C A^-1 B`` applies ``A`` and solves
``A w = r`` many times inside ONE Krylov solve, so the mechanical tangent has
to behave as a fixed linear map, not as a step of a nonlinear solver.

Every property that does not need real saved production states is checked
here on the canonical 4^3 elastic bridge:

* repeat ``A(v)`` is deterministic (here: bitwise, an elastic FFT operator has
  no atomics to reorder);
* ``A`` is linear, so it really is an operator and not a step;
* one right-hand side meets the declared sensitivity-solve TRUE-residual
  tolerance from a zero start;
* no accepted history and no candidate state changes -- strain, stress,
  ``b_mech`` and the FFT scratch are all bitwise unmoved;
* the production route is unaffected afterwards: the shared solver is still
  pointed at ``SimManager._apply_mechanical_operator`` and a subsequent
  ``mech_step`` reproduces, bitwise, the step taken without any sensitivity
  work at all. That last one is the comparability guarantee for runs that
  mix sensitivity work into a load history.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import taichi as ti

from tifft.Sim_managers.wiring.sim_data_bridge import MechanicalSensitivity

DIMS = (4, 4, 4)


def _direction(bridge, seed):
    """A random symmetric mechanical-layout direction on its own SNode tree."""
    sd = bridge.sim_data
    builder = ti.FieldsBuilder()
    f = ti.Matrix.field(sd.ndim, sd.ndim, dtype=sd.default_fp)
    builder.dense(ti.axes(*range(sd.ndim)), sd.b_mech.shape).place(f)
    builder.finalize()
    rng = np.random.default_rng(seed)
    a = rng.normal(scale=1.0e-3, size=(*DIMS, 3, 3))
    f.from_numpy(np.ascontiguousarray(0.5 * (a + np.transpose(a, (0, 1, 2, 4, 3)))))
    return f


def _out(bridge, n=1):
    sd = bridge.sim_data
    builder = ti.FieldsBuilder()
    fs = [ti.Matrix.field(sd.ndim, sd.ndim, dtype=sd.default_fp) for _ in range(n)]
    for f in fs:
        builder.dense(ti.axes(*range(sd.ndim)), sd.b_mech.shape).place(f)
    builder.finalize()
    return fs if n > 1 else fs[0]


def _snapshot(bridge):
    sd = bridge.sim_data
    return {
        "strain": sd.strain.to_numpy(),
        "stress": sd.stress.to_numpy(),
        "b_mech": sd.b_mech.to_numpy(),
        # ``.numpy()`` on a CPU torch tensor SHARES memory, so the snapshot
        # would track the live buffer and compare equal to itself no matter
        # what the adapter did. Copy. (Found by deliberately removing the
        # scratch restore and watching this test stay green.)
        "res1": sd.res1.detach().cpu().numpy().copy(),
        "res2": sd.res2.detach().cpu().numpy().copy(),
    }


def _assert_unmoved(before, after):
    for key, want in before.items():
        assert np.array_equal(after[key], want), f"{key} moved during a sensitivity action"


@pytest.fixture
def bridge(make_single_material_bridge):
    b = make_single_material_bridge(dims=DIMS)
    # A non-trivial base state: one real load step, so the tangent is being
    # reused at a state the driver could actually be sitting in.
    b.mech_step(0, np.diag([1.0e-3, -3.0e-4, -3.0e-4]), 1.0)
    return b


def test_the_bridge_hands_back_one_cached_adapter(bridge):
    a = bridge.mechanical_sensitivity()
    assert isinstance(a, MechanicalSensitivity)
    assert bridge.mechanical_sensitivity() is a


def test_apply_A_is_deterministic_and_leaves_the_state_bitwise_unmoved(bridge):
    sens = bridge.mechanical_sensitivity()
    v = _direction(bridge, 11)
    y1, y2 = _out(bridge, 2)
    before = _snapshot(bridge)
    sens.apply_A(y1, v)
    sens.apply_A(y2, v)
    _assert_unmoved(before, _snapshot(bridge))
    assert np.array_equal(y1.to_numpy(), y2.to_numpy()), "repeat A(v) is not deterministic"
    assert np.max(np.abs(y1.to_numpy())) > 0.0, "A(v) is identically zero -- fixture is degenerate"
    assert sens.operator_applications == 2


def test_apply_A_is_linear_so_it_is_an_operator_and_not_a_step(bridge):
    sens = bridge.mechanical_sensitivity()
    v1, v2 = _direction(bridge, 3), _direction(bridge, 4)
    mixed = _direction(bridge, 3)
    a, b = 2.5, -0.75
    mixed.from_numpy(a * v1.to_numpy() + b * v2.to_numpy())
    y1, y2, ym = _out(bridge, 3)
    sens.apply_A(y1, v1)
    sens.apply_A(y2, v2)
    sens.apply_A(ym, mixed)
    want = a * y1.to_numpy() + b * y2.to_numpy()
    got = ym.to_numpy()
    scale = float(np.max(np.abs(want)))
    assert float(np.max(np.abs(got - want))) / scale < 1.0e-12


def test_solve_A_certifies_the_true_residual_from_a_zero_start(bridge):
    sens = bridge.mechanical_sensitivity()
    v = _direction(bridge, 21)
    rhs, w1, w2 = _out(bridge, 3)
    sens.apply_A(rhs, v)  # a right-hand side that is exactly in the range of A
    scale = float(np.linalg.norm(rhs.to_numpy()))
    tol = 1.0e-10 * scale

    before = _snapshot(bridge)
    rep = sens.solve_A(rhs, w1, tol)
    _assert_unmoved(before, _snapshot(bridge))

    assert rep["certified"], rep
    assert rep["true_residual"] <= tol
    # Deterministic zero start => the same system solved twice is the same
    # answer, which is what makes A^-1 usable as a matrix-free operator.
    rep2 = sens.solve_A(rhs, w2, tol)
    assert rep2["iterations"] == rep["iterations"]
    assert np.allclose(w1.to_numpy(), w2.to_numpy(), rtol=0.0, atol=0.0)
    assert sens.sensitivity_solves == 2


def test_solve_A_restores_the_production_operator_registration(bridge):
    sens = bridge.mechanical_sensitivity()
    manager = bridge.sim_manager
    v = _direction(bridge, 31)
    rhs, w = _out(bridge, 2)
    sens.apply_A(rhs, v)
    sentinel = object()
    before_diag = getattr(manager.solver, "last_solve_diagnostics", sentinel)
    sens.solve_A(rhs, w, 1.0e-10 * float(np.linalg.norm(rhs.to_numpy())))
    assert manager.solver._A_apply.__self__ is manager
    assert manager.solver._A_apply.__func__ is type(manager)._apply_mechanical_operator
    # CG carries no diagnostics dict; GMRES does. Either way the adapter must
    # leave whatever was there exactly as it found it -- including absent.
    assert getattr(manager.solver, "last_solve_diagnostics", sentinel) is before_diag


def test_the_generation_tag_moves_only_when_mechanics_advances(bridge):
    sens = bridge.mechanical_sensitivity()
    v = _direction(bridge, 41)
    rhs, w = _out(bridge, 2)
    g0 = sens.generation
    sens.apply_A(rhs, v)
    sens.solve_A(rhs, w, 1.0e-10 * float(np.linalg.norm(rhs.to_numpy())))
    assert sens.generation == g0, "a sensitivity action changed the base linearization tag"
    bridge.mech_reequilibrate(1, 1.0)
    assert sens.generation != g0, "a nonlinear mechanical step did not bump the tag"


def test_a_surrogate_jacobian_policy_is_refused_rather_than_solved_against(bridge):
    """A surrogate Jacobian policy fails closed rather than return A^-1 of a different operator."""
    sens = bridge.mechanical_sensitivity()
    v = _direction(bridge, 51)
    rhs, w = _out(bridge, 2)
    sens.apply_A(rhs, v)
    object.__setattr__(bridge._mech_solver_cfg, "composite_jacobian_policy", "undamaged")
    try:
        with pytest.raises(RuntimeError, match="installs a surrogate operator"):
            sens.solve_A(rhs, w, 1.0e-12)
    finally:
        object.__setattr__(bridge._mech_solver_cfg, "composite_jacobian_policy", "exact")


@pytest.mark.bit_identity
def test_a_later_mech_step_is_bitwise_what_it_would_have_been(make_single_material_bridge):
    """Comparability guarantee: the default route does not shift."""
    strain = np.diag([2.0e-4, -6.0e-5, -6.0e-5])

    clean = make_single_material_bridge(dims=DIMS)
    clean.mech_step(0, np.diag([1.0e-3, -3.0e-4, -3.0e-4]), 1.0)
    clean_diag = clean.mech_step(1, strain, 1.0)
    clean_strain = clean.sim_data.strain.to_numpy()
    clean_stress = clean.sim_data.stress.to_numpy()

    used = make_single_material_bridge(dims=DIMS)
    used.mech_step(0, np.diag([1.0e-3, -3.0e-4, -3.0e-4]), 1.0)
    sens = used.mechanical_sensitivity()
    v = _direction(used, 61)
    rhs, w, y = _out(used, 3)
    sens.apply_A(y, v)
    rhs.copy_from(y)
    sens.solve_A(rhs, w, 1.0e-10 * float(np.linalg.norm(rhs.to_numpy())))
    used_diag = used.mech_step(1, strain, 1.0)

    assert np.array_equal(used.sim_data.strain.to_numpy(), clean_strain)
    assert np.array_equal(used.sim_data.stress.to_numpy(), clean_stress)
    assert used_diag["operator_applications"] == clean_diag["operator_applications"]
    assert used_diag["final_true_residual"] == clean_diag["final_true_residual"]


def test_the_generation_tag_equals_itself_before_any_mechanical_solve(
    make_single_material_bridge,
):
    """A tag that never matches itself makes the base-linearization guard inert.

    ``generation`` carried ``_last_initial_true_residual`` as a bare float,
    which is NaN until a mechanical solve has run in the session. ``NaN !=
    NaN``, so two reads taken microseconds apart against an unchanged base
    linearization compared UNEQUAL, and a Schur solve guarding on the tag
    would abort -- or, worse, a consumer inverting the test would treat every
    pair of applications as same-tangent; a spurious "sensitivity moved the
    state" report came from exactly this.

    Self-equality is the whole contract of an opaque tag, so it is pinned
    here at the state where the NaN actually occurs: a freshly built bridge,
    before anything has solved.
    """
    # NOT the `bridge` fixture: that one runs a load step first, which
    # populates the residual and hides the NaN this pins.
    fresh = make_single_material_bridge(dims=DIMS)
    sens = fresh.mechanical_sensitivity()
    tag = sens.generation
    assert tag == sens.generation, (
        f"generation tag is not equal to itself: {tag!r} -- the "
        "base-linearization guard cannot work"
    )
    assert not any(isinstance(v, float) and math.isnan(v) for v in tag), (
        f"generation tag still carries a bare NaN: {tag!r}"
    )


# ---------------------------------------------------------------------------
# The frozen sensitivity preconditioner
# ---------------------------------------------------------------------------
#
# A = G C_tan G with G an orthogonal projector, so the 215-355 Krylov
# iterations measured per solve_A on the real ply1 states are the
# voxel-to-voxel contrast of C_tan. These pin the two properties that make
# scaling it usable HERE: the assembly is charged honestly, and it happens
# once per base linearization rather than once per solve.


def test_the_default_form_is_the_non_local_one(make_single_material_bridge):
    """The local forms lose at realistic contrast, so neither may be default.

    Measured, iterations for none / componentwise / block at 1e4 contrast on
    16^3: 975 / 1201 / 1345. Gamma0 took 641.
    """
    b = make_single_material_bridge(dims=DIMS)
    info = b.mechanical_sensitivity().enable_projected_diagonal()
    assert info["preconditioner"] == "reference_green_gamma0", info


def test_the_projected_diagonal_cuts_iterations_on_a_CONTRASTING_cell(
    make_two_material_bridge,
):
    """The preconditioner removes CONTRAST, so contrast is what it needs.

    ``A = G C_tan G`` with ``G`` an orthogonal projector of unit spectrum:
    on a homogeneous cell ``A`` is already perfectly conditioned (the 4^3
    single-material fixture solves in 2 iterations) and a diagonal scaling
    can only add work. Measured on that fixture it took 6 iterations against
    2 -- which is not a defect, it is the statement that this preconditioner
    is for heterogeneous cells and should not be switched on blindly. The
    real ply1 states are the opposite regime: undamaged against
    ``g(d)``-degraded against condensed pair-boxel tangents, 215-355
    iterations per solve.

    So the gain is asserted where the mechanism applies, at 1000x stiffness
    contrast.
    """
    b = make_two_material_bridge(K_a=10.0, G_a=4.0, K_b=1.0e4, G_b=4.0e3, dims=DIMS)
    b.mech_step(0, np.diag([1.0e-3, -3.0e-4, -3.0e-4]), 1.0)
    sens = b.mechanical_sensitivity()

    v = _direction(b, 71)
    rhs, w_plain, w_precond = _out(b, 3)
    sens.apply_A(rhs, v)
    tol = 1.0e-10 * float(np.linalg.norm(rhs.to_numpy()))

    plain = sens.solve_A(rhs, w_plain, tol)
    assert plain["certified"], plain

    info = sens.enable_projected_diagonal(form="block")
    assert info["preconditioner"] == "projected_mandel_block"

    before = _snapshot(b)
    got = sens.solve_A(rhs, w_precond, tol)
    _assert_unmoved(before, _snapshot(b))

    assert got["certified"], got
    # Same linear system, so the same answer to solver tolerance -- a
    # preconditioner that changed the solution would be solving something
    # else.
    scale = float(np.max(np.abs(w_plain.to_numpy())))
    assert float(np.max(np.abs(w_precond.to_numpy() - w_plain.to_numpy()))) / scale < 1.0e-6
    assert got["iterations"] < plain["iterations"], (
        f"preconditioned solve took {got['iterations']} iterations against "
        f"{plain['iterations']} unpreconditioned at 1000x contrast"
    )


def test_the_assembly_is_frozen_across_solves_and_rebuilt_when_the_tangent_moves(bridge):
    """Once per base linearization, not once per solve.

    ``A`` is frozen for a whole outer Schur solve and each assembly
    costs six operator applications. Re-assembling per solve would spend
    6 x ~60 applications per outer solve against a tangent that never moved.
    """
    sens = bridge.mechanical_sensitivity()
    sens.enable_projected_diagonal()
    v = _direction(bridge, 81)
    rhs, w = _out(bridge, 2)
    sens.apply_A(rhs, v)
    tol = 1.0e-10 * float(np.linalg.norm(rhs.to_numpy()))

    for _ in range(3):
        sens.solve_A(rhs, w, tol)
    assert sens.preconditioner_assemblies == 1, (
        f"{sens.preconditioner_assemblies} assemblies for three solves at one base linearization"
    )

    bridge.mech_reequilibrate(1, 1.0)
    sens.solve_A(rhs, w, tol)
    assert sens.preconditioner_assemblies == 2, (
        "a nonlinear mechanical step moved the tangent and the diagonal was not rebuilt"
    )


def test_preconditioner_setup_is_charged_to_the_cost_measure(bridge):
    """Setup that does not show up in operator_applications looks free.

    ``StrainDiagonalAssembly`` probes through ``Apply_mechanical_operator``
    directly, bypassing this class's counter. The cost comparison is in
    operator applications, so an uncounted six-application
    setup would bias exactly the measurement the preconditioner has to win.
    """
    sens = bridge.mechanical_sensitivity()
    sens.enable_projected_diagonal()
    v = _direction(bridge, 91)
    rhs, w = _out(bridge, 2)
    sens.apply_A(rhs, v)
    before = sens.operator_applications
    sens.solve_A(rhs, w, 1.0e-10 * float(np.linalg.norm(rhs.to_numpy())))
    # one true-residual apply_A inside solve_A, plus the six setup probes
    assert sens.operator_applications - before >= 7, (
        "the six probe applications were not charged to operator_applications"
    )


def _sized_direction(bridge, seed, dims):
    """``_direction`` for a bridge whose grid is not the module-level DIMS."""
    sd = bridge.sim_data
    builder = ti.FieldsBuilder()
    f = ti.Matrix.field(sd.ndim, sd.ndim, dtype=sd.default_fp)
    builder.dense(ti.axes(*range(sd.ndim)), sd.b_mech.shape).place(f)
    builder.finalize()
    rng = np.random.default_rng(seed)
    a = rng.normal(scale=1.0e-3, size=(*dims, 3, 3))
    f.from_numpy(np.ascontiguousarray(0.5 * (a + np.transpose(a, (0, 1, 2, 4, 3)))))
    return f


def _sized_out(bridge, n, dims):
    sd = bridge.sim_data
    builder = ti.FieldsBuilder()
    fs = [ti.Matrix.field(sd.ndim, sd.ndim, dtype=sd.default_fp) for _ in range(n)]
    for f in fs:
        builder.dense(ti.axes(*range(sd.ndim)), sd.b_mech.shape).place(f)
    builder.finalize()
    return fs


def _iterations_by_form(make_two_material_bridge, contrast, dims):
    counts = {}
    for form in ("none", "componentwise", "block"):
        b = make_two_material_bridge(
            K_a=10.0,
            G_a=4.0,
            K_b=10.0 * contrast,
            G_b=4.0 * contrast,
            dims=dims,
            maxiter=4000,
        )
        b.mech_step(0, np.diag([1.0e-3, -3.0e-4, -3.0e-4]), 1.0)
        sens = b.mechanical_sensitivity()
        # NOT the module-level _direction/_out: those are pinned to DIMS and
        # would hand an 8^3 solve a 4^3 right-hand side.
        v = _sized_direction(b, 71, dims)
        rhs, w = _sized_out(b, 2, dims)
        sens.apply_A(rhs, v)
        tol = 1.0e-10 * float(np.linalg.norm(rhs.to_numpy()))
        if form != "none":
            sens.enable_projected_diagonal(form=form)
        report = sens.solve_A(rhs, w, tol)
        assert report["certified"], (form, report)
        counts[form] = report["iterations"]
    return counts


def test_the_6x6_block_beats_the_componentwise_diagonal_at_moderate_contrast(
    make_two_material_bridge,
):
    """Where local scaling works at all, the block form is the better one.

    The 6x6 inverse is exactly ``A^+`` on ``range(G)`` for a homogeneous
    tangent; the componentwise diagonal discards the volumetric/deviatoric
    coupling within each voxel and is not exact even then. Measured at 100x
    contrast on 8^3: 129 unpreconditioned, 118 componentwise, 110 block.
    """
    counts = _iterations_by_form(make_two_material_bridge, contrast=1.0e2, dims=(8, 8, 8))
    assert counts["block"] < counts["componentwise"] < counts["none"], counts


def test_local_scaling_HURTS_this_operator_at_high_contrast(make_two_material_bridge):
    """The negative result, pinned so it is not rediscovered.

    The argument for local scaling was: ``A = G C_tan G``, ``G`` is an
    orthogonal projector of unit spectrum, so the whole spectral spread is
    the contrast of ``C_tan`` and a local inverse removes it. That step is
    WRONG, because ``G`` and ``C`` do not commute:
    ``G C^-1 G . G C G = G C^-1 G C G`` is not similar to the identity, and
    at large contrast the scaling fights the projector rather than the
    contrast. This is why FFT homogenization preconditions with a REFERENCE
    MEDIUM (Gamma^0) instead.

    Measured at 1e4 contrast, iterations (none / componentwise / block):
    8^3 -> 440 / 488 / 506, and 16^3 -> 975 / 1201 / 1345. Both forms are
    worse than doing nothing, and the better local object is the worse
    preconditioner.

    Kept as a test because "we tried the obvious preconditioner and it made
    things worse" is expensive to rediscover on a GPU allocation.
    """
    counts = _iterations_by_form(make_two_material_bridge, contrast=1.0e4, dims=(8, 8, 8))
    assert counts["none"] < counts["componentwise"] < counts["block"], (
        f"high-contrast behaviour changed: {counts}. If local scaling now "
        "HELPS here, the reasoning in this test and the decision to pursue a "
        "reference-medium preconditioner both need revisiting."
    )
