"""Load-step transaction semantics for coupled plastic + phase-field steps.

* Constitutive reference pinning — a composite with small-strain plastic and
  PFF-damaged domains must NOT re-commit its start-of-increment
  constitutive reference (``strain_t``/``stress_t``/``peeq_t``) once per PFF
  outer stagger. The reference must stay pinned across every stagger of one
  physical load step and commit exactly once, on load-step acceptance,
  symmetric with the ``damage_prev`` pinning.
* Structural carrier discovery — ``SimDataBridge._load_step_state_fields`` must
  discover ``SimData`` Taichi carriers structurally (``vars()``), not via a
  hand-maintained list, so a newly added field is automatically inside the
  load-step transaction.

See lesson L136.
"""

from __future__ import annotations

import numpy as np
import pytest
import taichi as ti

from tifft.Operators.GOps import GOps
from tifft.Sim_managers.config.schema import (
    BulkShearElasticParams,
    J2PlasticParams,
    MaterialConfig,
    MechanicalSolverConfig,
    PFModelParams,
    PFParams,
)
from tifft.Sim_managers.factories.grid_factory import GridMetadata
from tifft.Sim_managers.factories.material_factory import MaterialFactory
from tifft.Sim_managers.factories.solver_factory import SolverFactory
from tifft.Sim_managers.wiring.sim_data_bridge import SimDataBridge
from tisolvers.utils.layout import Layout

_K = 10_000.0
_G = 5_000.0
_PLASTIC = {"sigma0": 100.0, "K": 200.0, "n": 0.2, "p0": 0.001}


def _voigt(tensor: np.ndarray) -> np.ndarray:
    return tensor[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]


def _j2_oracle(sigma_n: np.ndarray, deps: np.ndarray, peeq_n: float) -> tuple[np.ndarray, float]:
    """Independent bisection radial return for the ``PowerLawSimp`` law.

    Mirrors ``test_small_strain_plasticity_live_routing.py::_j2_oracle`` exactly (same material family,
    same closed-form bisection on the scalar consistency residual) so this
    module does not depend on that one, but stays cross-checkable against
    it. ``PowerLawSimp`` has no rate term (``H`` = 1, ``drate`` = 0), so
    ``dt`` never enters — the return map is a pure function of
    ``(sigma_n, deps, peeq_n)``.
    """
    lame = _K - 2.0 * _G / 3.0
    C = np.zeros((6, 6))
    C[:3, :3] = lame
    C[np.arange(3), np.arange(3)] += 2.0 * _G
    C[3:, 3:] = np.eye(3) * 2.0 * _G
    trial = sigma_n + C @ deps
    mean = np.mean(trial[:3])
    deviator = trial.copy()
    deviator[:3] -= mean
    seq = np.sqrt(
        1.5 * (np.dot(deviator[:3], deviator[:3]) + 2.0 * np.dot(deviator[3:], deviator[3:]))
    )

    def resistance(p: float) -> float:
        return _PLASTIC["sigma0"] + _PLASTIC["K"] * (
            (p + _PLASTIC["p0"]) ** _PLASTIC["n"] - _PLASTIC["p0"] ** _PLASTIC["n"]
        )

    if seq <= resistance(peeq_n):
        return trial, peeq_n
    lo, hi = 0.0, seq / (3.0 * _G)
    for _ in range(160):
        mid = 0.5 * (lo + hi)
        residual = seq - 3.0 * _G * mid - resistance(peeq_n + mid)
        if residual > 0.0:
            lo = mid
        else:
            hi = mid
    dlam = 0.5 * (lo + hi)
    normal = 1.5 * deviator / seq
    return trial - dlam * (C @ normal), peeq_n + dlam


def _make_plastic_plus_pff_bridge(tmp_path) -> SimDataBridge:
    """2-phase 4^3 grid: material 0 small-strain plastic, material 1 PFF-elastic.

    Neither material carries BOTH flags (``update_history_for_domain``
    raises ``NotImplementedError`` for a plastic+PFF domain today — see
    ``test_sim_data_bridge_pff.py::test_plastic_pff_combination_raises`` —
    so a single-domain plastic+PFF material is not an executable path). Two
    SEPARATE domains of a composite, one plastic, one PFF-damaged, is: the
    PFF outer stagger drives the SAME mechanical Newton solve over both, so
    a damage change in domain 1 redistributes local strain into domain 0 at
    fixed macro average — exactly the reference-pinning mechanism.
    """
    dims = (4, 4, 4)
    phases = np.zeros(dims, dtype=np.int32)
    phases[2:, :, :] = 1
    configs = [
        MaterialConfig(
            id=0,
            type="PowerLawSimp",
            Elastic=BulkShearElasticParams(K=_K, G=_G),
            Plastic=_PLASTIC,
        ),
        MaterialConfig(
            id=1,
            type="Elastic",
            Elastic=BulkShearElasticParams(K=_K, G=_G),
            PF_model=PFModelParams(
                pf_type="spall", params=PFParams(Gc=1.0, ell=0.5, xi=1.0, a1=1.0, a2=0.0)
            ),
        ),
    ]
    dx = 0.25
    grid = GridMetadata(dims=dims, spacing=(dx, dx, dx), periodic=True)
    materials = MaterialFactory.create(configs, ti_type=ti.f64)
    gops = GOps(dims, 2, dx, freq="Standard", ndim=3, default_fp=ti.f64)
    mech_cfg = MechanicalSolverConfig(
        type="newton_krylov",
        linear_solver="cg",
        preconditioner="none",
        rtol=1.0e-10,
        maxiter=300,
    )
    layout = Layout(ndim=3, dims=dims, kind="matrix", mat_dim=3)
    bundle = SolverFactory.build_mechanical(mech_cfg, layout, dtype=ti.f64)
    return SimDataBridge(
        grid=grid,
        materials=materials,
        material_configs=configs,
        microstructure_phases=phases,
        gops=gops,
        mech_solver_bundle=bundle,
        fft_backend=None,
        ti_type=ti.f64,
        mech_solver_cfg=mech_cfg,
        damage_enabled=True,
        sim_name="plastic_pff_stagger",
        output_folder=str(tmp_path / "plastic_pff_stagger"),
        loading_fn=lambda i: np.zeros((3, 3), dtype=np.float64),
        output_field_names=["stress"],
        torch_device="cpu",
    )


def test_plastic_pff_stagger_pins_reference_and_commits_once(tmp_path):
    """A 2-stagger PFF load step must integrate the
    small-strain plastic return map ONCE, from the true load-step-start
    reference, over the full local strain change — not once per stagger
    from each stagger's own (uncommitted-until-now) predecessor.

    Committing ``sd.commit_small_strain_state()`` on EVERY converged stagger
    (the ``mech_step`` at ``stag == 0`` and every later ``mech_reequilibrate``)
    would advance ``strain_t``/``stress_t``/``peeq_t`` mid-load-step. On this
    scenario that commits ``peeq_t = 0.00789031...`` after stagger 0 (macro
    increment, yields the plastic domain) and keeps it through stagger 1 (a
    damage-driven re-equilibration that elastically UNLOADS the plastic
    domain), while a one-shot oracle integration of the SAME final strain from
    a true zero start gives ``peeq = 0.00331502...`` — less than half.
    """
    bridge = _make_plastic_plus_pff_bridge(tmp_path)
    sd = bridge.sim_data
    assert sd.has_plastic_small_strain

    dt = 0.25
    applied_strain = np.diag([0.02, -0.004, 0.0])

    bridge.begin_load_step_transaction()

    # Stagger 0: the scheduled macro increment. Yields the plastic domain.
    diag0 = bridge.mech_step(0, applied_strain, dt)
    assert diag0["converged"]

    # The constitutive reference must NOT have moved yet: it stays pinned
    # at the true load-step-start value (zero, for a fresh SimData) until
    # the transaction commits. This is the direct structural assertion of
    # "pin across every stagger, commit once on acceptance."
    np.testing.assert_array_equal(sd.strain_t.to_numpy(), np.zeros_like(sd.strain_t.to_numpy()))
    np.testing.assert_array_equal(sd.peeq_t.to_numpy(), np.zeros_like(sd.peeq_t.to_numpy()))

    # Simulate a damage jump on the PFF (elastic) domain — the trigger for
    # a fixed-load mechanical re-equilibration, without paying for a real
    # FISTA solve (irrelevant here; the mechanism under test is
    # purely the mechanical Newton solve + constitutive commit timing).
    n_pff = sd.damage.shape[0]
    sd.damage.from_numpy(np.full(n_pff, 0.5, dtype=np.float64))

    # Stagger 1: fixed-load re-equilibration after the damage change.
    diag1 = bridge.mech_reequilibrate(0, dt)
    assert diag1["converged"]

    # Still pinned — the SECOND stagger must not have committed either.
    np.testing.assert_array_equal(sd.strain_t.to_numpy(), np.zeros_like(sd.strain_t.to_numpy()))
    np.testing.assert_array_equal(sd.peeq_t.to_numpy(), np.zeros_like(sd.peeq_t.to_numpy()))

    bridge.commit_load_step_transaction()

    # After acceptance: the return map must equal an INDEPENDENT one-shot
    # integration from the true (zero) load-step-start reference over the
    # FULL final local strain change, for every plastic voxel.
    final_strain = sd.strain_t.to_numpy()
    final_stress = sd.stress_t.to_numpy()
    final_peeq = sd.peeq_t.to_numpy()
    n_dof = final_peeq.shape[0]
    assert n_dof > 0
    for dof in range(n_dof):
        expected_stress, expected_peeq = _j2_oracle(np.zeros(6), _voigt(final_strain[dof]), 0.0)
        np.testing.assert_allclose(_voigt(final_stress[dof]), expected_stress, rtol=1e-6, atol=1e-6)
        assert final_peeq[dof] == pytest.approx(expected_peeq, rel=1e-6)

    # Sanity: the plastic domain genuinely yielded (a trivial all-elastic
    # scenario would not exercise the pinning at all).
    assert np.max(final_peeq) > 0.0


def test_single_call_outside_transaction_still_commits_immediately(tmp_path):
    """Non-regression: a direct ``mech_step`` call OUTSIDE any load-step
    transaction (the historical single-call contract exercised by
    ``test_small_strain_plasticity_live_routing.py::test_real_fft_newton_solver_converges_and_commits_plastic_state``)
    must still commit immediately — reference pinning must not defer commit
    for callers that never open a transaction (the no-damage strategy arm,
    and any direct/legacy caller)."""
    bridge = _make_plastic_plus_pff_bridge(tmp_path)
    sd = bridge.sim_data
    result = bridge.mech_step(0, np.diag([0.02, -0.004, 0.0]), 0.25)
    assert result["converged"]
    assert np.max(sd.peeq_t.to_numpy()) > 0.0
    assert np.linalg.norm(sd.stress_t.to_numpy()) > 0.0


def test_load_step_transaction_auto_covers_new_simdata_field(tmp_path):
    """``_load_step_state_fields`` must discover a NEW SimData
    Taichi field structurally, without a code change to the bridge.

    Simulates "someone adds a field to SimData" by attaching a fresh
    ``ti.field`` under a name that cannot collide with any existing
    ``SimData`` attribute, directly on the live instance (Python allows
    arbitrary attribute assignment on a plain object) — then asserts the
    ``vars(sd)``-based sweep picks it up and it round-trips through a
    rollback.
    """
    bridge = _make_plastic_plus_pff_bridge(tmp_path)
    sd = bridge.sim_data

    probe = ti.field(dtype=ti.f64, shape=sd.peeq.shape)
    probe.fill(0.0)
    sd._transaction_probe_field = probe

    names = {name for name, _ in bridge._load_step_state_fields()}
    assert "sim._transaction_probe_field" in names, (
        "a newly attached SimData Taichi field must appear in the "
        "load-step transaction carrier list without any bridge code change"
    )

    bridge.begin_load_step_transaction()
    probe.fill(9.0)
    bridge.rollback_load_step_transaction()
    np.testing.assert_array_equal(probe.to_numpy(), np.zeros_like(probe.to_numpy()))


def test_load_step_transaction_excludes_documented_static_simdata_fields(tmp_path):
    """The narrow, documented transaction exclusion set stays narrow.

    ``Xis``/``Xis_imag`` (write-once frequency grid) and ``A_avg``/
    ``G_over_L``/``G_times_L`` (PF-preconditioner scalars) must be absent
    from the transaction carrier list — verifying the exclusion set at
    ``SimDataBridge._SIMDATA_TRANSACTION_EXCLUDED_FIELDS`` is exactly what
    is documented, not silently different.
    """
    bridge = _make_plastic_plus_pff_bridge(tmp_path)
    names = {name for name, _ in bridge._load_step_state_fields()}
    for excluded in ("Xis", "Xis_imag", "A_avg", "G_over_L", "G_times_L"):
        assert f"sim.{excluded}" not in names, excluded
    # And a sample of the ordinary carriers ARE still present (the sweep
    # did not accidentally drop everything).
    for present in ("strain", "stress", "strain_t", "stress_t", "peeq"):
        assert f"sim.{present}" in names, present


def _make_finite_strain_plastic_bridge(tmp_path) -> SimDataBridge:
    """A 1-voxel finite-strain J2 bridge, for the deferred-rollover guard.

    ``SimData.finalize`` seeds ``be_t = F_t = I`` and then zero-fills
    ``be_new`` (overwritten before it is read), so a rollover that fires
    without a real solve writes a SINGULAR ``be_t``. That is the observable
    consequence this fixture exists to expose.
    """
    dims = (1, 1, 1)
    config = MaterialConfig(
        id=0,
        type="J2FiniteStrain",
        Plastic=J2PlasticParams(K=_K, mu=_G, H=200.0, tauy0=100.0),
    )
    grid = GridMetadata(dims=dims, spacing=(1.0, 1.0, 1.0), periodic=True)
    materials = MaterialFactory.create([config], ti_type=ti.f64, formulation="finite_strain")
    gops = GOps(
        dims,
        1,
        1.0,
        freq="Standard",
        ndim=3,
        default_fp=ti.f64,
        formulation="finite_strain",
    )
    mech_cfg = MechanicalSolverConfig(
        type="newton_krylov",
        linear_solver="cg",
        preconditioner="none",
        rtol=1.0e-8,
        maxiter=10,
    )
    layout = Layout(ndim=3, dims=dims, kind="matrix", mat_dim=3)
    bundle = SolverFactory.build_mechanical(mech_cfg, layout, dtype=ti.f64)
    return SimDataBridge(
        grid=grid,
        materials=materials,
        material_configs=[config],
        microstructure_phases=np.zeros(dims, dtype=np.int32),
        gops=gops,
        mech_solver_bundle=bundle,
        fft_backend=None,
        ti_type=ti.f64,
        mech_solver_cfg=mech_cfg,
        damage_enabled=False,
        sim_name="finite_noop_rollover",
        output_folder=str(tmp_path / "finite_noop_rollover"),
        loading_fn=lambda _i: np.zeros((3, 3), dtype=np.float64),
        output_field_names=["F", "P"],
        torch_device="cpu",
        formulation="finite_strain",
    )


def test_noop_only_transaction_does_not_roll_over_unwritten_history(tmp_path):
    """A transaction whose only call is an accepted zero-increment no-op has
    no converged candidate, so the deferred rollover must NOT fire.

    ``mech_step``'s finite-strain branch early-returns on a zero macro
    increment BEFORE the return map runs, so ``be_new`` still holds the
    zero-fill left by ``SimData.finalize``. Rolling that over writes
    ``be_t = 0`` — a singular elastic Finger tensor whose next log-strain
    return map evaluates ``log(0)``. ``be_t`` must remain the identity.
    See lesson L137.
    """
    bridge = _make_finite_strain_plastic_bridge(tmp_path)
    sd = bridge.sim_data
    assert getattr(sd, "has_plastic_finite_strain", False), "fixture must be plastic"

    identity = np.broadcast_to(np.eye(3), sd.be_t.to_numpy().shape)
    np.testing.assert_allclose(sd.be_t.to_numpy(), identity, atol=1e-15)

    bridge.begin_load_step_transaction()
    result = bridge.mech_step(0, np.zeros((3, 3)), 0.25)
    assert result["converged"], "a zero increment is an accepted no-op"
    bridge.commit_load_step_transaction()

    np.testing.assert_allclose(
        sd.be_t.to_numpy(),
        identity,
        atol=1e-15,
        err_msg=(
            "committing a transaction with no real solve rolled unwritten "
            "be_new (zero-filled) into be_t, producing a singular elastic "
            "Finger tensor"
        ),
    )
    assert np.linalg.det(sd.be_t.to_numpy()[0, 0, 0]) > 0.5
    assert bridge._load_step_transaction_snapshot is None


def test_reequilibration_alone_is_a_real_solve_and_still_commits(tmp_path):
    """Guard against over-correcting reference pinning: a fixed-load re-equilibration
    carries a zero macro increment but IS a real solve, so it must arm the
    deferred commit on its own.

    Re-equilibration is deliberately the FIRST and ONLY solve in the
    transaction. An earlier version of this test ran a nonzero ``mech_step``
    first, which armed the commit by itself and left the assertion passing
    even when zero-increment re-equilibration was misclassified as a trivial
    no-op — it could not detect the failure mode it existed to guard. The
    live load is staged directly into ``sim_data.strain`` instead, so nothing
    but the re-equilibration can arm anything.

    The failure this pins is the quiet one: a held-load step that opens with
    an accepted no-op and then re-equilibrates after damage evolution would
    silently DISCARD the plastic work its re-equilibration produced.
    See lesson L137.
    """
    bridge = _make_plastic_plus_pff_bridge(tmp_path)
    sd = bridge.sim_data

    # Stage a yielding macro strain without going through ``mech_step``.
    staged = np.zeros_like(sd.strain.to_numpy())
    staged[..., 0, 0] = 0.02
    staged[..., 1, 1] = -0.004
    sd.strain.from_numpy(staged)
    ti.sync()

    bridge.begin_load_step_transaction()
    assert bridge.mech_reequilibrate(0, 0.25)["converged"]
    # Still pinned: the deferred commit has not run yet.
    assert np.max(sd.peeq_t.to_numpy()) == 0.0
    bridge.commit_load_step_transaction()

    assert np.max(sd.peeq_t.to_numpy()) > 0.0, (
        "a fixed-load re-equilibration is a real solve; classifying it as a "
        "trivial zero-increment no-op silently discards its plastic work"
    )


def test_failing_deferred_commit_rolls_back_and_closes_transaction(tmp_path):
    """A deferred commit that raises must reject the whole load step, not
    leave a half-accepted step or a permanently open transaction.

    The strategy calls ``commit_load_step_fn`` from the ``else:`` arm of its
    try/except, so its own rollback handler cannot fire for a failure raised
    here. See lesson L137.
    """
    bridge = _make_plastic_plus_pff_bridge(tmp_path)
    sd = bridge.sim_data

    bridge.begin_load_step_transaction()
    strain_before = sd.strain.to_numpy().copy()
    peeq_t_before = sd.peeq_t.to_numpy().copy()

    assert bridge.mech_step(0, np.diag([0.02, -0.004, 0.0]), 0.25)["converged"]
    # The reference is still pinned mid-transaction.
    np.testing.assert_array_equal(sd.peeq_t.to_numpy(), peeq_t_before)

    original = sd.commit_small_strain_state

    def _raise() -> None:
        raise RuntimeError("hostile commit failure")

    sd.commit_small_strain_state = _raise
    try:
        with pytest.raises(RuntimeError, match="hostile commit failure"):
            bridge.commit_load_step_transaction()
    finally:
        sd.commit_small_strain_state = original

    # Whole load step rejected: state restored to load-step start.
    np.testing.assert_array_equal(sd.strain.to_numpy(), strain_before)
    np.testing.assert_array_equal(sd.peeq_t.to_numpy(), peeq_t_before)

    # And the transaction is CLOSED, not stuck active: the bridge is reusable.
    # On the unfixed code this next call raises "already active".
    bridge.begin_load_step_transaction()
    assert bridge.mech_step(0, np.diag([0.02, -0.004, 0.0]), 0.25)["converged"]
    bridge.commit_load_step_transaction()
    assert np.max(sd.peeq_t.to_numpy()) > 0.0
