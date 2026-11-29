"""``Chen21BulkDamageEvaluator``: repeatable candidate evaluation and exact checkpoint restore.

Runs against a deterministic fake world; the cap bounds and natural map are the
real ``pf_czm_coupling`` functions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from tifft.Sim_managers.strategies.chen21_anderson import (
    Chen21BulkDamageEvaluator,
    Chen21EvaluationOps,
    NumericalCheckpoint,
    PhysicalAnchor,
)
from tifft.Sim_managers.wiring.pf_czm_coupling import (
    CapPolicy,
    build_cap_bounds,
    bulk_natural_map,
)

N = 6


class _NumpyField:
    """Minimal ``MutableField``: read()/write() over one owned NumPy array."""

    def __init__(self, initial: np.ndarray) -> None:
        self.array = np.array(initial, dtype=np.float64, copy=True)

    def read(self) -> np.ndarray:
        return self.array

    def write(self, values: np.ndarray) -> None:
        self.array = np.array(values, dtype=np.float64, copy=True)


@dataclass
class _World:
    """Deterministic toy mechanics + local-CZM state, standing in for the bridge."""

    d: _NumpyField
    z: _NumpyField
    z_accepted: _NumpyField
    strain: _NumpyField
    stress: _NumpyField
    cache_generation: _NumpyField
    install_calls: int = 0
    mech_calls: int = 0
    #: Discrete contact/loading branch state reported through ``branch_state``.
    branch: tuple[int, ...] = (0, 0, 0, 0, 0, 0)

    def fields(self) -> list[_NumpyField]:
        return [
            self.d,
            self.z,
            self.z_accepted,
            self.strain,
            self.stress,
            self.cache_generation,
        ]


def _build_world() -> _World:
    return _World(
        d=_NumpyField(np.zeros(N)),
        z=_NumpyField(np.zeros(N)),
        z_accepted=_NumpyField(np.zeros(N)),
        strain=_NumpyField(np.zeros(N)),
        stress=_NumpyField(np.zeros(N)),
        cache_generation=_NumpyField(np.zeros(1)),
    )


def _build_ops(world: _World, pair_mask: np.ndarray) -> Chen21EvaluationOps:
    def install_bulk_damage(d_trial: np.ndarray) -> dict:
        world.install_calls += 1
        world.d.write(d_trial)
        # Depends on the installed field, not just the call count, so two
        # different trial fields leave visibly different cache state.
        world.cache_generation.write(world.cache_generation.read() + 1.0 + float(np.sum(d_trial)))
        return {"pair_voxels": int(d_trial.size), "install_call": world.install_calls}

    def mech_reequilibrate(step_idx: int, dt: float) -> dict:
        world.mech_calls += 1
        d = world.d.read()
        modulus = np.maximum(1.0 - d, 1.0e-6)
        strain = 0.01 * (1.0 + d)  # toy feedback so strain tracks d
        stress = modulus * strain
        world.strain.write(strain)
        world.stress.write(stress)
        z_acc = world.z_accepted.read()
        z_trial = np.clip(0.3 + 0.5 * d, 0.0, 1.0)
        world.z.write(np.maximum(z_acc, z_trial))
        return {"converged": True, "mode": "toy-newton"}

    def recover_drive() -> np.ndarray:
        return world.stress.read() ** 2

    def interface_damage_lattice(*, accepted: bool = False) -> np.ndarray:
        return world.z_accepted.read() if accepted else world.z.read()

    def bulk_raw_residual(d: np.ndarray, drive: np.ndarray) -> np.ndarray:
        c, kb = 0.02, 0.1
        return c - 2.0 * drive + 2.0 * drive * d + kb * d

    def bulk_residual_scale() -> float:
        return 1.0

    def common_certificate() -> dict:
        return {
            "mechanical": {"normalized_residual": 1.0e-8, "passed": True},
            "interface": {"consistency": 1.0e-10, "passed": True},
        }

    def cap_bounds(d_accepted: np.ndarray, z: np.ndarray, composite_mask: np.ndarray):
        return build_cap_bounds(d_accepted, z, composite_mask, CapPolicy())

    def natural_map(d, residual, scale, lower, upper) -> dict:
        return bulk_natural_map(d, residual, scale, lower, upper)

    return Chen21EvaluationOps(
        install_bulk_damage=install_bulk_damage,
        mech_reequilibrate=mech_reequilibrate,
        recover_drive=recover_drive,
        interface_damage_lattice=interface_damage_lattice,
        bulk_raw_residual=bulk_raw_residual,
        bulk_residual_scale=bulk_residual_scale,
        common_certificate=common_certificate,
        cap_bounds=cap_bounds,
        natural_map=natural_map,
        mutable_state_fields=world.fields,
        branch_state=lambda: world.branch,
        pair_mask=pair_mask,
    )


@pytest.fixture
def rig():
    world = _build_world()
    pair_mask = np.array([True, True, False, False, True, False])
    ops = _build_ops(world, pair_mask)
    evaluator = Chen21BulkDamageEvaluator(ops, step_idx=0, dt=1.0)
    anchor = PhysicalAnchor(
        d_accepted=np.zeros(N),
        z_accepted=world.z_accepted.read().copy(),
        lam_current=0.01,
        attempt_id="attempt-1",
    )
    return world, evaluator, anchor


def _world_snapshot(world: _World) -> list[np.ndarray]:
    return [f.read().copy() for f in world.fields()]


def test_a_b_a_evaluation_agrees_exactly_and_restores_seed(rig):
    world, evaluator, anchor = rig
    anchor_digest_start = anchor.digest()
    seed = evaluator.snapshot_numerical_state()
    seed_snapshot = _world_snapshot(world)

    d_a = np.array([0.10, 0.20, 0.00, 0.30, 0.05, 0.00])
    d_b = np.array([0.40, 0.10, 0.20, 0.00, 0.30, 0.10])

    result_a1 = evaluator.evaluate_at_bulk_damage(d_a, seed, anchor, target=0.01, candidate_id="A1")
    # A moved the world away from the seed.
    assert not np.array_equal(world.d.read(), seed_snapshot[0])

    evaluator.evaluate_at_bulk_damage(d_b, seed, anchor, target=0.01, candidate_id="B")
    assert not np.array_equal(world.d.read(), result_a1.d)

    result_a2 = evaluator.evaluate_at_bulk_damage(d_a, seed, anchor, target=0.01, candidate_id="A2")

    # Repeatability: same declared seed + same candidate => identical result.
    assert np.array_equal(result_a1.d, result_a2.d)
    assert np.array_equal(result_a1.drive, result_a2.drive)
    assert result_a1.natural_map == result_a2.natural_map
    assert result_a1.certificate == result_a2.certificate
    assert result_a1.cap_signature == result_a2.cap_signature
    assert result_a1.branch_signature == result_a2.branch_signature
    assert result_a1.mechanics_converged == result_a2.mechanics_converged

    # evaluate_at_bulk_damage always restores evaluation_seed FIRST, so the
    # seed's own captured state is untouched by any of the three calls.
    seed.restore()
    for before, after in zip(seed_snapshot, _world_snapshot(world), strict=True):
        assert np.array_equal(before, after)

    # Physical anchor hashes never change.
    assert anchor.digest() == anchor_digest_start


def test_rejected_trial_restores_every_enumerated_array_exactly(rig):
    world, evaluator, anchor = rig
    anchor_digest_start = anchor.digest()
    seed = evaluator.snapshot_numerical_state()

    d_p = np.array([0.10, 0.20, 0.00, 0.30, 0.05, 0.00])
    d_aa = np.array([0.90, 0.85, 0.95, 0.80, 0.99, 0.70])  # deliberately large trial

    result_p = evaluator.evaluate_at_bulk_damage(d_p, seed, anchor, target=0.01, candidate_id="P")
    p_snapshot = _world_snapshot(world)
    p_checkpoint = evaluator.snapshot_numerical_state()

    counts_before_aa = (evaluator.mechanics_evaluations, evaluator.installs_performed)

    result_aa = evaluator.evaluate_at_bulk_damage(
        d_aa, seed, anchor, target=0.01, candidate_id="AA"
    )
    counts_after_aa_eval = (evaluator.mechanics_evaluations, evaluator.installs_performed)
    assert counts_after_aa_eval[0] == counts_before_aa[0] + 1
    assert counts_after_aa_eval[1] == counts_before_aa[1] + 1

    # The AA trial actually changed local z, cache-generation and mechanical
    # fields relative to P -- otherwise this would not be a discriminating
    # rejection test.
    aa_snapshot = _world_snapshot(world)
    names = ("d", "z", "z_accepted", "strain", "stress", "cache_generation")
    changed = {
        name
        for name, before, after in zip(names, p_snapshot, aa_snapshot, strict=True)
        if not np.array_equal(before, after)
    }
    assert {"d", "z", "strain", "stress", "cache_generation"} <= changed

    # Reject: restore P_checkpoint exactly.
    evaluator.restore_numerical_state_exactly(p_checkpoint)
    for name, expected in zip(names, p_snapshot, strict=True):
        actual = getattr(world, name).read()
        assert np.array_equal(actual, expected), f"{name} not restored exactly"

    # Work counters are NOT rolled back by the rejection.
    counts_after_restore = (evaluator.mechanics_evaluations, evaluator.installs_performed)
    assert counts_after_restore == counts_after_aa_eval
    assert counts_after_restore != counts_before_aa

    # Physical anchor hash never changed across the accepted P evaluation,
    # the rejected AA evaluation, or the restore.
    assert anchor.digest() == anchor_digest_start
    assert result_p.candidate_id == "P"
    assert result_aa.candidate_id == "AA"


def test_checkpoint_restore_without_capture_raises():
    checkpoint = NumericalCheckpoint([])
    with pytest.raises(RuntimeError):
        checkpoint.restore()
