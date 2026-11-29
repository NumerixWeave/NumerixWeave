"""Safeguarded Anderson acceleration of the bulk route's outer passes (Chen21 safeguard).

Binds :mod:`tifft.Sim_managers.strategies.chen21_anderson` to a live
:class:`~tifft.Sim_managers.wiring.composite_bulk_pf_route.CompositeBulkPFRoute`: the
evaluation operations (install, re-equilibrate, drive, bounds, natural map, certificate), the
device checkpoints (named bridge slots), the discrete branch state of the pair records, and a
NumPy adapter around tisolvers ``AndersonMixer``.

An Anderson proposal is only ever a trial: it is evaluated through the same install and
re-equilibration as the ordinary candidate, and kept only when it passes the physical gate or
is strictly better on both merits; otherwise the ordinary candidate is restored exactly.
"""

import numpy as np
import taichi as ti

from tifft.Sim_managers.strategies.chen21_anderson import (
    AndersonMixerOps,
    Chen21BulkDamageEvaluator,
    Chen21EvaluationOps,
)
from tisolvers.nonlinear.anderson import AndersonMixer
from tisolvers.utils.layout import Layout
from tisolvers.utils.snode_trees import finalize_tree

__all__ = ["BulkAnderson", "branch_state"]

#: Scratch and solver work fields a checkpoint need not carry: each is overwritten before it
#: is read by the next mechanics or phase call.
SLOT_DROPPABLE_FIELDS = (
    "sim.Ddamage",
    "sim.Dstrain",
    "sim.Stag_strain",
    "sim.b_mech",
    "sim.Ap_pf",
    "sim.b_pf",
    "manager._correction",
    "manager._nk_F",
    "manager._strain_step_start",
    "manager._strain_nr_step_start",
    "nk.delta",
    "nk.tmp",
    "nk.tmp2",
    "nk.x_temp",
    "nk.F_trial",
)
SLOT_PREFIX = "tifft_bulk_pf_anderson"


def branch_state(records) -> np.ndarray:
    """Discrete branch of every pair voxel, ordered by record then voxel.

    Bit 0: interface damage advancing (``z > z_accepted``); bit 1: contact (normal separation
    ``q_cache[:, 3] < 0``, the interface-basis component, not the global ``s``); bits 2-7 and
    8-13: the yarn and matrix closed-mode sets. Two candidates on different branches lie on
    different branches of the reduced map, so their merits are not compared.
    """
    chunks = []
    for domain in records:
        local = domain.local_czm
        n = int(local.device.n_voxels)
        q = np.asarray(local.q_cache.to_numpy(), dtype=np.float64)[:n]
        z = np.asarray(local.z.to_numpy(), dtype=np.float64)[:n]
        z_acc = np.asarray(local.z_accepted.to_numpy(), dtype=np.float64)[:n]
        closed_y = np.asarray(local.closed_yarn.to_numpy(), dtype=np.int64)[:n]
        closed_m = np.asarray(local.closed_matrix.to_numpy(), dtype=np.int64)[:n]
        contact = (q.reshape(n, -1)[:, 3] < 0.0).astype(np.int64)
        advancing = (z > z_acc + 1.0e-14).astype(np.int64)
        chunks.append(advancing | (contact << 1) | (closed_y << 2) | (closed_m << 8))
    if not chunks:
        return np.zeros(0, dtype=np.int16)
    return np.concatenate(chunks).astype(np.int16)


class _DeviceCheckpoint:
    """``CheckpointHandle`` on one named bridge slot (device copies, no host traffic)."""

    def __init__(self, bridge, slot: str) -> None:
        self._bridge = bridge
        self._slot = slot
        self._captured = False

    def capture(self) -> "_DeviceCheckpoint":
        self._bridge.begin_named_checkpoint(self._slot)
        self._captured = True
        return self

    def restore(self) -> None:
        if not self._captured:
            raise RuntimeError(f"checkpoint {self._slot!r} restored before capture")
        self._bridge.restore_named_checkpoint(self._slot, keep_open=True)

    @property
    def captured(self) -> bool:
        return self._captured

    @property
    def field_count(self) -> int:
        return len(self._bridge.candidate_state_fields())


class _NumpyMixer:
    """NumPy front of tisolvers ``AndersonMixer`` with staging fields allocated once."""

    def __init__(self, dims, config) -> None:
        self.mixer = AndersonMixer(
            [Layout(ndim=3, dims=dims, kind="scalar")],
            dtype=ti.f64,
            depth=int(config.depth),
            beta=float(config.beta),
            warmup=int(config.warmup),
            regularizer=float(config.regularizer),
            reduce_rank_window=bool(config.reduce_rank_window),
            name="tifft_bulk_pf_aa",
        )
        self._dk = ti.field(ti.f64)
        self._dp = ti.field(ti.f64)
        self._lower = ti.field(ti.f64)
        self._upper = ti.field(ti.f64)
        builder = ti.FieldsBuilder()
        builder.dense(ti.ijk, tuple(dims)).place(self._dk, self._dp, self._lower, self._upper)
        self._snode = finalize_tree(builder)

    def _observe(self, d_k, d_p) -> None:
        self._dk.from_numpy(np.ascontiguousarray(d_k, dtype=np.float64))
        self._dp.from_numpy(np.ascontiguousarray(d_p, dtype=np.float64))
        self.mixer.observe([self._dk], [self._dp])

    def _propose(self, lower, upper):
        self._lower.from_numpy(np.ascontiguousarray(lower, dtype=np.float64))
        self._upper.from_numpy(np.ascontiguousarray(upper, dtype=np.float64))
        return self.mixer.propose([self._lower], [self._upper])

    def _read_candidate(self) -> np.ndarray:
        (field,) = self.mixer.candidate_fields()
        return np.asarray(field.to_numpy(), dtype=np.float64).copy()

    def reset(self) -> None:
        self.mixer.reset()

    def ops_for_bounds(self, lower, upper) -> AndersonMixerOps:
        """Mixer operations with this pass's bounds as the proposal's box."""
        return AndersonMixerOps(
            observe=self._observe,
            propose=lambda: self._propose(lower, upper),
            read_candidate=self._read_candidate,
            accept=self.mixer.accept,
            discard_latest_observation=self.mixer.discard_latest_observation,
            reset=self.reset,
            history_count=lambda: int(self.mixer.history_count),
        )


class BulkAnderson:
    """Evaluator, mixer and checkpoints of one route; built when ``bulk_pf.anderson`` is set."""

    def __init__(self, route, config, *, dt: float) -> None:
        self.route = route
        self.config = config
        self.mixer = _NumpyMixer(route.dims, config)
        self.slot_trial = route.drive.new_slot("trial")
        bridge = route.bridge
        self._trial_local_base = 0
        self.counts = {"trials": 0, "retained": 0, "committed": 0}

        def install_bulk_damage(d_trial):
            self._trial_local_base = route.local_failures()
            route.install(d_trial)
            return {"pair_voxels": len(route.pair_mask.nonzero()[0])}

        def recover_drive():
            return route.drive.recover(self.slot_trial)

        def natural_map(d, residual, scale, lower, upper):
            return route.natural_map_at(d, residual, lower, upper)

        def common_certificate():
            return route.common_certificate(self._trial_local_base)

        def checkpoint_factory(purpose: str):
            slot = f"{SLOT_PREFIX}::{purpose}"
            dropped = set(SLOT_DROPPABLE_FIELDS)
            inventory = [
                (name, f) for name, f in bridge.candidate_state_fields() if name not in dropped
            ]
            bridge.allocate_named_checkpoint(slot, inventory=inventory)
            return _DeviceCheckpoint(bridge, slot).capture()

        ops = Chen21EvaluationOps(
            install_bulk_damage=install_bulk_damage,
            mech_reequilibrate=bridge.mech_reequilibrate,
            recover_drive=recover_drive,
            interface_damage_lattice=lambda *, accepted=False: route.z_lattice(accepted=accepted),
            bulk_raw_residual=lambda d, drive: drive,
            bulk_residual_scale=route.closure.residual_scale,
            common_certificate=common_certificate,
            cap_bounds=route.cap_bounds,
            natural_map=natural_map,
            mutable_state_fields=lambda: [],
            branch_state=lambda: branch_state(route.records),
            pair_mask=route.pair_mask,
            checkpoint_factory=checkpoint_factory,
        )
        self.evaluator = Chen21BulkDamageEvaluator(ops, step_idx=0, dt=dt)

    def begin_step(self, step_idx: int, dt: float) -> None:
        """A new load step starts a new map: clear the window."""
        self.mixer.reset()
        self.evaluator.set_step(step_idx, dt=dt)
