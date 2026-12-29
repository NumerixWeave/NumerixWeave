"""The erosion pass of a decomposed run: ``DistributedErosionDriver``.

An element is held by one rank, a node on a cut by several, and the pieces never change. The
criterion, the collapse latch and the zeroed state are per element and stay on the rank that holds
it. What the ranks must share, in the order of ``ErosionDriver.pass_``:

1. the numbers of new and of collapsed elements, summed once in every step. Every branch after
   that takes the sums, so a rank without a new element of its own runs the event too;
2. the live elements per node, counted on the piece and summed over the ranks. A node is an orphan
   when the sum is zero and touched when it fell, on every rank that holds it. A node of the cut
   can lose its last element, or a part of its mass, to an element of another rank. In ``mode:
   compression_only`` there are two such counts (below);
3. the rebuilt lumps of ``Mass``, ``Mass_phi`` and ``Mass_phi_shear``, summed before anything
   reads them: the placeholder 1 of an orphan written earlier would be added to a live node's
   mass, and the check that untouched nodes kept their mass would fail on every cut node;
4. whether the event restates every node: two ranks that decide differently would leave different
   bits in the mass and the acceleration of a node they share;
5. the smallest current element length when the collapse trigger removed an element
   (``ExplicitDynamicStrategy._regrow_deformed_cfl``).

Freezing, the damage pin and the restated acceleration follow pointwise from those sums and need
no exchange. The ledger adds a node on its owner and an element on its holder. Each rank keeps its
own share and the shares are summed when a row is written, so ``rows``, ``events``, ``KE0`` and
``energies()`` are those of the whole mesh on every rank, and rank 0 writes the one
``erosion_log.csv`` in the run's directory. ``energies()`` is therefore collective here.

``mode: compression_only``: a pressure-only element (latch 1) has left the phase field and keeps
its mass, so an event counts the elements with a phase field (latch 0) for the damage lumps and
the damage pin, and the elements with mass (latch below 2) for ``Mass`` and the frozen nodes. The
second count and ``Mass`` are summed only when the event deletes an element. That is a branch into
collective work which a rank cannot decide from its own elements: the guard or the collapse
trigger may have deleted one on another rank only. Every event therefore first sums the deleted
elements of the mesh, and all ranks compare that number with the one of the previous event.

Used without contact on a mesh with a single material card (``tifem.parallel.admission``).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from tifem.Sim_managers.strategies._erosion import ErosionDriver

_SUMMED_EVENT_COUNTS = ("n_distortion", "n_inverted", "n_collapsed", "n_eroded")


class DistributedErosionDriver(ErosionDriver):
    """``ErosionDriver`` on one rank's piece; :meth:`join` completes it collectively."""

    def __init__(self, strategy: Any, cfg: Any) -> None:
        self.run = strategy.parallel_run
        self._frozen_total = 0
        # compression_only: the deleted elements of the mesh, and whether the event under way
        # raised that number.
        self._deleted_total = 0
        self._removal = False
        super().__init__(strategy, cfg, self.run.directory if self.run.ctx.rank == 0 else None)

    def _allocate_device_ledger(self) -> None:
        import taichi as ti

        # Before the base class allocates and launches its first kernel: one SNode tree.
        n = self.nnodes
        self._owned_dev = ti.field(ti.i8, shape=n)
        self._orphan_owned = ti.field(ti.i8, shape=n)
        self._touched_owned = ti.field(ti.i8, shape=n)
        self._m_kin_owned = ti.field(ti.f64, shape=n)
        self._live = ti.field(ti.f64, shape=n)
        self._live_before = ti.field(ti.f64, shape=n)
        self._live_phase = ti.field(ti.f64, shape=n) if self.pressure_only else None
        super()._allocate_device_ledger()
        self._owned_dev.from_numpy(np.asarray(self.run.local.owned_mask, dtype=np.int8))

    def join(self) -> None:
        """Bind the exchanged fields and agree on the start values (collective)."""
        from tifem.Sim_managers.strategies._erosion_kernels import copy_scalar_kernel

        self.run.bind_erosion(self.sim.Mass, self._live, self._live_phase)
        self._count_live(self._live, 2 if self.pressure_only else 1)
        copy_scalar_kernel(self._live, self._live_before)
        (self.KE0,) = self.run.sum(self.KE0)
        self.scale = max(self.KE0, 0.0)

    def _count_live(self, live: Any, gone_state: int) -> None:
        """``live`` := the elements with a latch below ``gone_state`` at each held node, over all
        ranks (collective)."""
        from tifem.Sim_managers.strategies._erosion_kernels import live_elements_kernel

        live_elements_kernel(self.sim.ICON, self.mech.eroded, gone_state, live)
        self.run.assemble(live)

    # ------------------------------------------------------------------ the event
    def _agree_counts(self, n_new: int, n_collapsed: int) -> tuple[int, int]:
        n_new, n_collapsed = self.run.sum(n_new, n_collapsed)
        return round(n_new), round(n_collapsed)

    def _device_event(self, n_new_expected: int) -> tuple:
        """The event of the whole mesh as this rank sees it (collective); never ``None``.

        The reasons, the eroded count and the newly deleted elements are this rank's. The orphans
        follow from the summed counts of every held node, not from this rank's new elements.
        Under ``compression_only`` an event without a deletion leaves the mechanical count, the
        touched nodes and the mechanical orphans as they are.
        """
        from tifem.Sim_managers.strategies._erosion_kernels import (
            compact_new_elements_kernel,
            shared_orphans_kernel,
            shared_phase_orphans_kernel,
        )

        counts = compact_new_elements_kernel(
            self._reason_field(), self.mech.eroded, self._slot, self._new_buf
        )
        n_new, n_eroded, n_deleted = int(counts[0]), int(counts[1]), int(counts[2])
        newly_deleted = np.zeros(0, dtype=np.int64)
        if n_new > self._new_capacity:
            reasons = self.mech.erosion_new_reasons()
            reasons = reasons[reasons != 0]
            if self.pressure_only:
                newly_deleted = np.flatnonzero(self.mech.erosion_deleted_mask() & ~self._deleted)
        else:
            entries = self._new_buf.to_numpy()[:n_new]
            reasons = entries[:, 1]
            if self.pressure_only:
                newly_deleted = entries[entries[:, 2] == 2, 0]
        if self.pressure_only:
            deleted = round(self.run.sum(n_deleted)[0])
            self._removal = deleted > self._deleted_total
            self._deleted_total = deleted
            self._count_live(self._live_phase, 1)
            n_phase = int(
                shared_phase_orphans_kernel(
                    self._live_phase, self._referenced_dev, self._pf_orphan_dev
                )
            )
        orphans = self.orphans
        n_orphans = int(np.count_nonzero(orphans))
        if self._removal or not self.pressure_only:
            self._count_live(self._live, 2 if self.pressure_only else 1)
            known = n_orphans
            n_orphans = int(
                shared_orphans_kernel(
                    self._live,
                    self._live_before,
                    self._referenced_dev,
                    self._orphan_dev,
                    self._touched,
                )
            )
            if n_orphans != known:  # orphans never come back
                orphans = self._host_mask(self._orphan_dev)
        if self.pressure_only:
            phase = self._pf_orphan_dev, n_phase
        else:
            phase = self._orphan_dev, n_orphans
        return n_eroded, reasons, newly_deleted, orphans, n_orphans, *phase

    def _agree_removal(self, newly_deleted: np.ndarray) -> bool:
        """Whether any rank deleted an element, as ``_device_event`` found from the sum."""
        return self._removal

    def _mark_touched(self) -> None:
        """Nothing to do: ``_device_event`` marked the nodes whose summed count fell."""

    def _complete_lump(self, mass_field: Any) -> None:
        self.run.assemble(mass_field)

    def _agree_full(self, full: bool) -> bool:
        return self.run.sum(full)[0] > 0.0

    def _booked_masks(self) -> tuple[Any, Any]:
        from tifem.Sim_managers.strategies._erosion_kernels import owned_masks_kernel

        owned = self._orphan_owned, self._touched_owned
        owned_masks_kernel(self._orphan_dev, self._touched, self._owned_dev, *owned)
        return owned

    def _agree_event(self, event: dict[str, float]) -> dict[str, float]:
        frozen = np.count_nonzero(self.orphans & self.run.local.owned_mask)
        *counts, frozen = self.run.sum(*(event[name] for name in _SUMMED_EVENT_COUNTS), frozen)
        event.update(zip(_SUMMED_EVENT_COUNTS, map(round, counts), strict=True))
        event["n_frozen_new"] = round(frozen) - self._frozen_total
        self._frozen_total = round(frozen)
        return event

    def publish_events(self, start: int) -> None:
        if self.run.ctx.rank == 0:
            super().publish_events(start)

    # ------------------------------------------------------------------ the ledger
    def _ledger_owners(self) -> tuple[Any, bool]:
        return self._owned_dev, True

    def _ledger_mass(self) -> Any:
        from tifem.Sim_managers.strategies._erosion_kernels import owned_mass_kernel

        owned_mass_kernel(self._m_kin_dev, self._owned_dev, self._m_kin_owned)
        return self._m_kin_owned

    def _frozen_count(self) -> int:
        return self._frozen_total

    def _deleted_count(self) -> int:
        return self._deleted_total

    def _ledger_sums(self) -> tuple[float, float, float, int, dict[str, float]]:
        """The ledger of the whole mesh (collective)."""
        ke, e_live, e_ero, n_eroded, works = super()._ledger_sums()
        ke, e_live, e_ero, n_eroded, *sums = self.run.sum(
            ke, e_live, e_ero, n_eroded, *works.values()
        )
        return ke, e_live, e_ero, round(n_eroded), dict(zip(works, sums, strict=True))
