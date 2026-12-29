"""Host side of phase-field element erosion on the explicit PF strategies: ``ErosionDriver``.

Once per accepted step, after the damage update and before the state swap, ``ErosionDriver.pass_``:

1. adds the step's work to the energy ledger with the mass the corrector used;
2. latches the elements meeting the criterion (``ErosionMixin.erosion_check``; with
   ``min_cfl_ratio`` also the live elements whose CFL length ``V / A_max`` has collapsed below
   that fraction of their reference length, ``erosion_latch``) and zeroes the state of every
   eroded element; a collapse erosion lets the deformed-mesh dt grow back
   (``_regrow_deformed_cfl``), since that dt followed the collapsing element;
3. on new erosions, rebuilds the lumped mass without the eroded elements and books the kinetic
   energy ``1/2 (m_old - m_new) |v|^2`` the nodes lose; nodes left with no live element
   (orphans) are frozen (``v = a = 0`` from now on, mass placeholder 1 in the corrector, zero
   kinetic mass) and their phase fields pinned to 1; the forward-Euler damage lumps are rebuilt
   the same way (placeholder 1 on orphans, whose residual is zero);
4. refreshes HEX20 exposed faces after mass rebuilding, or extends HEX8 contact to live nodes;
   newly exposed material meets the same rigid-wall plane instead of passing through it;
   new contact nodes keep their velocity until their gap closes;
5. writes a row of ``<output>/erosion_log.csv`` on erosion steps and every ``log_interval`` steps.

``mode: compression_only``: a newly eroded element keeps its mass (step 3 runs only for the
elements the inversion guard deletes, ``eroded == 2``), so its nodes are neither orphaned nor
frozen and the mass is not rebuilt; it still leaves the phase field, whose orphans (nodes with
no live element) are pinned to 1 and given the placeholder lump. Its pressure work stays in
``E_int_eroded``; the log adds ``n_deleted``.

Energy balance (all nodes, trapezoidal works):
``KE + E_kin_eroded + E_wall + E_bc_kin + W_F - W_R - C - KE_0 = 0`` with ``F`` = ``sim.Force``
(internal minus external loads), ``R = M a + F`` the constraint/contact reactions (zero at free
nodes) and ``C = sum_n dt_n^2 / 8 (a_n+1 M a_n+1 - a_n M a_n)``: central difference (beta = 0,
gamma = 1/2) satisfies ``dKE + 1/2 (F_n + F_n+1) . du = dt^2 / 8 d(a M a)`` exactly at free nodes
for any internal force, so the balance is round-off there and measures the BC, contact and
erosion bookkeeping.

A kinematic constraint that overwrites the state breaks the two update relations
``u_n+1 = u_n + dt v_n + dt^2/2 a_n`` and ``v_n+1 = v*_n+1 = v_n + dt/2 (a_n + a_n+1)``. With
``du~ = u_n+1 - (u_n + dt v_n + dt^2/2 a_n)`` (the predictor projection onto the wall, a
displacement BC) the step's balance increment is exactly
``sum m [1/2 (|v_n+1|^2 - |v*_n+1|^2) - 1/2 (a_n + a_n+1) . du~]`` (``_erosion_kernels.ledger_step_kernel``): the
kinetic energy the velocity overwrite removes (a node stopped on the wall loses its normal
velocity: the impact loss of a perfectly plastic wall) and the inertial work over the
displacement correction. ``E_wall`` books it on the rigid-wall dofs that touch the wall this
step, ``E_bc_kin`` on the Dirichlet (velocity / displacement BC) dofs, both as energy removed
(positive = lost); the rest (``E_kin_other``, in the log as a check) is round-off. Erosion restates ``a_n+1 = -F_n+1 / m_new`` on the remaining nodes and books
the change of the modified kinetic energy ``sum m (|v|^2 / 2 - dt^2 / 8 |a|^2)``. The internal energy splits as ``sum_live W_e`` + ``E_int_eroded =
sum_eroded W_e`` (``ErosionMixin``), and ``W_loads = sum_e W_e - W_F`` is the work of the
external loads.

Device form: the ledger increments of a step are one device reduction over the nodal fields
and the previous-step copies the driver keeps on the device (``_erosion_kernels``), a log row's
kinetic and element energies another, and the collapse trigger is a per-element device
comparison. A step in which nothing erodes therefore reads only scalars back to the host.
An erosion event finds its new elements and its orphans on the device: the new elements with
their reason and latch are compacted into a fixed buffer, and the orphans follow from integer
live-element counts per node, so the host reads back a short list (the new elements and their
new orphan nodes) rather than the element masks; an event too large for the buffers takes the
full-array path. The freezing, the previous-copy restatement, the damage lumps and the phase
pin are device kernels on the orphan masks, and so is the mass restatement: the nodes no new
element touches keep their mass exactly, the acceleration and the masses are restated
elementwise, and the event's kinetic work is one device reduction. The host mirrors of the
masses and frozen dofs are patched from the compacted list of touched nodes, so neither the
corrector nor the ledger uploads anything after an event. Contact routes also upload the touching wall dofs
when that set changes, and the HEX8 wall extension reads the positions on an event.

On a decomposed run ``_erosion_distributed.DistributedErosionDriver`` replaces the methods under
"what a decomposed run agrees on" below; here each of them returns its argument or this
driver's own field.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any

import numpy as np

from tifem.FE_integrators._erosion import orphan_nodes

logger = logging.getLogger(__name__)

# Driver attributes an accepted step changes. ``rows`` and ``events`` only grow and are
# rolled back by length; the log file handle is not ledger state.
_HOST_STATE = (
    "E_kin_eroded",
    "E_wall",
    "E_bc_kin",
    "E_kin_other",
    "W_F",
    "W_R",
    "C",
    "scale",
    "m_kin",
    "orphans",
    "_deleted",
    "contact_nodes_added",
    "_steps_since_row",
    "_events_reported",
)

# Previous-step nodal copies of the ledger (device fields), by driver attribute.
_PREVIOUS = {"_u_prev": "u", "_v_prev": "v", "_a_prev": "a", "_F_prev": "F", "_R_prev": "R"}
_PREVIOUS_ORDER = ("u", "F", "R", "a", "v")
_PHASE_MASS_MISMATCH = "Erosion phase mass does not match the surviving phase support"
# Capacity of the device list of an event's new elements, and of their new orphan nodes;
# an event past either falls back to the full-array path.
_NEW_ELEMENT_CAPACITY = 8192
_NEW_NODE_CAPACITY = 32768
# Reason code of a collapse erosion in ``erosion_new_reasons``.
_COLLAPSED = 4
# Works and booked energies the driver accumulates step by step.
_WORKS = ("E_kin_eroded", "E_wall", "E_bc_kin", "E_kin_other", "W_F", "W_R", "C")

_LOG_COLUMNS = (
    "step",
    "time",
    "n_eroded",
    "n_new",
    "n_frozen_nodes",
    "KE",
    "E_int_live",
    "E_int_eroded",
    "E_kin_eroded",
    "E_wall",
    "E_bc_kin",
    "E_kin_other",
    "W_F",
    "W_R",
    "W_loads",
    "C",
    "balance",
    "balance_rel",
)


class _Hex8WallTrial:
    """Save existing host wall and release state for an explicit attempt."""

    def __init__(self, updater, capacity):
        self.updater = updater
        self.wall = updater.contact
        self._touching = np.empty(capacity, dtype=bool)
        self._state = None

    def take(self):
        wall = self.wall
        # The touching flags change in place during a step: keep a copy of their values.
        np.copyto(self._touching[: len(wall.nodes)], wall.touching)
        self._state = self.updater.released, wall.get_state()

    def restore(self):
        wall = self.wall
        self.updater.released, state = self._state
        wall.set_state(state)
        np.copyto(wall.touching, self._touching[: len(wall.nodes)])


class ErosionDriver:
    """Per-step erosion pass, mass and damage-lump rebuild, and the energy ledger of one strategy."""

    def __init__(self, strategy: Any, cfg: Any, output_dir: Path | None) -> None:
        self.strategy = strategy
        self.cfg = cfg
        self.sim = strategy._sim
        self.grouped = getattr(strategy._mech_op, "erosion", None) is not None
        self.mech = strategy._erosion_assembly()
        if not getattr(self.mech, "_erosion", False):
            raise RuntimeError(
                "damage.erosion is enabled but the mechanical integrator was built without it"
            )
        self.conn = np.asarray(self.sim.ICON.to_numpy(), dtype=np.int64)
        self._contact_surface = None
        self._referenced_mask: np.ndarray | None = None
        if self.conn.shape[1] == 20:
            from tifem.bc_loads._contact_surface import Hex20ContactSurface

            self._contact_surface = Hex20ContactSurface(self.conn)
        self.nnodes = int(self.sim.Mass.shape[0])
        self._wall_trial = None
        if self.grouped:
            walls = tuple(
                updater
                for updater in strategy.components.time_bcs
                if getattr(updater, "contact", None) is not None
            )
            expected = sum(
                bc.after_ramp == "contact" for bc in strategy.config.boundary_conditions.dirichlet
            )
            if len(walls) != expected or len(walls) > 1:
                raise ValueError("Grouped HEX8 erosion contact requires one resolved wall node set")
            if walls:
                self._wall_trial = _Hex8WallTrial(walls[0], self.nnodes)
        self.dim = int(np.asarray(strategy._lumped_mass).size // self.nnodes)
        # Kinetic (physical) nodal mass: zero on orphans, unlike the corrector's mass.
        self.m_kin = np.asarray(self.sim.Mass.to_numpy(), dtype=np.float64).copy()
        # The corrector mass mirror an event may patch in place of a full rebuild: one this
        # driver wrote, or the start lump when it is the nodal mass repeated per dof. Any other
        # (restart, rollback) takes the full rebuild once.
        lumped = strategy._lumped_mass
        self._mirror_src: Any = None
        if np.array_equal(
            np.asarray(lumped).reshape(self.nnodes, -1), np.repeat(self.m_kin[:, None], self.dim, 1)
        ):
            self._mirror_src = lumped
        self.orphans = np.zeros(self.nnodes, dtype=bool)
        # compression_only: eroded elements keep their mass until the inversion guard deletes them.
        self.pressure_only = bool(getattr(self.mech, "_ero_pressure_only", False))
        self._deleted = np.zeros(self.conn.shape[0], dtype=bool)
        self._columns = list(_LOG_COLUMNS)
        if self.pressure_only:
            self._columns.insert(self._columns.index("n_frozen_nodes"), "n_deleted")
        self.E_kin_eroded = 0.0
        # Kinematic-constraint losses (module docstring): wall, Dirichlet dofs, the rest.
        self.E_wall = 0.0
        self.E_bc_kin = 0.0
        self.E_kin_other = 0.0
        self.W_F = 0.0
        self.W_R = 0.0
        self.C = 0.0
        self.events: list[dict[str, float]] = []
        self._events_reported = 0
        self.contact_nodes_added = 0
        self.rows: list[dict[str, float]] = []
        self._log_path = None if output_dir is None else Path(output_dir) / "erosion_log.csv"
        self._log_handle: Any = None
        self._log_writer: Any = None
        self._continuation_log = False
        self._steps_since_row = 0
        self.min_cfl_ratio = getattr(cfg, "min_cfl_ratio", None)
        if self.min_cfl_ratio is not None and self.conn.shape[1] not in (4, 8, 10, 20):
            raise ValueError(
                "damage.erosion.min_cfl_ratio needs HEX8, HEX20, TET4 or TET10 elements "
                f"({self.conn.shape[1]}-node elements have no CFL length)"
            )
        self._allocate_device_ledger()
        self._sync_masses()
        # Previous-step copies from the start state; the start force is the residual
        # f_int(u_0) - f_ext(0) the start acceleration was seeded from.
        self._copy_current_state()
        self.KE0 = self._kinetic_energy()
        self.scale = max(self.KE0, 0.0)

    def _allocate_device_ledger(self) -> None:
        """Allocate the device fields of the ledger and of the collapse trigger, all at once.

        Fields allocated together share one SNode tree; every allocation after a kernel launch
        starts a new one, which is never freed (see lesson L20261106-yrzd).
        """
        import taichi as ti

        sim = self.sim
        for name in ("Displacement", "Velocity", "Acceleration", "Force"):
            field = getattr(sim, name, None)
            if getattr(field, "n", None) != 3 or tuple(field.shape) != (self.nnodes,):
                raise RuntimeError(
                    f"damage.erosion needs sim.{name} as a (nnodes,) Taichi 3-vector field"
                )
        n = self.nnodes
        self._prev = {key: ti.Vector.field(3, ti.f64, shape=n) for key in _PREVIOUS_ORDER}
        # Physical (kinetic) and corrector nodal masses, mirrored from their host arrays.
        self._m_kin_dev = ti.field(ti.f64, shape=n)
        self._m_corr_dev = ti.field(ti.f64, shape=n)
        self._m_kin_src: Any = None
        self._m_corr_src: Any = None
        # Touching rigid-wall dofs (contact routes), uploaded when that set changes.
        self._wall_dev = ti.Vector.field(3, ti.i8, shape=n)
        self._wall_host: np.ndarray | None = None
        # Dirichlet dofs, for a constraint mask whose layout the ledger kernel cannot read.
        self._bc_dev = ti.Vector.field(3, ti.i8, shape=n)
        # Orphan masks of an erosion event: mechanical (frozen nodes) and phase-field (pinned
        # nodes; differs from the mechanical one under ``compression_only``). Scratch: written
        # at each event before use, so a grouped rollback need not restore them.
        self._orphan_dev = ti.field(ti.i8, shape=n)
        self._pf_orphan_dev = ti.field(ti.i8, shape=n)
        # Orphan detection and the new-element list of an event (scratch too): live-element
        # counts per node, the referenced-node mask (filled once below), and fixed buffers for
        # the new elements (element, reason, latch) and for their new orphan nodes.
        self._live_count = ti.field(ti.i32, shape=n)
        self._live_count_pf = ti.field(ti.i32, shape=n) if self.pressure_only else self._live_count
        self._referenced_dev = ti.field(ti.i8, shape=n)
        nelem, nverts = self.conn.shape
        self._new_capacity = max(1, min(nelem, _NEW_ELEMENT_CAPACITY))
        self._new_buf = ti.Vector.field(3, ti.i32, shape=self._new_capacity)
        self._node_capacity = max(1, min(nverts * self._new_capacity, _NEW_NODE_CAPACITY))
        self._node_buf = ti.field(ti.i32, shape=self._node_capacity)
        self._slot = ti.field(ti.i32, shape=())
        # Mass restatement of an event (scratch too): the mass before the rebuild, the nodes of
        # the new removed elements, and those nodes with their new corrector mass, compacted.
        self._mass_old = ti.field(ti.f64, shape=n)
        self._touched = ti.field(ti.i8, shape=n)
        self._changed_ids = ti.field(ti.i32, shape=self._node_capacity)
        self._changed_mass = ti.field(ti.f64, shape=self._node_capacity)
        # The corrector's frozen-dof mask, which an event writes on the device: allocated here
        # when the strategy has none yet, never during a step.
        if self.strategy._frozen_dev is None:
            self.strategy._frozen_dev = ti.Vector.field(3, ti.i8, shape=n)
        # Previous-step copies saved by ``capture_host_state``. The grouped route rolls steps
        # back and must not allocate during them (each allocation is a new SNode tree), so it
        # gets them here; any other caller allocates them on first use.
        self._prev_saved: dict[str, Any] | None = None
        if self.grouped:
            self._prev_saved = {key: ti.Vector.field(3, ti.f64, shape=n) for key in _PREVIOUS_ORDER}
        # Collapse trigger: reference CFL length per element, filled once from the start mesh.
        self._length_ref = None
        if self.min_cfl_ratio is not None:
            self._length_ref = ti.field(ti.f64, shape=self.conn.shape[0])
        # Kernels only after every allocation above (one SNode tree).
        from tifem.Sim_managers.strategies._erosion_kernels import (
            element_lengths_kernel,
            referenced_nodes_kernel,
        )

        if self._length_ref is not None:
            element_lengths_kernel(sim.position, sim.position, sim.ICON, False, self._length_ref)
        referenced_nodes_kernel(sim.ICON, self._referenced_dev)

    # ------------------------------------------------------------------ state access
    def _disp(self) -> np.ndarray:
        return np.asarray(self.sim.Displacement.to_numpy(), dtype=np.float64).reshape(-1, 3)

    def _vel(self) -> np.ndarray:
        return np.asarray(self.sim.Velocity.to_numpy(), dtype=np.float64).reshape(-1, 3)

    def _acc(self) -> np.ndarray:
        return np.asarray(self.sim.Acceleration.to_numpy(), dtype=np.float64).reshape(-1, 3)

    def _force(self) -> np.ndarray:
        return np.asarray(self.sim.Force.to_numpy(), dtype=np.float64).reshape(-1, 3)

    def _corrector_mass(self) -> np.ndarray:
        """(nnodes, 1) nodal mass of the corrector (placeholder 1 on frozen nodes, where a = 0)."""
        return np.asarray(self.strategy._lumped_mass, dtype=np.float64).reshape(-1, self.dim)[:, :1]

    def _sync_masses(self) -> None:
        """Upload ``m_kin`` and the corrector mass when their host arrays were replaced.

        Both are replaced, never changed in place (erosion events, rollback, restart), so an
        identity check finds every change without reading anything back.
        """
        if self.m_kin is not self._m_kin_src:
            self._m_kin_dev.from_numpy(np.ascontiguousarray(self.m_kin, dtype=np.float64))
            self._m_kin_src = self.m_kin
        lumped = self.strategy._lumped_mass
        if lumped is not self._m_corr_src:
            mass = np.ascontiguousarray(self._corrector_mass()[:, 0])
            self._m_corr_dev.from_numpy(mass)
            self._m_corr_src = lumped

    def _copy_current_state(self) -> None:
        """Previous-step copies := the current ``u, v, a, F`` and ``R = M a + F``."""
        from tifem.Sim_managers.strategies._erosion_kernels import (
            copy_vector_kernel,
            reaction_kernel,
        )

        sim = self.sim
        prev = self._prev
        copy_vector_kernel(sim.Displacement, prev["u"])
        copy_vector_kernel(sim.Velocity, prev["v"])
        copy_vector_kernel(sim.Acceleration, prev["a"])
        copy_vector_kernel(sim.Force, prev["F"])
        reaction_kernel(self._m_corr_dev, sim.Acceleration, sim.Force, prev["R"])

    def _row_sums(self) -> tuple[float, float, float, int]:
        """``(KE, E_int_live, E_int_eroded, n_eroded)`` by one device reduction."""
        from tifem.Sim_managers.strategies._erosion_kernels import ledger_row_kernel

        self._sync_masses()
        work = getattr(self.mech, "_ero_w", None)
        if work is None:
            work = self.mech.state.work
        sums = ledger_row_kernel(self.sim.Velocity, self._ledger_mass(), work, self.mech.eroded)
        return 0.5 * float(sums[0]), float(sums[1]), float(sums[2]), round(float(sums[3]))

    def _kinetic_energy(self) -> float:
        """``1/2 sum m_kin |v|^2`` [J]."""
        return self._row_sums()[0]

    def capture_contact_trial(self):
        if self._wall_trial is not None:
            self._wall_trial.take()

    def restore_contact_trial(self):
        if self._wall_trial is not None:
            self._wall_trial.restore()

    def capture_host_state(self):
        """Save the ledger before acceptance can change it.

        The previous-step device copies are saved device to device; the host arrays are
        replaced, never changed in place, so references suffice.
        """
        from tifem.Sim_managers.strategies._erosion_kernels import copy_vectors_kernel

        strategy = self.strategy
        nodal = (
            strategy._lumped_mass_host,
            strategy._frozen_dofs_host,
            strategy._mass_dev_stale,
            strategy._frozen_dev_stale,
            self._mirror_src,
        )
        if self._prev_saved is None:
            import taichi as ti

            self._prev_saved = {
                key: ti.Vector.field(3, ti.f64, shape=self.nnodes) for key in _PREVIOUS_ORDER
            }
        copy_vectors_kernel(
            tuple(self._prev[key] for key in _PREVIOUS_ORDER),
            tuple(self._prev_saved[key] for key in _PREVIOUS_ORDER),
        )
        values = {name: getattr(self, name) for name in _HOST_STATE}
        return values, nodal, len(self.events), len(self.rows)

    def restore_host_state(self, snapshot):
        from tifem.Sim_managers.strategies._erosion_kernels import copy_vectors_kernel

        values, nodal, events, rows = snapshot
        for name, value in values.items():
            setattr(self, name, value)
        copy_vectors_kernel(
            tuple(self._prev_saved[key] for key in _PREVIOUS_ORDER),
            tuple(self._prev[key] for key in _PREVIOUS_ORDER),
        )
        del self.events[events:]
        del self.rows[rows:]
        (
            self.strategy._lumped_mass_host,
            self.strategy._frozen_dofs_host,
            self.strategy._mass_dev_stale,
            self.strategy._frozen_dev_stale,
            self._mirror_src,
        ) = nodal
        # The ledger's device masses may hold a restatement the restored host arrays do not
        # (an exception after the restate kernel): upload them again at their next use.
        self._m_kin_src = None
        self._m_corr_src = None

    # ------------------------------------------------- what a decomposed run agrees on
    def _ledger_mass(self) -> Any:
        """Nodal field whose ``sum m |v|^2`` is this driver's share of the kinetic energy."""
        return self._m_kin_dev

    def _ledger_owners(self) -> tuple[Any, bool]:
        """``(owned, owned_only)`` of ``ledger_step_kernel``."""
        return self._orphan_dev, False

    def _booked_masks(self) -> tuple[Any, Any]:
        """The orphan and touched masks whose kinetic work this driver books."""
        return self._orphan_dev, self._touched

    def _agree_counts(self, n_new: int, n_collapsed: int) -> tuple[int, int]:
        """Elements eroded in this step, and those of them that collapsed."""
        return n_new, n_collapsed

    def _mark_touched(self) -> None:
        """``_touched`` := the nodes of this step's new mechanically removed elements."""
        from tifem.Sim_managers.strategies._erosion_kernels import mark_touched_kernel

        mark_touched_kernel(
            self.sim.ICON,
            self._reason_field(),
            self.mech.eroded,
            2 if self.pressure_only else 1,
            self._touched,
        )

    def _complete_lump(self, mass_field: Any) -> None:
        """Add what other ranks hold of a rebuilt nodal lump, before anything reads it."""

    def _agree_removal(self, newly_deleted: np.ndarray) -> bool:
        """Whether this ``compression_only`` event deletes an element, so that mass is removed."""
        return newly_deleted.size > 0

    def _agree_full(self, full: bool) -> bool:
        """Whether an event restates every node instead of the touched ones."""
        return full

    def _agree_event(self, event: dict[str, float]) -> dict[str, float]:
        """The event record of the whole mesh."""
        return event

    def _frozen_count(self) -> int:
        return int(np.count_nonzero(self.orphans))

    def _deleted_count(self) -> int:
        """Elements ``compression_only`` has deleted."""
        return int(np.count_nonzero(self._deleted))

    def _ledger_sums(self) -> tuple[float, float, float, int, dict[str, float]]:
        """``_row_sums()`` and the accumulated works by name (``_WORKS``)."""
        return (*self._row_sums(), {name: getattr(self, name) for name in _WORKS})

    # ------------------------------------------------------------------ per step
    def pass_(self, step: int, time: float, *, defer_output=False) -> int:
        """Run the erosion pass of one accepted step; return the number of newly eroded elements."""
        from tifem.Sim_managers.strategies._erosion_kernels import copy_vector_kernel

        dt = float(self.strategy.dt)
        w_f, w_r, c, e_wall, e_bc, e_other = self._ledger_step(dt)
        self.W_F += 0.5 * w_f
        self.W_R += 0.5 * w_r
        self.C += dt * dt / 8.0 * c
        self.E_wall -= e_wall
        self.E_bc_kin -= e_bc
        self.E_kin_other -= e_other

        n_new = self.mech.erosion_check()
        n_collapsed = 0 if self._length_ref is None else self._latch_collapsed()
        n_new += n_collapsed
        n_new, n_collapsed = self._agree_counts(n_new, n_collapsed)
        if n_new:
            self._apply_new_erosion(time, n_new, dt)
        if n_collapsed:
            regrow = getattr(self.strategy, "_regrow_deformed_cfl", None)
            if callable(regrow):
                regrow()
        # Writes only eroded elements: with none, it changes nothing.
        self.mech.erosion_zero_state()
        # After the erosion pass, which freezes the orphans' velocity.
        copy_vector_kernel(self.sim.Velocity, self._prev["v"])
        if self.grouped:
            self._validate_accepted_ledger()

        self._steps_since_row += 1
        if n_new or self._steps_since_row >= self.cfg.log_interval:
            self._write_row(step, time, n_new, defer_output=defer_output)
            self._steps_since_row = 0
        return n_new

    def _ledger_step(self, dt: float) -> tuple[float, ...]:
        """This step's ledger sums (``ledger_step_kernel``); moves ``u, F, R, a`` to the previous copies."""
        from tifem.Sim_managers.strategies._erosion_kernels import ledger_step_kernel

        self._sync_masses()
        has_wall = self._sync_wall()
        (mask_a, kind_a), (mask_b, kind_b) = self._dirichlet_masks()
        sim = self.sim
        prev = self._prev
        sums = ledger_step_kernel(
            sim.Displacement,
            sim.Force,
            sim.Acceleration,
            sim.Velocity,
            self._m_corr_dev,
            prev["u"],
            prev["F"],
            prev["R"],
            prev["a"],
            prev["v"],
            self._wall_dev,
            has_wall,
            mask_a,
            kind_a,
            mask_b,
            kind_b,
            *self._ledger_owners(),
            dt,
        )
        return tuple(float(sums[k]) for k in range(6))

    def _sync_wall(self) -> bool:
        """Mirror the touching rigid-wall dofs to the device; False when no wall is active.

        The walls keep their touching flags on the host, so this builds the mask there and
        uploads it only when it changed.
        """
        contacts = [contact for contact in self.strategy._get_contacts() if contact.active]
        if not contacts:
            return False
        wall = np.zeros((self.nnodes, 3), dtype=bool)
        for contact in contacts:
            wall[contact.nodes[contact.touching], contact.comp] = True
        if self._wall_host is None or not np.array_equal(wall, self._wall_host):
            self._wall_dev.from_numpy(wall.astype(np.int8))
            self._wall_host = wall
        return True

    def _dirichlet_masks(self) -> tuple[tuple[Any, int], tuple[Any, int]]:
        """The velocity and displacement constraint masks as ``(field, mask kind)`` kernel arguments.

        A Taichi mask laid out per node or per node component is read in place; any other Taichi
        mask is read back and merged with the others into ``_bc_dev`` (a per-step transfer; the
        explicit constraint policies all use i8 vector masks, read in place).
        """
        from tifem.Sim_managers.strategies._erosion_kernels import (
            MASK_NODE,
            MASK_NODE_COMP,
            MASK_NONE,
            MASK_VECTOR,
        )
        from tifem.Sim_managers.strategies.base import is_device_field

        n = self.nnodes
        direct, other = [], []
        for field in ("velocity", "displacement"):
            constraints = self.strategy._get_constraints(field)
            mask = getattr(constraints, "mask", None)
            if mask is None or not hasattr(mask, "to_numpy"):
                continue
            shape = tuple(getattr(mask, "shape", ()))
            kind = MASK_NONE
            if is_device_field(mask):
                if getattr(mask, "n", None) == 3 and getattr(mask, "m", 1) == 1 and shape == (n,):
                    kind = MASK_VECTOR
                elif getattr(mask, "n", None) is None and shape == (n,):
                    kind = MASK_NODE
                elif getattr(mask, "n", None) is None and shape == (n, 3):
                    kind = MASK_NODE_COMP
            (direct if kind != MASK_NONE else other).append((mask, kind))
        if other:
            bc = np.zeros((n, 3), dtype=bool)
            for mask, _ in direct + other:
                flags = np.asarray(mask.to_numpy() != 0).reshape(n, -1)
                bc |= np.broadcast_to(flags, (n, 3))
            self._bc_dev.from_numpy(bc.astype(np.int8))
            direct = [(self._bc_dev, MASK_VECTOR)]
        while len(direct) < 2:
            direct.append((self._wall_dev, MASK_NONE))
        return direct[0], direct[1]

    def _validate_accepted_ledger(self) -> None:
        """Check the already observed state after mass and velocity restatement."""
        from tifem.Sim_managers.strategies._erosion_kernels import nonfinite_vectors_kernel

        scalars = (
            self.E_kin_eroded,
            self.E_wall,
            self.E_bc_kin,
            self.E_kin_other,
            self.W_F,
            self.W_R,
            self.C,
        )
        copies = tuple(self._prev[key] for key in _PREVIOUS_ORDER)
        if not np.isfinite(scalars).all() or nonfinite_vectors_kernel(copies) != 0:
            raise ValueError("Erosion produced a nonfinite accepted ledger")

    def _latch_collapsed(self) -> int:
        """Delete the live elements whose current CFL length is below ``min_cfl_ratio`` of their reference.

        Per element on the device (``collapse_latch_kernel``); under ``compression_only`` they
        are deleted (state 2) as well.
        """
        from tifem.Sim_managers.strategies._erosion_kernels import collapse_latch_kernel

        sim = self.sim
        return int(
            collapse_latch_kernel(
                sim.position,
                sim.Displacement,
                sim.ICON,
                self.mech.eroded,
                self._reason_field(),
                self._length_ref,
                float(self.min_cfl_ratio),
                2 if self.pressure_only else 1,
                _COLLAPSED,
            )
        )

    def _apply_new_erosion(self, time: float, n_new: int, dt: float) -> None:
        self.mech.erosion_zero_state()
        event = self._device_event(n_new)
        full = event is None
        if full:
            event = self._host_event()
        n_eroded, reasons, newly_deleted, orphans, n_orphans, pf_dev, n_pf = event

        newly_frozen = 0
        mass_changed = not self.pressure_only
        if self.pressure_only:
            # Pressure-only elements keep their mass; only guard-deleted ones lose it.
            mass_changed = self._agree_removal(newly_deleted)
            if mass_changed:
                deleted = self._deleted.copy()
                deleted[newly_deleted] = True
                newly_frozen = self._remove_mass(orphans, n_orphans > 0, dt, full=full)
                self._deleted = deleted
        else:
            newly_frozen = self._remove_mass(orphans, n_orphans > 0, dt, full=full)

        self._rebuild_damage_lumps(pf_dev, n_pf > 0)
        self._pin_phase_fields(pf_dev, n_pf > 0)
        if mass_changed:
            # Walls cache the face-node mass; every contact re-reads it after this rebuild.
            for contact in self.strategy._get_contacts():
                contact.invalidate_mass()
        if not self.grouped or (mass_changed and self._wall_trial is not None):
            self._extend_contacts()

        self.events.append(
            self._agree_event(
                {
                    "time": float(time),
                    "n_new": int(n_new),
                    "n_distortion": int(np.count_nonzero(reasons == 2)),
                    "n_inverted": int(np.count_nonzero(reasons == 3)),
                    "n_collapsed": int(np.count_nonzero(reasons == 4)),
                    "n_eroded": int(n_eroded),
                    "n_frozen_new": int(newly_frozen),
                }
            )
        )
        if not self.grouped:
            self.publish_events(len(self.events) - 1)

    def _reason_field(self) -> Any:
        """The (nelem,) i8 reason field of the last erosion check (``erosion_new_reasons``).

        A single integrator holds it as ``_ero_new``; the grouped assembly only in its shared
        ``state``.
        """
        reason = getattr(self.mech, "_ero_new", None)
        return self.mech.state.reason if reason is None else reason

    def _device_event(self, n_new_expected: int) -> tuple | None:
        """This step's erosion event from the device; ``None`` sends it to the full-array path.

        Returns ``(n_eroded, reasons, newly_deleted, orphans, n_orphans, pf_dev, n_pf)``: the
        reason codes of the new elements, the ids of the newly deleted ones (``compression_only``),
        the host mechanical orphan mask (``self.orphans`` plus the new orphans, the same array
        when none is new) and its count, and the device phase-field orphan mask and its count.
        ``_orphan_dev`` (and ``_pf_orphan_dev``) hold the masks afterwards.

        A node can only become an orphan through a new mechanically removed element it belongs
        to (it was live through that element), so the new orphans are found among those
        elements' nodes; reading them back is a list, not a nodal array.

        That holds only if every latch change of the step carries its reason code. A latch set
        without one (a write outside the pass, a latch present at driver start) is caught by
        scalar checks: the listed new elements must number ``n_new_expected``, the deleted
        elements (``compression_only``) the host count plus the newly deleted ones, and the
        patched host orphans the device count. A failed check, like a buffer overflow, returns
        ``None``: the event then takes the full-array path, which rebuilds everything from the
        latch.
        """
        from tifem.Sim_managers.strategies._erosion_kernels import (
            compact_new_elements_kernel,
            new_orphan_nodes_kernel,
            orphan_masks_kernel,
        )

        sim = self.sim
        counts = compact_new_elements_kernel(
            self._reason_field(), self.mech.eroded, self._slot, self._new_buf
        )
        n_new, n_eroded, n_deleted = int(counts[0]), int(counts[1]), int(counts[2])
        if n_new != n_new_expected or n_new > self._new_capacity:
            return None
        entries = self._new_buf.to_numpy()[:n_new]
        reasons = entries[:, 1]
        gone_state = 2 if self.pressure_only else 1
        newly_deleted = entries[entries[:, 2] == 2, 0] if self.pressure_only else entries[:0, 0]
        n_known = int(np.count_nonzero(self._deleted)) + len(newly_deleted)
        if self.pressure_only and n_deleted != n_known:
            return None
        counts = orphan_masks_kernel(
            sim.ICON,
            self.mech.eroded,
            self._referenced_dev,
            self._live_count,
            self._live_count_pf,
            self._orphan_dev,
            self._pf_orphan_dev,
            self.pressure_only,
        )
        n_mech, n_pf = int(counts[0]), int(counts[1])
        orphans = self.orphans
        if n_mech != int(np.count_nonzero(orphans)):
            found = int(
                new_orphan_nodes_kernel(
                    self._new_buf,
                    n_new,
                    gone_state,
                    sim.ICON,
                    self._orphan_dev,
                    self._slot,
                    self._node_buf,
                )
            )
            if found > self._node_capacity:
                orphans = self._host_mask(self._orphan_dev)
            else:
                orphans = orphans.copy()
                orphans[self._node_buf.to_numpy()[:found]] = True
            if int(np.count_nonzero(orphans)) != n_mech:
                return None
        pf_dev = self._pf_orphan_dev if self.pressure_only else self._orphan_dev
        return n_eroded, reasons, newly_deleted, orphans, n_mech, pf_dev, n_pf

    def _host_event(self) -> tuple:
        """``_device_event`` from full-array reads and ``orphan_nodes`` (the reference path)."""
        eroded = self.mech.erosion_mask()
        reasons = self.mech.erosion_new_reasons()
        reasons = reasons[reasons != 0]
        if self.pressure_only:
            deleted = self.mech.erosion_deleted_mask()
            newly_deleted = np.flatnonzero(deleted & ~self._deleted)
            orphans = orphan_nodes(self.conn, deleted, self.nnodes)
            pf_orphans = orphan_nodes(self.conn, eroded, self.nnodes)
            self._node_mask_on_device(self._pf_orphan_dev, pf_orphans)
            pf_dev, n_pf = self._pf_orphan_dev, int(np.count_nonzero(pf_orphans))
        else:
            newly_deleted = np.zeros(0, dtype=np.int64)
            orphans = orphan_nodes(self.conn, eroded, self.nnodes)
            pf_dev, n_pf = self._orphan_dev, int(np.count_nonzero(orphans))
        self._node_mask_on_device(self._orphan_dev, orphans)
        n_orphans = int(np.count_nonzero(orphans))
        return (
            int(np.count_nonzero(eroded)),
            reasons,
            newly_deleted,
            orphans,
            n_orphans,
            pf_dev,
            n_pf,
        )

    def publish_events(self, start: int) -> None:
        """Report topology changes after their state has been accepted."""
        for event in self.events[start:]:
            logger.info(
                "Erosion at t=%.6e: %d new element(s) (%d by distortion only, %d deleted by the "
                "inversion guard, %d collapsed), %d eroded, %d frozen node(s)",
                event["time"],
                event["n_new"],
                event["n_distortion"],
                event["n_inverted"],
                event["n_collapsed"],
                event["n_eroded"],
                self._frozen_count(),
            )

    def publish_pending_events(self) -> None:
        """Emit grouped event diagnostics after the strategy advances its accepted clock."""
        if self._events_reported < len(self.events):
            self.publish_events(self._events_reported)
            self._events_reported = len(self.events)

    def _remove_mass(self, orphans: np.ndarray, any_orphan: bool, dt: float, *, full: bool) -> int:
        """Rebuild the lump without the removed elements, freeze the orphans; return how many are new.

        ``orphans`` is the host mask of every orphan, also held by ``_orphan_dev``. Normally only
        the nodes of the new removed elements (``_touched``) and the orphans change. ``full``
        (the event took the full-array path), a mirror or device mask the driver cannot vouch
        for, or a rebuilt mass that moved on an untouched node (non-grouped route; the grouped
        route refuses it) restate every node and rebuild the mirrors from a full read instead.
        """
        import taichi as ti

        from tifem.Sim_managers.strategies._erosion_kernels import (
            copy_scalar_kernel,
            copy_vector_kernel,
            keep_untouched_mass_kernel,
            restate_frozen_reaction_kernel,
        )
        from tifem.Sim_managers.strategies._erosion_kernels import (
            erosion_energy_kernel as energy_kernel,
        )
        from tifem.Sim_managers.strategies._erosion_kernels import (
            erosion_restate_kernel as restate_kernel,
        )

        sim = self.sim
        if self._wall_trial is not None:
            wall = self._wall_trial.wall
            if not wall.active and np.any(orphans[wall.nodes]):
                raise RuntimeError("Erosion removes a HEX8 contact seed before wall activation")
        # Mechanical lump without the removed elements; nodes no new element touches keep
        # their old mass exactly.
        copy_scalar_kernel(sim.Mass, self._mass_old)
        if self.grouped:
            self.strategy._mech_op.rebuild_lumped_mass()
        else:
            self.mech.lumped_mass_matrix()
        self._complete_lump(sim.Mass)
        strategy = self.strategy
        mass_dev = getattr(strategy, "_mass_dev", None)
        separate = (
            mass_dev is not None
            and mass_dev is not sim.Mass
            and not strategy._mass_per_dof
            and self._nodal_kind(mass_dev, vector=False)
        )
        # Untouched nodes keep their device values, so those values must be current: a mirror
        # this driver did not write, or a stale corrector mass or frozen mask, restates every
        # node instead.
        full = (
            full
            or strategy._lumped_mass is not self._mirror_src
            or (separate and strategy._mass_dev_stale)
            or (strategy._frozen_dev_stale and strategy._frozen_dofs is not None)
        )
        self._mark_touched()
        # Reordered atomic adds move a node's mass by a few ulps (about its element count times
        # the machine epsilon); a removed element's share is a sizeable fraction of it.
        rtol = 1e-5 if sim.Mass.dtype == ti.f32 else 1e-10
        if not full:
            counts = keep_untouched_mass_kernel(
                sim.Mass, self._mass_old, self._touched, self._orphan_dev, rtol, False
            )
            if int(counts[1]) != 0:
                if self.grouped:
                    raise ValueError("Erosion mass changed on nodes of no new eroded element")
                full = True
        full = self._agree_full(full)
        if full:
            self._touched.fill(1)
        counts = keep_untouched_mass_kernel(
            sim.Mass, self._mass_old, self._touched, self._orphan_dev, rtol, True
        )
        if self.grouped and int(counts[0]) != 0:
            raise ValueError("Erosion mass does not match the surviving mechanical support")
        # M a_n+1 = -F_n+1 must hold with the new mass for the next corrector (the eroded
        # elements' last force acts for that half step): a_n+1 is restated, zero on orphans,
        # and the kinetic energy the mass change removes is booked.
        self._sync_masses()
        h = dt * dt / 8.0
        sums = energy_kernel(
            sim.Mass,
            self._m_kin_dev,
            sim.Velocity,
            sim.Acceleration,
            *self._booked_masks(),
            h,
        )
        work, d_ama, n_bad = float(sums[0]), float(sums[1]), float(sums[2])
        if self.grouped and not (n_bad == 0.0 and np.isfinite((work, d_ama)).all()):
            raise ValueError("Erosion produced a nonfinite acceleration or kinetic work")
        self.E_kin_eroded += work
        # C's last term is h a M a at the mass it was taken with: restate it at the new mass.
        self.C += h * d_ama
        restate_kernel(
            sim.Mass,
            self._m_kin_dev,
            sim.Acceleration,
            self._orphan_dev,
            self._touched,
            self._m_corr_dev,
            strategy._frozen_dev,
            mass_dev if separate else self._m_corr_dev,
            separate,
        )
        newly_frozen = int(np.count_nonzero(orphans & ~self.orphans))
        self.orphans = orphans
        self._install_mass_mirrors(
            orphans, mass_dev_current=separate or mass_dev is sim.Mass, full=full
        )
        if any_orphan:
            self._freeze(self._orphan_dev)
            # The archives used the old mass: restate them at the frozen nodes (a = 0).
            restate_frozen_reaction_kernel(self._prev["R"], self._prev["F"], self._orphan_dev)
        copy_vector_kernel(sim.Acceleration, self._prev["a"])
        return newly_frozen

    def _install_mass_mirrors(
        self, orphans: np.ndarray, *, mass_dev_current: bool, full: bool
    ) -> None:
        """Bring ``m_kin`` and the strategy's mass and frozen-dof mirrors up to the device.

        The device holds the new masses (``_m_kin_dev``, ``_m_corr_dev``, ``sim.Mass``) and the
        frozen dofs already. Only the touched nodes changed, so the mirrors are copies patched
        from the compacted list of those nodes and their new corrector mass; a list past its
        buffer, or ``full`` (every node restated), takes the full read of the corrector mass.
        The mirrors are replaced, never changed in place (rollback and ``_sync_masses`` compare
        them by identity), and the ledger's device copies are marked current.
        """
        from tifem.Sim_managers.strategies._erosion_kernels import compact_touched_kernel

        strategy = self.strategy
        lumped = strategy._lumped_mass
        n = None
        if not full:
            n = int(
                compact_touched_kernel(
                    self._touched,
                    self._m_corr_dev,
                    self._slot,
                    self._changed_ids,
                    self._changed_mass,
                )
            )
        if n is not None and n <= self._node_capacity:
            ids = self._changed_ids.to_numpy()[:n]
            m_solve = self._changed_mass.to_numpy()[:n]
            dead = orphans[ids]
            m_kin = self.m_kin.copy()
            m_kin[ids] = np.where(dead, 0.0, m_solve)
            lumped = np.array(lumped, dtype=np.float64).reshape(self.nnodes, self.dim)
            lumped[ids] = m_solve[:, None]
            frozen = strategy._frozen_dofs
            if frozen is None:
                frozen = np.zeros((self.nnodes, self.dim), dtype=bool)
            else:
                frozen = np.array(frozen, dtype=bool).reshape(self.nnodes, self.dim)
            frozen[ids] = dead[:, None]
            lumped, frozen = lumped.reshape(-1), frozen.reshape(-1)
        else:
            m_solve = np.asarray(self._m_corr_dev.to_numpy(), dtype=np.float64)
            m_kin = np.where(orphans, 0.0, m_solve)
            lumped = np.repeat(m_solve, self.dim)
            frozen = np.repeat(orphans, self.dim)
        strategy._install_erosion_mirrors(lumped, frozen, mass_dev_current=mass_dev_current)
        self.m_kin = m_kin
        self._m_kin_src = m_kin
        self._m_corr_src = lumped
        self._mirror_src = lumped

    def _node_mask_on_device(self, dev: Any, mask: np.ndarray) -> bool:
        """Write the host node mask ``mask`` into the device mask ``dev``; return whether any is set."""
        if np.any(mask):
            dev.from_numpy(np.ascontiguousarray(mask, dtype=np.int8))
            return True
        dev.fill(0)
        return False

    def _nodal_fields(self, names: tuple[str, ...], vector: bool) -> tuple[list[Any], list[Any]]:
        """The distinct existing ``sim`` fields of ``names``: (device-kernel ready, other).

        Kernel ready means a Taichi field of shape (nnodes,), a 3-vector when ``vector``, else a
        scalar; any other layout takes the numpy path. In-place archives alias their current
        field and are visited once.
        """
        ready, other, seen = [], [], set()
        for name in names:
            field = getattr(self.sim, name, None)
            if field is None or not hasattr(field, "to_numpy") or id(field) in seen:
                continue
            seen.add(id(field))
            (ready if self._nodal_kind(field, vector) else other).append(field)
        return ready, other

    def _nodal_kind(self, field: Any, vector: bool) -> bool:
        """True for a Taichi field of shape (nnodes,): a 3-vector when ``vector``, else a scalar."""
        n = getattr(field, "n", None)
        kind = (n == 3 and getattr(field, "m", 1) == 1) if vector else n is None
        return kind and tuple(getattr(field, "shape", ())) == (self.nnodes,)

    def _host_mask(self, mask_dev: Any) -> np.ndarray:
        return np.asarray(mask_dev.to_numpy() != 0)

    def _referenced(self) -> np.ndarray:
        """(nnodes,) bool, read-only: nodes that some element references (the mesh never changes)."""
        if self._referenced_mask is None:
            used = np.zeros(self.nnodes, dtype=bool)
            used[self.conn.reshape(-1)] = True
            used.flags.writeable = False
            self._referenced_mask = used
        return self._referenced_mask

    def _extend_contacts(self) -> None:
        """Refresh HEX20 exposed faces, or retain the HEX8 live-node wall extension.

        HEX20 synchronization follows mechanical mass rebuilding. The HEX8 extension uses
        per-node displacements ``w_i = plane - X_i`` and preserves its existing release test.
        Without an active contact nothing is read from the device.
        """
        contacts = [contact for contact in self.strategy._get_contacts() if contact.active]
        if not contacts:
            return
        live = ~self.orphans & self._referenced()
        X = u = None
        if self.grouped or self._contact_surface is None:
            X = np.asarray(self.sim.position.to_numpy(), dtype=np.float64).reshape(-1, 3)
            u = self._disp()
        for contact in contacts:
            if self.grouped:
                self.contact_nodes_added += contact.refresh_hex8_live_nodes(live, X, u)
                continue
            if self._contact_surface is not None:
                old_nodes = contact.nodes.copy()
                contact.refresh_after_erosion(
                    connectivity=self.conn,
                    erosion_state=self.mech.erosion_state(),
                    sim=self.sim,
                    pressure_only=self.pressure_only,
                    surface=self._contact_surface,
                )
                self.contact_nodes_added += int(np.setdiff1d(contact.nodes, old_nodes).size)
                continue
            comp = contact.comp
            plane = float(np.median(X[contact.nodes, comp] + contact.wall))
            held = np.zeros(self.nnodes, dtype=bool)
            held[contact.nodes] = True
            new = np.flatnonzero(live & ~held)
            if new.size == 0:
                continue
            w_new = plane - X[new, comp]
            contact.nodes = np.concatenate([contact.nodes, new])
            contact.wall = np.concatenate([contact.wall, w_new])
            gap = contact.normal_sign * (u[new, comp] - w_new)
            contact.touching = np.concatenate([contact.touching, gap <= 0.0])
            self.contact_nodes_added += int(new.size)

    def _freeze(self, mask_dev: Any) -> None:
        """``v = a = 0`` on the orphans in ``mask_dev`` (``Velocity``, ``Velocity0``, ``Acceleration``)."""
        from tifem.Sim_managers.strategies._erosion_kernels import zero_on_mask_kernel

        ready, other = self._nodal_fields(("Velocity", "Velocity0", "Acceleration"), vector=True)
        if ready:
            zero_on_mask_kernel(tuple(ready), mask_dev)
        if other:
            orphans = self._host_mask(mask_dev)
            for field in other:
                data = field.to_numpy()
                data.reshape(self.nnodes, -1)[orphans] = 0.0
                field.from_numpy(data)

    def _rebuild_damage_lumps(self, mask_dev: Any, any_orphan: bool) -> None:
        """Forward-Euler damage lumps without the eroded elements (placeholder 1 on orphans).

        ``mask_dev`` holds the phase-field orphans. The grouped route also checks each rebuilt
        lump against the surviving phase support (finite, positive on live nodes, zero on
        orphans) by a device count.
        """
        from tifem.Sim_managers.strategies._erosion_kernels import (
            fill_on_mask_kernel,
            phase_mass_violations_kernel,
        )

        rebuild = getattr(self.strategy, "_rebuild_damage_mass", None)
        if not callable(rebuild):
            return
        for mass_field in rebuild():
            self._complete_lump(mass_field)
            if self._nodal_kind(mass_field, vector=False):
                if self.grouped and phase_mass_violations_kernel(mass_field, mask_dev) != 0:
                    raise ValueError(_PHASE_MASS_MISMATCH)
                if any_orphan:
                    fill_on_mask_kernel((mass_field,), mask_dev, 1.0)
                continue
            orphans = self._host_mask(mask_dev)
            data = mass_field.to_numpy()
            if self.grouped and not (
                np.isfinite(data).all()
                and np.all(data[~orphans] > 0.0)
                and np.all(data[orphans] == 0.0)
            ):
                raise ValueError(_PHASE_MASS_MISMATCH)
            data[orphans] = 1.0
            mass_field.from_numpy(data)

    def _pin_phase_fields(self, mask_dev: Any, any_orphan: bool) -> None:
        """``phi = 1`` on the phase-field orphans in ``mask_dev``, in every distinct phase field."""
        from tifem.Sim_managers.strategies._erosion_kernels import fill_on_mask_kernel

        if not any_orphan:
            return
        ready, other = self._nodal_fields(("Phi", "Phi0", "Phi_shear", "Phi0_shear"), vector=False)
        if ready:
            fill_on_mask_kernel(tuple(ready), mask_dev, 1.0)
        if other:
            orphans = self._host_mask(mask_dev)
            for field in other:
                data = field.to_numpy()
                data[orphans] = 1.0
                field.from_numpy(data)

    # ------------------------------------------------------------------ ledger
    def energies(self) -> dict[str, float]:
        """Current ledger: kinetic, live/eroded internal, booked kinetic, works and the balance."""
        return self._ledger()[0]

    def _ledger(self) -> tuple[dict[str, float], int]:
        """``energies()`` and the number of eroded elements, from one device reduction."""
        ke, e_live, e_ero, n_eroded, works = self._ledger_sums()
        w_f, w_r, c = works["W_F"], works["W_R"], works["C"]
        balance = (
            ke
            + works["E_kin_eroded"]
            + works["E_wall"]
            + works["E_bc_kin"]
            + w_f
            - w_r
            - c
            - self.KE0
        )
        self.scale = max(self.scale, ke, abs(w_r), abs(e_live + e_ero - w_f))
        energies = {
            "KE": ke,
            "E_int_live": e_live,
            "E_int_eroded": e_ero,
            "E_kin_eroded": works["E_kin_eroded"],
            "E_wall": works["E_wall"],
            "E_bc_kin": works["E_bc_kin"],
            "E_kin_other": works["E_kin_other"],
            "W_F": w_f,
            "W_R": w_r,
            "W_loads": e_live + e_ero - w_f,
            "C": c,
            "balance": balance,
            "balance_rel": balance / self.scale if self.scale > 0.0 else 0.0,
        }
        return energies, n_eroded

    def _write_row(self, step: int, time: float, n_new: int, *, defer_output=False) -> None:
        energies, n_eroded = self._ledger()
        row: dict[str, float] = {
            "step": step,
            "time": time,
            "n_eroded": n_eroded,
            "n_new": n_new,
            "n_frozen_nodes": self._frozen_count(),
        }
        if self.pressure_only:
            row["n_deleted"] = self._deleted_count()
        row.update(energies)
        if self.grouped and not np.isfinite(tuple(row.values())).all():
            raise ValueError("Erosion produced a nonfinite accepted ledger row")
        self.rows.append(row)
        if not defer_output:
            self.publish_rows(len(self.rows) - 1)

    def publish_rows(self, start: int) -> None:
        """Append accepted ledger rows to the CSV log.

        The grouped route calls this only after the step is accepted, so a rejected trial
        leaves no row. A restarted run appends to its own segment and keeps the earlier log.
        """
        if self._log_path is None or start == len(self.rows):
            return
        if self._log_writer is None:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            mode = "a" if self._continuation_log else "w"
            self._log_handle = self._log_path.open(mode, newline="", encoding="utf-8")
            self._log_writer = csv.DictWriter(self._log_handle, fieldnames=self._columns)
            if self._log_handle.tell() == 0:
                self._log_writer.writeheader()
        self._log_writer.writerows(self.rows[start:])
        self._log_handle.flush()

    def close(self) -> None:
        if self._log_handle is not None:
            self._log_handle.close()
            self._log_handle = None
            self._log_writer = None


def _previous_property(attr: str, key: str) -> property:
    """Host view of one previous-step device copy (reads and writes transfer the array)."""

    def get(self) -> np.ndarray:
        return np.asarray(self._prev[key].to_numpy(), dtype=np.float64).reshape(-1, 3)

    def put(self, value: np.ndarray) -> None:
        array = np.ascontiguousarray(np.asarray(value, dtype=np.float64).reshape(-1, 3))
        self._prev[key].from_numpy(array)

    return property(get, put, doc=f"Previous-step copy ``{key}`` of the ledger, (nnodes, 3).")


for _attr, _key in _PREVIOUS.items():
    setattr(ErosionDriver, _attr, _previous_property(_attr, _key))
