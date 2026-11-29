"""Version-two checkpoint state for grouped HEX8 erosion and its nodal wall.

The device fields and the ledger's previous reaction go into ``fields.npz``; the energy
ledger, the logging counter and the wall state go into ``metadata.json["erosion"]``.
"""

from __future__ import annotations

import math

import numpy as np

from tifem.bc_loads.contact import RigidWallContact
from tifem.FE_integrators._erosion import GroupedErosion, orphan_nodes
from tifem.fe_operators.adapters import OwnedForwardEulerPhaseOperator
from tifem.Sim_managers.factories.bc_factory import _COMP_MAP, _resolve_nodes

_ENERGY = ("E_kin_eroded", "E_wall", "E_bc_kin", "E_kin_other", "W_F", "W_R", "C", "KE0", "scale")
_EROSION = "mechanical.erosion_"
_STATE_KEYS = {"energy", "steps_since_row", "contact_nodes_added", "wall"}
_PREVIOUS_COPIES = ("_u_prev", "_v_prev", "_a_prev", "_F_prev")
# The checkpoint saves the wall's host state without its sim binding, plus the release flag.
_WALL_KEYS = {"released", *RigidWallContact.STATE_FIELDS} - {"_sim"}


def erosion_checkpoint_identity(config, components, operators):
    """Bind the resolved original-node constraints and grouped owners to the archive.

    Return None when the run is not on the grouped erosion route, whose erosion
    state is the only one a checkpoint can hold.
    """
    mechanical = operators.get("mechanical")
    phase = operators.get("phase_field")
    if (
        not isinstance(getattr(mechanical, "erosion", None), GroupedErosion)
        or not isinstance(phase, OwnedForwardEulerPhaseOperator)
        or phase.partial_support
    ):
        return None

    mesh = components.mesh
    nnodes = len(mesh.XYZnp)
    bindings = []
    for bc in config.boundary_conditions.dirichlet:
        nodes = _resolve_nodes(mesh, nnodes, bc.region)
        bindings.append(
            {
                "field": bc.field,
                "region": bc.region,
                "nodes": [] if nodes is None else np.asarray(nodes, dtype=np.int64).tolist(),
                "components": [_COMP_MAP[comp] for comp in (bc.components or ("x", "y", "z"))],
                "wall_seed": bc.after_ramp == "contact",
            }
        )
    initial_velocity = []
    for condition in config.boundary_conditions.initial_velocity:
        nodes = _resolve_nodes(mesh, nnodes, condition.region)
        initial_velocity.append([] if nodes is None else np.asarray(nodes, dtype=np.int64).tolist())
    return {
        "dirichlet": bindings,
        "initial_velocity_nodes": initial_velocity,
        "mode": config.physics.damage.erosion.mode,
    }


PREVIOUS_REACTION = "erosion_previous_reaction"


def _finite_number(value):
    return type(value) in (float, int) and math.isfinite(value)


def _counter(value, limit):
    return type(value) is int and 0 <= value <= limit


class _PreviousReaction:
    """Checkpoint access to the ledger's previous reaction, a device copy of the driver.

    It is archived with the device fields, so the generic shape, dtype and finite checks
    cover it and the load uploads it with them.
    """

    def __init__(self, driver):
        self.driver = driver

    def to_numpy(self):
        return self.driver._R_prev

    def from_numpy(self, array):
        self.driver._R_prev = np.array(array, dtype=np.float64)


class GroupedErosionCheckpoint:
    """Validate a grouped erosion archive and apply it to a restarted driver."""

    def __init__(self, driver, identity):
        self.driver = driver
        self.previous_reaction = _PreviousReaction(driver)
        self.bindings = identity["dirichlet"]
        self.reference = np.asarray(driver.strategy.components.mesh.XYZnp, dtype=np.float64)
        self.seed = next((row for row in self.bindings if row["wall_seed"]), None)
        trial = driver._wall_trial
        if (self.seed is None) != (trial is None) or (
            trial is not None
            and (
                not np.array_equal(trial.updater.nodes, self.seed["nodes"])
                or trial.updater.comps != self.seed["components"]
            )
        ):
            raise ValueError("Resolved erosion checkpoint wall seed disagrees with the operator")

    def snapshot(self):
        """Return the host state a restart needs, for the checkpoint metadata.

        The diagnostic row and event history is not saved: a restarted run logs only the
        rows and events after the checkpoint.
        """
        driver = self.driver
        wall_trial = driver._wall_trial
        wall = None
        if wall_trial is not None:
            wall = {"released": wall_trial.updater.released}
            for name, value in wall_trial.wall.get_state().items():
                if name != "_sim":
                    wall[name] = value.tolist() if isinstance(value, np.ndarray) else value
        return {
            "energy": {name: getattr(driver, name) for name in _ENERGY},
            "steps_since_row": driver._steps_since_row,
            "contact_nodes_added": driver.contact_nodes_added,
            "wall": wall,
        }

    def prepare(self, metadata, arrays, aliases):
        """Validate the archive and return the host state to restore, without mutating anything.

        The caller has already checked every array's shape, dtype and finiteness.
        """
        state = metadata.get("erosion")
        if not isinstance(state, dict) or state.keys() != _STATE_KEYS:
            raise ValueError("Checkpoint lacks required grouped erosion state")
        driver = self.driver
        step, time, dt = metadata["step"], metadata["time"], metadata["dt"]

        def field(name):
            return arrays[aliases.get(name, name)]

        if field("PF_Reaction_Max").item() < 0.0:
            raise ValueError("Invalid grouped erosion checkpoint reaction maximum")
        latch = field(_EROSION + "latch")
        reason = field(_EROSION + "reason")
        if (
            np.any(~np.isin(latch, (0, 1, 2) if driver.pressure_only else (0, 1)))
            or np.any(~np.isin(reason, (0, 1, 2, 3)))
            or np.any((reason != 0) & (latch == 0))
            or np.any((reason == 3) & (latch != 2))
            or np.any(np.isin(reason, (1, 2)) & (latch != 1))
            or field(_EROSION + "count").item() != np.count_nonzero(reason)
        ):
            raise ValueError("Invalid grouped erosion checkpoint latch or reason")
        gone = latch == (2 if driver.pressure_only else 1)
        orphans = orphan_nodes(driver.conn, gone, driver.nnodes)
        phase_orphans = orphan_nodes(driver.conn, latch != 0, driver.nnodes)
        frozen = np.repeat(orphans[:, None], driver.dim, axis=1)
        mass, phase_mass = field("Mass"), field("Mass_phi")
        if (
            not np.array_equal(frozen, field("erosion_frozen"))
            or np.any(mass[~orphans] <= 0.0)
            or np.any(phase_mass[~phase_orphans] <= 0.0)
        ):
            raise ValueError(
                "Grouped erosion checkpoint mass or frozen nodes disagree with support"
            )
        added = state["contact_nodes_added"]
        if not _counter(added, driver.nnodes):
            raise ValueError("Invalid grouped erosion checkpoint contact count")
        wall = self._prepare_wall(state["wall"], driver._referenced() & ~orphans, added, time)
        for name in ("displacement", "velocity"):
            if f"{name}_bc_mask" not in arrays:
                continue
            expected = np.zeros_like(frozen)
            for row in self.bindings:
                if row["field"] == name and not (row["wall_seed"] and wall["released"]):
                    expected[np.ix_(row["nodes"], row["components"])] = True
            expected[orphans] = False
            if not np.array_equal(field(f"{name}_bc_mask"), expected):
                raise ValueError(
                    f"Grouped erosion checkpoint {name} mask disagrees with constraints"
                )

        energy = state["energy"]
        if (
            not isinstance(energy, dict)
            or energy.keys() != set(_ENERGY)
            or not all(_finite_number(value) for value in energy.values())
            or not 0.0 <= energy["KE0"] <= energy["scale"]
        ):
            raise ValueError("Invalid grouped erosion checkpoint energy ledger")
        since_row = state["steps_since_row"]
        if not _counter(since_row, driver.cfg.log_interval - 1):
            raise ValueError("Invalid grouped erosion checkpoint diagnostic counters")
        path = driver._log_path
        if path is not None:
            path = path.with_name(f"erosion_log.restart-step-{step + 1:08d}.csv")
        return {
            "driver": {
                **energy,
                "m_kin": np.where(orphans, 0.0, mass),
                "orphans": orphans,
                "_deleted": gone if driver.pressure_only else np.zeros_like(gone),
                "_u_prev": field("Displacement").copy(),
                "_v_prev": field("Velocity").copy(),
                "_a_prev": field("Acceleration").copy(),
                "_F_prev": field("Force").copy(),
                "rows": [],
                "events": [],
                "_events_reported": 0,
                "_steps_since_row": since_row,
                "contact_nodes_added": added,
                "_log_path": path,
                "_continuation_log": True,
            },
            "wall": wall,
            "lumped_mass": np.repeat(mass, driver.dim),
            "frozen": frozen.ravel(),
            "dt": dt,
        }

    def _prepare_wall(self, state, live, added, time):
        """Validate the wall record; retained seed offsets keep the admitted activation
        tolerance. See lesson L20261112-h875."""
        trial = self.driver._wall_trial
        if trial is None:
            if state is not None or added:
                raise ValueError("Unexpected erosion checkpoint contact state")
            return None
        error = "Invalid grouped erosion checkpoint wall state"
        if not isinstance(state, dict) or state.keys() != _WALL_KEYS:
            raise ValueError(error)
        seed = np.asarray(self.seed["nodes"], dtype=np.int64)
        n = len(live)
        released = state["released"]
        active = state["wall"] is not None
        topology, maximum = state["topology_version"], state["max_active_nodes"]
        node_values, flags = state["nodes"], state["touching"]
        if (
            type(released) is not bool
            or type(state["armed"]) is not bool
            or released != state["armed"]
            or released != active
            or released != (time > trial.updater.release_at * (1.0 + 1e-9))
            or not _counter(topology, len(self.driver.conn))
            or not _counter(maximum, n)
            or not isinstance(node_values, list)
            or not all(_counter(node, n - 1) for node in node_values)
            or len(set(node_values)) != len(node_values)
            or not isinstance(flags, list)
            or len(flags) != len(node_values)
            or not all(type(flag) is bool for flag in flags)
        ):
            raise ValueError(error)
        nodes = np.array(node_values, dtype=np.int64)
        touching = np.array(flags, dtype=bool)
        plane, offsets = state["wall_plane"], None
        seed_tolerance = state["seed_tolerance"]
        if topology:
            held = seed[live[seed]]
            extra = np.flatnonzero(live & ~np.isin(np.arange(n), seed))
            expected_nodes = np.concatenate((held, extra))
        else:
            expected_nodes = seed
        if not np.array_equal(nodes, expected_nodes) or np.any(~live[nodes]):
            raise ValueError(error)
        if active:
            offsets = np.asarray(state["wall"], dtype=np.float64)
            if (
                not _finite_number(plane)
                or not _finite_number(seed_tolerance)
                or seed_tolerance < 0.0
                or offsets.shape != nodes.shape
                or not np.isfinite(offsets).all()
                or (topology and (maximum < len(nodes) or added < len(extra)))
                or (not topology and (maximum or added))
            ):
                raise ValueError(error)
            comp = trial.wall.comp
            reference = self.reference[nodes, comp]
            retained_seed = np.isin(nodes, seed)
            seed_reference, seed_offsets = reference[retained_seed], offsets[retained_seed]
            if len(seed_reference):
                relative = (seed_reference - seed_reference[0]) + (seed_offsets - seed_offsets[0])
                scale = np.maximum(
                    np.abs(seed_reference), np.maximum(np.abs(seed_offsets), abs(plane))
                )
                plane_error = np.abs(seed_reference + seed_offsets - plane)
                roundoff = 4.0 * np.finfo(float).eps * scale
                if np.ptp(relative) > seed_tolerance or np.any(
                    plane_error > seed_tolerance + roundoff
                ):
                    raise ValueError(error)
        elif (
            plane is not None
            or seed_tolerance is not None
            or topology
            or maximum
            or added
            or touching.any()
        ):
            raise ValueError(error)
        return {**state, "nodes": nodes, "touching": touching, "wall": offsets}

    def restore(self, prepared):
        """Install prevalidated host mirrors after the device transaction succeeds."""
        driver = self.driver
        strategy = driver.strategy
        values = dict(prepared["driver"])
        # The previous-step copies are device fields behind driver properties: set them through
        # the properties (an upload), not the instance dict.
        previous = {name: values.pop(name) for name in _PREVIOUS_COPIES}
        driver.__dict__.update(values)
        for name, value in previous.items():
            setattr(driver, name, value)
        strategy._lumped_mass_host = prepared["lumped_mass"]
        strategy._frozen_dofs_host = prepared["frozen"]
        strategy._mass_dev_stale = strategy._frozen_dev_stale = False
        strategy._dt = prepared["dt"]
        driver.sim._dt_value = prepared["dt"]
        wall = prepared["wall"]
        if wall is not None:
            trial = driver._wall_trial
            state = dict(wall)
            trial.updater.released = state.pop("released")
            state["_sim"] = driver.sim if state["wall"] is not None else None
            trial.wall.set_state(state)
