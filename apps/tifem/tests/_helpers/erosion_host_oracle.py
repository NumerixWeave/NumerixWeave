"""Host reference of ``ErosionDriver._apply_new_erosion``: every array goes through numpy.

This is the erosion event as it ran before its masks, fills and orphan detection moved to the
device: masks and reasons read back in full, orphans from ``orphan_nodes`` over the whole
connectivity, and every freeze, previous-copy restatement, damage-lump fill and phase pin as a
read-modify-write of the full field. Tests bind it in place of the driver's method
(``install``) and compare the two runs bitwise.

It uses only the driver attributes whose meaning the device form keeps (``m_kin``, ``orphans``,
``_deleted``, the ``_R_prev`` / ``_F_prev`` / ``_a_prev`` properties, the strategy's mass
mirrors), so it stays a valid oracle for the device form.
"""

from __future__ import annotations

import types

import numpy as np

from tifem.FE_integrators._erosion import orphan_nodes


def install(driver) -> None:
    """Make ``driver`` run its erosion events through this host reference."""
    driver._apply_new_erosion = types.MethodType(apply_new_erosion, driver)


def apply_new_erosion(self, time: float, n_new: int, dt: float) -> None:
    eroded = self.mech.erosion_mask()
    self.mech.erosion_zero_state()

    newly_frozen = np.zeros(self.nnodes, dtype=bool)
    mass_changed = not self.pressure_only
    if self.pressure_only:
        deleted = self.mech.erosion_deleted_mask()
        mass_changed = bool(np.any(deleted & ~self._deleted))
        if mass_changed:
            newly_frozen = _remove_mass(self, deleted, dt)
        self._deleted = deleted
        pf_orphans = orphan_nodes(self.conn, eroded, self.nnodes)
    else:
        newly_frozen = _remove_mass(self, eroded, dt)
        pf_orphans = self.orphans

    _rebuild_damage_lumps(self, pf_orphans)
    _pin_phase_fields(self, pf_orphans)
    if mass_changed:
        for contact in self.strategy._get_contacts():
            contact.invalidate_mass()
    if not self.grouped or (mass_changed and self._wall_trial is not None):
        _extend_contacts(self, ~self.orphans & _referenced(self))

    n_total = int(np.count_nonzero(eroded))
    reasons = self.mech.erosion_new_reasons()
    self.events.append(
        {
            "time": float(time),
            "n_new": int(n_new),
            "n_distortion": int(np.count_nonzero(reasons == 2)),
            "n_inverted": int(np.count_nonzero(reasons == 3)),
            "n_collapsed": int(np.count_nonzero(reasons == 4)),
            "n_eroded": n_total,
            "n_frozen_new": int(np.count_nonzero(newly_frozen)),
        }
    )
    if not self.grouped:
        self.publish_events(len(self.events) - 1)


def _vel(self):
    return np.asarray(self.sim.Velocity.to_numpy(), dtype=np.float64).reshape(-1, 3)


def _acc(self):
    return np.asarray(self.sim.Acceleration.to_numpy(), dtype=np.float64).reshape(-1, 3)


def _remove_mass(self, gone, dt):
    sim = self.sim
    orphans = orphan_nodes(self.conn, gone, self.nnodes)
    if self._wall_trial is not None:
        wall = self._wall_trial.wall
        if not wall.active and np.any(orphans[wall.nodes]):
            raise RuntimeError("Erosion removes a HEX8 contact seed before wall activation")
    if self.grouped:
        self.strategy._mech_op.rebuild_lumped_mass()
    else:
        self.mech.lumped_mass_matrix()
    assembled = sim.Mass.to_numpy()
    m_new = np.asarray(assembled, dtype=np.float64).reshape(-1)
    if self.grouped and not (
        np.isfinite(m_new).all() and np.all(m_new[~orphans] > 0.0) and np.all(m_new[orphans] == 0.0)
    ):
        raise ValueError("Erosion mass does not match the surviving mechanical support")
    m_new = np.where(orphans, 0.0, m_new)
    v = _vel(self)
    a = _acc(self)
    m_old = self.m_kin
    live = m_new > 0.0
    a_new = np.zeros_like(a)
    a_new[live] = a[live] * (m_old[live] / m_new[live])[:, None]
    h = dt * dt / 8.0
    e_before = np.sum(m_old[:, None] * (0.5 * v * v - h * a * a))
    e_after = np.sum(m_new[:, None] * (0.5 * v * v - h * a_new * a_new))
    if self.grouped and not (np.isfinite(a_new).all() and np.isfinite((e_before, e_after)).all()):
        raise ValueError("Erosion produced a nonfinite acceleration or kinetic work")
    self.E_kin_eroded += float(e_before - e_after)
    self.C += h * float(np.sum(m_new[:, None] * a_new * a_new) - np.sum(m_old[:, None] * a * a))
    acc = sim.Acceleration.to_numpy()
    acc.reshape(self.nnodes, -1)[:] = a_new
    sim.Acceleration.from_numpy(acc)
    self.m_kin = m_new
    newly_frozen = orphans & ~self.orphans
    self.orphans = orphans

    m_solve = np.where(orphans, 1.0, m_new)
    sim.Mass.from_numpy(m_solve.astype(assembled.dtype))
    if self.grouped:
        _install_grouped_erosion_mass(self.strategy, m_solve, orphans)
    else:
        self.strategy._lumped_mass = np.repeat(m_solve, self.dim)
        self.strategy._frozen_dofs = np.repeat(orphans, self.dim)
    _freeze(self, orphans)
    reaction = self._R_prev
    reaction[orphans] = self._F_prev[orphans]
    self._R_prev = reaction
    self._a_prev = _acc(self)
    return newly_frozen


def _install_grouped_erosion_mass(strategy, mass, orphans):
    """Publish the accepted mass and remove boundary pairs on frozen nodes (host form)."""
    from tifem.Sim_managers.strategies._explicit_kernels import clear_frozen_constraints

    dim = strategy._sim.Force.n
    strategy._lumped_mass = np.repeat(mass, dim)
    strategy._frozen_dofs = np.repeat(orphans, dim)
    strategy._frozen_dev.from_numpy(strategy._frozen_dofs.reshape(-1, dim).astype(np.int8))
    strategy._mass_dev_stale = False
    strategy._frozen_dev_stale = False
    for name in ("displacement", "velocity"):
        constraints = strategy._get_constraints(name)
        if constraints is not None:
            clear_frozen_constraints(constraints.mask, strategy._frozen_dev)


def _referenced(self):
    used = np.zeros(self.nnodes, dtype=bool)
    used[self.conn.reshape(-1)] = True
    return used


def _extend_contacts(self, live):
    X = np.asarray(self.sim.position.to_numpy(), dtype=np.float64).reshape(-1, 3)
    u = np.asarray(self.sim.Displacement.to_numpy(), dtype=np.float64).reshape(-1, 3)
    for contact in self.strategy._get_contacts():
        if not contact.active:
            continue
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


def _freeze(self, orphans):
    if not np.any(orphans):
        return
    seen = set()
    for name in ("Velocity", "Velocity0", "Acceleration"):
        field = getattr(self.sim, name, None)
        if field is None or id(field) in seen:
            continue
        seen.add(id(field))
        data = field.to_numpy()
        data.reshape(self.nnodes, -1)[orphans] = 0.0
        field.from_numpy(data)


def _rebuild_damage_lumps(self, orphans):
    rebuild = getattr(self.strategy, "_rebuild_damage_mass", None)
    if not callable(rebuild):
        return
    for mass_field in rebuild():
        data = mass_field.to_numpy()
        if self.grouped and not (
            np.isfinite(data).all()
            and np.all(data[~orphans] > 0.0)
            and np.all(data[orphans] == 0.0)
        ):
            raise ValueError("Erosion phase mass does not match the surviving phase support")
        data[orphans] = 1.0
        mass_field.from_numpy(data)


def _pin_phase_fields(self, orphans):
    if not np.any(orphans):
        return
    seen = set()
    for name in ("Phi", "Phi0", "Phi_shear", "Phi0_shear"):
        field = getattr(self.sim, name, None)
        if field is None or not hasattr(field, "to_numpy") or id(field) in seen:
            continue
        seen.add(id(field))
        data = field.to_numpy()
        data[orphans] = 1.0
        field.from_numpy(data)
