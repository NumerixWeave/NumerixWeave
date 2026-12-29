"""External loads on a body that loses a loaded element to erosion.

A follower pressure ends with the element that owns its face; a force on a node stays on the node.

* Pressure: a free 2 x 1 x 3 HEX8 plate pushed on its two top faces, in every volumetric mode.
  One top element erodes. Under ``delete`` its face drops out of the next force evaluation; under
  ``compression_only`` the pressure-only element keeps the load until it is deleted. The other
  face keeps its load and the faces the deletion opens carry none.
* Nodal force: a column, HEX8 and HEX20, with a force on every node of its top element.

A NumPy integral of the load over the current faces is the reference at every step. The residual
of the step sums to minus the load, since the internal forces of an element sum to zero, and the
trapezoidal work of the reference is the ``W_loads`` of the energy ledger, which closes.
"""

from __future__ import annotations

import numpy as np
import pytest
from _helpers.erosion_bar import (
    H,
    config,
    damage_element_nodes,
    hex20_column,
    manager,
    run_steps,
)
from _helpers.tiny_hex8_mesh import hex8_box

PRESSURE = 1.0e8  # [Pa]
FORCE = 2.0  # [N] per node
KEPT, LOST = 4, 5  # the two top elements of the plate
CLOSED = 1.0e-10  # of the largest energy


def _erosion(mode: str) -> dict:
    return {
        "enabled": True,
        "field": "spall",
        "phi_threshold": 0.99,
        "log_interval": 5,
        "mode": mode,
    }


def _pressure_forces(x: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """``-p int N_a n da`` over ``faces`` at the positions ``x``, with 2 x 2 Gauss points."""
    out = np.zeros_like(x)
    corner = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=float)
    for face in faces:
        for xi, eta in corner / np.sqrt(3.0):
            shape = 0.25 * (1 + corner[:, 0] * xi) * (1 + corner[:, 1] * eta)
            d_xi = 0.25 * corner[:, 0] * (1 + corner[:, 1] * eta)
            d_eta = 0.25 * corner[:, 1] * (1 + corner[:, 0] * xi)
            normal = np.cross(d_xi @ x[face], d_eta @ x[face])
            out[face] -= PRESSURE * np.outer(shape, normal)
    return out


class _Run:
    """Steps the strategy and checks each step's residual and work against the reference load."""

    def __init__(self, strategy, reference):
        self.strategy, self.reference = strategy, reference
        self.sim, self.driver = strategy._get_sim(), strategy._erosion
        self.start = self.sim.position.to_numpy()
        self.x = self.start + self.sim.Displacement.to_numpy()
        self.load = reference(self.x, None)
        self.work, self.steps = 0.0, 0

    def advance(self, steps: int, active) -> None:
        """``steps`` steps whose force evaluations carry the load of ``active``."""
        for _ in range(steps):
            run_steps(self.strategy, self.steps, 1)
            self.steps += 1
            x = self.start + self.sim.Displacement.to_numpy()
            load = self.reference(x, active)
            residual = self.sim.Force.to_numpy()
            np.testing.assert_allclose(
                residual.sum(axis=0),
                -load.sum(axis=0),
                rtol=0.0,
                atol=1.0e-9 * np.abs(load).sum(),
                err_msg=f"step {self.steps}",
            )
            self.work += 0.5 * float(((self.load + load) * (x - self.x)).sum())
            self.x, self.load = x, load

    def check_ledger(self) -> None:
        energies = self.driver.energies()
        scale = self.driver.scale
        print("step", self.steps, "work of the loads", self.work, energies)
        assert self.work > 0.0
        assert abs(energies["W_loads"] - self.work) < CLOSED * scale
        assert abs(energies["W_R"]) < CLOSED * scale  # a free body has no reactions
        assert abs(energies["balance"]) < CLOSED * scale
        assert max(abs(row["balance_rel"]) for row in self.driver.rows) < CLOSED


def _plate(volumetric: str, mode: str, tmp_path):
    raw = config(volumetric, "unused.inp", _erosion(mode))
    raw["boundary_conditions"]["loads"] = [{"type": "pressure", "region": "top", "value": PRESSURE}]
    mesh = hex8_box((2, 1, 3), (2 * H, H, 3 * H), {"top": "z+"})
    # Held by the caller: the strategy does not keep its manager alive.
    mgr = manager(raw, mesh, tmp_path)
    mgr.strategy.initialize()
    return mgr, mgr.strategy


def _assembled(load, sim, like) -> np.ndarray:
    like.fill(0.0)
    load.assemble_fext(sim, like, add=True)
    return like.to_numpy()


def _delete_at_next_check(mech, element: int) -> None:
    """Delete a pressure-only element in the next erosion check, as the inversion guard does."""
    check = mech.erosion_check

    def scripted():
        mech.erosion_check = check
        found = check()
        latch, reasons = mech.eroded.to_numpy(), mech.erosion_new_reasons()
        assert latch[element] == 1
        latch[element], reasons[element] = 2, 3
        mech.eroded.from_numpy(latch)
        mech._ero_new.from_numpy(reasons)
        return found + 1

    mech.erosion_check = scripted


@pytest.mark.parametrize("mode", ["delete", "compression_only"])
@pytest.mark.parametrize("volumetric", ["standard", "fbar", "hourglass"])
def test_pressure_ends_with_the_element_of_its_face(volumetric, mode, tmp_path):
    import taichi as ti

    _mgr, strategy = _plate(volumetric, mode, tmp_path)
    sim, mech = strategy._get_sim(), strategy._mech_op.integrator
    (load,) = strategy.components.bc_context.explicit_loads
    faces = load._faces.to_numpy()
    conn = sim.ICON.to_numpy()
    owner = [int(np.flatnonzero(np.isin(conn, face).sum(axis=1) == 4)[0]) for face in faces]
    assert sorted(owner) == [KEPT, LOST]
    both, one = faces, faces[[owner.index(KEPT)]]
    run = _Run(strategy, lambda x, active: _pressure_forces(x, both if active is None else active))
    out = ti.Vector.field(3, ti.f64, shape=sim.Force.shape)

    run.advance(10, both)
    damage_element_nodes(sim, [LOST])
    run.advance(1, both)  # the element erodes at the end of this step
    assert mech.erosion_state().tolist() == [0, 0, 0, 0, 0, 1]
    if mode == "compression_only":
        assert not run.driver.orphans.any()
        run.advance(10, both)
        np.testing.assert_allclose(
            _assembled(load, sim, out), run.load, rtol=1e-12, atol=1e-12 * PRESSURE * H * H
        )
        run.check_ledger()
        _delete_at_next_check(mech, LOST)
        run.advance(1, both)
        assert mech.erosion_state()[LOST] == 2

    # The load of the next evaluation: half the force, none on the opened faces or the freed nodes.
    now = _assembled(load, sim, out)
    np.testing.assert_allclose(
        now, _pressure_forces(run.x, one), rtol=1e-12, atol=1e-12 * PRESSURE * H * H
    )
    before, after = np.abs(run.load[:, 2]).sum(), np.abs(now[:, 2]).sum()
    print("load before", before, "after", after)
    assert 0.4 < after / before < 0.6
    freed = np.setdiff1d(conn[LOST], conn[:LOST])
    assert freed.size == 2
    assert np.flatnonzero(run.driver.orphans).tolist() == freed.tolist()
    at_deletion = run.x[freed]

    run.advance(20, one)
    np.testing.assert_array_equal(run.x[freed], at_deletion)
    np.testing.assert_array_equal(sim.Velocity.to_numpy()[freed], 0.0)
    run.check_ledger()


@pytest.mark.parametrize("element", ["hex8", "hex20"])
def test_a_nodal_force_stays_on_its_node_when_the_element_goes(element, tmp_path):
    """The nodes shared with the next element go on under the force; on a freed node it works no
    more, since the node is frozen."""
    raw = config("standard" if element == "hex8" else "hex20", "unused.inp", _erosion("delete"))
    raw["boundary_conditions"]["loads"] = [
        {"type": "traction", "region": "loaded", "value": [0.0, 0.0, -FORCE]}
    ]
    if element == "hex8":
        mesh = hex8_box((1, 1, 3), (H, H, 3 * H), {})
        loaded = np.flatnonzero(mesh.XYZnp[:, 2] > 1.99 * H)
        mesh.point_sets["loaded"] = loaded.astype(np.int32)
    else:
        import meshio

        path = hex20_column(tmp_path / "column.inp", 3)
        column = meshio.read(path)
        loaded = np.flatnonzero(column.points[:, 2] > 1.99 * H)
        column.point_sets["loaded"] = loaded
        meshio.write(path, column, file_format="abaqus")
        mesh, raw["mesh"]["file"] = None, path
    mgr = manager(raw, mesh, tmp_path)
    strategy = mgr.strategy
    strategy.initialize()
    sim = strategy._get_sim()
    force = np.zeros((sim.Force.shape[0], 3))
    force[loaded, 2] = -FORCE
    run = _Run(strategy, lambda x, active: force)

    run.advance(10, None)
    damage_element_nodes(sim, [2])
    run.advance(1, None)
    assert strategy._mech_op.integrator.erosion_state().tolist() == [0, 0, 1]
    conn = sim.ICON.to_numpy()
    freed = np.setdiff1d(conn[2], conn[:2])
    shared = np.intersect1d(conn[2], conn[1])
    assert np.flatnonzero(run.driver.orphans).tolist() == freed.tolist()
    at_deletion = run.x.copy()
    run.advance(20, None)
    np.testing.assert_array_equal(run.x[freed], at_deletion[freed])
    assert np.all(run.x[shared, 2] < at_deletion[shared, 2])
    run.check_ledger()
