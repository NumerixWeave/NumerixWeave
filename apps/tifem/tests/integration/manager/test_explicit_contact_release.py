"""``after_ramp`` on a velocity Dirichlet BC in ``ExplicitDynamicStrategy``.

A 1-D spring chain (unit lumped mass) hits a rigid wall at node 0: the velocity BC brakes it
to rest over a cosine ramp, then ``hold`` keeps it bonded, ``release`` frees it, and
``contact`` replaces it by a unilateral wall (held while pushed, freed when pulled, never
penetrated). ``RigidWallContact`` is also checked on its own, including re-contact.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from pydantic import ValidationError

from tifem.bc_loads import BCContext, RigidWallContact
from tifem.Sim_managers.config.schema import DirichletBC
from tifem.Sim_managers.factories.bc_factory import _build_dirichlet
from tifem.Sim_managers.strategies.explicit_dynamic import ExplicitDynamicStrategy

N_NODES = 21
K_SPRING = 1.0e6  # [N/m], unit mass: sqrt(k/m) = 1e3 node/s, transit 0.02 s
DT = 2.0e-4  # [s], below 2 / omega_max = 1e-3
V0 = -1.0  # [m/s] impact velocity along z
T_RAMP = 2.0e-3  # [s]
Z = 2


class _NpField:
    def __init__(self, values):
        self._v = np.array(values, dtype=np.float64)

    def to_numpy(self):
        return self._v.copy()

    def from_numpy(self, values):
        self._v = np.array(values, dtype=np.float64)

    def fill(self, value):
        self._v.fill(value)


def _vector_field(values):
    import taichi as ti

    field = ti.Vector.field(3, ti.f64, shape=(N_NODES,))
    field.from_numpy(values)
    return field


class _ChainSim:
    """Springs between consecutive nodes along z; ``Force`` = internal force ``K u``."""

    def __init__(self):
        zeros = np.zeros((N_NODES, 3))
        v = zeros.copy()
        v[:, Z] = V0
        self.Displacement = _vector_field(zeros)
        self.Displacement0 = _vector_field(zeros)
        self.Velocity = _vector_field(v)
        self.Velocity0 = _vector_field(v)
        self.Acceleration = _vector_field(zeros)
        self.Force = _vector_field(zeros)

    def Update(self):
        pass

    def Force_update(self):
        u = self.Displacement.to_numpy()[:, Z]
        tension = K_SPRING * np.diff(u)
        f = np.zeros((N_NODES, 3))
        f[:-1, Z] -= tension
        f[1:, Z] += tension
        self.Force.from_numpy(f)

    def Swap(self):
        self.Displacement0.from_numpy(self.Displacement.to_numpy())
        self.Velocity0.from_numpy(self.Velocity.to_numpy())


class _Mesh:
    def get_nodes_by_region(self, name):
        return {"wall_face": np.array([0], dtype=np.int32)}.get(name)


def _velocity_bc(after_ramp=None, **overrides):
    kwargs = {
        "field": "velocity",
        "region": "wall_face",
        "components": ["z"],
        "value": {"type": "cosine_ramp", "start": V0, "end": 0.0, "t_start": 0.0, "t_end": T_RAMP},
    }
    kwargs.update(overrides)
    if after_ramp is not None:
        kwargs["after_ramp"] = after_ramp
    return DirichletBC(**kwargs)


def _make_strategy(dbc: DirichletBC) -> tuple[ExplicitDynamicStrategy, _ChainSim]:
    import taichi as ti

    constraint, field_constraints, time_bcs = _build_dirichlet([dbc], _Mesh(), N_NODES, 3, ti.f64)
    sim = _ChainSim()
    strategy = ExplicitDynamicStrategy.__new__(ExplicitDynamicStrategy)
    strategy._config = SimpleNamespace(
        solver=SimpleNamespace(time=SimpleNamespace(total=1.0)),
        boundary_conditions=SimpleNamespace(dirichlet=[dbc]),
    )
    strategy._components = SimpleNamespace(
        time_bcs=time_bcs,
        bc_context=BCContext(constraints=constraint, field_constraints=field_constraints),
    )
    strategy._sim = sim
    strategy._mech_op = SimpleNamespace(integrator=None)
    strategy._gamma = 0.5
    strategy._lumped_mass = np.ones(3 * N_NODES)
    strategy._dt_base = DT
    strategy._time = 0.0
    strategy._step_count = 0
    strategy._dt = DT
    strategy._disp_bc_prev = strategy._disp_bc_curr = None
    strategy._vel_bc_prev = strategy._capture_constraint_state("velocity")
    strategy._vel_bc_curr = strategy._vel_bc_prev.copy()
    return strategy, sim


def _run(dbc: DirichletBC, t_total: float) -> dict[str, np.ndarray]:
    """Step to ``t_total`` and record node 0's ``t``, ``u_z``, ``v_z`` after every step."""
    strategy, sim = _make_strategy(dbc)
    t, u0, v0 = [], [], []
    while strategy._time < t_total - 1e-12:
        result = strategy._step()
        strategy._time = result.time
        strategy._step_count += 1
        t.append(result.time)
        u0.append(sim.Displacement.to_numpy()[0, Z])
        v0.append(sim.Velocity.to_numpy()[0, Z])
    return {"t": np.array(t), "u": np.array(u0), "v": np.array(v0), "strategy": strategy}


# ---------------------------------------------------------------------------
# Config surface
# ---------------------------------------------------------------------------
class TestAfterRampSchema:
    def test_default_is_hold(self):
        assert _velocity_bc().after_ramp == "hold"

    def test_contact_rejects_displacement_field(self):
        with pytest.raises(ValidationError, match="velocity BCs only"):
            _velocity_bc("contact", field="displacement")

    @pytest.mark.parametrize("components", [None, ["x", "z"]])
    def test_contact_needs_one_component(self, components):
        with pytest.raises(ValidationError, match="exactly one"):
            _velocity_bc("contact", components=components)

    def test_contact_rejects_constant_value(self):
        with pytest.raises(ValidationError, match="needs a ramp value"):
            _velocity_bc("contact", value=0.0)

    def test_contact_rejects_zero_start_velocity(self):
        with pytest.raises(ValidationError, match="start velocity"):
            _velocity_bc(
                "contact",
                value={"type": "ramp", "start": 0.0, "end": 0.0, "t_start": 0.0, "t_end": 1e-3},
            )

    def test_contact_requires_explicit_dynamics(self):
        from tifem.Sim_managers.config.schema import SimConfig

        cfg = SimpleNamespace(
            physics=SimpleNamespace(mechanics=SimpleNamespace(analysis_type="quasi_static")),
            boundary_conditions=SimpleNamespace(dirichlet=[_velocity_bc("contact")]),
        )
        with pytest.raises(ValueError, match="explicit_dynamic"):
            SimConfig._validate_contact_after_ramp(cfg)


# ---------------------------------------------------------------------------
# Chain impact
# ---------------------------------------------------------------------------
class TestAfterRampChain:
    def test_hold_keeps_the_face_bonded(self):
        run = _run(_velocity_bc(), 0.08)
        after = run["t"] > T_RAMP
        assert np.all(run["v"][after] == 0.0)
        assert np.ptp(run["u"][after]) == 0.0
        updater = run["strategy"].components.time_bcs[0]
        assert updater.release_at is None and updater.contact is None
        mask = run["strategy"]._get_constraints("velocity").mask.to_numpy()
        assert mask[0, Z] == 1

    def test_release_frees_the_face_through_the_wall(self):
        run = _run(_velocity_bc("release"), 0.01)
        mask = run["strategy"]._get_constraints("velocity").mask.to_numpy()
        assert mask[0, Z] == 0
        wall = run["u"][np.searchsorted(run["t"], T_RAMP)]
        # Still-moving chain pushes the free face on into (past) the wall position.
        assert run["u"][-1] < wall - 1e-6

    def test_contact_holds_while_pushed_then_separates(self):
        run = _run(_velocity_bc("contact"), 0.08)
        t, u, v = run["t"], run["u"], run["v"]
        i_end = int(np.searchsorted(t, T_RAMP))
        assert t[i_end] == pytest.approx(T_RAMP, rel=1e-12)
        wall = u[i_end]
        assert wall < 0.0

        # Never penetrates the wall.
        assert np.all(u[i_end:] >= wall)

        # Held (exactly on the wall, at rest) while the compression wave is out.
        pushed = (t > T_RAMP) & (t < 0.03)
        assert np.all(u[pushed] == wall)
        assert np.all(v[pushed] == 0.0)

        # Unloading wave returns after ~2 L / c = 0.04 s and pulls the face off the wall.
        separated = np.nonzero((u > wall) & (t > T_RAMP))[0]
        assert separated.size > 0
        t_sep = t[separated[0]]
        assert 0.03 < t_sep < 0.05
        assert u[-1] > wall + 1e-4
        assert v[-1] > 0.0

        contact = run["strategy"]._get_contacts()[0]
        assert contact.normal_sign == 1.0
        np.testing.assert_array_equal(contact.wall, [wall])


# ---------------------------------------------------------------------------
# RigidWallContact on its own
# ---------------------------------------------------------------------------
def _contact_with_state(u_z, v_z):
    sim = SimpleNamespace(
        Displacement=_NpField(np.zeros((3, 3))),
        Velocity=_NpField(np.zeros((3, 3))),
        Velocity0=_NpField(np.zeros((3, 3))),
        Acceleration=_NpField(np.full((3, 3), 7.0)),
    )
    contact = RigidWallContact(np.array([0, 1, 2]), Z, +1.0)
    contact.activate(sim)
    u = np.zeros((3, 3))
    u[:, Z] = u_z
    v = np.zeros((3, 3))
    v[:, Z] = v_z
    sim.Displacement.from_numpy(u)
    sim.Velocity.from_numpy(v)
    return contact, sim


class TestRigidWallContact:
    def test_activation_zeros_normal_kinematics_only(self):
        contact, sim = _contact_with_state(0.0, 0.0)
        a = sim.Acceleration.to_numpy()
        assert np.all(a[:, Z] == 0.0) and np.all(a[:, :Z] == 7.0)
        np.testing.assert_array_equal(contact.wall, np.zeros(3))

    def test_recontact_is_projected_and_inward_velocity_removed(self):
        # node 0 penetrates, node 1 sits on the wall moving out, node 2 is in free flight.
        contact, sim = _contact_with_state([-1e-6, 0.0, 2e-6], [-3.0, 2.0, -1.0])
        contact.project_displacement(sim.Displacement)
        np.testing.assert_array_equal(sim.Displacement.to_numpy()[:, Z], [0.0, 0.0, 2e-6])
        np.testing.assert_array_equal(contact.touching, [True, True, False])

        sim.Acceleration.from_numpy(np.full((3, 3), 5.0))
        contact.enforce_velocity(sim.Velocity, sim.Acceleration)
        np.testing.assert_array_equal(sim.Velocity.to_numpy()[:, Z], [0.0, 2.0, -1.0])
        np.testing.assert_array_equal(sim.Acceleration.to_numpy()[:, Z], [0.0, 5.0, 5.0])

    def test_negative_normal_wall(self):
        contact = RigidWallContact(np.array([0]), 0, -1.0)
        contact.wall = np.array([0.0])
        field = _NpField(np.array([[1e-6, 0.0, 0.0]]))
        contact.project_displacement(field)
        assert field.to_numpy()[0, 0] == 0.0


def _activation_seed(*, offset=0.0, reference_z=0.0, displacement_z=0.0, empty=False):
    reference = np.array([[0.0, 0.0, 0.0], [1e-4, 0.0, 0.0], [0.0, 1e-4, 0.0]])
    reference[-1, Z] = reference_z
    reference += offset
    u = np.zeros_like(reference)
    u[:, Z] = displacement_z
    sim = SimpleNamespace(
        position=_NpField(reference),
        Displacement=_NpField(u),
        Velocity=_NpField(np.ones_like(reference)),
        Velocity0=_NpField(np.full_like(reference, 2.0)),
        Acceleration=_NpField(np.full_like(reference, 3.0)),
    )
    for field in vars(sim).values():
        field.to_numpy = Mock(wraps=field.to_numpy)
        field.from_numpy = Mock(wraps=field.from_numpy)
    nodes = np.arange(0 if empty else len(reference))
    contact = RigidWallContact(nodes, Z, +1.0, name="seed")
    contact.arm()
    return contact, sim


@pytest.mark.parametrize("defect", ["nonplanar", "translated", "nonfinite", "empty"])
def test_planar_wall_refuses_seed_before_activation_mutates_state(defect):
    options = {
        "nonplanar": {"reference_z": 1e-6},
        "translated": {"offset": 1e7, "displacement_z": [0.0, 0.0, 5e-10]},
        "nonfinite": {"displacement_z": [0.0, 0.0, np.inf]},
        "empty": {"empty": True},
    }
    contact, sim = _activation_seed(**options[defect])
    nodes, touching = contact.nodes, contact.touching
    if defect == "translated":
        # Direct addition loses the nonplanarity below the spacing of the mesh origin.
        assert np.ptp(sim.position._v[:, Z] + sim.Displacement._v[:, Z]) == 0.0
    with pytest.raises(ValueError, match="needs a finite planar activation seed"):
        contact.activate(sim, require_planar=True)
    assert contact.nodes is nodes and contact.touching is touching
    assert contact.armed and not contact.active and not touching.any()
    assert contact.wall_plane is None and contact._sim is None
    assert contact.topology_version == contact.max_active_nodes == 0
    assert sim.position.to_numpy.call_count == sim.Displacement.to_numpy.call_count == 1
    for field in (sim.Velocity, sim.Velocity0, sim.Acceleration):
        field.to_numpy.assert_not_called()
    for field in vars(sim).values():
        field.from_numpy.assert_not_called()


@pytest.mark.parametrize(
    ("require_planar", "reference_z", "displacement_z"),
    [
        (True, 0.0, 0.0),
        (True, 0.0, [0.0, 0.0, np.spacing(1e-4)]),
        (True, 1e-6, [0.0, 0.0, -1e-6]),
        (False, 1e-6, 0.0),
    ],
    ids=["planar", "roundoff", "deformed_planar", "legacy_nonplanar"],
)
def test_planar_wall_accepts_valid_seed_and_preserves_legacy_activation(
    require_planar, reference_z, displacement_z
):
    contact, sim = _activation_seed(reference_z=reference_z, displacement_z=displacement_z)
    contact.activate(sim, require_planar=require_planar)
    assert contact.active and contact.touching.all() and contact._sim is sim
    assert contact.wall_plane == 0.0
    np.testing.assert_array_equal(contact.wall, sim.Displacement._v[:, Z])
    assert sim.position.to_numpy.call_count == sim.Displacement.to_numpy.call_count == 1
    for field, value in ((sim.Velocity, 1.0), (sim.Velocity0, 2.0), (sim.Acceleration, 3.0)):
        np.testing.assert_array_equal(field._v[:, :Z], value)
        np.testing.assert_array_equal(field._v[:, Z], 0.0)
        assert field.to_numpy.call_count == field.from_numpy.call_count == 1
