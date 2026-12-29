"""Explicit central difference with anisotropic St.-Venant–Kirchhoff ``Elastic`` cards.

The reference is an independent NumPy total-Lagrangian HEX8 model of the same column: 2x2x2
Gauss quadrature, PK2 ``S = C' : E`` with each owner's rotated stiffness ``C'``, row-sum
lumped mass ``rho V / 8`` per node, and the same velocity-Verlet central difference. The
column is held laterally, so only axial motion is free; a rotated card couples the axial
motion of nodes on one level through its shear terms, which the full reference captures.
"""

from itertools import product

import numpy as np
import pytest
import yaml
from _helpers.tiny_hex8_mesh import hex8_box

from tifem.Sim_managers.factories.operator_factory import GroupedMechanicalOperator
from tifem.Sim_managers.unified_manager import UnifiedSimManager

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

_VOIGT = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
_OWNERS = (7, 101, 7)
_STIFFNESS = {
    7: 1e5
    * np.array(
        [
            [3.0, 1.1, 0.9, 0.0, 0.0, 0.0],
            [1.1, 1.8, 0.7, 0.0, 0.0, 0.0],
            [0.9, 0.7, 2.4, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.7, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.5, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.9],
        ]
    ),
    101: 1e5
    * np.array(
        [
            [6.2, 2.0, 1.5, 0.0, 0.0, 0.0],
            [2.0, 3.1, 1.2, 0.0, 0.0, 0.0],
            [1.5, 1.2, 4.5, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.3, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.7, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.1],
        ]
    ),
}
_DENSITY = {7: 4900.0, 101: 8400.0}
_ISOTROPIC = (1.8e5, 0.23)
_DT, _STEPS, _SPEED = 0.01, 20, 0.01
_ATOL = 1e-10


def _rotation(axis, theta):
    c, s = np.cos(theta), np.sin(theta)
    a, b = [i for i in range(3) if i != axis]
    r = np.eye(3)
    r[a, a] = r[b, b] = c
    r[a, b], r[b, a] = -s, s
    return r


_ROTATION = _rotation(0, -0.47) @ _rotation(1, 0.31)


def _tensor(C6):
    C4 = np.zeros((3, 3, 3, 3))
    for a, (i, j) in enumerate(_VOIGT):
        for b, (k, l) in enumerate(_VOIGT):
            for p, q in {(i, j), (j, i)}:
                for r, s in {(k, l), (l, k)}:
                    C4[p, q, r, s] = C6[a, b]
    return C4


def _isotropic_tensor(young, poisson):
    lame = young * poisson / ((1 + poisson) * (1 - 2 * poisson))
    shear = young / (2 * (1 + poisson))
    eye = np.eye(3)
    return lame * np.einsum("ij,kl->ijkl", eye, eye) + shear * (
        np.einsum("ik,jl->ijkl", eye, eye) + np.einsum("il,jk->ijkl", eye, eye)
    )


def _card_tensor(owner, *, isotropic=(), rotated=True):
    if owner in isotropic:
        return _isotropic_tensor(*_ISOTROPIC)
    C4 = _tensor(_STIFFNESS[owner])
    if owner == 101 and rotated:
        R = _ROTATION
        C4 = np.einsum("ia,jb,kc,ld,abcd->ijkl", R, R, R, R, C4)
    return C4


def _write(
    directory, *, reverse=False, isotropic=(), single=False, dt=_DT, steps=_STEPS, moving=True
):
    """Column 1 x 1 x 3 with owners 7, 101, 7 (or one card ``101`` on every element)."""
    directory.mkdir()
    mesh = hex8_box((1, 1, 3), (1.0, 1.0, 3.0), {})
    path = directory / "column.inp"
    lines = ["*NODE"]
    lines.extend(f"{i}, {x}, {y}, {z}" for i, (x, y, z) in enumerate(mesh.XYZnp, 1))
    lines.append("*ELEMENT, TYPE=C3D8")
    for i, conn in enumerate(mesh.get_connectivity_per_type()[0], 1):
        lines.append(", ".join(map(str, (i, *(conn + 1)))))
    lines.extend(("*ELSET, ELSET=7", "1, 3", "*ELSET, ELSET=101", "2", "*ELSET, ELSET=200"))
    lines.append("1, 2, 3")
    for level in range(4):
        nodes = np.flatnonzero(mesh.XYZnp[:, 2] == level) + 1
        lines.extend((f"*NSET, NSET=z{level}", ", ".join(map(str, nodes))))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def card(owner, regions):
        if owner in isotropic:
            young, poisson = _ISOTROPIC
            return {
                "id": owner,
                "regions": regions,
                "type": "Elastic",
                "Elastic": {"E": young, "nu": poisson, "rho": _DENSITY[owner]},
            }
        entry = {
            "id": owner,
            "regions": regions,
            "type": "Elastic",
            "Elastic": {
                "model": "anisotropic",
                "C_voigt": _STIFFNESS[owner].tolist(),
                "rho": _DENSITY[owner],
            },
        }
        if owner == 101:
            entry["orientation"] = {
                "palette": [{"input_form": "explicit_R", "R": _ROTATION.tolist()}],
                "assignments": [{"orient_id": 0, "regions": regions}],
            }
        return entry

    cards = [card(101, [200])] if single else [card(7, [7]), card(101, [101])]
    if reverse:
        cards.reverse()
    raw = {
        "name": "explicit_anisotropic",
        "mesh": {"file": str(path), "element_type": "hex8", "integration": "full"},
        "physics": {
            "mechanics": {"analysis_type": "explicit_dynamic", "formulation": "total_lagrangian"}
        },
        "materials": cards,
        "boundary_conditions": {
            "initial_velocity": [
                {"region": f"z{level}", "components": ["z"], "value": _SPEED * level / 3.0}
                for level in range(1, 4)
            ]
            if moving
            else [],
            "dirichlet": [
                {"field": "displacement", "region": "all", "components": ["x", "y"], "value": 0.0},
                {"field": "displacement", "region": "z0", "components": ["z"], "value": 0.0},
            ],
            "loads": [],
        },
        "solver": {
            "time": {
                "total": dt * steps,
                "dt": dt,
                "cfl_factor": 0.8,
                "cutback": {"enabled": False},
            },
            "mechanical": {"type": "explicit_central_diff"},
        },
        "optimization": {
            "field_allocation": "adaptive" if reverse else "global",
            "enable_permutation": reverse,
            "enable_morton_sort": reverse,
        },
        "output": {"directory": str(directory / "out"), "format": "npz", "fields": []},
    }
    config = directory / "column.yaml"
    config.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return UnifiedSimManager(config_path=config), mesh


class _Column:
    """Independent TL HEX8 column with lumped mass and the lateral motion held."""

    def __init__(self, mesh, owners, tensors):
        self.x = mesh.XYZnp
        self.conn = mesh.get_connectivity_per_type()[0]
        g = 1.0 / np.sqrt(3.0)
        self.quadrature = []
        self.mass = np.zeros(len(self.x))
        for nodes, owner in zip(self.conn, owners, strict=True):
            xyz = self.x[nodes]
            signs = np.sign(xyz - xyz.mean(axis=0))
            volume = 0.0
            for point in product((-g, g), repeat=3):
                factors = 1.0 + signs * np.asarray(point)
                natural = np.column_stack(
                    [
                        signs[:, i] * np.prod(np.delete(factors, i, axis=1), axis=1) / 8
                        for i in range(3)
                    ]
                )
                jacobian = xyz.T @ natural
                weight = np.linalg.det(jacobian)
                volume += weight
                self.quadrature.append(
                    (nodes, natural @ np.linalg.inv(jacobian), weight, tensors[owner])
                )
            self.mass[nodes] += _DENSITY[owner] * volume / 8.0
        self.free = np.zeros(self.x.shape, dtype=bool)
        self.free[self.x[:, 2] > 0.0, 2] = True

    def force(self, u):
        force = np.zeros_like(u)
        for nodes, grad, weight, C4 in self.quadrature:
            F = np.eye(3) + u[nodes].T @ grad
            green = 0.5 * (F.T @ F - np.eye(3))
            pk1 = F @ np.einsum("ijkl,kl->ij", C4, green)
            force[nodes] += weight * grad @ pk1.T
        return force

    def stiffness(self):
        """Tangent at the undeformed state on the free axial DOFs (small-strain stiffness)."""
        dofs = np.flatnonzero(self.free.ravel())
        K = np.zeros((self.x.size, self.x.size))
        for nodes, grad, weight, C4 in self.quadrature:
            local = weight * np.einsum("ai,ijkl,bl->ajbk", grad, C4, grad).reshape(24, 24)
            index = (3 * nodes[:, None] + np.arange(3)).ravel()
            K[np.ix_(index, index)] += local
        return K[np.ix_(dofs, dofs)], np.repeat(self.mass, 3)[dofs]

    def run(self, dt, steps, velocity):
        u = np.zeros_like(self.x)
        v = np.where(self.free, velocity, 0.0)
        a = np.zeros_like(u)
        history = []
        for _ in range(steps):
            u = u + dt * v + 0.5 * dt**2 * a
            a_new = np.where(self.free, -self.force(u) / self.mass[:, None], 0.0)
            v = v + 0.5 * dt * (a + a_new)
            a = a_new
            history.append((u.copy(), v.copy()))
        return history


def _initial_velocity(x):
    velocity = np.zeros_like(x)
    velocity[:, 2] = _SPEED * x[:, 2] / 3.0
    return velocity


def _assert_owners(sim, owners, *, grouped):
    op = sim.components.fe_operators["mechanical"]
    assert isinstance(op, GroupedMechanicalOperator) is grouped
    actual = [sim.config.materials[index].id for index in sim.domain_manager.mat_id_orig]
    assert tuple(actual) == tuple(owners)
    if grouped:
        assert not op.explicit_failure_flags
        for sub in op.group_operators:
            ids = sub.integrator._group_elem.to_numpy()
            assert sub.integrator._group_constit is sim._materials[actual[ids[0]]]


def _step_and_compare(sim, reference, others=()):
    strategy = sim.strategy
    strategy.initialize()
    assert strategy.dt == pytest.approx(_DT, rel=1e-12)
    separations = [0.0] * len(others)
    for step, (u, v) in enumerate(reference):
        result = strategy._advance()
        assert result.converged and result.dt == pytest.approx(_DT, rel=1e-12)
        strategy._time = result.time
        displacement = sim.Displacement.to_numpy()
        velocity = sim.Velocity.to_numpy()
        np.testing.assert_array_equal(displacement[:, :2], 0.0)
        scale = np.abs(u).max()
        np.testing.assert_allclose(displacement / scale, u / scale, rtol=0, atol=_ATOL)
        np.testing.assert_allclose(
            velocity / np.abs(v).max(), v / np.abs(v).max(), rtol=0, atol=_ATOL
        )
        for index, other in enumerate(others):
            separations[index] = max(separations[index], np.abs(other[step][0] - u).max() / scale)
    return separations


@pytest.mark.parametrize("reverse", [False, True], ids=["original_order", "reversed_permuted"])
@pytest.mark.parametrize(
    "isotropic", [(), (7,)], ids=["two_anisotropic", "isotropic_and_anisotropic"]
)
def test_explicit_grouped_anisotropic_column_matches_reference(tmp_path, reverse, isotropic):
    """Two owners with distinct stiffness and density, the ``101`` card rotated.

    The owner-swapped column and the column with the rotation removed must not match.
    """
    sim, mesh = _write(tmp_path / "model", reverse=reverse, isotropic=isotropic)
    np.testing.assert_array_equal(sim.position.to_numpy(), mesh.XYZnp)
    _assert_owners(sim, _OWNERS, grouped=True)
    tensors = {owner: _card_tensor(owner, isotropic=isotropic) for owner in (7, 101)}
    velocity = _initial_velocity(mesh.XYZnp)
    reference = _Column(mesh, _OWNERS, tensors).run(_DT, _STEPS, velocity)
    swapped = _Column(mesh, (101, 7, 101), tensors).run(_DT, _STEPS, velocity)
    unrotated = {
        owner: _card_tensor(owner, isotropic=isotropic, rotated=False) for owner in tensors
    }
    plain = _Column(mesh, _OWNERS, unrotated).run(_DT, _STEPS, velocity)
    separations = _step_and_compare(sim, reference, (swapped, plain))
    assert min(separations) > 1e-4
    # The rotated card couples the axial motion of nodes on one level.
    final = reference[-1][0][:, 2]
    level = mesh.XYZnp[:, 2] == 2.0
    assert np.ptp(final[level]) > 1e-6 * np.abs(final).max()


def test_explicit_single_anisotropic_card_matches_reference(tmp_path):
    sim, mesh = _write(tmp_path / "model", single=True)
    _assert_owners(sim, (101, 101, 101), grouped=False)
    rotation = sim.R_palette.to_numpy()[sim.orient_id.to_numpy()]
    np.testing.assert_array_equal(rotation, np.broadcast_to(_ROTATION, rotation.shape))
    tensors = {101: _card_tensor(101)}
    velocity = _initial_velocity(mesh.XYZnp)
    reference = _Column(mesh, (101,) * 3, tensors).run(_DT, _STEPS, velocity)
    plain = _Column(mesh, (101,) * 3, {101: _card_tensor(101, rotated=False)}).run(
        _DT, _STEPS, velocity
    )
    (separation,) = _step_and_compare(sim, reference, (plain,))
    assert separation > 1e-4


def _perturbed_run(sim, steps, rng):
    """Tiny random axial velocities excite every mode; return max |u| per step."""
    strategy = sim.strategy
    strategy.initialize()
    x = sim.position.to_numpy()
    velocity = np.zeros_like(x)
    velocity[:, 2] = np.where(x[:, 2] > 0.0, 1e-9 * rng.standard_normal(len(x)), 0.0)
    sim.Velocity.from_numpy(velocity)
    amplitudes = []
    for _ in range(steps):
        result = strategy._advance()
        strategy._time = result.time
        amplitude = float(np.abs(sim.Displacement.to_numpy()).max())
        amplitudes.append(amplitude)
        if not np.isfinite(amplitude) or amplitude > 1e6 * amplitudes[0]:
            break
    return np.array(amplitudes)


def test_explicit_anisotropic_step_estimate_is_stable_and_not_vacuous(tmp_path, monkeypatch):
    """The estimated step lies below the discrete limit ``2 / omega_max``; 1.1x that limit diverges.

    ``omega_max`` comes from the reference stiffness and lumped mass of the free axial DOFs.
    """
    rng = np.random.default_rng(3)
    sim, mesh = _write(tmp_path / "estimated", dt=1.0, steps=400, moving=False)
    tensors = {owner: _card_tensor(owner) for owner in (7, 101)}
    K, mass = _Column(mesh, _OWNERS, tensors).stiffness()
    omega_max = np.sqrt(np.max(np.linalg.eigvals(K / mass[:, None]).real))
    limit = 2.0 / omega_max
    amplitudes = _perturbed_run(sim, 400, rng)
    estimated = sim.strategy.dt
    assert estimated <= limit
    # cfl_factor 0.8 times the length and wave-speed bounds; measured 0.55 of the limit.
    assert estimated >= 0.2 * limit
    assert len(amplitudes) == 400 and np.all(np.isfinite(amplitudes))
    assert amplitudes.max() < 10.0 * amplitudes[:50].max()

    sim, _ = _write(tmp_path / "unstable", dt=1.0, steps=400, moving=False)
    # Without the measured limit of the mesh, which would refuse this step.
    monkeypatch.setattr(sim.strategy, "_compute_cfl_dt", lambda: 1.1 * limit)
    monkeypatch.setattr(sim.strategy, "_compute_stable_courant", lambda dt: np.inf)
    amplitudes = _perturbed_run(sim, 200, rng)
    assert sim.strategy.dt == pytest.approx(1.1 * limit, rel=1e-12)
    assert len(amplitudes) < 200
    assert not np.isfinite(amplitudes[-1]) or amplitudes[-1] > 1e6 * amplitudes[0]
