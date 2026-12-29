"""Element matrices of the coupled displacement and damage system against finite differences.

Every case runs on the two-element column with moved nodes, so no element is a brick. The
strains keep a clear distance from the switches of the splits (the trace and every principal
strain differ from zero), where the derivatives are defined.
"""

from __future__ import annotations

import numpy as np
import pytest
import taichi as ti
from _helpers.monolithic_column import damage_column
from _helpers.roller_decks import sim_of

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

# Principal strains of the base state; "tension" opens the volume and "compression" closes it.
_STRAIN = {"tension": (4.0e-4, -6.0e-4, 1.5e-3), "compression": (-4.0e-4, 6.0e-4, -1.5e-3)}
_SPLITS = {
    "spall": ("spall", "isotropic"),
    "asb": ("asb", "isotropic"),
    "spectral": ("spectral", "spectral"),
    "modal_amor": ("modal_amor", "modal_amor"),
}


class _Rig:
    """The coupled operator of a column as NumPy functions of one flat vector.

    ``length`` is the edge of an element.
    """

    def __init__(self, directory, *, move=True, length=1.0, **options):
        self.manager = damage_column(directory, **options)
        self.sim = sim_of(self.manager)
        self.length = length
        if move:
            xyz = self.sim.position.to_numpy()
            rng = np.random.default_rng(1)
            self.sim.position.from_numpy(length * (xyz + 0.03 * (rng.random(xyz.shape) - 0.5)))
            self.sim.Fill_Vol0()
        self.coupled = self.manager.components.solvers.monolithic
        self.operator = self.coupled.operator
        self.layout = self.operator.layout
        self.state = self.coupled.state
        self.out = type(self.state)(self.layout)
        self.u, self.d = (self.layout.dofs(name).ravel() for name in ("u", "d"))

    def set(self, x):
        self.state["u"].from_numpy(x[self.u].reshape(-1, 3))
        self.state["d"].from_numpy(x[self.d])

    def residual(self, x):
        self.set(x)
        self.operator.residual(self.out, self.state)
        return self.read(self.out)

    def read(self, vector):
        flat = np.zeros(self.layout.size)
        flat[self.u] = vector["u"].to_numpy().ravel()
        flat[self.d] = vector["d"].to_numpy()
        return flat

    def matrix(self, x):
        self.set(x)
        self.operator.linearize(self.state)
        return _dense(self.operator.csr())

    def differences(self, x):
        """Central differences of the residual, column by column."""
        out = np.zeros((x.size, x.size))
        steps = np.zeros(x.size)
        steps[self.u], steps[self.d] = 1.0e-7 * self.length, 1.0e-5
        for j, h in enumerate(steps):
            shift = np.zeros(x.size)
            shift[j] = h
            out[:, j] = (self.residual(x + shift) - self.residual(x - shift)) / (2.0 * h)
        return out

    def start(self, load="tension"):
        """Displacement of the base strain plus a small random part, and a random damage."""
        rng = np.random.default_rng(7)
        xyz = self.sim.position.to_numpy()
        x = np.zeros(self.layout.size)
        noise = 1.0e-5 * self.length * (rng.random(xyz.shape) - 0.5)
        u = xyz * np.array(_STRAIN[load]) + noise
        x[self.u] = u.ravel()
        x[self.d] = 0.1 + 0.6 * rng.random(self.d.size)
        return x


def _dense(csr):
    out = np.zeros(csr.shape)
    rows = np.repeat(np.arange(csr.shape[0]), np.diff(csr.indptr))
    np.add.at(out, (rows, csr.indices), csr.data)
    return out


def _assert_blocks_equal(rig, matrix, reference, tolerance):
    """Each block to ``tolerance`` of its own largest entry: their sizes differ by 1e6."""
    for row, rows in (("u", rig.u), ("d", rig.d)):
        for column, columns in (("u", rig.u), ("d", rig.d)):
            part = np.ix_(rows, columns)
            size = np.abs(reference[part]).max()
            error = np.abs(matrix[part] - reference[part]).max()
            assert error <= tolerance * size, (row, column, error / max(size, 1.0e-300))


@pytest.mark.parametrize("load", sorted(_STRAIN))
@pytest.mark.parametrize("split", sorted(_SPLITS))
def test_every_block_is_the_derivative_of_the_residual(tmp_path, split, load):
    pf_type, degradation = _SPLITS[split]
    rig = _Rig(tmp_path, pf_type=pf_type, degradation=degradation)
    x = rig.start(load)
    matrix = rig.matrix(x)
    _assert_blocks_equal(rig, matrix, rig.differences(x), 1.0e-6)
    drives = split != "spall" or load == "tension"  # no volumetric drive in compression
    assert bool(np.abs(matrix[np.ix_(rig.d, rig.u)]).max() > 0.0) is drives
    if split in ("spectral", "modal_amor"):
        # Stress and drive come from one energy.
        size = np.abs(matrix).max()
        np.testing.assert_allclose(matrix, matrix.T, rtol=0.0, atol=1.0e-12 * size)


@pytest.mark.parametrize(
    ("split", "law"), [("spall", "at1"), ("spall", "at2"), ("spectral", "at2")]
)
def test_the_blocks_of_hex20_are_the_derivative_of_the_residual(tmp_path, split, law):
    """With the reaction of the damage equation taken at the nodes."""
    pf_type, degradation = _SPLITS[split]
    rig = _Rig(tmp_path, element="hex20", law=law, pf_type=pf_type, degradation=degradation)
    x = rig.start()
    _assert_blocks_equal(rig, rig.matrix(x), rig.differences(x), 1.0e-6)


@pytest.mark.parametrize("law", ["at1", "at2"])
def test_the_blocks_of_hex20_do_not_depend_on_the_units(tmp_path, law):
    """Elements with an edge of 1 um, whose volume is 1e-9 in mm and 1e-18 in m."""
    units = {
        "mm": {"length": 1.0e-3, "modulus": 1.0e5, "Gc": 2.0e-5, "ell": 5.0e-4},  # N, mm
        "m": {"length": 1.0e-6, "modulus": 1.0e11, "Gc": 2.0e-2, "ell": 5.0e-7},  # N, m
    }
    matrices = {}
    for name, values in units.items():
        rig = _Rig(tmp_path / name, element="hex20", law=law, **values)
        x = rig.start()
        matrices[name] = rig.matrix(x)
        _assert_blocks_equal(rig, matrices[name], rig.differences(x), 1.0e-6)
    # From mm to m: a force per length grows by 1e3, a force stays, an energy falls by 1e3.
    factor = np.ones(rig.layout.size)
    factor[rig.u], factor[rig.d] = 1.0e3**0.5, 1.0e3**-0.5
    expected = factor[:, None] * matrices["mm"] * factor[None, :]
    _assert_blocks_equal(rig, matrices["m"], expected, 1.0e-10)


def test_the_blocks_of_at1_are_the_derivative_of_the_residual(tmp_path):
    rig = _Rig(tmp_path, law="at1")
    x = rig.start()
    _assert_blocks_equal(rig, rig.matrix(x), rig.differences(x), 1.0e-6)


def test_the_block_products_are_those_of_the_matrix(tmp_path):
    rig = _Rig(tmp_path, pf_type="spectral", degradation="spectral")
    x = rig.start()
    matrix = rig.matrix(x)
    v = np.random.default_rng(3).standard_normal(x.size)
    vector = type(rig.state)(rig.layout)
    vector["u"].from_numpy(v[rig.u].reshape(-1, 3))
    vector["d"].from_numpy(v[rig.d])
    rig.operator.apply(rig.out, vector)
    expected = matrix @ v
    for dofs in (rig.u, rig.d):
        scale = (np.abs(matrix) @ np.abs(v))[dofs].max()
        np.testing.assert_allclose(
            rig.read(rig.out)[dofs], expected[dofs], rtol=0.0, atol=1.0e-13 * scale
        )


@pytest.mark.parametrize(
    ("element", "split", "law"),
    [
        ("hex8", "spall", "at2"),
        ("hex8", "spectral", "at1"),
        ("hex8", "modal_amor", "at2"),
        ("hex20", "spall", "at1"),
        ("hex20", "spectral", "at2"),
    ],
)
def test_the_residuals_are_those_of_the_staggered_operators(tmp_path, element, split, law):
    """Both routes solve the same equations, the nodal reaction of HEX20 included."""
    pf_type, degradation = _SPLITS[split]
    rig = _Rig(
        tmp_path, move=False, element=element, law=law, pf_type=pf_type, degradation=degradation
    )
    x = rig.start()
    coupled = rig.residual(x)
    sim, operators = rig.sim, rig.manager.components.fe_operators
    sim.dPhi.fill(0.0)
    # The mechanical residual writes the stress and strain the damage equation reads.
    operators["mechanical"].assemble_residual(sim.Displacement, sim, sim.Force)
    operators["phase_field"].assemble_residual(sim.Phi, sim, sim.Force_phi)
    for dofs, field in ((rig.u, sim.Force), (rig.d, sim.Force_phi)):
        reference = field.to_numpy().ravel()
        np.testing.assert_allclose(
            coupled[dofs], reference, rtol=0.0, atol=1.0e-10 * np.abs(reference).max()
        )


@pytest.mark.parametrize("load", ["loading", "unloading"])
def test_the_reduced_system_leaves_out_the_held_values(tmp_path, load):
    """Free values keep the scaled derivative of the residual, held ones the identity.

    The nodes on one side start at their lower bound with a high damage: their residual is
    positive and they stay there. In the unloading every node starts at its bound under a small
    strain.
    """
    rig = _Rig(tmp_path)
    solver = rig.coupled.solver
    x = rig.start()
    if load == "loading":
        x[rig.u] *= 0.4
        damage = np.where(rig.sim.position.to_numpy()[:, 0] < 0.5, 0.9, 0.1)
        lower = np.where(damage > 0.5, damage, 0.0)
    else:
        x[rig.u] *= 0.1
        damage = np.full(rig.d.size, 0.5)
        lower = damage
    x[rig.d] = damage
    solver.set_bounds("d", lower, 1.0)
    reference = rig.differences(x)

    rig.set(x)
    rig.state.to_flat(solver._x)
    solver._evaluate(solver._x)
    rig.operator.linearize(rig.state)
    reduced = _dense(solver._eliminated_csr())  # also sorts the values
    free = solver._state.to_numpy() == 0
    held_damage = ~free[rig.d]
    assert held_damage[damage > 0.5].all()
    assert held_damage.all() if load == "unloading" else not held_damage[damage < 0.5].any()
    assert (~free[rig.u]).any() and free[rig.u].any()

    scale = np.zeros(x.size)
    scale[rig.u], scale[rig.d] = solver.scales["u"], solver.scales["d"]
    expected = scale[:, None] * reference * scale[None, :]
    expected[~free, :] = 0.0
    expected[:, ~free] = 0.0
    expected[~free, ~free] = 1.0
    np.testing.assert_allclose(reduced, expected, rtol=0.0, atol=1.0e-6 * np.abs(expected).max())

    # The matrix-free product describes the same system.
    v = np.random.default_rng(5).standard_normal(x.size)
    source, product = ti.field(ti.f64, shape=x.size), ti.field(ti.f64, shape=x.size)
    source.from_numpy(v)
    solver._matvec(product, source)
    np.testing.assert_allclose(product.to_numpy(), reduced @ v, rtol=0.0, atol=1.0e-11)
