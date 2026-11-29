"""Stabilised one-point HEX8 through the elastic integrator on a warped 3x3x3 block.

The Taichi element tangents equal the host K_0 + K_h; the matrix-free product, global
diagonal and assembled matrix agree; the internal force is the derivative of the reported
energy and the tangent the derivative of the force; an affine field passes the patch test.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti
from _helpers.hourglass_hex8 import (
    assemble,
    build_elastic_manager,
    elastic_config,
    element_stiffness,
    isotropic_voigt,
)
from _helpers.tiny_hex8_mesh import hex8_box

_N = 3  # elements per edge
_STEPS = (1.0e-1, 1.0e-2, 1.0e-3, 1.0e-4, 1.0e-5, 1.0e-6)


def _warped_block():
    mesh = hex8_box((_N, _N, _N), (3.0, 3.0, 3.0), {"x0": "x-"})
    rng = np.random.default_rng(533)
    mesh.XYZnp = mesh.XYZnp + 0.15 * rng.uniform(-1.0, 1.0, mesh.XYZnp.shape)
    return mesh


@pytest.fixture(scope="module")
def block(tmp_path_factory):
    mesh = _warped_block()
    clamp = [{"field": "displacement", "region": "x0", "components": ["x", "y", "z"], "value": 0.0}]
    raw = elastic_config(tmp_path_factory.mktemp("hg_assembly"), "deviatoric_fluctuation", clamp)
    with pytest.MonkeyPatch.context() as mp:
        manager = build_elastic_manager(mp, mesh, raw)
    integ = manager.strategy.components.fe_operators["mechanical"].integrator
    conn = manager.ICON.to_numpy().astype(np.int64)
    nnodes = int(manager.Nnodes)
    integ.Calc_Element_Stiffness()
    return SimpleNamespace(
        m=manager,
        integ=integ,
        conn=conn,
        nnodes=nnodes,
        X=manager.position.to_numpy(),
        K=assemble(manager.Ktangent.to_numpy(), conn, nnodes).toarray(),
        x_field=ti.Vector.field(3, ti.f64, shape=nnodes),
        y_field=ti.Vector.field(3, ti.f64, shape=nnodes),
    )


def _force(b, u):
    b.m.Displacement.from_numpy(u.reshape(-1, 3))
    b.m.Force.fill(0.0)
    b.integ.Calc_Inner_Force()
    return b.m.Force.to_numpy().reshape(-1)


def _energy(b, u):
    b.m.Displacement.from_numpy(u.reshape(-1, 3))
    return float(b.integ.hourglass_energies().sum())


def _matvec(b, v):
    b.x_field.from_numpy(v.reshape(-1, 3))
    b.integ.Mat_Vec_Ku(b.x_field, b.y_field)
    return b.y_field.to_numpy().reshape(-1)


def test_element_tangents_equal_the_host_stabilised_stiffness(block):
    """Each Ktangent block equals the host mean-gradient K_0 plus K_h and is symmetric."""
    host = element_stiffness(block.X[block.conn], "stabilised")
    kt = block.m.Ktangent.to_numpy()
    assert np.abs(kt - host).max() <= 1e-12 * np.abs(host).max()
    assert np.abs(kt - np.swapaxes(kt, 1, 2)).max() <= 1e-13 * np.abs(kt).max()


def test_matrix_free_product_and_diagonal_match_the_assembled_tangent(block):
    """Mat_Vec_Ku and GlobalDiag carry the same stabilised operator as the assembled matrix."""
    v = np.random.default_rng(1).standard_normal(3 * block.nnodes)
    Kv = block.K @ v
    assert np.abs(_matvec(block, v) - Kv).max() <= 1e-12 * np.abs(Kv).max()
    diag = block.m.GlobalDiag.to_numpy().reshape(-1)
    np.testing.assert_allclose(diag, np.diag(block.K), rtol=1e-12)


def test_assembled_operator_has_only_the_six_rigid_modes(block):
    """The unconstrained stabilised block has exactly six zero eigenvalues."""
    w = np.linalg.eigvalsh(block.K)
    assert int(np.sum(w < 1e-10 * w.max())) == 6
    assert w[6] > 1e-6 * w.max()


def test_tangent_is_the_derivative_of_the_internal_force(block):
    """Central differences of Calc_Inner_Force match Mat_Vec_Ku over a step sweep."""
    rng = np.random.default_rng(2)
    u0 = 1.0e-3 * rng.standard_normal(3 * block.nnodes)
    v = rng.standard_normal(3 * block.nnodes)
    v /= np.linalg.norm(v)
    f0 = _force(block, u0)
    assert np.abs(f0 - block.K @ u0).max() <= 1e-12 * np.abs(f0).max()
    Kv = _matvec(block, v)
    scale = np.linalg.norm(u0)
    errors = []
    for step in _STEPS:
        h = step * scale
        fd = (_force(block, u0 + h * v) - _force(block, u0 - h * v)) / (2.0 * h)
        errors.append(np.linalg.norm(fd - Kv) / np.linalg.norm(Kv))
    assert max(errors) < 1e-8, errors


def test_internal_force_is_the_derivative_of_the_energy(block):
    """Central differences of base + stabilisation energy match f_int . v; energy = u . f / 2."""
    rng = np.random.default_rng(3)
    u0 = 1.0e-3 * rng.standard_normal(3 * block.nnodes)
    v = rng.standard_normal(3 * block.nnodes)
    v /= np.linalg.norm(v)
    f0 = _force(block, u0)
    assert abs(_energy(block, u0) - 0.5 * u0 @ f0) <= 1e-12 * abs(0.5 * u0 @ f0)
    slope = f0 @ v
    scale = np.linalg.norm(u0)
    errors = []
    for step in _STEPS:
        h = step * scale
        fd = (_energy(block, u0 + h * v) - _energy(block, u0 - h * v)) / (2.0 * h)
        errors.append(abs(fd - slope) / abs(slope))
    assert max(errors) < 1e-7, errors


def test_affine_field_passes_the_patch_test(block):
    """u = c + L X: zero force on interior nodes, no stabilisation energy, uniform mean strain and stress."""
    L = np.array([[2.0, 0.5, -1.0], [0.3, -1.5, 0.7], [1.1, -0.4, 0.8]]) * 1.0e-3
    u = block.X @ L.T + np.array([1.0e-3, -2.0e-3, 0.5e-3])
    f = _force(block, u)
    grid = np.arange(_N + 1)
    interior = [
        i + (_N + 1) * j + (_N + 1) ** 2 * k
        for k in grid[1:-1]
        for j in grid[1:-1]
        for i in grid[1:-1]
    ]
    f_nodes = f.reshape(-1, 3)
    assert np.abs(f_nodes[interior]).max() <= 1e-12 * np.abs(f_nodes).max()

    energies = block.integ.hourglass_energies()
    assert np.abs(energies[:, 1]).max() <= 1e-12 * energies[:, 0].max()

    eps = 0.5 * (L + L.T)
    eps_voigt = np.array([eps[0, 0], eps[1, 1], eps[2, 2], eps[0, 1], eps[0, 2], eps[1, 2]])
    C, _mu = isotropic_voigt()
    strain = block.m.Strain.to_numpy()[:, 0]
    stress = block.m.Stress.to_numpy()[:, 0]
    np.testing.assert_allclose(strain, np.broadcast_to(eps_voigt, strain.shape), atol=1e-15)
    np.testing.assert_allclose(stress, np.broadcast_to(C @ eps_voigt, stress.shape), rtol=1e-11)
