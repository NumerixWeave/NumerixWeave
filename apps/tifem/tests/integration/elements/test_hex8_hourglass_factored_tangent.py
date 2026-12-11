"""``mesh.hourglass_tangent: factored`` against the assembled form on a warped 3x3x3 block.

With the factored form the element tangent holds no K_h, and the matrix-free product, the
scalar Jacobi diagonal, the block-Jacobi blocks and the hp_multigrid matrix equal those of
the assembled form to round-off. The default stays assembled. A solve through the manager
equals a host direct solve of the stabilised operator with each preconditioner.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse.linalg as spla
import taichi as ti
from _helpers.hourglass_hex8 import (
    build_elastic_manager,
    elastic_config,
    element_stiffness,
    host_stiffness,
)
from _helpers.tiny_hex8_mesh import hex8_box

from tifem.Sim_managers.factories.component_factory import mechanical_element_tangents

_N = 3  # elements per edge
_RTOL = 1.0e-12  # f64 round-off of sums over at most eight elements per node
_CLAMP = {"field": "displacement", "region": "x0", "components": ["x", "y", "z"], "value": 0.0}


def _warped_block():
    mesh = hex8_box((_N, _N, _N), (3.0, 3.0, 3.0), {"x0": "x-", "x1": "x+"})
    rng = np.random.default_rng(533)
    mesh.XYZnp = mesh.XYZnp + 0.15 * rng.uniform(-1.0, 1.0, mesh.XYZnp.shape)
    return mesh


def _raw(tmp_path, tangent, preconditioner, dirichlet, formulation="small_strain"):
    raw = elastic_config(tmp_path, "deviatoric_fluctuation", dirichlet)
    if tangent is not None:
        raw["mesh"]["hourglass_tangent"] = tangent
        raw["allow_experimental"] = True
    raw["physics"]["mechanics"]["formulation"] = formulation
    raw["solver"]["mechanical"]["preconditioner"] = preconditioner
    if preconditioner == "hp_multigrid":
        raw["solver"]["mechanical"]["hp_multigrid"] = {}
    return raw


def _build(tmp_path, tangent, preconditioner="hp_multigrid", dirichlet=(_CLAMP,), **kwargs):
    raw = _raw(tmp_path, tangent, preconditioner, list(dirichlet), **kwargs)
    with pytest.MonkeyPatch.context() as mp:
        manager = build_elastic_manager(mp, _warped_block(), raw)
    components = manager.strategy.components
    op = components.fe_operators["mechanical"]
    return SimpleNamespace(m=manager, op=op, integ=op.integrator, solvers=components.solvers)


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    """The same block built with the default (assembled) and the factored tangent, both assembled once."""
    tmp = tmp_path_factory.mktemp("hg_factored")
    assembled = _build(tmp / "assembled", None)
    factored = _build(tmp / "factored", "factored")
    for side in (assembled, factored):
        side.op.update_operator(state=None)
    return SimpleNamespace(assembled=assembled, factored=factored, nnodes=int(assembled.m.Nnodes))


def _close(candidate, reference):
    assert np.isfinite(candidate).all()
    assert np.abs(reference).max() > 0.0
    assert np.abs(candidate - reference).max() <= _RTOL * np.abs(reference).max()


def test_default_keeps_the_assembled_tangent(pair):
    """Without the key the integrator assembles K_0 + K_h, as before the option existed."""
    side = pair.assembled
    assert side.m.config.mesh.hourglass_tangent == "assembled"
    assert side.integ._hg_factored_tangent is False
    conn = side.m.ICON.to_numpy().astype(np.int64)
    host = element_stiffness(side.m.position.to_numpy()[conn], "stabilised")
    _close(side.m.Ktangent.to_numpy(), host)


def test_factored_element_tangent_holds_the_bulk_part_only(pair):
    """Ktangent lacks K_h on the factored side; adding the host K_h of the factors restores it."""
    assert pair.factored.integ._hg_factored_tangent is True
    reference = pair.assembled.m.Ktangent.to_numpy()
    bulk = pair.factored.m.Ktangent.to_numpy()
    K_h = pair.factored.integ.hourglass_element_stiffness()
    assert np.abs(K_h).max() > 1e-3 * np.abs(reference).max()
    _close(bulk + K_h, reference)


def test_operator_application_matches_the_assembled_form(pair):
    """Mat_Vec_Ku gives the same product on both sides."""
    v = np.random.default_rng(7).standard_normal((pair.nnodes, 3))
    products = []
    for side in (pair.factored, pair.assembled):
        x = ti.Vector.field(3, ti.f64, shape=pair.nnodes)
        y = ti.Vector.field(3, ti.f64, shape=pair.nnodes)
        x.from_numpy(v)
        side.op.apply_A(x, None, y)
        products.append(y.to_numpy())
    _close(*products)


def test_scalar_jacobi_diagonal_matches_the_assembled_form(pair):
    """GlobalDiag carries the diagonal of K_h on the factored side."""
    _close(pair.factored.m.GlobalDiag.to_numpy(), pair.assembled.m.GlobalDiag.to_numpy())


def test_block_jacobi_blocks_match_the_assembled_form(pair):
    """assemble_block_jacobi scatters the same nodal 3x3 blocks on both sides."""
    blocks = []
    for side in (pair.factored, pair.assembled):
        D = ti.Matrix.field(3, 3, ti.f64, shape=pair.nnodes)
        D.fill(0.0)
        side.integ.assemble_block_jacobi(D)
        blocks.append(D.to_numpy())
    _close(*blocks)
    assert np.abs(blocks[0] - np.swapaxes(blocks[0], 1, 2)).max() <= _RTOL * np.abs(blocks[0]).max()


def test_hp_multigrid_matrix_matches_the_assembled_form(pair):
    """The element tangents and the global CSR matrix the AMG preconditioner pulls are the same."""
    _close(
        mechanical_element_tangents(pair.factored.m, pair.factored.op),
        mechanical_element_tangents(pair.assembled.m, pair.assembled.op),
    )
    matrices = [
        side.solvers.preconditioner._csr_provider().toarray()
        for side in (pair.factored, pair.assembled)
    ]
    _close(*matrices)


@pytest.mark.parametrize("preconditioner", ["diagonal", "block_jacobi", "hp_multigrid"])
def test_factored_solve_matches_a_direct_solve_of_the_stabilised_operator(tmp_path, preconditioner):
    """solve_static with the factored tangent equals the host direct solve, for each preconditioner."""
    pull = 1.0e-2
    dirichlet = [
        _CLAMP,
        {"field": "displacement", "region": "x1", "components": ["z"], "value": pull},
    ]
    side = _build(tmp_path, "factored", preconditioner, dirichlet)
    assert side.integ._hg_factored_tangent is True
    result = side.m.solve_static(t=1.0)
    assert result.converged
    u_manager = side.m.Displacement.to_numpy().reshape(-1)

    mesh = _warped_block()
    K = host_stiffness(mesh, "stabilised")
    clamp, tip = mesh.point_sets["x0"], mesh.point_sets["x1"]
    fixed = np.concatenate([(3 * clamp[:, None] + np.arange(3)).ravel(), 3 * tip + 2])
    u = np.zeros(3 * mesh.Nnodes)
    u[3 * tip + 2] = pull
    free = np.setdiff1d(np.arange(3 * mesh.Nnodes), fixed)
    u[free] = spla.spsolve(K[free][:, free].tocsc(), -(K[free][:, fixed] @ u[fixed]))
    assert np.abs(u_manager - u).max() <= 1e-8 * pull


def test_total_lagrangian_integrator_refuses_the_factored_tangent(tmp_path):
    """The integrator itself refuses the route whose K_h depends on the element rotation."""
    side = _build(tmp_path, None, "diagonal", formulation="total_lagrangian")
    with pytest.raises(NotImplementedError, match="total-Lagrangian"):
        side.integ.enable_hourglass_factored_tangent()
    assert side.integ._hg_factored_tangent is False


def test_factored_tangent_needs_hourglass_control(tmp_path):
    """An integrator without the bound stabilisation has no factors to apply."""
    raw = elastic_config(tmp_path, "none", [_CLAMP], integration="full")
    with pytest.MonkeyPatch.context() as mp:
        manager = build_elastic_manager(mp, _warped_block(), raw)
    integ = manager.strategy.components.fe_operators["mechanical"].integrator
    with pytest.raises(RuntimeError, match="enable_hourglass_control"):
        integ.enable_hourglass_factored_tangent()
