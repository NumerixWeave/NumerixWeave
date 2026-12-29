"""The ``hp_multigrid`` fine matrix of two HEX8 blocks joined by cohesive elements.

The assembled CSR is the operator CG applies (bulk plus cohesive) on the free DOFs, for the
dense and the matrix-free cohesive tangent, and its sparsity pattern is the same for a closed,
penetrating, damaged and fully open interface, so the hierarchy is refreshed, not rebuilt. The
block-Jacobi nodal blocks are the diagonal blocks of the same operator. The secant
preconditioner matrix is positive where the softening tangent is indefinite, and a Krylov solve
preconditioned with it gives the point-Jacobi answer.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti
from _helpers.cohesive_dcb import (
    LinearElasticHex8Integrator,
    build_dcb,
    cohesive_params,
    make_constraints,
    make_dcb_body,
    set_dirichlet,
)

from ticonstit.Cohesive import CohesiveLaw
from tifem.bc_loads import BCContext
from tifem.Elements.CohesiveInterface import CohesiveInterface
from tifem.FE_integrators._block_jacobi_assembly import assemble_nodal_diagonal_blocks_3d
from tifem.fe_operators.adapters import MechanicalOperatorPartial
from tifem.fe_operators.tangent_csr import assemble_global_tangent_csr
from tifem.Mesh.DomainManager import DomainManager
from tifem.Ref_elements.face_elements import FaceQuad4
from tifem.Sim_managers.factories.component_factory import _wire_hp_multigrid_preconditioner
from tisolvers.linear import LayoutSpec

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

#: Rigid displacement of the top block. The normal onset opening is 3e-7 m and the final
#: opening about 2e-5 m, so "damaged" softens in mixed mode and "open" is fully damaged.
JUMPS = {
    "closed": (0.0, 0.0, 0.0),
    "penetrating": (0.0, 0.0, -1.0e-7),
    "damaged": (1.0e-6, 0.5e-6, 2.0e-6),
    "open": (0.0, 0.0, 1.0e-3),
}


def _domain_manager(icon, nnodes):
    zeros = np.zeros(icon.shape[0], dtype=np.int32)
    dm = DomainManager(
        conn_per_type={0: icon.astype(np.int32)},
        etype_id=zeros,
        mat_id=zeros,
        phys_id=zeros,
        centroids=None,
        enable_permutation=False,
        enable_morton_sort=False,
        min_domain_size=1,
        nnodes=nnodes,
    )
    dm.build_domains()
    return dm


def _rig(tangent, matrix="consistent"):
    """Two bonded blocks with the production preconditioner wiring on the real operator.

    ``matrix`` is the operator's ``preconditioner_matrix``.
    """
    geom = build_dcb(nx=1, nz=1, na=1, nb=2, L=0.03, width=0.01, h=0.01, a0=0.01)
    sim = make_dcb_body(geom, with_cohesive=False)["sim"]
    conn = geom["coh_conn"]
    law = CohesiveLaw(params=cohesive_params(), law_kind="bilinear")
    coh = CohesiveInterface(conn.shape[0], face=FaceQuad4(rule="gauss"), law=law, tangent=tangent)
    coh.set_connectivity(conn)
    sim.cohesive_element = coh
    op = MechanicalOperatorPartial(
        sim, LinearElasticHex8Integrator(sim), formulation="small_strain"
    )
    sim.Ktangent = op.integrator.Ktangent
    assert op.preconditioner_matrix == "secant"  # the default with a cohesive interface
    op.preconditioner_matrix = matrix

    # The clamped end holds cohesive nodes too; one interface node is held in z only.
    U_bc = np.full((sim.Nnodes, 3), np.nan)
    U_bc[np.isclose(geom["X"][:, 0], geom["L"])] = 0.0
    U_bc[conn[0, 0], 2] = 0.0
    constraints = make_constraints(sim)
    set_dirichlet(constraints, U_bc)

    mesh = SimpleNamespace(
        XYZnp=geom["X"], domain_manager=_domain_manager(geom["icon"], sim.Nnodes)
    )
    options = SimpleNamespace(
        theta=0.08, smoother_steps=2, max_coarse=8, num_levels=10, near_nullspace=True
    )
    mechanical = SimpleNamespace(preconditioner="hp_multigrid", hp_multigrid=options)
    layout = LayoutSpec(ndim=1, dims=(sim.Nnodes,), kind="vector", vec_dim=3)
    solvers = SimpleNamespace(
        preconditioner="hp_multigrid_pending",
        nonlinear=SimpleNamespace(preconditioner=None),
        layouts={"mechanical": layout},
    )
    _wire_hp_multigrid_preconditioner(
        config=SimpleNamespace(solver=SimpleNamespace(mechanical=mechanical)),
        sim=sim,
        mesh=mesh,
        solvers=solvers,
        bc_context=BCContext(constraints=constraints, loads=None, field_constraints=None),
        fe_operators={"mechanical": op},
    )
    return SimpleNamespace(
        sim=sim,
        op=op,
        coh=coh,
        mesh=mesh,
        top=np.repeat(geom["top_arm"], 3),
        free=~np.isfinite(U_bc).reshape(-1),
        precond=solvers.preconditioner,
    )


def _set_state(rig, name):
    """Move the top block, assemble the tangent there, then commit the damage of that opening."""
    U = np.zeros((rig.sim.Nnodes, 3))
    U[rig.top.reshape(-1, 3)[:, 0]] = JUMPS[name]
    rig.sim.Displacement.from_numpy(U)
    rig.op.update_operator(state=None)
    rig.op.commit_step(rig.sim)


def _apply_operator(rig, v):
    x = ti.Vector.field(3, dtype=ti.f64, shape=rig.sim.Nnodes)
    y = ti.Vector.field(3, dtype=ti.f64, shape=rig.sim.Nnodes)
    x.from_numpy(v.reshape(-1, 3))
    rig.op.apply_A(x, rig.sim, y)
    return y.to_numpy().reshape(-1)


@pytest.mark.parametrize("tangent", ["assembled", "matrix_free"])
def test_csr_is_the_operator_on_the_free_dofs(tangent):
    rig = _rig(tangent)
    rng = np.random.default_rng(11)
    for name in JUMPS:
        _set_state(rig, name)
        A = rig.precond._csr_provider()
        v = np.where(rig.free, rng.standard_normal(rig.free.size), 0.0)
        expected = _apply_operator(rig, v)[rig.free]
        actual = (A @ v)[rig.free]
        assert np.isfinite(expected).all() and np.isfinite(actual).all()
        np.testing.assert_allclose(
            actual, expected, rtol=1e-10, atol=1e-10 * np.abs(expected).max(), err_msg=name
        )
        assert abs(A - A.T).max() <= 1e-12 * abs(A).max()

        # Held DOFs are identity rows and columns, without stored couplings.
        held = np.flatnonzero(~rig.free)
        assert np.all(np.diff(A.indptr)[held] == 1)
        assert np.all(np.diff(A.tocsc().indptr)[held] == 1)
        np.testing.assert_array_equal(A.diagonal()[held], 1.0)

        # Only the cohesive elements couple the two blocks.
        coupling = A[np.flatnonzero(rig.top & rig.free)][:, np.flatnonzero(~rig.top & rig.free)]
        assert (coupling.count_nonzero() > 0) == (name != "open")


@pytest.mark.parametrize("tangent", ["assembled", "matrix_free"])
def test_pattern_is_fixed_and_the_hierarchy_is_refreshed(tangent):
    rig = _rig(tangent)
    matrices = {}
    revision = rig.op.tangent_revision
    for name in JUMPS:
        _set_state(rig, name)
        # A cohesive run has no small-strain skip: every update is a new tangent revision.
        assert rig.op.tangent_revision == revision + 1
        revision = rig.op.tangent_revision
        matrices[name] = rig.precond._csr_provider()
        rig.precond.assemble()

    damage = rig.coh.damage.to_numpy()
    np.testing.assert_array_equal(damage, 1.0)
    # The states differ in which entries are zero, so a pattern of nonzeros would change.
    nonzeros = {name: A.count_nonzero() for name, A in matrices.items()}
    assert nonzeros["damaged"] > nonzeros["closed"] > nonzeros["open"]

    reference = matrices["closed"]
    for name, A in matrices.items():
        np.testing.assert_array_equal(A.indptr, reference.indptr, err_msg=name)
        np.testing.assert_array_equal(A.indices, reference.indices, err_msg=name)

    precond = rig.precond
    assert (precond.n_builds, precond.n_refreshes, precond.n_skipped) == (1, len(JUMPS) - 1, 0)


def test_interface_blocks_must_match_their_connectivity():
    rig = _rig("assembled")
    _set_state(rig, "closed")
    blocks, conn = rig.op.cohesive_element_tangents()
    with pytest.raises(ValueError, match="interface blocks"):
        assemble_global_tangent_csr(
            rig.sim.Ktangent.to_numpy(),
            rig.mesh.domain_manager,
            rig.sim.Nnodes,
            3,
            interface=(blocks, conn[:, :4]),
        )


@pytest.mark.parametrize("tangent", ["assembled", "matrix_free"])
def test_block_jacobi_blocks_include_the_cohesive_tangent(tangent):
    """The operator's nodal 3x3 blocks are the diagonal blocks of the operator CG applies."""
    rig = _rig(tangent)
    integrator = rig.op.integrator

    def bulk_blocks(D):
        assemble_nodal_diagonal_blocks_3d(integrator.Ktangent, rig.sim.ICON, integrator.NELM, 8, D)

    # The test integrator has no block scatter of its own; give it the production kernel.
    integrator.assemble_block_jacobi = bulk_blocks
    n = 3 * rig.sim.Nnodes
    for name in ("closed", "damaged"):
        _set_state(rig, name)
        A = np.stack([_apply_operator(rig, np.eye(n)[j]) for j in range(n)], axis=1)
        D = ti.Matrix.field(3, 3, dtype=ti.f64, shape=rig.sim.Nnodes)
        D.fill(0.0)
        rig.op.assemble_block_jacobi(D)
        expected = np.stack([A[3 * a : 3 * a + 3, 3 * a : 3 * a + 3] for a in range(n // 3)])
        np.testing.assert_allclose(
            D.to_numpy(), expected, rtol=1e-10, atol=1e-10 * np.abs(expected).max(), err_msg=name
        )


def _softening_state(rig):
    """The top block moved into softening with nothing committed: the loading branch."""
    U = np.zeros((rig.sim.Nnodes, 3))
    U[rig.top.reshape(-1, 3)[:, 0]] = JUMPS["damaged"]
    rig.sim.Displacement.from_numpy(U)
    rig.op.update_operator(state=None)


def _interface_matrix(rig, parts):
    blocks, conn = parts
    n = 3 * rig.sim.Nnodes
    A = np.zeros((n, n))
    dofs = (3 * conn[:, :, None] + np.arange(3)).reshape(conn.shape[0], -1)
    for e in range(conn.shape[0]):
        A[np.ix_(dofs[e], dofs[e])] += blocks[e]
    return A


@pytest.mark.parametrize("tangent", ["assembled", "matrix_free"])
def test_secant_interface_matrix_is_positive_where_the_tangent_softens(tangent):
    rig = _rig(tangent, matrix="secant")
    _set_state(rig, "closed")  # commits nothing: damage stays 0
    _softening_state(rig)
    consistent = _interface_matrix(rig, rig.op.cohesive_element_tangents())
    (secant_part,) = rig.op.preconditioner_interface_parts()
    secant = _interface_matrix(rig, secant_part)
    scale = np.abs(consistent).max()
    w_consistent = np.linalg.eigvalsh(consistent)
    w_secant = np.linalg.eigvalsh(secant)
    assert w_consistent.min() < -1e-6 * scale  # softening: indefinite
    assert w_secant.min() > -1e-10 * scale  # secant: positive semi-definite
    np.testing.assert_allclose(secant, secant.T, rtol=0, atol=1e-12 * scale)


@pytest.mark.parametrize("matrix", ["consistent", "secant"])
def test_multigrid_on_the_softening_tangent_gives_the_point_jacobi_answer(matrix):
    """The preconditioner changes the iterations, never the solution of the consistent system."""
    import scipy.sparse.linalg as spla

    rig = _rig("assembled", matrix=matrix)
    _softening_state(rig)
    free = rig.free
    n = free.size
    rng = np.random.default_rng(5)
    b = np.where(free, rng.standard_normal(n), 0.0)

    def A(v):
        out = _apply_operator(rig, np.where(free, v, 0.0))
        return np.where(free, out, v)

    diag = np.where(free, rig.sim.GlobalDiag.to_numpy().reshape(-1), 1.0)
    x = ti.Vector.field(3, dtype=ti.f64, shape=rig.sim.Nnodes)
    y = ti.Vector.field(3, dtype=ti.f64, shape=rig.sim.Nnodes)
    rig.precond.assemble()

    def amg(v):
        x.from_numpy(v.reshape(-1, 3))
        rig.precond.apply(y, x)
        return y.to_numpy().reshape(-1)

    solutions = {}
    for name, M in (("diagonal", lambda v: v / diag), ("hp_multigrid", amg)):
        sol, info = spla.gmres(
            spla.LinearOperator((n, n), matvec=A),
            b,
            M=spla.LinearOperator((n, n), matvec=M),
            rtol=1e-13,
            restart=200,
            maxiter=50,
        )
        assert info == 0, name
        solutions[name] = sol
    np.testing.assert_allclose(
        solutions["hp_multigrid"],
        solutions["diagonal"],
        rtol=1e-8,
        atol=1e-8 * np.abs(solutions["diagonal"]).max(),
    )


@pytest.mark.parametrize("tangent", ["assembled", "matrix_free"])
def test_secant_block_jacobi_blocks_are_the_secant_matrix_blocks(tangent):
    rig = _rig(tangent, matrix="secant")
    integrator = rig.op.integrator

    def bulk_blocks(D):
        assemble_nodal_diagonal_blocks_3d(integrator.Ktangent, rig.sim.ICON, integrator.NELM, 8, D)

    integrator.assemble_block_jacobi = bulk_blocks
    _softening_state(rig)
    D = ti.Matrix.field(3, 3, dtype=ti.f64, shape=rig.sim.Nnodes)
    D.fill(0.0)
    rig.op.assemble_block_jacobi(D)
    A = rig.precond._csr_provider().toarray()
    free_nodes = np.flatnonzero(rig.free.reshape(-1, 3).all(axis=1))
    expected = np.stack([A[3 * a : 3 * a + 3, 3 * a : 3 * a + 3] for a in free_nodes])
    np.testing.assert_allclose(
        D.to_numpy()[free_nodes], expected, rtol=1e-10, atol=1e-10 * np.abs(expected).max()
    )
