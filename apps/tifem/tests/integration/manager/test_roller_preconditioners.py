"""Block Jacobi and hp_multigrid beside rigid rollers.

The nodal blocks and the assembled fine matrix carry the roller tangent (against the
matrix-free operator on unit vectors, both mechanical operators), a change of the contact set
refreshes both, and a three-point bending deck reaches the point-Jacobi solution with each of
them, under time stepping and under arc-length path following.
"""

import numpy as np
import pytest
import taichi as ti
from _helpers.roller_decks import (
    build_manager,
    deck,
    elastic,
    every,
    fixed,
    graded_mesh,
    mechanical,
    near,
    ramp,
    roller,
    rollers_of,
    sim_of,
)

R = 3.0
PENALTY = 1.0e3

_ROUTES = {
    "single": ([elastic(0, [1, 2], 1000.0)], "MechanicalOperatorPartial"),
    "grouped": (
        [elastic(0, [1], 1000.0), elastic(1, [2], 1500.0, nu=0.25)],
        "GroupedMechanicalOperator",
    ),
}


def _set_preconditioner(raw, name):
    mech = raw["solver"]["mechanical"]
    mech["preconditioner"] = name
    if name == "hp_multigrid":
        # The V-cycle pairs with a flexible Krylov method; of the roller list that is FGMRES.
        mech["hp_multigrid"] = {}
        mech["linear_solver"] = "fgmres"


def _block():
    """``2 x 1 x 1`` unit-cube block; regions 1 (x < 1) and 2 (x > 1)."""
    return graded_mesh(
        np.arange(3, dtype=float),
        [0.0, 1.0],
        [0.0, 1.0],
        {"bottom": near(2, 0.0), "top": near(2, 1.0)},
        regions=lambda c: np.where(c[:, 0] < 1.0, 1, 2),
    )


def _block_manager(tmp_path, monkeypatch, route, preconditioner):
    materials, operator_name = _ROUTES[route]
    nose = roller(
        "nose",
        "top",
        axis=(0.6, 0.8, 0.0),  # skew, so the normal couples x and y
        radius=R,
        center=(1.0, 0.5, 1.0 + R + 0.5),
        penalty=PENALTY,
        travel=(0.0, 0.0, -1.0),
    )
    raw = deck(tmp_path, rollers=[nose], dirichlet=[fixed("bottom", ("z",))], materials=materials)
    _set_preconditioner(raw, preconditioner)
    manager = build_manager(monkeypatch, _block(), raw)
    assert type(mechanical(manager)).__name__ == operator_name
    manager.strategy.initialize()
    return manager


def _press(manager, amp, seed=3):
    """Set a displacement and the nose amplitude, then assemble the tangent there."""
    sim = sim_of(manager)
    rng = np.random.default_rng(seed)
    sim.Displacement.from_numpy(1.0e-3 * rng.standard_normal((int(sim.Nnodes), 3)))
    rollers_of(manager).amp.from_numpy(np.array([amp]))
    assemble_tangent, eval_residual, _ = manager.strategy._newton_callbacks(None)
    eval_residual()
    assemble_tangent()


def _dense_operator(manager):
    """The matrix-free ``apply_A`` on every unit vector, full space, node-major columns."""
    sim = sim_of(manager)
    op = mechanical(manager)
    n = 3 * int(sim.Nnodes)
    x = ti.Vector.field(3, sim.Force.dtype, shape=sim.Force.shape)
    y = ti.Vector.field(3, sim.Force.dtype, shape=sim.Force.shape)
    A = np.zeros((n, n))
    for j in range(n):
        e = np.zeros(n)
        e[j] = 1.0
        x.from_numpy(e.reshape(-1, 3))
        y.fill(0.0)
        op.apply_A(x, sim, y)
        A[:, j] = y.to_numpy().reshape(-1)
    return A


def _free(manager):
    sim = sim_of(manager)
    free = np.ones((int(sim.Nnodes), 3), dtype=bool)
    mask = manager.components.bc_context.constraints.mask.to_numpy()
    free &= np.asarray(mask).reshape(-1, 3) == 0
    return free.reshape(-1)


def _contact_dofs(manager):
    nodes = np.unique(rollers_of(manager).cand_node.to_numpy())
    return (3 * nodes[:, None] + np.arange(3)).reshape(-1)


@pytest.mark.parametrize("route", list(_ROUTES))
def test_multigrid_matrix_is_the_operator_with_rollers_in_contact(
    fresh_taichi_cpu_runtime_per_test, tmp_path, monkeypatch, route
):
    manager = _block_manager(tmp_path, monkeypatch, route, "hp_multigrid")
    precond = manager.components.solvers.preconditioner
    _press(manager, 0.05)
    assert rollers_of(manager).diagnostics()["n_active"][0] >= 2

    A_mf = _dense_operator(manager)
    A = precond._csr_provider().toarray()
    free = _free(manager)
    np.testing.assert_allclose(
        A[np.ix_(free, free)],
        A_mf[np.ix_(free, free)],
        rtol=1e-10,
        atol=1e-10 * np.abs(A_mf).max(),
    )
    # The roller term is really there, as full 3x3 blocks on the contact nodes.
    blocks, conn = mechanical(manager).load_tangent_node_blocks()
    assert conn.shape == (blocks.shape[0], 1)
    assert np.abs(blocks).max() > 0.1 * PENALTY * 0.5


@pytest.mark.parametrize("route", list(_ROUTES))
def test_block_jacobi_blocks_are_the_operator_blocks_with_rollers_in_contact(
    fresh_taichi_cpu_runtime_per_test, tmp_path, monkeypatch, route
):
    manager = _block_manager(tmp_path, monkeypatch, route, "block_jacobi")
    sim = sim_of(manager)
    op = mechanical(manager)
    _press(manager, 0.05)

    A_mf = _dense_operator(manager)
    D = ti.Matrix.field(3, 3, ti.f64, shape=(int(sim.Nnodes),))
    D.fill(0.0)
    op.assemble_block_jacobi(D)
    blocks = D.to_numpy()
    expected = np.stack([A_mf[3 * a : 3 * a + 3, 3 * a : 3 * a + 3] for a in range(sim.Nnodes)])
    np.testing.assert_allclose(blocks, expected, rtol=1e-10, atol=1e-10 * np.abs(expected).max())

    # The contact nodes' blocks carry the skew normal: x-y coupling beyond the bulk's.
    contact = np.unique(rollers_of(manager).cand_node.to_numpy())
    rollers = rollers_of(manager)
    rollers.amp.from_numpy(np.array([-0.05]))  # lift off
    _, eval_residual, _ = manager.strategy._newton_callbacks(None)
    eval_residual()
    op.update_operator(None)
    D.fill(0.0)
    op.assemble_block_jacobi(D)
    lifted = D.to_numpy()
    assert np.abs(blocks[contact] - lifted[contact]).max() > 0.1 * PENALTY * 0.5


def test_contact_set_change_refreshes_both_preconditioners(
    fresh_taichi_cpu_runtime_per_test, tmp_path, monkeypatch
):
    """Lift-off and new contact are new tangent revisions: the multigrid refreshes its numbers
    over a fixed pattern (no new setup) and block Jacobi reassembles its inverse blocks."""
    manager = _block_manager(tmp_path, monkeypatch, "single", "hp_multigrid")
    op = mechanical(manager)
    precond = manager.components.solvers.preconditioner
    free = _free(manager)
    contact = _contact_dofs(manager)
    matrices = []
    for amp in (0.05, -0.05, 0.08):
        revision = op.tangent_revision
        _press(manager, amp)
        assert op.tangent_revision > revision
        precond.assemble()
        A = precond._csr_provider()
        np.testing.assert_allclose(
            A.toarray()[np.ix_(free, free)],
            _dense_operator(manager)[np.ix_(free, free)],
            rtol=1e-10,
            atol=1e-10 * abs(A).max(),
        )
        matrices.append(A)
    assert precond.n_builds == 1
    assert precond.n_refreshes == 2
    for A in matrices[1:]:
        np.testing.assert_array_equal(A.indptr, matrices[0].indptr)
        np.testing.assert_array_equal(A.indices, matrices[0].indices)
    # In contact, lifted off, in contact again: the contact rows change each time.
    rows = [A.toarray()[np.ix_(contact, contact)] for A in matrices]
    assert np.abs(rows[0] - rows[1]).max() > 0.1 * PENALTY * 0.5
    assert np.abs(rows[2] - rows[1]).max() > 0.1 * PENALTY * 0.5

    # Block Jacobi on the same deck: its stored inverse follows the contact set.
    manager = _block_manager(tmp_path / "bj", monkeypatch, "single", "block_jacobi")
    precond = manager.components.solvers.preconditioner
    inverses = []
    for amp in (0.05, -0.05):
        _press(manager, amp)
        precond.assemble()
        inverses.append(precond.M.to_numpy())
    nodes = np.unique(rollers_of(manager).cand_node.to_numpy())
    assert not np.allclose(inverses[0][nodes], inverses[1][nodes], rtol=1e-3)


# --------------------------------------------------------------------- three-point bending

SPAN, DEPTH, WIDTH, HE = 4.0, 1.0, 0.5, 1.0 / 6.0
STROKE = 2.0e-3


def _beam():
    """384 HEX8: span 4, overhang 4 elements on each side, 6 through the depth, 2 across."""
    half = 0.5 * SPAN + 4 * HE
    xs = np.linspace(-half, half, round(2 * half / HE) + 1)
    return graded_mesh(
        xs,
        np.linspace(0.0, WIDTH, 3),
        np.linspace(-0.5 * DEPTH, 0.5 * DEPTH, round(DEPTH / HE) + 1),
        {
            "top": near(2, 0.5 * DEPTH),
            "bottom": near(2, -0.5 * DEPTH),
            "midwidth": near(1, 0.5 * WIDTH),
            "pin": every(near(0, 0.0), near(2, 0.0)),
        },
    )


def _beam_deck(tmp_path, preconditioner, *, path):
    r, gap = 0.5, 0.0
    nose = roller(
        "nose",
        "top",
        axis=(0.0, 1.0, 0.0),
        radius=r,
        center=(0.0, 0.5 * WIDTH, 0.5 * DEPTH + r + gap),
        penalty=1.0e5,
        travel=(0.0, 0.0, -STROKE),
        amplitude=None if path else ramp(0.0, 1.0),
    )
    supports = [
        roller(
            name,
            "bottom",
            axis=(0.0, 1.0, 0.0),
            radius=r,
            center=(x, 0.5 * WIDTH, -0.5 * DEPTH - r - gap),
            penalty=1.0e5,
        )
        for name, x in (("support_left", -0.5 * SPAN), ("support_right", 0.5 * SPAN))
    ]
    raw = deck(
        tmp_path,
        rollers=[nose, *supports],
        dirichlet=[fixed("midwidth", ("y",)), fixed("pin", ("x",))],
        materials=[elastic(0, [0], 1000.0, 0.3)],
        n_steps=2,
        dt=0.5,
        # Time stepping: 1e-10 stops Newton after two iterations (||F|| 5.1 -> 6.4e-4 ->
        # 6.7e-11). At 1e-11 a third one ran with an absolute Krylov target eta ||F|| ~ 7e-23,
        # the round-off floor of the GMRES residual: whether it got there in ~480 products or
        # ran to krylov_maxiter (4000) depended on the order of the threaded reductions.
        rtol=1.0e-11 if path else 1.0e-10,
    )
    mech = raw["solver"]["mechanical"]
    mech.update(nk_krylov_restart=30, nk_eta_constant=1.0e-12)
    _set_preconditioner(raw, preconditioner)
    if path:
        raw["solver"]["path"] = "arc_length"
        raw["solver"]["arc_length"] = {
            "dlam0": 0.25,
            "max_steps": 3,
            "lam_max": 1.0,
            "control": {"type": "spherical"},
            "predictor": "secant",
            "step_control": "iterations",
            "krylov_rtol": 1.0e-12,
            "krylov_maxiter": 4000,
            "tol_constraint": 1.0e-12,
        }
    return raw


def _bend(tmp_path, monkeypatch, preconditioner, *, path):
    """Points and tangent products of the bend; on the time-stepping route also the exit flag
    of every Newton inner solve."""
    from tisolvers.nonlinear.newton_krylov import NewtonKrylov

    inner = []
    newton_step = NewtonKrylov.step

    def recorded_step(self, *args, **kwargs):
        record = newton_step(self, *args, **kwargs)
        inner.append(int(record["krylov_info"]))
        return record

    out = tmp_path / preconditioner
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(NewtonKrylov, "step", recorded_step)
        manager = build_manager(monkeypatch, _beam(), _beam_deck(out, preconditioner, path=path))
        strategy = manager.strategy
        strategy.initialize()
        points = []
        for step in range(3 if path else 2):
            result = strategy._advance_execution_step(step)
            assert result.converged, (preconditioner, step)
            u = np.asarray(sim_of(manager).Displacement.to_numpy(), dtype=np.float64).copy()
            points.append((float(result.metadata["lam"]) if path else None, u))
    products = int(mechanical(manager).stats()["n_matvec_evals"])
    assert rollers_of(manager).diagnostics()["n_active"].min() >= 1
    if not path:
        # Every Newton inner solve reached its target: no product count includes a GMRES
        # run to its cap at the round-off floor, the source of the earlier flaky counts.
        assert inner and not any(inner), (preconditioner, inner)
    return points, products


#: Largest share of the point-Jacobi tangent products (operator matvecs) each preconditioner
#: may use. The counts are deterministic: measured on CPU f64, 2026-12-20, identical in six
#: runs with the default thread count (two processes at once) and in single-thread runs.
#: Time stepping: point Jacobi 1802, block Jacobi 1616, hp_multigrid 128. Arc length: 5033,
#: 4785, 352. Block Jacobi gains little on an isotropic beam, where the nodal blocks are close
#: to diagonal; the bound only keeps it from doing worse than point Jacobi.
_FACTORS = {"hp_multigrid": 0.15, "block_jacobi": 1.0}


@pytest.mark.parametrize("path", [False, True], ids=["time_stepping", "arc_length"])
def test_three_point_bending_with_each_admitted_preconditioner(
    fresh_taichi_cpu_runtime_per_test, tmp_path, monkeypatch, path
):
    reference, diagonal_products = _bend(tmp_path, monkeypatch, "diagonal", path=path)
    for name, factor in _FACTORS.items():
        points, products = _bend(tmp_path, monkeypatch, name, path=path)
        for (lam, u), (lam_ref, u_ref) in zip(points, reference, strict=True):
            if path:
                assert lam == pytest.approx(lam_ref, rel=1e-8)
            np.testing.assert_allclose(u, u_ref, rtol=1e-8, atol=1e-8 * np.abs(u_ref).max())
        assert products <= factor * diagonal_products, (name, products, diagonal_products)


def test_secant_matrix_keeps_only_the_positive_roller_part(
    fresh_taichi_cpu_runtime_per_test, tmp_path, monkeypatch
):
    """Under ``preconditioner_matrix = "secant"`` the roller blocks are ``k n n^T``: positive
    semi-definite, where the consistent ones carry the negative sliding term."""
    manager = _block_manager(tmp_path, monkeypatch, "single", "hp_multigrid")
    op = mechanical(manager)
    assert op.preconditioner_matrix == "consistent"  # no cohesive interface
    op.preconditioner_matrix = "secant"
    _press(manager, 0.05)
    secant, _ = op.load_tangent_node_blocks()
    op.preconditioner_matrix = "consistent"
    consistent, _ = op.load_tangent_node_blocks()
    active = np.abs(secant).max(axis=(1, 2)) > 0.0
    assert active.sum() >= 2
    w_secant = np.linalg.eigvalsh(secant[active])
    w_consistent = np.linalg.eigvalsh(consistent[active])
    scale = np.abs(secant).max()
    assert w_secant.min() > -1e-12 * scale
    assert w_consistent.min() < 0.0  # the sliding term of a penetrating node
    # Rank one along the normal, and the same normal stiffness in both forms.
    assert np.all(np.sort(w_secant, axis=1)[:, :2] < 1e-12 * scale)
    np.testing.assert_allclose(
        np.trace(secant[active], axis1=1, axis2=2) - np.trace(consistent[active], axis1=1, axis2=2),
        -np.sort(w_consistent, axis=1)[:, 0],
        rtol=1e-8,
    )
