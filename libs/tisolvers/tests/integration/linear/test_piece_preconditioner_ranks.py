"""The rigid-body coarse space of the pieces of an elastic box on emulated ranks.

Oracles: the preconditioners as dense matrices, column by column, against explicit sums in
NumPy; symmetry and a positive smallest eigenvalue of every admitted combination; the solution
of a clamped elastic box; equal reduced values on every rank, bit for bit; and PCG iteration
counts against block Jacobi.
"""

import numpy as np
import pytest
import taichi as ti
from _helpers.elastic_box import BoxPiece, ElasticBox
from _helpers.fake_ranks import FoldingRankReductions, LockstepWorld
from _helpers.krylov_problems import new_fields
from _helpers.slab_krylov import RecordingReductions, log_bits

from tisolvers.linear import (
    BiCGSTABSolver,
    BlockJacobiCholesky,
    CGPCGSolver,
    DiagonalPreconditioner,
    FGMRESSolver,
    GMRESSolver,
    GMRESSolverFused,
    GMRESSolverFusedV2,
    PieceCoarseSpace,
    PieceDeflatedPreconditioner,
    PreconditionerBase,
    rigid_body_modes,
)
from tisolvers.nonlinear import NewtonKrylov
from tisolvers.utils.collective import (
    CollectiveFailure,
    CollectiveSpace,
    DistributedReductionsUnsupported,
)

SMALL = (5, 2, 2)


class _World(LockstepWorld):
    """Ranks that fold the gathered values themselves and record what they got."""

    def __init__(self, size):
        super().__init__(size)
        self.records = [RecordingReductions(FoldingRankReductions(self, r)) for r in range(size)]

    def reductions(self, rank):
        return self.records[rank]


def _programs(world, setup):
    programs = [setup(world, r) for r in range(world.size)]
    ti.sync()  # materializes the fields
    return programs


def _ranks(ranks, setup):
    """``setup(world, rank)()`` on every rank; the ranks saw the same reduced values.

    The ranks run in threads and Taichi allocates on the main thread, so ``setup`` creates
    every field, without a collective, and returns the program of the rank.
    """
    world = _World(ranks)
    results = world.run(_programs(world, setup))
    logs = [log_bits(record.log) for record in world.records]
    assert all(log == logs[0] for log in logs)
    return results


def _coarse(piece, **kwargs):
    kwargs.setdefault("modes", rigid_body_modes(piece.coords, len(piece.nodes), 3))
    kwargs.setdefault("apply_A", piece.apply)
    kwargs.setdefault("selection", piece.selection)
    return PieceCoarseSpace(
        make_field=piece.field, space=piece.space, rank=piece.rank, exchange=piece, **kwargs
    )


def _base(name, piece):
    blocks = piece.box.diagonal_blocks()[piece.nodes]
    blocks[~piece.owned] = np.nan
    if name == "diagonal":
        diag = piece.field()
        diag.from_numpy(np.ascontiguousarray(np.einsum("nii->ni", blocks)))
        return DiagonalPreconditioner(piece.layout, diag)
    precond = BlockJacobiCholesky(piece.layout)
    precond.set_assembler(lambda m: m.from_numpy(np.ascontiguousarray(blocks)))
    return precond


def _precond(name, piece):
    return PieceDeflatedPreconditioner(
        _base(name, piece), coarse=_coarse(piece), make_field=piece.field
    )


def _dense(piece, precond, z, r):
    """The preconditioner as a matrix, from unit residuals (NaN in every ghost)."""
    n = 3 * piece.box.n_nodes
    out = np.zeros((n, n))
    for j in range(n):
        unit = np.zeros(n)
        unit[j] = 1.0
        r.from_numpy(piece.scatter(unit.reshape(-1, 3)))
        precond.apply(z, r)
        out[:, j] = piece.gather(z).ravel()
    return out


def _close(value, expected, rtol=1e-10):
    assert np.max(np.abs(value - expected)) <= rtol * np.max(np.abs(expected))


def _explicit(name, box, ranks, layers):
    """The same matrix from its definition."""
    n = 3 * box.n_nodes
    free = box.free.ravel()
    matrix = box.csr().toarray()
    world = LockstepWorld(ranks)
    pieces = [BoxPiece(box, world, r, layers) for r in range(ranks)]
    count = np.zeros(box.n_nodes)
    for piece in pieces:
        count[piece.nodes] += 1
    if name == "diagonal":
        p = np.diag(1.0 / np.diag(matrix))
    else:
        p = np.zeros((n, n))
        for a, block in enumerate(box.diagonal_blocks()):
            p[3 * a : 3 * a + 3, 3 * a : 3 * a + 3] = np.linalg.inv(block)
    columns = []
    for piece in pieces:
        modes = np.zeros((box.n_nodes, 3, 6))
        modes[piece.nodes] = rigid_body_modes(piece.coords, len(piece.nodes), 3).reshape(-1, 3, 6)
        columns.append((modes / count[:, None, None]).reshape(n, 6) * free[:, None])
    z = np.concatenate(columns, axis=1)
    q = z @ np.linalg.pinv(z.T @ matrix @ z, rcond=1e-11, hermitian=True) @ z.T
    return p + q


@pytest.mark.parametrize("ranks, layers", [(1, 0), (2, 0), (3, 0), (2, 1)])
@pytest.mark.parametrize("name", ["cholesky", "diagonal"])
def test_the_apply_is_the_explicit_sum_and_is_spd(name, ranks, layers):
    box = ElasticBox(SMALL)

    def program(world, rank):
        piece = BoxPiece(box, world, rank, layers)
        precond, z, r = _precond(name, piece), piece.field(), piece.field()

        def run():
            precond.assemble()
            return _dense(piece, precond, z, r)

        return run

    applied = _ranks(ranks, program)[0]
    _close(applied, _explicit(name, box, ranks, layers))
    # xᵀ P y = yᵀ P x and xᵀ P x > 0 for every x, constrained components included.
    assert np.max(np.abs(applied - applied.T)) <= 1e-12 * np.max(np.abs(applied))
    values = np.linalg.eigvalsh(0.5 * (applied + applied.T))
    assert values[0] > 1e-3 * values[-1] / np.linalg.cond(box.csr().toarray())


def _solve(piece, solver, b, x, precond):
    x.fill(0.0)
    info, iterations, residual = solver.solve(
        b, x, rtol=1e-8, atol=0.0, maxiter=5000, precond=precond
    )
    return info, iterations, np.float64(residual).tobytes()


def _load(box):
    """Unit traction along z on the face opposite to the clamped one, nothing where it is held."""
    load = np.zeros((box.n_nodes, 3))
    load[box.coords[:, 0] == box.dims[0], 2] = 1.0
    return load


@pytest.mark.parametrize("ranks", [1, 2, 3, 4, 8])
def test_pcg_solves_the_box_with_fewer_iterations_than_block_jacobi(ranks):
    box = ElasticBox((9, 6, 6))
    load = _load(box)
    exact = np.linalg.solve(box.csr().toarray(), load.ravel()).reshape(-1, 3)

    def program(world, rank):
        piece = BoxPiece(box, world, rank)
        solver = CGPCGSolver(piece.layout, space=piece.space, use_precond=True)
        solver.set_operator(piece.apply)
        b, x = new_fields(solver, ["b", "x"])
        b.from_numpy(piece.scatter(load))
        jacobi = _base("cholesky", piece)
        coarse = _coarse(piece)
        preconds = {
            "jacobi": jacobi,
            "jacobi+coarse": PieceDeflatedPreconditioner(
                jacobi, coarse=coarse, make_field=piece.field
            ),
        }

        def run():
            jacobi.assemble()
            coarse.assemble()
            return {
                key: (_solve(piece, solver, b, x, precond), piece.gather(x))
                for key, precond in preconds.items()
            }

        return run

    results = _ranks(ranks, program)
    counts = {}
    for key, (triple, _) in results[0].items():
        assert triple[0] == 0, key
        assert all(result[key][0] == triple for result in results), key
        # Relative residual 1e-8 times the condition number of the box, about 1e3.
        np.testing.assert_allclose(results[0][key][1], exact, atol=1e-5 * np.abs(exact).max())
        counts[key] = triple[1]
    # Six modes per piece: the more pieces, the larger the coarse space and the gain.
    assert counts["jacobi+coarse"] < (0.95 if ranks < 4 else 0.7) * counts["jacobi"]


@pytest.mark.parametrize(
    "solver_class",
    [BiCGSTABSolver, GMRESSolver, GMRESSolverFused, GMRESSolverFusedV2, FGMRESSolver],
)
def test_the_other_krylov_solvers_take_the_preconditioner(solver_class):
    """GMRES applies it in place and FGMRES through its masked entry, unlike PCG."""
    box = ElasticBox(SMALL)
    load = _load(box)
    exact = np.linalg.solve(box.csr().toarray(), load.ravel()).reshape(-1, 3)

    def program(world, rank):
        piece = BoxPiece(box, world, rank)
        solver = solver_class(piece.layout, space=piece.space)
        solver.set_operator(piece.apply)
        b, x = new_fields(solver, ["b", "x"])
        b.from_numpy(piece.scatter(load))
        precond = _precond("cholesky", piece)

        def run():
            precond.assemble()
            return _solve(piece, solver, b, x, precond), piece.gather(x)

        return run

    results = _ranks(2, program)
    assert results[0][0][0] == 0 and results[1][0] == results[0][0]
    np.testing.assert_allclose(results[0][1], exact, atol=1e-5 * np.abs(exact).max())


def _errors(ranks, build):
    """The exception of ``build(piece).assemble()`` on every rank."""
    box = ElasticBox(SMALL)

    def program(world, rank):
        precond = build(BoxPiece(box, world, rank))

        def run():
            try:
                precond.assemble()
            except Exception as exc:
                return type(exc), str(exc)
            return None, ""

        return run

    return _ranks(ranks, program)


def _nonsymmetric(piece):
    def apply(y, x):
        piece.apply(y, x)
        shear = np.zeros((3, 3))
        shear[0, 1] = 0.2
        y.from_numpy(y.to_numpy() + (x.to_numpy() * piece.free) @ shear.T * piece.free)

    return _coarse(piece, apply_A=apply)


def _indefinite(piece):
    def apply(y, x):
        piece.apply(y, x)
        y.from_numpy(y.to_numpy() - 10.0 * x.to_numpy())

    return _coarse(piece, apply_A=apply)


@pytest.mark.parametrize("ranks", [1, 2])
def test_an_operator_that_is_not_positive_leaves_the_base(ranks, caplog):
    """No SPD correction exists then: the apply has the bits of block Jacobi, and the next
    positive operator brings the correction back."""
    box = ElasticBox(SMALL)

    def program(world, rank):
        piece = BoxPiece(box, world, rank)
        state = {"shift": -10.0}

        def apply(y, x):
            piece.apply(y, x)
            y.from_numpy(y.to_numpy() + state["shift"] * x.to_numpy())

        base = _base("cholesky", piece)
        coarse = _coarse(piece, apply_A=apply)
        precond = PieceDeflatedPreconditioner(base, coarse=coarse, make_field=piece.field)
        r, y, z = piece.field(), piece.field(), piece.field()
        r.from_numpy(piece.scatter(np.random.default_rng(7).standard_normal((box.n_nodes, 3))))

        def run():
            precond.assemble()
            assert coarse.not_positive and not coarse.ready
            precond.apply(z, r)
            base.apply(y, r)
            np.testing.assert_array_equal(piece.gather(z), piece.gather(y))
            state["shift"] = 0.0
            precond.assemble()
            assert coarse.ready and not coarse.not_positive
            precond.apply(z, r)
            assert np.abs(piece.gather(z) - piece.gather(y)).max() > 0.0

        return run

    with caplog.at_level("WARNING", logger="tisolvers.linear.deflation"):
        _ranks(ranks, program)
    assert "no coarse correction for this operator" in caplog.text


@pytest.mark.parametrize("ranks", [1, 2, 3])
def test_newton_takes_the_preconditioner(ranks):
    """A linear problem: one iteration of ``solve`` and one ``solve_linearized`` give the solution,
    and the coarse space acts on the product Newton solves with."""
    box = ElasticBox(SMALL)
    load = _load(box)
    exact = np.linalg.solve(box.csr().toarray(), load.ravel()).reshape(-1, 3)

    def program(world, rank):
        piece = BoxPiece(box, world, rank)
        newton = NewtonKrylov(
            piece.layout,
            method="cg",
            space=piece.space,
            eta_choice="constant",
            eta_constant=1e-10,
            krylov_maxiter=500,
        )
        coarse = _coarse(piece, apply_A=lambda y, x: newton.jac_vec_product_user(y, x))
        newton.preconditioner = PieceDeflatedPreconditioner(
            _base("cholesky", piece), coarse=coarse, make_field=piece.field
        )
        x, F, b, out = new_fields(newton, ["x", "F", "b", "out"])
        # CG places z at its first preconditioned solve, which a rank's thread may not do.
        inner = newton.linear_solver
        inner.z = inner.build_field("z")
        inner.place_fields(inner.z)
        newton.finalize()
        inner.finalize()
        b.from_numpy(piece.scatter(load))

        def residual():
            piece.apply(F, x)
            F.from_numpy(F.to_numpy() - b.to_numpy())

        newton.set_residual(residual)
        newton.set_jacobian_vector_product(piece.apply)

        def run():
            x.fill(0.0)
            result = newton.solve(x, F, tol=1e-8)
            linear = newton.solve_linearized(x, F, b, out, atol=1e-10)
            assert result["status"] == "converged" and result["iters"] == 1
            assert linear["krylov_info"] == 0 and coarse.ready
            return result["total_krylov_iters"], piece.gather(x), piece.gather(out)

        return run

    results = _ranks(ranks, program)
    assert len({count for count, _, _ in results}) == 1
    # A residual of 1e-10 times the condition number of the box, about 1e3.
    for value in results[0][1:]:
        np.testing.assert_allclose(value, exact, atol=1e-6 * np.abs(exact).max())


def _short_modes(piece):
    modes = rigid_body_modes(piece.coords, len(piece.nodes), 3)
    return _coarse(piece, modes=modes[3:] if piece.rank == 0 else modes)


def _bad_blocks(piece):
    """Deflated block Jacobi whose assembler raises on the last rank."""
    base = _base("cholesky", piece)

    def refuse(_):
        raise ValueError("no blocks here")

    if piece.rank == piece.world.size - 1:
        base.set_assembler(refuse)
    return PieceDeflatedPreconditioner(base, coarse=_coarse(piece), make_field=piece.field)


@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize(
    "build, message",
    [
        (_nonsymmetric, "not symmetric"),
        (_indefinite, "non-positive energy"),
        (_short_modes, "rows"),
        (_bad_blocks, "no blocks here"),
    ],
    ids=[
        "coarse-nonsymmetric",
        "coarse-indefinite",
        "coarse-modes",
        "base",
    ],
)
def test_a_failure_on_one_rank_fails_every_rank(build, message, ranks):
    errors = _errors(ranks, build)
    expected = ValueError if ranks == 1 else CollectiveFailure
    assert all(issubclass(kind, expected) for kind, _ in errors), errors
    assert any(message in text for _, text in errors), errors


@pytest.mark.parametrize(
    "options, message",
    [
        (lambda rank: {"name": ("cholesky", "diagonal")[rank]}, "class of the base"),
        (lambda rank: {"null_tol": (1e-8, 1e-6)[rank]}, "null_tol"),
    ],
    ids=["base", "null_tol"],
)
def test_ranks_with_different_options_are_refused(options, message):
    def build(piece):
        chosen = {"name": "cholesky", "null_tol": 1e-8} | options(piece.rank)
        return PieceDeflatedPreconditioner(
            _base(chosen["name"], piece),
            coarse=_coarse(piece, null_tol=chosen["null_tol"]),
            make_field=piece.field,
        )

    for kind, text in _errors(2, build):
        assert kind is CollectiveFailure and "disagree on " + message in text, text


def test_a_preconditioner_that_was_not_assembled_is_refused():
    piece = BoxPiece(ElasticBox(SMALL), LockstepWorld(1), 0)
    r, z = piece.field(), piece.field()
    precond = _precond("cholesky", piece)
    precond.base.assemble()
    with pytest.raises(RuntimeError, match="assemble"):
        precond.apply(z, r)


def test_ghosts_on_one_rank_need_an_exchange():
    piece = BoxPiece(ElasticBox(SMALL), LockstepWorld(1), 0)
    owned = np.ones(len(piece.nodes), dtype=np.int32)
    owned[-1] = 0
    space = CollectiveSpace(piece.layout, owned, None, dtype=ti.f64)
    modes = rigid_body_modes(piece.coords, len(piece.nodes), 3)
    with pytest.raises(ValueError, match="needs an exchange"):
        PieceCoarseSpace(apply_A=piece.apply, make_field=piece.field, space=space, modes=modes)


def test_a_soft_piece_does_not_hide_the_modes_of_a_stiff_one():
    box = ElasticBox((6, 2, 2))
    box.moduli[box.parts(3) < 2] = 1e-9

    def program(world, rank):
        return _coarse(BoxPiece(box, world, rank)).assemble

    for report in _ranks(3, program):
        assert report["numerical_rank"] == report["kept"] == 18


def test_two_ranks_with_one_number_are_refused():
    def build(piece):
        coarse = _coarse(piece)
        coarse.rank = 0
        return coarse

    for kind, text in _errors(2, build):
        assert kind is CollectiveFailure and "numbered" in text


def test_dependent_and_constrained_modes():
    """Two equal modes count once in the rank; a constrained piece brings no column; with no
    column at all the deflated preconditioner is its base."""
    box = ElasticBox(SMALL)

    def program(world, rank):
        piece = BoxPiece(box, world, rank)
        modes = rigid_body_modes(piece.coords, len(piece.nodes), 3)
        fixed, nothing = piece.field(), piece.field()
        # Every node that rank 0 stores is held, on both ranks.
        held = box.coords[piece.nodes, 0] <= box.coords[box.conn[box.parts(2) == 0], 0].max()
        fixed.from_numpy(np.ascontiguousarray(piece.free * ~held[:, None]))
        nothing.fill(0.0)
        plain = _coarse(piece)
        doubled = _coarse(piece, modes=np.concatenate([modes, modes[:, 1:2]], axis=1))
        partly = _coarse(piece, selection=fixed)
        empty = _coarse(piece, selection=nothing)
        base = _base("cholesky", piece)
        deflated = PieceDeflatedPreconditioner(base, coarse=empty, make_field=piece.field)
        r, y, z = piece.field(), piece.field(), piece.field()
        residual = np.random.default_rng(3).standard_normal((box.n_nodes, 3))
        r.from_numpy(piece.scatter(residual))

        def run():
            plain.assemble()
            report = doubled.assemble()
            assert report["dimension"] == 14 and report["numerical_rank"] == 12
            plain.apply(y, r)
            doubled.apply(z, r)
            _close(piece.gather(z), piece.gather(y), 1e-9)

            assert partly.assemble()["columns_dropped"] == 6
            assert partly.kept == [(1, k) for k in range(6)]

            deflated.assemble()
            assert not empty.ready and empty.kept == []
            deflated.apply(z, r)
            base.apply(y, r)
            np.testing.assert_array_equal(piece.gather(z), piece.gather(y))

        return run

    _ranks(2, program)


def test_a_new_tangent_changes_the_coarse_inverse():
    """Twice the stiffness, half the coarse correction."""
    box = ElasticBox(SMALL)

    def program(world, rank):
        piece = BoxPiece(box, world, rank)
        state = {"factor": 1.0}

        def apply(y, x):
            piece.apply(y, x)
            y.from_numpy(state["factor"] * y.to_numpy())

        coarse = _coarse(piece, apply_A=apply)
        r, z = piece.field(), piece.field()
        r.from_numpy(piece.scatter(np.random.default_rng(5).standard_normal((box.n_nodes, 3))))

        def run():
            out = []
            for factor in (1.0, 2.0):
                state["factor"] = factor
                coarse.assemble()
                coarse.apply(z, r)
                out.append(piece.gather(z))
            _close(out[1], 0.5 * out[0])

        return run

    _ranks(2, program)


@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("sign", [1.0, -1.0], ids=["positive", "negative"])
def test_an_unchanged_operator_keeps_its_coarse_inverse(sign, ranks):
    """The columns meet the operator once per revision, also where it is not positive; the base is
    refreshed at every call."""
    box = ElasticBox(SMALL)

    def program(world, rank):
        piece = BoxPiece(box, world, rank)
        state = {"factor": sign, "revision": 0}

        def apply(y, x):
            piece.apply(y, x)
            y.from_numpy(state["factor"] * y.to_numpy())

        base, coarse = _base("cholesky", piece), _coarse(piece, apply_A=apply)
        refreshed, refresh = [], base.assemble
        base.assemble = lambda: (refreshed.append(1), refresh())
        precond = PieceDeflatedPreconditioner(
            base,
            coarse=coarse,
            make_field=piece.field,
            revision_provider=lambda: state["revision"],
        )
        r, y, z = piece.field(), piece.field(), piece.field()
        r.from_numpy(piece.scatter(np.random.default_rng(5).standard_normal((box.n_nodes, 3))))

        def correction():
            precond.apply(z, r)
            base.apply(y, r)
            return piece.gather(z) - piece.gather(y)

        def run():
            precond.assemble()
            products, first = coarse.A_applications, correction()
            precond.assemble()
            assert coarse.A_applications == products and len(refreshed) == 2
            np.testing.assert_array_equal(correction(), first)
            assert np.any(first) == (sign > 0.0)

            state.update(factor=2.0, revision=1)
            precond.assemble()
            assert coarse.A_applications == 2 * products
            if sign > 0.0:
                _close(correction(), 0.5 * first, 1e-9)
            else:
                assert np.any(correction())

        return run

    _ranks(ranks, program)


def test_a_new_operator_on_one_rank_alone_fails_every_rank():
    """The other rank would leave out the products that this one waits in."""

    def program(world, rank):
        piece = BoxPiece(ElasticBox(SMALL), world, rank)
        revisions = iter([0, rank])
        precond = PieceDeflatedPreconditioner(
            _base("cholesky", piece),
            coarse=_coarse(piece),
            make_field=piece.field,
            revision_provider=lambda: next(revisions),
        )

        def run():
            precond.assemble()
            for message in ("whether the operator is new", ""):  # then there is no revision left
                with pytest.raises(CollectiveFailure, match=message):
                    precond.assemble()

        return run

    _ranks(2, program)


class _Unqualified(PreconditionerBase):
    pass


def test_only_qualified_bases_are_taken():
    piece = BoxPiece(ElasticBox(SMALL), LockstepWorld(1), 0)
    with pytest.raises(DistributedReductionsUnsupported, match="_Unqualified"):
        PieceDeflatedPreconditioner(_Unqualified(), coarse=_coarse(piece), make_field=piece.field)
