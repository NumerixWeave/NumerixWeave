"""Which solvers and preconditioners take a ``CollectiveSpace``, and how they refuse.

``ScalingReductions(2)`` stands in for two identical ranks: every sum doubles, so a solve
still runs and converges, and every refusal that must come before a collective is seen
without a second rank.
"""

import inspect
import zlib

import numpy as np
import pytest
import taichi as ti
from _helpers.fake_ranks import ScalingReductions
from _helpers.krylov_problems import new_fields

import tisolvers.linear as linear
from tisolvers.linear import (
    BiCGSTABSolver,
    BlockJacobiCholesky,
    BlockJacobiPreconditioner,
    CGPCGSolver,
    DiagonalPreconditioner,
    FGMRESSolver,
    GMRESSolver,
    GMRESSolverFused,
    GMRESSolverFusedV2,
    IdentityPreconditioner,
    LayoutSpec,
    MINRESSolver,
    PreconditionerBase,
    SymmetricallyScaledPreconditioner,
)
from tisolvers.linear.base import (
    QUALIFIED_DISTRIBUTED_PRECONDITIONERS,
    has_collective_apply,
    has_pointwise_apply,
)
from tisolvers.utils.collective import (
    CollectiveFailure,
    CollectiveSpace,
    DistributedReductionsUnsupported,
)

SCALAR = LayoutSpec(ndim=2, dims=(12, 10), kind="scalar")
VECTOR = LayoutSpec(ndim=2, dims=(6, 5), kind="vector", vec_dim=3)


def _space(layout=SCALAR, world=2, **kw):
    provider = ScalingReductions(world) if world > 1 else None
    return CollectiveSpace(layout, None, provider, **kw)


# ---------------------------------------------------------------------------
# Recurrence backend selection.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cls", [CGPCGSolver, BiCGSTABSolver], ids=lambda c: c.__name__)
@pytest.mark.parametrize("world", [1, 2])
def test_auto_selects_the_host_recurrence_with_a_space(cls, world):
    solver = cls(SCALAR, space=_space(world=world))
    assert solver.recurrence_backend == "host"
    assert solver.reductions.world_size() == world


def _allocation_state():
    """Open field builders and SNode trees of the Taichi program."""
    runtime = ti.lang.impl.get_runtime()
    return len(runtime.unfinalized_fields_builder), runtime.prog.get_snode_tree_size()


@pytest.mark.parametrize("cls", [CGPCGSolver, BiCGSTABSolver], ids=lambda c: c.__name__)
def test_device_recurrence_with_a_one_rank_space_is_refused_before_allocating(cls):
    space = _space(world=1)
    before = _allocation_state()
    with pytest.raises(DistributedReductionsUnsupported, match="device recurrence"):
        cls(SCALAR, space=space, recurrence_backend="device")
    assert _allocation_state() == before


@pytest.mark.parametrize("cls", [CGPCGSolver, BiCGSTABSolver], ids=lambda c: c.__name__)
def test_device_recurrence_with_a_distributed_space_is_refused_at_the_solve(cls):
    """On more than one rank the refusal waits for the solve's agreement, so every rank
    raises it; the solver places the host recurrence meanwhile."""
    solver = cls(SCALAR, space=_space(), recurrence_backend="device")
    assert solver.recurrence_backend == "host"
    b, x = new_fields(solver, ["b", "x"])
    solver.set_operator(lambda y, v: y.copy_from(v))
    with pytest.raises(DistributedReductionsUnsupported, match="device recurrence"):
        solver.solve(b, x)


GMRES_CLASSES = [GMRESSolver, GMRESSolverFused, GMRESSolverFusedV2]


@pytest.mark.parametrize("world", [1, 2])
@pytest.mark.parametrize("request_", ["auto", "host"])
@pytest.mark.parametrize("cls", GMRES_CLASSES, ids=lambda c: c.__name__)
def test_gmres_selects_the_host_small_solve_with_a_space(cls, world, request_):
    """``"auto"`` is pinned to the host small solve on a space, whatever Taichi offers."""
    solver = cls(SCALAR, space=_space(world=world), small_solve_backend=request_)
    assert solver.small_solve_backend == "host"
    assert solver.reductions.world_size() == world


@pytest.mark.parametrize("cls", GMRES_CLASSES, ids=lambda c: c.__name__)
def test_gmres_class_defaults_select_the_host_small_solve_with_a_space(cls):
    assert cls(SCALAR, space=_space()).small_solve_backend == "host"


def _no_device_small_solve(monkeypatch):
    monkeypatch.setattr(ti, "nw", None, raising=False)


def test_gmres_device_small_solve_is_taken_with_a_space_where_supported():
    try:
        GMRESSolver(SCALAR, small_solve_backend="device")
    except ValueError:
        pytest.skip("this Taichi has no device GMRES small solve")
    for world in (1, 2):
        solver = GMRESSolver(SCALAR, space=_space(world=world), small_solve_backend="device")
        assert solver.small_solve_backend == "device"
        assert solver._deferred_error is None


def test_unsupported_device_small_solve_with_a_one_rank_space_is_refused_before_allocating(
    monkeypatch,
):
    _no_device_small_solve(monkeypatch)
    space = _space(world=1)
    before = _allocation_state()
    with pytest.raises(ValueError, match="device GMRES requires"):
        GMRESSolverFusedV2(SCALAR, space=space, small_solve_backend="device")
    assert _allocation_state() == before


def test_unsupported_device_small_solve_with_a_distributed_space_fails_at_the_solve(
    monkeypatch,
):
    """On more than one rank the error waits for the solve's agreement, so every rank
    raises it; the solver places the host small solve meanwhile."""
    _no_device_small_solve(monkeypatch)
    solver = GMRESSolverFused(SCALAR, space=_space(), small_solve_backend="device")
    assert solver.small_solve_backend == "host"
    b, x = new_fields(solver, ["b", "x"])
    solver.set_operator(lambda y, v: y.copy_from(v))
    with pytest.raises(CollectiveFailure, match="device GMRES requires"):
        solver.solve(b, x)


@pytest.mark.parametrize("world", [1, 2])
@pytest.mark.parametrize("cls", [CGPCGSolver, BiCGSTABSolver], ids=lambda c: c.__name__)
def test_an_unknown_backend_is_refused_before_allocating(cls, world):
    space = _space(world=world)
    before = _allocation_state()
    with pytest.raises(ValueError, match="recurrence_backend"):
        cls(SCALAR, space=space, recurrence_backend="gpu")
    assert _allocation_state() == before


def test_device_diagonal_pcg_refuses_a_space():
    solver = CGPCGSolver(SCALAR, space=_space(world=1))
    with pytest.raises(DistributedReductionsUnsupported, match="Device diagonal PCG"):
        solver.enable_device_diagonal_pcg()


# ---------------------------------------------------------------------------
# Construction.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cls",
    [
        CGPCGSolver,
        BiCGSTABSolver,
        MINRESSolver,
        GMRESSolver,
        GMRESSolverFused,
        GMRESSolverFusedV2,
        FGMRESSolver,
    ],
)
def test_a_subclass_must_opt_in_to_the_space_again(cls):
    class _Extended(cls):
        pass

    with pytest.raises(DistributedReductionsUnsupported, match="CollectiveSpace"):
        _Extended(SCALAR, space=_space())


def test_space_and_reductions_must_agree():
    space = _space(world=1)
    CGPCGSolver(SCALAR, space=space, reductions=space.provider)
    with pytest.raises(ValueError, match="provider through the space"):
        CGPCGSolver(SCALAR, space=space, reductions=ScalingReductions(2))


@pytest.mark.parametrize(
    "space_args",
    [
        # Only the kind differs: a 1-vector has the scalar's grid and component count.
        {"layout": LayoutSpec(ndim=2, dims=(12, 10), kind="vector", vec_dim=1)},
        {"layout": LayoutSpec(ndim=2, dims=(12, 9), kind="scalar")},
        {"dtype": ti.f32},
    ],
    ids=["kind", "dims", "dtype"],
)
def test_a_space_of_another_shape_or_dtype_is_refused(space_args):
    with pytest.raises(ValueError, match="dims, kind, component shape or dtype"):
        MINRESSolver(SCALAR, space=_space(world=1, **space_args))


def test_a_four_vector_solver_refuses_a_two_by_two_matrix_space():
    """Same grid, same four components per point, different component shape."""
    vec4 = LayoutSpec(ndim=2, dims=(6, 5), kind="vector", vec_dim=4)
    mat2 = LayoutSpec(ndim=2, dims=(6, 5), kind="matrix", mat_dim=2)
    assert _space(mat2, world=1).matches(mat2, ti.f64)
    assert not _space(mat2, world=1).matches(vec4, ti.f64)
    with pytest.raises(ValueError, match="component shape"):
        CGPCGSolver(vec4, space=_space(mat2, world=1))


def test_a_space_must_be_a_collective_space():
    with pytest.raises(TypeError, match="CollectiveSpace"):
        CGPCGSolver(SCALAR, space=object())


# ---------------------------------------------------------------------------
# Preconditioners on more than one rank.
# ---------------------------------------------------------------------------


def _solve(cls, precond_factory, layout=SCALAR):
    """A diagonal SPD operator with a varying coefficient; every rank holds the same copy."""
    solver = cls(layout, space=_space(layout))
    b, x, d = new_fields(solver, ["b", "x", "d"])
    shape = b.to_numpy().shape
    coeff = np.linspace(1.0, 5.0, int(np.prod(shape))).reshape(shape)
    solver.set_operator(lambda y, v: y.from_numpy(coeff * v.to_numpy()))
    b.from_numpy(np.cos(np.arange(coeff.size)).reshape(shape))
    d.fill(6.0)
    return solver.solve(b, x, rtol=1e-10, atol=0.0, precond=precond_factory(layout, d))


class _UnflaggedDiagonal(DiagonalPreconditioner):
    pass


class _Custom(PreconditionerBase):
    def apply(self, z, r):
        self._copy(z, r)


class _DuckTyped:
    def apply(self, z, r):
        z.copy_from(r)


UNQUALIFIED = {
    "subclass_of_diagonal": lambda layout, d: _UnflaggedDiagonal(layout, d),
    "custom_base_subclass": lambda layout, d: _Custom(),
    "duck_typed": lambda layout, d: _DuckTyped(),
    "scaled": lambda layout, d: SymmetricallyScaledPreconditioner(
        IdentityPreconditioner(), d, make_field=lambda: ti.field(ti.f64, shape=layout.dims)
    ),
}


@pytest.mark.parametrize("name", sorted(UNQUALIFIED))
@pytest.mark.parametrize(
    "cls", [CGPCGSolver, BiCGSTABSolver, FGMRESSolver], ids=lambda c: c.__name__
)
def test_distributed_solvers_refuse_an_unqualified_preconditioner(cls, name):
    with pytest.raises(DistributedReductionsUnsupported, match="not qualified") as info:
        _solve(cls, UNQUALIFIED[name])
    for qualified in QUALIFIED_DISTRIBUTED_PRECONDITIONERS:
        assert qualified in str(info.value)


QUALIFIED = {
    "identity": (SCALAR, lambda layout, d: IdentityPreconditioner()),
    "diagonal": (SCALAR, lambda layout, d: DiagonalPreconditioner(layout, d)),
}


def _blocks(cls):
    def build(layout, d):
        precond = cls(layout)
        blocks = np.broadcast_to(6.0 * np.eye(3), (*layout.dims, 3, 3)).copy()
        precond.set_assembler(lambda M: M.from_numpy(blocks))
        precond.assemble()
        return precond

    return build


@pytest.mark.parametrize("name", ["identity", "diagonal", "block", "cholesky"])
@pytest.mark.parametrize("cls", [CGPCGSolver, BiCGSTABSolver], ids=lambda c: c.__name__)
def test_distributed_solvers_take_the_pointwise_preconditioners(cls, name):
    if name in QUALIFIED:
        layout, factory = QUALIFIED[name]
    else:
        layout = VECTOR
        factory = _blocks(BlockJacobiPreconditioner if name == "block" else BlockJacobiCholesky)
    info, _, _ = _solve(cls, factory, layout)
    assert info == 0


@pytest.mark.parametrize(
    "factory",
    [
        lambda layout, d: DiagonalPreconditioner(layout, d),
        _blocks(BlockJacobiPreconditioner),
        _blocks(BlockJacobiCholesky),
    ],
    ids=["diagonal", "block_jacobi", "block_cholesky"],
)
def test_distributed_minres_keeps_its_identity_only_restriction(factory):
    layout = SCALAR if factory.__name__ == "<lambda>" else VECTOR
    with pytest.raises(DistributedReductionsUnsupported, match="identity preconditioner"):
        _solve(MINRESSolver, factory, layout)
    info, _, _ = _solve(MINRESSolver, lambda layout, d: IdentityPreconditioner(), layout)
    assert info == 0


def test_only_the_pointwise_preconditioners_are_qualified():
    """Every exported preconditioner class either is one of the four qualified ones or
    lacks the flag (and so is refused on more than one rank)."""
    classes = {
        name: obj
        for name, obj in vars(linear).items()
        if inspect.isclass(obj) and issubclass(obj, PreconditionerBase)
    }
    flagged = {name for name, obj in classes.items() if obj.__dict__.get("POINTWISE_APPLY")}
    assert flagged == set(QUALIFIED_DISTRIBUTED_PRECONDITIONERS)
    assert not has_pointwise_apply(_UnflaggedDiagonal.__new__(_UnflaggedDiagonal))


def test_checked_norm_goes_through_the_space_or_is_refused():
    space = CollectiveSpace(SCALAR, None, ScalingReductions(2), flags=1)
    solver = MINRESSolver(SCALAR, space=space)
    (v,) = new_fields(solver, ["v"])
    v.fill(1.0)
    flag = ti.field(ti.i32, shape=())
    n = SCALAR.dims[0] * SCALAR.dims[1]
    # Two identical ranks: the global squared norm is twice the local one.
    assert solver.norm2_checked(v, (flag,)) == pytest.approx((2.0 * n) ** 0.5, rel=1e-14)

    plain = MINRESSolver(SCALAR, reductions=ScalingReductions(2))
    (w,) = new_fields(plain, ["w"])
    w.fill(1.0)
    with pytest.raises(DistributedReductionsUnsupported, match="norm2_checked"):
        plain.norm2_checked(w, (flag,))
    # No flags: the global norm, as before.
    assert plain.norm2_checked(w, ()) == pytest.approx((2.0 * n) ** 0.5, rel=1e-14)


# ---------------------------------------------------------------------------
# Ownership on one rank, and the exact-identity shortcut.
# ---------------------------------------------------------------------------


def _one_rank_solve(owned, precond_factory, cls=CGPCGSolver):
    space = CollectiveSpace(SCALAR, owned, None)
    solver = cls(SCALAR, space=space)
    b, x, d = new_fields(solver, ["b", "x", "d"])
    shape = b.to_numpy().shape
    coeff = np.linspace(1.0, 5.0, int(np.prod(shape))).reshape(shape)
    solver.set_operator(lambda y, v: y.from_numpy(coeff * v.to_numpy()))
    b.from_numpy(np.cos(np.arange(coeff.size)).reshape(shape))
    d.fill(6.0)
    return solver.solve(b, x, rtol=1e-10, atol=0.0, precond=precond_factory(SCALAR, d))


@pytest.mark.parametrize(
    "cls", [CGPCGSolver, BiCGSTABSolver, MINRESSolver, GMRESSolver, FGMRESSolver]
)
def test_a_one_rank_space_that_excludes_entries_refuses_a_non_pointwise_apply(cls):
    owned = ((1, 11), (0, 10))  # the first and last planes are ghosts
    with pytest.raises(DistributedReductionsUnsupported, match="not qualified"):
        _one_rank_solve(owned, lambda layout, d: _Custom(), cls)
    # Every entry owned: nothing to read from, so any preconditioner is accepted.
    info, _, _ = _one_rank_solve(None, lambda layout, d: _Custom(), cls)
    assert info == 0


class _ScaledIdentity(IdentityPreconditioner):
    """Declares a pointwise apply that is not the identity: z = r / 2."""

    POINTWISE_APPLY = True

    def __init__(self):
        self.calls = 0

    def apply(self, z, r):
        self.calls += 1
        z.from_numpy(0.5 * r.to_numpy())


def test_space_backed_cg_takes_only_the_exact_identity_as_no_preconditioner():
    precond = _ScaledIdentity()
    solver = CGPCGSolver(SCALAR, space=_space())
    b, x = new_fields(solver, ["b", "x"])
    solver.set_operator(lambda y, v: y.from_numpy(3.0 * v.to_numpy()))
    b.fill(1.0)
    info, _, _ = solver.solve(b, x, rtol=1e-12, atol=0.0, precond=precond)
    assert info == 0
    assert precond.calls > 0
    np.testing.assert_allclose(x.to_numpy(), 1.0 / 3.0, rtol=1e-12)


class _Collective(PreconditionerBase):
    """Declares a collective apply that is not pointwise-qualified: z = r / c."""

    COLLECTIVE_APPLY = True

    def __init__(self):
        self.calls = 0

    def apply(self, z, r):
        self.calls += 1
        values = r.to_numpy()
        z.from_numpy(values / np.linspace(2.0, 6.0, values.size).reshape(values.shape))


class _InheritsTheFlag(_Collective):
    pass


@pytest.mark.parametrize(
    "cls", [CGPCGSolver, BiCGSTABSolver, GMRESSolver, FGMRESSolver], ids=lambda c: c.__name__
)
def test_a_declared_collective_preconditioner_needs_a_space_without_ghosts(cls):
    precond = _Collective()
    info, _, _ = _solve(cls, lambda layout, d: precond)
    assert info == 0
    assert precond.calls > 0
    # The first and last planes are ghosts, on one rank and on several.
    with pytest.raises(DistributedReductionsUnsupported, match="not qualified"):
        _one_rank_solve(((1, 11), (0, 10)), lambda layout, d: precond, cls)
    boxed = cls(SCALAR, space=CollectiveSpace(SCALAR, ((1, 11), (0, 10)), ScalingReductions(2)))
    with pytest.raises(DistributedReductionsUnsupported, match="not qualified"):
        boxed.refuse_unqualified_preconditioner(precond)
    # The flag is not inherited, because a subclass may change what apply reads.
    assert has_collective_apply(precond) and not has_collective_apply(_InheritsTheFlag())
    with pytest.raises(DistributedReductionsUnsupported, match="COLLECTIVE_APPLY"):
        _solve(cls, lambda layout, d: _InheritsTheFlag())


def test_a_collective_preconditioner_needs_the_space_and_minres_takes_none():
    # CG routes nothing without a space, so no solver exists that could take the preconditioner.
    with pytest.raises(DistributedReductionsUnsupported, match="not routed"):
        CGPCGSolver(SCALAR, reductions=ScalingReductions(2))
    # MINRES runs on a provider alone, and there the collective apply does not count.
    solver = MINRESSolver(SCALAR, reductions=ScalingReductions(2))
    with pytest.raises(DistributedReductionsUnsupported, match="not qualified"):
        solver.refuse_unqualified_preconditioner(_Collective())
    with pytest.raises(DistributedReductionsUnsupported, match="identity preconditioner"):
        _solve(MINRESSolver, lambda layout, d: _Collective())


# ---------------------------------------------------------------------------
# The solve agreement carries the arithmetic precision.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("default_fp", [ti.f64, ti.f32], ids=["f64", "f32"])
@pytest.mark.parametrize(
    "cls",
    [CGPCGSolver, BiCGSTABSolver, MINRESSolver, GMRESSolver, FGMRESSolver],
    ids=lambda c: c.__name__,
)
def test_the_solve_agreement_carries_default_fp_and_the_reduction_dtype(
    taichi_suite_init, cls, default_fp
):
    """``default_fp`` sets the precision of every ``float`` kernel argument (tolerances,
    step lengths), so ranks must agree on it. Emulated ranks share one Taichi runtime;
    the mismatch itself is in ``test_fgmres_space_ranks.py``, through this entry."""
    taichi_suite_init(default_fp=default_fp)
    space = _space()
    solver = cls(SCALAR, space=space)
    seen = []
    space.agree = lambda signature, names, **kw: seen.append(dict(zip(names, signature)))
    solver.agree_solve(None, 1e-8, 0.0, 10)
    (entries,) = seen
    assert entries["default_fp"] == zlib.crc32(str(default_fp).encode())
    assert entries["reduction dtype"] == zlib.crc32(str(solver._reduce_dtype).encode())
