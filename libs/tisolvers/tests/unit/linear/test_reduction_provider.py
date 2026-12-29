"""The reduction provider seam: the protocol and its serial identity, MINRES routing every
reduction through it, and every unrouted solver refusing a provider with more than one rank.
"""

import inspect
import math

import numpy as np
import pytest
import taichi as ti
from _helpers.fake_ranks import CountingReductions, ScalingReductions
from _helpers.krylov_problems import fill_with_sine, new_fields, symmetric_indef_operator

from tisolvers.damage import (
    DamageLayout,
    FISTASolver,
    HybridDamageSolver,
    PDASCGSolver,
    PDASVISolver,
)
from tisolvers.linear import (
    BiCGSTABSolver,
    CGPCGSolver,
    DiagonalPreconditioner,
    FGMRESSolver,
    GMRESSolver,
    GMRESSolverFused,
    GMRESSolverFusedV2,
    IdentityPreconditioner,
    LayoutSpec,
    LinearSolverBase,
    MINRESSolver,
    SparseDirectSolver,
)
from tisolvers.nonlinear import (
    ArcLengthSolver,
    FRNCGOptimizer,
    LBFGSAdapter,
    LBFGSBoxAdapter,
    NewtonKrylov,
    NonlinLayout,
)
from tisolvers.utils.collective import (
    SERIAL_REDUCTIONS,
    DistributedReductionsUnsupported,
    ReductionProvider,
)

LAYOUT = LayoutSpec(ndim=2, dims=(16, 12), kind="scalar")
PROTOCOL_METHODS = (
    "world_size",
    "sum_floats",
    "max_floats",
    "min_floats",
    "or_bits",
    "reduce_lanes",
)


def _bits(values) -> bytes:
    return np.asarray(values, dtype=np.float64).tobytes()


# ---------------------------------------------------------------------------
# The protocol and the serial identity.
# ---------------------------------------------------------------------------


def test_serial_reductions_satisfy_the_protocol_and_are_the_identity():
    assert isinstance(SERIAL_REDUCTIONS, ReductionProvider)
    assert SERIAL_REDUCTIONS.world_size() == 1
    values = (0.1 + 0.2, -0.0, math.inf, 1e-320, -7.5)
    for method in (
        SERIAL_REDUCTIONS.sum_floats,
        SERIAL_REDUCTIONS.max_floats,
        SERIAL_REDUCTIONS.min_floats,
    ):
        out = method(values)
        assert isinstance(out, tuple)
        assert _bits(out) == _bits(values)
    nan_out = SERIAL_REDUCTIONS.sum_floats((math.nan,))
    assert math.isnan(nan_out[0])
    assert SERIAL_REDUCTIONS.sum_floats(()) == ()
    assert SERIAL_REDUCTIONS.or_bits(0b1011) == 0b1011

    field = ti.field(ti.f64, shape=3)
    field.from_numpy(np.array([1.0, 2.0, 3.0]))
    assert SERIAL_REDUCTIONS.reduce_lanes(field, 2, "sum") is None
    np.testing.assert_array_equal(field.to_numpy(), [1.0, 2.0, 3.0])


@pytest.mark.parametrize(
    ("value", "error"),
    [(1.0, TypeError), ("3", TypeError), (-1, ValueError), (1 << 63, ValueError)],
)
def test_serial_or_bits_rejects_what_a_multi_rank_provider_rejects(value, error):
    with pytest.raises(error):
        SERIAL_REDUCTIONS.or_bits(value)


def test_serial_or_bits_accepts_the_int64_range():
    assert SERIAL_REDUCTIONS.or_bits(np.int64(5)) == 5
    assert SERIAL_REDUCTIONS.or_bits((1 << 63) - 1) == (1 << 63) - 1


@pytest.mark.parametrize(
    ("shape", "lanes", "op", "error"),
    [
        (4, 2, "prod", ValueError),
        (4, 2.0, "sum", TypeError),
        (4, True, "sum", TypeError),
        (4, -1, "sum", ValueError),
        (4, 5, "max", ValueError),
        ((2, 2), 1, "min", ValueError),
    ],
)
def test_serial_reduce_lanes_rejects_what_a_multi_rank_provider_rejects(shape, lanes, op, error):
    field = ti.field(ti.f64, shape=shape)
    with pytest.raises(error):
        SERIAL_REDUCTIONS.reduce_lanes(field, lanes, op)


@pytest.mark.parametrize("op", ["sum", "min", "max", "or"])
def test_serial_reduce_lanes_accepts_every_op_and_the_full_lane_range(op):
    field = ti.field(ti.i32, shape=3)
    field.from_numpy(np.array([4, 5, 6], dtype=np.int32))
    for lanes in (0, 3):
        assert SERIAL_REDUCTIONS.reduce_lanes(field, lanes, op) is None
    np.testing.assert_array_equal(field.to_numpy(), [4, 5, 6])


def test_protocol_has_methods_only():
    # Protocol data attributes would be invisible to isinstance on a runtime protocol.
    for name in PROTOCOL_METHODS:
        assert callable(getattr(ReductionProvider, name)), name
    attrs = getattr(ReductionProvider, "__protocol_attrs__", None)  # Python >= 3.12
    if attrs is None:
        attrs = {n for n in vars(ReductionProvider) if not n.startswith("_")}
    assert set(attrs) == set(PROTOCOL_METHODS)


def test_test_providers_satisfy_the_protocol():
    assert isinstance(ScalingReductions(2), ReductionProvider)
    assert isinstance(CountingReductions(), ReductionProvider)
    assert not isinstance(object(), ReductionProvider)


def test_solver_rejects_an_object_that_is_not_a_provider():
    with pytest.raises(TypeError, match="ReductionProvider"):
        MINRESSolver(LAYOUT, reductions=object())


def test_default_provider_is_the_serial_identity():
    solver = MINRESSolver(LAYOUT)
    assert solver.reductions is SERIAL_REDUCTIONS


# ---------------------------------------------------------------------------
# MINRES: serial path unchanged, every reduction routed.
# ---------------------------------------------------------------------------


def _minres_run(reductions, *, rtol=1e-10, atol=0.0, maxiter=400, precond=None, mode="kahan"):
    solver = MINRESSolver(LAYOUT, reduction_mode=mode, reductions=reductions)
    solver.set_operator(symmetric_indef_operator(LAYOUT, shift=5.0))
    b, x = new_fields(solver, ["b", "x"])
    fill_with_sine(b, freq=2.0)
    info, iters, rnorm = solver.solve(b, x, rtol=rtol, atol=atol, maxiter=maxiter, precond=precond)
    return solver, (info, iters, rnorm), x.to_numpy()


@pytest.mark.parametrize("mode", ["kahan", "pairwise"])
@pytest.mark.bit_identity
def test_minres_serial_providers_are_bitwise_identical_and_never_called(mode):
    _, out_default, x_default = _minres_run(None, mode=mode)
    _, out_serial, x_serial = _minres_run(SERIAL_REDUCTIONS, mode=mode)
    counting = CountingReductions()
    _, out_counting, x_counting = _minres_run(counting, mode=mode)

    # One rank: the provider is the identity by contract and the solver skips it.
    assert counting.calls == 0
    assert out_default[0] == out_serial[0] == out_counting[0] == 0
    if mode == "pairwise" and ti.lang.impl.current_cfg().arch != ti.cpu:
        # "pairwise" sums into one scalar with atomic adds, so on a GPU the order of the
        # additions follows thread scheduling and repeated solves differ in the last bits.
        np.testing.assert_allclose(x_serial, x_default, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(x_counting, x_default, rtol=1e-10, atol=1e-12)
        return
    assert out_serial[:2] == out_default[:2] == out_counting[:2]
    assert _bits(out_serial[2]) == _bits(out_default[2]) == _bits(out_counting[2])
    assert x_serial.tobytes() == x_default.tobytes() == x_counting.tobytes()


def test_minres_routes_every_reduction_through_the_provider():
    """A provider posing as 4 identical ranks scales every sum by 4 (exact in binary).

    Lanczos in the inner product ``4 x.y`` has the same coefficients and the same iterates;
    only the reported norms double. A reduction that bypassed the provider would mix the
    scaled and unscaled inner products and change the iterates.
    """
    _, (info_s, it_s, r_s), x_s = _minres_run(None)
    scaling = ScalingReductions(4)
    _, (info_k, it_k, r_k), x_k = _minres_run(scaling)

    assert info_s == info_k == 0
    assert it_k == it_s
    np.testing.assert_allclose(x_k, x_s, rtol=1e-12, atol=1e-12 * np.abs(x_s).max())
    assert r_k == pytest.approx(2.0 * r_s, rel=1e-10)
    assert scaling.sum_calls > 2 * it_s


def test_minres_last_rhs_norm_is_the_reduced_norm_of_b():
    fresh = MINRESSolver(LAYOUT)
    assert fresh.last_rhs_norm is None
    b, x = new_fields(fresh, ["b", "x"])
    assert fresh.solve(b, x)[0] == -1  # no operator: returns before reducing b
    assert fresh.last_rhs_norm is None

    fresh.set_operator(symmetric_indef_operator(LAYOUT, shift=5.0))
    fill_with_sine(b, freq=2.0)
    assert fresh.solve(b, x, rtol=1e-10, atol=0.0, maxiter=400)[0] == 0
    assert fresh.last_rhs_norm == pytest.approx(np.linalg.norm(b.to_numpy()), rel=1e-12)
    assert fresh.last_rhs_norm == fresh.norm2(b)

    # Four identical ranks: the global ||b|| is twice the local one, exactly in binary.
    scaled, (info, _, _), _ = _minres_run(ScalingReductions(4))
    assert info == 0
    assert scaled.last_rhs_norm == 2.0 * fresh.last_rhs_norm


def test_minres_makes_one_provider_call_per_dot(monkeypatch):
    scaling = ScalingReductions(2)
    solver = MINRESSolver(LAYOUT, reductions=scaling)
    solver.set_operator(symmetric_indef_operator(LAYOUT, shift=5.0))
    b, x = new_fields(solver, ["b", "x"])
    fill_with_sine(b, freq=2.0)

    local_dots = 0
    original = solver._dot_to_acc

    def counted(xf, yf):
        nonlocal local_dots
        local_dots += 1
        original(xf, yf)

    monkeypatch.setattr(solver, "_dot_to_acc", counted)
    info, _, _ = solver.solve(b, x, rtol=1e-8, atol=0.0, maxiter=400)
    assert info == 0
    assert local_dots > 0
    assert scaling.sum_calls == local_dots


def test_distributed_minres_refuses_a_non_identity_preconditioner():
    solver = MINRESSolver(LAYOUT, reductions=ScalingReductions(2))
    solver.set_operator(symmetric_indef_operator(LAYOUT, shift=5.0))
    b, x, d = new_fields(solver, ["b", "x", "d"])
    fill_with_sine(b, freq=2.0)
    d.fill(4.0)
    with pytest.raises(DistributedReductionsUnsupported, match="identity preconditioner"):
        solver.solve(b, x, precond=DiagonalPreconditioner(LAYOUT, d))

    info, _, _ = solver.solve(b, x, rtol=1e-8, atol=0.0, precond=IdentityPreconditioner())
    assert info == 0


def test_serial_minres_keeps_accepting_any_preconditioner():
    solver = MINRESSolver(LAYOUT, reductions=SERIAL_REDUCTIONS)
    solver.set_operator(symmetric_indef_operator(LAYOUT, shift=5.0))
    b, x, d = new_fields(solver, ["b", "x", "d"])
    fill_with_sine(b, freq=2.0)
    d.fill(4.0)
    info, _, _ = solver.solve(b, x, rtol=1e-8, atol=0.0, precond=DiagonalPreconditioner(LAYOUT, d))
    assert info == 0


def test_norm2_and_stopping_uses_the_global_norm():
    solver = MINRESSolver(LAYOUT, reductions=ScalingReductions(4))
    (v,) = new_fields(solver, ["v"])
    v.fill(1.0)
    n = LAYOUT.dims[0] * LAYOUT.dims[1]
    norm, accepted = solver.norm2_and_stopping(v, 1.0, 1.0, 0.0, 2.0 * math.sqrt(n))
    assert norm == pytest.approx(2.0 * math.sqrt(n), rel=1e-14)
    assert accepted


def test_a_minres_subclass_must_opt_in_again():
    class _Extended(MINRESSolver):
        pass

    with pytest.raises(DistributedReductionsUnsupported):
        _Extended(LAYOUT, reductions=ScalingReductions(2))
    _Extended(LAYOUT, reductions=SERIAL_REDUCTIONS)


# ---------------------------------------------------------------------------
# Unrouted solvers fail closed.
# ---------------------------------------------------------------------------

DAMAGE_LAYOUT = DamageLayout(ndim=2, dims=(8, 8), kind="scalar")
NONLIN_LAYOUT = NonlinLayout(ndim=2, dims=(8, 8), kind="scalar")

UNROUTED = {
    "CGPCGSolver": lambda red: CGPCGSolver(LAYOUT, reductions=red),
    "BiCGSTABSolver": lambda red: BiCGSTABSolver(LAYOUT, reductions=red),
    "GMRESSolver": lambda red: GMRESSolver(LAYOUT, reductions=red),
    "GMRESSolverFused": lambda red: GMRESSolverFused(LAYOUT, reductions=red),
    "GMRESSolverFusedV2": lambda red: GMRESSolverFusedV2(LAYOUT, reductions=red),
    "FGMRESSolver": lambda red: FGMRESSolver(LAYOUT, reductions=red),
    "SparseDirectSolver": lambda red: SparseDirectSolver(LAYOUT, reductions=red),
    "FISTASolver": lambda red: FISTASolver(DAMAGE_LAYOUT, reductions=red),
    "PDASCGSolver": lambda red: PDASCGSolver(DAMAGE_LAYOUT, reductions=red),
    "PDASVISolver": lambda red: PDASVISolver(DAMAGE_LAYOUT, reductions=red),
    "HybridDamageSolver": lambda red: HybridDamageSolver(DAMAGE_LAYOUT, reductions=red),
    "NewtonKrylov": lambda red: NewtonKrylov(NONLIN_LAYOUT, reductions=red),
    "ArcLengthSolver": lambda red: ArcLengthSolver(NONLIN_LAYOUT, reductions=red),
    "LBFGSAdapter": lambda red: LBFGSAdapter(NONLIN_LAYOUT, reductions=red),
    "LBFGSBoxAdapter": lambda red: LBFGSBoxAdapter(NONLIN_LAYOUT, reductions=red),
    "FRNCGOptimizer": lambda red: FRNCGOptimizer(NONLIN_LAYOUT, reductions=red),
}


@pytest.mark.parametrize("name", sorted(UNROUTED))
def test_unrouted_solver_refuses_more_than_one_rank(name):
    with pytest.raises(DistributedReductionsUnsupported, match=rf"{name} cannot run on 2 ranks"):
        UNROUTED[name](ScalingReductions(2))


@pytest.mark.parametrize("name", sorted(UNROUTED))
def test_unrouted_solver_accepts_a_one_rank_provider(name):
    solver = UNROUTED[name](CountingReductions())
    assert solver.reductions.world_size() == 1


def test_every_linear_solver_class_is_covered():
    """A new LinearSolverBase subclass must either route its reductions or be listed here."""
    import tisolvers.linear as linear

    classes = {
        obj.__name__
        for obj in vars(linear).values()
        if inspect.isclass(obj)
        and issubclass(obj, LinearSolverBase)
        and obj is not LinearSolverBase
    }
    routed = {"MINRESSolver"}
    assert classes - routed <= set(UNROUTED), classes - routed - set(UNROUTED)


@pytest.mark.parametrize(
    "build",
    [
        lambda inner: NewtonKrylov(NONLIN_LAYOUT, linear_solver=inner),
        lambda inner: ArcLengthSolver(NONLIN_LAYOUT, linear_solver=inner),
        lambda inner: PDASVISolver(DAMAGE_LAYOUT, inner_solver=inner),
    ],
    ids=["NewtonKrylov", "ArcLengthSolver", "PDASVISolver"],
)
def test_outer_solver_refuses_a_distributed_inner_solver(build):
    inner = MINRESSolver(LAYOUT, reductions=ScalingReductions(2))
    with pytest.raises(DistributedReductionsUnsupported, match="injected inner solver"):
        build(inner)
