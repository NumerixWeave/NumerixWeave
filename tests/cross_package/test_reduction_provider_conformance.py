"""``tidist.reductions.CommReductions`` conforms to ``tisolvers.utils.collective.ReductionProvider``.

tidist implements the protocol structurally, without importing tisolvers (``INV-DG-1``), so
this is the one place that checks the two agree:

* ``isinstance`` against the runtime-checkable protocol;
* the same method names, parameters, kinds and annotations;
* on two loopback ranks, every method returns bitwise identical results on both ranks;
* MINRES split over two ranks with ``CommReductions`` injected reproduces the one-rank
  solve within the f64 distributed tolerance (rtol 1e-10), with every rank reporting the
  same ``(info, iterations, residual)``.

The rank functions run in spawned processes and are unpickled by module name, so this module
must stay importable from the public root (it puts that root on ``sys.path``).
"""

import inspect
import math
import sys
import typing
from pathlib import Path

import numpy as np
import pytest

_PUBLIC_ROOT = Path(__file__).resolve().parents[2]
for _src in (
    _PUBLIC_ROOT / "libs" / "tidist" / "src",
    _PUBLIC_ROOT / "libs" / "tisolvers" / "src",
    _PUBLIC_ROOT,
):
    if str(_src) not in sys.path:
        sys.path.insert(0, str(_src))

from tidist.reductions import CommReductions
from tidist.transport.serial import SerialTransport
from tisolvers.utils.collective import SERIAL_REDUCTIONS, ReductionProvider, provider_rank

PROTOCOL_METHODS = (
    "world_size",
    "sum_floats",
    "max_floats",
    "min_floats",
    "or_bits",
    "reduce_lanes",
)

# Two ranks' contributions; the sum is order-sensitive in the last bit.
SUM_ROWS = ((0.1, 1.0, -0.0), (0.2, 1e-17, -0.0))
MINMAX_ROWS = ((3.0, -0.0, math.inf), (-1.0, 0.0, 5.0))

NX, NY = 11, 6
SLABS = ((0, 5), (5, 11))
SHIFT = 0.25
RTOL = 1e-13


def _bits(values) -> bytes:
    return np.asarray(values, dtype=np.float64).tobytes()


def test_comm_reductions_is_a_reduction_provider():
    provider = CommReductions(SerialTransport())
    assert isinstance(provider, ReductionProvider)
    assert provider.world_size() == 1


@pytest.mark.parametrize("name", PROTOCOL_METHODS)
def test_method_signatures_match(name):
    proto = getattr(ReductionProvider, name)
    impl = getattr(CommReductions, name)
    proto_sig = inspect.signature(proto)
    impl_sig = inspect.signature(impl)
    assert [(p.name, p.kind) for p in impl_sig.parameters.values()] == [
        (p.name, p.kind) for p in proto_sig.parameters.values()
    ]
    # Annotations compared after resolution: tidist uses postponed (string) annotations.
    assert typing.get_type_hints(impl) == typing.get_type_hints(proto)


def test_one_rank_comm_reductions_match_the_serial_identity():
    provider = CommReductions(SerialTransport())
    values = (0.1 + 0.2, -0.0, 1e-320)
    for name in ("sum_floats", "max_floats", "min_floats"):
        assert _bits(getattr(provider, name)(values)) == _bits(
            getattr(SERIAL_REDUCTIONS, name)(values)
        )
    assert provider.or_bits(0b101) == SERIAL_REDUCTIONS.or_bits(0b101)


# ---------------------------------------------------------------------------
# Rank programs (run inside tidist.testing.run_ranks).
# ---------------------------------------------------------------------------


def rank_reductions(ctx) -> dict:
    """Every protocol method on this rank; floats returned as raw bytes."""
    import taichi as ti

    red = ctx.reductions
    assert isinstance(red, ReductionProvider)
    r = ctx.rank
    lanes = ti.field(ti.f64, shape=3)
    lanes.from_numpy(np.array([SUM_ROWS[r][0], SUM_ROWS[r][1], 100.0 + r]))
    red.reduce_lanes(lanes, 2, "sum")
    host = lanes.to_numpy()
    return {
        "world": red.world_size(),
        "sum": _bits(red.sum_floats(SUM_ROWS[r])),
        "max": _bits(red.max_floats(MINMAX_ROWS[r])),
        "min": _bits(red.min_floats(MINMAX_ROWS[r])),
        "or": red.or_bits(1 << (3 * r)),
        "lanes": host[:2].tobytes(),
        "untouched": float(host[2]),
        "rank": provider_rank(red),
    }


def _apply_global(x: np.ndarray) -> np.ndarray:
    """``(-Laplacian_h - SHIFT I) x`` with zero Dirichlet values outside the grid."""
    p = np.pad(x, 1)
    lap = p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - 4.0 * x
    return -lap - SHIFT * x


def _rhs() -> np.ndarray:
    rng = np.random.default_rng(7)
    i, j = np.meshgrid(np.arange(NX), np.arange(NY), indexing="ij")
    return rng.standard_normal((NX, NY)) + np.cos(0.9 * i * j + 0.2 * j)


def rank_minres(ctx) -> tuple:
    """Solve this rank's slab with MINRES, ``ctx.reductions`` injected."""
    from tisolvers.linear import LayoutSpec, MINRESSolver

    lo, hi = (0, NX) if ctx.size == 1 else SLABS[ctx.rank]
    solver = MINRESSolver(
        LayoutSpec(ndim=2, dims=(hi - lo, NY), kind="scalar"), reductions=ctx.reductions
    )

    def apply(y, x):
        full = np.concatenate(ctx.transport.allgather_object(x.to_numpy()), axis=0)
        y.from_numpy(_apply_global(full)[lo:hi])

    solver.set_operator(apply)
    b = solver.build_field("b")
    x = solver.build_field("x")
    solver.place_fields(b, x)
    solver.finalize()
    b.from_numpy(_rhs()[lo:hi])
    info, iterations, residual = solver.solve(b, x, rtol=RTOL, atol=0.0, maxiter=500)
    return info, iterations, _bits(residual), x.to_numpy()


# ---------------------------------------------------------------------------
# Loopback runs.
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_two_rank_results_are_identical_on_every_rank():
    from tidist.testing import run_ranks

    first, second = run_ranks(2, rank_reductions)
    # Entries beyond the reduced lanes keep each rank's own value.
    assert (first.pop("untouched"), second.pop("untouched")) == (100.0, 101.0)
    assert (first.pop("rank"), second.pop("rank")) == (0, 1)
    assert first == second
    assert first["world"] == 2
    expected_sum = tuple(a + b for a, b in zip(*SUM_ROWS, strict=True))
    assert first["sum"] == _bits(expected_sum)
    assert first["max"] == _bits((3.0, -0.0, math.inf))
    assert first["min"] == _bits((-1.0, -0.0, 5.0))
    assert first["or"] == 0b1001
    assert first["lanes"] == _bits(expected_sum[:2])


@pytest.mark.integration
def test_two_rank_minres_with_comm_reductions_matches_one_rank():
    import taichi as ti

    from tidist.testing import run_ranks

    init = {"default_fp": ti.f64}
    ((info_s, it_s, _, x_s),) = run_ranks(1, rank_minres, ti_init_kwargs=init)
    ranks = run_ranks(2, rank_minres, ti_init_kwargs=init)

    assert info_s == 0
    # Same branches on every rank: identical status, count and residual bits.
    assert ranks[0][:3] == ranks[1][:3]
    info_d, it_d, _, _ = ranks[0]
    assert info_d == 0
    assert it_d == it_s
    x_d = np.concatenate([r[3] for r in ranks], axis=0)
    np.testing.assert_allclose(x_d, x_s, rtol=1e-10, atol=1e-10 * np.abs(x_s).max())
