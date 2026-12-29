"""``CollectiveSpace`` on one rank: the serial identity, precision and argument checking.

Serial identity. With every entry owned, no provider (or a one-rank provider) and
``default_fp`` equal to the reduction dtype (f64 here), the space runs the solver base's
own kernels,
so ``dot``, the L2 ``norm`` and ``norm_checked`` equal ``LinearSolverBase.dot`` /
``norm2`` / ``norm2_checked``. The bitwise comparison uses a grid with fewer points than
partial slots (one entry per slot), the only case in which the atomic order is fixed.
Larger grids are compared for accuracy, with cancellation, under the suite's fast math.

Owned subsets (a box or a mask) are compared with NumPy over the same entries.
"""

import math

import numpy as np
import pytest
import taichi as ti
from _helpers.fake_ranks import CountingReductions, ScalingReductions
from _helpers.krylov_problems import new_fields

from tisolvers.linear import LayoutSpec, MINRESSolver
from tisolvers.utils.collective import (
    SERIAL_REDUCTIONS,
    CollectiveFailure,
    CollectiveSpace,
    gram_signature_exact,
)
from tisolvers.utils.layout import Layout, float_dtype
from tisolvers.utils.partials import InvalidResidual
from tisolvers.utils.snode_trees import snode_trees_in_use

#: 63 points: fewer than the 64 partial slots, so one entry per slot.
DIMS = (9, 7)
SPECS = {
    "scalar": {"kind": "scalar"},
    "vector": {"kind": "vector", "vec_dim": 3},
    "matrix": {"kind": "matrix", "mat_dim": 3},
}
SENTINEL = 99.0


def _fp():
    return ti.lang.impl.current_cfg().default_fp


def _rtol(dtype=None):
    dtype = _fp() if dtype is None else dtype
    return 1e-5 if dtype == ti.f32 else 1e-10


def _np(dtype):
    return np.float32 if dtype == ti.f32 else np.float64


def _components(spec) -> tuple[int, ...]:
    if spec["kind"] == "vector":
        return (spec["vec_dim"],)
    if spec["kind"] == "matrix":
        return (spec["mat_dim"], spec["mat_dim"])
    return ()


def _bits(value: float) -> bytes:
    return np.float64(value).tobytes()


def _close(value: float, expected: float, scale: float, rtol: float) -> None:
    assert math.isfinite(value)
    assert abs(value - expected) <= rtol * abs(expected) + rtol * scale, (value, expected)


def _filled(layout, spec, names, seed, dtype=None):
    """Fields of ``layout`` on a solver's tree, filled with seeded values; returns both."""
    dtype = _fp() if dtype is None else dtype
    solver = MINRESSolver(layout, dtype=dtype)
    fields = new_fields(solver, names)
    rng = np.random.default_rng(seed)
    arrays = []
    for f in fields:
        a = rng.standard_normal((*layout.dims, *_components(spec))).astype(_np(dtype))
        f.from_numpy(a)
        arrays.append(a.astype(np.float64))
    return solver, fields, arrays


def _flags(count):
    return tuple(ti.field(ti.i32, shape=()) for _ in range(count))


def _out(n, dtype=ti.f64):
    out = ti.field(dtype, shape=n)
    out.fill(SENTINEL)
    return out


# ---------------------------------------------------------------------------
# The serial identity.
# ---------------------------------------------------------------------------


@pytest.mark.bit_identity
@pytest.mark.parametrize("kind", sorted(SPECS))
@pytest.mark.parametrize("ownership", ["none", "full_box", "counting_provider"])
def test_dot_and_l2_norm_equal_the_solver_base_bitwise(kind, ownership):
    spec = SPECS[kind]
    layout = LayoutSpec(ndim=2, dims=DIMS, **spec)
    solver, (x, y), _ = _filled(layout, spec, ["x", "y"], seed=3)
    counting = CountingReductions()
    if ownership == "none":
        space = CollectiveSpace(layout, dtype=_fp())
    elif ownership == "full_box":
        space = CollectiveSpace(layout, ((0, DIMS[0]), (0, DIMS[1])), dtype=_fp())
    else:
        space = CollectiveSpace(layout, None, counting, dtype=_fp())

    pairs = (
        (space.dot(x, y), solver.dot(x, y)),
        (space.norm(x), solver.norm2(x)),
        (space.norm(y, kind="l2"), solver.norm2(y)),
    )
    for got, base in pairs:
        if _fp() == ti.f64:
            assert _bits(got) == _bits(base)
        else:
            # default_fp f32 is not the reduction dtype: the space keeps its own f64
            # products, where the base rounds them to f32.
            _close(got, base, abs(base), _rtol())
    assert counting.calls == 0


@pytest.mark.bit_identity
def test_checked_norm_equals_the_mixin_checked_norm():
    spec = SPECS["vector"]
    layout = LayoutSpec(ndim=2, dims=DIMS, **spec)
    solver, (x,), _ = _filled(layout, spec, ["x"], seed=5)
    flags = _flags(3)
    space = CollectiveSpace(layout, dtype=_fp(), flags=3)
    bare = CollectiveSpace(layout, dtype=_fp())

    for got, base in (
        (bare.norm_checked(x, ()), solver.norm2_checked(x, ())),
        (space.norm_checked(x, flags), solver.norm2_checked(x, flags)),
    ):
        if _fp() == ti.f64:
            assert _bits(got) == _bits(base)
        else:
            _close(got, base, 0.0, _rtol())

    flags[2][None] = 1
    flags[1][None] = 4
    with pytest.raises(InvalidResidual) as base_err:
        solver.norm2_checked(x, flags)
    with pytest.raises(InvalidResidual) as space_err:
        space.norm_checked(x, flags)
    assert space_err.value.flag_index == base_err.value.flag_index == 1


@pytest.mark.parametrize("kind", sorted(SPECS))
def test_large_grid_with_cancellation_is_accurate_under_fast_math(kind):
    """64 x 80 points: many entries per partial slot, terms of 1e6 that cancel."""
    spec = SPECS[kind]
    layout = LayoutSpec(ndim=2, dims=(64, 80), **spec)
    solver, (x, y), _ = _filled(layout, spec, ["x", "y"], seed=23)
    rng = np.random.default_rng(29)
    shape = (*layout.dims, *_components(spec))
    sign = np.where(np.arange(math.prod(shape)).reshape(shape) % 2 == 0, 1.0, -1.0)
    xa = (1e6 * sign + rng.standard_normal(shape)).astype(_np(_fp()))
    ya = np.ones(shape, dtype=_np(_fp()))
    x.from_numpy(xa)
    y.from_numpy(ya)
    products = xa.astype(np.float64) * ya.astype(np.float64)
    expected = math.fsum(products.ravel())
    magnitude = float(np.sum(np.abs(products)))
    space = CollectiveSpace(layout, dtype=_fp())
    boxed = CollectiveSpace(layout, ((0, 64), (0, 79)), dtype=_fp())

    for value in (space.dot(x, y), solver.dot(x, y)):
        assert abs(value - expected) <= 1e-12 * magnitude, (value, expected)
    box_expected = math.fsum(products[:, :79].ravel())
    assert abs(boxed.dot(x, y) - box_expected) <= 1e-12 * magnitude
    assert space.global_size() == math.prod(shape)


def test_one_rank_provider_is_never_called():
    spec = SPECS["scalar"]
    layout = LayoutSpec(ndim=2, dims=DIMS, **spec)
    _, (x, y), _ = _filled(layout, spec, ["x", "y"], seed=7)
    out = _out(4)
    flags = _flags(1)
    counting = CountingReductions()
    space = CollectiveSpace(layout, ((1, 5), (0, DIMS[1])), counting, dtype=_fp(), flags=1, lanes=4)

    space.dot(x, y)
    space.norm(x)
    space.norm(x, kind="inf")
    space.norm_checked(x, flags)
    space.gram((x, y), (x, y), out)
    space.weighted_mean(2.0, 4.0)
    space.global_size()
    assert counting.calls == 0


# ---------------------------------------------------------------------------
# Owned subsets on one rank.
# ---------------------------------------------------------------------------


def _check_box(spec, dims, box, seed):
    layout = LayoutSpec(ndim=len(dims), dims=dims, **spec)
    _, (x, y, z), (xa, ya, za) = _filled(layout, spec, ["x", "y", "z"], seed=seed)
    out = _out(8)
    space = CollectiveSpace(layout, box, dtype=_fp(), lanes=6)
    sl = tuple(slice(*b) for b in box)
    xs, ys, zs = xa[sl], ya[sl], za[sl]
    rtol = _rtol()

    _close(space.dot(x, y), float(np.sum(xs * ys)), float(np.sum(np.abs(xs * ys))), rtol)
    _close(space.norm(x), float(np.sqrt(np.sum(xs * xs))), 0.0, rtol)
    assert space.norm(x, kind="inf") == float(np.max(np.abs(xs)))
    assert space.global_size() == xs.size

    space.gram((x, y, z), (y, z), out)
    gram = out.to_numpy()[:6].reshape(3, 2)
    for i, a in enumerate((xs, ys, zs)):
        for j, b in enumerate((ys, zs)):
            _close(gram[i, j], float(np.sum(a * b)), float(np.sum(np.abs(a * b))), rtol)
    # Lanes past len(X) * len(Y) are not written.
    assert np.all(out.to_numpy()[6:] == SENTINEL)


@pytest.mark.parametrize("kind", sorted(SPECS))
def test_box_ownership_matches_numpy(kind):
    _check_box(SPECS[kind], DIMS, ((2, 7), (1, 6)), seed=11)


@pytest.mark.parametrize("kind", ["scalar", "matrix"])
def test_asymmetric_3d_box_matches_numpy(kind):
    _check_box(SPECS[kind], (7, 5, 6), ((1, 6), (0, 3), (2, 6)), seed=31)


def test_borrowed_mask_change_takes_effect():
    spec = SPECS["matrix"]
    layout = LayoutSpec(ndim=1, dims=(23,), **spec)
    _, (x, y), (xa, ya) = _filled(layout, spec, ["x", "y"], seed=13)
    first = (np.arange(23) % 3 != 1).astype(np.int32)
    second = (np.arange(23) < 10).astype(np.int32)
    owned = ti.field(ti.i32, shape=23)
    owned.from_numpy(first)
    space = CollectiveSpace(layout, owned, dtype=_fp())
    copied = CollectiveSpace(layout, first, dtype=_fp())
    rtol = _rtol()

    for mask in (first, second):
        owned.from_numpy(mask)
        keep = mask.astype(bool)
        _close(
            space.dot(x, y),
            float(np.sum(xa[keep] * ya[keep])),
            float(np.sum(np.abs(xa[keep] * ya[keep]))),
            rtol,
        )
        assert space.global_size() == int(keep.sum()) * 9
        assert space.norm(x, kind="inf") == float(np.max(np.abs(xa[keep])))
    # A NumPy mask is copied at construction and does not follow later changes.
    keep = first.astype(bool)
    first[:] = 0
    _close(
        copied.dot(x, y),
        float(np.sum(xa[keep] * ya[keep])),
        float(np.sum(np.abs(xa[keep] * ya[keep]))),
        rtol,
    )
    assert copied.global_size() == int(keep.sum()) * 9


def test_a_copied_mask_without_a_zero_is_full_ownership():
    """A borrowed mask field can change later, so it always counts as excluding entries."""
    layout = Layout.from_components((5,), ())
    ones = np.ones(5, dtype=np.int32)
    borrowed = ti.field(ti.i32, shape=5)
    borrowed.from_numpy(ones)
    copied = CollectiveSpace(layout, ones, dtype=_fp())
    assert not copied.excludes_entries
    assert copied.global_size() == 5
    assert CollectiveSpace(layout, borrowed, dtype=_fp()).excludes_entries
    ones[2] = 0
    assert CollectiveSpace(layout, ones, dtype=_fp()).excludes_entries


def test_empty_ownership_gives_neutral_values():
    spec = SPECS["vector"]
    layout = LayoutSpec(ndim=2, dims=DIMS, **spec)
    _, (x, y), _ = _filled(layout, spec, ["x", "y"], seed=17)
    out = _out(4)
    space = CollectiveSpace(layout, ((3, 3), (0, DIMS[1])), dtype=_fp(), lanes=4)

    assert space.dot(x, y) == 0.0
    assert space.norm(x) == 0.0
    assert space.norm(x, kind="inf") == 0.0
    assert space.global_size() == 0
    space.gram((x, y), (x, y), out)
    assert np.all(out.to_numpy() == 0.0)


@pytest.mark.parametrize(
    "strict", [pytest.param(True, marks=pytest.mark.bit_identity), False], ids=["strict", "fast"]
)
def test_nonfinite_owned_entry_gives_nan_and_unowned_one_is_ignored(strict):
    spec = SPECS["scalar"]
    layout = LayoutSpec(ndim=2, dims=DIMS, **spec)
    _, (x,), _ = _filled(layout, spec, ["x"], seed=19)
    space = CollectiveSpace(layout, ((0, 4), (0, DIMS[1])), dtype=_fp())

    x[6, 2] = math.inf  # outside the owned box
    assert math.isfinite(space.norm(x, kind="inf"))
    assert math.isfinite(space.norm(x))
    x[1, 3] = math.nan
    assert math.isnan(space.norm(x, kind="inf"))
    x[1, 3] = -math.inf
    assert math.isnan(space.norm(x, kind="inf"))
    assert not math.isfinite(space.dot(x, x))


def test_flag_slot_30_and_empty_slots():
    spec = SPECS["scalar"]
    layout = LayoutSpec(ndim=2, dims=DIMS, **spec)
    _, (x,), (xa,) = _filled(layout, spec, ["x"], seed=37)
    flags = _flags(31)
    space = CollectiveSpace(layout, dtype=_fp(), flags=31)
    norm = float(np.sqrt(np.sum(xa * xa)))

    _close(space.norm_checked(x, flags), norm, 0.0, _rtol())
    flags[30][None] = 1
    with pytest.raises(InvalidResidual) as err:
        space.norm_checked(x, flags)
    assert err.value.flag_index == 30
    # A slot this rank has no flag for is passed as None.
    with_none = (None,) * 30 + (flags[30],)
    with pytest.raises(InvalidResidual) as err:
        space.norm_checked(x, with_none)
    assert err.value.flag_index == 30
    flags[30][None] = 0
    _close(space.norm_checked(x, with_none), norm, 0.0, _rtol())
    with pytest.raises(ValueError):
        space.norm_checked(x, flags[:30])


# ---------------------------------------------------------------------------
# Precision: accumulators in the reduction dtype, never default_fp.
# ---------------------------------------------------------------------------


def test_f64_operands_under_f32_default_fp(taichi_suite_init):
    """2**24 + 1 is not an f32 value and 2**200 overflows f32: both must survive."""
    taichi_suite_init(default_fp=ti.f32)
    big = 2.0**24 + 1.0
    huge, tiny = 2.0**200, 2.0**-200
    layout = Layout.from_components((5, 4), (3,))
    x = ti.Vector.field(3, ti.f64, shape=(5, 4))
    y = ti.Vector.field(3, ti.f64, shape=(5, 4))
    xa = np.zeros((5, 4, 3))
    ya = np.zeros((5, 4, 3))
    xa[2, 1, 0], ya[2, 1, 0] = big, 1.0
    xa[4, 3, 2], ya[4, 3, 2] = huge, tiny
    x.from_numpy(xa)
    y.from_numpy(ya)
    out = _out(2, ti.f64)

    for owned in (None, ((0, 5), (0, 3))):
        space = CollectiveSpace(layout, owned, dtype=ti.f64, lanes=2)
        assert space.norm(x, kind="inf") == (huge if owned is None else big)
        dot = space.dot(x, y)
        assert dot == (big + 1.0 if owned is None else big)
        space.gram((x,), (y, x), out)
        assert out.to_numpy()[0] == dot


def test_f32_operands_accumulate_in_f64():
    """f32 fields: products and sums in f64, so 2**24 + 1 survives until ``out``."""
    layout = Layout.from_components((4,), ())
    x = ti.field(ti.f32, shape=4)
    x.from_numpy(np.array([4096.0, 1.0, 0.0, 0.0], dtype=np.float32))
    out64 = _out(1, ti.f64)
    space = CollectiveSpace(layout, dtype=np.float32, lanes=1)

    assert space.dot(x, x) == 2.0**24 + 1.0
    space.gram((x,), (x,), out64)
    assert out64[0] == 2.0**24 + 1.0


@pytest.mark.parametrize("value", [4097.0, 16777215.0])
def test_dot_precision_does_not_depend_on_ownership(taichi_suite_init, value):
    """f32 operands under default_fp=f64: 4097**2 = 16785409 is not an f32 value.

    The all-owned space and an all-ones mask must give the same exact product; the solver
    base, which multiplies in f32, gives the rounded one.
    """
    taichi_suite_init(default_fp=ti.f64)
    layout = Layout.from_components((5,), ())
    x = ti.field(ti.f32, shape=5)
    x.from_numpy(np.array([value, 0.0, 0.0, 0.0, 0.0], dtype=np.float32))
    exact = value * value
    assert float(np.float32(exact)) != exact
    spaces = (
        CollectiveSpace(layout, dtype=ti.f32),
        CollectiveSpace(layout, np.ones(5, dtype=np.int32), dtype=ti.f32),
        CollectiveSpace(layout, ((0, 5),), dtype=ti.f32),
        CollectiveSpace(layout, ((0, 4),), dtype=ti.f32),
    )
    for space in spaces:
        assert space.dot(x, x) == exact
        assert space.norm(x) == math.sqrt(exact)
        out = _out(1, ti.f64)
        space.gram((x,), (x,), out)
        assert out[0] == exact


def test_dtype_falls_back_to_the_layout_dtype():
    class Typed:
        ndim, dims, kind, dtype = 1, (4,), "scalar", np.float32

    assert CollectiveSpace(Typed()).dtype == ti.f32
    assert CollectiveSpace(Typed(), dtype=ti.f64).dtype == ti.f64
    assert CollectiveSpace(Layout.from_components((4,), ())).dtype == ti.f64

    class Bad:
        ndim, dims, kind, dtype = 1, (4,), "scalar", np.int32

    with pytest.raises(TypeError):
        CollectiveSpace(Bad())


def test_gram_signature_bound():
    # f32 reduction: (world * m)**2 <= 2**24, so world * m <= 4096.
    assert gram_signature_exact(2048, 2, 1, ti.f32)
    assert not gram_signature_exact(2049, 2, 1, ti.f32)
    assert gram_signature_exact(32, 128, 9, ti.f32)
    assert not gram_signature_exact(33, 128, 9, ti.f32)
    assert gram_signature_exact(4, 1, 1024, ti.f32)
    assert not gram_signature_exact(5, 1, 1024, ti.f32)
    # f64 reduction: world * m <= 94906265.
    assert gram_signature_exact(94906265, 1, 1, ti.f64) is False  # m is at least 2
    assert gram_signature_exact(47453132, 2, 1, ti.f64)
    assert not gram_signature_exact(47453133, 2, 1, ti.f64)
    assert gram_signature_exact(741455, 128, 9, ti.f64)
    assert not gram_signature_exact(741456, 128, 9, ti.f64)


def test_world_beyond_the_exact_signature_range_fails_at_the_first_call():
    layout = Layout.from_components((4,), ())
    x = ti.field(ti.f64, shape=4)
    space = CollectiveSpace(layout, None, ScalingReductions(10**8), lanes=2)
    with pytest.raises(CollectiveFailure, match="exact integer range"):
        space.dot(x, x)
    ok = CollectiveSpace(layout, None, ScalingReductions(1000), lanes=2)
    x.fill(1.0)
    assert ok.dot(x, x) == 4000.0


# ---------------------------------------------------------------------------
# Weighted mean.
# ---------------------------------------------------------------------------


def test_weighted_mean_divides_the_reduced_sums():
    space = CollectiveSpace(Layout.from_components((4,), ()))
    assert space.weighted_mean(3.0, 4.0) == 0.75
    assert space.weighted_mean(0.0, 2.0) == 0.0


@pytest.mark.parametrize(
    ("numerator", "weight"),
    [(1.0, 0.0), (1.0, -2.0), (1.0, math.nan), (1.0, math.inf), (0.0, -0.0)],
)
def test_weighted_mean_refuses_invalid_or_zero_weight(numerator, weight):
    space = CollectiveSpace(Layout.from_components((4,), ()))
    with pytest.raises(CollectiveFailure):
        space.weighted_mean(numerator, weight)


# ---------------------------------------------------------------------------
# Layout bridge, release and argument checking.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("components", "kind", "vec", "mat"),
    [((), "scalar", 1, 1), ((4,), "vector", 4, 1), ((3, 3), "matrix", 1, 3)],
)
def test_layout_from_components(components, kind, vec, mat):
    layout = Layout.from_components((6, 5, 4), components)
    assert (layout.ndim, layout.dims, layout.kind) == (3, (6, 5, 4), kind)
    assert (layout.vec_dim, layout.mat_dim) == (vec, mat)


@pytest.mark.parametrize(
    ("dims", "components"),
    [((4,), (2, 3)), ((4,), (2, 2, 2)), ((4,), (0,)), ((), ()), ((1, 1, 1, 1), ()), ((0,), ())],
)
def test_layout_from_components_refuses(dims, components):
    with pytest.raises(ValueError):
        Layout.from_components(dims, components)


def test_float_dtype_normalizes_and_refuses():
    for value in (ti.f32, np.float32, np.dtype("float32"), "float32"):
        assert float_dtype(value) == ti.f32
    for value in (ti.f64, np.float64, np.dtype("float64")):
        assert float_dtype(value) == ti.f64
    for value in (ti.f16, ti.i32, np.int64, np.complex128, np.float16, None):
        with pytest.raises(TypeError):
            float_dtype(value)


def test_release_frees_the_tree_and_is_idempotent():
    before = snode_trees_in_use()
    space = CollectiveSpace(Layout.from_components((4,), ()))
    assert snode_trees_in_use() == before + 1
    space.release()
    assert snode_trees_in_use() == before
    space.release()
    assert snode_trees_in_use() == before


def _layout():
    return LayoutSpec(ndim=2, dims=DIMS, kind="scalar")


@pytest.mark.parametrize(
    "bounds",
    [
        ((0, 3),),
        ((0, 3), (0, 3), (0, 1)),
        ((0, 10), (0, 7)),
        ((-1, 3), (0, 7)),
        ((4, 3), (0, 7)),
        ((0, 3.5), (0, 7)),
    ],
)
def test_invalid_bounds_are_refused(bounds):
    with pytest.raises((ValueError, TypeError)):
        CollectiveSpace(_layout(), bounds)


def test_masks_of_the_wrong_shape_or_type_are_refused():
    with pytest.raises(ValueError):
        CollectiveSpace(_layout(), np.ones((DIMS[0], DIMS[1] + 1), dtype=np.int32))
    with pytest.raises(ValueError):
        CollectiveSpace(_layout(), ti.field(ti.i32, shape=(DIMS[1], DIMS[0])))
    with pytest.raises(TypeError):
        CollectiveSpace(_layout(), ti.field(ti.f32, shape=DIMS))


def test_layouts_are_checked():
    class Partial:
        ndim = 2
        dims = DIMS

    with pytest.raises(TypeError, match="kind"):
        CollectiveSpace(Partial())

    class ScalarOnly:
        ndim, dims, kind = 1, (4,), "scalar"

    # A scalar layout needs neither vec_dim nor mat_dim.
    CollectiveSpace(ScalarOnly()).release()
    with pytest.raises(ValueError):
        CollectiveSpace(LayoutSpec(ndim=1, dims=(4,), kind="vector", vec_dim=0))
    with pytest.raises(ValueError):
        CollectiveSpace(LayoutSpec(ndim=2, dims=(2**16, 2**15), kind="scalar"))
    with pytest.raises(TypeError):
        CollectiveSpace(_layout(), dtype=ti.i32)


def test_provider_that_is_not_a_reduction_provider_is_refused():
    with pytest.raises(TypeError):
        CollectiveSpace(_layout(), None, object())


def test_unknown_norm_kind_and_bad_gram_calls_are_refused():
    layout = _layout()
    solver = MINRESSolver(layout, dtype=_fp())
    (x,) = new_fields(solver, ["x"])
    vec = ti.Vector.field(2, _fp(), shape=DIMS)
    out = _out(2)
    space = CollectiveSpace(layout, dtype=_fp(), lanes=2)
    with pytest.raises(ValueError):
        space.norm(x, kind="l1")
    with pytest.raises(ValueError):
        space.gram((x, x, x), (x,), out)
    with pytest.raises(ValueError):
        space.gram((x, x), (x,), _out(1))
    with pytest.raises(ValueError):
        space.gram((x,), (x,), ti.field(ti.i32, shape=4))
    with pytest.raises(ValueError):
        space.gram((x,), (x,), ti.Vector.field(2, ti.f64, shape=4))
    with pytest.raises(ValueError):
        space.gram((vec,), (vec,), out)
    with pytest.raises(ValueError):
        space.norm_checked(x, _flags(1))
    assert np.all(out.to_numpy() == SENTINEL)


def test_serial_reduce_lanes_checks_like_a_multi_rank_provider():
    floats = ti.field(ti.f64, shape=4)
    ints = ti.field(ti.i32, shape=4)
    SERIAL_REDUCTIONS.reduce_lanes(floats, 4, "sum")
    SERIAL_REDUCTIONS.reduce_lanes(ints, 2, "or")
    with pytest.raises(TypeError):
        SERIAL_REDUCTIONS.reduce_lanes(floats, 2, "or")
    with pytest.raises(ValueError):
        SERIAL_REDUCTIONS.reduce_lanes(ti.Vector.field(2, ti.f64, shape=4), 2, "sum")
    with pytest.raises(ValueError):
        SERIAL_REDUCTIONS.reduce_lanes(floats, 5, "sum")
    with pytest.raises(TypeError):
        SERIAL_REDUCTIONS.reduce_lanes(floats, 1.0, "sum")
