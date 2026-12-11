"""``BlockOrthogonalizer``: rank compression, coefficient transforms and metric orthonormality agree across the batched, serial and fused schedules, with Kahan-accurate reductions under fast math."""

import gc
import math

import numpy as np
import pytest
import taichi as ti

from tisolvers.eigen import BlockOrthogonalizer

pytestmark = pytest.mark.unit


MODES = ["compress_device", "compress_device_reference"]


EPS = np.finfo(np.float64).eps


def compress(a, mode, order_value=None, **kwargs):
    n, c = a.shape
    source = ti.field(ti.f64, shape=(n, c))
    source.from_numpy(a)
    order = ti.field(ti.i32, shape=())
    order[None] = c if order_value is None else order_value
    orth = BlockOrthogonalizer(n, c, **kwargs)
    getattr(orth, mode)(source, order)
    rank = orth.rank[None]
    return {
        "orth": orth,
        "rank": rank,
        "invalid": orth.invalid[None],
        "basis": orth.basis.to_numpy()[:, :rank],
        "transform": orth.transform.to_numpy()[:, :rank],
    }


def accepted_columns(transform):
    """Source column accepted at each rank slot (last nonzero transform row)."""
    return [int(np.nonzero(transform[:, k])[0].max()) for k in range(transform.shape[1])]


def prefix_gap_bounds(a, transform, matrix=None):
    """Rounding bound on the (B-)projector gap between two valid bases, per leading prefix.

    A column accepted with relative residual ``delta`` (the B-norm of what is left after
    projecting out the earlier columns, over the column's own B-norm) has its direction
    fixed only to about ``eps / delta``: the projection rounds every entry at ``eps``
    times the column's scale. The transform entry ``t[j, k]`` of the column ``j``
    accepted at slot ``k`` is ``1 / ||residual||_B``, so ``1 / delta = ||a_j||_B t[j, k]``.
    Schedules that reduce in different orders (parallel sums on CUDA) differ by that
    much, which is ~1e-6 for the 1e-10 near-duplicates. ``sqrt(n)`` counts the rounding
    of an n-term dot product as a random walk and 4 is headroom: measured gaps reach
    0.5 ``eps / delta`` on CUDA and 3.2 ``eps`` on well-conditioned inputs on the CPU.
    """
    weighted = a if matrix is None else matrix @ a
    norms = np.sqrt(np.einsum("ij,ij->j", a, weighted))
    accepted = accepted_columns(transform)
    inverse_delta = np.maximum.accumulate(
        [norms[j] * abs(transform[j, k]) for k, j in enumerate(accepted)]
    )
    return 4 * np.sqrt(a.shape[0]) * EPS * inverse_delta


def check_certificates(a, out, order_value=None):
    """Orthonormality and the backward-stable basis = source @ transform identity."""
    rank, u, t = out["rank"], out["basis"], out["transform"]
    used = a.copy()
    if order_value is not None:
        used[:, order_value:] = 0.0
    assert np.isfinite(u).all() and np.isfinite(t).all()
    assert np.linalg.norm(u.T @ u - np.eye(rank)) <= 1e-14
    # Upper-triangular coefficients in acceptance order (Gram-Schmidt QR).
    accepted = accepted_columns(t)
    assert accepted == sorted(accepted)
    for k, j in enumerate(accepted):
        assert t[j, k] > 0
        assert np.all(t[j + 1 :, k] == 0)
    bound = 8 * a.shape[1] * EPS * (np.abs(used) @ np.abs(t))
    assert np.all(np.abs(used @ t - u) <= bound + 1e-300)


@pytest.mark.parametrize("mode", MODES)
def test_rank_compression_preserves_first_columns_and_cached_image_transform(mode):
    n, c = 529, 6
    rng = np.random.default_rng(333)
    a = rng.normal(size=(n, c))
    a[:, 2] = a[:, 0] + 2 * a[:, 1]
    a[:, 3] *= 1e100
    a[:, 4] *= 1e-100
    out = compress(a, mode)
    assert out["invalid"] == 0
    rank = out["rank"]
    assert rank == 5
    u, transform = out["basis"], out["transform"]
    np.testing.assert_allclose(u.T @ u, np.eye(rank), atol=2e-13)
    np.testing.assert_allclose(a @ transform, u, atol=2e-13)
    image = np.linspace(0.5, 3, n)[:, None] * a
    np.testing.assert_allclose(image @ transform, np.linspace(0.5, 3, n)[:, None] * u, atol=1e-12)
    np.testing.assert_allclose(u[:, 0], a[:, 0] / np.linalg.norm(a[:, 0]), atol=1e-14)
    check_certificates(a, out)


# The subnormal block is built from its bit pattern, never from a float literal
# or a float operation: Taichi's CPU runtime leaves flush-to-zero /
# denormals-are-zero set on the host thread after ``ti.init``, so a module
# compiled afterwards parses ``1e-310`` as ``0.0`` and any host float
# comparison treats a subnormal as zero (the test then passed only from stale
# bytecode). A bit move is immune. See lesson L398.
SUBNORMAL_BITS = np.uint64(0x0000_1000_0000_0000)


def _bad_block(bad, shape):
    if bad == "subnormal":
        return np.full(shape, SUBNORMAL_BITS, dtype=np.uint64).view(np.float64)
    return np.full(shape, bad)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("bad", [np.nan, np.inf, "subnormal"], ids=["nan", "inf", "subnormal"])
def test_invalid_or_unrepresentable_transform_fails_and_reuse_resets(bad, mode):
    source = ti.field(ti.f64, shape=(10, 2))
    order = ti.field(ti.i32, shape=())
    order[None] = 2
    orth = BlockOrthogonalizer(10, 2)
    compress_fn = getattr(orth, mode)
    block = _bad_block(bad, (10, 2))
    assert np.all(block.view(np.uint64) != 0)  # bitwise: immune to the host DAZ mode
    source.from_numpy(block)
    compress_fn(source, order)
    assert orth.invalid[None] == 1
    source.from_numpy(np.eye(10, 2))
    compress_fn(source, order)
    assert orth.invalid[None] == 0
    assert orth.rank[None] == 2


# Column scale rule, pinned on every schedule (fused is the CPU default, per
# column the CUDA default). Values are built from bits, as above.
SCHEDULES = ["compress_device_fused", "compress_device_columns", "compress_device_reference"]
REFUSED_SCALE_BITS = {
    "smallest_subnormal": 0x0000_0000_0000_0001,
    "two_pow_minus_1030": 0x0000_1000_0000_0000,
    "two_pow_minus_1024": 0x0004_0000_0000_0000,  # reciprocal overflows
    "smallest_finite_reciprocal": 0x0004_0000_0000_0001,  # 2**-1024 + 2**-1074
    "largest_subnormal": 0x000F_FFFF_FFFF_FFFF,
}
SMALLEST_NORMAL_BITS = 0x0010_0000_0000_0000
SIGN_BIT = 0x8000_0000_0000_0000


def _column_from_bits(n, entries):
    """``(n, 1)`` f64 column with ``{row: bits}`` set and every other entry +0.0."""
    column = np.zeros((n, 1), dtype=np.uint64)
    for row, bits in entries.items():
        column[row, 0] = np.uint64(bits)
    return column.view(np.float64)


@pytest.mark.parametrize("mode", SCHEDULES)
@pytest.mark.parametrize("name", list(REFUSED_SCALE_BITS))
def test_subnormal_column_scale_is_refused_before_acceptance(name, mode):
    """A non-zero subnormal scale raises ``invalid`` and the column is never accepted.

    The column holds the scale itself, a negative copy of it and a smaller
    subnormal, so the maximum has to ignore sign and order the subnormals.
    """
    bits = REFUSED_SCALE_BITS[name]
    a = _column_from_bits(12, {2: bits, 7: bits | SIGN_BIT, 9: bits >> 1})
    out = compress(a, mode)
    assert out["invalid"] == 1
    assert out["rank"] == 0
    assert not out["orth"].transform.to_numpy().any()


@pytest.mark.parametrize("mode", SCHEDULES)
def test_smallest_normal_column_scale_is_accepted(mode):
    a = _column_from_bits(12, {4: SMALLEST_NORMAL_BITS | SIGN_BIT, 8: 0x1})
    out = compress(a, mode)
    assert out["invalid"] == 0
    assert out["rank"] == 1
    assert out["basis"][4, 0] == -1.0
    # 1 / 2**-1022 = 2**1022, exactly.
    assert out["transform"].view(np.uint64)[0, 0] == np.uint64(0x7FD0_0000_0000_0000)


@pytest.mark.parametrize("mode", SCHEDULES)
def test_signed_zero_column_counts_as_zero(mode):
    a = np.zeros((12, 2), dtype=np.uint64)
    a[::2, 0] = np.uint64(SIGN_BIT)  # -0.0
    a[3, 1] = np.ones(1).view(np.uint64)[0]
    out = compress(a.view(np.float64), mode)
    assert out["invalid"] == 0
    assert out["rank"] == 1
    assert accepted_columns(out["transform"]) == [1]


@pytest.mark.parametrize("mode", SCHEDULES)
@pytest.mark.parametrize(
    "bad",
    [0x7FF8_0000_0000_0000, 0xFFF8_0000_0000_0001, 0x7FF0_0000_0000_0000, 0xFFF0_0000_0000_0000],
    ids=["nan", "negative_nan", "inf", "neg_inf"],
)
@pytest.mark.parametrize("partner", [0x0, 0x0000_1000_0000_0000, 0x7FEF_FFFF_FFFF_FFFF])
def test_nonfinite_column_scale_is_refused_whatever_the_rest(bad, partner, mode):
    """NaN and infinity raise ``invalid`` with zero, subnormal or largest-finite company."""
    a = np.zeros((12, 2), dtype=np.uint64)
    a[5, 0] = np.uint64(bad)
    a[6, 0] = np.uint64(partner)
    a[1, 1] = np.ones(1).view(np.uint64)[0]
    out = compress(a.view(np.float64), mode)
    assert out["invalid"] == 1
    assert out["rank"] == 0


@pytest.mark.parametrize("mode", MODES)
def test_zero_columns_are_rank_deficient(mode):
    out = compress(np.zeros((10, 2)), mode)
    assert out["rank"] == 0
    assert out["invalid"] == 0


def _qualification_inputs():
    rng = np.random.default_rng(2026)
    n = 529
    yield "existing", None, _existing(rng, n)
    yield "random_b4", None, rng.normal(size=(n, 12))
    base = rng.normal(size=(n, 4))
    near = np.column_stack(
        [
            base,
            base[:, :3] + 1e-6 * rng.normal(size=(n, 3)),
            base[:, :2] + 1e-10 * rng.normal(size=(n, 2)),
            base[:, 1:4] @ np.array([1.0, -2.0, 3.0]),
            base[:, 0] * 3.0,
        ]
    )
    yield "near_and_exact_clusters", None, near
    yield "identical_columns", None, np.repeat(rng.normal(size=(n, 1)), 5, axis=1)
    graded = rng.normal(size=(n, 12)) * np.geomspace(1e-150, 1e150, 12)
    graded[:, 7] = graded[:, 2] * 1e40 + graded[:, 5] * 1e-30
    yield "graded_with_dependency", None, graded
    yield "short_order", 7, rng.normal(size=(n, 12))
    blocky = rng.normal(size=(600, 24)) * np.geomspace(1e-8, 1e8, 24)
    blocky[:, 20:] = blocky[:, :4] @ rng.normal(size=(4, 4))
    yield "b8_n600_dependent_tail", None, blocky


def _existing(rng, n):
    a = rng.normal(size=(n, 6))
    a[:, 2] = a[:, 0] + 2 * a[:, 1]
    a[:, 3] *= 1e100
    a[:, 4] *= 1e-100
    return a


EXPECTED_RANK = {
    "existing": 5,
    "random_b4": 12,
    "near_and_exact_clusters": 9,
    "identical_columns": 1,
    "graded_with_dependency": 11,
    "short_order": 7,
    "b8_n600_dependent_tail": 20,
}


@pytest.mark.parametrize(
    "name, order_value, a",
    list(_qualification_inputs()),
    ids=lambda v: v if isinstance(v, str) else "",
)
def test_batched_schedule_matches_serial_reference(name, order_value, a):
    batched = compress(a, "compress_device", order_value)
    reference = compress(a, "compress_device_reference", order_value)
    for out in (batched, reference):
        assert out["invalid"] == 0
        assert out["rank"] == EXPECTED_RANK[name]
        check_certificates(a, out, order_value)
    # Identical rank decisions, column by column.
    assert accepted_columns(batched["transform"]) == accepted_columns(reference["transform"])
    # Same spanned subspaces for every leading prefix.
    u, v = batched["basis"], reference["basis"]
    bounds = prefix_gap_bounds(a, reference["transform"])
    for k in range(1, batched["rank"] + 1):
        projector_gap = u[:, :k] @ u[:, :k].T - v[:, :k] @ v[:, :k].T
        assert np.linalg.norm(projector_gap, 2) <= bounds[k - 1]
    # Well-separated inputs agree to rounding in basis and transform.
    if name in ("existing", "random_b4", "identical_columns", "short_order"):
        np.testing.assert_allclose(u, v, atol=1e-14)
        scale = np.abs(reference["transform"]).max(axis=0)
        np.testing.assert_allclose(
            batched["transform"] / scale, reference["transform"] / scale, atol=1e-13
        )


@pytest.mark.parametrize("tolerance", [1e-12, 1e-8])
def test_rank_tolerance_edge_decided_identically(tolerance):
    rng = np.random.default_rng(71)
    q, _ = np.linalg.qr(rng.normal(size=(529, 4)))

    def residual_column(ratio):
        # ||x - P x|| / ||x|| = ratio after projecting out span(q0, q1).
        r = ratio * np.sqrt(2.0) / np.sqrt(1.0 - ratio**2)
        return q[:, 0] + q[:, 1] + r * q[:, 3]

    a = np.column_stack(
        [q[:, 0], q[:, 1], residual_column(0.9 * tolerance), residual_column(1.1 * tolerance)]
    )
    for mode in MODES:
        out = compress(a, mode, rank_tolerance=tolerance)
        assert out["invalid"] == 0
        assert out["rank"] == 3, mode
        assert accepted_columns(out["transform"]) == [0, 1, 3], mode
        check_certificates(a, out)


@pytest.mark.parametrize(
    "where, value, expected_rank",
    [(3, np.nan, 3), (3, np.inf, 3), (0, -np.inf, 0), (4, "subnormal", 4)],
    ids=["nan", "inf", "neg_inf", "subnormal"],
)
def test_nonfinite_column_mid_block_fails_identically(where, value, expected_rank):
    a = np.random.default_rng(8).normal(size=(64, 6))
    if value == "subnormal":
        a[:, where] = _bad_block(value, a.shape[0])  # bitwise: immune to the host DAZ mode
    else:
        a[17, where] = value
    for mode in MODES:
        out = compress(a, mode)
        assert out["invalid"] == 1, mode
        assert out["rank"] == expected_rank, mode


def test_coefficient_overflow_is_flagged_by_both_schedules():
    n = 32
    a = np.zeros((n, 3))
    a[0, 0] = 1e-300
    a[0, 1] = 1e300
    a[1, 1] = 1e290
    a[2, 2] = 1.0
    for mode in MODES:
        out = compress(a, mode)
        assert out["invalid"] == 1, mode
        assert out["rank"] >= 1, mode


@pytest.mark.parametrize("metric", [False, True])
def test_float_entry_count_matches_allocated_fields(metric):
    for size, capacity in [(1, 1), (255, 3), (257, 12), (2048, 96)]:
        orth = BlockOrthogonalizer(size, capacity, metric=metric)
        entries = {"f64": 0, "i32": 0}
        for value in vars(orth).values():
            if isinstance(value, ti.Field):
                key = "f64" if value.dtype == ti.f64 else "i32"
                entries[key] += int(np.prod(value.shape)) if value.shape else 1
        assert entries["f64"] == BlockOrthogonalizer.float_entries(size, capacity, metric)
        assert entries["i32"] == BlockOrthogonalizer.integer_entries(capacity, metric)


# Metric mode: B-orthonormal basis, B-images of the basis, B-norm rank test.


def _metrics(n):
    rng = np.random.default_rng(404)
    diagonal = np.diag(rng.uniform(0.5, 50.0, n))
    factor = rng.normal(size=(n, n)) / np.sqrt(n) + 0.3 * np.eye(n)
    return {"diagonal": diagonal, "dense": factor.T @ factor + 0.1 * np.eye(n)}


def metric_action(matrix):
    """Block ``image = B basis`` over every column (zero columns map to zero)."""
    n = matrix.shape[0]
    storage = ti.field(ti.f64, shape=(n, n))
    storage.from_numpy(matrix)

    @ti.kernel
    def apply(image: ti.template(), basis: ti.template()):
        for i, j in image:
            value = ti.cast(0.0, ti.f64)
            for k in range(n):
                value += storage[i, k] * basis[k, j]
            image[i, j] = value

    return apply


def compress_metric(a, matrix, mode, order_value=None, apply=None):
    n, c = a.shape
    source = ti.field(ti.f64, shape=(n, c))
    source.from_numpy(a)
    order = ti.field(ti.i32, shape=())
    order[None] = c if order_value is None else order_value
    orth = BlockOrthogonalizer(n, c, metric=True)
    getattr(orth, mode)(source, order, apply or metric_action(matrix))
    rank = orth.rank[None]
    return {
        "orth": orth,
        "rank": rank,
        "invalid": orth.invalid[None],
        "basis": orth.basis.to_numpy()[:, :rank],
        "image": orth.image.to_numpy()[:, :rank],
        "transform": orth.transform.to_numpy()[:, :rank],
        "tail": (orth.basis.to_numpy()[:, rank:], orth.transform.to_numpy()[:, rank:]),
    }


@pytest.mark.parametrize("metric", ["diagonal", "dense"])
@pytest.mark.parametrize(
    "name, order_value, a",
    list(_qualification_inputs()),
    ids=lambda v: v if isinstance(v, str) else "",
)
def test_metric_schedules_agree_and_are_b_orthonormal(name, order_value, a, metric):
    matrix = _metrics(a.shape[0])[metric]
    used = a.copy()
    if order_value is not None:
        used[:, order_value:] = 0.0
    outputs = [compress_metric(a, matrix, mode, order_value) for mode in MODES]
    for out in outputs:
        rank, u, t = out["rank"], out["basis"], out["transform"]
        assert out["invalid"] == 0
        assert rank == EXPECTED_RANK[name]
        assert np.isfinite(u).all() and np.isfinite(t).all()
        # ||U^T B U - I||_F on the host, with an independent B application.
        assert np.linalg.norm(u.T @ matrix @ u - np.eye(rank)) <= 1e-13
        # Kept images are B U (carried through the sweep, not re-applied).
        image_scale = np.abs(matrix @ u).max()
        assert np.abs(out["image"] - matrix @ u).max() <= 1e-13 * image_scale
        # transform still maps the source to the final basis.
        bound = 64 * a.shape[1] * EPS * (np.abs(used) @ np.abs(t))
        assert np.all(np.abs(used @ t - u) <= bound + 1e-300)
        assert not out["tail"][0].any() and not out["tail"][1].any()
    batched, reference = outputs
    assert accepted_columns(batched["transform"]) == accepted_columns(reference["transform"])
    u, v = batched["basis"], reference["basis"]
    bounds = prefix_gap_bounds(a, reference["transform"], matrix)
    for k in range(1, batched["rank"] + 1):
        gap = u[:, :k] @ u[:, :k].T @ matrix - v[:, :k] @ v[:, :k].T @ matrix
        assert np.linalg.norm(gap, 2) <= bounds[k - 1]


@pytest.mark.parametrize("mode", MODES)
def test_metric_rank_test_uses_the_b_norm_of_the_working_column(mode):
    """Euclidean-independent columns spanning a numerically B-null direction lose rank."""
    n = 16
    a = np.zeros((n, 3))
    a[0, 0] = a[1, 0] = 1.0
    a[0, 1], a[1, 1] = 1.0, -1.0
    a[2, 2] = 1.0
    matrix = np.eye(n)
    matrix[1, 1] = 1e-30
    out = compress_metric(a, matrix, mode)
    assert out["invalid"] == 0
    assert out["rank"] == 2
    assert accepted_columns(out["transform"]) == [0, 2]
    assert np.linalg.norm(out["basis"].T @ matrix @ out["basis"] - np.eye(2)) <= 1e-14
    # The Euclidean schedule alone keeps all three columns.
    assert compress(a, mode)["rank"] == 3


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_nonfinite_metric_image_is_invalid_and_reuse_resets(mode, bad):
    n, c = 20, 3
    a = np.random.default_rng(3).normal(size=(n, c))
    poison = ti.field(ti.f64, shape=())
    poison[None] = bad

    @ti.kernel
    def broken(image: ti.template(), basis: ti.template()):
        for i, j in image:
            image[i, j] = basis[i, j] * poison[None]

    out = compress_metric(a, None, mode, apply=broken)
    assert out["invalid"] == 1 and out["rank"] == 0
    poison[None] = 2.0
    orth = out["orth"]
    source = ti.field(ti.f64, shape=(n, c))
    source.from_numpy(a)
    order = ti.field(ti.i32, shape=())
    order[None] = c
    getattr(orth, mode)(source, order, broken)
    assert orth.invalid[None] == 0 and orth.rank[None] == c
    u = orth.basis.to_numpy()
    np.testing.assert_allclose(2.0 * u.T @ u, np.eye(c), atol=1e-14)


def test_metric_argument_must_match_mode():
    source = ti.field(ti.f64, shape=(8, 2))
    order = ti.field(ti.i32, shape=())
    order[None] = 2
    with pytest.raises(ValueError):
        BlockOrthogonalizer(8, 2, metric=True).compress_device(source, order)
    with pytest.raises(ValueError):
        BlockOrthogonalizer(8, 2).compress_device(source, order, metric_action(np.eye(8)))


RTOL = 1e-13


def _inputs():
    rng = np.random.default_rng(2026)
    n = 529
    base = rng.normal(size=(n, 4))
    yield "random", rng.normal(size=(n, 12))
    yield (
        "clusters",
        np.column_stack(
            [
                base,
                base[:, :3] + 1e-6 * rng.normal(size=(n, 3)),
                base[:, :2] + 1e-10 * rng.normal(size=(n, 2)),
                base[:, 1:4] @ np.array([1.0, -2.0, 3.0]),
                base[:, 0] * 3.0,
            ]
        ),
    )
    graded = rng.normal(size=(n, 12)) * np.geomspace(1e-150, 1e150, 12)
    graded[:, 7] = graded[:, 2] * 1e40 + graded[:, 5] * 1e-30
    yield "graded", graded
    yield "repeated", np.repeat(rng.normal(size=(n, 1)), 5, axis=1)
    bad = rng.normal(size=(n, 6))
    bad[17, 3] = np.nan
    yield "nonfinite", bad


def _metric_action(diagonal):
    weights = ti.field(ti.f64, shape=len(diagonal))
    weights.from_numpy(diagonal)

    @ti.kernel
    def apply(image: ti.template(), basis: ti.template()):
        for i, j in image:
            image[i, j] = weights[i] * basis[i, j]

    return apply


def _compress(a, mode, metric):
    n, c = a.shape
    source = ti.field(ti.f64, shape=(n, c))
    source.from_numpy(a)
    order = ti.field(ti.i32, shape=())
    order[None] = c
    orth = BlockOrthogonalizer(n, c, metric=metric)
    if metric:
        action = _metric_action(np.linspace(0.5, 50.0, n))
        getattr(orth, mode)(source, order, action)
    else:
        getattr(orth, mode)(source, order)
    out = {
        "rank": int(orth.rank[None]),
        "invalid": int(orth.invalid[None]),
        "basis": orth.basis.to_numpy(),
        "transform": orth.transform.to_numpy(),
    }
    if metric:
        out["image"] = orth.image.to_numpy()
        out["metric_diagonal"] = np.linspace(0.5, 50.0, n)
    return out


def _column_amplification(a, unfused, key="basis"):
    """Per kept column ``k``: ``kappa_k = || |A| |t_k| || / || A t_k ||``.

    ``basis[:, k] = A @ transform[:, k]``; the rounding error of that
    combination is bounded componentwise by ``gamma * |A| |t_k|``, so
    ``kappa_k`` is how much the column's own conditioning amplifies one
    rounding: about 1 for a well-separated column, ``1e10`` for a column
    that is ``base + 1e-10 * noise`` and keeps only the ``1e-10`` part.
    """
    rank = unfused["rank"]
    t = unfused["transform"][: a.shape[1], :rank]
    combined = np.abs(np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)) @ np.abs(t)
    norms = np.linalg.norm(unfused["basis"][:, :rank], axis=0)
    if key == "image":  # image = M basis: the same bound through |M|
        combined = unfused["metric_diagonal"][:, None] * combined
        norms = np.linalg.norm(unfused["image"][:, :rank], axis=0)
    return np.linalg.norm(combined, axis=0) / norms


def _assert_close(fused, unfused, exact, a=None):
    assert fused["rank"] == unfused["rank"]
    assert fused["invalid"] == unfused["invalid"]
    if not exact and a is not None and unfused["rank"] and not unfused["invalid"]:
        # Fused and unfused CGS2 are the same algorithm in different kernels.
        # LLVM may contract different mul/add pairs into FMAs in each (it does
        # on x86-64; arm64 happened to be bitwise in the Euclidean lane), so
        # they agree to rounding, scaled by each column's own conditioning,
        # not to a fixed relative 1e-13 per entry: on the 1e-10 cluster
        # column a 1-ulp difference legitimately grows to ~1e-6.
        # ``8 * c * eps`` covers the c projections (two passes) of CGS2;
        # for kappa ~ 1 that is ~2e-14, tighter than RTOL.
        rank = unfused["rank"]
        unit = 8.0 * a.shape[1] * np.finfo(np.float64).eps
        for key in ("basis", "transform", "image"):
            if key not in fused:
                continue
            amp = _column_amplification(a, unfused, "image" if key == "image" else "basis")
            bound = unit * amp
            got, want = fused[key][:, :rank], unfused[key][:, :rank]
            diff = np.linalg.norm(got - want, axis=0)
            scale = np.linalg.norm(want, axis=0)
            assert np.all(diff <= bound * scale), (key, diff / scale, bound)
            np.testing.assert_allclose(
                fused[key][:, rank:], unfused[key][:, rank:], rtol=RTOL, atol=0, err_msg=key
            )
        return
    for key in ("basis", "transform", "image"):
        if key not in fused:
            continue
        if exact:
            np.testing.assert_array_equal(fused[key], unfused[key], err_msg=key)
        else:
            np.testing.assert_allclose(fused[key], unfused[key], rtol=RTOL, atol=0, err_msg=key)


@pytest.mark.parametrize("metric", [False, True], ids=["euclidean", "metric"])
@pytest.mark.parametrize("name, a", list(_inputs()), ids=lambda v: v if isinstance(v, str) else "")
def test_fused_orthogonalization_matches_the_unfused_columns(name, a, metric):
    fused = _compress(a, "compress_device", metric)
    unfused = _compress(a, "compress_device_columns", metric)
    _assert_close(fused, unfused, exact=False, a=a)
    if name == "nonfinite":
        assert fused["invalid"] == 1
    else:
        assert fused["invalid"] == 0 and fused["rank"] >= 1


def test_fused_orthogonalization_is_bitwise_under_strict_math():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, fast_math=False)
    assert not BlockOrthogonalizer(8, 2).guarded
    for metric in (False, True):
        for _, a in _inputs():
            fused = _compress(a, "compress_device", metric)
            unfused = _compress(a, "compress_device_columns", metric)
            _assert_close(fused, unfused, exact=True)


CHUNK = 256


N = 16 * CHUNK  # 16 chunks: orthogonality scale 2^-2 makes sum(x^2) ~ 1


def tail_terms(root=False):
    chunk = np.full(CHUNK, 2.0**-27 if root else 2.0**-54)
    chunk[0] = 1.0
    return np.tile(chunk, N // CHUNK)


def relative_error(value, reference):
    return abs(value - reference) / abs(reference)


def naive_relative_error(terms):
    parts = terms.reshape(-1, CHUNK)
    acc = np.zeros(parts.shape[0])
    for j in range(CHUNK):
        acc = acc + parts[:, j]
    total = 0.0
    for value in acc:
        total += float(value)
    return relative_error(total, math.fsum(terms.tolist()))


def orthogonalizer_dot(terms):
    orth = BlockOrthogonalizer(N, 1)
    orth.basis.from_numpy(np.ones((N, 1)))
    orth.scratch.from_numpy(terms)
    orth.rank[None] = 1
    orth._sum_parts(0)
    orth._fold(1)
    return float(orth.dots[0])


def test_orthogonalizer_reductions_keep_kahan_accuracy_under_fast_math():
    terms = tail_terms()
    reference = math.fsum(terms.tolist())
    assert naive_relative_error(terms) > 1e-14  # the input defeats plain summation
    assert relative_error(orthogonalizer_dot(terms), reference) <= 2.3e-16

    roots = tail_terms(root=True)
    source = ti.field(ti.f64, shape=(N, 1))
    order = ti.field(ti.i32, shape=())
    order[None] = 1
    source.from_numpy(roots[:, None])
    orth = BlockOrthogonalizer(N, 1)
    orth._reset()
    orth._compress_column(source, order, 0)
    assert relative_error(float(orth.original[None]), reference) <= 2.3e-16

    metric = BlockOrthogonalizer(N, 1, metric=True)
    metric._reset()
    metric.basis.from_numpy(np.ones((N, 1)))
    metric.image.from_numpy(terms[:, None])
    metric.rank[None] = 1
    metric._metric_column(0)
    assert relative_error(float(metric.original[None]), reference) <= 2.3e-16


def test_strict_and_fast_math_reductions_agree():
    terms = tail_terms()
    fast = orthogonalizer_dot(terms)
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, fast_math=False)
    assert not BlockOrthogonalizer(N, 1).guarded
    strict = orthogonalizer_dot(terms)
    assert relative_error(fast, strict) <= 2.3e-16
