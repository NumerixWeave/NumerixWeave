"""``CollectiveSpace`` on emulated ranks against NumPy over the concatenated unique rows.

Each emulated rank (``_helpers.fake_ranks.LockstepWorld``) holds a piece of a global field
with ghost copies of its neighbours' rows, and owns a subset of what it holds: an x-slab
box on a 2-D grid, or a mask over the nodes of a 1-D "mesh" in which shared nodes are
replicated on several ranks and owned by the lowest one. One rank owns nothing (its storage
is ghosts only) and must still take part in every collective with neutral values. The
spaces are built on the main thread, as Taichi allocates fields there; their first
collective call checks that the ranks agree.

The oracle concatenates every rank's owned rows, checks that they reproduce the global
array exactly once, and evaluates dot, norms, Gram matrices, sizes and weighted means on
it. Tolerance per quantity: ``|d - s| <= rtol |s| + rtol max|s|`` with rtol 1e-10 (f64) or
1e-5 (f32), and every rank must return bitwise identical values. A deliberately broken
ownership (a ghost row owned twice) must fail the same check by more than 10^3 times the
tolerance. Calls that disagree across ranks must fail on every rank; those tests use
``FoldingRankReductions``, in which each rank folds the gathered rows itself.
"""

import math

import numpy as np
import pytest
import taichi as ti
from _helpers.fake_ranks import FoldingRankReductions, LockstepWorld

from tisolvers.linear import LayoutSpec
from tisolvers.utils.collective import CollectiveFailure, CollectiveSpace
from tisolvers.utils.layout import Layout
from tisolvers.utils.partials import InvalidResidual

NX, NY = 13, 5
#: Owned x-rows per rank; rank 1 owns nothing but still holds two ghost rows.
SLABS = ((0, 4), (4, 4), (4, 6), (6, 13))
#: Nodes held per rank on the 1-D mesh; a node is owned by the lowest rank holding it.
#: Rank 1 holds only nodes rank 0 owns.
NODES = (tuple(range(0, 7)), (5, 6), tuple(range(6, 13)), tuple(range(11, 17)))
N_NODES = 17
SPECS = {
    "scalar": {"kind": "scalar"},
    "vector": {"kind": "vector", "vec_dim": 3},
    "matrix": {"kind": "matrix", "mat_dim": 3},
}
FIELDS = ("x", "y", "z", "w")
GRAM_X = ("x", "y", "z")
GRAM_Y = ("x", "w")
GRAM_LANES = len(GRAM_X) * len(GRAM_Y)
NUM_FLAGS = 31
SENTINEL = 99.0


def _fp():
    return ti.lang.impl.current_cfg().default_fp


def _rtol() -> float:
    return 1e-5 if _fp() == ti.f32 else 1e-10


def _np_dtype():
    return np.float32 if _fp() == ti.f32 else np.float64


def _components(spec) -> tuple[int, ...]:
    if spec["kind"] == "vector":
        return (spec["vec_dim"],)
    if spec["kind"] == "matrix":
        return (spec["mat_dim"], spec["mat_dim"])
    return ()


def _bits(values) -> bytes:
    return np.asarray(values, dtype=np.float64).tobytes()


def _error_bound(expected: np.ndarray, rtol: float) -> np.ndarray:
    expected = np.asarray(expected, dtype=np.float64)
    return rtol * np.abs(expected) + rtol * np.max(np.abs(expected))


def _assert_matches(value, expected, rtol: float) -> None:
    value = np.asarray(value, dtype=np.float64)
    assert np.all(np.isfinite(value))
    err = np.abs(value - np.asarray(expected, dtype=np.float64))
    assert np.all(err <= _error_bound(expected, rtol)), (value, expected)


def _global_arrays(spec, seed: int, rows: tuple[int, ...]) -> dict:
    """Seeded global arrays, rounded to the run's float type, held as float64."""
    rng = np.random.default_rng(seed)
    shape = (*rows, *_components(spec))
    out = {}
    for k, name in enumerate(FIELDS):
        a = rng.standard_normal(shape) + 0.5 * (k + 1)
        out[name] = a.astype(_np_dtype()).astype(np.float64)
    return out


def _new_field(layout, dtype):
    if layout.kind == "scalar":
        return ti.field(dtype=dtype)
    if layout.kind == "vector":
        return ti.Vector.field(layout.vec_dim, dtype=dtype)
    return ti.Matrix.field(layout.mat_dim, layout.mat_dim, dtype=dtype)


class _Rank:
    """One emulated rank: its fields (one tree), Gram output, flags and space."""

    def __init__(self, layout, local: dict, owned, provider):
        dtype = _fp()
        builder = ti.FieldsBuilder()
        self.fields = {name: _new_field(layout, dtype) for name in FIELDS}
        for f in self.fields.values():
            builder.dense(layout.axes(), layout.dims).place(f)
        self.out = ti.field(ti.f64)
        builder.dense(ti.i, GRAM_LANES + 2).place(self.out)
        self.flags = tuple(ti.field(ti.i32) for _ in range(NUM_FLAGS))
        builder.place(*self.flags)
        self._tree = builder.finalize()
        for name, f in self.fields.items():
            f.from_numpy(local[name].astype(_np_dtype()))
        self.out.fill(SENTINEL)
        self.layout, self.owned, self.provider = layout, owned, provider
        self.space = None

    def build(self, **overrides):
        kwargs = {"dtype": _fp(), "flags": NUM_FLAGS, "lanes": GRAM_LANES}
        kwargs.update(overrides)
        self.space = CollectiveSpace(self.layout, self.owned, self.provider, **kwargs)
        return self.space

    def owned_rows(self, name: str, keep) -> np.ndarray:
        return self.fields[name].to_numpy().astype(np.float64)[keep]

    def collectives(self) -> dict:
        sp, f = self.space, self.fields
        result = {
            "dot": sp.dot(f["x"], f["y"]),
            "l2": sp.norm(f["x"]),
            "inf": sp.norm(f["y"], kind="inf"),
            "size": sp.global_size(),
            "checked": sp.norm_checked(f["z"], self.flags),
        }
        sp.gram(tuple(f[n] for n in GRAM_X), tuple(f[n] for n in GRAM_Y), self.out)
        host = self.out.to_numpy()
        result["gram"] = host[:GRAM_LANES].copy()
        result["tail"] = host[GRAM_LANES:].copy()
        return result


def _run(world, ranks, body, **overrides):
    """Build every rank's space on the main thread (Taichi allocates fields there), then
    run ``body(rank)`` as each rank's program."""
    for rank in ranks:
        rank.build(**overrides)
    return world.run([(lambda rank=rank: body(rank)) for rank in ranks])


def _catching(body, *errors):
    """``body`` with the listed errors returned as ``(name, detail)`` instead of raised."""

    def run(rank):
        try:
            return ("ok", body(rank))
        except errors as exc:
            return (type(exc).__name__, getattr(exc, "flag_index", None))

    return run


# ---------------------------------------------------------------------------
# Rank set-ups.
# ---------------------------------------------------------------------------


def _slab_storage(lo: int, hi: int) -> tuple[int, int]:
    """Rows a slab rank holds: its own plus one ghost row on each side that exists."""
    return max(0, lo - 1), min(NX, hi + 1)


def _slab_world(spec, *, broken: bool = False, seed: int = 101, folding: bool = False):
    """Four ranks over x-slabs of the ``NX x NY`` grid; returns (world, ranks, globals, keeps)."""
    world = LockstepWorld(len(SLABS))
    glob = _global_arrays(spec, seed, (NX, NY))
    ranks, keeps = [], []
    for r, (lo, hi) in enumerate(SLABS):
        s0, s1 = _slab_storage(lo, hi)
        layout = LayoutSpec(ndim=2, dims=(s1 - s0, NY), **spec)
        local = {name: a[s0:s1] for name, a in glob.items()}
        own_hi = hi - s0
        if broken and r == 0:
            own_hi = s1 - s0  # also claims its ghost row, which rank 2 owns
        box = ((lo - s0, own_hi), (0, NY))
        provider = FoldingRankReductions(world, r) if folding else world.reductions(r)
        ranks.append(_Rank(layout, local, box, provider))
        keeps.append((slice(*box[0]), slice(*box[1])))
    return world, ranks, glob, keeps


def _mesh_world(spec, *, seed: int = 202):
    """Four ranks over replicated 1-D nodes with a mask of owned nodes."""
    world = LockstepWorld(len(NODES))
    glob = _global_arrays(spec, seed, (N_NODES,))
    owner = np.full(N_NODES, -1)
    for r in reversed(range(len(NODES))):
        owner[list(NODES[r])] = r
    ranks, keeps = [], []
    for r, nodes in enumerate(NODES):
        idx = np.asarray(nodes)
        layout = LayoutSpec(ndim=1, dims=(len(nodes),), **spec)
        local = {name: a[idx] for name, a in glob.items()}
        mask = (owner[idx] == r).astype(np.int32)
        if r == 2:
            # One rank lends a Taichi field instead of a NumPy mask.
            borrowed = ti.field(ti.i32, shape=len(nodes))
            borrowed.from_numpy(mask)
            owned = borrowed
        else:
            owned = mask
        ranks.append(_Rank(layout, local, owned, world.reductions(r)))
        keeps.append((mask.astype(bool),))
    return world, ranks, glob, keeps


def _oracle(ranks, keeps, glob) -> dict:
    """Quantities on the concatenation of every rank's owned rows."""
    cat = {
        name: np.concatenate(
            [rank.owned_rows(name, keep) for rank, keep in zip(ranks, keeps, strict=True)]
        )
        for name in FIELDS
    }
    x, y, z = cat["x"], cat["y"], cat["z"]
    gram = np.array([[np.sum(cat[a] * cat[b]) for b in GRAM_Y] for a in GRAM_X]).ravel()
    return {
        "dot": float(np.sum(x * y)),
        "l2": float(np.sqrt(np.sum(x * x))),
        "inf": float(np.max(np.abs(y))),
        "size": int(x.size),
        "checked": float(np.sqrt(np.sum(z * z))),
        "gram": gram,
        "unique": all(
            np.array_equal(np.sort(cat[n].ravel()), np.sort(glob[n].ravel())) for n in FIELDS
        ),
    }


def _assert_identical_on_every_rank(results) -> None:
    first = results[0]
    for other in results[1:]:
        assert other.keys() == first.keys()
        for key in first:
            assert _bits(other[key]) == _bits(first[key]), key


def _check_against_oracle(result, oracle, rtol) -> None:
    _assert_matches(result["dot"], oracle["dot"], rtol)
    _assert_matches(result["l2"], oracle["l2"], rtol)
    _assert_matches(result["checked"], oracle["checked"], rtol)
    _assert_matches(result["gram"], oracle["gram"], rtol)
    assert result["inf"] == oracle["inf"]
    assert result["size"] == oracle["size"]
    assert np.all(result["tail"] == SENTINEL)


# ---------------------------------------------------------------------------
# Results against the unique rows.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", sorted(SPECS))
@pytest.mark.parametrize("world_kind", ["slab_box", "mesh_mask"])
def test_reductions_match_the_unique_rows(kind, world_kind):
    spec = SPECS[kind]
    build = _slab_world if world_kind == "slab_box" else _mesh_world
    world, ranks, glob, keeps = build(spec)
    oracle = _oracle(ranks, keeps, glob)
    assert oracle["unique"], "the owned rows must partition the global rows"
    assert oracle["size"] == next(iter(glob.values())).size

    results = _run(world, ranks, _Rank.collectives)
    _assert_identical_on_every_rank(results)
    _check_against_oracle(results[0], oracle, _rtol())


def test_ghost_row_owned_twice_is_caught():
    """Rank 0 also claims its ghost row: the check must fail by more than 10^3 x tolerance."""
    spec = SPECS["vector"]
    world, ranks, glob, _ = _slab_world(spec, broken=True)
    _, good_ranks, _, good_keeps = _slab_world(spec)
    oracle = _oracle(good_ranks, good_keeps, glob)
    rtol = _rtol()

    results = _run(world, ranks, _Rank.collectives)
    _assert_identical_on_every_rank(results)
    broken = results[0]
    with pytest.raises(AssertionError):
        _check_against_oracle(broken, oracle, rtol)
    for key in ("dot", "l2", "gram"):
        excess = np.abs(np.asarray(broken[key]) - oracle[key]) / _error_bound(oracle[key], rtol)
        assert np.max(excess) > 1e3, key
    assert broken["size"] == oracle["size"] + NY * 3


def test_gram_keeps_a_cancelling_projection_in_an_f32_out():
    """Local dots 2**24 + 1 and -2**24: an f32 ``out`` must hold the global 1, not 0."""
    world = LockstepWorld(2)
    layout = Layout.from_components((2,), ())
    values = ([4096.0, 1.0], [4096.0, 0.0])
    signs = ([4096.0, 1.0], [-4096.0, 0.0])
    ranks = []
    for r in range(2):
        x = ti.field(ti.f32, shape=2)
        y = ti.field(ti.f32, shape=2)
        out = ti.field(ti.f32, shape=1)
        x.from_numpy(np.array(values[r], dtype=np.float32))
        y.from_numpy(np.array(signs[r], dtype=np.float32))
        space = CollectiveSpace(layout, None, world.reductions(r), dtype=ti.f32, lanes=1)
        ranks.append((x, y, out, space))

    def program(r):
        x, y, out, space = ranks[r]

        def run():
            space.gram((x,), (y,), out)
            return float(out[0]), space.dot(x, y)

        return run

    results = world.run([program(r) for r in range(2)])
    assert results == [(1.0, 1.0), (1.0, 1.0)]


# ---------------------------------------------------------------------------
# Weighted mean.
# ---------------------------------------------------------------------------


def test_weighted_mean_with_unequal_weights_and_an_empty_rank():
    world, ranks, _, keeps = _slab_world(SPECS["scalar"])
    rng = np.random.default_rng(303)
    weights = [
        rng.uniform(0.1, 5.0, size=rank.owned_rows("x", keep).shape)
        for rank, keep in zip(ranks, keeps, strict=True)
    ]
    xs = [rank.owned_rows("x", keep) for rank, keep in zip(ranks, keeps, strict=True)]
    locals_ = [
        (float(np.sum(w * x * x)), float(np.sum(w))) for w, x in zip(weights, xs, strict=True)
    ]
    assert locals_[1] == (0.0, 0.0)
    all_w = np.concatenate([w.ravel() for w in weights])
    all_x = np.concatenate([x.ravel() for x in xs])
    expected = float(np.sum(all_w * all_x * all_x) / np.sum(all_w))

    results = _run(world, ranks, lambda rank: rank.space.weighted_mean(*locals_[ranks.index(rank)]))
    assert len({_bits(v) for v in results}) == 1
    _assert_matches(results[0], expected, 1e-12)
    _assert_matches(math.sqrt(results[0]), math.sqrt(expected), 1e-12)


@pytest.mark.parametrize("bad_rank", [0, 1, 3])
@pytest.mark.parametrize("bad_weight", [-1.0, math.nan, math.inf])
def test_one_invalid_weight_fails_on_every_rank(bad_rank, bad_weight):
    world, ranks, _, _ = _slab_world(SPECS["scalar"])
    bad = ranks[bad_rank]
    body = _catching(
        lambda rank: rank.space.weighted_mean(1.0, bad_weight if rank is bad else 2.0),
        CollectiveFailure,
    )
    assert _run(world, ranks, body) == [("CollectiveFailure", None)] * 4


def test_zero_total_weight_fails_on_every_rank():
    world, ranks, _, _ = _slab_world(SPECS["scalar"])
    body = _catching(lambda rank: rank.space.weighted_mean(0.0, 0.0), CollectiveFailure)
    assert _run(world, ranks, body) == [("CollectiveFailure", None)] * 4


# ---------------------------------------------------------------------------
# Failures on some ranks reach every rank.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raised", "expected_index"),
    [
        ({2: (1,)}, 1),
        ({1: (1,), 3: (0,)}, 0),
        ({0: (30,)}, 30),
        ({3: (30,), 2: (7,)}, 7),
        ({}, None),
    ],
)
def test_failure_flag_on_some_ranks_reaches_every_rank(raised, expected_index):
    """Flags are reduced apart from the squared norm, so a failure cannot be summed away."""
    world, ranks, glob, keeps = _slab_world(SPECS["matrix"], folding=True)
    for r, indices in raised.items():
        for i in indices:
            ranks[r].flags[i][None] = 1
    oracle = _oracle(ranks, keeps, glob)

    def body(rank):
        # Rank 1 has no flags of its own and passes empty slots.
        flags = (None,) * NUM_FLAGS if rank is ranks[1] and 1 not in raised else rank.flags
        return rank.space.norm_checked(rank.fields["z"], flags)

    results = _run(world, ranks, _catching(body, InvalidResidual))
    assert len(set(results)) == 1, results
    status, value = results[0]
    if expected_index is None:
        assert status == "ok"
        _assert_matches(value, oracle["checked"], _rtol())
    else:
        assert (status, value) == ("InvalidResidual", expected_index)


@pytest.mark.parametrize(
    "strict", [pytest.param(True, marks=pytest.mark.bit_identity), False], ids=["strict", "fast"]
)
def test_nonfinite_owned_entry_on_one_rank_reaches_every_rank(strict):
    world, ranks, _, keeps = _slab_world(SPECS["vector"])
    # A NaN in a ghost row of rank 0 (owned by rank 2) must be ignored ...
    ranks[0].fields["y"][4, 2] = ti.Vector([math.nan, 0.0, 0.0])
    # ... and an infinity in a row rank 3 owns must reach every rank.
    ranks[3].fields["x"][3, 1] = ti.Vector([0.0, math.inf, 0.0])

    def body(rank):
        x, y = rank.fields["x"], rank.fields["y"]
        return (
            rank.space.dot(x, x),
            rank.space.norm(x, kind="inf"),
            rank.space.norm(y, kind="inf"),
        )

    results = _run(world, ranks, body)
    assert len({_bits(v) for v in results}) == 1
    dot_xx, inf_x, inf_y = results[0]
    assert not math.isfinite(dot_xx)
    assert math.isnan(inf_x)
    y_owned = np.concatenate(
        [rank.owned_rows("y", keep).ravel() for rank, keep in zip(ranks, keeps, strict=True)]
    )
    assert inf_y == float(np.max(np.abs(y_owned)))


# ---------------------------------------------------------------------------
# Calls that disagree across ranks fail on every rank.
# ---------------------------------------------------------------------------


def test_gram_with_different_shapes_fails_on_every_rank():
    """2 x 3 on three ranks, 3 x 2 on one: the same number of products, different blocks."""
    world, ranks, _, _ = _slab_world(SPECS["scalar"], folding=True)

    def body(rank):
        f = rank.fields
        if rank is ranks[2]:
            X, Y = (f["x"], f["y"], f["z"]), (f["x"], f["w"])
        else:
            X, Y = (f["x"], f["y"]), (f["x"], f["w"], f["z"])
        rank.space.gram(X, Y, rank.out)
        return float(rank.out[0])

    results = _run(world, ranks, _catching(body, CollectiveFailure))
    assert results == [("CollectiveFailure", None)] * 4
    assert all(np.all(rank.out.to_numpy() == SENTINEL) for rank in ranks)


def test_invalid_gram_call_on_one_rank_fails_on_every_rank():
    world, ranks, _, _ = _slab_world(SPECS["scalar"], folding=True)
    # Fields are allocated, and materialized by a first write, on the main thread.
    short = ti.field(ti.f64, shape=1)
    short.fill(SENTINEL)

    def body(rank):
        f = rank.fields
        out = short if rank is ranks[3] else rank.out
        rank.space.gram((f["x"], f["y"]), (f["w"],), out)

    results = _run(world, ranks, _catching(body, CollectiveFailure))
    assert results == [("CollectiveFailure", None)] * 4


def test_gram_with_different_output_dtypes_fails_on_every_rank():
    """An f32 ``out`` on one rank would round the common result differently."""
    world, ranks, _, _ = _slab_world(SPECS["scalar"], folding=True)
    # Fields are allocated, and materialized by a first write, on the main thread.
    narrow = ti.field(ti.f32, shape=GRAM_LANES)
    narrow.fill(SENTINEL)

    def body(rank):
        f = rank.fields
        out = narrow if rank is ranks[1] else rank.out
        rank.space.gram((f["x"], f["y"]), (f["w"],), out)

    results = _run(world, ranks, _catching(body, CollectiveFailure))
    assert results == [("CollectiveFailure", None)] * 4
    assert np.all(narrow.to_numpy() == SENTINEL)


def test_wrong_flag_count_on_one_rank_fails_on_every_rank():
    world, ranks, _, _ = _slab_world(SPECS["scalar"], folding=True)

    def body(rank):
        flags = rank.flags[:-1] if rank is ranks[0] else rank.flags
        return rank.space.norm_checked(rank.fields["x"], flags)

    results = _run(world, ranks, _catching(body, CollectiveFailure, InvalidResidual))
    assert results == [("CollectiveFailure", None)] * 4


@pytest.mark.parametrize(
    "override",
    [{"flags": 3}, {"lanes": GRAM_LANES + 1}, {"dtype": "other"}, {"owned": ((0, 9), (0, NY))}],
    ids=["flags", "lanes", "dtype", "bad_bounds"],
)
def test_disagreeing_construction_fails_on_every_rank(override):
    world, ranks, _, _ = _slab_world(SPECS["scalar"], folding=True)
    odd = ranks[2]
    if "owned" in override:
        odd.owned = override["owned"]  # outside rank 2's four stored rows
    other_dtype = ti.f32 if _fp() == ti.f64 else ti.f64

    for rank in ranks:
        kwargs = {}
        if rank is odd and "flags" in override:
            kwargs["flags"] = override["flags"]
        if rank is odd and "lanes" in override:
            kwargs["lanes"] = override["lanes"]
        if rank is odd and "dtype" in override:
            kwargs["dtype"] = other_dtype
        # With more than one rank a bad argument does not raise here ...
        rank.build(**kwargs)

    def program(rank):
        def run():
            # ... but the first collective call fails on every rank.
            try:
                rank.space.dot(rank.fields["x"], rank.fields["x"])
            except CollectiveFailure:
                return "CollectiveFailure"
            return "passed"

        return run

    assert world.run([program(rank) for rank in ranks]) == ["CollectiveFailure"] * 4


def test_values_that_the_ranks_computed_themselves_are_settled_or_refused():
    world, ranks, _, _ = _slab_world(SPECS["scalar"], folding=True)

    def body(rank):
        last = rank is ranks[-1]
        values = (2.5, math.inf if last else -1.0, -3.0)
        settled = rank.space.agree_values(values, (last, False))
        try:
            rank.space.agree_values((1.0, 4.0 if last else 5.0), names=("a", "b"), what="call")
        except CollectiveFailure as exc:
            return repr(settled), str(exc)
        return repr(settled), None

    results = _run(world, ranks, body)
    assert results == [("((2.5, nan, -3.0), (True, False))", "call: ranks disagree on b")] * 4
