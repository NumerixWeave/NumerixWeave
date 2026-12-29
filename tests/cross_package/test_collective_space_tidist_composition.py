"""A tisolvers ``CollectiveSpace`` composed from tidist pieces, as an application builds it.

The application is the only member that sees both libraries. It takes a tidist context,
passes ``ctx.reductions`` (``CommReductions``) as the space's ``ReductionProvider``, builds
the space's layout with ``Layout.from_components`` from a tidist ``FieldLayout`` (storage
shape, components, dtype) and gives the ownership as tidist states it: the box of a slab
layout's owned storage planes, or the owned-row mask of a mesh node layout. Neither library
gets adapter code for this; the test uses the protocol and the method signatures as they
are.

Three loopback ranks own unequal parts: an ``11 x 4`` grid cut into slabs of 4, 4 and 3
planes (the last rank stores a padding plane), and a chain mesh of 13 nodes whose middle
piece holds two nodes and owns none. Each rank fills its owned entries from seeded global
arrays and a large sentinel elsewhere, refreshes its ``DistributedField``s (the ghosts then
hold their owners' values), and reduces over scalar, vector and matrix fields in f64 and
f32.

The oracle is NumPy on the concatenated owned rows of all ranks, after checking that they
reproduce each global array exactly once. Tolerance per quantity, as in the tisolvers
collective tests: ``|d - s| <= rtol |s| + rtol max|s|`` with rtol 1e-10 (f64) or 1e-5
(f32); the infinity norm and the counts are exact, and every rank must return bitwise
identical values. An ownership that also claims refreshed ghosts (rank 0's upper ghost plane
on the slabs, the ghost nodes of ranks 1 and 2 on the mesh) must miss the oracle by more
than 10^3 times the tolerance.

Host transfers: a dot, a norm, a checked norm, a weighted mean or a global size copies no
field to or from the host and gathers at most a few scalars. A distributed Gram copies its
whole lane buffer (the products plus nine signature lanes) to the host and back through
``CommReductions.reduce_lanes``; the test pins that as it is, a small buffer independent of
the operand size, which a compact staging path may later replace.

The rank function runs in spawned processes and is unpickled by module name, so this module
must stay importable from the public root (it puts that root on ``sys.path``). The ranks
initialise Taichi themselves: on CUDA when ``TI_ARCH=cuda``, otherwise on the CPU.
"""

import math
import os
import sys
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

from tidist.field import DistributedField, Footprint, SchedulePool
from tidist.partition import NodePartition, SlabPartition
from tisolvers.utils.collective import CollectiveSpace, ReductionProvider
from tisolvers.utils.layout import Layout
from tisolvers.utils.partials import GRAM_SIGNATURE_LANES, InvalidResidual
from tisolvers.utils.transfer_guard import TransferGuard

WORLD = 3
GRID = (11, 4)
"""Global grid of the slab world, cut along axis 0 into 4, 4 and 3 planes with halo 1."""
CHAIN = np.array([[i, i + 1] for i in range(5)] + [[2, 4]] + [[i, i + 1] for i in range(5, 12)])
"""Two-node elements of the mesh world: nodes 0..12."""
CHAIN_LABELS = np.array([0] * 5 + [1] + [2] * 7)
"""Element labels. A node is owned by the lowest label touching it, so piece 1, whose only
element joins nodes 2 and 4, owns nothing; piece 0 owns nodes 0..5 and piece 2 nodes 6..12."""
N_NODES = 13
COMPONENTS = ((), (3,), (3, 3))
FIELDS = ("u", "v", "w")
GRAM_X = ("u", "v")
GRAM_Y = ("u", "v", "w")
LANES = len(GRAM_X) * len(GRAM_Y)
FLAGS = 2
GHOST = 1.0e3
"""What every non-owned entry holds before the refresh; refreshed ghosts get real values,
the rest (bounded edges, padding) keep it."""
OUT_SENTINEL = 99.0
SCALAR_GATHER_LIMIT = 16
"""Most values one allgather of a scalar reduction may carry (the first collective of a space
checks its construction with 13)."""
KINDS = ("slab_box", "mesh_mask")
DTYPES = ("float64", "float32")


def _rtol(dtype_name: str) -> float:
    return 1e-5 if dtype_name == "float32" else 1e-10


def _bits(values) -> bytes:
    return np.asarray(values, dtype=np.float64).tobytes()


def _error_bound(expected, rtol: float) -> np.ndarray:
    expected = np.asarray(expected, dtype=np.float64)
    return rtol * np.abs(expected) + rtol * np.max(np.abs(expected))


def _excess(value, expected, rtol: float) -> float:
    """Largest error in units of the tolerance."""
    err = np.abs(np.asarray(value, dtype=np.float64) - np.asarray(expected, dtype=np.float64))
    return float(np.max(err / _error_bound(expected, rtol)))


def _arch_name() -> str:
    return "cuda" if os.environ.get("TI_ARCH", "cpu").strip().lower() == "cuda" else "cpu"


def global_arrays(kind: str, components: tuple, dtype_name: str) -> dict:
    """Seeded global fields (rounded to the run's dtype, held as float64) and entity weights."""
    rows = GRID if kind == "slab_box" else (N_NODES,)
    rng = np.random.default_rng(1009 + 17 * len(components) + (kind == "mesh_mask"))
    out = {}
    for k, name in enumerate(FIELDS):
        # Offset from zero, so the products a double-counted ghost adds cannot cancel.
        a = rng.standard_normal((*rows, *components)) + 2.0 + k
        out[name] = a.astype(dtype_name).astype(np.float64)
    out["weight"] = rng.uniform(0.1, 5.0, size=rows)
    return out


# ---------------------------------------------------------------------------
# Rank program (runs inside tidist.testing.run_ranks).
# ---------------------------------------------------------------------------


def _init_taichi(arch_name: str, dtype_name: str) -> str:
    import taichi as ti

    kwargs = {
        "offline_cache": False,
        "default_fp": ti.f32 if dtype_name == "float32" else ti.f64,
    }
    if arch_name == "cuda":
        ti.init(arch=ti.cuda, **kwargs)
    else:
        ti.init(arch=ti.cpu, cpu_max_num_threads=1, **kwargs)
    return str(ti.lang.impl.current_cfg().arch)


def _storage(layout):
    import taichi as ti

    dtype = ti.f32 if layout.dtype == np.float32 else ti.f64
    if len(layout.components) == 2:
        return ti.Matrix.field(*layout.components, dtype, shape=layout.field_shape)
    if len(layout.components) == 1:
        return ti.Vector.field(layout.components[0], dtype, shape=layout.field_shape)
    return ti.field(dtype, shape=layout.field_shape)


def _slab_piece(ctx, components, dtype_name):
    """Layout, ownership, broken ownership, storage-to-global map and owned global rows."""
    partition = SlabPartition(GRID, ctx.size, axis=0, halo=1)
    layout = partition.layout("point", components, dtype_name, rank=ctx.rank)
    lo, hi = layout.owned_storage
    rest = tuple((0, n) for n in layout.field_shape[1:])
    box = ((lo, hi), *rest)
    # Rank 0 also claims its upper ghost plane, which rank 1 owns.
    broken = ((lo, hi + 1), *rest) if ctx.rank == 0 else box
    start, stop = layout.owned_range
    # Storage plane s holds global plane s - halo + start where that plane exists.
    planes = np.arange(layout.field_shape[0]) - layout.halo + start
    held = (
        (planes >= 0)
        & (planes < GRID[0])
        & (np.arange(len(planes)) < stop - start + 2 * layout.halo)
    )
    return {
        "layout": layout,
        "owned": box,
        "broken": broken,
        "owned_sel": (slice(lo, hi),),
        "broken_sel": (slice(*broken[0]),),
        "held": held,
        "source": np.where(held, planes, 0),
        "owned_ids": np.arange(start, stop),
    }


def _mesh_piece(ctx, components, dtype_name):
    piece = NodePartition.from_element_labels(CHAIN, CHAIN_LABELS, num_nodes=N_NODES)[ctx.rank]
    layout = piece.layout("node", components, dtype_name)
    mask = layout.owned_mask
    # Ranks 1 and 2 also claim their ghosts, nodes 2, 4 and 5, which rank 0 owns. A single
    # scalar node would move an f32 norm by only a few hundred tolerances.
    broken = np.ones_like(mask) if ctx.rank > 0 else mask.copy()
    return {
        "layout": layout,
        "owned": mask.astype(np.int32),
        "broken": broken.astype(np.int32),
        "owned_sel": (mask,),
        "broken_sel": (broken,),
        "held": np.ones(piece.num_nodes, dtype=bool),
        "source": piece.node_ids,
        "owned_ids": piece.node_ids[mask],
    }


def _space(piece, ownership, provider, name):
    layout = piece["layout"]
    return CollectiveSpace(
        Layout.from_components(layout.field_shape, layout.components),
        piece[ownership],
        provider,
        dtype=layout.dtype,
        flags=FLAGS,
        lanes=LANES,
        name=name,
    )


def _record_gathers(transport) -> list:
    """Wrap this rank's ``allgather_array`` to record the number of values per call."""
    sizes = []
    original = transport.allgather_array

    def recording(values, timeout=None):
        sizes.append(int(np.asarray(values).size))
        return original(values, timeout)

    transport.allgather_array = recording
    return sizes


def _transfers(guard) -> dict:
    return {
        "counts": dict(guard.counts),
        "sites": sorted(site for (category, site) in guard.sites if category.endswith("numpy")),
    }


def rank_composition(ctx, kind: str, dtype_name: str, arch_name: str) -> dict:
    """Bind, refresh and reduce every component shape on this rank; plain data back."""
    import taichi as ti

    arch = _init_taichi(arch_name, dtype_name)
    provider = ctx.reductions
    assert isinstance(provider, ReductionProvider)
    gathers = _record_gathers(ctx.transport)
    pool = SchedulePool(ctx)
    out = {"arch": arch, "rank": ctx.rank, "shapes": {}}
    make = _slab_piece if kind == "slab_box" else _mesh_piece

    for components in COMPONENTS:
        piece = make(ctx, components, dtype_name)
        layout = piece["layout"]
        glob = global_arrays(kind, components, dtype_name)
        storage, fields = {}, {}
        for name in FIELDS:
            storage[name] = _storage(layout)
            fields[name] = DistributedField.bind(
                storage[name],
                layout,
                schedule=pool,
                footprint=Footprint(depth=1),
                name=f"{name}{len(components)}",
            )
        flags = tuple(ti.field(ti.i32, shape=()) for _ in range(FLAGS))
        gram_out = ti.field(ti.f64, shape=LANES + 2)
        gram_out.fill(OUT_SENTINEL)
        bad_out = ti.field(ti.f64, shape=LANES)
        space = _space(piece, "owned", provider, f"good{len(components)}")
        bad_space = _space(piece, "broken", provider, f"bad{len(components)}")

        # Owned entries from the global arrays, the sentinel everywhere else; then refresh.
        owned_points = np.zeros(layout.field_shape, dtype=bool)
        owned_points[piece["owned_sel"]] = True
        held = piece["held"].reshape((-1,) + (1,) * (len(layout.field_shape) - 1))
        held = np.broadcast_to(held, layout.field_shape)
        expected = {}
        for name in FIELDS:
            values = glob[name][piece["source"]]
            full = np.where(
                held.reshape(held.shape + (1,) * len(components)), values, GHOST
            ).astype(dtype_name)
            expected[name] = full
            start = np.where(
                owned_points.reshape(owned_points.shape + (1,) * len(components)), full, GHOST
            ).astype(dtype_name)
            storage[name].from_numpy(start)
            fields[name].refresh()
        host = {name: storage[name].to_numpy().astype(np.float64) for name in FIELDS}
        ghosts = held & ~owned_points
        record = {
            "refreshed": all(np.array_equal(host[n], expected[n]) for n in FIELDS),
            "ghost_points": int(ghosts.sum()),
            "unreached_points": int((~held).sum()),
            "owned_rows": {n: host[n][piece["owned_sel"]] for n in FIELDS},
            "owned_ids": piece["owned_ids"],
            "broken_rows": {n: host[n][piece["broken_sel"]] for n in FIELDS},
        }

        # Weighted RMS inputs: this rank's sums over its owned entities.
        w = glob["weight"][piece["owned_ids"]].reshape(-1)
        u_owned = record["owned_rows"]["u"].reshape(len(w), math.prod(components))
        numerator = float(np.sum(w[:, None] * u_owned * u_owned))
        weight = float(np.sum(w) * math.prod(components))

        u, v, w_field = fields["u"].storage, fields["v"].storage, fields["w"].storage
        results = {}
        del gathers[:]
        with TransferGuard() as guard:
            results["dot"] = space.dot(u, v)
            results["l2"] = space.norm(u)
            results["inf"] = space.norm(v, kind="inf")
            results["checked"] = space.norm_checked(w_field, flags)
            results["wmean"] = space.weighted_mean(numerator, weight)
            results["size"] = space.global_size()
        record["scalar_transfers"] = _transfers(guard)
        record["scalar_gathers"] = list(gathers)

        lane_calls = []
        reduce_lanes = provider.reduce_lanes

        def recording(field, lanes, op, _calls=lane_calls, _inner=reduce_lanes):
            _calls.append((tuple(field.shape), lanes, op))
            return _inner(field, lanes, op)

        provider.reduce_lanes = recording
        del gathers[:]
        try:
            with TransferGuard() as guard:
                space.gram(
                    tuple(storage[n] for n in GRAM_X), tuple(storage[n] for n in GRAM_Y), gram_out
                )
        finally:
            del provider.reduce_lanes
        record["gram_transfers"] = _transfers(guard)
        record["gram_gathers"] = list(gathers)
        record["gram_lane_calls"] = lane_calls
        gram_host = gram_out.to_numpy()
        results["gram"] = gram_host[:LANES].copy()
        record["gram_tail"] = gram_host[LANES:].copy()

        # A failure flag raised on the last rank only reaches every rank.
        flags[1][None] = 1 if ctx.rank == WORLD - 1 else 0
        try:
            space.norm_checked(w_field, flags)
            results["raised"] = -1
        except InvalidResidual as exc:
            results["raised"] = exc.flag_index
        flags[1][None] = 0

        bad = {
            "dot": bad_space.dot(u, v),
            "l2": bad_space.norm(u),
            "size": bad_space.global_size(),
        }
        bad_space.gram(
            tuple(storage[n] for n in GRAM_X), tuple(storage[n] for n in GRAM_Y), bad_out
        )
        bad["gram"] = bad_out.to_numpy().copy()

        record["results"] = results
        record["bad"] = bad
        out["shapes"][str(components)] = record
        space.release()
        bad_space.release()

    # Integer status and counts through the provider: sums in an int64 lane field, an OR in
    # an int32 one (its second entry is outside the reduced prefix), and a bit OR on the host.
    mesh = kind == "mesh_mask"
    piece = make(ctx, (), dtype_name)
    n_owned = len(piece["owned_ids"])
    counts = ti.field(ti.i64, shape=3)
    counts.from_numpy(np.array([n_owned, 3 * n_owned, int(mesh)], dtype=np.int64))
    provider.reduce_lanes(counts, 3, "sum")
    bits = ti.field(ti.i32, shape=2)
    bits.from_numpy(np.array([1 << (2 * ctx.rank), 100 + ctx.rank], dtype=np.int32))
    provider.reduce_lanes(bits, 1, "or")
    status = provider.or_bits(0b100 if ctx.rank == 1 else 0b1)
    out["integers"] = {
        "counts": counts.to_numpy().tolist(),
        "bits": bits.to_numpy().tolist(),
        "status": status,
    }
    return out


# ---------------------------------------------------------------------------
# Runs and the oracle.
# ---------------------------------------------------------------------------


@pytest.fixture(
    scope="module",
    params=[(k, d) for k in KINDS for d in DTYPES],
    ids=[f"{k}-{d}" for k in KINDS for d in DTYPES],
)
def composition(request):
    from tidist.testing import run_ranks

    kind, dtype_name = request.param
    ranks = run_ranks(
        WORLD,
        rank_composition,
        kind,
        dtype_name,
        _arch_name(),
        init_taichi=False,
        timeout=900,
    )
    return kind, dtype_name, ranks


def _concatenated(ranks, key: str, components: tuple) -> dict:
    shape = str(components)
    return {name: np.concatenate([r["shapes"][shape][key][name] for r in ranks]) for name in FIELDS}


def _oracle(cat: dict, weights: np.ndarray, components: tuple) -> dict:
    u, v, w = cat["u"], cat["v"], cat["w"]
    weights = weights.reshape(-1)
    ncomp = math.prod(components)
    flat = u.reshape(len(weights), ncomp)
    return {
        "dot": float(np.sum(u * v)),
        "l2": float(np.sqrt(np.sum(u * u))),
        "inf": float(np.max(np.abs(v))),
        "checked": float(np.sqrt(np.sum(w * w))),
        "wmean": float(np.sum(weights[:, None] * flat * flat) / (np.sum(weights) * ncomp)),
        "size": int(u.size),
        "gram": np.array([[np.sum(cat[a] * cat[b]) for b in GRAM_Y] for a in GRAM_X]).ravel(),
    }


def _owned_oracle(kind, dtype_name, ranks, components) -> dict:
    glob = global_arrays(kind, components, dtype_name)
    cat = _concatenated(ranks, "owned_rows", components)
    ids = np.concatenate([r["shapes"][str(components)]["owned_ids"] for r in ranks])
    return _oracle(cat, glob["weight"][ids], components)


@pytest.mark.integration
def test_ranks_run_on_the_requested_arch(composition):
    _, _, ranks = composition
    for rank in ranks:
        assert ("cuda" in rank["arch"]) == (_arch_name() == "cuda"), rank["arch"]


@pytest.mark.integration
@pytest.mark.parametrize("components", COMPONENTS, ids=str)
def test_owned_rows_reproduce_the_global_arrays_exactly_once(composition, components):
    kind, dtype_name, ranks = composition
    glob = global_arrays(kind, components, dtype_name)
    cat = _concatenated(ranks, "owned_rows", components)
    for name in FIELDS:
        assert cat[name].shape == glob[name].shape
        assert np.array_equal(np.sort(cat[name].ravel()), np.sort(glob[name].ravel())), name
    ids = np.concatenate([r["shapes"][str(components)]["owned_ids"] for r in ranks])
    assert np.array_equal(np.sort(ids), np.arange(len(glob["weight"])))
    owned = [len(r["shapes"][str(components)]["owned_ids"]) for r in ranks]
    # Unequal parts; on the mesh the middle rank owns nothing.
    assert owned == ([4, 4, 3] if kind == "slab_box" else [6, 0, 7])


@pytest.mark.integration
@pytest.mark.parametrize("components", COMPONENTS, ids=str)
def test_refresh_fills_the_ghosts_the_reductions_leave_out(composition, components):
    kind, _, ranks = composition
    for rank in ranks:
        record = rank["shapes"][str(components)]
        assert record["refreshed"], rank["rank"]
    ghosts = [r["shapes"][str(components)]["ghost_points"] for r in ranks]
    assert ghosts == ([GRID[1], 2 * GRID[1], GRID[1]] if kind == "slab_box" else [0, 2, 1])
    # The bounded edge ghosts and the padding of the slab world keep the sentinel.
    if kind == "slab_box":
        assert [r["shapes"][str(components)]["unreached_points"] for r in ranks] == [
            GRID[1],
            0,
            2 * GRID[1],
        ]


@pytest.mark.integration
@pytest.mark.parametrize("components", COMPONENTS, ids=str)
def test_reductions_match_numpy_on_the_unique_rows(composition, components):
    kind, dtype_name, ranks = composition
    rtol = _rtol(dtype_name)
    oracle = _owned_oracle(kind, dtype_name, ranks, components)
    got = ranks[0]["shapes"][str(components)]["results"]
    for key in ("dot", "l2", "checked", "gram"):
        assert _excess(got[key], oracle[key], rtol) <= 1.0, (key, got[key], oracle[key])
    assert got["inf"] == oracle["inf"]
    assert got["size"] == oracle["size"]
    # Weighted mean of u**2, and the weighted RMS from it.
    assert _excess(got["wmean"], oracle["wmean"], rtol) <= 1.0
    assert _excess(math.sqrt(got["wmean"]), math.sqrt(oracle["wmean"]), rtol) <= 1.0
    assert got["raised"] == 1
    for rank in ranks:
        assert np.all(rank["shapes"][str(components)]["gram_tail"] == OUT_SENTINEL)


@pytest.mark.integration
def test_every_rank_returns_bitwise_identical_results(composition):
    _, _, ranks = composition
    for components in COMPONENTS:
        first = ranks[0]["shapes"][str(components)]
        for other in ranks[1:]:
            record = other["shapes"][str(components)]
            for part in ("results", "bad"):
                assert record[part].keys() == first[part].keys()
                for key in first[part]:
                    assert _bits(record[part][key]) == _bits(first[part][key]), (part, key)
    for other in ranks[1:]:
        for key in ("counts", "status"):
            assert other["integers"][key] == ranks[0]["integers"][key], key
        assert other["integers"]["bits"][0] == ranks[0]["integers"]["bits"][0]


@pytest.mark.integration
def test_integer_status_and_counts_through_the_provider(composition):
    kind, _, ranks = composition
    n = GRID[0] if kind == "slab_box" else N_NODES
    integers = ranks[0]["integers"]
    assert integers["counts"] == [n, 3 * n, WORLD * int(kind == "mesh_mask")]
    assert integers["bits"][0] == 0b010101
    # Entries past the reduced prefix keep each rank's own value.
    assert [r["integers"]["bits"][1] for r in ranks] == [100, 101, 102]
    assert integers["status"] == 0b101


@pytest.mark.integration
@pytest.mark.parametrize("components", COMPONENTS, ids=str)
def test_a_ghost_owned_twice_misses_the_oracle_by_far_more_than_the_tolerance(
    composition, components
):
    kind, dtype_name, ranks = composition
    rtol = _rtol(dtype_name)
    oracle = _owned_oracle(kind, dtype_name, ranks, components)
    bad = ranks[0]["shapes"][str(components)]["bad"]
    for key in ("dot", "l2", "gram"):
        assert _excess(bad[key], oracle[key], rtol) > 1e3, key
    per_point = GRID[1] if kind == "slab_box" else 3
    assert bad["size"] == oracle["size"] + per_point * math.prod(components)
    # The broken ownership counts the refreshed ghost once more: NumPy on its rows agrees.
    cat = _concatenated(ranks, "broken_rows", components)
    assert _excess(bad["dot"], np.sum(cat["u"] * cat["v"]), rtol) <= 1.0


@pytest.mark.integration
@pytest.mark.parametrize("components", COMPONENTS, ids=str)
def test_scalar_reductions_copy_no_field_to_the_host(composition, components):
    _, _, ranks = composition
    for rank in ranks:
        record = rank["shapes"][str(components)]
        counts = record["scalar_transfers"]["counts"]
        for category in ("to_numpy", "from_numpy", "copy_from", "to_torch", "from_torch"):
            assert counts.get(category, 0) == 0, (category, record["scalar_transfers"])
        assert record["scalar_gathers"], "the reductions must go through the provider"
        assert max(record["scalar_gathers"]) <= SCALAR_GATHER_LIMIT


@pytest.mark.integration
@pytest.mark.parametrize("components", COMPONENTS, ids=str)
def test_gram_round_trips_its_whole_lane_buffer_through_the_host(composition, components):
    """Present behaviour: ``reduce_lanes`` copies the space's whole 1-D lane buffer (the
    products and the signature lanes) to the host and back. The buffer's size depends on
    ``lanes`` only, never on the operand fields, and no operand is copied."""
    _, _, ranks = composition
    buffer = LANES + GRAM_SIGNATURE_LANES
    for rank in ranks:
        record = rank["shapes"][str(components)]
        transfers = record["gram_transfers"]
        assert record["gram_lane_calls"] == [((buffer,), buffer, "sum")]
        assert transfers["counts"].get("to_numpy", 0) == 1
        assert transfers["counts"].get("from_numpy", 0) == 1
        assert all("reductions.py" in site and "tidist" in site for site in transfers["sites"])
        assert record["gram_gathers"] == [buffer]
