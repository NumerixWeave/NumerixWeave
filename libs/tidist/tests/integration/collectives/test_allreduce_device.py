"""The lane allreduce on real ranks: the host route on loopback, the device route on CPU
tensors over gloo (the ``nccl`` code path without NCCL).

Every (op, dtype) of the table runs with 1 to 128 lanes. ``order="rank"`` must give the
rank-order fold bit for bit on every route; ``order="any"`` must meet the parity rule; a
rank with nothing to contribute, a zero-lane call, NaN, repeatability and a mismatch across
ranks are checked on both routes. The three-rank device runs carry the ``slow`` marker.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from _helpers import tidist_allreduce_programs as prog
from _helpers.hosted_ci import skip_on_hosted_macos

from tidist.testing import run_ranks

pytestmark = skip_on_hosted_macos

RUN = {"timeout": 180}


def _check_common(results, size, *, any_exact):
    first = results[0]
    for result in results:
        sweep = result["sweep"]
        # Every rank holds the same bytes, on every route and order.
        assert sweep["results"] == first["sweep"]["results"]
        for key, match in sweep["matches"].items():
            op, dtype, _, order = key.split("/")
            if order == "rank" or any_exact or dtype.startswith("int") or op != "sum":
                assert match, key
            assert sweep["close"][key], key
        assert all(result["empty"].values())
        assert result["zero_lanes"] == [5.0, 6.0, 7.0]
        assert result["repeatable"]
        for op in ("sum", "min", "max"):
            first_lane, second_lane = np.frombuffer(result[f"nan_{op}"])
            assert math.isnan(first_lane)
            want = {"sum": sum(range(size)), "min": 0.0, "max": size - 1.0}[op]
            assert second_lane == want
        mismatch = result["mismatch"]
        assert "ranks passed different reductions" in mismatch["lanes"]
        assert "rank 1: sum int64 x 4" in mismatch["lanes"]
        assert "rank 1: max int64 x 3" in mismatch["op"]
        assert "rank 1: sum int64 x 3, order any" in mismatch["order"]
        assert mismatch["after"][:2] == [size * (size + 1) // 2] * 2
        assert mismatch["after"][2:] == [results.index(result) + 1] * 6
    # The same message on every rank.
    assert all(
        r["mismatch"] == first["mismatch"] | {"after": r["mismatch"]["after"]} for r in results
    )


def test_host_route_folds_in_rank_order_on_every_rank():
    results = run_ranks(3, prog.host_sweep, init_taichi=False, **RUN)
    assert all(r["route"] == "host" for r in results)
    _check_common(results, 3, any_exact=True)


@pytest.mark.parametrize(
    ("n", "fence"),
    [(2, "stream"), (2, "sync"), pytest.param(3, "stream", marks=pytest.mark.slow)],
)
def test_device_route_on_cpu_tensors_matches_the_host_fold(tmp_path, n, fence):
    results = run_ranks(
        n, prog.device_sweep, str(tmp_path / "store"), fence, init_taichi=False, **RUN
    )
    assert all(r["name"] == "torch_gloo" and r["route"] == "device" for r in results)
    _check_common(results, n, any_exact=False)
    # Rank-order allreduces reuse one gather tensor per dtype and lane count.
    assert results[0]["scratch"]


def test_check_false_skips_the_agreement_gather(tmp_path):
    results = run_ranks(2, prog.device_unchecked, str(tmp_path / "store"), init_taichi=False, **RUN)
    assert results == [{"checked": 1, "unchecked": 0}] * 2


def test_reduce_lanes_routes_a_transport_buffer_only_when_asked(tmp_path):
    results = run_ranks(
        2, prog.reduce_lanes_routes, str(tmp_path / "store"), init_taichi=False, **RUN
    )
    for result in results:
        assert result["on_device"] and result["ctx_on_device"]
        assert result["device_route"] and result["untouched"]
        assert result["default"] == "AttributeError"
        # The CPU stand-in is not a GPU transport: the capability stays off.
        assert result["capabilities"] == []


@pytest.mark.parametrize("n", [2, pytest.param(3, marks=pytest.mark.slow)])
def test_a_context_reduces_fields_on_the_device_with_the_bits_of_the_host(tmp_path, n):
    results = run_ranks(n, prog.fields_on_device, str(tmp_path / "store"), **RUN)
    cases = len(prog.CASES)
    for result in results:
        assert result["route"] == "device"
        for label in ("lanes", "scalars", "host"):
            assert len(result[label]) == cases
            assert all(result[label].values()), (label, result[label])
        assert result["gathers", "scalars"] == 0 and result["gathers", "host"] >= cases
        # 130 lanes are two allreduces, and the three scalars share one.
        on_device, on_host = result["collectives"]
        assert on_device == {"host": 0, "device": 3 * cases}
        assert on_host == {"host": cases, "device": 0}


def _same_refusal(results, key, *needles):
    messages = [r[key] for r in results]
    assert len(set(messages)) == 1, messages
    for needle in needles:
        assert needle in messages[0], messages[0]


def test_a_refusal_on_one_rank_raises_on_every_rank_on_the_host_route():
    results = run_ranks(2, prog.host_refusals, init_taichi=False, **RUN)
    _same_refusal(results, "short", "refused on some rank", "rank 0: ValueError: lanes")
    _same_refusal(results, "route", "different reductions", "rank 1: sum float64 x 4")
    for result in results:
        assert result["short_after"][0] == result["route_after"][0] == 3


def test_a_refusal_on_one_rank_raises_on_every_rank_on_the_device_route(tmp_path):
    results = run_ranks(2, prog.device_refusals, str(tmp_path / "store"), **RUN)
    _same_refusal(results, "short", "refused on some rank", "rank 0: ValueError: lanes")
    _same_refusal(results, "route", "different reductions", "route host")
    _same_refusal(results, "stream", "refused on some rank", "default CUDA stream")
    _same_refusal(results, "mixed_lanes", "different reductions", "route field")
    for rank, result in enumerate(results):
        for key in ("short_after", "route_after", "stream_after", "mixed_after"):
            assert result[key][0] == 3, key
        assert result["fields"] == [3.0, 3.0, rank + 1.0]


def test_a_pending_exchange_is_allowed_on_every_rank_and_refused_on_one(tmp_path):
    results = run_ranks(2, prog.pending_halo, str(tmp_path / "store"), init_taichi=False, **RUN)
    for rank, result in enumerate(results):
        lanes, halo = result["together"]
        assert lanes == [3.0, 4.0] and halo == [1.0 - rank] * 3
        assert result["one_sided_halo"] == [1.0 - rank] * 3
        assert result["after"][0] == 3
    _same_refusal(results, "one_sided", "different reductions", "pending exchanges 1")


def test_a_timed_out_allreduce_closes_the_device_route(tmp_path):
    results = run_ranks(2, prog.late_peer, str(tmp_path / "store"), init_taichi=False, **RUN)
    first = results[0]
    assert first["timeout"] == "TransportTimeout"
    assert "earlier allreduce failed" in first["unchecked_after"]
    assert "no device work after" in first["post_after"]
    _same_refusal(results, "checked_after", "refused on some rank", "rank 0:")


def test_device_lanes_refusals_on_one_rank_raise_on_every_rank(tmp_path):
    results = run_ranks(2, prog.device_lanes_refusals, str(tmp_path / "store"), **RUN)
    _same_refusal(results, "short_buffer", "refused on some rank", "rank 0: ValueError: lanes")
    _same_refusal(results, "short_field", "refused on some rank", "rank 0: ValueError: lanes")
    for result in results:
        assert result["after_buffer"][0] == result["after_field"][0] == 3
