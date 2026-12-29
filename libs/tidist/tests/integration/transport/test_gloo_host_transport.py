"""The ``host`` transport over torch.distributed gloo, on spawned ranks with a file store."""

from __future__ import annotations

import pytest
from _helpers import tidist_rank_programs as prog
from _helpers.hosted_ci import skip_on_hosted_macos

from tidist.testing import run_ranks

pytest.importorskip("torch.distributed")

pytestmark = skip_on_hosted_macos


@pytest.mark.parametrize("n", [2, 3])
def test_gloo_exchange_collectives_and_timeout(tmp_path, n):
    results = run_ranks(n, prog.gloo_suite, str(tmp_path / "store"), init_taichi=False, timeout=120)
    for rank, result in enumerate(results):
        assert result["name"] == "gloo"
        assert result["typed_ok"], rank
        assert result["self"] == [7.0]
        assert result["objects"] == [("r", r) for r in range(n)]
        assert result["timeout"] == "TransportTimeout"
    assert len({r["rows"] for r in results}) == 1


@pytest.mark.parametrize("n", [1, 2, 3])
def test_small_objects_take_one_gather_and_reductions_keep_their_bits(tmp_path, n):
    results = run_ranks(
        n,
        prog.gloo_small_and_large_objects,
        str(tmp_path / "store"),
        init_taichi=False,
        timeout=120,
    )
    rows = prog.reduction_rows(n)
    # The sum of the ranks from the lowest to the highest, one addition after the other.
    total = rows[0].copy()
    for row in rows[1:]:
        total = total + row
    for result in results:
        assert result["limit_is_exact"]
        assert result["objects"] == {
            "small": (True, 1),
            "at_limit": (True, 1),
            "one_rank_above": (True, 2),
            "one_rank_large": (True, 2),
        }
        assert result["rows"] == (True, 1)
        for name, want in (("sum", total), ("max", rows.max(axis=0)), ("min", rows.min(axis=0))):
            assert result[name] == want.tobytes(), name


def test_init_host_selects_gloo_from_the_launcher_environment(tmp_path):
    results = run_ranks(
        2, prog.init_host_gloo, str(tmp_path / "store"), init_taichi=False, timeout=120
    )
    assert results == [("gloo", 0, 1), ("gloo", 1, 1)]


def test_gloo_close_right_after_a_collective_does_not_hang(tmp_path):
    cycles = 10
    results = run_ranks(
        2,
        prog.gloo_close_right_after_a_collective,
        str(tmp_path),
        cycles,
        init_taichi=False,
        timeout=60,
    )
    assert results == [cycles, cycles]
