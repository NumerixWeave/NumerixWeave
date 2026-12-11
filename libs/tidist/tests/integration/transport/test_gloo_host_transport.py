"""The ``host`` transport over torch.distributed gloo, on spawned ranks with a file store."""

from __future__ import annotations

import pytest
from _helpers import tidist_rank_programs as prog

from tidist.testing import run_ranks

pytest.importorskip("torch.distributed")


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
