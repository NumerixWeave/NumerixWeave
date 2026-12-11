"""``python -m tidist.selftest`` on CPU ranks: it passes, it catches stale sends, and it
hands out its summary before any transport closes.

The default run passes the self-test on two ranks; the three-rank run (an interior rank, and
the same peer never on both sides) carries the ``slow`` marker.
"""

from __future__ import annotations

import pytest
from _helpers import tidist_device_programs as prog

from tidist.testing import run_ranks

pytest.importorskip("torch.distributed")


@pytest.mark.parametrize("ranks", [2, pytest.param(3, marks=pytest.mark.slow)])
def test_selftest_passes_on_cpu_tensors_over_gloo(tmp_path, ranks):
    results = run_ranks(ranks, prog.selftest_cpu, str(tmp_path / "store"), ["stream", "sync"])
    summary = results[0]
    assert all(r == summary for r in results)
    assert summary["ok"], summary
    for report in summary["ranks"]:
        checks = report["checks"]
        assert "ordering_torch_gloo_stream" in checks and "rows_f64" in checks
        assert all(check["ok"] for check in checks.values())
        (timing,) = report["timing"]
        assert set(timing) >= {"host", "torch_gloo_stream", "torch_gloo_sync"}


def test_selftest_reports_a_transport_that_sends_stale_buffers(tmp_path):
    results = run_ranks(2, prog.selftest_with_stale_sends, str(tmp_path / "store"))
    summary = results[0]
    assert not summary["ok"]
    for report in summary["ranks"]:
        checks = report["checks"]
        assert not checks["3d_f64_periodic"]["ok"]
        assert (
            "torch_gloo_stream: differs from the host transport"
            in (checks["3d_f64_periodic"]["failures"])
        )
        assert not checks["ordering_torch_gloo_stream"]["ok"]
        assert checks["ordering_host"]["ok"]


def test_selftest_hands_out_the_summary_before_the_transports_close(tmp_path):
    # A teardown that hangs must not lose the result: the summary comes first.
    results = run_ranks(2, prog.selftest_summary_before_close, str(tmp_path / "store"))
    for events in results:
        assert events == [
            "summary ok=True",
            "close TorchTensorTransport",
            "close GlooTransport",
        ], events
