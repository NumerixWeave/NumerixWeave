"""``python -m tidist.selftest`` on CPU ranks: it passes, it catches stale sends, and it
hands out its summary before any transport closes.

The default run passes the self-test on one and two ranks; the three-rank run (an interior
rank, and the same peer never on both sides) carries the ``slow`` marker.
"""

from __future__ import annotations

import pytest
from _helpers import tidist_device_programs as prog
from _helpers.hosted_ci import skip_on_hosted_macos

from tidist.testing import run_ranks

pytest.importorskip("torch.distributed")


@pytest.mark.parametrize(
    "ranks",
    [1, pytest.param(2, marks=skip_on_hosted_macos), pytest.param(3, marks=pytest.mark.slow)],
)
def test_selftest_passes_on_cpu_tensors_over_gloo(tmp_path, ranks):
    results = run_ranks(ranks, prog.selftest_cpu, str(tmp_path / "store"), ["stream", "sync"])
    summary = results[0]
    assert all(r == summary for r in results)
    assert summary["ok"], summary
    for report in summary["ranks"]:
        checks = report["checks"]
        assert "ordering_torch_gloo_stream" in checks
        # Interface rows need a neighbour; one rank skips them.
        assert ("rows_f64" in checks) == (ranks > 1)
        assert all(check["ok"] for check in checks.values())
        (timing,) = report["timing"]
        assert set(timing) >= {"host", "torch_gloo_stream", "torch_gloo_sync"}


@skip_on_hosted_macos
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


@skip_on_hosted_macos
def test_selftest_hands_out_the_summary_before_the_transports_close(tmp_path):
    # A teardown that hangs must not lose the result: the summary comes first.
    results = run_ranks(2, prog.selftest_summary_before_close, str(tmp_path / "store"))
    for events in results:
        assert events == [
            "summary ok=True",
            "close TorchTensorTransport",
            "close GlooTransport",
        ], events


@pytest.mark.parametrize("ranks", [1, 2])
def test_selftest_allreduce_suite_passes_on_cpu_tensors(tmp_path, ranks):
    # One rank is what a single-GPU run sees: every check, the refusal included, must pass
    # without a peer to agree with.
    from _helpers import tidist_allreduce_programs as allreduce_prog

    results = run_ranks(ranks, allreduce_prog.selftest_allreduce_cpu, str(tmp_path / "store"))
    summary = results[0]
    assert all(r == summary for r in results)
    assert summary["ok"], summary
    for report in summary["ranks"]:
        checks = report["checks"]
        # Only the allreduce suite ran.
        assert all(name.startswith("allreduce_") for name in checks)
        assert "timing" not in report
        for fence in ("stream", "sync"):
            for order in ("rank", "any"):
                check = checks[f"allreduce_torch_gloo_{fence}_{order}"]
                assert check["ok"] and check["ranks_identical"], check
                assert check["route"] == {"sum": "device", "or": "device"}
                assert checks[f"allreduce_ordering_torch_gloo_{fence}_{order}"]["ok"]
                assert checks[f"allreduce_pending_halo_torch_gloo_{fence}_{order}"]["ok"]
            assert checks[f"allreduce_special_torch_gloo_{fence}"]["ok"]
            assert checks[f"allreduce_refusal_torch_gloo_{fence}"]["ok"]
            assert checks[f"allreduce_torch_gloo_{fence}_rank"]["bitwise_with_host"]
            assert checks[f"allreduce_torch_gloo_{fence}_rank"]["max_abs_diff"] == 0.0
        assert "three or more" in report["allreduce_limits"]
        lanes = [entry["lanes"] for entry in report["allreduce_timing"]]
        assert lanes == [1, 34, 128]
        entry = report["allreduce_timing"][0]
        assert set(entry) >= {
            "host_reduce_lanes",
            "torch_gloo_stream_rank",
            "torch_gloo_sync_any",
        }
        assert entry["torch_gloo_stream_rank"]["pipelined_s"] > 0.0


@pytest.mark.parametrize("ranks", [1, 2])
def test_selftest_allreduce_checks_pass_on_the_loopback_transport(ranks):
    # The host route of the loopback harness: at one rank the refusal is the local
    # ValueError, at two the agreement's TransportError on both ranks.
    from _helpers import tidist_allreduce_programs as allreduce_prog

    results = run_ranks(ranks, allreduce_prog.selftest_allreduce_loopback)
    for checks in results:
        assert checks and all(name.startswith("allreduce_") for name in checks)
        assert all(check["ok"] for check in checks.values()), checks
        refusal = checks["allreduce_refusal_loopback"]["message"]
        if ranks == 1:
            assert refusal.startswith("ValueError: lanes must be in [0, 2]"), refusal
        else:
            assert refusal.startswith("TransportError:") and "refused" in refusal, refusal


def test_selftest_allreduce_suite_reports_a_transport_that_does_not_reduce(tmp_path):
    from _helpers import tidist_allreduce_programs as allreduce_prog

    results = run_ranks(2, allreduce_prog.selftest_allreduce_skipped, str(tmp_path / "store"))
    summary = results[0]
    assert not summary["ok"]
    for report in summary["ranks"]:
        checks = report["checks"]
        assert not checks["allreduce_torch_gloo_stream_rank"]["ok"]
        assert not checks["allreduce_torch_gloo_stream_rank"]["ranks_identical"]
        assert not checks["allreduce_ordering_torch_gloo_stream_rank"]["ok"]
