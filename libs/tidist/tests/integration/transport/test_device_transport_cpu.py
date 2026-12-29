"""The device transport's code path without a GPU: CPU Torch tensors over gloo.

:class:`tidist.transport.TorchTensorTransport` with ``device="cpu"`` runs everything the
``nccl`` transport runs except NCCL itself: buffers allocated once by the transport, Taichi
pack and unpack kernels writing Torch tensors by pointer, batched posts in ``(peer, tag)``
order, both fence modes, the schedules' poisoned receives and sequence words, and the
profiling counters. The loopback schedule programs that run with every rank posting the same
exchanges are run again on it and must give the same bytes as on the host-memory transport.
``sequence_skip`` is not among them: it relies on the loopback pipes buffering a send nobody
receives, while on gloo (and NCCL) that send blocks, so a skipped exchange ends in a
timeout rather than a ``SequenceMismatch``. ``planning_error_on_one_rank`` exercises plan
building, which does not depend on the transport's buffers.

The three-rank cases carry the ``slow`` marker; the default run keeps R <= 2, with the
``sync`` fence covered there by the two-rank suite, by every schedule program (each runs
both fences in one process) and by the synchronisation count.
"""

from __future__ import annotations

import pytest
from _helpers import tidist_device_programs as prog
from _helpers.hosted_ci import skip_on_hosted_macos

from tidist.testing import run_ranks

torch = pytest.importorskip("torch")
pytest.importorskip("torch.distributed")

pytestmark = skip_on_hosted_macos

RUN = {"timeout": 120}


@pytest.mark.parametrize(
    ("n", "fence"), [(2, "stream"), (2, "sync"), pytest.param(3, "sync", marks=pytest.mark.slow)]
)
def test_tensor_transport_exchange_collectives_and_checks(tmp_path, n, fence):
    results = run_ranks(
        n, prog.transport_suite, str(tmp_path / "store"), fence, 4, init_taichi=False, **RUN
    )
    for result in results:
        assert result["name"] == "torch_gloo"
        assert result["fence"] == fence and result["device"] == "cpu"
        assert result["typed"] and result["ring"]
        assert result["self"] == [4.0, 5.0]
        assert result["fence_seconds_nonnegative"]
        assert result["objects"] == [("r", r) for r in range(n)]
        assert result["buffer_errors"] == dict.fromkeys(
            ("numpy", "non_contiguous", "uint8"), "TypeError"
        )
        assert "sent 2 x torch.float64 but the receive buffer holds 3" in result["mismatch"]
        assert result["timeout"] in ("TransportTimeout", "closed by peer")
        assert result["timeout_seconds"] < 30
    assert any(r["timeout"] == "TransportTimeout" for r in results)
    assert len({r["rows"] for r in results}) == 1


#: Buffer rows per target row in the CSR add program.
CSR_CONTRIBUTIONS = 64

#: (program, ranks, args, Taichi init overrides): row refresh and ordered assembly with a
#: shared owner, explicit row lists, every dtype and component layout, periodic and open
#: slabs (R = 2 with the same peer on both faces, R = 3 with an interior rank and two-plane
#: halos) and slabs cut along axes 1 and 2. The CSR add program drives the summation kernel
#: on a host buffer and does not touch the transport; it is kept so that every exchange
#: program of the loopback suite except ``sequence_skip`` and ``planning_error_on_one_rank``
#: also runs here. The R = 3 programs are ``slow``.
SCHEDULE_PROGRAMS = [
    ("node_exchange", 3, (3,), {"fast_math": False}),
    ("explicit_rows", 3, (2,), {"fast_math": False}),
    ("layouts_and_dtypes", 2, (), {}),
    ("slab_exchange", 2, ((5, 3, 2), 1, True, 2), {}),
    ("slab_exchange", 3, ((8, 2, 3), 2, False, 2), {}),
    ("slab_axes", 2, (), {}),
    ("csr_add_against_serial_sum", 1, (CSR_CONTRIBUTIONS,), {"fast_math": False}),
]


@pytest.mark.parametrize(
    ("program", "n", "args", "ti_kwargs"),
    [
        pytest.param(*p, id=f"{p[0]}-r{p[1]}-{i}", marks=[pytest.mark.slow] if p[1] > 2 else [])
        for i, p in enumerate(SCHEDULE_PROGRAMS)
    ],
)
def test_schedules_on_tensor_buffers_match_the_host_transport_bitwise(
    tmp_path, program, n, args, ti_kwargs
):
    results = run_ranks(
        n,
        prog.schedule_program_everywhere,
        str(tmp_path / "store"),
        program,
        *args,
        ti_init_kwargs=ti_kwargs,
        **RUN,
    )
    for result in results:
        # Field bytes, host-path bytes and every named check, for both fences.
        assert result["stream"] == result["host"]
        assert result["sync"] == result["host"]


def test_staging_lives_in_tensors_allocated_by_the_transport(tmp_path):
    results = run_ranks(2, prog.staging_of, str(tmp_path / "store"), "stream", **RUN)
    for result in results:
        assert result["location"] == "cpu"
        assert result["types"] == ["Tensor", "Tensor"]
        assert result["label"] == "phis"
        # Two faces of 4 x 3 points with 2 float32 components, sent and received.
        assert result["bytes"] == 2 * 2 * (4 * 3 * 2) * 4


#: (fence, profile mode, ti.sync() calls per exchange, profile device syncs per exchange).
#: The sync profile synchronises before pack and wait start, and after pack, wait and unpack.
SYNC_CASES = [
    ("stream", "off", 0, 0),
    ("stream", "host", 0, 0),
    ("sync", "off", 1, 0),
    ("stream", "sync", 5, 5),
]


def test_syncs_are_added_only_by_the_sync_fence_and_the_sync_profile(tmp_path):
    exchanges = 4
    cases = [(fence, profile) for fence, profile, _, _ in SYNC_CASES]
    results = run_ranks(2, prog.count_syncs, str(tmp_path / "store"), cases, exchanges, **RUN)
    for per_rank in results:
        for (fence, profile, ti_sync, device_sync), result in zip(SYNC_CASES, per_rank):
            case = (fence, profile)
            assert result["mode"] == profile, case
            calls = result["calls"]
            assert calls["ti_sync"] == ti_sync * exchanges, case
            assert calls["device_sync"] == device_sync * exchanges, case
            if profile == "off":
                # Profiling off reads no clock on the exchange path.
                assert calls["clock"] == 0, case
                assert result["profiles"] == [], case
                continue
            # Two clock reads per phase: pack, post, wait and unpack.
            assert calls["clock"] == 8 * exchanges, case
            (record,) = result["profiles"]
            assert record["label"] == "phis" and record["mode"] == profile
            assert record["exchanges"] == exchanges
            assert record["exchanges_by_pass"] == {"refresh": exchanges}
            # Two ghost planes of 5 x 4 float64 points each way, per exchange.
            assert record["messages_sent"] == record["messages_received"] == 2 * exchanges
            assert record["bytes_sent"] == record["bytes_received"] == 2 * 5 * 4 * 8 * exchanges
            assert record["local_copy_bytes"] == 0
            assert set(record["seconds"]) == {"pack", "post", "fence", "wait", "unpack"}
            assert all(value >= 0.0 for value in record["seconds"].values())


@pytest.mark.skipif(torch.cuda.is_available(), reason="this host has a CUDA device")
def test_nccl_refuses_on_every_rank_without_a_cuda_device(tmp_path):
    results = run_ranks(2, prog.nccl_refusal, str(tmp_path / "store"), init_taichi=False, **RUN)
    for result in results:
        assert "rank 0: Torch sees no CUDA device" in result["message"]
        assert "rank 1: Torch sees no CUDA device" in result["message"]
        assert result["group_left"]
    assert results[0]["message"] == results[1]["message"]
