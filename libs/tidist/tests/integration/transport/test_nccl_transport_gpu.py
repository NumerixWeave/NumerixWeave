"""The ``nccl`` transport on two GPUs: the packaged self-test and the stream guard.

Marked ``gpu`` and skipped unless Torch is installed and two GPUs are visible; the owner's
CUDA lane runs it, for example ``uv run pytest libs/tidist/tests -m gpu`` on a two-GPU node.
Each test starts two ranks with ``run_ranks``; every rank binds its own GPU
(``tidist.device.bind_from_environment``) and initialises Taichi on CUDA before building the
transport, so the test process itself never touches CUDA.
"""

from __future__ import annotations

import importlib.util
import json
import os

import pytest
from _helpers import tidist_device_programs as prog

from tidist.device import nvidia_smi_device_count
from tidist.testing import run_ranks

pytestmark = pytest.mark.gpu


def _visible_gpus() -> int:
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is not None:
        return len([entry for entry in mask.split(",") if entry.strip()])
    return nvidia_smi_device_count()


needs_two_gpus = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None or _visible_gpus() < 2,
    reason="needs torch and two visible GPUs",
)


@needs_two_gpus
@pytest.mark.parametrize("mask", ["permuted", "isolated"])
def test_nccl_selftest_matches_the_host_transport_on_two_gpus(tmp_path, mask):
    results = run_ranks(
        2, prog.gpu_selftest, str(tmp_path / "store"), mask, init_taichi=False, timeout=900
    )
    summary = results[0]
    assert summary["ok"], json.dumps(summary, indent=1, default=str)[:6000]
    uuids = {report["environment"]["device"]["uuid"] for report in summary["ranks"]}
    assert len(uuids) == 2  # one GPU per rank
    for report in summary["ranks"]:
        assert {"ordering_nccl_stream", "ordering_nccl_sync"} <= set(report["checks"])


@needs_two_gpus
def test_stream_fence_refuses_a_post_inside_a_side_stream(tmp_path):
    results = run_ranks(
        2, prog.gpu_stream_context_refused, str(tmp_path / "store"), init_taichi=False, timeout=600
    )
    for rank, result in enumerate(results):
        assert result["device"] == "cuda:0"
        assert result["side_stream"] == "TransportError"
        assert result["after"] == [float(2 - rank)] * 4  # the peer's rank + 1
