"""x-slab runs on the device transport's code path equal the host-memory runs bit for bit.

Without a GPU, ``tidist.transport.TorchTensorTransport(device="cpu")`` runs the ``nccl``
transport's code with CPU Torch tensors over gloo: the exchange schedules stage their planes
in tensors the transport allocated, the Taichi pack and unpack kernels write them by pointer,
and the messages go out in batched posts. A halo exchange only copies bytes, so every field
of every step (rates, energies, KKS intermediates and ghost planes, IMEX states and MINRES
diagnostics) must be identical to the loopback run of the same scenario. Both fence modes are
covered: ``stream`` at R = 2 on f64 scenarios, ``sync`` at R = 3 (interior rank, uneven and
width-one slabs) on f32 and checked scenarios. The R = 3 cases carry the ``slow`` marker; the
default run keeps one two-rank ``sync`` case (binary, f32) so that both fences run there.
Each rank runs both sides in one process, so Taichi compiles once. The same comparison on
GPUs is ``python -m tidist.selftest`` and the ``gpu``-marked ``test_x_slab_nccl_gpu.py``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from tipf_imex_slab_programs import imex_precision
from tipf_kks_slab_programs import precision_of as kks_precision
from tipf_slab_programs import precision_of, run_ranks_by_precision
from tipf_tensor_transport_programs import (
    binary_on_both,
    imex_on_both,
    kks_on_both,
    records_on_tensors,
)

from tidist.testing import run_ranks

pytest.importorskip("torch.distributed")

#: (ranks, fence, scenarios): one working precision per case, one rank launch per test. The
#: R = 3 cases are ``slow``.
BINARY = [
    (2, "stream", ["2d_periodic_f64", "2d_dirichlet_x_f64", "3d_periodic_f64"]),
    (2, "sync", ["2d_neumann_x_f32"]),
    pytest.param(3, "sync", ["3d_mixed_f32", "2d_neumann_x_f32"], marks=pytest.mark.slow),
]
KKS = [
    (2, "stream", ["01a_case2_2d"]),
    pytest.param(3, "sync", ["mixed_dirichlet_3d_f32"], marks=pytest.mark.slow),
]
IMEX = [
    (2, "stream", ["imex_2d_dirichlet_x_f64", "imex_3d_mixed_f64"]),
    pytest.param(3, "sync", ["imex_2d_width1_f64"], marks=pytest.mark.slow),
]


def _differences(device: Any, host: Any, path: str = "") -> list[str]:
    """Paths where two nested results differ in any bit (arrays by dtype, shape and bytes)."""
    if isinstance(host, dict):
        if set(device) != set(host):
            return [f"{path}: keys {sorted(device)} != {sorted(host)}"]
        return [d for key in host for d in _differences(device[key], host[key], f"{path}/{key}")]
    if isinstance(host, (list, tuple)):
        if len(device) != len(host):
            return [f"{path}: length {len(device)} != {len(host)}"]
        return [
            d
            for i, (a, b) in enumerate(zip(device, host))
            for d in _differences(a, b, f"{path}[{i}]")
        ]
    if isinstance(host, np.ndarray):
        same = (
            isinstance(device, np.ndarray)
            and device.dtype == host.dtype
            and device.shape == host.shape
            and device.tobytes() == host.tobytes()
        )
        return [] if same else [f"{path}: arrays differ"]
    if isinstance(host, float) and isinstance(device, float):
        return [] if np.float64(device).tobytes() == np.float64(host).tobytes() else [path]
    return [] if device == host else [f"{path}: {device!r} != {host!r}"]


def _compare(results: list[dict]) -> None:
    for rank, result in enumerate(results):
        assert result["transport"] == "torch_gloo"
        keys = sorted(k.split(".", 1)[1] for k in result if k.startswith("tensor."))
        assert keys and keys == sorted(k.split(".", 1)[1] for k in result if k.startswith("host."))
        for key in keys:
            problems = _differences(result[f"tensor.{key}"], result[f"host.{key}"], key)
            assert not problems, f"rank {rank}: " + "; ".join(problems[:10])


@pytest.mark.parametrize(("ranks", "fence", "names"), BINARY)
def test_binary_explicit_on_tensor_buffers_equals_the_host_run(tmp_path, ranks, fence, names):
    _compare(
        run_ranks_by_precision(
            ranks,
            binary_on_both,
            names,
            str(tmp_path / "runs"),
            str(tmp_path / "store"),
            fence,
            precision=precision_of,
            timeout=600,
        )
    )


@pytest.mark.parametrize(("ranks", "fence", "names"), KKS)
def test_kks_explicit_on_tensor_buffers_equals_the_host_run(tmp_path, ranks, fence, names):
    _compare(
        run_ranks_by_precision(
            ranks,
            kks_on_both,
            names,
            str(tmp_path / "runs"),
            str(tmp_path / "store"),
            fence,
            precision=kks_precision,
            timeout=600,
        )
    )


@pytest.mark.parametrize(("ranks", "fence", "names"), IMEX)
def test_minres_imex_on_tensor_buffers_equals_the_host_run(tmp_path, ranks, fence, names):
    _compare(
        run_ranks_by_precision(
            ranks,
            imex_on_both,
            names,
            str(tmp_path / "runs"),
            str(tmp_path / "store"),
            fence,
            precision=imex_precision,
            timeout=600,
        )
    )


def test_rank_record_lists_tensor_staging_and_the_exchange_profile(tmp_path):
    from tipf_slab_programs import ti_init_kwargs

    records = run_ranks(
        2,
        records_on_tensors,
        "2d_periodic_f64",
        str(tmp_path / "run"),
        str(tmp_path / "store"),
        ti_init_kwargs=ti_init_kwargs("f64"),
        timeout=600,
    )
    for rank, record in enumerate(records):
        assert record["rank"] == rank and record["transport"] == "torch_gloo"
        (phis,) = [s for s in record["exchange_schedules"] if s["label"] == "phis"]
        assert phis["staging_location"] == "cpu" and phis["peers"] == [1 - rank]
        # Two ghost planes of 7 float64 points (one component) each way.
        assert phis["staging_bytes"] == 4 * 7 * 8
        (profile,) = [p for p in record["exchange_profile"] if p["label"] == "phis"]
        # One refresh per step (4 steps) plus the setup fill.
        assert profile["exchanges"] == 5
        assert profile["bytes_sent"] == profile["bytes_received"] == 5 * 2 * 7 * 8
        assert profile["mode"] == "host"
