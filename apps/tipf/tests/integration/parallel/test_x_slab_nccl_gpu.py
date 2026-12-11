"""x-slab binary Allen-Cahn over the ``nccl`` transport on two GPUs equals the host run.

Marked ``gpu`` and skipped unless Torch is installed and two GPUs are visible; the owner's
CUDA lane runs it (``uv run pytest apps/tipf/tests -m gpu`` on a two-GPU node). Each rank
binds its own GPU, initialises Taichi on CUDA and runs every scenario three times on one
process group: over the host transport (gloo, planes staged through host memory) and over
``nccl`` with each fence mode. The halo exchange only copies bytes, so every quantity must
be identical across the three, bit for bit.
"""

from __future__ import annotations

import importlib.util
import os

import numpy as np
import pytest
from tipf_slab_programs import precision_of, run_ranks_by_precision
from tipf_tensor_transport_programs import gpu_host_and_nccl

from tidist.device import nvidia_smi_device_count

pytestmark = pytest.mark.gpu

SCENARIOS = ["2d_periodic_f64", "3d_dirichlet_x_f64", "3d_periodic_f32", "3d_mixed_f32"]
QUANTITIES = ("ic", "perturbed", "phis_rates", "energy_density", "one_step", "steps")


def _visible_gpus() -> int:
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is not None:
        return len([entry for entry in mask.split(",") if entry.strip()])
    return nvidia_smi_device_count()


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None or _visible_gpus() < 2,
    reason="needs torch and two visible GPUs",
)
def test_binary_x_slab_over_nccl_equals_the_host_transport_on_two_gpus(tmp_path):
    results = run_ranks_by_precision(
        2,
        gpu_host_and_nccl,
        SCENARIOS,
        str(tmp_path / "runs"),
        str(tmp_path / "store"),
        precision=precision_of,
        init_taichi=False,
        timeout=1800,
    )
    for rank, result in enumerate(results):
        assert result["transport"] == {
            "host": "gloo",
            "nccl_stream": "nccl",
            "nccl_sync": "nccl",
        }
        for label in ("nccl_stream", "nccl_sync"):
            for name in SCENARIOS:
                host_key, key = f"host/{name}", f"{label}/{name}"
                assert result["exchanges"][key] == result["exchanges"][host_key]
                for quantity in QUANTITIES:
                    got = result["slab"][key][quantity]
                    want = result["slab"][host_key][quantity]
                    assert got.dtype == want.dtype, (rank, key, quantity)
                    assert got.tobytes() == want.tobytes(), (rank, key, quantity)
                    assert np.isfinite(got).all(), (rank, key, quantity)
