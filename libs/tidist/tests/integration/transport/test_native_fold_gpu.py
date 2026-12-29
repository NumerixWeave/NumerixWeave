"""The ``nccl_native`` rank-order device fold with the real engine and NCCL on GPUs.

Marked ``gpu``. Skipped, with the reason, unless ``mpirun`` and ``mpi4py`` are present, two
GPUs are visible and the engine offers ``ti.nw.linalg.fold_ranks_into`` on CUDA
(capabilities version 42 or later; :func:`tidist.transport.native_nccl.engine_fold`). Each
test runs ``_helpers/tidist_native_fold_programs.py`` under ``mpirun -n R`` and reads one
JSON report per rank. The first test is an NCCL write followed directly by the fold.

``TIDIST_TEST_SHARED_GPU=1`` (tests only; nothing in ``src/`` reads it) runs the ranks on
ONE GPU: one visible GPU suffices, every rank is pinned to the first visible device, the
ranks get ``NCCL_MULTI_RANK_GPU_ENABLE=1`` and the rank program replaces
``native_nccl.verify_rank_devices`` by a no-op. The rank count is then 2, 3 and 4; without
the variable it is 2, one GPU per rank.
"""

import importlib.util
import json
import os
import pathlib
import shutil
import subprocess
import sys

import pytest

from tidist.device import nvidia_smi_device_count

pytestmark = pytest.mark.gpu

PROGRAM = (
    pathlib.Path(__file__).resolve().parents[2] / "_helpers" / "tidist_native_fold_programs.py"
)
SHARED_GPU = os.environ.get("TIDIST_TEST_SHARED_GPU") == "1"
RANKS = (2, 3, 4) if SHARED_GPU else (2,)


def _visible_gpus() -> list[str]:
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is not None:
        return [e.strip() for e in mask.split(",") if e.strip()]
    return [str(i) for i in range(nvidia_smi_device_count())]


def _skip_reason() -> str:
    if shutil.which("mpirun") is None or importlib.util.find_spec("mpi4py") is None:
        return "needs mpirun and mpi4py (nccl_native runs under a genuine MPI launch)"
    gpus = len(_visible_gpus())
    if SHARED_GPU and gpus < 1:
        return "needs a visible GPU (TIDIST_TEST_SHARED_GPU=1 shares one between the ranks)"
    if not SHARED_GPU and gpus < 2:
        return (
            f"needs two visible GPUs, found {gpus} (TIDIST_TEST_SHARED_GPU=1 runs the ranks "
            "on one GPU)"
        )
    try:
        import taichi as ti
    except ImportError:
        return "needs Taichi"
    from tidist.transport.native_nccl import FOLD_CAPABILITY, engine_fold

    if engine_fold(ti) is None:
        version = getattr(getattr(ti, "nw", None), "CAPABILITIES_VERSION", None)
        return (
            f"the engine (capabilities version {version}) has no linalg.fold_ranks_into on "
            f"CUDA; needs version {FOLD_CAPABILITY} or later"
        )
    return ""


REASON = _skip_reason()
needs_engine_fold = pytest.mark.skipif(bool(REASON), reason=REASON or "available")


@pytest.fixture(params=RANKS, ids=lambda n: f"{n}ranks")
def ranks(request):
    return request.param


def _run(case: str, tmp_path, ranks: int) -> list[dict]:
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    if SHARED_GPU:
        env["CUDA_VISIBLE_DEVICES"] = _visible_gpus()[0]
        env["NCCL_MULTI_RANK_GPU_ENABLE"] = "1"
    subprocess.run(
        ["mpirun", "-n", str(ranks), sys.executable, str(PROGRAM), case, str(tmp_path)],
        env=env,
        check=True,
        timeout=900,
    )
    return [json.loads((tmp_path / f"rank{r}.json").read_text()) for r in range(ranks)]


@needs_engine_fold
def test_an_nccl_write_followed_directly_by_the_fold_needs_no_wait(tmp_path, ranks):
    # After a warm-up round (kernels compiled, the rows scratch holding other values) the
    # measured round stalls the transport's stream before the receive: without the
    # gathered-event wait the fold reads the warm-up rows and this fails.
    results = _run("nccl_write_then_fold", tmp_path, ranks)
    for r in results:
        assert r["lanes_that_can_show_a_stale_fold"] >= 100, r
        assert (r["route"], r["equal"], r["stale_lanes"]) == ("device", True, 0), r


@needs_engine_fold
def test_every_op_dtype_and_lane_count_has_the_reference_bits(tmp_path, ranks):
    results = _run("sweep", tmp_path, ranks)
    for r in results:
        assert set(r["routes"].values()) == {"device"}
        assert r["mismatch"] == [] and r["touched"] == [], r
    assert all(r == results[0] for r in results)


@needs_engine_fold
def test_kernel_write_allreduce_kernel_read_rounds_without_a_host_sync(tmp_path, ranks):
    results = _run("rounds", tmp_path, ranks)
    assert all(r["equal"] for r in results), results
    assert all(r["scratch"] == 1 for r in results)  # one rows scratch, reused every round


@needs_engine_fold
def test_both_fences_hold_with_both_streams_stalled(tmp_path, ranks):
    # A 5 ms host function (usleep) holds back Taichi's stream before each write and the transport's
    # stream before each all-gather: without either event wait the rounds come out wrong.
    results = _run("stalled_streams", tmp_path, ranks)
    for r in results:
        assert r == {"route": "device", "wrong_rounds": []}, r


@needs_engine_fold
def test_rank_order_with_order_sensitive_values_is_the_reference_fold(tmp_path, ranks):
    results = _run("rank_order", tmp_path, ranks)
    for r in results:
        for dtype, case in r.items():
            assert case["route"] == "device", (dtype, case)
            assert case["rank_equal"], (dtype, case)
            # From three ranks every lane's sum depends on the order; order any may differ.
            assert case["order_sensitive"] == (ranks >= 3), (dtype, case)
    assert all(r[d]["rank_bytes"] == results[0][d]["rank_bytes"] for r in results for d in r)


@needs_engine_fold
def test_a_float32_subnormal_sum_is_the_documented_exception(tmp_path, ranks):
    results = _run("subnormal", tmp_path, ranks)
    for r in results:
        assert r["inputs_intact"], r
        # Normal lanes keep the reference bits; both subnormal lanes differ from the
        # unflushed sums (bit patterns compared as integers).
        assert r["normal_equal"], r
        assert r["subnormal_equal"] == [False, False], r
    assert all(r["got"] == results[0]["got"] for r in results)  # same bytes on every rank
