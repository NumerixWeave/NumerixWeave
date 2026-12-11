"""The x-slab rank programs run on the device transport's code path, without a GPU.

The ``*_on_both`` programs run one of the loopback programs of ``tipf_slab_programs``,
``tipf_kks_slab_programs`` or ``tipf_imex_slab_programs`` twice in the same rank process:
on the loopback context, then on a context over :class:`tidist.transport.TorchTensorTransport`
with ``device="cpu"``, which runs the ``nccl`` transport's code with CPU Torch tensors over
gloo (staging buffers allocated by the transport, Taichi pack and unpack kernels writing the
tensors by pointer, batched posts, the chosen fence mode). A test then compares the two runs
bit for bit. The ranks meet through a file store; every ``run_ranks`` call needs a fresh
store path.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def _tensor_context(ctx: Any, store: str, fence: str) -> Any:
    import tidist
    from tidist.transport import TorchTensorTransport

    transport = TorchTensorTransport(
        ctx.rank,
        ctx.size,
        device="cpu",
        fence=fence,
        init_method="file://" + store,
        timeout=120,
    )
    return tidist.init(transport)


def _on_tensors(ctx: Any, store: str, fence: str, program: Any, *args: Any) -> dict[str, Any]:
    dctx = _tensor_context(ctx, store, fence)
    try:
        result = program(dctx, *args)
        result["transport"] = dctx.transport_name
        return result
    finally:
        dctx.close()


def _host_and_tensors(
    ctx: Any, program: Any, names: list[str], root: str, store: str, fence: str
) -> dict[str, Any]:
    """``program`` on loopback, then on the tensor transport, in this one process.

    Taichi compiles the kernels once for both runs. The result is flat, ``"host.<key>"`` and
    ``"tensor.<key>"`` for every dict the program returns (keyed by scenario), so that
    ``run_ranks_by_precision`` can merge its precision groups.
    """
    host = program(ctx, names, str(Path(root) / "host"))
    tensor = _on_tensors(
        ctx, f"{store}_{names[0]}", fence, program, names, str(Path(root) / "tensor")
    )
    flat: dict[str, Any] = {"transport": tensor.pop("transport")}
    for side, result in (("host", host), ("tensor", tensor)):
        for key, value in result.items():
            if isinstance(value, dict):
                flat[f"{side}.{key}"] = value
    return flat


def binary_on_both(ctx: Any, names: list[str], root: str, store: str, fence: str):
    from tipf_slab_programs import rank_compare

    return _host_and_tensors(ctx, rank_compare, names, root, store, fence)


def kks_on_both(ctx: Any, names: list[str], root: str, store: str, fence: str):
    from tipf_kks_slab_programs import rank_compare

    return _host_and_tensors(ctx, rank_compare, names, root, store, fence)


def imex_on_both(ctx: Any, names: list[str], root: str, store: str, fence: str):
    from tipf_imex_slab_programs import rank_imex_compare

    return _host_and_tensors(ctx, rank_imex_compare, names, root, store, fence)


def records_on_tensors(ctx: Any, name: str, root: str, store: str) -> dict[str, Any]:
    """A whole run through the entry point with exchange profiling on; this rank's record."""
    from tipf_slab_programs import rank_run

    os.environ["NW_TIDIST_PROFILE"] = "host"
    try:
        _on_tensors(ctx, store, "stream", rank_run, name, root)
    finally:
        os.environ.pop("NW_TIDIST_PROFILE", None)
    path = Path(root) / "x_slab" / name / f"parallel_rank{ctx.rank:04d}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def gpu_host_and_nccl(ctx: Any, names: list[str], root: str, store: str) -> dict[str, Any]:
    """On this rank's GPU: every scenario over the host transport, then over nccl per fence.

    Binds the GPU (the rank's ``LOCAL_RANK``), initialises Taichi on CUDA with the scenarios'
    precision, and builds both transports through ``tidist.init`` on one process group.
    Returns ``slab`` and ``exchanges`` keyed ``"<label>/<scenario>"`` (labels ``host``,
    ``nccl_stream``, ``nccl_sync``) and ``transport`` keyed by label, flat so that
    ``run_ranks_by_precision`` can merge the precision groups.
    """
    import taichi as ti
    from tipf_slab_programs import precision_of, rank_compare

    import tidist
    from tidist.device import bind_from_environment

    bind_from_environment()
    ti_type = precision_of(names[0])
    ti.init(
        arch=ti.cuda,
        default_fp=ti.f64 if ti_type == "f64" else ti.f32,
        offline_cache=False,
        enable_fallback=False,
    )
    environ = {**os.environ, "NW_TIDIST_INIT_METHOD": f"file://{store}_{names[0]}"}
    host = tidist.init("host", host_backend="gloo", timeout=300, environ=environ)
    devices = {
        f"nccl_{fence}": tidist.init("nccl", fence=fence, timeout=300, environ=environ)
        for fence in ("stream", "sync")
    }
    out: dict[str, Any] = {"slab": {}, "exchanges": {}, "transport": {}}
    try:
        for label, context in {"host": host, **devices}.items():
            result = rank_compare(context, names, str(Path(root) / label))
            out["transport"][label] = context.transport_name
            for name in names:
                out["slab"][f"{label}/{name}"] = result["slab"][name]
                out["exchanges"][f"{label}/{name}"] = result["exchanges"][name]
    finally:
        for context in devices.values():
            context.close()
        host.close()
    return out
