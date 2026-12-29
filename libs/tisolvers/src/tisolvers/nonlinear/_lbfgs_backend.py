"""Backend selection and partial-sum folding for limited-memory solvers."""

import taichi as ti

from ..utils.collective import DistributedReductionsUnsupported
from ..utils.reductions import finite_as


def resolve_lbfgs_backend(requested, reduce_dtype, *, is_taichi_vector=True, owned_only=False):
    """``"host"`` or ``"device"`` for the requested history.

    ``owned_only``: the reductions count the owned entries of a ``CollectiveSpace``. The device
    history folds every stored entry of this rank, so ``"auto"`` is then ``"host"`` and
    ``"device"`` raises ``DistributedReductionsUnsupported``.
    """
    if requested not in ("auto", "host", "device"):
        raise ValueError(f"unknown history_backend {requested!r}")
    if owned_only and requested == "device":
        raise DistributedReductionsUnsupported(
            "history_backend='device' is not qualified on a CollectiveSpace: its folds and "
            "directional derivative are of this rank only; use 'auto' or 'host'"
        )
    if owned_only or requested == "host":
        return "host"
    nw = getattr(ti, "nw", None)
    if (
        is_taichi_vector
        and nw is not None
        and nw.capabilities().get("version", 0) >= 2
        and nw.supports(
            "_compensated.kahan_step", dtype=reduce_dtype, arch=ti.lang.impl.current_cfg().arch
        )
    ):
        return "device"
    if requested == "device":
        raise ValueError("device history requires Taichi vectors and compensated reduction support")
    return "host"


@ti.func
def fold_lane_compensated(bank: ti.template(), lane, count, stride, dtype: ti.template()):
    total = ti.cast(0, dtype)
    correction = ti.cast(0, dtype)
    plain = ti.cast(0, dtype)
    ti.loop_config(serialize=True)
    for i in range(count):
        term = bank[lane, i * stride]
        plain += term
        total, correction = ti.nw._compensated.kahan_step(total, correction, term)
    return ti.select(finite_as(total, dtype), total + correction, plain)
