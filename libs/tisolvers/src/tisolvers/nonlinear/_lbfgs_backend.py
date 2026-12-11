"""Backend selection and partial-sum folding for limited-memory solvers."""

import taichi as ti

from ..utils.reductions import finite_as


def resolve_lbfgs_backend(requested, reduce_dtype, *, is_taichi_vector=True):
    if requested not in ("auto", "host", "device"):
        raise ValueError(f"unknown history_backend {requested!r}")
    if requested == "host":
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
