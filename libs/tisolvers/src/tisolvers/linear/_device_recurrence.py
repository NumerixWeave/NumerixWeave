"""Device recurrence selection and reductions shared by Krylov solvers."""

import taichi as ti

from ..utils.reductions import kahan_fold_into


def has_device_recurrence_support(reduce_dtype) -> tuple[bool, str]:
    nw = getattr(ti, "nw", None)
    capabilities = getattr(nw, "capabilities", None)
    if not callable(capabilities):
        return False, "missing capabilities"
    caps = capabilities()
    op = caps.get("operations", {}).get("_compensated.kahan_step", {})
    arch = ti.lang.impl.current_cfg().arch.name
    if (
        caps.get("version", 0) < 2
        or arch not in ("arm64", "x64", "cuda")
        or arch not in op.get("archs", ())
        or str(reduce_dtype) not in op.get("dtypes", ())
        or not callable(getattr(getattr(nw, "_compensated", None), "kahan_step", None))
    ):
        return False, f"no compensated reduction for {reduce_dtype} on {arch}"
    return True, ""


def resolve_recurrence_backend(request: str, reduce_dtype) -> str:
    if request == "host":
        return "host"
    if request not in ("auto", "device"):
        raise ValueError("recurrence_backend must be auto, host or device")
    supported, reason = has_device_recurrence_support(reduce_dtype)
    if supported:
        return "device"
    if request == "device":
        raise ValueError(reason)
    return "host"


@ti.func
def fold_lane_native(
    out: ti.template(),
    bank: ti.template(),
    lane,
    count: ti.template(),
    stride: ti.template(),
    rd: ti.template(),
):
    kahan_fold_into(out, None, bank, lane, count, stride, 0, False, rd, native=True)


class DeviceRecurrenceMixin:
    def _place_recurrence(self, *names):
        self.recurrence_backend = resolve_recurrence_backend(
            self.recurrence_backend, self._reduce_dtype
        )
        if self.recurrence_backend == "device":
            # Host update kernels declare their scalar arguments as float.
            self._update_dtype = ti.lang.impl.current_cfg().default_fp
            for name in ("thresh", "r2", "alpha", "beta", "rho", *names):
                field = ti.field(self._reduce_dtype)
                setattr(self, f"_{name}_dev", field)
                self.builder.place(field)
            self._step_status = ti.field(ti.i32)
            self.builder.place(self._step_status)

    def _device_threshold(self, r0, bnorm, rtol, atol):
        return (
            self.stopping_threshold(r0, bnorm, rtol, atol)[0]
            if self.stopping(0.0, r0, bnorm, rtol, atol)
            else -1.0
        )

    @ti.func
    def _clear_sum(self, out: ti.template(), lane: ti.template()):
        if ti.static(self.reduction_mode == "pairwise"):
            out[None] = 0
        else:
            for c in range(self._num_partials):
                self.acc_partials[lane, c * self._partial_stride] = 0

    @ti.func
    def _accumulate_product(self, out: ti.template(), lane: ti.template(), I, x, y):
        value = 0.0
        if ti.static(self._kind == "scalar"):
            value = x * y
        elif ti.static(self._kind == "vector"):
            for k in ti.static(range(self._vdim)):
                value += x[k] * y[k]
        else:
            for j, k in ti.static(ti.ndrange(self._mdim, self._mdim)):
                value += x[j, k] * y[j, k]
        if ti.static(self.reduction_mode == "pairwise"):
            ti.atomic_add(out[None], value)
        else:
            ti.atomic_add(self.acc_partials[lane, self._partial_slot(self._lin_index(I))], value)

    @ti.func
    def _finish_sum(self, out: ti.template(), lane: ti.template()):
        if ti.static(self.reduction_mode != "pairwise"):
            fold_lane_native(
                out,
                self.acc_partials,
                lane,
                self._num_partials,
                self._partial_stride,
                self._reduce_dtype,
            )

    @ti.func
    def _device_dot(self, out: ti.template(), x: ti.template(), y: ti.template()):
        self._clear_sum(out, 0)
        for I in ti.grouped(x):
            self._accumulate_product(out, 0, I, x[I], y[I])
        self._finish_sum(out, 0)
