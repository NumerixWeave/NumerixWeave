"""KKSModel kernels take no f64 argument, so the model compiles on Metal (f32 only).

Metal compiles no f64 kernel argument or field (:mod:`tipf.backend`). Kernel argument
annotations are fixed when the class is defined, whatever the model's working dtype, so
checking them covers an f32 model too. The one f64 argument is the ndarray of the on-demand
``_owned_line_sums`` kernel, which the Python method ``_owned_sums`` fills for the
diagnostics; it is not on the step path and its annotation is an ndarray type, not a scalar
``ti.f64``, so the scalar check does not see it and the second test pins it.
"""

from __future__ import annotations

import taichi as ti
from taichi.lang.kernel_impl import Kernel

from tipf.Models.kks import KKSModel


def _kernels() -> dict[str, Kernel]:
    found = {}
    for name in dir(KKSModel):
        primal = getattr(getattr(KKSModel, name, None), "_primal", None)
        if isinstance(primal, Kernel):
            found[name] = primal
    return found


def test_no_kks_kernel_takes_an_f64_argument() -> None:
    kernels = _kernels()
    # The step-limit initialisation is the path a typed f64 argument once took.
    assert "_initialize" in kernels
    offenders = {
        name: [arg.name for arg in kernel.arguments if arg.annotation == ti.f64]
        for name, kernel in kernels.items()
    }
    assert {name: args for name, args in offenders.items() if args} == {}


def test_owned_line_sums_takes_an_f64_ndarray_and_no_scalar_f64() -> None:
    kernel = _kernels()["_owned_line_sums"]
    arguments = {arg.name: arg.annotation for arg in kernel.arguments}
    assert arguments["partials"].dtype == ti.f64
    assert arguments["partials"].ndim == 2
    assert [name for name, annotation in arguments.items() if annotation == ti.f64] == []
