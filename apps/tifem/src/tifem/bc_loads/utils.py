import taichi as ti


@ti.kernel
def zero_field(x: ti.template()):
    for I in ti.grouped(x):
        x[I] = 0


@ti.kernel
def copy_field(src: ti.template(), dst: ti.template()):
    for I in ti.grouped(src):
        dst[I] = src[I]


@ti.kernel
def subtract_fields(a: ti.template(), b: ti.template(), out: ti.template()):
    """Compute ``out = a - b`` for any field shape; ``out`` may alias ``a`` or ``b``."""
    for I in ti.grouped(a):
        out[I] = a[I] - b[I]
