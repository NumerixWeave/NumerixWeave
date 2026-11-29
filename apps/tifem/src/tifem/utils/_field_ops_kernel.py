"""Taichi kernels behind :mod:`tifem.utils.field_ops`, decorated only when lazily imported.

``ti.init()`` must run before this module is imported.
"""

import taichi as ti


@ti.data_oriented
class _FieldOps:
    """In-place field arithmetic kernels (no host round-trip)."""

    @ti.kernel
    def negate_vector(self, field: ti.template()):
        """Negate a vector field in-place on the device."""
        for I in ti.grouped(field):
            vec = field[I]
            for c in ti.static(range(vec.n)):
                field[I][c] = -vec[c]

    @ti.kernel
    def negate_scalar(self, field: ti.template()):
        """Negate a scalar field in-place on the device."""
        for I in ti.grouped(field):
            field[I] = -field[I]

    @ti.kernel
    def elementwise_max_scalar(self, dst: ti.template(), src: ti.template()):
        """In-place ``dst[i] = max(dst[i], src[i])`` for scalar fields."""
        for I in ti.grouped(dst):
            dst[I] = ti.max(dst[I], src[I])

    @ti.kernel
    def axpby(self, out: ti.template(), a: ti.f64, x: ti.template(), b: ti.f64, y: ti.template()):
        """``out = a x + b y`` elementwise (scalar or vector fields of one shape)."""
        for I in ti.grouped(out):
            out[I] = a * x[I] + b * y[I]

    def negate(self, field):
        """Negate *field* in-place. Dispatches scalar vs vector."""
        if isinstance(field, ti.MatrixField):
            self.negate_vector(field)
        else:
            self.negate_scalar(field)


field_ops = _FieldOps()
