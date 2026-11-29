"""Taichi NaN/Inf scan kernels behind :func:`tifem.utils.numerics.check_nan_inf`.

``ti.init()`` must run before this module is imported (it is imported lazily).
"""

import taichi as ti


@ti.func
def _is_bad_scalar(v: ti.f64) -> ti.i32:
    """Return 1 if *v* is NaN or Inf, else 0."""
    result = ti.i32(0)
    if ti.math.isnan(v) or ti.math.isinf(v):
        result = 1
    return result


@ti.data_oriented
class _NanInfChecker:
    """Taichi data-oriented class that wraps the NaN/Inf scan kernel."""

    @ti.kernel
    def scan_scalar(self, field: ti.template()) -> ti.i32:
        """Count NaN/Inf in a scalar field."""
        has_bad = ti.i32(0)
        for idx in ti.grouped(field):
            ti.atomic_add(has_bad, _is_bad_scalar(field[idx]))
        return has_bad

    @ti.kernel
    def scan_vector(self, field: ti.template()) -> ti.i32:
        """Count NaN/Inf components in a vector field (ndim=1)."""
        has_bad = ti.i32(0)
        for idx in ti.grouped(field):
            vec = field[idx]
            for c in ti.static(range(vec.n)):
                ti.atomic_add(has_bad, _is_bad_scalar(vec[c]))
        return has_bad

    @ti.kernel
    def scan_matrix(self, field: ti.template()) -> ti.i32:
        """Count NaN/Inf components in a matrix field (ndim=2)."""
        has_bad = ti.i32(0)
        for idx in ti.grouped(field):
            mat = field[idx]
            for r in ti.static(range(mat.n)):
                for c in ti.static(range(mat.m)):
                    ti.atomic_add(has_bad, _is_bad_scalar(mat[r, c]))
        return has_bad

    def scan(self, field) -> int:
        """Count NaN/Inf values (components) in a scalar, vector or matrix field; ``0`` means clean."""
        if isinstance(field, ti.MatrixField):
            # Vector fields have ndim=1, matrix fields ndim=2.
            if field.ndim == 1:
                return self.scan_vector(field)
            return self.scan_matrix(field)
        return self.scan_scalar(field)


checker = _NanInfChecker()
