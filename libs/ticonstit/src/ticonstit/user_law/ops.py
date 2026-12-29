"""Tensor operations for device code of user laws (f64, ``ti.func``).

Symmetric tensors are 6-vectors ``(xx, yy, zz, xy, xz, yz)`` with tensorial shear, and
``a : b = a^T M b`` with ``M = diag(1, 1, 1, 2, 2, 2)``. A 6x6 matrix here acts on such
vectors in raw components: column ``j`` is the change per unit of component ``j``, where a
shear component stands for both off-diagonal entries. ``el`` is the elastic row ``(K, G)``
in Pa.

Law code calls these functions and never ``ti.nw``, so the choice between a native engine
operation and the reference form stays in this module. All of them are reference forms at
present. Import this module after ``ti.init()``; ``ticonstit.user_law`` does not import it.
"""

import taichi as ti

from .device import vec6

__all__ = [
    "ddot",
    "dev",
    "dev_projector",
    "dyad",
    "iso_stress",
    "iso_tangent",
    "q_mises",
    "trace",
]

mat6 = ti.types.matrix(6, 6, ti.f64)


@ti.func
def trace(a):
    """``a_xx + a_yy + a_zz``."""
    return a[0] + a[1] + a[2]


@ti.func
def dev(a):
    """Deviator ``a - trace(a)/3 I``."""
    mean = (a[0] + a[1] + a[2]) / ti.f64(3.0)
    return vec6(a[0] - mean, a[1] - mean, a[2] - mean, a[3], a[4], a[5])


@ti.func
def ddot(a, b):
    """``a : b``."""
    return (
        a[0] * b[0]
        + a[1] * b[1]
        + a[2] * b[2]
        + ti.f64(2.0) * (a[3] * b[3] + a[4] * b[4] + a[5] * b[5])
    )


@ti.func
def _scaled_q(v):
    """``sqrt(3/2 v:v)`` on components scaled by their largest magnitude, so that values
    near the f64 limits neither overflow nor underflow."""
    amax = ti.f64(0.0)
    for k in ti.static(range(6)):
        amax = ti.max(amax, ti.abs(v[k]))
    unit = ti.select(amax > ti.f64(0.0), amax, ti.f64(1.0))
    w = v / unit
    return amax * ti.sqrt(ti.f64(1.5) * ddot(w, w))


@ti.func
def q_mises(a):
    """``sqrt(3/2 dev(a) : dev(a))``; 0 for a zero deviator."""
    return _scaled_q(dev(a))


@ti.func
def iso_stress(eps, el):
    """``C_el : eps`` for isotropic elasticity."""
    tr = eps[0] + eps[1] + eps[2]
    out = ti.f64(2.0) * el[1] * dev(eps)
    for k in ti.static(range(3)):
        out[k] += el[0] * tr
    return out


@ti.func
def iso_tangent(el):
    """``C_el = K 1 1^T + 2 G P_dev``; the shear diagonal is ``2 G``."""
    K = el[0]
    G2 = ti.f64(2.0) * el[1]
    out = mat6(ti.f64(0.0))
    for r in ti.static(range(3)):
        for c in ti.static(range(3)):
            out[r, c] = K - G2 / ti.f64(3.0)
        out[r, r] += G2
    for r in ti.static(range(3, 6)):
        out[r, r] = G2
    return out


@ti.func
def dev_projector():
    """``P`` with ``P a = dev(a)``."""
    out = mat6(ti.f64(0.0))
    for r in ti.static(range(3)):
        for c in ti.static(range(3)):
            out[r, c] = ti.f64((1.0 if r == c else 0.0) - 1.0 / 3.0)
    for r in ti.static(range(3, 6)):
        out[r, r] = ti.f64(1.0)
    return out


@ti.func
def dyad(a, b):
    """``a b^T M``, which maps ``e`` to ``a (b : e)``."""
    out = mat6(ti.f64(0.0))
    for r in ti.static(range(6)):
        for c in ti.static(range(6)):
            out[r, c] = a[r] * b[c] * ti.f64(1.0 if c < 3 else 2.0)
    return out
