"""Robust analytic eigendecomposition of a symmetric 3x3 f64 matrix (Taichi).

Entry point: :func:`sym_eig3` (Eberly's closed form: best-separated extreme
root from ``acos``, the other pair from an exact 2x2 problem). A port of
``ticonstit`` ``sym_eig3``, duplicated because of INV-DG-1; fix both together.
See lesson L012.
"""

import taichi as ti

# 2π/3, used by the closed-form symmetric eigenvalue solver.
_TWO_THIRDS_PI = 2.0943951023931953

# Relative isotropy threshold on the ``amax``-rescaled deviator norm ``p``;
# an exact ``p == 0`` test misses isotropic input by ~1 ulp and yields 0/0.
# Keep equal to ``_ISO_RTOL`` in ``ticonstit/utils/tensor_spectral.py``.
_ISO_RTOL = 1e-12


@ti.func
def _eig3_isolated_eigvec(
    n00: ti.f64,
    n11: ti.f64,
    n22: ti.f64,
    n01: ti.f64,
    n02: ti.f64,
    n12: ti.f64,
    beta: ti.f64,
) -> ti.math.vec3:
    """Unit eigenvector of the isolated root ``beta`` of ``N = (As - qI)/p``.

    Largest-norm cross product of two rows of ``N - beta I``; the ``1e-300``
    keeps a numerically isotropic operand finite.
    """
    r0 = ti.Vector([n00 - beta, n01, n02], dt=ti.f64)
    r1 = ti.Vector([n01, n11 - beta, n12], dt=ti.f64)
    r2 = ti.Vector([n02, n12, n22 - beta], dt=ti.f64)
    c01 = r0.cross(r1)
    c02 = r0.cross(r2)
    c12 = r1.cross(r2)
    d01 = c01.dot(c01)
    d02 = c02.dot(c02)
    d12 = c12.dot(c12)
    c = c01
    d = d01
    if d02 > d:
        c = c02
        d = d02
    if d12 > d:
        c = c12
        d = d12
    return c / ti.sqrt(d + 1e-300)


@ti.func
def _eig3_complement_eigenpair(
    n00: ti.f64,
    n11: ti.f64,
    n22: ti.f64,
    n01: ti.f64,
    n02: ti.f64,
    n12: ti.f64,
    W: ti.template(),
):
    """Remaining eigenpair of ``N`` from the 2x2 problem orthogonal to ``W``.

    Returns ``(vec2(mu_lo, mu_hi), v_lo)``. Solving the pair here rather than
    via ``acos`` keeps a near-degenerate pair at the f64 floor (~1e-9 otherwise).
    """
    U = ti.Vector([0.0, 0.0, 0.0], dt=ti.f64)
    if ti.abs(W[0]) > ti.abs(W[1]):
        inv = 1.0 / ti.sqrt(W[0] * W[0] + W[2] * W[2])
        U = ti.Vector([-W[2] * inv, 0.0, W[0] * inv], dt=ti.f64)
    else:
        inv = 1.0 / ti.sqrt(W[1] * W[1] + W[2] * W[2])
        U = ti.Vector([0.0, W[2] * inv, -W[1] * inv], dt=ti.f64)
    V = W.cross(U)
    BU = ti.Vector(
        [
            n00 * U[0] + n01 * U[1] + n02 * U[2],
            n01 * U[0] + n11 * U[1] + n12 * U[2],
            n02 * U[0] + n12 * U[1] + n22 * U[2],
        ],
        dt=ti.f64,
    )
    BV = ti.Vector(
        [
            n00 * V[0] + n01 * V[1] + n02 * V[2],
            n01 * V[0] + n11 * V[1] + n12 * V[2],
            n02 * V[0] + n12 * V[1] + n22 * V[2],
        ],
        dt=ti.f64,
    )
    t00 = U.dot(BU)
    t01 = U.dot(BV)
    t11 = V.dot(BV)
    mid = 0.5 * (t00 + t11)
    rad = ti.sqrt(0.25 * (t00 - t11) * (t00 - t11) + t01 * t01)
    mu0 = mid - rad
    mu1 = mid + rad
    m00 = t00 - mu0
    m01 = t01
    m11 = t11 - mu0
    a00 = ti.abs(m00)
    a01 = ti.abs(m01)
    a11 = ti.abs(m11)
    low = U  # fallback when the 2x2 block is numerically zero
    if a00 >= a11:
        if ti.max(a00, a01) > 0.0:
            if a00 >= a01:
                t = m01 / m00
                s = 1.0 / ti.sqrt(1.0 + t * t)
                low = (t * s) * U - s * V
            else:
                t = m00 / m01
                s = 1.0 / ti.sqrt(1.0 + t * t)
                low = s * U - (t * s) * V
    else:
        if ti.max(a11, a01) > 0.0:
            if a11 >= a01:
                t = m01 / m11
                s = 1.0 / ti.sqrt(1.0 + t * t)
                low = s * U - (t * s) * V
            else:
                t = m11 / m01
                s = 1.0 / ti.sqrt(1.0 + t * t)
                low = (t * s) * U - s * V
    return ti.Vector([mu0, mu1], dt=ti.f64), low


@ti.func
def sym_eig3(A: ti.template()):
    """Eigenvalues (ascending ``vec3``) and unit eigenvectors (``mat3`` columns) of symmetric ``A``.

    Same contract as ``ti.sym_eig(A, dt=ti.f64)``.
    """
    amax = 0.0
    for i in ti.static(range(3)):
        for j in ti.static(range(3)):
            amax = ti.max(amax, ti.abs(A[i, j]))

    vals = ti.Vector([0.0, 0.0, 0.0], dt=ti.f64)
    vecs = ti.Matrix.identity(ti.f64, 3)
    if amax > 0.0:
        As = A * (1.0 / amax)  # scale for conditioning; eigenvectors unchanged
        a00 = As[0, 0]
        a11 = As[1, 1]
        a22 = As[2, 2]
        a01 = As[0, 1]
        a02 = As[0, 2]
        a12 = As[1, 2]
        q = (a00 + a11 + a22) / 3.0
        b00 = a00 - q
        b11 = a11 - q
        b22 = a22 - q
        p2 = (b00 * b00 + b11 * b11 + b22 * b22 + 2.0 * (a01 * a01 + a02 * a02 + a12 * a12)) / 6.0
        p = ti.sqrt(p2)
        if p <= _ISO_RTOL:
            # As is numerically q*I: any orthonormal basis is correct to O(_ISO_RTOL).
            vals = ti.Vector([q * amax, q * amax, q * amax], dt=ti.f64)
        else:
            ip = 1.0 / p
            n00 = b00 * ip
            n11 = b11 * ip
            n22 = b22 * ip
            n01 = a01 * ip
            n02 = a02 * ip
            n12 = a12 * ip
            c00 = n11 * n22 - n12 * n12
            c01 = n01 * n22 - n12 * n02
            c02 = n01 * n12 - n11 * n02
            det = n00 * c00 - n01 * c01 + n02 * c02
            half = ti.max(-1.0, ti.min(1.0, 0.5 * det))
            angle = ti.acos(half) / 3.0
            # sign(halfDet) picks the extreme best separated from the cluster; only that
            # root comes from acos, the pair from the exact 2x2 complement (f64 floor).
            extreme_is_max = half >= 0.0
            beta_ext = 2.0 * ti.cos(angle)
            if half < 0.0:
                beta_ext = 2.0 * ti.cos(angle + _TWO_THIRDS_PI)
            W = _eig3_isolated_eigvec(n00, n11, n22, n01, n02, n12, beta_ext)
            pair, low = _eig3_complement_eigenpair(n00, n11, n22, n01, n02, n12, W)
            # Declared before the branch: Taichi scopes a name first assigned inside a
            # runtime ``if`` to that branch (see lesson L130).
            v0 = ti.Vector([0.0, 0.0, 0.0], dt=ti.f64)
            v1 = ti.Vector([0.0, 0.0, 0.0], dt=ti.f64)
            v2 = ti.Vector([0.0, 0.0, 0.0], dt=ti.f64)
            if extreme_is_max:
                vals = ti.Vector(
                    [
                        (q + p * pair[0]) * amax,
                        (q + p * pair[1]) * amax,
                        (q + p * beta_ext) * amax,
                    ],
                    dt=ti.f64,
                )
                v0 = low
                v2 = W
                v1 = v2.cross(v0)
            else:
                vals = ti.Vector(
                    [
                        (q + p * beta_ext) * amax,
                        (q + p * pair[0]) * amax,
                        (q + p * pair[1]) * amax,
                    ],
                    dt=ti.f64,
                )
                v0 = W
                v1 = low
                v2 = v0.cross(v1)
            vecs = ti.Matrix(
                [
                    [v0[0], v1[0], v2[0]],
                    [v0[1], v1[1], v2[1]],
                    [v0[2], v1[2], v2[2]],
                ],
                dt=ti.f64,
            )
    return vals, vecs
