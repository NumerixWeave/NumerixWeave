"""Robust analytic eigendecomposition of a symmetric 3x3 f64 matrix (Taichi).

Entry point: :func:`sym_eig3` (Eberly's closed form: best-separated extreme
root from ``acos``, the other pair from an exact 2x2 problem). A port of
``ticonstit`` ``sym_eig3``, duplicated because of INV-DG-1; fix both together.
See lesson L012.

Opt-in NW_Engine adapters :func:`sym_eig3_nw` (the layout of :func:`sym_eig3`) and
:func:`sym_invsqrt3_nw` (the floored inverse square root the block smoothers form from
it) are built on ``ti.nw.spectral``. A caller picks them with :func:`eig3_selected_path`
when its kernel is compiled; the qualified set is empty, so the reference stays the
default.
"""

import taichi as ti

from .. import _nw_engine

# 2π/3, used by the closed-form symmetric eigenvalue solver.
# The float constants here enter f64 arithmetic as ``ti.f64(...)``: a bare float literal
# takes default_fp, so under ``default_fp=ti.f32`` it would be rounded to f32 (2π/3 off by
# 3e-8, the root of a negative half-determinant with it; 1e-300 flushed to 0).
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
    return c / ti.sqrt(d + ti.f64(1e-300))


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
    amax = ti.abs(A[0, 0])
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
        if p <= ti.f64(_ISO_RTOL):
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
                beta_ext = 2.0 * ti.cos(angle + ti.f64(_TWO_THIRDS_PI))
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


# NW_Engine adapters on ``ti.nw.spectral``, with the engine's default ``closed_form_tight``
# method. Differences from the reference, all at rounding level or inside its own guard:
# - Isotropy guard: the engine resolves a deviator down to 8 eps of the largest entry; the
#   reference treats a scaled deviator norm up to ``_ISO_RTOL`` (1e-12) as isotropic and
#   returns the mean with the identity basis, so in that band the engine is the more
#   accurate one (eigenvalue error up to ``2e-12`` of the scale in the reference).
# - Non-finite input: the engine reports it in ``status`` and returns zeros; the adapters
#   turn that into NaN, which is what the reference's arithmetic produces for an infinite
#   entry, so a caller sees the same non-finite result on both paths.
# The adapters compute in f64 whatever the dtype of the argument, like the reference.

EIG3_OPERATIONS = (
    "spectral.sym_eig3",
    "spectral.sym_invsqrt",
)

# (operation, dtype, backend) triples that take the native path by default: f64 on x64,
# arm64 and CUDA. The adapters compute in f64 and their callers select with f64.
EIG3_QUALIFIED = frozenset(
    (operation, "f64", arch) for operation in EIG3_OPERATIONS for arch in ("x64", "arm64", "cuda")
)

# The decomposition-based spectral helpers exist from this engine capabilities version on.
EIG3_MIN_CAPABILITIES_VERSION = 18

_NAN = float("nan")


def _eig3_engine_ready() -> bool:
    nw = _nw_engine.engine()
    return nw is not None and nw.CAPABILITIES_VERSION >= EIG3_MIN_CAPABILITIES_VERSION


def eig3_selected_path(dtype=ti.f64) -> str:
    """``"native"`` when every operation of ``EIG3_OPERATIONS`` takes the native path,
    else ``"reference"``.

    The choice is fixed per compilation: call it while the kernel is compiled, or when
    choosing which compiled kernel to launch. The adapters always compute in f64, so
    ``dtype`` is f64 unless a caller computes otherwise. An engine older than
    ``EIG3_MIN_CAPABILITIES_VERSION`` takes the reference, and raises ``RuntimeError`` when
    the native path is forced.
    """
    ready = _eig3_engine_ready()
    qualified = EIG3_QUALIFIED if ready else frozenset()
    query = {
        "dtype": str(dtype),
        "arch": _nw_engine.current_arch_name(),
        "differentiated": _nw_engine.compiling_differentiated_kernel(),
    }
    paths = [_nw_engine.select_path(op, qualified, **query) for op in EIG3_OPERATIONS]
    native = all(path == _nw_engine.NATIVE for path in paths)
    if native and not ready:
        raise RuntimeError(
            f"native 3x3 eigen-decompositions were requested but need NW_Engine capabilities "
            f"version >= {EIG3_MIN_CAPABILITIES_VERSION}"
        )
    return _nw_engine.NATIVE if native else _nw_engine.REFERENCE


def use_native_eig3() -> bool:
    """Compile-time switch for callers of the adapters (see :func:`eig3_selected_path`)."""
    return eig3_selected_path(ti.f64) == _nw_engine.NATIVE


@ti.func
def sym_eig3_nw(A: ti.template()):
    """:func:`sym_eig3` on ``ti.nw.spectral``: ascending ``vec3`` and unit ``mat3`` columns.

    Column signs, and the basis inside a cluster of equal roots, may differ from the
    reference; compare only sign-independent quantities. All NaN when the engine reports a
    non-zero status (non-finite input).
    """
    r = ti.nw.spectral.sym_eig3(ti.cast(A, ti.f64))
    vals = r.evals
    vecs = r.evecs
    if r.status != 0:
        for k in ti.static(range(3)):
            vals[k] = _NAN
        for i, j in ti.static(ti.ndrange(3, 3)):
            vecs[i, j] = _NAN
    return vals, vecs


@ti.func
def sym_invsqrt3_nw(A: ti.template(), floor):
    """``sum_k v_k v_k^T / sqrt(max(lambda_k, floor))`` of symmetric ``A``, one decomposition.

    The function the block smoothers form from :func:`sym_eig3` (eigenvalues floored at
    ``floor``, which must be positive). All NaN when the engine reports a non-zero status.
    """
    r = ti.nw.spectral.sym_eig3(ti.cast(A, ti.f64))
    out = ti.nw.spectral.sym_invsqrt(r, ti.cast(floor, ti.f64))
    if r.status != 0:
        for i, j in ti.static(ti.ndrange(3, 3)):
            out[i, j] = _NAN
    return out
