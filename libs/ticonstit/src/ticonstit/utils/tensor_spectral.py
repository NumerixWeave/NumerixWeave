"""Spectral helpers for symmetric 3×3 tensors (``@ti.func``, f64).

Entry points: :func:`sym_eig3`, :func:`spd_log`, :func:`spd_exp`, :func:`dlog_spd`, the
GooseFFT-convention identities :func:`I4`, :func:`I4rt`, :func:`I4s`, :func:`II`, and
:func:`r4_to_voigt6`. Eigenvalues ascend; eigenvectors are matrix columns. ``R4`` is the
flat 81-vector ``i*27 + j*9 + k*3 + l``. see lesson L018 (ti.sym_eig)

NW_Engine adapters :func:`spd_log_nw`, :func:`spd_exp_nw`, :func:`dlog_spd_nw` and
:func:`spd_log_dlog_nw` have the signatures and return layouts of the reference functions
and are built on ``ti.nw.spectral``. A caller picks them with :func:`spectral_selected_path`
when its kernel is compiled: on NW_Engine (capabilities version 18 or later) they are the
default in f64 on x64, arm64 and CUDA (``SPECTRAL_QUALIFIED``); upstream Taichi, an older
engine, a differentiated kernel and ``_nw_engine.set_path_override("reference")`` take the
reference. The adapters of the Miehe spectral split, :func:`positive_part_split_nw` and
:func:`principal_values_nw`, have their own switch, :func:`spectral_damage_selected_path`,
with the same default (``SPECTRAL_DAMAGE_QUALIFIED``).
"""

import taichi as ti

from .. import _nw_engine
from .elastic_tensor import VOIGT_INDICES
from .math_utils import R4

# Silent eigenvalue floor before ln(λ): a non-SPD input is masked, not reported.
_EIG_FLOOR = 1e-300

# The float constants of this module enter f64 arithmetic as ``ti.f64(...)``: a bare float
# literal takes default_fp, so under ``default_fp=ti.f32`` it would be rounded to f32 (2π/3
# off by 3e-8; 1e-300 flushed to 0). Same rule in ``tisolvers/utils/eig3.py``.
_TWO_THIRDS_PI = 2.0943951023931953

# Relative isotropy threshold on the rescaled (max|A_ij| = 1) deviator norm; an
# exact p == 0 test misses isotropic tensors by ~1 ulp and NaNs the eigenvectors.
# Twin of ``_ISO_RTOL`` in ``tisolvers/utils/eig3.py``; keep the two equal.
_ISO_RTOL = 1e-12


# sym_eig3: Eberly's robust closed-form method ("A Robust Eigensolver for 3×3
# Symmetric Matrices"): one extreme root from the trigonometric form, the other two
# from the exact 2×2 problem in its orthogonal complement.


@ti.func
def _sym3_isolated_eigvec(
    n00: ti.f64,
    n11: ti.f64,
    n22: ti.f64,
    n01: ti.f64,
    n02: ti.f64,
    n12: ti.f64,
    beta: ti.f64,
) -> ti.math.vec3:
    """Unit eigenvector of the isolated root ``beta`` of ``N = (As − qI)/p``: largest-norm row cross product of ``N − βI``.

    ``+1e-300`` keeps the result finite for a numerically isotropic operand.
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
def _sym3_complement_eigenpair(
    n00: ti.f64,
    n11: ti.f64,
    n22: ti.f64,
    n01: ti.f64,
    n02: ti.f64,
    n12: ti.f64,
    W: ti.template(),
):
    """Return ``(vec2(mu_lo, mu_hi), v_lo)`` from the 2×2 problem orthogonal to ``W``.

    The 2×2 ``mid ± rad`` form keeps a near-degenerate pair at the f64 floor, where
    the closed-form ``acos`` roots are limited to ~1e-9.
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
    """Return ``(eigenvalues, eigenvectors)`` of symmetric ``A``: ascending ``vec3`` and unit columns of a ``mat3``."""
    # Seeded from an entry, not ``0.0``: a literal seed is a default_fp local, so under an f32
    # default ``amax`` was f32 (its reciprocal off by 6e-8, 0 below 1e-45, inf above 3e38).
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
            # Triple eigenvalue: any orthonormal basis is correct; keep I.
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
            # sign(half) picks the extreme root best separated from the other two.
            extreme_is_max = half >= 0.0
            beta_ext = 2.0 * ti.cos(angle)
            if half < 0.0:
                beta_ext = 2.0 * ti.cos(angle + ti.f64(_TWO_THIRDS_PI))
            W = _sym3_isolated_eigvec(n00, n11, n22, n01, n02, n12, beta_ext)
            pair, low = _sym3_complement_eigenpair(n00, n11, n22, n01, n02, n12, W)
            # see lesson L130 (declare before a runtime if)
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


# The result and its accumulator are f64 matrices: ``ti.math.mat3`` follows default_fp, so
# under ``default_fp=ti.f32`` it rounded every term of the sums to f32.
_MAT3_F64 = ti.types.matrix(3, 3, ti.f64)


@ti.func
def spd_log(A: ti.template()) -> _MAT3_F64:
    """Return ``log(A) = Σ ln(λ_k) v_k⊗v_k`` for SPD ``A``; eigenvalues are floored at ``1e-300``."""
    eigenvalues, eigenvectors = sym_eig3(A)
    result = ti.Matrix.zero(ti.f64, 3, 3)
    for k in ti.static(range(3)):
        lam = eigenvalues[k]
        if lam < ti.f64(_EIG_FLOOR):
            lam = ti.f64(_EIG_FLOOR)
        log_lam = ti.log(lam)
        vk = ti.Vector([eigenvectors[0, k], eigenvectors[1, k], eigenvectors[2, k]], dt=ti.f64)
        for i in ti.static(range(3)):
            for j in ti.static(range(3)):
                result[i, j] += log_lam * vk[i] * vk[j]
    return result


@ti.func
def spd_exp(A: ti.template()) -> _MAT3_F64:
    """Return ``exp(A) = Σ exp(λ_k) v_k⊗v_k`` for symmetric ``A`` (e.g. a Hencky strain)."""
    eigenvalues, eigenvectors = sym_eig3(A)
    result = ti.Matrix.zero(ti.f64, 3, 3)
    for k in ti.static(range(3)):
        exp_lam = ti.exp(eigenvalues[k])
        vk = ti.Vector([eigenvectors[0, k], eigenvectors[1, k], eigenvectors[2, k]], dt=ti.f64)
        for i in ti.static(range(3)):
            for j in ti.static(range(3)):
                result[i, j] += exp_lam * vk[i] * vk[j]
    return result


# GooseFFT index convention: I4_ijkl = δ_il δ_jk (I4 : A = Aᵀ), I4rt_ijkl = δ_ik δ_jl,
# I4s = (I4 + I4rt)/2, II_ijkl = δ_ij δ_kl. ``R4_contract_R2`` contracts the last
# pair kl, so there ``R4_contract_R2(I4rt, A) = A``.


@ti.func
def _idx(i, j, k, l) -> ti.i32:
    """Flat ``R4`` index for element ijkl (``i*27 + j*9 + k*3 + l``)."""
    return i * 27 + j * 9 + k * 3 + l


@ti.func
def I4() -> R4:
    """GooseFFT ``I4_ijkl = delta_il delta_jk`` as an ``R4`` 81-vector."""
    C = R4(0.0)
    for i in ti.static(range(3)):
        for j in ti.static(range(3)):
            for k in ti.static(range(3)):
                for l in ti.static(range(3)):
                    C[_idx(i, j, k, l)] = float((i == l) and (j == k))
    return C


@ti.func
def I4rt() -> R4:
    """GooseFFT ``I4rt_ijkl = delta_ik delta_jl`` as an ``R4`` 81-vector."""
    C = R4(0.0)
    for i in ti.static(range(3)):
        for j in ti.static(range(3)):
            for k in ti.static(range(3)):
                for l in ti.static(range(3)):
                    C[_idx(i, j, k, l)] = float((i == k) and (j == l))
    return C


@ti.func
def I4s() -> R4:
    """GooseFFT symmetriser ``I4s = (I4 + I4rt) / 2`` as an ``R4`` 81-vector."""
    return 0.5 * (I4() + I4rt())


@ti.func
def II() -> R4:
    """GooseFFT ``II_ijkl = delta_ij delta_kl`` (= ``dyad22(I, I)``) as ``R4``."""
    C = R4(0.0)
    for i in ti.static(range(3)):
        for j in ti.static(range(3)):
            for k in ti.static(range(3)):
                for l in ti.static(range(3)):
                    C[_idx(i, j, k, l)] = float((i == j) and (k == l))
    return C


@ti.func
def dyad22(A: ti.template(), B: ti.template()) -> R4:
    """Outer product of two 3x3 tensors: ``(A (x) B)_ijkl = A_ij B_kl``."""
    C = R4(0.0)
    for i in ti.static(range(3)):
        for j in ti.static(range(3)):
            for k in ti.static(range(3)):
                for l in ti.static(range(3)):
                    C[_idx(i, j, k, l)] = A[i, j] * B[k, l]
    return C


@ti.func
def dyad11(a: ti.template(), b: ti.template()) -> ti.math.mat3:
    """Outer product of two 3-vectors: ``(a (x) b)_ij = a_i b_j`` -> 3x3."""
    C = ti.math.mat3(0.0)
    for i in ti.static(range(3)):
        for j in ti.static(range(3)):
            C[i, j] = a[i] * b[j]
    return C


# Pair-relative degeneracy threshold for dlog_spd: |λ_n − λ_m| < rtol·max(|λ_m|, |λ_n|).
# A spectrum-absolute threshold misclassifies well-separated small pairs. The same
# band is where arm64 ti.sym_eig loses eigenvector accuracy (the dlog FD test xfails there).
_DLOG_DEGEN_RTOL = 1e-6


@ti.func
def dlog_spd(A: ti.template()) -> R4:
    """Return ``d log(A)/dA = Σ_mn gc_mn (v_m⊗v_n)⊗(v_m⊗v_n)`` as ``R4`` (GooseFFT ``dln2_d2``).

    ``gc_mn = (ln λ_n − ln λ_m)/(λ_n − λ_m)``, replaced by ``1/λ_mid`` for a
    near-degenerate pair. Major- but not minor-symmetric; contract it with a
    symmetric increment.
    """
    eigenvalues, eigenvectors = sym_eig3(A)

    result = R4(0.0)
    for m in ti.static(range(3)):
        for n in ti.static(range(3)):
            lam_m = eigenvalues[m]
            lam_n = eigenvalues[n]
            # Floor as in spd_log; ln(λ ≤ 0) would NaN the tangent.
            if lam_m < ti.f64(_EIG_FLOOR):
                lam_m = ti.f64(_EIG_FLOOR)
            if lam_n < ti.f64(_EIG_FLOOR):
                lam_n = ti.f64(_EIG_FLOOR)
            # ti.select evaluates both arms, so the discarded one must stay finite.
            denom = lam_n - lam_m
            pair_scale = ti.max(ti.abs(lam_m), ti.abs(lam_n))
            is_degen = ti.abs(denom) < ti.f64(_DLOG_DEGEN_RTOL) * pair_scale
            lam_mid = 0.5 * (lam_m + lam_n)
            denom_safe = denom + ti.select(is_degen, 1.0, 0.0)
            divided_diff = (ti.log(lam_n) - ti.log(lam_m)) / denom_safe
            gc = ti.select(is_degen, 1.0 / lam_mid, divided_diff)

            vm = ti.Vector([eigenvectors[0, m], eigenvectors[1, m], eigenvectors[2, m]])
            vn = ti.Vector([eigenvectors[0, n], eigenvectors[1, n], eigenvectors[2, n]])
            vmn = dyad11(vm, vn)  # (v_m ⊗ v_n)_ij  -> 3x3
            result += gc * dyad22(vmn, vmn)
    return result


@ti.func
def r4_to_voigt6(C: ti.template()) -> ti.types.matrix(6, 6, ti.f64):
    """Project a minor-symmetric ``R4`` to a 6×6 Pattern-2 Voigt matrix (shear columns doubled).

    Twin of ``math_utils.R4_to_voigt6_direct`` (separate to avoid a circular
    import); keep the two in sync.
    """
    M = ti.types.matrix(6, 6, ti.f64)(0.0)
    for a in ti.static(range(6)):
        i, j = ti.static(VOIGT_INDICES[a])
        for b in ti.static(range(6)):
            k, l = ti.static(VOIGT_INDICES[b])
            weight = ti.static(1.0 if k == l else 2.0)
            M[a, b] = C[_idx(i, j, k, l)] * weight
    return M


@ti.func
def r4_to_voigt6_minor_sym(C: ti.template()) -> ti.types.matrix(6, 6, ti.f64):
    """Minor-symmetric projection of an ``R4`` to a 6×6 Pattern-2 Voigt matrix.

    ``M[a, b] = w_b · ¼ (C_ijkl + C_jikl + C_ijlk + C_jilk)`` with the shear columns
    doubled. On a minor-symmetric tensor this equals :func:`r4_to_voigt6`; on one that is
    not (a PK2 tangent pulled back from a non-objective law, e.g. Hencky-Hill with a fixed
    spatial Hill metric) it keeps exactly the part a symmetric ``dS = ℂ : dE`` interface
    can carry, where the one-triangle read of :func:`r4_to_voigt6` injects the skew part
    against a symmetric ``dE`` and depends on the frame. see lesson L500
    """
    M = ti.types.matrix(6, 6, ti.f64)(0.0)
    for a in ti.static(range(6)):
        i, j = ti.static(VOIGT_INDICES[a])
        for b in ti.static(range(6)):
            k, l = ti.static(VOIGT_INDICES[b])
            weight = ti.static(0.25 if k == l else 0.5)
            M[a, b] = weight * (
                C[_idx(i, j, k, l)]
                + C[_idx(j, i, k, l)]
                + C[_idx(i, j, l, k)]
                + C[_idx(j, i, l, k)]
            )
    return M


@ti.func
def voigt6_to_r4(M: ti.template()) -> R4:
    """Inverse of :func:`r4_to_voigt6` on minor-symmetric tensors."""
    C = R4(0.0)
    for a in ti.static(range(6)):
        i, j = ti.static(VOIGT_INDICES[a])
        for b in ti.static(range(6)):
            k, l = ti.static(VOIGT_INDICES[b])
            weight = ti.static(1.0 if k == l else 2.0)
            val = M[a, b] / weight
            # Broadcast over both minor symmetries (ij<->ji, kl<->lk).
            C[_idx(i, j, k, l)] = val
            C[_idx(j, i, k, l)] = val
            C[_idx(i, j, l, k)] = val
            C[_idx(j, i, l, k)] = val
    return C


@ti.func
def pk2_pullback(P, dPdF, F):
    """``(S, ∂S/∂E as 6×6 Voigt)`` from ``(P, ∂P/∂F as R4)``, both in the global frame.

    ``ℂ_MjlQ = Σ_ik F⁻¹_Mi F⁻¹_Qk (𝔸_ijkl − δ_ik S_lj)`` with ``𝔸 = ∂P/∂F`` and ``S = F⁻¹ P``.
    """
    Finv = F.inverse()
    S = Finv @ P  # symmetric

    # G_ijkl = 𝔸_ijkl − δ_ik S_lj
    G = R4(0.0)
    for i, j, k, l in ti.ndrange(3, 3, 3, 3):
        G[_idx(i, j, k, l)] = dPdF[_idx(i, j, k, l)] - float(i == k) * S[l, j]

    # Two-stage contraction with dynamic free indices: unrolling all six blows
    # up Taichi's WholeKernelCSE at compile time.
    T = R4(0.0)
    for M, j, k, l in ti.ndrange(3, 3, 3, 3):
        s = 0.0
        for i in ti.static(range(3)):
            s += Finv[M, i] * G[_idx(i, j, k, l)]
        T[_idx(M, j, k, l)] = s
    Cmat = R4(0.0)
    for M, j, l, Q in ti.ndrange(3, 3, 3, 3):
        s = 0.0
        for k in ti.static(range(3)):
            s += Finv[Q, k] * T[_idx(M, j, k, l)]
        Cmat[_idx(M, j, l, Q)] = s

    # ℂ is not minor-symmetric in (l, Q) for Hill (the spatial Hill metric is not
    # objective; ~3e-3 at plastic steps), so the 6×6 is its symmetric projection,
    # not a one-triangle read; for J2 the projection is a no-op up to rounding.
    # see lesson L500
    Cv = r4_to_voigt6_minor_sym(Cmat)
    return S, Cv


# NW_Engine adapters of spd_log, spd_exp and dlog_spd on ``ti.nw.spectral``.
#
# One ``sym_eig3`` (the engine's default ``closed_form_tight`` method) serves every function
# taken from it, so :func:`spd_log_dlog_nw` decomposes once where the reference decomposes
# twice. Differences from the reference, all at rounding level or inside its own guard:
# - Isotropy guard: the engine resolves a deviator down to 8 eps of the largest entry; the
#   reference treats a scaled deviator norm up to ``_ISO_RTOL`` (1e-12) as isotropic, so in
#   that band the engine is the more accurate one.
# - Near-equal roots in the log derivative: the same relative band (1e-6 in f64) and the same
#   midpoint form ``1 / mid``, but the engine tests ``<=`` where the reference tests ``<`` and
#   forms ``mid`` as ``x_i - gap / 2`` (equal to ``(x_i + x_j) / 2`` up to one rounding).
# - Non-finite input: the engine reports it in ``status`` and returns zeros; the adapters turn
#   that into NaN, so a caller that screens its outputs for finiteness (as the reference's
#   NaN propagation lets it) still sees the failure.
# The adapters compute in f64 whatever the dtype of the argument, like the reference.

SPECTRAL_OPERATIONS = (
    "spectral.sym_eig3",
    "spectral.spd_log",
    "spectral.sym_exp",
    "spectral.dlog_full",
)

# Backends on which the native spectral and tensor helpers of this module are the default.
NATIVE_ARCHS = ("x64", "arm64", "cuda")

# (operation, dtype, backend) triples that take the native path by default: f64 on every
# backend of ``NATIVE_ARCHS``, the pairs the native-against-reference tests cover. The
# adapters compute in f64 and their callers select with f64, so there is no f32 triple.
SPECTRAL_QUALIFIED = frozenset(
    (operation, "f64", arch) for operation in SPECTRAL_OPERATIONS for arch in NATIVE_ARCHS
)

# The decomposition-based spectral helpers exist from this engine capabilities version on.
SPECTRAL_MIN_CAPABILITIES_VERSION = 18

_NAN = float("nan")


def _spectral_engine_ready(min_version: int = SPECTRAL_MIN_CAPABILITIES_VERSION) -> bool:
    nw = _nw_engine.engine()
    return nw is not None and min_version <= nw.CAPABILITIES_VERSION


def _select_spectral_path(
    operations,
    qualified_set,
    dtype,
    helpers: str,
    min_version: int = SPECTRAL_MIN_CAPABILITIES_VERSION,
) -> str:
    """``"native"`` when every operation of ``operations`` takes the native path, else
    ``"reference"``; ``RuntimeError`` when the native path is forced on an engine older than
    ``min_version`` (``SPECTRAL_MIN_CAPABILITIES_VERSION`` unless the caller needs a newer
    engine)."""
    ready = _spectral_engine_ready(min_version)
    qualified = qualified_set if ready else frozenset()
    query = {
        "dtype": str(dtype),
        "arch": _nw_engine.current_arch_name(),
        "differentiated": _nw_engine.compiling_differentiated_kernel(),
    }
    paths = [_nw_engine.select_path(op, qualified, **query) for op in operations]
    native = all(path == _nw_engine.NATIVE for path in paths)
    if native and not ready:
        raise RuntimeError(
            f"native {helpers} were requested but need NW_Engine capabilities version "
            f">= {min_version}"
        )
    return _nw_engine.NATIVE if native else _nw_engine.REFERENCE


def spectral_selected_path(dtype=ti.f64) -> str:
    """``"native"`` when every operation of ``SPECTRAL_OPERATIONS`` takes the native path,
    else ``"reference"``.

    Call it while the kernel is compiled: the choice is fixed per compilation. The adapters
    always compute in f64, so ``dtype`` is f64 unless a caller computes otherwise. An engine
    older than ``SPECTRAL_MIN_CAPABILITIES_VERSION`` takes the reference, and raises
    ``RuntimeError`` when the native path is forced.
    """
    return _select_spectral_path(SPECTRAL_OPERATIONS, SPECTRAL_QUALIFIED, dtype, "spectral helpers")


def use_native_spectral() -> bool:
    """Compile-time switch for callers of the adapters (see :func:`spectral_selected_path`)."""
    return spectral_selected_path(ti.f64) == _nw_engine.NATIVE


@ti.func
def _nan_unless_ok3(status, M):
    """``M``, or all NaN when the decomposition status is not 0."""
    out = M
    if status != 0:
        for i, j in ti.static(ti.ndrange(3, 3)):
            out[i, j] = _NAN
    return out


@ti.func
def _r4_from_t4(M, status) -> R4:
    """Flat ``R4`` from the engine's 9x9 ``T4``, NaN when the decomposition status is not 0.

    The engine stores ``D_ijkl`` at ``M[3i + j, 3k + l]``; ``R4`` stores it at
    ``i*27 + j*9 + k*3 + l = 9 (3i + j) + (3k + l)``, so the conversion is the row-major
    flattening of ``M``: the same tensor, no transposition, no symmetrisation. Both are the
    full operator ``sum_mn g_mn (v_m (x) v_n) (x) (v_m (x) v_n)``, major- but not
    minor-symmetric, as :func:`dlog_spd` returns it.
    """
    out = R4(0.0)
    for p in ti.static(range(9)):
        for q in ti.static(range(9)):
            out[9 * p + q] = M[p, q]
    if status != 0:
        for n in ti.static(range(81)):
            out[n] = _NAN
    return out


@ti.func
def spd_log_nw(A: ti.template()) -> ti.math.mat3:
    """:func:`spd_log` on ``ti.nw.spectral``; same floor (``1e-300``) and layout."""
    r = ti.nw.spectral.sym_eig3(ti.cast(A, ti.f64))
    return _nan_unless_ok3(r.status, ti.nw.spectral.spd_log(r, _EIG_FLOOR))


@ti.func
def spd_exp_nw(A: ti.template()) -> ti.math.mat3:
    """:func:`spd_exp` on ``ti.nw.spectral``; same layout."""
    r = ti.nw.spectral.sym_eig3(ti.cast(A, ti.f64))
    return _nan_unless_ok3(r.status, ti.nw.spectral.sym_exp(r))


@ti.func
def dlog_spd_nw(A: ti.template()) -> R4:
    """:func:`dlog_spd` on ``ti.nw.spectral`` as ``R4``; same floor (``1e-300``)."""
    r = ti.nw.spectral.sym_eig3(ti.cast(A, ti.f64))
    return _r4_from_t4(ti.nw.spectral.dlog_full(r, _EIG_FLOOR), r.status)


@ti.func
def spd_log_dlog_nw(A: ti.template()):
    """``(spd_log(A), dlog_spd(A))`` from one decomposition, in the reference layouts."""
    r = ti.nw.spectral.sym_eig3(ti.cast(A, ti.f64))
    log_a = _nan_unless_ok3(r.status, ti.nw.spectral.spd_log(r, _EIG_FLOOR))
    dlog_a = _r4_from_t4(ti.nw.spectral.dlog_full(r, _EIG_FLOOR), r.status)
    return log_a, dlog_a


# NW_Engine adapters of the Miehe spectral split (``PFF.ElasticSpectralDamage`` and
# ``PFF.SEdecomposition``) on ``ti.nw.spectral``.
#
# The reference forms the positive part, its tangent and the energies from ``sym_eig3``
# above; :func:`positive_part_split_nw` takes all three from one engine decomposition.
# Tangent coefficients: the engine's ``positive_part_tangent_full`` applies the reference's
# rule (``ElasticSpectralDamage._positive_divided_difference``) case by case: a pair is
# treated as equal when ``|gap| <= 1e-8 * max(|a|, |b|)`` (relative, ``<=``, no absolute
# floor; an exactly equal pair, the zero pair included, always), and then takes 1 when its
# midpoint is positive and 0 when it is negative or exactly zero; other pairs take the
# secant ``(max(a, 0) - max(b, 0)) / (a - b)``, the diagonal ``1`` for ``a > 0`` else 0. The
# engine forms the midpoint as ``a - gap / 2``, the reference as ``(a + b) / 2``; inside the
# band both roots have one sign, so the two midpoints have the same sign. Differences from
# the reference therefore come only from the roots:
# - The engine's isotropy guard is 8 eps of the largest entry, the reference's ``_ISO_RTOL``
#   (1e-12); in that band the engine resolves the deviator, the reference returns the mean.
# - A root that is zero up to rounding is computed as ``+-d`` with ``d`` of order eps times
#   the largest entry, with a sign that depends on the solver. Its own coefficient (and
#   those of a cluster of such roots) is then 0 or 1, or a secant in [0, 1], and can differ
#   between the paths; coefficients across a resolved gap agree to rounding. Stress,
#   energies and the positive part are continuous there and agree to rounding.
# - The energies use the trace of the roots, the reference the trace of the matrix and the
#   norm of the positive part: equal up to rounding.
# - Non-finite input: every output is NaN, as in the model adapters above.

SPECTRAL_DAMAGE_OPERATIONS = (
    "spectral.sym_eig3",
    "spectral.sym_eigvals3",
    "spectral.positive_part",
    "spectral.positive_part_tangent_full",
    "spectral.spectral_energies",
)

# (operation, dtype, backend) triples that take the native path by default: f64 on every
# backend of ``NATIVE_ARCHS``, as for ``SPECTRAL_QUALIFIED``.
SPECTRAL_DAMAGE_QUALIFIED = frozenset(
    (operation, "f64", arch) for operation in SPECTRAL_DAMAGE_OPERATIONS for arch in NATIVE_ARCHS
)


def spectral_damage_selected_path(dtype=ti.f64) -> str:
    """``"native"`` when every operation of ``SPECTRAL_DAMAGE_OPERATIONS`` takes the native
    path, else ``"reference"``; the rules of :func:`spectral_selected_path` (the same
    minimum capabilities version), with the qualified set ``SPECTRAL_DAMAGE_QUALIFIED``."""
    return _select_spectral_path(
        SPECTRAL_DAMAGE_OPERATIONS, SPECTRAL_DAMAGE_QUALIFIED, dtype, "spectral damage helpers"
    )


def use_native_spectral_damage() -> bool:
    """Compile-time switch for callers of the spectral damage adapters."""
    return spectral_damage_selected_path(ti.f64) == _nw_engine.NATIVE


def _f64_scalar(x):
    """A Python number unchanged (the engine makes it an exact f64 constant), else an f64 cast."""
    if isinstance(x, (int, float)):
        return float(x)
    return ti.cast(x, ti.f64)


@ti.func
def positive_part_split_nw(A: ti.template(), lam: ti.template(), mu: ti.template()):
    """``(A+, D A+ / D A, psi_plus, psi_minus)`` of symmetric ``A`` from one decomposition.

    ``A+ = sum_k max(a_k, 0) v_k v_k^T`` as a 3x3 f64 matrix; ``D A+ / D A`` the full operator
    ``sum_ab g_ab (v_a (x) v_b) (x) (v_a (x) v_b)`` as ``R4`` (major- but not minor-symmetric,
    as ``ElasticSpectralDamage`` assembles it); ``psi_plus``, ``psi_minus`` the Miehe energies
    ``lam/2 <tr>+-^2 + mu sum_k <a_k>+-^2`` with ``tr`` the sum of the roots. ``lam`` and
    ``mu`` are Python numbers or Taichi scalars. All outputs are NaN for non-finite input.
    """
    r = ti.nw.spectral.sym_eig3(ti.cast(A, ti.f64))
    plus = _nan_unless_ok3(r.status, ti.nw.spectral.positive_part(r))
    derivative = _r4_from_t4(ti.nw.spectral.positive_part_tangent_full(r), r.status)
    psi_plus, psi_minus = ti.nw.spectral.spectral_energies(r, _f64_scalar(lam), _f64_scalar(mu))
    if r.status != 0:
        psi_plus = _NAN
        psi_minus = _NAN
    return plus, derivative, psi_plus, psi_minus


@ti.func
def principal_values_nw(A: ti.template()):
    """Ascending eigenvalues of symmetric ``A`` as an f64 3-vector, the first value of
    :func:`sym_eig3`; NaN for non-finite input."""
    values, status = ti.nw.spectral.sym_eigvals3(ti.cast(A, ti.f64))
    out = values
    if status != 0:
        for k in ti.static(range(3)):
            out[k] = _NAN
    return out
