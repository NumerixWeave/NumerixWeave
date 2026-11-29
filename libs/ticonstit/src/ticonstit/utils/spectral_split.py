"""Bounded spectral (Macaulay) split :func:`sym_spectral_split` of a symmetric 3x3 tensor.

``A₊ = Σ max(λ_k, 0) v_k⊗v_k`` and ``A₋ = Σ min(λ_k, 0) v_k⊗v_k``, so ``A₊ + A₋ = A``.
Uses its own 12-sweep cyclic Jacobi solver (unsorted eigenvalues), independent of
``tensor_spectral.sym_eig3``. All arithmetic is pinned to ``ti.f64`` whatever ``default_fp``
is. No ``from __future__ import annotations``: ``_MAT3`` must stay a runtime type.
"""

import taichi as ti

# Real (non-template) argument type, so Taichi type-checks the call boundary.
_MAT3 = ti.types.matrix(3, 3, ti.f64)

# Fixed sweep count, not convergence-gated.
_JACOBI_SWEEPS = 12

# (p, q) is the pivot pair annihilated, r the remaining index.
_PIVOTS = ((0, 1, 2), (0, 2, 1), (1, 2, 0))


@ti.func
def _cyclic_jacobi_eig3(A: _MAT3):
    """Return ``(eigenvalues, eigenvectors)``: unsorted f64 eigenvalues and unit eigenvectors as columns."""
    D = ti.Matrix.zero(ti.f64, 3, 3)
    for i in ti.static(range(3)):
        for j in ti.static(range(3)):
            D[i, j] = ti.cast(A[i, j], ti.f64)

    V = ti.Matrix.identity(ti.f64, 3)

    for _ in ti.static(range(_JACOBI_SWEEPS)):
        for p, q, r in ti.static(_PIVOTS):
            apq = D[p, q]
            if apq != ti.cast(0.0, ti.f64):
                app = D[p, p]
                aqq = D[q, q]
                theta = (aqq - app) / (ti.cast(2.0, ti.f64) * apq)
                sign_theta = ti.cast(1.0, ti.f64)
                if theta < ti.cast(0.0, ti.f64):
                    sign_theta = ti.cast(-1.0, ti.f64)
                t = sign_theta / (ti.abs(theta) + ti.sqrt(theta * theta + ti.cast(1.0, ti.f64)))
                c = ti.cast(1.0, ti.f64) / ti.sqrt(t * t + ti.cast(1.0, ti.f64))
                s = t * c

                arp = D[r, p]
                arq = D[r, q]

                D[p, p] = app - t * apq
                D[q, q] = aqq + t * apq
                D[p, q] = ti.cast(0.0, ti.f64)
                D[q, p] = ti.cast(0.0, ti.f64)
                D[r, p] = c * arp - s * arq
                D[p, r] = D[r, p]
                D[r, q] = s * arp + c * arq
                D[q, r] = D[r, q]

                for k in ti.static(range(3)):
                    vkp = V[k, p]
                    vkq = V[k, q]
                    V[k, p] = c * vkp - s * vkq
                    V[k, q] = s * vkp + c * vkq

    eigenvalues = ti.Vector([D[0, 0], D[1, 1], D[2, 2]], dt=ti.f64)
    return eigenvalues, V


@ti.func
def sym_spectral_split(A: _MAT3):
    """Return ``(A_positive, A_negative)``, the PSD and NSD spectral parts of symmetric ``A``."""
    eigenvalues, eigenvectors = _cyclic_jacobi_eig3(A)

    A_positive = ti.Matrix.zero(ti.f64, 3, 3)
    A_negative = ti.Matrix.zero(ti.f64, 3, 3)

    for k in ti.static(range(3)):
        lam = eigenvalues[k]
        vk = ti.Vector([eigenvectors[0, k], eigenvectors[1, k], eigenvectors[2, k]], dt=ti.f64)
        lam_pos = ti.max(lam, ti.cast(0.0, ti.f64))
        lam_neg = ti.min(lam, ti.cast(0.0, ti.f64))
        for i in ti.static(range(3)):
            for j in ti.static(range(3)):
                A_positive[i, j] += lam_pos * vk[i] * vk[j]
                A_negative[i, j] += lam_neg * vk[i] * vk[j]

    return A_positive, A_negative
