"""Device kernels of the frequency bounds (``_stable_courant``).

One Lanczos product with ``M^-1/2 K M^-1/2`` is ``linear_force_kernel``, then
``residual_kernel``, ``orthogonalise_kernel`` and ``advance_kernel``. ``K`` is the small-strain
stiffness of isotropic materials at the element's own Gauss rule, applied without storing any
element matrix. ``element_eigenvalue_kernel`` bounds the frequencies of the elements one by one,
each free and with its own lumped mass.

With ``use_u`` the gradients are those of the deformed mesh ``position + u``. The masses and the
Gauss weights stay those of ``position``: a modulus per reference volume keeps the P-wave speed of
the deformed mesh at its start value, as the deformed-mesh CFL limit assumes, so a uniform scaling
of the mesh changes the frequencies only through the element length.

``cards[m]`` holds ``(lame, mu, rho)`` of material card ``m`` and ``card_of[e]`` the card of
element ``e``, a row of ``icon``.

Imported lazily (after ``ti.init()``); no ``from __future__ import annotations`` here: string
annotations break ``ti.template()`` resolution at kernel extraction.
"""

import taichi as ti

from tifem.Sim_managers.strategies._cfl_kernels import element_is_live

# Traces of A^2, A^4, ... A^64 taken by ``element_eigenvalue_kernel``.
_TRACE_LEVELS = 6


@ti.kernel
def linear_force_kernel(
    position: ti.template(),
    icon: ti.template(),
    dN: ti.template(),
    gauss: ti.template(),
    mass: ti.template(),
    q: ti.template(),
    force: ti.template(),
    card_of: ti.template(),
    cards: ti.types.ndarray(dtype=ti.f64, ndim=2),
    u: ti.template(),
    use_u: ti.template(),
):
    """``force += K v`` with ``v = q / sqrt(mass)``; ``u`` is read only when ``use_u``.

    ``dN[g, a, j]`` are the reference shape gradients and ``gauss[g][3]`` the weights. The node
    loops are not unrolled, so the kernel compiles equally fast for 4 and 20 nodes.
    """
    for e in range(icon.shape[0]):
        lame = cards[card_of[e], 0]
        mu = cards[card_of[e], 1]
        for g in range(dN.shape[0]):
            J = ti.Matrix.zero(ti.f64, 3, 3)
            D = ti.Matrix.zero(ti.f64, 3, 3)
            L = ti.Matrix.zero(ti.f64, 3, 3)
            for a in range(icon.shape[1]):
                node = icon[e, a]
                grad = ti.Vector([ti.cast(dN[g, a, j], ti.f64) for j in ti.static(range(3))])
                J += ti.cast(position[node], ti.f64).outer_product(grad)
                if ti.static(use_u):
                    D += ti.cast(u[node], ti.f64).outer_product(grad)
                L += q[node].outer_product(grad) / ti.sqrt(ti.cast(mass[node], ti.f64))
            volume = ti.abs(J.determinant()) * ti.cast(gauss[g][3], ti.f64)
            if ti.static(use_u):
                J += D
            Jinv = J.inverse()
            H = L @ Jinv
            trace = lame * H.trace()
            s = mu * (H + H.transpose())
            for i in ti.static(range(3)):
                s[i, i] += trace
            P = volume * (s @ Jinv.transpose())
            for a in range(icon.shape[1]):
                grad = ti.Vector([ti.cast(dN[g, a, j], ti.f64) for j in ti.static(range(3))])
                force[icon[e, a]] += P @ grad


@ti.kernel
def element_eigenvalue_kernel(
    position: ti.template(),
    icon: ti.template(),
    dN: ti.template(),
    gauss: ti.template(),
    element: ti.template(),
    mass_gauss: ti.template(),
    card_of: ti.template(),
    cards: ti.types.ndarray(dtype=ti.f64, ndim=2),
    start: ti.i32,
    end: ti.i32,
    floor: ti.f64,
    u: ti.template(),
    use_u: ti.template(),
    eroded: ti.template(),
    has_eroded: ti.template(),
    pressure_only: ti.template(),
) -> ti.f64:
    """Largest upper bound of ``lambda_max(M_e^-1/2 K_e M_e^-1/2)`` over ``start <= e < end``.

    ``K_e`` is the stiffness of the free element at the rule ``gauss`` and ``M_e`` its lumped
    mass as the integrators assemble it: ``int rho N_a^2`` at the rule ``mass_gauss``, scaled to
    the mass of the element. With ``A`` the scaled matrix (positive semidefinite, rank ``r``)
    and ``p = 2^_TRACE_LEVELS``, ``lambda_max <= tr(A^p)^(1/p) <= r^(1/p) lambda_max``. The
    traces fall towards ``lambda_max`` as ``p`` doubles, so an element stops once its bound is
    not above ``floor``, a bound already found elsewhere; the maximum of ``floor`` and the
    result does not depend on the order of the elements. Deleted elements (``element_is_live``)
    are skipped.

    One local array holds the matrix and its square: entry ``(i, j)``, ``i >= j``, of the matrix
    at ``W[i + 1, j]``, and of the square, ``i <= j``, at ``W[i, j]``.
    """
    nodes = ti.static(icon.shape[1])
    n = ti.static(3 * icon.shape[1])
    rows = ti.static(3 * icon.shape[1] + 1)
    largest = ti.f64(0.0)
    for e in range(start, end):
        if element_is_live(eroded, has_eroded, pressure_only, e) == 0:
            continue
        card = card_of[e]
        lame = cards[card, 0]
        mu = cards[card, 1]
        rho = cards[card, 2]

        lump = ti.Vector.zero(ti.f64, nodes)
        volume = ti.f64(0.0)
        for g in range(mass_gauss.shape[0]):
            point = mass_gauss[g]
            N = element.SF(point[0], point[1], point[2])
            dN_mass = element.get_dN(point[0], point[1], point[2])
            J = ti.Matrix.zero(ti.f64, 3, 3)
            for a in range(nodes):
                grad = ti.Vector([ti.cast(dN_mass[a, j], ti.f64) for j in ti.static(range(3))])
                J += ti.cast(position[icon[e, a]], ti.f64).outer_product(grad)
            weight = ti.abs(J.determinant()) * ti.cast(point[3], ti.f64)
            volume += weight
            for a in range(nodes):
                lump[a] += weight * ti.cast(N[a], ti.f64) * ti.cast(N[a], ti.f64)
        lump_sum = ti.f64(0.0)
        for a in range(nodes):
            lump_sum += lump[a]

        W = ti.Matrix.zero(ti.f64, rows, n)
        for g in range(dN.shape[0]):
            J = ti.Matrix.zero(ti.f64, 3, 3)
            D = ti.Matrix.zero(ti.f64, 3, 3)
            for a in range(nodes):
                grad = ti.Vector([ti.cast(dN[g, a, j], ti.f64) for j in ti.static(range(3))])
                J += ti.cast(position[icon[e, a]], ti.f64).outer_product(grad)
                if ti.static(use_u):
                    D += ti.cast(u[icon[e, a]], ti.f64).outer_product(grad)
            weight = ti.abs(J.determinant()) * ti.cast(gauss[g][3], ti.f64)
            if ti.static(use_u):
                J += D
            to_x = J.inverse().transpose()
            G = ti.Matrix.zero(ti.f64, nodes, 3)
            for a in range(nodes):
                grad = ti.Vector([ti.cast(dN[g, a, j], ti.f64) for j in ti.static(range(3))])
                nodal_mass = rho * volume * lump[a] / lump_sum
                scaled = (to_x @ grad) * ti.sqrt(weight / nodal_mass)
                for j in ti.static(range(3)):
                    G[a, j] = scaled[j]
            for a in range(nodes):
                for b in range(a + 1):
                    product = ti.f64(0.0)
                    for j in ti.static(range(3)):
                        product += G[a, j] * G[b, j]
                    for i in range(3):
                        for j in range(3):
                            row = 3 * a + i
                            col = 3 * b + j
                            if col <= row:
                                value = lame * G[a, i] * G[b, j] + mu * G[a, j] * G[b, i]
                                if i == j:
                                    value += mu * product
                                W[row + 1, col] += value

        # The matrix is kept at trace 1; ``log_trace`` is the logarithm of tr(A^power).
        trace = ti.f64(0.0)
        for i in range(n):
            trace += W[i + 1, i]
        for i in range(n):
            for j in range(i + 1):
                W[i + 1, j] = W[i + 1, j] / trace
        bound = trace
        log_trace = ti.log(trace)
        power = ti.f64(1.0)
        for level in range(_TRACE_LEVELS):
            if bound <= floor:
                break
            squared = ti.f64(0.0)
            for i in range(n):
                squared += W[i + 1, i] * W[i + 1, i]
                for j in range(i):
                    squared += ti.f64(2.0) * W[i + 1, j] * W[i + 1, j]
            log_trace = ti.f64(2.0) * log_trace + ti.log(squared)
            power = ti.f64(2.0) * power
            bound = ti.exp(log_trace / power)
            if level + 1 < _TRACE_LEVELS:
                for i in range(n):
                    for j in range(i, n):
                        entry = ti.f64(0.0)
                        for k in range(n):
                            left = W[ti.max(i, k) + 1, ti.min(i, k)]
                            right = W[ti.max(j, k) + 1, ti.min(j, k)]
                            entry += left * right
                        W[i, j] = entry / squared
                for i in range(n):
                    for j in range(i, n):
                        W[j + 1, i] = W[i, j]
        ti.atomic_max(largest, bound)
    return largest


@ti.kernel
def residual_kernel(
    q: ti.template(),
    p: ti.template(),
    force: ti.template(),
    mass: ti.template(),
    owned: ti.template(),
    beta: ti.f64,
) -> ti.f64:
    """``p <- force / sqrt(mass) - beta p``; returns ``q . p`` over the owned nodes."""
    alpha = ti.f64(0.0)
    for i in q:
        r = ti.cast(force[i], ti.f64) / ti.sqrt(ti.cast(mass[i], ti.f64)) - beta * p[i]
        p[i] = r
        if owned[i] != 0:
            alpha += q[i].dot(r)
    return alpha


@ti.kernel
def orthogonalise_kernel(
    q: ti.template(), p: ti.template(), owned: ti.template(), alpha: ti.f64
) -> ti.f64:
    """``p <- p - alpha q``; returns ``p . p`` over the owned nodes."""
    norm_sq = ti.f64(0.0)
    for i in q:
        r = p[i] - alpha * q[i]
        p[i] = r
        if owned[i] != 0:
            norm_sq += r.dot(r)
    return norm_sq


@ti.kernel
def advance_kernel(q: ti.template(), p: ti.template(), beta: ti.f64):
    """``(q, p) <- (p / beta, q)``: the next basis vector and the one before it."""
    for i in q:
        r = p[i] / beta
        p[i] = q[i]
        q[i] = r
