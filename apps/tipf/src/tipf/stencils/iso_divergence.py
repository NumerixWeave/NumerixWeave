"""BC-blind compact ``∇·(A ∇B)`` operators for the KKS species update.

``A[I, alpha][i, k]`` is a per-phase species-by-species coefficient matrix field and
``B[I][alpha, k]`` the per-cell phase-by-species concentration; ``alpha``, ``i`` and ``k``
select the phase and the species row/column. The ``*_scalar`` forms take a scalar coefficient
field ``D[I]`` and a scalar unknown ``u[I]`` with the same face weights, so a matrix-free
operator built on them is the exact linearisation of the species update.
"""

import taichi as ti


@ti.func
def divergence_on_gradient_compact_face_centered(
    A: ti.template(),
    B: ti.template(),
    I,
    neighbor_map: ti.template(),
    dx,
    alpha,
    i,
    k,
):
    """Face-centered 2-D compact ``∇·(A ∇B)`` with arithmetic face averages of ``A``."""
    x = neighbor_map[I].x
    y = neighbor_map[I].y
    return (
        (A[x[2], y[1], alpha][i, k] + A[x[1], y[1], alpha][i, k])
        * (B[x[2], y[1]][alpha, k] - B[x[1], y[1]][alpha, k])
        - (A[x[1], y[1], alpha][i, k] + A[x[0], y[1], alpha][i, k])
        * (B[x[1], y[1]][alpha, k] - B[x[0], y[1]][alpha, k])
        + (A[x[1], y[2], alpha][i, k] + A[x[1], y[1], alpha][i, k])
        * (B[x[1], y[2]][alpha, k] - B[x[1], y[1]][alpha, k])
        - (A[x[1], y[1], alpha][i, k] + A[x[1], y[0], alpha][i, k])
        * (B[x[1], y[1]][alpha, k] - B[x[1], y[0]][alpha, k])
    ) / (2.0 * dx**2)


@ti.func
def iso_divergence_on_gradient_compact_karma(
    A: ti.template(),
    B: ti.template(),
    I,
    neighbor_map: ti.template(),
    dx,
    alpha,
    i,
    k,
):
    """Karma-compact 2-D ``∇·(A ∇B)``: ``(2/3)·axial + (1/3)·diagonal`` flux differences."""
    x = neighbor_map[I].x
    y = neighbor_map[I].y
    a_05x_05y = (
        A[x[1], y[1], alpha][i, k]
        + A[x[2], y[1], alpha][i, k]
        + A[x[1], y[2], alpha][i, k]
        + A[x[2], y[2], alpha][i, k]
    ) / 4
    a_m05x_05y = (
        A[x[1], y[1], alpha][i, k]
        + A[x[0], y[1], alpha][i, k]
        + A[x[1], y[2], alpha][i, k]
        + A[x[0], y[2], alpha][i, k]
    ) / 4
    a_05x_m05y = (
        A[x[1], y[1], alpha][i, k]
        + A[x[2], y[1], alpha][i, k]
        + A[x[1], y[0], alpha][i, k]
        + A[x[2], y[0], alpha][i, k]
    ) / 4
    a_m05x_m05y = (
        A[x[1], y[1], alpha][i, k]
        + A[x[0], y[1], alpha][i, k]
        + A[x[1], y[0], alpha][i, k]
        + A[x[0], y[0], alpha][i, k]
    ) / 4

    F_05x = (
        ((A[x[2], y[1], alpha][i, k] + A[x[1], y[1], alpha][i, k] + a_05x_05y + a_05x_m05y) / 4)
        * (B[x[2], y[1]][alpha, k] - B[x[1], y[1]][alpha, k])
        / dx
    )
    F_05y = (
        ((A[x[1], y[2], alpha][i, k] + A[x[1], y[1], alpha][i, k] + a_05x_05y + a_m05x_05y) / 4)
        * (B[x[1], y[2]][alpha, k] - B[x[1], y[1]][alpha, k])
        / dx
    )
    F_m05x = (
        ((A[x[1], y[1], alpha][i, k] + A[x[0], y[1], alpha][i, k] + a_m05x_05y + a_m05x_m05y) / 4)
        * (B[x[0], y[1]][alpha, k] - B[x[1], y[1]][alpha, k])
        / dx
    )
    F_m05y = (
        ((A[x[1], y[1], alpha][i, k] + A[x[1], y[0], alpha][i, k] + a_05x_m05y + a_m05x_m05y) / 4)
        * (B[x[1], y[0]][alpha, k] - B[x[1], y[1]][alpha, k])
        / dx
    )

    D_10 = (F_05x + F_m05x + F_05y + F_m05y) / dx

    F_05x_05y = (
        (
            (
                A[x[2], y[2], alpha][i, k]
                + A[x[1], y[1], alpha][i, k]
                + A[x[1], y[2], alpha][i, k]
                + A[x[2], y[1], alpha][i, k]
            )
            / 4
        )
        * (B[x[2], y[2]][alpha, k] - B[x[1], y[1]][alpha, k])
        / (ti.sqrt(2) * dx)
    )
    F_m05x_05y = (
        (
            (
                A[x[0], y[2], alpha][i, k]
                + A[x[1], y[1], alpha][i, k]
                + A[x[1], y[2], alpha][i, k]
                + A[x[0], y[1], alpha][i, k]
            )
            / 4
        )
        * (B[x[0], y[2]][alpha, k] - B[x[1], y[1]][alpha, k])
        / (ti.sqrt(2) * dx)
    )
    F_05x_m05y = (
        (
            (
                A[x[2], y[0], alpha][i, k]
                + A[x[1], y[1], alpha][i, k]
                + A[x[2], y[1], alpha][i, k]
                + A[x[1], y[0], alpha][i, k]
            )
            / 4
        )
        * (B[x[2], y[0]][alpha, k] - B[x[1], y[1]][alpha, k])
        / (ti.sqrt(2) * dx)
    )
    F_m05x_m05y = (
        (
            (
                A[x[0], y[0], alpha][i, k]
                + A[x[1], y[1], alpha][i, k]
                + A[x[1], y[0], alpha][i, k]
                + A[x[0], y[1], alpha][i, k]
            )
            / 4
        )
        * (B[x[0], y[0]][alpha, k] - B[x[1], y[1]][alpha, k])
        / (ti.sqrt(2) * dx)
    )

    D_11 = (F_05x_05y + F_m05x_05y + F_05x_m05y + F_m05x_m05y) / (ti.sqrt(2) * dx)

    return (2 / 3) * D_10 + (1 / 3) * D_11


@ti.func
def iso_divergence_on_gradient_19pt_3d(
    A: ti.template(),
    B: ti.template(),
    I,
    neighbor_map: ti.template(),
    dx,
    alpha,
    i,
    k,
):
    r"""Conservative 3-D 19-point variable-coefficient ``∇·(A ∇B)``.

    .. math::

        L_A(B)_I = \frac{1}{h^2} \sum_{\delta} w_\delta \tfrac12 (A_I + A_{I+\delta}) (B_{I+\delta} - B_I)

    with ``w = 1/3`` on the 6 axial and ``w = 1/6`` on the 12 face-diagonal links; for
    constant ``A`` it equals :func:`~tipf.stencils.laplacian.iso_laplacian_19pt_3d` and on a
    z-invariant field the 2-D Karma weights. Each link adds equal and opposite amounts to
    its two nodes, so the periodic global sum vanishes for any ``A`` and ``B``.
    """
    x = neighbor_map[I].x
    y = neighbor_map[I].y
    z = neighbor_map[I].z

    a_c = A[x[1], y[1], z[1], alpha][i, k]
    b_c = B[x[1], y[1], z[1]][alpha, k]

    # Axial links, weight 1/3.
    axial = (
        (a_c + A[x[2], y[1], z[1], alpha][i, k]) * (B[x[2], y[1], z[1]][alpha, k] - b_c)
        + (a_c + A[x[0], y[1], z[1], alpha][i, k]) * (B[x[0], y[1], z[1]][alpha, k] - b_c)
        + (a_c + A[x[1], y[2], z[1], alpha][i, k]) * (B[x[1], y[2], z[1]][alpha, k] - b_c)
        + (a_c + A[x[1], y[0], z[1], alpha][i, k]) * (B[x[1], y[0], z[1]][alpha, k] - b_c)
        + (a_c + A[x[1], y[1], z[2], alpha][i, k]) * (B[x[1], y[1], z[2]][alpha, k] - b_c)
        + (a_c + A[x[1], y[1], z[0], alpha][i, k]) * (B[x[1], y[1], z[0]][alpha, k] - b_c)
    )

    # Face-diagonal links (xy, xz, yz), weight 1/6.
    diag = (
        (a_c + A[x[2], y[2], z[1], alpha][i, k]) * (B[x[2], y[2], z[1]][alpha, k] - b_c)
        + (a_c + A[x[2], y[0], z[1], alpha][i, k]) * (B[x[2], y[0], z[1]][alpha, k] - b_c)
        + (a_c + A[x[0], y[2], z[1], alpha][i, k]) * (B[x[0], y[2], z[1]][alpha, k] - b_c)
        + (a_c + A[x[0], y[0], z[1], alpha][i, k]) * (B[x[0], y[0], z[1]][alpha, k] - b_c)
        + (a_c + A[x[2], y[1], z[2], alpha][i, k]) * (B[x[2], y[1], z[2]][alpha, k] - b_c)
        + (a_c + A[x[2], y[1], z[0], alpha][i, k]) * (B[x[2], y[1], z[0]][alpha, k] - b_c)
        + (a_c + A[x[0], y[1], z[2], alpha][i, k]) * (B[x[0], y[1], z[2]][alpha, k] - b_c)
        + (a_c + A[x[0], y[1], z[0], alpha][i, k]) * (B[x[0], y[1], z[0]][alpha, k] - b_c)
        + (a_c + A[x[1], y[2], z[2], alpha][i, k]) * (B[x[1], y[2], z[2]][alpha, k] - b_c)
        + (a_c + A[x[1], y[2], z[0], alpha][i, k]) * (B[x[1], y[2], z[0]][alpha, k] - b_c)
        + (a_c + A[x[1], y[0], z[2], alpha][i, k]) * (B[x[1], y[0], z[2]][alpha, k] - b_c)
        + (a_c + A[x[1], y[0], z[0], alpha][i, k]) * (B[x[1], y[0], z[0]][alpha, k] - b_c)
    )

    # The 1/2 of the midpoint average folds into the 1/6 and 1/12 prefactors.
    return (axial / 6.0 + diag / 12.0) / (dx**2)


@ti.func
def iso_divergence_on_gradient_scalar_compact_karma(
    D: ti.template(), u: ti.template(), I, neighbor_map: ti.template(), dx
):
    """Scalar-field form of :func:`iso_divergence_on_gradient_compact_karma`: ``∇·(D ∇u)``."""
    x = neighbor_map[I].x
    y = neighbor_map[I].y
    a_05x_05y = (D[x[1], y[1]] + D[x[2], y[1]] + D[x[1], y[2]] + D[x[2], y[2]]) / 4
    a_m05x_05y = (D[x[1], y[1]] + D[x[0], y[1]] + D[x[1], y[2]] + D[x[0], y[2]]) / 4
    a_05x_m05y = (D[x[1], y[1]] + D[x[2], y[1]] + D[x[1], y[0]] + D[x[2], y[0]]) / 4
    a_m05x_m05y = (D[x[1], y[1]] + D[x[0], y[1]] + D[x[1], y[0]] + D[x[0], y[0]]) / 4

    F_05x = (
        ((D[x[2], y[1]] + D[x[1], y[1]] + a_05x_05y + a_05x_m05y) / 4)
        * (u[x[2], y[1]] - u[x[1], y[1]])
        / dx
    )
    F_05y = (
        ((D[x[1], y[2]] + D[x[1], y[1]] + a_05x_05y + a_m05x_05y) / 4)
        * (u[x[1], y[2]] - u[x[1], y[1]])
        / dx
    )
    F_m05x = (
        ((D[x[1], y[1]] + D[x[0], y[1]] + a_m05x_05y + a_m05x_m05y) / 4)
        * (u[x[0], y[1]] - u[x[1], y[1]])
        / dx
    )
    F_m05y = (
        ((D[x[1], y[1]] + D[x[1], y[0]] + a_05x_m05y + a_m05x_m05y) / 4)
        * (u[x[1], y[0]] - u[x[1], y[1]])
        / dx
    )
    D_10 = (F_05x + F_m05x + F_05y + F_m05y) / dx

    F_05x_05y = (
        ((D[x[2], y[2]] + D[x[1], y[1]] + D[x[1], y[2]] + D[x[2], y[1]]) / 4)
        * (u[x[2], y[2]] - u[x[1], y[1]])
        / (ti.sqrt(2) * dx)
    )
    F_m05x_05y = (
        ((D[x[0], y[2]] + D[x[1], y[1]] + D[x[1], y[2]] + D[x[0], y[1]]) / 4)
        * (u[x[0], y[2]] - u[x[1], y[1]])
        / (ti.sqrt(2) * dx)
    )
    F_05x_m05y = (
        ((D[x[2], y[0]] + D[x[1], y[1]] + D[x[2], y[1]] + D[x[1], y[0]]) / 4)
        * (u[x[2], y[0]] - u[x[1], y[1]])
        / (ti.sqrt(2) * dx)
    )
    F_m05x_m05y = (
        ((D[x[0], y[0]] + D[x[1], y[1]] + D[x[1], y[0]] + D[x[0], y[1]]) / 4)
        * (u[x[0], y[0]] - u[x[1], y[1]])
        / (ti.sqrt(2) * dx)
    )
    D_11 = (F_05x_05y + F_m05x_05y + F_05x_m05y + F_m05x_m05y) / (ti.sqrt(2) * dx)

    return (2 / 3) * D_10 + (1 / 3) * D_11


@ti.func
def iso_divergence_on_gradient_scalar_19pt_3d(
    D: ti.template(), u: ti.template(), I, neighbor_map: ti.template(), dx
):
    """Scalar-field form of :func:`iso_divergence_on_gradient_19pt_3d`: ``∇·(D ∇u)``."""
    x = neighbor_map[I].x
    y = neighbor_map[I].y
    z = neighbor_map[I].z

    a_c = D[x[1], y[1], z[1]]
    b_c = u[x[1], y[1], z[1]]

    axial = (
        (a_c + D[x[2], y[1], z[1]]) * (u[x[2], y[1], z[1]] - b_c)
        + (a_c + D[x[0], y[1], z[1]]) * (u[x[0], y[1], z[1]] - b_c)
        + (a_c + D[x[1], y[2], z[1]]) * (u[x[1], y[2], z[1]] - b_c)
        + (a_c + D[x[1], y[0], z[1]]) * (u[x[1], y[0], z[1]] - b_c)
        + (a_c + D[x[1], y[1], z[2]]) * (u[x[1], y[1], z[2]] - b_c)
        + (a_c + D[x[1], y[1], z[0]]) * (u[x[1], y[1], z[0]] - b_c)
    )
    diag = (
        (a_c + D[x[2], y[2], z[1]]) * (u[x[2], y[2], z[1]] - b_c)
        + (a_c + D[x[2], y[0], z[1]]) * (u[x[2], y[0], z[1]] - b_c)
        + (a_c + D[x[0], y[2], z[1]]) * (u[x[0], y[2], z[1]] - b_c)
        + (a_c + D[x[0], y[0], z[1]]) * (u[x[0], y[0], z[1]] - b_c)
        + (a_c + D[x[2], y[1], z[2]]) * (u[x[2], y[1], z[2]] - b_c)
        + (a_c + D[x[2], y[1], z[0]]) * (u[x[2], y[1], z[0]] - b_c)
        + (a_c + D[x[0], y[1], z[2]]) * (u[x[0], y[1], z[2]] - b_c)
        + (a_c + D[x[0], y[1], z[0]]) * (u[x[0], y[1], z[0]] - b_c)
        + (a_c + D[x[1], y[2], z[2]]) * (u[x[1], y[2], z[2]] - b_c)
        + (a_c + D[x[1], y[2], z[0]]) * (u[x[1], y[2], z[0]] - b_c)
        + (a_c + D[x[1], y[0], z[2]]) * (u[x[1], y[0], z[2]] - b_c)
        + (a_c + D[x[1], y[0], z[0]]) * (u[x[1], y[0], z[0]] - b_c)
    )
    return (axial / 6.0 + diag / 12.0) / (dx**2)
