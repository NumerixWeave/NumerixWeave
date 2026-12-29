"""Device reductions of the deformed-mesh CFL: the smallest element length and the shape change.

``min_dilatational_length_kernel`` is the device form of ``explicit_dynamic.
_characteristic_lengths`` followed by the ``min`` over the live elements: ``V / A_max`` for a
hexahedron (``V`` by 2x2x2 Gauss quadrature of ``det J`` on the corner nodes), ``3 V / A_max``
for a tetrahedron, half that for the quadratic elements. It returns one scalar, so the
total-Lagrangian refresh reads no nodal or element array back to the host. The per-element
arithmetic agrees with the numpy form to rounding (``det`` by cofactors here, by LU in numpy);
the minimum itself is order independent, so the result does not depend on the thread schedule.
The per-element length is ``element_dilatational_length``, which the erosion collapse trigger
(``_erosion_kernels``) reads too.

``shape_change_kernel`` compares the elements with their shape at an earlier displacement.

Imported lazily (after ``ti.init()``); no ``from __future__ import annotations`` here: string
annotations break ``ti.template()`` resolution at kernel extraction.

see lesson L20261108-qrbv
"""

import math

import taichi as ti

# Corner faces (VTK / Abaqus order) and reference corners, as in explicit_dynamic.
_HEX_FACES = ((0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))
_TET_FACES = ((0, 1, 2), (0, 1, 3), (1, 2, 3), (0, 2, 3))
_HEX_XI = (
    (-1.0, -1.0, -1.0),
    (1.0, -1.0, -1.0),
    (1.0, 1.0, -1.0),
    (-1.0, 1.0, -1.0),
    (-1.0, -1.0, 1.0),
    (1.0, -1.0, 1.0),
    (1.0, 1.0, 1.0),
    (-1.0, 1.0, 1.0),
)


def _hex_gauss_dN():
    """``dN[g][a][i]`` of the trilinear hexahedron at the 2x2x2 Gauss points (host constants)."""
    g = 1.0 / math.sqrt(3.0)
    out = []
    for p_corner in _HEX_XI:
        p = [c * g for c in p_corner]
        rows = []
        for xa in _HEX_XI:
            terms = [1.0 + xa[j] * p[j] for j in range(3)]
            row = []
            for i in range(3):
                others = [j for j in range(3) if j != i]
                row.append(xa[i] / 8.0 * terms[others[0]] * terms[others[1]])
            rows.append(row)
        out.append(rows)
    return out


_HEX_DN = _hex_gauss_dN()


@ti.func
def element_is_live(
    eroded: ti.template(), has_eroded: ti.template(), pressure_only: ti.template(), e
):
    """0 for a deleted element: erosion state 2 under ``pressure_only``, else any nonzero one."""
    live = 1
    if ti.static(has_eroded):
        state = ti.cast(eroded[e], ti.i32)
        if ti.static(pressure_only):
            live = 0 if state == 2 else 1
        else:
            live = 1 if state == 0 else 0
    return live


@ti.func
def _corner(pos: ti.template(), u: ti.template(), use_u: ti.template(), node):
    x = pos[node]
    if ti.static(use_u):
        x = x + u[node]
    return x


@ti.func
def element_dilatational_length(
    pos: ti.template(), u: ti.template(), use_u: ti.template(), icon: ti.template(), e
):
    """Dilatational length of element ``e`` at ``pos (+ u)``: the device ``_characteristic_lengths``.

    ``V / A_max`` for a hexahedron, ``3 V / A_max`` for a tetrahedron, half that for the
    quadratic elements (20 / 10 nodes); only the corner nodes are read. Every device CFL length
    (the minimum below, the erosion collapse trigger) goes through this one function. Any other
    node count is refused when the kernel compiles: its first four nodes are no tetrahedron.
    """
    nverts = ti.static(icon.shape[1])
    if ti.static(nverts not in (4, 8, 10, 20)):
        raise ValueError(f"no element length is known for {nverts}-node elements")
    is_hex = ti.static(nverts in (8, 20))
    half = ti.static(0.5 if nverts in (20, 10) else 1.0)
    length = 0.0
    if ti.static(is_hex):
        xc = ti.Matrix.zero(ti.f64, 8, 3)
        for a in ti.static(range(8)):
            x = _corner(pos, u, use_u, icon[e, a])
            for j in ti.static(range(3)):
                xc[a, j] = x[j]
        vol = 0.0
        for g in ti.static(range(8)):
            J = ti.Matrix.zero(ti.f64, 3, 3)
            for i in ti.static(range(3)):
                for j in ti.static(range(3)):
                    s = 0.0
                    for a in ti.static(range(8)):
                        s += _HEX_DN[g][a][i] * xc[a, j]
                    J[i, j] = s
            vol += J.determinant()
        a_max = 0.0
        for f in ti.static(_HEX_FACES):
            d1 = ti.Vector([xc[f[2], k] - xc[f[0], k] for k in ti.static(range(3))])
            d2 = ti.Vector([xc[f[3], k] - xc[f[1], k] for k in ti.static(range(3))])
            a_max = ti.max(a_max, 0.5 * d1.cross(d2).norm())
        length = half * (ti.abs(vol) / a_max)
    else:
        x0 = _corner(pos, u, use_u, icon[e, 0])
        x1 = _corner(pos, u, use_u, icon[e, 1])
        x2 = _corner(pos, u, use_u, icon[e, 2])
        x3 = _corner(pos, u, use_u, icon[e, 3])
        vol = ti.abs((x1 - x0).dot((x2 - x0).cross(x3 - x0))) / 6.0
        xs = ti.Matrix.rows([x0, x1, x2, x3])
        a_max = 0.0
        for f in ti.static(_TET_FACES):
            d1 = ti.Vector([xs[f[1], k] - xs[f[0], k] for k in ti.static(range(3))])
            d2 = ti.Vector([xs[f[2], k] - xs[f[0], k] for k in ti.static(range(3))])
            a_max = ti.max(a_max, 0.5 * d1.cross(d2).norm())
        length = half * (3.0 * vol / a_max)
    return length


@ti.kernel
def min_dilatational_length_kernel(
    pos: ti.template(),
    u: ti.template(),
    icon: ti.template(),
    eroded: ti.template(),
    use_u: ti.template(),
    has_eroded: ti.template(),
    pressure_only: ti.template(),
    flags: ti.template(),
) -> ti.f64:
    """Smallest finite, positive dilatational length over the live elements at ``pos (+ u)``.

    ``icon`` is the (NELM, nverts) i32 connectivity; ``nverts`` in {8, 20} (hexahedron) or
    {4, 10} (tetrahedron), only the corner nodes are read. ``u`` is read only when ``use_u``.
    With ``has_eroded``, ``eroded`` is the (NELM,) i8 erosion latch: an element is skipped when
    deleted (state 2 under ``pressure_only``, any nonzero state otherwise). With no element of
    valid length it returns the reduction identity (the largest f64 on the backends seen, not
    ``inf``); callers treat both as no length. An entry other than 0 in a field of the tuple
    ``flags`` makes the result -1: the caller learns of a failure without a second read.
    """
    flagged = 0
    for field in ti.static(flags):
        for entry in ti.static(range(field.shape[0])):
            flagged |= field[entry]
    h_min = ti.math.inf
    for e in range(icon.shape[0]):
        if element_is_live(eroded, has_eroded, pressure_only, e) != 0:
            length = element_dilatational_length(pos, u, use_u, icon, e)
            if length > 0.0 and not ti.math.isinf(length):
                ti.atomic_min(h_min, length)
    if ti.static(len(flags) > 0):
        if flagged != 0:
            h_min = ti.f64(-1.0)
    return h_min


@ti.func
def _stretch_ratio(F, scale):
    """``max(s1, scale) / s3`` of the singular values ``s1 >= s2 >= s3`` of ``F``; 1 for ``F = 0``."""
    C = F.transpose() @ F
    # Eigenvalues of C = F^T F in closed form: mean + 2 p cos(angle).
    mean = C.trace() / ti.f64(3.0)
    for i in ti.static(range(3)):
        C[i, i] -= mean
    p = ti.sqrt((C @ C).trace() / ti.f64(6.0))
    largest = mean
    smallest = mean
    if p > ti.f64(0.0):
        half_det = (C / p).determinant() / ti.f64(2.0)
        half_det = ti.min(ti.max(half_det, ti.f64(-1.0)), ti.f64(1.0))
        angle = ti.acos(half_det) / ti.f64(3.0)
        largest = mean + ti.f64(2.0) * p * ti.cos(angle)
        smallest = mean + ti.f64(2.0) * p * ti.cos(angle + ti.f64(2.0943951023931953))
    ratio = ti.f64(1.0)
    if largest > ti.f64(0.0):
        # Round-off may give a flattened element an eigenvalue of zero or below.
        smallest = ti.max(smallest, ti.f64(1.0e-24) * largest)
        ratio = ti.max(ti.sqrt(largest), scale) / ti.sqrt(smallest)
    return ratio


@ti.kernel
def shape_change_kernel(
    pos: ti.template(),
    u_ref: ti.template(),
    u: ti.template(),
    icon: ti.template(),
    eroded: ti.template(),
    dN: ti.types.ndarray(dtype=ti.f64, ndim=3),
    has_ref: ti.template(),
    has_eroded: ti.template(),
    pressure_only: ti.template(),
    scale: ti.f64,
) -> ti.f64:
    """Largest change of element shape between ``pos (+ u_ref)`` and ``pos + u``, at least 1.

    With ``s1 >= s2 >= s3`` the singular values of the deformation gradient between the two
    meshes, the value of a point is ``max(s1, scale) / s3``: the ratio of its largest to its
    smallest stretch, or ``scale / s3`` where the element shrank more than ``scale``, the ratio of
    the smallest element lengths of the two meshes. It is 1 for a rigid motion with any uniform
    scaling. ``dN[g, a, j]`` are the reference shape gradients at the points looked at. ``u_ref``
    is read only when ``has_ref``; deleted elements are skipped as in
    ``min_dilatational_length_kernel``, and points where either mesh has no volume at all.
    """
    change = ti.f64(1.0)
    for e in range(icon.shape[0]):
        if element_is_live(eroded, has_eroded, pressure_only, e) != 0:
            for g in range(dN.shape[0]):
                before = ti.Matrix.zero(ti.f64, 3, 3)
                after = ti.Matrix.zero(ti.f64, 3, 3)
                for a in range(icon.shape[1]):
                    node = icon[e, a]
                    grad = ti.Vector([dN[g, a, j] for j in ti.static(range(3))])
                    x = ti.cast(pos[node], ti.f64)
                    after += (x + ti.cast(u[node], ti.f64)).outer_product(grad)
                    if ti.static(has_ref):
                        x += ti.cast(u_ref[node], ti.f64)
                    before += x.outer_product(grad)
                if ti.abs(before.determinant()) > ti.f64(0.0):
                    change_at = _stretch_ratio(after @ before.inverse(), scale)
                    ti.atomic_max(change, change_at)
    return change
