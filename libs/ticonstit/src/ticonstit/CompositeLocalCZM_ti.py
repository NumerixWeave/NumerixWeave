"""Device (Taichi) twin of :mod:`ticonstit.CompositeLocalCZM`: ``LocalCZMDeviceSolver``.

Same six equations, unknowns ``q_l = [anti_free(3), s_basis(3)]`` and unsymmetrised
``C_alg_p2 = sigma_bar_eps - sigma_bar_ql g_ql^-1 g_eps`` as the host oracle, which
pins it per voxel. f64 only; 6x6 solves are unrolled partial-pivot elimination, so
results match to round-off, not bitwise. Failures go to per-voxel ``status``. Records
are dense SoA with the voxel index outermost; input strain is symmetrised on entry.
"""

# No ``from __future__ import annotations``: ``ti.template()`` args below.

from dataclasses import dataclass

import numpy as np
import taichi as ti

from ticonstit.CohesiveChen2021 import Chen2021HostParams
from ticonstit.CompositeLocalCZM import _LS_C, _LS_MAX, _NEWTON_MAX_ITER, CONSTITUENT_SPLITS
from ticonstit.PFF.ModalAmorDamage import ModalAmorModes
from ticonstit.utils.elastic_tensor import modal_amor_basis_from_c4

_F = ti.f64
vec3 = ti.types.vector(3, _F)
vec6 = ti.types.vector(6, _F)
mat3 = ti.types.matrix(3, 3, _F)
mat6 = ti.types.matrix(6, 6, _F)
mat6x1 = ti.types.matrix(6, 1, _F)

#: Voigt slot -> (i, j); shear slots set BOTH off-diagonals (Pattern-2 columns).
_VOIGT_PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
#: ``ti.abs(x) < _FINITE_BIG`` is the finite check that survives ``fast_math``.
_FINITE_BIG = 1.0e300

STATUS_CONVERGED = 0
STATUS_NOT_CONVERGED = 1
STATUS_SINGULAR_JACOBIAN = 2
STATUS_SINGULAR_TANGENT = 3
STATUS_NONFINITE = 4

#: ``STATS_*`` slots: counters accumulate until zeroed; ``MAX_*``/``LAST_*`` cover the last solve.
STATS_SOLVES = 0
STATS_VOXELS = 1
STATS_MAX_TRACTION = 2
STATS_MAX_KINEMATICS = 3
STATS_NONCONVERGED_SOLVES = 4
STATS_NONCONVERGED_VOXELS = 5
STATS_ABNORMAL_VOXELS = 6
STATS_LAST_NONCONVERGED = 7
STATS_LAST_ABNORMAL = 8
STATS_SIZE = 9


@ti.dataclass
class _Geometry:
    """Per-voxel frame, anti-plane tensors and fractions (oracle ``_BatchContext``)."""

    n: vec3
    t1: vec3
    t2: vec3
    n_n: mat3
    s1: mat3
    s2: mat3
    f_y: _F
    f_m: _F
    a_gamma: _F
    z_n: _F
    g_y: _F
    g_m: _F
    f_free: _F
    f_oth: _F
    f_over: _F
    a_over: _F
    free_is_yarn: ti.i32


@ti.dataclass
class _LocalState:
    """Everything ``_residual_fields_batch`` returns for one voxel."""

    g: vec6
    sig_bar: mat3
    sig_y: mat3
    sig_m: mat3
    eps_y: mat3
    eps_m: mat3
    s_vec: vec3
    s_basis: vec3
    t_law: vec3
    t_basis: vec3
    dt_ds: mat3
    z: _F
    zhat: _F
    opening_q: _F
    kin_max: _F
    #: Split energies at the recovered constituent strains.
    psi_yp: _F
    psi_ym: _F
    psi_mp: _F
    psi_mm: _F
    #: Closed-set bitmasks: bit ``a`` set iff traceful mode ``a`` is closed (0 for the scalar law).
    closed_y: ti.i32
    closed_m: ti.i32


@ti.func
def _gauss_solve6(A, B):
    """``X = A^-1 B`` for 6x6 ``A``, 6xN ``B`` (N static), partial pivot as LAPACK ``dgetf2``.

    ``sing = 1`` when a pivot is exactly zero (where the host solve would raise).
    """
    sing = 0
    for k in ti.static(range(6)):
        p = k
        amax = ti.abs(A[k, k])
        for r in ti.static(range(k + 1, 6)):
            if ti.abs(A[r, k]) > amax:
                amax = ti.abs(A[r, k])
                p = r
        for r in ti.static(range(k + 1, 6)):
            if p == r:
                for c in ti.static(range(k, 6)):
                    tmp = A[k, c]
                    A[k, c] = A[r, c]
                    A[r, c] = tmp
                for c in ti.static(range(B.m)):
                    tmp = B[k, c]
                    B[k, c] = B[r, c]
                    B[r, c] = tmp
        if A[k, k] == 0.0:
            sing = 1
        else:
            for r in ti.static(range(k + 1, 6)):
                m = A[r, k] / A[k, k]
                for c in ti.static(range(k + 1, 6)):
                    A[r, c] -= m * A[k, c]
                for c in ti.static(range(B.m)):
                    B[r, c] -= m * B[k, c]
    for c in ti.static(range(B.m)):
        for i in ti.static(range(5, -1, -1)):
            for j in ti.static(range(i + 1, 6)):
                B[i, c] -= A[i, j] * B[j, c]
            B[i, c] = B[i, c] / A[i, i]
    return B, sing


@ti.func
def _contract_c4(C: ti.template(), e):
    """``sigma_ij = C_ijkl e_kl`` over all nine ``(k, l)`` (oracle ``einsum``)."""
    sig = mat3(0.0)
    for i, j in ti.static(ti.ndrange(3, 3)):
        acc = 0.0
        for k, l in ti.static(ti.ndrange(3, 3)):
            acc += C[i, j, k, l] * e[k, l]
        sig[i, j] = acc
    return sig


@ti.func
def _voigt6(a):
    return vec6([a[0, 0], a[1, 1], a[2, 2], a[0, 1], a[0, 2], a[1, 2]])


@ti.func
def _bilinear(a, M, b):
    """``a . M . b`` for symmetric ``M`` (oracle ``a @ M @ b`` association)."""
    return (M @ a).dot(b)


@ti.func
def _load_mat6(field: ti.template(), k):
    out = mat6(0.0)
    for a in ti.static(range(6)):  # nested 6x6, not ndrange(6, 6): keeps the unroll < 32
        for b in ti.static(range(6)):
            out[a, b] = field[k, a, b]
    return out


@ti.func
def _store_mat6(field: ti.template(), k, value):
    for a in ti.static(range(6)):
        for b in ti.static(range(6)):
            field[k, a, b] = value[a, b]


@ti.data_oriented
class ScalarConstituentLaw:
    """``sigma = g (C : eps)`` with the whole energy degraded: ``psi+`` is all of it, ``psi- = 0``."""

    kind = "scalar"
    state_dependent = False

    def __init__(self, C4):
        c = np.ascontiguousarray(C4, dtype=np.float64)
        if c.shape != (3, 3, 3, 3):
            raise ValueError("constituent stiffness must be a (3, 3, 3, 3) tensor")
        self.C_host = c
        self.C = ti.field(_F, shape=(3, 3, 3, 3))
        self.C.from_numpy(c)

    @ti.func
    def response(self, eps, g):
        """``(sigma, psi_plus, psi_minus, closed_mask)`` at ``eps``."""
        ce = _contract_c4(self.C, eps)
        psi = 0.0
        for i, j in ti.static(ti.ndrange(3, 3)):
            psi += eps[i, j] * ce[i, j]
        return g * ce, 0.5 * psi, 0.0, 0

    @ti.func
    def linearize(self, eps, g):
        """The linearisation handle at ``eps``: just ``g`` for this law."""
        return g

    @ti.func
    def apply(self, lin, deps):
        """``lin (C : deps)``."""
        return lin * _contract_c4(self.C, deps)


@ti.data_oriented
class ModalAmorConstituentLaw:
    """Modal-Amor split at this constituent's own strain (``INV-IMP-4``: algebra from ``ModalAmorModes``).

    The basis is built once per material on the host. The tangent jumps on every
    traceful modal surface ``c_a = 0``, so Newton rebuilds the columns per iteration.
    """

    kind = "modal_amor"
    state_dependent = True

    def __init__(self, C4, *, modes: ModalAmorModes | None = None):
        c = np.ascontiguousarray(C4, dtype=np.float64)
        if c.shape != (3, 3, 3, 3):
            raise ValueError("constituent stiffness must be a (3, 3, 3, 3) tensor")
        self.C_host = c
        if modes is None:
            modes = ModalAmorModes(modal_amor_basis_from_c4(c), ti_type=_F)
        elif not isinstance(modes, ModalAmorModes):
            raise TypeError("modes must be a ModalAmorModes image of this constituent's basis")
        self.modes = modes
        self.basis = modes.basis

    @ti.func
    def _flags(self, eps_mandel):
        return self.modes.closed_flags(self.modes.modal_coefficients(eps_mandel))

    @ti.func
    def response(self, eps, g):
        """``(sigma, psi_plus, psi_minus, closed_mask)`` at ``eps`` and degradation ``g``."""
        eps_mandel = self.modes.mandel_from_tensor(eps)
        coefficients = self.modes.modal_coefficients(eps_mandel)
        flags = self.modes.closed_flags(coefficients)
        psi_plus = 0.0
        psi_minus = 0.0
        mask = 0
        for a in ti.static(range(6)):
            term = 0.5 * coefficients[a] * coefficients[a]
            if flags[a] > 0.0:
                psi_minus += term
                mask |= 1 << a
            else:
                psi_plus += term
        sigma = self.modes.tensor_from_mandel(
            self.modes.stress_mandel(eps_mandel, coefficients, flags, g)
        )
        return sigma, psi_plus, psi_minus, mask

    @ti.func
    def linearize(self, eps, g):
        """Mandel 6x6 consistent tangent at the closed set selected by ``eps``."""
        return self.modes.tangent_mandel(self._flags(self.modes.mandel_from_tensor(eps)), g)

    @ti.func
    def apply(self, lin, deps):
        return self.modes.tensor_from_mandel(lin @ self.modes.mandel_from_tensor(deps))


def constituent_law(C4, split: str = "scalar"):
    """Build one constituent's device law from its stiffness and a declared kind."""
    if split == "scalar":
        return ScalarConstituentLaw(C4)
    if split == "modal_amor":
        return ModalAmorConstituentLaw(C4)
    raise ValueError(f"unknown constituent split {split!r}; expected one of {CONSTITUENT_SPLITS}")


@ti.func
def _geometry_ti(n_raw, f_y, f_m, a_gamma, z_n, g_y, g_m) -> _Geometry:
    """``interface_frame`` + ``_anti_tensors`` + the ``_BatchContext`` fractions."""
    n = n_raw / n_raw.norm()
    helper = vec3([1.0, 0.0, 0.0])
    if ti.abs(n[0]) > 0.9:
        helper = vec3([0.0, 1.0, 0.0])
    t1 = helper.cross(n)
    t1 = t1 / t1.norm()
    t2 = n.cross(t1)
    n_n = n.outer_product(n)
    s1 = n.outer_product(t1) + t1.outer_product(n)
    s2 = n.outer_product(t2) + t2.outer_product(n)
    # Larger bulk fraction is free; the oracle uses ``f_oth = 1 - f_free``.
    free_is_yarn = 1
    f_free = f_y
    if f_y < f_m:
        free_is_yarn = 0
        f_free = f_m
    f_oth = 1.0 - f_free
    return _Geometry(
        n=n,
        t1=t1,
        t2=t2,
        n_n=n_n,
        s1=s1,
        s2=s2,
        f_y=f_y,
        f_m=f_m,
        a_gamma=a_gamma,
        z_n=z_n,
        g_y=g_y,
        g_m=g_m,
        f_free=f_free,
        f_oth=f_oth,
        f_over=f_free / f_oth,
        a_over=a_gamma / f_oth,
        free_is_yarn=free_is_yarn,
    )


@ti.func
def _geometry_at(inp: ti.template(), k) -> _Geometry:
    n_raw = vec3([inp.n_unit[k, 0], inp.n_unit[k, 1], inp.n_unit[k, 2]])
    return _geometry_ti(
        n_raw,
        inp.f_yarn[k],
        inp.f_matrix[k],
        inp.a_gamma[k],
        inp.z_accepted[k],
        inp.g_yarn[k],
        inp.g_matrix[k],
    )


@ti.func
def _chen2021_ti(s_n, s_t1, s_t2, z_n, K_n, K_t, s0n, s0t, eta):
    """Frictionless trial at frozen ``z_n`` (no history write)."""
    sn_pos = ti.max(s_n, 0.0)
    sn_neg = ti.min(s_n, 0.0)
    st2n = s_t1 * s_t1 + s_t2 * s_t2
    q = ti.sqrt((sn_pos / s0n) * (sn_pos / s0n) + st2n / (s0t * s0t))
    zhat = 0.0
    if q > 1.0:
        zhat = ti.min(1.0, (q - 1.0) / (eta * q))
    z = ti.max(z_n, zhat)
    t = vec3(
        [
            K_n * sn_neg + (1.0 - z) * K_n * sn_pos,
            (1.0 - z) * K_t * s_t1,
            (1.0 - z) * K_t * s_t2,
        ]
    )
    c = mat3(0.0)
    c[0, 0] = K_n
    if s_n > 0.0:
        c[0, 0] = (1.0 - z) * K_n
    c[1, 1] = (1.0 - z) * K_t
    c[2, 2] = (1.0 - z) * K_t
    if q > 1.0 and zhat < 1.0 and zhat >= z_n:
        inv = 1.0 / (eta * q * q)
        dq = vec3(0.0)
        if s_n > 0.0:
            dq[0] = sn_pos / (q * s0n * s0n)
        dq[1] = s_t1 / (q * s0t * s0t)
        dq[2] = s_t2 / (q * s0t * s0t)
        v = vec3([K_n * sn_pos, K_t * s_t1, K_t * s_t2])
        c -= v.outer_product(inv * dq)
    return t, c, z, zhat, q


@ti.func
def _residual_ti(
    q, eps_bar, law_y: ti.template(), law_m: ti.template(), geo, K_n, K_t, s0n, s0t, eta
) -> _LocalState:
    """Oracle ``_residual_fields_batch`` for one voxel (identical six equations)."""
    n = geo.n
    proj = ti.Matrix.identity(_F, 3) - geo.n_n
    eps_par = (proj @ eps_bar) @ proj
    anti_bar = vec3(
        [
            _bilinear(n, eps_bar, n),
            _bilinear(geo.t1, eps_bar, n),
            _bilinear(geo.t2, eps_bar, n),
        ]
    )
    s_basis = vec3([q[3], q[4], q[5]])
    # a_Gamma * sym(s (x) n) contributes (a_Gamma s_n, a_Gamma s_t / 2) to anti-plane.
    jump_anti = geo.a_gamma * vec3([s_basis[0], 0.5 * s_basis[1], 0.5 * s_basis[2]])
    a_free = vec3([q[0], q[1], q[2]])
    a_oth = (anti_bar - geo.f_free * a_free - jump_anti) / geo.f_oth
    eps_free = eps_par + a_free[0] * geo.n_n + a_free[1] * geo.s1 + a_free[2] * geo.s2
    eps_oth = eps_par + a_oth[0] * geo.n_n + a_oth[1] * geo.s1 + a_oth[2] * geo.s2
    eps_y = eps_free
    eps_m = eps_oth
    if geo.free_is_yarn == 0:
        eps_y = eps_oth
        eps_m = eps_free
    sig_y, psi_yp, psi_ym, closed_y = law_y.response(eps_y, geo.g_y)
    sig_m, psi_mp, psi_mm, closed_m = law_m.response(eps_m, geo.g_m)
    t_y = sig_y @ n
    t_m = sig_m @ n
    t_basis, dt_ds, z, zhat, opening_q = _chen2021_ti(
        s_basis[0], s_basis[1], s_basis[2], geo.z_n, K_n, K_t, s0n, s0t, eta
    )
    t_law = t_basis[0] * n + t_basis[1] * geo.t1 + t_basis[2] * geo.t2
    g = vec6(
        [
            t_y[0] - t_m[0],
            t_y[1] - t_m[1],
            t_y[2] - t_m[2],
            t_y[0] - t_law[0],
            t_y[1] - t_law[1],
            t_y[2] - t_law[2],
        ]
    )
    sig_bar = geo.f_y * sig_y + geo.f_m * sig_m
    s_vec = s_basis[0] * n + s_basis[1] * geo.t1 + s_basis[2] * geo.t2
    jump = geo.a_gamma * (0.5 * (s_vec.outer_product(n) + n.outer_product(s_vec)))
    kin = eps_bar - (geo.f_y * eps_y + geo.f_m * eps_m + jump)
    return _LocalState(
        g=g,
        sig_bar=sig_bar,
        sig_y=sig_y,
        sig_m=sig_m,
        eps_y=eps_y,
        eps_m=eps_m,
        s_vec=s_vec,
        s_basis=s_basis,
        t_law=t_law,
        t_basis=t_basis,
        dt_ds=dt_ds,
        z=z,
        zhat=zhat,
        opening_q=opening_q,
        kin_max=ti.abs(kin).max(),
        psi_yp=psi_yp,
        psi_ym=psi_ym,
        psi_mp=psi_mp,
        psi_mm=psi_mm,
        closed_y=closed_y,
        closed_m=closed_m,
    )


@ti.func
def _anti_tensor(geo, idx: ti.template()):
    """``(n_n, s1, s2)[idx]`` with a static index."""
    out = geo.n_n
    if ti.static(idx == 1):
        out = geo.s1
    if ti.static(idx == 2):
        out = geo.s2
    return out


@ti.func
def _column_blocks(
    deps_free, deps_oth, law_y: ti.template(), law_m: ti.template(), lin_y, lin_m, geo
):
    """Constituent traction/stress sensitivities for one column; ``lin_a`` from ``law.linearize``."""
    deps_y = deps_free
    deps_m = deps_oth
    if geo.free_is_yarn == 0:
        deps_y = deps_oth
        deps_m = deps_free
    dsig_y = law_y.apply(lin_y, deps_y)
    dsig_m = law_m.apply(lin_m, deps_m)
    dty = dsig_y @ geo.n
    dtm = dsig_m @ geo.n
    dsig = geo.f_y * dsig_y + geo.f_m * dsig_m
    return dty, dtm, dsig


@ti.func
def _q_blocks_ti(law_y: ti.template(), law_m: ti.template(), lin_y, lin_m, geo):
    """``G0 = dg/dq_l`` without the interface-law block, and ``sig_q = dsigma_bar/dq_l``."""
    G0 = mat6(0.0)
    sig_q = mat6(0.0)
    for col in ti.static(range(6)):
        deps_free = mat3(0.0)
        deps_oth = mat3(0.0)
        if ti.static(col < 3):
            base = _anti_tensor(geo, col)
            deps_free = base
            deps_oth = -geo.f_over * base
        else:
            s_idx = ti.static(col - 3)
            scale = ti.static(1.0 if s_idx == 0 else 0.5)
            base = _anti_tensor(geo, s_idx)
            deps_oth = -(geo.a_over * scale) * base
        dty, dtm, dsig = _column_blocks(deps_free, deps_oth, law_y, law_m, lin_y, lin_m, geo)
        for a in ti.static(range(3)):
            G0[a, col] = dty[a] - dtm[a]
            G0[3 + a, col] = dty[a]
        v = _voigt6(dsig)
        for a in ti.static(range(6)):
            sig_q[a, col] = v[a]
    return G0, sig_q


@ti.func
def _jacobian_from_blocks(G0, geo, dt_ds):
    """``g_q = G0`` with the law block subtracted: ``dty - q_basis @ dt_ds`` per column."""
    q_basis = mat3(
        [
            [geo.n[0], geo.t1[0], geo.t2[0]],
            [geo.n[1], geo.t1[1], geo.t2[1]],
            [geo.n[2], geo.t1[2], geo.t2[2]],
        ]
    )
    dt_global = q_basis @ dt_ds
    g_q = G0
    for s_idx in ti.static(range(3)):
        for a in ti.static(range(3)):
            g_q[3 + a, 3 + s_idx] = G0[3 + a, 3 + s_idx] - dt_global[a, s_idx]
    return g_q


@ti.func
def _eps_column_strains(alpha: ti.template(), geo):
    """``d eps_free`` / ``d eps_oth`` for Pattern-2 column ``alpha`` at frozen ``q_l``."""
    i, j = ti.static(_VOIGT_PAIRS[alpha])
    e_a = mat3(0.0)
    e_a[i, j] = 1.0
    e_a[j, i] = 1.0
    n = geo.n
    proj = ti.Matrix.identity(_F, 3) - geo.n_n
    deps_par = (proj @ e_a) @ proj
    anti = vec3([_bilinear(n, e_a, n), _bilinear(geo.t1, e_a, n), _bilinear(geo.t2, e_a, n)])
    deps_free = deps_par
    deps_oth = deps_par + (
        (anti[0] / geo.f_oth) * geo.n_n
        + (anti[1] / geo.f_oth) * geo.s1
        + (anti[2] / geo.f_oth) * geo.s2
    )
    return deps_free, deps_oth


@ti.func
def _q_direction_strains(dq, geo):
    """``d eps_free`` / ``d eps_oth`` for a ``q_l`` direction at frozen ``eps_bar``."""
    d_a_free = vec3([dq[0], dq[1], dq[2]])
    d_jump_anti = geo.a_gamma * vec3([dq[3], 0.5 * dq[4], 0.5 * dq[5]])
    d_a_oth = (-geo.f_free * d_a_free - d_jump_anti) / geo.f_oth
    deps_free = d_a_free[0] * geo.n_n + d_a_free[1] * geo.s1 + d_a_free[2] * geo.s2
    deps_oth = d_a_oth[0] * geo.n_n + d_a_oth[1] * geo.s1 + d_a_oth[2] * geo.s2
    return deps_free, deps_oth


@ti.func
def _as_constituents(deps_free, deps_oth, geo):
    """Relabel a (free, eliminated) pair as (yarn, matrix)."""
    deps_y = deps_free
    deps_m = deps_oth
    if geo.free_is_yarn == 0:
        deps_y = deps_oth
        deps_m = deps_free
    return deps_y, deps_m


@ti.func
def _eps_column_ti(
    alpha: ti.template(), law_y: ti.template(), law_m: ti.template(), lin_y, lin_m, geo
):
    """Oracle ``_analytic_eps_columns_batch``, one Pattern-2 column ``alpha``."""
    deps_free, deps_oth = _eps_column_strains(alpha, geo)
    dty, dtm, dsig = _column_blocks(deps_free, deps_oth, law_y, law_m, lin_y, lin_m, geo)
    g_col = vec6(
        [
            dty[0] - dtm[0],
            dty[1] - dtm[1],
            dty[2] - dtm[2],
            dty[0],
            dty[1],
            dty[2],
        ]
    )
    return g_col, _voigt6(dsig)


@ti.func
def _gather_sym_strain(eps_bar: ti.template(), k):
    """Read voxel ``k`` of an ``(n, 3, 3)`` field and symmetrise it (no-op if symmetric)."""
    e = mat3(0.0)
    for a, b in ti.static(ti.ndrange(3, 3)):
        e[a, b] = eps_bar[k, a, b]
    return 0.5 * (e + e.transpose())


@ti.kernel
def _scalar_q_blocks_kernel(
    n_vox: ti.i32,
    inp: ti.template(),
    law_y: ti.template(),
    law_m: ti.template(),
    blocks: ti.template(),
):
    """``G0`` and ``sig_q`` per voxel under the SCALAR laws (``lin_a = g_a``)."""
    for k in range(n_vox):
        geo = _geometry_at(inp, k)
        G0, sig_q = _q_blocks_ti(law_y, law_m, geo.g_y, geo.g_m, geo)
        _store_mat6(blocks.G0, k, G0)
        _store_mat6(blocks.sig_q, k, sig_q)


@ti.kernel
def _scalar_eps_blocks_kernel(
    n_vox: ti.i32,
    inp: ti.template(),
    law_y: ti.template(),
    law_m: ti.template(),
    blocks: ti.template(),
):
    """``g_eps`` and ``sig_eps`` per voxel under the SCALAR laws (``lin_a = g_a``)."""
    for k in range(n_vox):
        geo = _geometry_at(inp, k)
        for alpha in ti.static(range(6)):
            g_col, sig_col = _eps_column_ti(alpha, law_y, law_m, geo.g_y, geo.g_m, geo)
            for a in ti.static(range(6)):
                blocks.g_eps[k, a, alpha] = g_col[a]
                blocks.sig_eps[k, a, alpha] = sig_col[a]


@ti.kernel
def _newton_kernel(
    n_vox: ti.i32,
    eps_bar: ti.template(),
    inp: ti.template(),
    law_y: ti.template(),
    law_m: ti.template(),
    blocks: ti.template(),
    out: ti.template(),
    K_n: _F,
    K_t: _F,
    s0n: _F,
    s0t: _F,
    eta: _F,
    residual_tol: _F,
    res_scale: _F,
    max_iter: ti.i32,
    ls_max: ti.i32,
):
    """Per-voxel safeguarded Newton with Armijo halving line search.

    ``iterations`` is the 1-based converged iteration or ``max_iter``. ``ls_max`` is a
    runtime argument so the trials are not unrolled; the last pass takes the scaled step
    anyway. Warm start is decided per record by ``inp.q_cache_flag``. ``G0`` comes from
    the scratch under scalar laws and is rebuilt per iteration under a split.
    """
    rebuild = ti.static(law_y.state_dependent or law_m.state_dependent)
    for k in range(n_vox):
        e = _gather_sym_strain(eps_bar, k)
        geo = _geometry_at(inp, k)
        G0 = mat6(0.0)
        if ti.static(not rebuild):
            G0 = _load_mat6(blocks.G0, k)
        q = vec6(0.0)
        if inp.q_cache_flag[None] != 0:
            for i in ti.static(range(6)):
                q[i] = inp.q_cache[k, i]
        else:
            q[0] = _bilinear(geo.n, e, geo.n)
            q[1] = _bilinear(geo.t1, e, geo.n)
            q[2] = _bilinear(geo.t2, e, geo.n)
        st = _residual_ti(q, e, law_y, law_m, geo, K_n, K_t, s0n, s0t, eta)
        rnorm = st.g.norm()
        it = 0
        status = STATUS_NOT_CONVERGED
        for _ in range(max_iter):
            it += 1
            if rnorm <= residual_tol:
                status = STATUS_CONVERGED
                break
            elif ti.abs(rnorm) < _FINITE_BIG:
                if ti.static(rebuild):
                    # Semi-smooth Newton: branch flags at the accepted iterate are frozen in this Jacobian.
                    lin_y = law_y.linearize(st.eps_y, geo.g_y)
                    lin_m = law_m.linearize(st.eps_m, geo.g_m)
                    G0, _sig_q = _q_blocks_ti(law_y, law_m, lin_y, lin_m, geo)
                g_q = _jacobian_from_blocks(G0, geo, st.dt_ds)
                rhs = mat6x1([[st.g[0]], [st.g[1]], [st.g[2]], [st.g[3]], [st.g[4]], [st.g[5]]])
                sol, sing = _gauss_solve6(g_q, rhs)
                if sing != 0:
                    status = STATUS_SINGULAR_JACOBIAN
                    break
                dq = -vec6([sol[0, 0], sol[1, 0], sol[2, 0], sol[3, 0], sol[4, 0], sol[5, 0]])
                alpha = 1.0
                for ls in range(ls_max + 1):
                    q_try = q + alpha * dq
                    st_try = _residual_ti(q_try, e, law_y, law_m, geo, K_n, K_t, s0n, s0t, eta)
                    r_try = st_try.g.norm()
                    if ls == ls_max or r_try <= rnorm * (1.0 - _LS_C * alpha):
                        q = q_try
                        st = st_try
                        rnorm = r_try
                        break
                    alpha *= 0.5
            else:
                status = STATUS_NONFINITE
                break
        if rnorm <= residual_tol:
            status = STATUS_CONVERGED
        for i in ti.static(range(6)):
            out.q_l[k, i] = q[i]
        for a in ti.static(range(3)):
            out.s[k, a] = st.s_vec[a]
            out.s_basis[k, a] = st.s_basis[a]
            out.t[k, a] = st.t_law[a]
            out.t_basis[k, a] = st.t_basis[a]
        out.z[k] = st.z
        out.zhat[k] = st.zhat
        out.opening_q[k] = st.opening_q
        for a, b in ti.static(ti.ndrange(3, 3)):
            out.stress_bar[k, a, b] = st.sig_bar[a, b]
        out.trace_yarn[k] = st.eps_y.trace()
        out.trace_matrix[k] = st.eps_m.trace()
        out.psi_plus_yarn[k] = st.psi_yp
        out.psi_minus_yarn[k] = st.psi_ym
        out.psi_plus_matrix[k] = st.psi_mp
        out.psi_minus_matrix[k] = st.psi_mm
        out.closed_yarn[k] = st.closed_y
        out.closed_matrix[k] = st.closed_m
        if ti.static(out.diagnostics):
            for a, b in ti.static(ti.ndrange(3, 3)):
                out.eps_yarn[k, a, b] = st.eps_y[a, b]
                out.eps_matrix[k, a, b] = st.eps_m[a, b]
                out.sigma_yarn[k, a, b] = st.sig_y[a, b]
                out.sigma_matrix[k, a, b] = st.sig_m[a, b]
        out.traction_residual[k] = rnorm / res_scale
        out.kinematics_residual[k] = st.kin_max
        out.iterations[k] = it
        out.status[k] = status


@ti.kernel
def _q_cache_flag_kernel(n_vox: ti.i32, inp: ti.template()):
    """``q_cache_flag = any(|q_cache| > 0)`` evaluated on device (correct after a host restore)."""
    inp.q_cache_flag[None] = 0
    for k in range(n_vox):
        nonzero = 0
        for i in ti.static(range(6)):
            if ti.abs(inp.q_cache[k, i]) > 0.0:
                nonzero = 1
        if nonzero != 0:
            inp.q_cache_flag[None] = 1


@ti.kernel
def _accumulate_stats_kernel(
    n_vox: ti.i32, out: ti.template(), red: ti.template(), stats: ti.template()
):
    """Fold per-voxel ``status``/residuals into the ``STATS_*`` slots with no host read."""
    for i in ti.static(range(4)):
        red[i] = 0.0
    for k in range(n_vox):
        st = out.status[k]
        if st != STATUS_CONVERGED:
            ti.atomic_add(red[0], 1.0)
        # Codes >= 2: singular Jacobian, singular tangent, non-finite.
        if st >= STATUS_SINGULAR_JACOBIAN:
            ti.atomic_add(red[3], 1.0)
        ti.atomic_max(red[1], out.traction_residual[k])
        ti.atomic_max(red[2], out.kinematics_residual[k])
    stats[STATS_SOLVES] += 1.0
    stats[STATS_VOXELS] = ti.cast(n_vox, _F)
    stats[STATS_MAX_TRACTION] = red[1]
    stats[STATS_MAX_KINEMATICS] = red[2]
    if red[0] > 0.0:
        stats[STATS_NONCONVERGED_SOLVES] += 1.0
    stats[STATS_NONCONVERGED_VOXELS] += red[0]
    stats[STATS_ABNORMAL_VOXELS] += red[3]
    stats[STATS_LAST_NONCONVERGED] = red[0]
    stats[STATS_LAST_ABNORMAL] = red[3]


@ti.kernel
def _tangent_kernel(
    n_vox: ti.i32,
    inp: ti.template(),
    blocks: ti.template(),
    out: ti.template(),
    K_n: _F,
    K_t: _F,
    s0n: _F,
    s0t: _F,
    eta: _F,
):
    """Condensed Pattern-2 tangent at the stored ``q_l`` under the scalar laws.

    Not major-symmetrised. A zero pivot sets ``STATUS_SINGULAR_TANGENT`` and keeps the
    stored tangent. Separate from the split kernel: merging reorders the last bit.
    """
    for k in range(n_vox):
        geo = _geometry_at(inp, k)
        _t, dt_ds, _z, _zhat, _q = _chen2021_ti(
            out.q_l[k, 3], out.q_l[k, 4], out.q_l[k, 5], geo.z_n, K_n, K_t, s0n, s0t, eta
        )
        g_q = _jacobian_from_blocks(_load_mat6(blocks.G0, k), geo, dt_ds)
        x, sing = _gauss_solve6(g_q, _load_mat6(blocks.g_eps, k))
        if sing != 0:
            out.status[k] = STATUS_SINGULAR_TANGENT
        else:
            cond = _load_mat6(blocks.sig_eps, k) - _load_mat6(blocks.sig_q, k) @ x
            _store_mat6(out.C_alg_p2, k, cond)


@ti.kernel
def _drive_derivative_kernel(
    n_vox: ti.i32,
    eps_bar: ti.template(),
    inp: ti.template(),
    law_y: ti.template(),
    law_m: ti.template(),
    out: ti.template(),
    K_n: _F,
    K_t: _F,
    s0n: _F,
    s0t: _F,
    eta: _F,
):
    """IFT ``d/dd`` of the recovered constituent drive: ``dq/dd = -g_q^-1 dg/dd``.

    ``dg/dd = [dgy dt_y - dgm dt_m ; dgy dt_y]``, ``dt_a = (dsig_a/dg_a) n``, with
    ``dsig_a/dg_a = sigma(g=1) - sigma(g=0) = sigma^+`` exactly (laws affine in ``g``).
    Non-converged or singular voxels keep zero outputs (frozen-mass fallback); ``status``
    is not touched.
    """
    for k in range(n_vox):
        out.dtrace_yarn[k] = 0.0
        out.dtrace_matrix[k] = 0.0
        out.dpsi_plus_yarn[k] = 0.0
        out.dpsi_plus_matrix[k] = 0.0
        dgy = inp.dg_yarn[k]
        dgm = inp.dg_matrix[k]
        # The IFT needs g(q; d) = 0; unconverged voxels keep the zero (frozen-mass) slope.
        if (dgy != 0.0 or dgm != 0.0) and out.status[k] == STATUS_CONVERGED:
            e = _gather_sym_strain(eps_bar, k)
            geo = _geometry_at(inp, k)
            q = vec6(0.0)
            for i in ti.static(range(6)):
                q[i] = out.q_l[k, i]
            st = _residual_ti(q, e, law_y, law_m, geo, K_n, K_t, s0n, s0t, eta)
            lin_y = law_y.linearize(st.eps_y, geo.g_y)
            lin_m = law_m.linearize(st.eps_m, geo.g_m)
            G0, _sig_q = _q_blocks_ti(law_y, law_m, lin_y, lin_m, geo)
            g_q = _jacobian_from_blocks(G0, geo, st.dt_ds)

            # dsigma/dg, exact because the laws are affine in g.
            sig_y1, _a, _b, _c = law_y.response(st.eps_y, 1.0)
            sig_y0, _d, _e2, _f = law_y.response(st.eps_y, 0.0)
            sig_m1, _g, _h, _i = law_m.response(st.eps_m, 1.0)
            sig_m0, _j, _k2, _l = law_m.response(st.eps_m, 0.0)
            sig_y_plus = sig_y1 - sig_y0
            sig_m_plus = sig_m1 - sig_m0
            dty = sig_y_plus @ geo.n
            dtm = sig_m_plus @ geo.n

            rhs = mat6x1(
                [
                    [dgy * dty[0] - dgm * dtm[0]],
                    [dgy * dty[1] - dgm * dtm[1]],
                    [dgy * dty[2] - dgm * dtm[2]],
                    [dgy * dty[0]],
                    [dgy * dty[1]],
                    [dgy * dty[2]],
                ]
            )
            sol, sing = _gauss_solve6(g_q, rhs)
            if sing == 0:
                dq = vec6(0.0)
                for i in ti.static(range(6)):
                    dq[i] = -sol[i, 0]
                deps_free, deps_oth = _q_direction_strains(dq, geo)
                deps_y, deps_m = _as_constituents(deps_free, deps_oth, geo)
                dpsi_y = 0.0
                dpsi_m = 0.0
                for a, b in ti.static(ti.ndrange(3, 3)):
                    dpsi_y += sig_y_plus[a, b] * deps_y[a, b]
                    dpsi_m += sig_m_plus[a, b] * deps_m[a, b]
                # A near-singular g_q passes the zero-pivot test with a huge dq: publish only finite values.
                tr_y = deps_y.trace()
                tr_m = deps_m.trace()
                if (
                    tr_y == tr_y
                    and tr_m == tr_m
                    and dpsi_y == dpsi_y
                    and dpsi_m == dpsi_m
                    and ti.abs(tr_y) < ti.math.inf
                    and ti.abs(tr_m) < ti.math.inf
                    and ti.abs(dpsi_y) < ti.math.inf
                    and ti.abs(dpsi_m) < ti.math.inf
                ):
                    out.dtrace_yarn[k] = tr_y
                    out.dtrace_matrix[k] = tr_m
                    out.dpsi_plus_yarn[k] = dpsi_y
                    out.dpsi_plus_matrix[k] = dpsi_m


@ti.kernel
def _schur_local_sensitivity_kernel(
    n_vox: ti.i32,
    eps_bar: ti.template(),
    inp: ti.template(),
    law_y: ti.template(),
    law_m: ti.template(),
    out: ti.template(),
    sens: ti.template(),
    K_n: _F,
    K_t: _F,
    s0n: _F,
    s0t: _F,
    eta: _F,
):
    """The two off-diagonal local blocks of the reduced Schur complement.

    ``dsig_bar_dd = f_y dg_y sig_y^+ + f_m dg_m sig_m^+ + sig_q dq``, ``dq/dd = -g_q^-1 dg/dd``.
    ``dtrace_*_deps``/``dpsi_plus_*_deps`` per Pattern-2 column via
    ``dq/deps_bar = -g_q^-1 g_eps``, ``dtrace = tr(deps_a)``, ``dpsi+ = sig_a^+ : deps_a``;
    contract with ``_voigt6`` of the strain direction, not engineering shear.
    Fail-closed: unconverged, singular or non-finite voxels write zero and increment
    ``sens.failures[None]``; a non-zero count means the block is unavailable.
    """
    sens.failures[None] = 0
    for k in range(n_vox):
        for a in ti.static(range(3)):
            for b in ti.static(range(3)):
                sens.dsig_bar_dd[k, a, b] = 0.0
        for alpha in ti.static(range(6)):
            sens.dtrace_yarn_deps[k, alpha] = 0.0
            sens.dtrace_matrix_deps[k, alpha] = 0.0
            sens.dpsi_plus_yarn_deps[k, alpha] = 0.0
            sens.dpsi_plus_matrix_deps[k, alpha] = 0.0
        sens.ok[k] = 0
        if out.status[k] != STATUS_CONVERGED:
            sens.failures[None] += 1
        else:
            e = _gather_sym_strain(eps_bar, k)
            geo = _geometry_at(inp, k)
            q = vec6(0.0)
            for i in ti.static(range(6)):
                q[i] = out.q_l[k, i]
            st = _residual_ti(q, e, law_y, law_m, geo, K_n, K_t, s0n, s0t, eta)
            lin_y = law_y.linearize(st.eps_y, geo.g_y)
            lin_m = law_m.linearize(st.eps_m, geo.g_m)
            G0, sig_q = _q_blocks_ti(law_y, law_m, lin_y, lin_m, geo)
            g_q = _jacobian_from_blocks(G0, geo, st.dt_ds)

            # dsigma_a/dg_a, exact since laws are affine in g; also dpsi_a^+/deps_a.
            sig_y1, _a, _b, _c = law_y.response(st.eps_y, 1.0)
            sig_y0, _d, _e2, _f = law_y.response(st.eps_y, 0.0)
            sig_m1, _g, _h, _i = law_m.response(st.eps_m, 1.0)
            sig_m0, _j, _k2, _l = law_m.response(st.eps_m, 0.0)
            sig_y_plus = sig_y1 - sig_y0
            sig_m_plus = sig_m1 - sig_m0
            sig_free_plus = sig_y_plus
            sig_oth_plus = sig_m_plus
            if geo.free_is_yarn == 0:
                sig_free_plus = sig_m_plus
                sig_oth_plus = sig_y_plus

            dgy = inp.dg_yarn[k]
            dgm = inp.dg_matrix[k]
            dty = sig_y_plus @ geo.n
            dtm = sig_m_plus @ geo.n
            rhs_d = mat6x1(
                [
                    [dgy * dty[0] - dgm * dtm[0]],
                    [dgy * dty[1] - dgm * dtm[1]],
                    [dgy * dty[2] - dgm * dtm[2]],
                    [dgy * dty[0]],
                    [dgy * dty[1]],
                    [dgy * dty[2]],
                ]
            )
            sol_d, sing_d = _gauss_solve6(g_q, rhs_d)
            g_eps = mat6(0.0)
            for alpha in ti.static(range(6)):
                g_col, _sig_col = _eps_column_ti(alpha, law_y, law_m, lin_y, lin_m, geo)
                for a in ti.static(range(6)):
                    g_eps[a, alpha] = g_col[a]
            sol_e, sing_e = _gauss_solve6(g_q, g_eps)

            if sing_d != 0 or sing_e != 0:
                sens.failures[None] += 1
            else:
                dq = vec6(0.0)
                for i in ti.static(range(6)):
                    dq[i] = -sol_d[i, 0]
                dsig = geo.f_y * (dgy * sig_y_plus) + geo.f_m * (dgm * sig_m_plus)
                dsig_v = _voigt6(dsig) + sig_q @ dq
                dsig_t = mat3(
                    [
                        [dsig_v[0], dsig_v[3], dsig_v[4]],
                        [dsig_v[3], dsig_v[1], dsig_v[5]],
                        [dsig_v[4], dsig_v[5], dsig_v[2]],
                    ]
                )

                tr_free = vec6(0.0)
                tr_oth = vec6(0.0)
                psi_free = vec6(0.0)
                psi_oth = vec6(0.0)
                for alpha in ti.static(range(6)):
                    dq_e = vec6(0.0)
                    for i in ti.static(range(6)):
                        dq_e[i] = -sol_e[i, alpha]
                    dir_free, dir_oth = _eps_column_strains(alpha, geo)
                    q_free, q_oth = _q_direction_strains(dq_e, geo)
                    deps_free = dir_free + q_free
                    deps_oth = dir_oth + q_oth
                    tr_free[alpha] = deps_free.trace()
                    tr_oth[alpha] = deps_oth.trace()
                    pf = 0.0
                    po = 0.0
                    for a, b in ti.static(ti.ndrange(3, 3)):
                        pf += sig_free_plus[a, b] * deps_free[a, b]
                        po += sig_oth_plus[a, b] * deps_oth[a, b]
                    psi_free[alpha] = pf
                    psi_oth[alpha] = po

                # Positive-form finite check (``x == x`` survives fast_math; isnan does not).
                finite = 1
                for a, b in ti.static(ti.ndrange(3, 3)):
                    v = dsig_t[a, b]
                    if v == v and ti.abs(v) < _FINITE_BIG:
                        pass
                    else:
                        finite = 0
                for alpha in ti.static(range(6)):
                    for v in ti.static(("tr_free", "tr_oth", "psi_free", "psi_oth")):
                        w = tr_free[alpha]
                        if ti.static(v == "tr_oth"):
                            w = tr_oth[alpha]
                        if ti.static(v == "psi_free"):
                            w = psi_free[alpha]
                        if ti.static(v == "psi_oth"):
                            w = psi_oth[alpha]
                        if w == w and ti.abs(w) < _FINITE_BIG:
                            pass
                        else:
                            finite = 0
                if finite == 0:
                    sens.failures[None] += 1
                else:
                    for a, b in ti.static(ti.ndrange(3, 3)):
                        sens.dsig_bar_dd[k, a, b] = dsig_t[a, b]
                    for alpha in ti.static(range(6)):
                        t_y = tr_free[alpha]
                        t_m = tr_oth[alpha]
                        p_y = psi_free[alpha]
                        p_m = psi_oth[alpha]
                        if geo.free_is_yarn == 0:
                            t_y = tr_oth[alpha]
                            t_m = tr_free[alpha]
                            p_y = psi_oth[alpha]
                            p_m = psi_free[alpha]
                        sens.dtrace_yarn_deps[k, alpha] = t_y
                        sens.dtrace_matrix_deps[k, alpha] = t_m
                        sens.dpsi_plus_yarn_deps[k, alpha] = p_y
                        sens.dpsi_plus_matrix_deps[k, alpha] = p_m
                    sens.ok[k] = 1


@ti.kernel
def _tangent_split_kernel(
    n_vox: ti.i32,
    eps_bar: ti.template(),
    inp: ti.template(),
    law_y: ti.template(),
    law_m: ti.template(),
    out: ti.template(),
    K_n: _F,
    K_t: _F,
    s0n: _F,
    s0t: _F,
    eta: _F,
):
    """:func:`_tangent_kernel` under a split: all blocks rebuilt at the converged closed set."""
    for k in range(n_vox):
        e = _gather_sym_strain(eps_bar, k)
        geo = _geometry_at(inp, k)
        q = vec6(0.0)
        for i in ti.static(range(6)):
            q[i] = out.q_l[k, i]
        st = _residual_ti(q, e, law_y, law_m, geo, K_n, K_t, s0n, s0t, eta)
        lin_y = law_y.linearize(st.eps_y, geo.g_y)
        lin_m = law_m.linearize(st.eps_m, geo.g_m)
        G0, sig_q = _q_blocks_ti(law_y, law_m, lin_y, lin_m, geo)
        g_eps = mat6(0.0)
        sig_eps = mat6(0.0)
        for alpha in ti.static(range(6)):
            g_col, sig_col = _eps_column_ti(alpha, law_y, law_m, lin_y, lin_m, geo)
            for a in ti.static(range(6)):
                g_eps[a, alpha] = g_col[a]
                sig_eps[a, alpha] = sig_col[a]
        g_q = _jacobian_from_blocks(G0, geo, st.dt_ds)
        x, sing = _gauss_solve6(g_q, g_eps)
        if sing != 0:
            out.status[k] = STATUS_SINGULAR_TANGENT
        else:
            cond = sig_eps - sig_q @ x
            _store_mat6(out.C_alg_p2, k, cond)


@dataclass(frozen=True)
class LocalCZMDeviceInputs:
    """Per-voxel geometry and accepted history; ``q_cache_flag`` (0-D i32) warm-starts all voxels."""

    n_unit: ti.Field
    a_gamma: ti.Field
    f_yarn: ti.Field
    f_matrix: ti.Field
    z_accepted: ti.Field
    q_cache: ti.Field
    q_cache_flag: ti.Field
    #: Per-voxel constituent degradations ``g_a(d)``; 1.0 at allocation (undegraded).
    g_yarn: ti.Field
    g_matrix: ti.Field
    #: ``dg_a/dd`` per voxel; 0.0 at allocation, which makes every exported derivative zero.
    dg_yarn: ti.Field
    dg_matrix: ti.Field


@dataclass(frozen=True)
class LocalCZMDeviceStats:
    """``stats``: the ``(STATS_SIZE,)`` f64 slots; ``red``: 4-slot reduction scratch."""

    stats: ti.Field
    red: ti.Field


@dataclass(frozen=True)
class LocalCZMDeviceBlocks:
    """Per-solve scratch of the scalar laws' four ``(n, 6, 6)`` condensation blocks."""

    G0: ti.Field
    sig_q: ti.Field
    g_eps: ti.Field
    sig_eps: ti.Field


@dataclass(frozen=True)
class LocalCZMDeviceState:
    """Per-voxel outputs of the solve.

    Traces, split energies and closed-set masks are always kept (needed by the bulk drive
    and transaction restore); ``diagnostics=False`` drops only full constituent tensors.
    See lesson L319.
    """

    q_l: ti.Field
    s: ti.Field
    s_basis: ti.Field
    t: ti.Field
    t_basis: ti.Field
    z: ti.Field
    zhat: ti.Field
    opening_q: ti.Field
    stress_bar: ti.Field
    C_alg_p2: ti.Field
    traction_residual: ti.Field
    kinematics_residual: ti.Field
    iterations: ti.Field
    status: ti.Field
    trace_yarn: ti.Field
    trace_matrix: ti.Field
    psi_plus_yarn: ti.Field
    psi_minus_yarn: ti.Field
    psi_plus_matrix: ti.Field
    psi_minus_matrix: ti.Field
    closed_yarn: ti.Field
    closed_matrix: ti.Field
    #: ``d/dd`` of the four recovered drive quantities; zero unless slopes are supplied.
    dtrace_yarn: ti.Field
    dtrace_matrix: ti.Field
    dpsi_plus_yarn: ti.Field
    dpsi_plus_matrix: ti.Field
    eps_yarn: ti.Field | None = None
    eps_matrix: ti.Field | None = None
    sigma_yarn: ti.Field | None = None
    sigma_matrix: ti.Field | None = None
    diagnostics: bool = False


@dataclass
class LocalCZMDeviceResult:
    """Host pull of a :class:`LocalCZMDeviceState` (one sync per field)."""

    stress_bar: np.ndarray
    C_alg_p2: np.ndarray
    s: np.ndarray
    s_basis: np.ndarray
    t: np.ndarray
    t_basis: np.ndarray
    z: np.ndarray
    zhat: np.ndarray
    opening_q: np.ndarray
    q_l: np.ndarray
    traction_residual: np.ndarray
    kinematics_residual: np.ndarray
    converged: np.ndarray
    iterations: np.ndarray
    status: np.ndarray
    trace_yarn: np.ndarray
    trace_matrix: np.ndarray
    psi_plus_yarn: np.ndarray
    psi_minus_yarn: np.ndarray
    psi_plus_matrix: np.ndarray
    psi_minus_matrix: np.ndarray
    closed_yarn: np.ndarray
    closed_matrix: np.ndarray
    dtrace_yarn: np.ndarray
    dtrace_matrix: np.ndarray
    dpsi_plus_yarn: np.ndarray
    dpsi_plus_matrix: np.ndarray
    eps_yarn: np.ndarray | None = None
    eps_matrix: np.ndarray | None = None
    sigma_yarn: np.ndarray | None = None
    sigma_matrix: np.ndarray | None = None


def allocate_device_inputs(n_voxels: int, *, fill_defaults: bool = True) -> LocalCZMDeviceInputs:
    """Dense SoA input record with the ``local_czm_fields._allocate_record`` shapes.

    ``fill_defaults`` sets the intact degradations (``g = 1``, ``dg = 0``), which launches
    kernels. A caller that allocates every field before its first kernel launch passes
    ``False`` and calls :func:`fill_device_input_defaults` once all fields exist.
    """
    n = int(n_voxels)
    n_unit = ti.field(_F)
    a_gamma = ti.field(_F)
    f_yarn = ti.field(_F)
    f_matrix = ti.field(_F)
    z_accepted = ti.field(_F)
    q_cache = ti.field(_F)
    g_yarn = ti.field(_F)
    g_matrix = ti.field(_F)
    dg_yarn = ti.field(_F)
    dg_matrix = ti.field(_F)
    builder = ti.FieldsBuilder()
    builder.dense(ti.ij, (n, 3)).place(n_unit)
    builder.dense(ti.ij, (n, 6)).place(q_cache)
    builder.dense(ti.i, n).place(
        a_gamma, f_yarn, f_matrix, z_accepted, g_yarn, g_matrix, dg_yarn, dg_matrix
    )
    builder.finalize()
    inputs = LocalCZMDeviceInputs(
        n_unit=n_unit,
        a_gamma=a_gamma,
        f_yarn=f_yarn,
        f_matrix=f_matrix,
        z_accepted=z_accepted,
        q_cache=q_cache,
        q_cache_flag=ti.field(ti.i32, shape=()),
        g_yarn=g_yarn,
        g_matrix=g_matrix,
        dg_yarn=dg_yarn,
        dg_matrix=dg_matrix,
    )
    if fill_defaults:
        fill_device_input_defaults(inputs)
    return inputs


def fill_device_input_defaults(inputs: LocalCZMDeviceInputs) -> None:
    """Intact constituents: ``g_yarn = g_matrix = 1`` and zero degradation slopes."""
    inputs.g_yarn.fill(1.0)
    inputs.g_matrix.fill(1.0)
    inputs.dg_yarn.fill(0.0)
    inputs.dg_matrix.fill(0.0)


def allocate_device_stats() -> LocalCZMDeviceStats:
    """Zeroed ``STATS_*`` slots plus the reduction scratch."""
    return LocalCZMDeviceStats(
        stats=ti.field(_F, shape=(STATS_SIZE,)), red=ti.field(_F, shape=(4,))
    )


def read_device_stats(stats: LocalCZMDeviceStats) -> dict:
    """One host read of the ``STATS_*`` slots as a plain dict (a device sync)."""
    v = np.asarray(stats.stats.to_numpy(), dtype=np.float64)
    return {
        "local_solves": int(v[STATS_SOLVES]),
        "voxels": int(v[STATS_VOXELS]),
        "max_traction_residual": float(v[STATS_MAX_TRACTION]),
        "max_kinematics_residual": float(v[STATS_MAX_KINEMATICS]),
        "nonconverged_solves": int(v[STATS_NONCONVERGED_SOLVES]),
        "nonconverged_voxels": int(v[STATS_NONCONVERGED_VOXELS]),
        "abnormal_voxels": int(v[STATS_ABNORMAL_VOXELS]),
        "last_nonconverged_voxels": int(v[STATS_LAST_NONCONVERGED]),
        "last_abnormal_voxels": int(v[STATS_LAST_ABNORMAL]),
    }


def allocate_device_blocks(n_voxels: int) -> LocalCZMDeviceBlocks:
    """Four ``(n, 6, 6)`` scratch blocks (see :class:`LocalCZMDeviceBlocks`)."""
    n = int(n_voxels)
    fields = [ti.field(_F) for _ in range(4)]
    builder = ti.FieldsBuilder()
    for f in fields:
        builder.dense(ti.ijk, (n, 6, 6)).place(f)
    builder.finalize()
    return LocalCZMDeviceBlocks(G0=fields[0], sig_q=fields[1], g_eps=fields[2], sig_eps=fields[3])


def allocate_device_state(n_voxels: int, *, diagnostics: bool = True) -> LocalCZMDeviceState:
    """Dense SoA output record, voxel index outermost."""
    n = int(n_voxels)
    q_l = ti.field(_F)
    s = ti.field(_F)
    s_basis = ti.field(_F)
    t = ti.field(_F)
    t_basis = ti.field(_F)
    z = ti.field(_F)
    zhat = ti.field(_F)
    opening_q = ti.field(_F)
    stress_bar = ti.field(_F)
    c_alg = ti.field(_F)
    traction_residual = ti.field(_F)
    kinematics_residual = ti.field(_F)
    iterations = ti.field(ti.i32)
    status = ti.field(ti.i32)
    trace_yarn = ti.field(_F)
    trace_matrix = ti.field(_F)
    psi = [ti.field(_F) for _ in range(4)]
    ddrive = [ti.field(_F) for _ in range(4)]
    closed_yarn = ti.field(ti.i32)
    closed_matrix = ti.field(ti.i32)
    builder = ti.FieldsBuilder()
    builder.dense(ti.ij, (n, 6)).place(q_l)
    builder.dense(ti.ij, (n, 3)).place(s, s_basis, t, t_basis)
    builder.dense(ti.i, n).place(
        z,
        zhat,
        opening_q,
        traction_residual,
        kinematics_residual,
        trace_yarn,
        trace_matrix,
        *psi,
        *ddrive,
    )
    builder.dense(ti.i, n).place(iterations, status, closed_yarn, closed_matrix)
    builder.dense(ti.ijk, (n, 3, 3)).place(stress_bar)
    builder.dense(ti.ijk, (n, 6, 6)).place(c_alg)
    diag: dict[str, ti.Field | None] = {
        "eps_yarn": None,
        "eps_matrix": None,
        "sigma_yarn": None,
        "sigma_matrix": None,
    }
    if diagnostics:
        for name in diag:
            f = ti.field(_F)
            builder.dense(ti.ijk, (n, 3, 3)).place(f)
            diag[name] = f
    builder.finalize()
    return LocalCZMDeviceState(
        q_l=q_l,
        s=s,
        s_basis=s_basis,
        t=t,
        t_basis=t_basis,
        z=z,
        zhat=zhat,
        opening_q=opening_q,
        stress_bar=stress_bar,
        C_alg_p2=c_alg,
        traction_residual=traction_residual,
        kinematics_residual=kinematics_residual,
        iterations=iterations,
        status=status,
        trace_yarn=trace_yarn,
        trace_matrix=trace_matrix,
        psi_plus_yarn=psi[0],
        psi_minus_yarn=psi[1],
        psi_plus_matrix=psi[2],
        psi_minus_matrix=psi[3],
        closed_yarn=closed_yarn,
        closed_matrix=closed_matrix,
        dtrace_yarn=ddrive[0],
        dtrace_matrix=ddrive[1],
        dpsi_plus_yarn=ddrive[2],
        dpsi_plus_matrix=ddrive[3],
        diagnostics=bool(diagnostics),
        **diag,
    )


@dataclass(frozen=True)
class LocalCZMSchurSensitivity:
    """The two off-diagonal local blocks of the reduced Schur complement.

    Derived state, valid only for the current base state: rebuild after a checkpoint
    restore. Own ``FieldsBuilder`` tree. ``dsig_bar_dd`` is ``(n, 3, 3)`` symmetric;
    ``d*_deps`` are Pattern-2 (contract with ``_voigt6``). ``ok[k]`` and
    ``failures[None]`` are rewritten by every launch.
    """

    dsig_bar_dd: ti.Field
    dtrace_yarn_deps: ti.Field
    dtrace_matrix_deps: ti.Field
    dpsi_plus_yarn_deps: ti.Field
    dpsi_plus_matrix_deps: ti.Field
    ok: ti.Field
    failures: ti.Field
    snode: object = None

    def failure_count(self) -> int:
        """One scalar sync; non-zero means the block is unavailable, not zero."""
        return int(self.failures[None])


class _SNodeTreeHandle:
    """A finalized SNode tree held without Taichi's ``SNodeTree`` object.

    ``SNodeTree`` references the ``Program``; a record that outlives ``ti.reset()`` would keep
    the reset program alive and destroy it under the next one. This keeps only the C++ tree
    pointer and the runtime. The surface is that of ``SNodeTree``: ``ptr``, ``id``,
    ``destroyed``, ``destroy()``.
    """

    __slots__ = ("_runtime", "destroyed", "ptr")

    def __init__(self, tree):
        self.ptr = tree.ptr
        self._runtime = ti.lang.impl.get_runtime()
        self.destroyed = False

    @property
    def id(self) -> int:
        if self.destroyed:
            raise ti.lang.exception.TaichiRuntimeError("SNode tree has been destroyed")
        return self.ptr.id()

    def destroy(self) -> None:
        """Free the tree; a no-op when its program was reset (Taichi does the same)."""
        if self.destroyed:
            raise ti.lang.exception.TaichiRuntimeError("SNode tree has been destroyed")
        runtime = ti.lang.impl.get_runtime()
        if self._runtime is not runtime or runtime.prog is None:
            return
        self.ptr.destroy_snode_tree(runtime.prog)
        # Compiled kernels hold SNode pointers into the tree.
        runtime.clear_compiled_functions()
        self.destroyed = True


def allocate_schur_sensitivity(n_voxels: int) -> LocalCZMSchurSensitivity:
    """Dense SoA sensitivity record, voxel index outermost (own SNode tree)."""
    n = int(n_voxels)
    dsig = ti.field(_F)
    cols = [ti.field(_F) for _ in range(4)]
    ok = ti.field(ti.i32)
    failures = ti.field(ti.i32)
    builder = ti.FieldsBuilder()
    builder.dense(ti.ijk, (n, 3, 3)).place(dsig)
    builder.dense(ti.ij, (n, 6)).place(*cols)
    builder.dense(ti.i, n).place(ok)
    builder.place(failures)
    snode = _SNodeTreeHandle(builder.finalize())
    return LocalCZMSchurSensitivity(
        dsig_bar_dd=dsig,
        dtrace_yarn_deps=cols[0],
        dtrace_matrix_deps=cols[1],
        dpsi_plus_yarn_deps=cols[2],
        dpsi_plus_matrix_deps=cols[3],
        ok=ok,
        failures=failures,
        snode=snode,
    )


def _fill_rows(field: ti.Field, arr: np.ndarray, k: int) -> None:
    """Write ``arr`` into rows ``[:k]`` of ``field`` (full write when ``k`` is the capacity)."""
    if k == int(field.shape[0]):
        field.from_numpy(np.ascontiguousarray(arr))
    else:
        full = field.to_numpy()
        full[:k] = arr
        field.from_numpy(full)


def upload_device_inputs(
    inputs: LocalCZMDeviceInputs,
    normals,
    a_gamma,
    f_yarn,
    f_matrix,
    z_accepted,
    q_cache=None,
) -> int:
    """Validate on the host and push to device; returns the voxel count.

    Kernels never validate: a zero normal or non-positive fraction gives NaN there.
    """
    n_arr = np.ascontiguousarray(normals, dtype=np.float64).reshape(-1, 3)
    k = n_arr.shape[0]
    f_y = np.asarray(f_yarn, dtype=np.float64).reshape(k)
    f_m = np.asarray(f_matrix, dtype=np.float64).reshape(k)
    a_g = np.asarray(a_gamma, dtype=np.float64).reshape(k)
    z_n = np.asarray(z_accepted, dtype=np.float64).reshape(k)
    if np.any(np.linalg.norm(n_arr, axis=1) < 1.0e-14):
        raise ValueError("interface normal must be non-zero")
    if np.any(np.minimum(f_y, f_m) <= 0.0) or np.any(np.abs(f_y + f_m - 1.0) > 1.0e-8):
        raise ValueError("bulk fractions must be positive and sum to 1")
    if np.any(a_g <= 0.0):
        raise ValueError("a_Gamma must be positive")
    cap = int(inputs.a_gamma.shape[0])
    if k > cap:
        raise ValueError(f"record holds {cap} voxels; got {k}")
    q = np.zeros((k, 6), dtype=np.float64) if q_cache is None else np.asarray(q_cache, np.float64)
    _fill_rows(inputs.n_unit, n_arr, k)
    _fill_rows(inputs.a_gamma, a_g, k)
    _fill_rows(inputs.f_yarn, f_y, k)
    _fill_rows(inputs.f_matrix, f_m, k)
    _fill_rows(inputs.z_accepted, z_n, k)
    _fill_rows(inputs.q_cache, q.reshape(k, 6), k)
    return k


def upload_constituent_degradation(inputs: LocalCZMDeviceInputs, g_yarn, g_matrix, n_voxels):
    """Push per-voxel bulk-PF degradations ``g_a(d)`` (host-validated)."""
    k = int(n_voxels)
    g_y = np.asarray(g_yarn, dtype=np.float64).reshape(k)
    g_m = np.asarray(g_matrix, dtype=np.float64).reshape(k)
    if np.any(g_y <= 0.0) or np.any(g_m <= 0.0) or not np.all(np.isfinite(g_y + g_m)):
        raise ValueError(
            "constituent degradations must be finite and positive; a zero residual "
            "stiffness makes the local laminate Jacobian singular"
        )
    _fill_rows(inputs.g_yarn, g_y, k)
    _fill_rows(inputs.g_matrix, g_m, k)
    return k


def upload_degradation_slopes(inputs: LocalCZMDeviceInputs, dg_yarn, dg_matrix, n_voxels):
    """Push ``dg_a/dd`` (may be zero or negative; only finiteness checked)."""
    k = int(n_voxels)
    dg_y = np.asarray(dg_yarn, dtype=np.float64).reshape(k)
    dg_m = np.asarray(dg_matrix, dtype=np.float64).reshape(k)
    if not np.all(np.isfinite(dg_y + dg_m)):
        raise ValueError("degradation slopes must be finite")
    _fill_rows(inputs.dg_yarn, dg_y, k)
    _fill_rows(inputs.dg_matrix, dg_m, k)
    return k


def upload_strain(eps_field: ti.Field, eps_bar) -> int:
    """Push an ``(n, 3, 3)`` macrostrain block (raw; the kernel symmetrises)."""
    e = np.ascontiguousarray(eps_bar, dtype=np.float64).reshape(-1, 3, 3)
    k = e.shape[0]
    cap = int(eps_field.shape[0])
    if k > cap:
        raise ValueError(f"strain field holds {cap} voxels; got {k}")
    _fill_rows(eps_field, e, k)
    return k


def pull_device_result(
    out: LocalCZMDeviceState, n_voxels: int | None = None
) -> LocalCZMDeviceResult:
    """Host copy of the first ``n_voxels`` rows (a device sync; keep it out of hot loops)."""
    k = int(out.z.shape[0]) if n_voxels is None else int(n_voxels)

    def _np(field):
        return np.asarray(field.to_numpy())[:k].copy()

    status = _np(out.status)
    diag = {}
    if out.diagnostics:
        diag = {
            "eps_yarn": _np(out.eps_yarn),
            "eps_matrix": _np(out.eps_matrix),
            "sigma_yarn": _np(out.sigma_yarn),
            "sigma_matrix": _np(out.sigma_matrix),
        }
    return LocalCZMDeviceResult(
        stress_bar=_np(out.stress_bar),
        C_alg_p2=_np(out.C_alg_p2),
        s=_np(out.s),
        s_basis=_np(out.s_basis),
        t=_np(out.t),
        t_basis=_np(out.t_basis),
        z=_np(out.z),
        zhat=_np(out.zhat),
        opening_q=_np(out.opening_q),
        q_l=_np(out.q_l),
        traction_residual=_np(out.traction_residual),
        kinematics_residual=_np(out.kinematics_residual),
        converged=status == STATUS_CONVERGED,
        iterations=_np(out.iterations),
        status=status,
        trace_yarn=_np(out.trace_yarn),
        trace_matrix=_np(out.trace_matrix),
        psi_plus_yarn=_np(out.psi_plus_yarn),
        psi_minus_yarn=_np(out.psi_minus_yarn),
        psi_plus_matrix=_np(out.psi_plus_matrix),
        psi_minus_matrix=_np(out.psi_minus_matrix),
        closed_yarn=_np(out.closed_yarn),
        closed_matrix=_np(out.closed_matrix),
        dtrace_yarn=_np(out.dtrace_yarn),
        dtrace_matrix=_np(out.dtrace_matrix),
        dpsi_plus_yarn=_np(out.dpsi_plus_yarn),
        dpsi_plus_matrix=_np(out.dpsi_plus_matrix),
        **diag,
    )


class LocalCZMDeviceSolver:
    """Owns the two constituent laws on device and launches the kernels.

    ``tol = 1e-10 * max(min(t0n, t0t), 1)``. ``split_yarn``/``split_matrix`` select
    ``"scalar"`` or ``"modal_amor"``. Scalar-law blocks are rebuilt in every solve, so no
    derived state survives between solves.
    """

    def __init__(
        self,
        C_yarn,
        C_matrix,
        params: Chen2021HostParams,
        *,
        split_yarn: str = "scalar",
        split_matrix: str = "scalar",
        max_iter: int = _NEWTON_MAX_ITER,
        residual_tol: float | None = None,
        scratch_voxels: int | None = None,
    ):
        """``scratch_voxels`` allocates the block scratch (:meth:`allocate_scratch`) before the
        constituent laws upload their stiffness, so a caller can have every field allocated
        before the first kernel launch; ``None`` leaves it to the first :meth:`solve`."""
        c_y = np.ascontiguousarray(C_yarn, dtype=np.float64)
        c_m = np.ascontiguousarray(C_matrix, dtype=np.float64)
        if c_y.shape != (3, 3, 3, 3) or c_m.shape != (3, 3, 3, 3):
            raise ValueError("C_yarn / C_matrix must be (3, 3, 3, 3) tensors")
        self._blocks: LocalCZMDeviceBlocks | None = None
        self._blocks_capacity = 0
        if scratch_voxels is not None:
            laws = {"scalar": ScalarConstituentLaw, "modal_amor": ModalAmorConstituentLaw}
            if split_yarn not in laws or split_matrix not in laws:
                raise ValueError(f"unknown constituent split; expected one of {CONSTITUENT_SPLITS}")
            state_dependent = laws[split_yarn].state_dependent or laws[split_matrix].state_dependent
            self._allocate_blocks(1 if state_dependent else int(scratch_voxels))
        self.law_y = constituent_law(c_y, split_yarn)
        self.law_m = constituent_law(c_m, split_matrix)
        self.split_yarn = str(split_yarn)
        self.split_matrix = str(split_matrix)
        self.params = params
        self.scale = float(min(params.t0n, params.t0t))
        self.res_scale = max(self.scale, 1.0)
        self.residual_tol = (
            1.0e-10 * self.res_scale if residual_tol is None else float(residual_tol)
        )
        self.max_iter = int(max_iter)

    @property
    def rebuilds_blocks_per_iteration(self) -> bool:
        """``True`` iff a constituent law is strain dependent (the split path)."""
        return bool(self.law_y.state_dependent or self.law_m.state_dependent)

    def allocate_scratch(self, n_voxels: int) -> None:
        """Allocate the block scratch for records of up to ``n_voxels`` points now.

        :meth:`solve` allocates it on first use otherwise. Calling this before the first kernel
        launch keeps every field of a run allocated up front. It launches no kernel, and a
        later solve on a record of at most ``n_voxels`` points reuses this scratch.
        """
        self._allocate_blocks(1 if self.rebuilds_blocks_per_iteration else int(n_voxels))

    def _allocate_blocks(self, cap: int) -> None:
        if self._blocks is None or cap > self._blocks_capacity:
            self._blocks = allocate_device_blocks(cap)
            self._blocks_capacity = cap

    def _scratch(self, inputs) -> LocalCZMDeviceBlocks:
        """Scalar-law block scratch sized to the record; a 1-voxel placeholder under a split law."""
        self.allocate_scratch(int(inputs.a_gamma.shape[0]))
        return self._blocks

    def set_constituent_degradation(self, n_voxels: int, inputs, g_yarn, g_matrix) -> None:
        """Upload ``g_a(d)``; the next :meth:`solve` reads them as they are."""
        upload_constituent_degradation(inputs, g_yarn, g_matrix, int(n_voxels))

    def solve(
        self,
        n_voxels: int,
        eps_bar: ti.Field,
        inputs,
        out: LocalCZMDeviceState,
        *,
        use_q_cache: bool | None = None,
        return_tangent: bool = True,
        drive_derivative: bool = False,
        max_iter: int | None = None,
    ) -> None:
        """Launch the Newton kernel and, if requested, the tangent kernel.

        ``use_q_cache``: ``True``/``False`` force the warm start (host sync); ``None`` evaluates
        ``any(|q_cache| > 0)`` on device. ``drive_derivative`` also exports ``d/dd`` of the
        recovered drive (inert with zero slopes).
        """
        p = self.params
        it = self.max_iter if max_iter is None else int(max_iter)
        blocks = self._scratch(inputs)
        if not self.rebuilds_blocks_per_iteration:
            _scalar_q_blocks_kernel(int(n_voxels), inputs, self.law_y, self.law_m, blocks)
            _scalar_eps_blocks_kernel(int(n_voxels), inputs, self.law_y, self.law_m, blocks)
        if use_q_cache is None:
            _q_cache_flag_kernel(int(n_voxels), inputs)
        else:
            inputs.q_cache_flag[None] = int(bool(use_q_cache))
        _newton_kernel(
            int(n_voxels),
            eps_bar,
            inputs,
            self.law_y,
            self.law_m,
            blocks,
            out,
            float(p.K_n),
            float(p.K_t),
            float(p.s0n),
            float(p.s0t),
            float(p.eta),
            float(self.residual_tol),
            float(self.res_scale),
            it,
            int(_LS_MAX),
        )
        law = (float(p.K_n), float(p.K_t), float(p.s0n), float(p.s0t), float(p.eta))
        if drive_derivative:
            # Before any early return: callers skipping the tangent may still want this.
            _drive_derivative_kernel(
                int(n_voxels), eps_bar, inputs, self.law_y, self.law_m, out, *law
            )
        if not return_tangent:
            return
        if self.rebuilds_blocks_per_iteration:
            _tangent_split_kernel(int(n_voxels), eps_bar, inputs, self.law_y, self.law_m, out, *law)
        else:
            _tangent_kernel(int(n_voxels), inputs, blocks, out, *law)

    def schur_sensitivity(
        self,
        n_voxels: int,
        eps_bar: ti.Field,
        inputs,
        out: LocalCZMDeviceState,
        sens: LocalCZMSchurSensitivity,
        *,
        strict: bool = True,
    ) -> LocalCZMSchurSensitivity:
        """Export ``dsigma_bar/dd`` and ``dH_a/deps_bar`` at the converged ``q_l`` (no re-solve).

        Call after :meth:`solve` with the same inputs. ``strict`` raises if any voxel failed.
        """
        p = self.params
        _schur_local_sensitivity_kernel(
            int(n_voxels),
            eps_bar,
            inputs,
            self.law_y,
            self.law_m,
            out,
            sens,
            float(p.K_n),
            float(p.K_t),
            float(p.s0n),
            float(p.s0t),
            float(p.eta),
        )
        if strict:
            bad = sens.failure_count()
            if bad:
                raise RuntimeError(
                    f"local CZM Schur sensitivity unavailable on {bad} of "
                    f"{int(n_voxels)} voxels (non-converged local solve, singular "
                    "g_q, or non-finite derivative); the reduced Schur route must "
                    "fail closed rather than read the zeros as a derivative"
                )
        return sens

    @staticmethod
    def accumulate_stats(n_voxels: int, out: LocalCZMDeviceState, stats: LocalCZMDeviceStats):
        """Fold the last solve's ``status`` / residuals into ``stats`` (no host sync)."""
        _accumulate_stats_kernel(int(n_voxels), out, stats.red, stats.stats)


__all__ = [
    "STATS_ABNORMAL_VOXELS",
    "STATS_LAST_ABNORMAL",
    "STATS_LAST_NONCONVERGED",
    "STATS_MAX_KINEMATICS",
    "STATS_MAX_TRACTION",
    "STATS_NONCONVERGED_SOLVES",
    "STATS_NONCONVERGED_VOXELS",
    "STATS_SIZE",
    "STATS_SOLVES",
    "STATS_VOXELS",
    "STATUS_CONVERGED",
    "STATUS_NONFINITE",
    "STATUS_NOT_CONVERGED",
    "STATUS_SINGULAR_JACOBIAN",
    "STATUS_SINGULAR_TANGENT",
    "LocalCZMDeviceBlocks",
    "LocalCZMDeviceInputs",
    "LocalCZMDeviceResult",
    "LocalCZMDeviceSolver",
    "LocalCZMDeviceState",
    "LocalCZMDeviceStats",
    "LocalCZMSchurSensitivity",
    "ModalAmorConstituentLaw",
    "ScalarConstituentLaw",
    "allocate_device_blocks",
    "allocate_device_inputs",
    "allocate_device_state",
    "allocate_device_stats",
    "allocate_schur_sensitivity",
    "constituent_law",
    "fill_device_input_defaults",
    "pull_device_result",
    "read_device_stats",
    "upload_constituent_degradation",
    "upload_degradation_slopes",
    "upload_device_inputs",
    "upload_strain",
]
