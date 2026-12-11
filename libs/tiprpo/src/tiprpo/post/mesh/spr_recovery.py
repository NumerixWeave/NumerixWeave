"""Superconvergent Patch Recovery (SPR): Gauss-point scalars → nodal values on Taichi.

:class:`SPRRecovery` fills ``nodal_out`` from ``gp_scalar`` with the :class:`SPRMethod`
selected; all working fields are ``ti.f32``.

The normal-equation methods (``NE``, ``LINEAR_NE``, ``LINEAR_NE_UNWEIGHTED`` and ``ZZ``)
solve each patch's regularised normal equations with an f32 Cholesky factorisation. The
solver is chosen when the kernel is compiled (:func:`cholesky_path`): NW_Engine's native
``cholesky_factor`` and ``cholesky_solve`` for a qualified (dtype, backend) pair, else the
hand-written reference in each kernel. The qualified set is empty, so the reference is the
default everywhere; differentiated kernels always use the reference. A kernel keeps the
path it was compiled with.

The reference marks a patch failed when a diagonal value of the factorisation is at or
below 1e-30 or not finite, and clamps that pivot to 1e-30 to finish the factorisation. The
native factor is given ``diag_tol=1e-30``, so a pivot the reference would clamp makes the
native status a failure and the success flag is taken from that status. A failed
(ill-posed) patch therefore gets the method's fallback value on both paths; on the native
path its factor and solution are zero, where the reference computes a clamped solve that
the success flag then discards. On successful patches the two paths agree to f32 rounding
scaled by the patch's condition number, not bitwise. ``WLS_QR`` has no native path.
"""

from __future__ import annotations

import warnings
from enum import Enum

import numpy as np
import taichi as ti

from ... import _nw_engine

CHOLESKY_FACTOR = "solvers.cholesky_factor"
CHOLESKY_SOLVE = "solvers.cholesky_solve"

# (operation, dtype, backend) triples, each added only with measured qualification evidence.
QUALIFIED = frozenset()


def cholesky_path() -> str:
    """``"native"`` or ``"reference"`` for the f32 patch Cholesky solves of the kernel being
    compiled; native only when both the factor and the solve are selected."""
    arch = _nw_engine.current_arch_name()
    differentiated = _nw_engine.compiling_differentiated_kernel()
    paths = {
        _nw_engine.select_path(
            operation,
            QUALIFIED,
            dtype=str(ti.f32),
            arch=arch,
            differentiated=differentiated,
        )
        for operation in (CHOLESKY_FACTOR, CHOLESKY_SOLVE)
    }
    return _nw_engine.NATIVE if paths == {_nw_engine.NATIVE} else _nw_engine.REFERENCE


class SPRMethod(Enum):
    """SPR variants: weighted normal equations (``NE``, recommended), linear NE
    (weighted / unweighted), weighted LS via QR (``WLS_QR``, known bugs) and
    Zienkiewicz-Zhu element fits (``ZZ``).
    """

    NE = "ne"
    LINEAR_NE = "linear_ne"
    LINEAR_NE_UNWEIGHTED = "linear_ne_unweighted"
    WLS_QR = "wls"
    ZZ = "zz"

    @classmethod
    def from_string(cls, s: str) -> SPRMethod:
        """Parse a method name; ``lin_ne_unweighted`` is accepted as an alias."""
        s_lower = s.lower().strip()
        name_map = {
            "ne": cls.NE,
            "linear_ne": cls.LINEAR_NE,
            "lin_ne_unweighted": cls.LINEAR_NE_UNWEIGHTED,
            "linear_ne_unweighted": cls.LINEAR_NE_UNWEIGHTED,
            "wls": cls.WLS_QR,
            "zz": cls.ZZ,
        }
        if s_lower in name_map:
            return name_map[s_lower]
        raise ValueError(f"Unknown SPR method: '{s}'. Valid options: {list(name_map.keys())}")


@ti.data_oriented
class SPRRecovery:
    """GP-to-nodal recovery by SPR, composed into :class:`VTUAssembler`.

    Args:
        SPR_order: ``"Linear"`` (4 coefficients) or ``"Quadratic"`` (10).
        K_R: ZZ support radius as a multiple of the element size.
        MIN_ROWS_FACTOR: Minimum fit rows as a multiple of the coefficient count.
        BLEND_C: Blend constant between the LS fit and the patch average.
        node_ptr, patch_elems: CSR node patches (``node_ptr`` has ``Np + 1`` entries).
        ele_ptr, ele_patch: CSR element patches (``Ne + 1`` entries).
        node_inc_ptr, node_inc_elems: CSR 1-ring incident elements per node.
        Ng: Shape-function values at the Gauss points, ``(nGP, nv)``.
    """

    def __init__(
        self,
        Np: int,
        Ne: int,
        nv: int,
        nGP: int,
        SPR_order: str,
        SPR_Method: str | SPRMethod,
        K_R: float,
        MIN_ROWS_FACTOR: int,
        BLEND_C: float,
        conn: np.ndarray,
        X0: np.ndarray,
        node_ptr: np.ndarray,
        patch_elems: np.ndarray,
        ele_ptr: np.ndarray,
        ele_patch: np.ndarray,
        node_inc_ptr: np.ndarray,
        node_inc_elems: np.ndarray,
        Ng: np.ndarray,
    ) -> None:
        self.Np = Np
        self.Ne = Ne
        self.nv = nv
        self.nGP = nGP
        self.K_R = K_R
        self.MIN_ROWS_FACTOR = MIN_ROWS_FACTOR
        self.BLEND_C = BLEND_C
        self.EPS = 1e-8
        self.P_EXP = 1.0
        self.max_pathc_gp = 324

        if isinstance(SPR_Method, str):
            self.spr_method = SPRMethod.from_string(SPR_Method)
        else:
            self.spr_method = SPR_Method

        self.SPR_order = SPR_order
        if SPR_order not in ("Linear", "Quadratic"):
            raise ValueError(f"Unsupported SPR_order: {SPR_order}")
        self.NCOEF = 4 if SPR_order == "Linear" else 10

        self.v_type = ti.types.vector(self.NCOEF, ti.f32)
        self.vec3 = ti.types.vector(3, ti.f32)
        self.nvMat = ti.types.matrix(nv, 3, ti.f32)
        self.nvxnvMat = ti.types.matrix(self.NCOEF, self.NCOEF, ti.f32)

        self.A = ti.field(dtype=ti.f32, shape=(self.max_pathc_gp, self.NCOEF))
        self.b = ti.field(dtype=ti.f32, shape=(self.max_pathc_gp))
        self.w = ti.field(dtype=ti.f32, shape=(self.max_pathc_gp))
        self.N = ti.field(dtype=ti.f32, shape=())
        self.G = ti.field(dtype=ti.f32, shape=(self.NCOEF, self.NCOEF))
        self.r = ti.field(dtype=ti.f32, shape=(self.NCOEF))

        self.TiConn = ti.field(dtype=ti.i32, shape=(Ne, nv))
        self.Ticurr = ti.field(dtype=ti.f32, shape=(Np, 3))
        self.node_ptr = ti.field(dtype=ti.i32, shape=(Np + 1))
        self.patch_elems = ti.field(dtype=ti.i32, shape=(patch_elems.size))
        self.h_scale = ti.field(dtype=ti.f32, shape=(Np,))

        self.N_g = ti.Matrix.field(nGP, nv, dtype=ti.f32, shape=())
        self.gp_scalar = ti.field(dtype=ti.f32, shape=(Ne, nGP))
        self.gp_xyz = ti.Vector.field(3, dtype=ti.f32, shape=(Ne, nGP))
        self.nodal_out = ti.field(dtype=ti.f32, shape=(Np,))
        self.cell_out = ti.field(dtype=ti.f32, shape=(Ne,))

        self.first_bad = ti.field(dtype=ti.i32, shape=())
        self.bad_count = ti.field(dtype=ti.i32, shape=())

        self.ele_ptr = ti.field(dtype=ti.i32, shape=(Ne + 1))
        self.ele_patch = ti.field(dtype=ti.i32, shape=(ele_patch.size))
        self.beta_e = ti.Matrix.field(self.NCOEF, 1, dtype=ti.f32, shape=(Ne,))
        self.xc_e = ti.Vector.field(3, dtype=ti.f32, shape=(Ne,))
        self.he_e = ti.field(dtype=ti.f32, shape=(Ne,))
        self.node_inc_ptr = ti.field(dtype=ti.i32, shape=(Np + 1))
        self.node_inc_elems = ti.field(dtype=ti.i32, shape=(node_inc_elems.size))

        self.TiConn.from_numpy(conn.astype(np.int32))
        self.Ticurr.from_numpy(X0.astype(np.float32))
        self.node_ptr.from_numpy(node_ptr)
        self.patch_elems.from_numpy(patch_elems)
        self.N_g.from_numpy(Ng.astype(np.float32))
        self.ele_ptr.from_numpy(ele_ptr)
        self.ele_patch.from_numpy(ele_patch)
        self.node_inc_ptr.from_numpy(node_inc_ptr)
        self.node_inc_elems.from_numpy(node_inc_elems)

        self.evaluate_GP_global_coords()
        self.compute_h_scale_ti()

        if SPR_order == "Linear":
            self.basis_func = self.basis_linear
        else:
            self.basis_func = self.basis_quadratic

        self._spr_method_map = {
            SPRMethod.NE: self.spr_scalar_component_ne,
            SPRMethod.LINEAR_NE: self.spr_linear_ne,
            SPRMethod.LINEAR_NE_UNWEIGHTED: self.spr_linear_ne_unweighted,
            SPRMethod.WLS_QR: self.spr_scalar_component_wls,
            SPRMethod.ZZ: self.ZZ_apply,
        }
        self.SPR = self._spr_method_map[self.spr_method]

        if self.spr_method == SPRMethod.WLS_QR:
            warnings.warn(
                "Using WLS_QR SPR method - this method has known bugs and should be used with caution",
                UserWarning,
                stacklevel=2,
            )

    def recover(self) -> None:
        """Run the selected SPR method (fills ``nodal_out``)."""
        self.SPR()

    def spr_dispatch(self) -> None:
        """Alias for ``recover``."""
        self.recover()

    def prep_reference_geometry(self, X0: np.ndarray) -> None:
        """Push reference coords into Taichi fields and recompute GP positions."""
        self.Ticurr.from_numpy(X0.astype(np.float32))
        self.evaluate_GP_global_coords()
        self.compute_h_scale_ti()

    @ti.kernel
    def evaluate_GP_global_coords(self):
        for e in range(self.Ne):
            Xe = ti.Matrix.rows(
                [
                    [
                        self.Ticurr[self.TiConn[e, i], 0],
                        self.Ticurr[self.TiConn[e, i], 1],
                        self.Ticurr[self.TiConn[e, i], 2],
                    ]
                    for i in range(self.nv)
                ]
            )
            gp_loc = self.N_g[None] @ Xe
            for g in range(self.nGP):
                self.gp_xyz[e, g] = ti.Vector([gp_loc[g, 0], gp_loc[g, 1], gp_loc[g, 2]])

    @ti.kernel
    def inspect_nodal_out(self):
        self.first_bad[None] = self.Np
        self.bad_count[None] = 0
        for i in range(self.Np):
            v = self.nodal_out[i]
            bad = ti.math.isinf(v) or ti.math.isnan(v)
            ti.atomic_add(self.bad_count[None], ti.cast(bad, ti.i32))
            ti.atomic_min(self.first_bad[None], ti.select(bad, i, self.Np))
        self.first_bad[None] = ti.select(self.bad_count[None] > 0, self.first_bad[None], -1)

    @ti.kernel
    def compute_h_scale_ti(self):
        for i in range(self.Np):
            xi0 = ti.Vector([self.Ticurr[i, 0], self.Ticurr[i, 1], self.Ticurr[i, 2]])
            d1 = 1e30
            d2 = 1e30
            s = 0.0
            c = 0
            low = self.node_ptr[i]
            high = self.node_ptr[i + 1]
            for k in range(low, high):
                e = self.patch_elems[k]
                for a in range(self.nv):
                    j = self.TiConn[e, a]
                    xj = ti.Vector([self.Ticurr[j, 0], self.Ticurr[j, 1], self.Ticurr[j, 2]])
                    d = (xj - xi0).norm()
                    valid = (j != i) and (d > 1e-12)
                    s += ti.select(valid, d, 0.0)
                    c += ti.cast(valid, ti.i32)
                    replace_first = valid and d < d1
                    replace_second = valid and (not replace_first) and d < d2
                    d2 = ti.select(replace_first, d1, ti.select(replace_second, d, d2))
                    d1 = ti.select(replace_first, d, d1)
            has_neighbors = c > 0
            mean_d = s / ti.max(c, 1)
            candidate = ti.select(d2 > 1e20, d1, 0.5 * (d1 + d2))
            candidate = ti.min(ti.max(candidate, 0.25 * mean_d), 2.0 * mean_d)
            self.h_scale[i] = ti.select(has_neighbors, ti.max(candidate, 1e-6), 1.0)

    @ti.kernel
    def patch_stats(self):
        max_rows = 0
        min_rows = 1 << 30
        sum_rows = 0
        for i in range(self.Np):
            low, high = self.node_ptr[i], self.node_ptr[i + 1]
            rows = (high - low) * self.nGP
            max_rows = ti.max(max_rows, rows)
            min_rows = ti.min(min_rows, rows)
            sum_rows += rows
        self.cell_out[0] = ti.cast(max_rows, ti.f32)
        self.cell_out[1] = ti.cast(min_rows, ti.f32)
        self.cell_out[2] = ti.cast(sum_rows / ti.max(1, self.Np), ti.f32)

    @ti.kernel
    def average_nodal_to_cell(self):
        for e in range(self.Ne):
            s = 0.0
            for a in range(self.nv):
                s += self.nodal_out[self.TiConn[e, a]]
            self.cell_out[e] = s / self.nv

    @ti.func
    def basis_linear(self, x):
        v = self.v_type(0.0)
        v[0] = 1.0
        v[1] = x[0]
        v[2] = x[1]
        v[3] = x[2]
        return v

    @ti.func
    def basis_quadratic(self, x):
        v = self.v_type(0.0)
        x0, x1, x2 = x[0], x[1], x[2]
        v[0] = 1.0
        v[1] = x0
        v[2] = x1
        v[3] = x2
        v[4] = x0 * x0
        v[5] = x1 * x1
        v[6] = x2 * x2
        v[7] = x0 * x1
        v[8] = x1 * x2
        v[9] = x2 * x0
        return v

    @ti.func
    def safe_pow_pos(self, x):
        return ti.pow(ti.max(x, 0.0), self.P_EXP)

    def ZZ_apply(self):
        self.compute_element_centers_and_scales()
        self.spr_zz_build_element_fits()
        self.spr_zz_element_to_nodal()

    @ti.kernel
    def compute_element_centers_and_scales(self):
        for e in range(self.Ne):
            c = ti.Vector([0.0, 0.0, 0.0])
            hmax = 0.0
            for a in range(self.nv):
                i = self.TiConn[e, a]
                xa = ti.Vector([self.Ticurr[i, 0], self.Ticurr[i, 1], self.Ticurr[i, 2]])
                c += xa
            c *= 1.0 / ti.cast(self.nv, ti.f32)
            for a in range(self.nv):
                i = self.TiConn[e, a]
                xa = ti.Vector([self.Ticurr[i, 0], self.Ticurr[i, 1], self.Ticurr[i, 2]])
                hmax = ti.max(hmax, (xa - c).norm())
            self.xc_e[e] = c
            self.he_e[e] = ti.max(hmax, 1e-6)

    @ti.kernel
    def spr_zz_element_to_nodal(self):
        for i in range(self.Np):
            xi = ti.Vector([self.Ticurr[i, 0], self.Ticurr[i, 1], self.Ticurr[i, 2]])
            num = 0.0
            den = 0.0
            s = self.node_inc_ptr[i]
            t = self.node_inc_ptr[i + 1]
            for k in range(s, t):
                e = self.node_inc_elems[k]
                xc = self.xc_e[e]
                h = ti.select(self.he_e[e] <= 0, 1.0, self.he_e[e])
                R = self.K_R * h + self.EPS
                rho = (xi - xc).norm() / R
                tt = ti.max(1.0 - rho, 0.0)
                tt2 = tt * tt
                w = (tt2 * tt2) * (1.0 + 4.0 * rho)
                u = (xi - xc) / h
                a = self.basis_func(u)
                val = 0.0
                for p in ti.static(range(self.NCOEF)):
                    val += a[p] * self.beta_e[e][p, 0]
                num += w * val
                den += w
            self.nodal_out[i] = num / (den + 1e-30)

    @ti.kernel
    def spr_zz_build_element_fits(self):
        for e in range(self.Ne):
            xc = self.xc_e[e]
            h = ti.select(self.he_e[e] <= 0, 1.0, self.he_e[e])
            R = self.K_R * h + self.EPS
            wy, ww = 0.0, 0.0
            rows = 0
            G = ti.Matrix.zero(ti.f32, self.NCOEF, self.NCOEF)
            r = ti.Vector.zero(ti.f32, self.NCOEF)
            s = ti.Vector.zero(ti.f32, self.NCOEF)
            low = self.ele_ptr[e]
            high = self.ele_ptr[e + 1]
            for kk in range(low, high):
                ep = self.ele_patch[kk]
                for g in ti.static(range(self.nGP)):
                    xg = self.gp_xyz[ep, g]
                    rho = (xg - xc).norm() / R
                    t = ti.max(1.0 - rho, 0.0)
                    t2 = t * t
                    wi = (t2 * t2) * (1.0 + 4.0 * rho)
                    wi = ti.min(ti.max(wi, 0.0), 1e8)
                    y = self.gp_scalar[ep, g]
                    y_good = not (ti.math.isinf(y) or ti.math.isnan(y))
                    wi = ti.select(y_good, wi, 0.0)
                    y = ti.select(y_good, y, 0.0)
                    u = (xg - xc) / h
                    a = self.basis_func(u)
                    for p in ti.static(range(self.NCOEF)):
                        s[p] += wi * a[p] * a[p]
                    for p in ti.static(range(self.NCOEF)):
                        apw = wi * a[p]
                        r[p] += apw * y
                        for q in ti.static(range(self.NCOEF)):
                            G[p, q] += apw * a[q]
                    wy += wi * y
                    ww += wi
                    rows += ti.cast(y_good and rho < 1.0, ti.i32)
            inv_sqrt = ti.Vector.zero(ti.f32, self.NCOEF)
            for p in ti.static(range(self.NCOEF)):
                inv_sqrt[p] = 1.0 / ti.sqrt(ti.max(s[p], 1e-30))
            for p in ti.static(range(self.NCOEF)):
                for q in ti.static(range(self.NCOEF)):
                    G[p, q] = G[p, q] * inv_sqrt[p] * inv_sqrt[q]
                r[p] = r[p] * inv_sqrt[p]
            tr = 0.0
            for p in ti.static(range(self.NCOEF)):
                tr += G[p, p]
            lam = 1e-8 * tr / ti.cast(self.NCOEF, ti.f32)
            for p in ti.static(range(self.NCOEF)):
                G[p, p] += lam
            good = ti.cast(1, ti.i32)
            beta_s = ti.Vector.zero(ti.f32, self.NCOEF)
            if ti.static(cholesky_path() == _nw_engine.NATIVE):
                factor = ti.nw.solvers.cholesky_factor(G, diag_tol=1e-30)
                beta_s = ti.nw.solvers.cholesky_solve(factor, r)
                good = ti.select(factor.status == ti.nw.solvers.STATUS_OK, 1, 0)
            else:
                L = ti.Matrix.zero(ti.f32, self.NCOEF, self.NCOEF)
                for j in ti.static(range(self.NCOEF)):
                    ssum = G[j, j]
                    for k2 in ti.static(range(j)):
                        ssum -= L[j, k2] * L[j, k2]
                    good &= ti.cast(
                        not (ssum <= 1e-30 or ti.math.isinf(ssum) or ti.math.isnan(ssum)), ti.i32
                    )
                    Ljj = ti.sqrt(ti.max(ssum, 1e-30))
                    L[j, j] = Ljj
                    invL = 1.0 / Ljj
                    for i2 in ti.static(range(j + 1, self.NCOEF)):
                        t = G[i2, j]
                        for k2 in ti.static(range(j)):
                            t -= L[i2, k2] * L[j, k2]
                        L[i2, j] = t * invL
                yv = ti.Vector.zero(ti.f32, self.NCOEF)
                for j in ti.static(range(self.NCOEF)):
                    ssum = r[j]
                    for k2 in ti.static(range(j)):
                        ssum -= L[j, k2] * yv[k2]
                    yv[j] = ssum / (L[j, j] + 1e-30)
                for jrev in ti.static(range(self.NCOEF)):
                    j = self.NCOEF - 1 - jrev
                    ssum = yv[j]
                    for k2 in range(j + 1, self.NCOEF):
                        ssum -= L[k2, j] * beta_s[k2]
                    beta_s[j] = ssum / (L[j, j] + 1e-30)
            beta = ti.Vector.zero(ti.f32, self.NCOEF)
            for p in ti.static(range(self.NCOEF)):
                beta[p] = beta_s[p] * inv_sqrt[p]
            fallback = ti.Vector.zero(ti.f32, self.NCOEF)
            fallback[0] = wy / (ww + 1e-30)
            beta = ti.select(good != 0, beta, fallback)
            for p in ti.static(range(self.NCOEF)):
                self.beta_e[e][p, 0] = beta[p]

    @ti.kernel
    def spr_scalar_component_ne(self):
        ti.loop_config(block_dim=256)
        for i in range(self.Np):
            xi = ti.Vector([self.Ticurr[i, 0], self.Ticurr[i, 1], self.Ticurr[i, 2]])
            h = ti.select(self.h_scale[i] <= 0, 1.0, self.h_scale[i])
            G = ti.Matrix.zero(ti.f32, self.NCOEF, self.NCOEF)
            r = ti.Vector.zero(ti.f32, self.NCOEF)
            s = ti.Vector.zero(ti.f32, self.NCOEF)
            wy_sum = 0.0
            w_sum = 0.0
            rows = 0
            low = self.node_ptr[i]
            high = self.node_ptr[i + 1]
            for k in range(low, high):
                e = self.patch_elems[k]
                for g in ti.static(range(self.nGP)):
                    xg = self.gp_xyz[e, g]
                    d = (xg - xi).norm()
                    denom = d / (h + self.EPS) + self.EPS
                    wi = 1.0 / self.safe_pow_pos(denom)
                    wi = ti.min(ti.max(wi, 1e-8), 1e8)
                    y = self.gp_scalar[e, g]
                    u = (xg - xi) / h
                    a = self.basis_func(u)
                    for p in ti.static(range(self.NCOEF)):
                        s[p] += wi * a[p] * a[p]
                    for p in ti.static(range(self.NCOEF)):
                        apw = wi * a[p]
                        r[p] += apw * y
                        for q in ti.static(range(self.NCOEF)):
                            G[p, q] += apw * a[q]
                    wy_sum += wi * y
                    w_sum += wi
                    rows += 1
            inv_sqrt = ti.Vector.zero(ti.f32, self.NCOEF)
            for p in ti.static(range(self.NCOEF)):
                inv_sqrt[p] = 1.0 / ti.sqrt(ti.max(s[p], 1e-30))
            for p in ti.static(range(self.NCOEF)):
                for q in ti.static(range(self.NCOEF)):
                    G[p, q] = G[p, q] * inv_sqrt[p] * inv_sqrt[q]
                r[p] = r[p] * inv_sqrt[p]
            tr = 0.0
            for p in ti.static(range(self.NCOEF)):
                tr += G[p, p]
            lam = 1e-8 * tr / ti.cast(self.NCOEF, ti.f32)
            for p in ti.static(range(self.NCOEF)):
                G[p, p] += lam
            good = ti.cast(1, ti.i32)
            beta_scaled = ti.Vector.zero(ti.f32, self.NCOEF)
            if ti.static(cholesky_path() == _nw_engine.NATIVE):
                factor = ti.nw.solvers.cholesky_factor(G, diag_tol=1e-30)
                beta_scaled = ti.nw.solvers.cholesky_solve(factor, r)
                good = ti.select(factor.status == ti.nw.solvers.STATUS_OK, 1, 0)
            else:
                L = ti.Matrix.zero(ti.f32, self.NCOEF, self.NCOEF)
                for j in ti.static(range(self.NCOEF)):
                    ssum = G[j, j]
                    for k2 in ti.static(range(j)):
                        ssum -= L[j, k2] * L[j, k2]
                    good &= ti.cast(
                        not (ssum <= 1e-30 or ti.math.isinf(ssum) or ti.math.isnan(ssum)), ti.i32
                    )
                    Ljj = ti.sqrt(ti.max(ssum, 1e-30))
                    L[j, j] = Ljj
                    inv_Ljj = 1.0 / Ljj
                    for i2 in ti.static(range(j + 1, self.NCOEF)):
                        t = G[i2, j]
                        for k2 in ti.static(range(j)):
                            t -= L[i2, k2] * L[j, k2]
                        L[i2, j] = t * inv_Ljj
                yv = ti.Vector.zero(ti.f32, self.NCOEF)
                for j in ti.static(range(self.NCOEF)):
                    ssum = r[j]
                    for k2 in ti.static(range(j)):
                        ssum -= L[j, k2] * yv[k2]
                    yv[j] = ssum / (L[j, j] + 1e-30)
                for jrev in ti.static(range(self.NCOEF)):
                    j = self.NCOEF - 1 - jrev
                    ssum = yv[j]
                    for k2 in range(j + 1, self.NCOEF):
                        ssum -= L[k2, j] * beta_scaled[k2]
                    beta_scaled[j] = ssum / (L[j, j] + 1e-30)
            beta = ti.Vector.zero(ti.f32, self.NCOEF)
            for p in ti.static(range(self.NCOEF)):
                beta[p] = beta_scaled[p] * inv_sqrt[p]
            ai = self.basis_func(ti.Vector([0.0, 0.0, 0.0]))
            val = 0.0
            for p in ti.static(range(self.NCOEF)):
                val += ai[p] * beta[p]
            fit_is_usable = (rows >= self.NCOEF) and (w_sum > 0.0) and (good != 0)
            val_is_finite = not (ti.math.isinf(val) or ti.math.isnan(val))
            fallback = wy_sum / (w_sum + 1e-30)
            self.nodal_out[i] = ti.select(fit_is_usable and val_is_finite, val, fallback)

    @ti.kernel
    def spr_linear_ne(self):
        for i in range(self.Np):
            xi = ti.Vector([self.Ticurr[i, 0], self.Ticurr[i, 1], self.Ticurr[i, 2]])
            h = self.h_scale[i]
            h = ti.select(h <= 0, 1.0, h)
            G = ti.Matrix.zero(ti.f32, 4, 4)
            r = ti.Vector.zero(ti.f32, 4)
            rows = 0
            low, high = self.node_ptr[i], self.node_ptr[i + 1]
            for k in range(low, high):
                e = self.patch_elems[k]
                for g in ti.static(range(self.nGP)):
                    xg = self.gp_xyz[e, g]
                    u = (xg - xi) / h
                    a0, a1, a2, a3 = 1.0, u[0], u[1], u[2]
                    d = (xg - xi).norm()
                    wi = 1.0 / ti.pow(d / (h + self.EPS) + self.EPS, ti.f32(self.P_EXP))
                    wi = ti.min(ti.max(wi, 1e-8), 1e8)
                    y = self.gp_scalar[e, g]
                    r[0] += wi * a0 * y
                    r[1] += wi * a1 * y
                    r[2] += wi * a2 * y
                    r[3] += wi * a3 * y
                    G[0, 0] += wi * a0 * a0
                    G[0, 1] += wi * a0 * a1
                    G[0, 2] += wi * a0 * a2
                    G[0, 3] += wi * a0 * a3
                    G[1, 0] += wi * a1 * a0
                    G[1, 1] += wi * a1 * a1
                    G[1, 2] += wi * a1 * a2
                    G[1, 3] += wi * a1 * a3
                    G[2, 0] += wi * a2 * a0
                    G[2, 1] += wi * a2 * a1
                    G[2, 2] += wi * a2 * a2
                    G[2, 3] += wi * a2 * a3
                    G[3, 0] += wi * a3 * a0
                    G[3, 1] += wi * a3 * a1
                    G[3, 2] += wi * a3 * a2
                    G[3, 3] += wi * a3 * a3
                    rows += 1
            lam = 1e-10 * (G[0, 0] + G[1, 1] + G[2, 2] + G[3, 3]) * 0.25
            for p in ti.static(range(4)):
                G[p, p] += lam
            good = ti.cast(1, ti.i32)
            beta = ti.Vector.zero(ti.f32, 4)
            if ti.static(cholesky_path() == _nw_engine.NATIVE):
                factor = ti.nw.solvers.cholesky_factor(G, diag_tol=1e-30)
                beta = ti.nw.solvers.cholesky_solve(factor, r)
                good = ti.select(factor.status == ti.nw.solvers.STATUS_OK, 1, 0)
            else:
                L = ti.Matrix.zero(ti.f32, 4, 4)
                for j in ti.static(range(4)):
                    ssum = G[j, j]
                    for k2 in range(j):
                        ssum -= L[j, k2] * L[j, k2]
                    good &= ti.cast(
                        not (ssum <= 1e-30 or ti.math.isinf(ssum) or ti.math.isnan(ssum)), ti.i32
                    )
                    Ljj = ti.sqrt(ti.max(ssum, 1e-30))
                    L[j, j] = Ljj
                    invL = 1.0 / Ljj
                    for i2 in range(j + 1, 4):
                        t = G[i2, j]
                        for k2 in range(j):
                            t -= L[i2, k2] * L[j, k2]
                        L[i2, j] = t * invL
                yv = ti.Vector.zero(ti.f32, 4)
                for j in ti.static(range(4)):
                    ssum = r[j]
                    for k2 in range(j):
                        ssum -= L[j, k2] * yv[k2]
                    yv[j] = ssum / (L[j, j] + 1e-30)
                for jrev in ti.static(range(4)):
                    j = 3 - jrev
                    ssum = yv[j]
                    for k2 in range(j + 1, 4):
                        ssum -= L[k2, j] * beta[k2]
                    beta[j] = ssum / (L[j, j] + 1e-30)
            self.nodal_out[i] = ti.select((rows >= 4) and (good != 0), beta[0], 0.0)

    @ti.kernel
    def spr_linear_ne_unweighted(self):
        for i in range(self.Np):
            xi = ti.Vector([self.Ticurr[i, 0], self.Ticurr[i, 1], self.Ticurr[i, 2]])
            h = ti.select(self.h_scale[i] <= 0, 1.0, self.h_scale[i])
            G = ti.Matrix.zero(ti.f32, 4, 4)
            r = ti.Vector.zero(ti.f32, 4)
            rows = 0
            low, high = self.node_ptr[i], self.node_ptr[i + 1]
            for k in range(low, high):
                e = self.patch_elems[k]
                for g in ti.static(range(self.nGP)):
                    xg = self.gp_xyz[e, g]
                    u = (xg - xi) / h
                    a0, a1, a2, a3 = 1.0, u[0], u[1], u[2]
                    y = self.gp_scalar[e, g]
                    r[0] += a0 * y
                    r[1] += a1 * y
                    r[2] += a2 * y
                    r[3] += a3 * y
                    G[0, 0] += a0 * a0
                    G[0, 1] += a0 * a1
                    G[0, 2] += a0 * a2
                    G[0, 3] += a0 * a3
                    G[1, 0] += a1 * a0
                    G[1, 1] += a1 * a1
                    G[1, 2] += a1 * a2
                    G[1, 3] += a1 * a3
                    G[2, 0] += a2 * a0
                    G[2, 1] += a2 * a1
                    G[2, 2] += a2 * a2
                    G[2, 3] += a2 * a3
                    G[3, 0] += a3 * a0
                    G[3, 1] += a3 * a1
                    G[3, 2] += a3 * a2
                    G[3, 3] += a3 * a3
                    rows += 1
            lam = 1e-10 * (G[0, 0] + G[1, 1] + G[2, 2] + G[3, 3]) * 0.25
            for p in ti.static(range(4)):
                G[p, p] += lam
            good = ti.cast(1, ti.i32)
            beta = ti.Vector.zero(ti.f32, 4)
            if ti.static(cholesky_path() == _nw_engine.NATIVE):
                factor = ti.nw.solvers.cholesky_factor(G, diag_tol=1e-30)
                beta = ti.nw.solvers.cholesky_solve(factor, r)
                good = ti.select(factor.status == ti.nw.solvers.STATUS_OK, 1, 0)
            else:
                L = ti.Matrix.zero(ti.f32, 4, 4)
                for j in ti.static(range(4)):
                    ssum = G[j, j]
                    for k2 in range(j):
                        ssum -= L[j, k2] * L[j, k2]
                    good &= ti.cast(
                        not (ssum <= 1e-30 or ti.math.isnan(ssum) or ti.math.isinf(ssum)), ti.i32
                    )
                    Ljj = ti.sqrt(ti.max(ssum, 1e-30))
                    L[j, j] = Ljj
                    invL = 1.0 / Ljj
                    for i2 in range(j + 1, 4):
                        t = G[i2, j]
                        for k2 in range(j):
                            t -= L[i2, k2] * L[j, k2]
                        L[i2, j] = t * invL
                yv = ti.Vector.zero(ti.f32, 4)
                for j in ti.static(range(4)):
                    ssum = r[j]
                    for k2 in range(j):
                        ssum -= L[j, k2] * yv[k2]
                    yv[j] = ssum / (L[j, j] + 1e-30)
                for jrev in ti.static(range(4)):
                    j = 3 - jrev
                    ssum = yv[j]
                    for k2 in range(j + 1, 4):
                        ssum -= L[k2, j] * beta[k2]
                    beta[j] = ssum / (L[j, j] + 1e-30)
            self.nodal_out[i] = ti.select((rows >= 4) and (good != 0), beta[0], 0.0)

    @ti.kernel
    def spr_scalar_component_wls(self):
        for i in range(self.Ticurr.shape[0]):
            self.N[None] = 0.0
            rows = 0
            xi = self.vec3([self.Ticurr[i, 0], self.Ticurr[i, 1], self.Ticurr[i, 2]])
            h = ti.select(self.h_scale[i] <= 0, 1.0, self.h_scale[i])
            wy_sum = 0.0
            w_sum = 0.0
            start = self.node_ptr[i]
            end = self.node_ptr[i + 1]
            for k in range(start, end):
                e = self.patch_elems[k]
                for g in range(self.nGP):
                    xg = self.gp_xyz[e, g]
                    d = (xg - xi).norm()
                    d_normalized = d / (h + self.EPS) + self.EPS
                    wi = 1.0 / (d_normalized * d_normalized)
                    wi = ti.min(ti.max(wi, 1e-8), 1e8)
                    s = ti.sqrt(wi)
                    u = (xg - xi) / h
                    a_vec = self.basis_func(u)
                    take = rows < self.max_pathc_gp
                    slot = ti.min(rows, self.max_pathc_gp - 1)
                    for p in range(self.NCOEF):
                        self.A[slot, p] = ti.select(take, s * a_vec[p], self.A[slot, p])
                    self.b[slot] = ti.select(take, s * self.gp_scalar[e, g], self.b[slot])
                    rows += ti.cast(take, ti.i32)
                    wy_sum += wi * self.gp_scalar[e, g]
                    w_sum += wi
            col_norm = ti.Vector([0.0 for _ in range(self.NCOEF)])
            for j in range(self.NCOEF):
                nj = 0.0
                for r in range(rows):
                    nj += self.A[r, j] * self.A[r, j]
                nj = ti.sqrt(ti.max(nj, 1e-30))
                col_norm[j] = nj
                inv = 1.0 / nj
                for r in range(rows):
                    self.A[r, j] *= inv
            for r in range(rows):
                self.b[r] = self.b[r]
                self.N[None] = rows
            Rloc = self.nvxnvMat(0.0)
            for j in range(self.NCOEF):
                rjj = 0.0
                for r in range(rows):
                    rjj += self.A[r, j] * self.A[r, j]
                rjj = ti.sqrt(ti.max(rjj, 1e-30))
                Rloc[j, j] = rjj
                inv = 1.0 / rjj
                for r in range(rows):
                    self.A[r, j] *= inv
                for k in range(j + 1, self.NCOEF):
                    rjk = 0.0
                    for r in range(rows):
                        rjk += self.A[r, j] * self.A[r, k]
                    Rloc[j, k] = rjk
                    for r in range(rows):
                        self.A[r, k] -= rjk * self.A[r, j]
            b_hat = self.v_type(0.0)
            for j in range(self.NCOEF):
                ssum = 0.0
                for r in range(rows):
                    ssum += self.A[r, j] * self.b[r]
                b_hat[j] = ssum
            beta = self.v_type(0.0)
            for jj in range(self.NCOEF):
                j = self.NCOEF - 1 - jj
                ssum = b_hat[j]
                for k in range(j + 1, self.NCOEF):
                    ssum -= Rloc[j, k] * beta[k]
                beta[j] = ssum / (Rloc[j, j] + 1e-30)
            for p in range(self.NCOEF):
                beta[p] /= col_norm[p] + 1e-30
            ai = self.basis_func(ti.Vector([0.0, 0.0, 0.0]))
            val = 0.0
            for p in range(self.NCOEF):
                val += ai[p] * beta[p]
            fallback = wy_sum / (w_sum + 1e-30)
            self.nodal_out[i] = ti.select(rows >= self.NCOEF, val, fallback)
