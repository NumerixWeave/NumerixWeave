"""Matrix-free Chebyshev-(block-)Jacobi smoother :class:`ChebyshevJacobi` (SPD, no inner products per apply).

Symmetric form ``M^-1 = R q(B) R`` with ``B = R A R`` and ``R = D^-1/2`` (scalar) or
the per-node block ``G_a^-1/2`` (vector, B = 3) -- symmetric for any real ``q``
(Adams et al., JCP 2003). The band is ``[rho beta, beta]`` with ``beta = inflate *
lambda_max``; an under-estimated ``lambda_max`` makes the polynomial diverge.
"""

import math

import numpy as np
import taichi as ti

from ..utils.eig3 import sym_eig3 as _robust_sym_eig3
from ..utils.eig3 import sym_invsqrt3_nw, use_native_eig3
from ..utils.snode_trees import OwnedFields
from .base import LayoutSpec, PreconditionerBase

# Relative + absolute floor for 1/sqrt(D): a bare ~1e-300 floor keeps 1/sqrt(d)
# finite but ~1e150, which overflows B = D^-1/2 A D^-1/2.
_DINV_EPS_REL = 1e-12
_DINV_EPS_ABS_BY_DTYPE: dict = {
    ti.f64: 1e-300,
    ti.f32: 1e-30,
}

_SUPPORTED_BLOCK_SIZES = (1, 3)

# Power 3x6 under-estimated lambda_max of a 3-D Laplacian-plus-mass operator by
# ~26 %, so a degree-20 polynomial returned ~-1.5e5 x the inverse on Nyquist-corner
# modes. Measured est/true on 96x96x16: power 3x6 0.747, power 3x24 0.949,
# Lanczos 10 0.960, Lanczos 20 0.997.
_DEFAULT_POWER_STEPS = 24
_DEFAULT_LANCZOS_STEPS = 20
_ESTIMATE_METHODS = ("power", "lanczos")


@ti.data_oriented
class ChebyshevJacobi(PreconditionerBase):
    """Fixed-count Chebyshev-(block-)Jacobi polynomial smoother, symmetric SPD.

    Args:
        A_apply: ``A_apply(out, v)`` computing ``out = A v`` for an SPD ``A``.
        diag: scalar layout -- the diagonal field ``D``; vector layout -- a
            ``ti.Matrix.field(B, B)`` of nodal blocks ``G_a`` (as
            :meth:`BSR3Operator.extract_block_diagonal` produces).
        estimate_method: ``"lanczos"`` (default) or ``"power"`` (default when
            ``power_steps`` is given); both give lower bounds of ``lambda_max``.
        inflate: safety factor on ``lambda_max``, in [1.1, 1.15]; ``alpha = rho * beta``.
        selection: flat scalar mask of size ``ndof`` (1 free, 0 Dirichlet); no
            correction is produced on constrained DOFs.

    ``apply(z, r)`` works on FLAT scalar fields of size ``ndof`` on both paths
    (DOF ``node * B + comp``); the block structure lives only in the R-scaling.
    """

    def __init__(
        self,
        layout: LayoutSpec,
        A_apply,
        diag: ti.template(),
        degree: int = 4,
        power_cycles: int = 3,
        power_steps: int | None = None,
        estimate_method: str | None = None,
        estimate_steps: int | None = None,
        inflate: float = 1.1,
        rho: float = 0.1,
        dtype=ti.f64,
        selection: ti.template() = None,
        eps_rel: float = 1e-10,
        eps_abs: float = 1e-30,
        seed: int = 0,
    ):
        if layout.kind == "scalar":
            if layout.ndim != 1:
                raise NotImplementedError(
                    f"ChebyshevJacobi scalar layouts must be 1-D; got ndim={layout.ndim}."
                )
            B = 1
        elif layout.kind == "vector":
            B = int(layout.vec_dim)
            if B not in _SUPPORTED_BLOCK_SIZES:
                raise NotImplementedError(
                    "ChebyshevJacobi vector layouts support vec_dim in "
                    f"{_SUPPORTED_BLOCK_SIZES}; got vec_dim={B}."
                )
        else:
            raise NotImplementedError(
                f"ChebyshevJacobi supports kind in {{scalar, vector}}; got kind={layout.kind!r}."
            )
        # The block kernels hard-code ti.f64 kernel args; the scalar path is dtype-generic.
        if dtype is not ti.f64 and layout.kind == "vector":
            raise TypeError(
                f"ChebyshevJacobi block (vector) path currently supports only ti.f64; got {dtype}."
            )
        if degree < 1:
            raise ValueError(f"degree must be >= 1, got {degree}")
        if not (1.0 <= inflate <= 1.2):
            raise ValueError(f"inflate should be in [1.1, 1.15]; got {inflate}")
        if not (0.0 < rho < 1.0):
            raise ValueError(f"rho must be in (0, 1); got {rho}")

        # Lanczos unless the caller named a power schedule (cheaper and tighter).
        if estimate_method is None:
            estimate_method = "power" if power_steps is not None else "lanczos"
        if estimate_method not in _ESTIMATE_METHODS:
            raise ValueError(
                f"estimate_method must be one of {_ESTIMATE_METHODS}; got {estimate_method!r}"
            )
        if power_cycles < 1:
            raise ValueError(f"power_cycles must be >= 1, got {power_cycles}")
        if estimate_steps is not None and int(estimate_steps) < 1:
            raise ValueError(f"estimate_steps must be >= 1, got {estimate_steps}")
        if power_steps is not None and int(power_steps) < 1:
            raise ValueError(f"power_steps must be >= 1, got {power_steps}")

        self.layout = layout
        self._A_apply = A_apply
        self.diag = diag
        self.degree = int(degree)
        self.power_cycles = int(power_cycles)
        self.estimate_method = str(estimate_method)
        self.power_steps = _DEFAULT_POWER_STEPS if power_steps is None else int(power_steps)
        self.lanczos_steps = _DEFAULT_LANCZOS_STEPS
        if estimate_steps is not None:
            if self.estimate_method == "power":
                self.power_steps = int(estimate_steps)
            else:
                self.lanczos_steps = int(estimate_steps)
        self.inflate = float(inflate)
        self.rho = float(rho)
        self.dtype = dtype
        self.selection = selection
        self.eps_rel = float(eps_rel)
        self.eps_abs = float(eps_abs)
        self.seed = int(seed)

        self._dinv_eps_abs = _DINV_EPS_ABS_BY_DTYPE.get(dtype, 1e-300)
        self._dinv_eps_rel = _DINV_EPS_REL

        # Compile-time flags for ti.static() branches.
        self.B = B
        self._is_block = layout.kind == "vector"
        self._kind = layout.kind
        self._has_selection = selection is not None

        # Flat scalar DOF count on both paths (block: nnodes * B, node-major).
        if self._is_block:
            self.nnodes = int(layout.dims[0])
            self.n = self.nnodes * B
        else:
            self.nnodes = int(layout.dims[0])
            self.n = int(layout.dims[0])

        # One owned tree for all work storage, freed by release(). see lesson L20261105-zh4p
        owned = OwnedFields()
        if self._is_block:
            self.Rblk = owned.matrix(B, B, dtype, self.nnodes)
        else:
            self.dhalf_inv = owned.scalar(dtype, self.n)

        self._y = owned.scalar(dtype, self.n)  # iterate y_k
        self._p = owned.scalar(dtype, self.n)  # direction p_k
        self._res = owned.scalar(dtype, self.n)  # c - B y_k
        self._c = owned.scalar(dtype, self.n)  # c = R r
        self._tmp = owned.scalar(dtype, self.n)
        self._tmp2 = owned.scalar(dtype, self.n)
        self._Bp = owned.scalar(dtype, self.n)  # B p_k
        self._pi_v = owned.scalar(dtype, self.n)  # power/Lanczos workspace
        self._pi_w = owned.scalar(dtype, self.n)
        self._pi_u = owned.scalar(dtype, self.n)
        self._pi_acc = owned.scalar(dtype)
        self._owned = owned.finalize()

        self.lambda_max: float | None = None
        self.alpha: float = 0.0
        self.beta: float = 0.0

        self._build_scaling()

    def _build_scaling(self) -> None:
        """Build ``R``: clamped ``D^-1/2`` (scalar) or ``R_a = G_a^-1/2`` (block).

        With a selection the nodal block is masked first (see
        :meth:`_kern_build_Rblk_masked`) so partially constrained nodes stay symmetric.
        """
        if self._is_block:
            if self._has_selection:
                self._kern_build_Rblk_masked(
                    self.diag, self.selection, self.Rblk, self.eps_rel, self.eps_abs
                )
            else:
                self._kern_build_Rblk(self.diag, self.Rblk, self.eps_rel, self.eps_abs)
        else:
            self._diag_maxabs(self.diag, self._pi_acc)
            maxabs = float(self._pi_acc[None])
            floor = max(self._dinv_eps_abs, self._dinv_eps_rel * maxabs)
            self._kern_dhalf_inv(self.diag, self.dhalf_inv, floor)

    @ti.kernel
    def _diag_maxabs(self, d: ti.template(), acc: ti.template()):
        acc[None] = 0.0
        for i in d:
            ti.atomic_max(acc[None], ti.abs(d[i]))

    @ti.kernel
    def _kern_dhalf_inv(self, d: ti.template(), out: ti.template(), floor: ti.f64):
        ti.loop_config(block_dim=256)
        for i in d:
            # Clamp up to floor; identity-faithful for SPD (d > 0).
            di = ti.max(d[i], floor)
            out[i] = 1.0 / ti.sqrt(di)

    @ti.func
    def _invsqrt3(self, A, eps_rel: ti.f64, eps_abs: ti.f64):
        """``A^-1/2 = V diag(lambda^-1/2) V^T`` of a trace-regularised 3x3 SPD block."""
        tr = A[0, 0] + A[1, 1] + A[2, 2]
        eps_a = ti.max(
            eps_rel * ti.abs(tr) / ti.cast(3.0, self.dtype),
            eps_abs,
        )
        A[0, 0] += eps_a
        A[1, 1] += eps_a
        A[2, 2] += eps_a
        Rmat = ti.Matrix.zero(self.dtype, 3, 3)
        # Path fixed when the kernel is compiled (``use_native_eig3``): the reference below
        # by default, else the NW_Engine decomposition with the same floor. Both are robust
        # at the near-double roots below; both give a non-finite R for non-finite input.
        if ti.static(use_native_eig3()):
            Rmat = sym_invsqrt3_nw(A, eps_a)
        else:
            # Robust (Eberly) eig: correct eigenvectors on the near-exact double roots a
            # partial-node symmetry BC creates (a naive eig gave ~1e168 blow-ups).
            evals, V = _robust_sym_eig3(A)
            # Floor eigenvalues so a rank-deficient block stays bounded.
            inv_sqrt = ti.Vector.zero(self.dtype, 3)
            for k in ti.static(range(3)):
                lam = ti.max(evals[k], eps_a)
                inv_sqrt[k] = ti.cast(1.0, self.dtype) / ti.sqrt(lam)
            for ii in ti.static(range(3)):
                for jj in ti.static(range(3)):
                    s = ti.cast(0.0, self.dtype)
                    for k in ti.static(range(3)):
                        s += V[ii, k] * inv_sqrt[k] * V[jj, k]
                    Rmat[ii, jj] = s
        return Rmat

    @ti.kernel
    def _kern_build_Rblk(
        self,
        G: ti.template(),
        R: ti.template(),
        eps_rel: ti.f64,
        eps_abs: ti.f64,
    ):
        """``R_a = G_a^-1/2`` per node (symmetric SPD, so ``R A R`` is symmetric)."""
        for I in ti.grouped(G):
            if ti.static(self.B == 1):
                d = G[I][0, 0]
                eps_a = ti.max(eps_rel * ti.abs(d), eps_abs)
                d_reg = ti.max(d, eps_a)
                R[I][0, 0] = ti.cast(1.0, self.dtype) / ti.sqrt(d_reg)
            else:
                R[I] = self._invsqrt3(G[I], eps_rel, eps_abs)

    @ti.kernel
    def _kern_build_Rblk_masked(
        self,
        G: ti.template(),
        S: ti.template(),
        R: ti.template(),
        eps_rel: ti.f64,
        eps_abs: ti.f64,
    ):
        """Selection-aware ``R_a = Ĝ_a^-1/2`` with ``Ĝ_a = P_a G_a P_a + (I - P_a)``.

        ``P_a = diag(s_0, s_1, s_2)`` is the node's free-component projector. ``Ĝ_a``
        is block-diagonal in the free/constrained split, so ``R_a`` commutes with
        ``S`` and ``M^-1 = S R q(B) R S`` stays symmetric for partially constrained
        nodes (without the lift: ~5e-2 asymmetry). ``S = 1`` gives ``G_a^-1/2``.
        """
        for I in ti.grouped(G):
            a = I[0]
            base = a * self.B
            if ti.static(self.B == 1):
                s = S[base]
                d = G[I][0, 0]
                eps_a = ti.max(eps_rel * ti.abs(d), eps_abs)
                d_reg = ti.max(d, eps_a)
                rinv = ti.cast(1.0, self.dtype) / ti.sqrt(d_reg)
                R[I][0, 0] = s * rinv + (ti.cast(1.0, self.dtype) - s)
            else:
                A = G[I]
                Ahat = ti.Matrix.zero(self.dtype, 3, 3)
                for ii in ti.static(range(3)):
                    si = S[base + ii]
                    for jj in ti.static(range(3)):
                        sj = S[base + jj]
                        Ahat[ii, jj] = si * A[ii, jj] * sj
                    Ahat[ii, ii] += ti.cast(1.0, self.dtype) - si
                R[I] = self._invsqrt3(Ahat, eps_rel, eps_abs)

    def assemble(self) -> None:
        """Rebuild ``R`` from the current diagonal and re-estimate the spectrum."""
        self._build_scaling()
        self.estimate()

    def rebuild_scaling(self) -> None:
        """Rebuild ``R`` from the current (refreshed in place) diagonal; the spectrum is kept."""
        self._build_scaling()

    def release(self) -> None:
        """Destroy this smoother's work fields (idempotent); ``diag`` belongs to the caller."""
        self._owned.release()

    @ti.kernel
    def _scale_R_scalar(self, out: ti.template(), v: ti.template(), s: ti.template()):
        """``out = s * v`` elementwise (scalar path)."""
        ti.loop_config(block_dim=256)
        for i in v:
            out[i] = s[i] * v[i]

    @ti.kernel
    def _scale_R_block(self, out: ti.template(), v: ti.template(), R: ti.template()):
        """``out = R v`` on flat fields with per-node blocks: ``out[aB+c] = sum_d R_a[c,d] v[aB+d]``."""
        ti.loop_config(block_dim=256)
        for a in R:
            base = a * self.B
            for c in ti.static(range(self.B)):
                acc = ti.cast(0.0, self.dtype)
                for d in ti.static(range(self.B)):
                    acc += R[a][c, d] * v[base + d]
                out[base + c] = acc

    def _scale_R(self, out, v):
        """``out = R v`` on flat scalar fields of size ``ndof``."""
        if self._is_block:
            self._scale_R_block(out, v, self.Rblk)
        else:
            self._scale_R_scalar(out, v, self.dhalf_inv)

    def _apply_B(self, out, v):
        """``out = B v = R A (R v)``: three kernels plus one operator matvec."""
        self._scale_R(self._tmp, v)
        self._A_apply(self._tmp2, self._tmp)
        self._scale_R(out, self._tmp2)

    @ti.kernel
    def _pi_seed(self, v: ti.template(), seed: ti.i32):
        # Deterministic, host-free seed vector in (0, 1].
        for i in v:
            h = ((i % 100003) * 1103 + seed * 12347 + 1) % 100003
            v[i] = h / 100003.0 + 1e-3

    @ti.kernel
    def _pi_normalize(self, v: ti.template(), acc: ti.template()):
        acc[None] = 0.0
        for i in v:
            ti.atomic_add(acc[None], v[i] * v[i])

    @ti.kernel
    def _pi_scale(self, v: ti.template(), inv_norm: ti.f64):
        for i in v:
            v[i] = v[i] * inv_norm

    @ti.kernel
    def _pi_rayleigh(self, v: ti.template(), w: ti.template(), acc: ti.template()):
        acc[None] = 0.0
        for i in v:
            ti.atomic_add(acc[None], v[i] * w[i])

    @property
    def estimate_steps(self) -> int:
        """Length of the spectral estimate for the ACTIVE method."""
        return self.power_steps if self.estimate_method == "power" else self.lanczos_steps

    def estimate(self) -> float:
        """Estimate ``lambda_max(B)``, set ``[alpha, beta]`` and return ``beta`` (setup only).

        Both methods give a LOWER bound, so ``beta = inflate * lambda_max`` must
        bracket the spectrum; an undershoot beyond ``inflate - 1`` leaves top modes
        where the polynomial grows like ``cosh(degree acosh x)`` (sign-flipped noise).
        Check with :meth:`window_report`; the V-cycle factory uses the Gershgorin
        bound via :meth:`set_spectrum` instead.
        """
        if self.estimate_method == "lanczos":
            best = self._estimate_lanczos()
        else:
            best = self._estimate_power()

        self.lambda_max = best
        self.set_spectrum(best)
        return self.beta

    def _estimate_power(self) -> float:
        """``power_cycles`` x ``power_steps`` power iterations; max of ``<v, Bv>`` and ``||Bv||``.

        ``||Bv||`` (unit ``v``) is a tighter lower bound for SPD ``B`` and costs nothing.
        """
        best = 0.0
        for cyc in range(self.power_cycles):
            self._pi_seed(self._pi_v, self.seed + cyc)
            self._pi_normalize(self._pi_v, self._pi_acc)
            nrm = math.sqrt(float(self._pi_acc[None]))
            if nrm > 0.0:
                self._pi_scale(self._pi_v, 1.0 / nrm)
            for _ in range(self.power_steps):
                self._apply_B(self._pi_w, self._pi_v)
                self._pi_rayleigh(self._pi_v, self._pi_w, self._pi_acc)
                rayleigh = float(self._pi_acc[None])
                self._pi_normalize(self._pi_w, self._pi_acc)
                wn = math.sqrt(float(self._pi_acc[None]))
                best = max(best, rayleigh, wn)
                if wn <= 0.0:
                    break
                self._pi_scale(self._pi_w, 1.0 / wn)
                self._copy(self._pi_v, self._pi_w)
        return best

    def _estimate_lanczos(self) -> float:
        """Largest Ritz value of ``lanczos_steps`` matrix-free Lanczos steps (host tridiagonal eig).

        No reorthogonalisation: ghost Ritz values never leave the spectrum, so the
        result stays a lower bound (measured identical to full reorthogonalisation).
        """
        steps = int(self.lanczos_steps)
        self._pi_seed(self._pi_v, self.seed)
        self._pi_normalize(self._pi_v, self._pi_acc)
        nrm = math.sqrt(float(self._pi_acc[None]))
        if nrm <= 0.0:
            return 0.0
        self._pi_scale(self._pi_v, 1.0 / nrm)
        self._zero(self._pi_u)  # v_{-1} = 0
        beta_prev = 0.0
        diagonal: list[float] = []
        offdiag: list[float] = []
        for _ in range(steps):
            self._apply_B(self._pi_w, self._pi_v)
            self._pi_rayleigh(self._pi_v, self._pi_w, self._pi_acc)
            alpha = float(self._pi_acc[None])
            diagonal.append(alpha)
            # w <- w - alpha v_j - beta_{j-1} v_{j-1}
            self._lanczos_orthogonalise(self._pi_w, self._pi_v, self._pi_u, alpha, beta_prev)
            self._pi_normalize(self._pi_w, self._pi_acc)
            beta_next = math.sqrt(float(self._pi_acc[None]))
            if not math.isfinite(beta_next) or beta_next <= 0.0:
                break  # invariant subspace: the section is exact
            offdiag.append(beta_next)
            self._copy(self._pi_u, self._pi_v)  # v_{j-1} <- v_j
            self._pi_scale(self._pi_w, 1.0 / beta_next)
            self._copy(self._pi_v, self._pi_w)  # v_{j+1}
            beta_prev = beta_next
        if not diagonal:
            return 0.0
        k = len(diagonal)
        tri = np.diag(np.asarray(diagonal, dtype=np.float64))
        if k > 1:
            band = np.asarray(offdiag[: k - 1], dtype=np.float64)
            tri += np.diag(band, 1) + np.diag(band, -1)
        ritz = float(np.linalg.eigvalsh(tri).max())
        return max(ritz, 0.0)

    @ti.kernel
    def _lanczos_orthogonalise(
        self,
        w: ti.template(),
        v: ti.template(),
        v_prev: ti.template(),
        alpha: ti.f64,
        beta_prev: ti.f64,
    ):
        """``w <- w - alpha * v - beta_prev * v_prev`` (one fused pass)."""
        ti.loop_config(block_dim=256)
        for i in w:
            w[i] -= alpha * v[i] + beta_prev * v_prev[i]

    @ti.kernel
    def _corner_mode(self, e: ti.template()):
        """``e_i = (-1)^i`` -- the Nyquist-corner mode of a FLAT layout."""
        for i in e:
            e[i] = 1.0 - 2.0 * (i % 2)

    def window_report(self, mode=None) -> dict:
        """Measure the built window on the Nyquist-corner (checkerboard) mode ``e``.

        ``checkerboard_ratio = <e, M^-1 e> <e, A e> / <e, e>^2`` is 1 for an exact
        inverse and O(1) for a sane polynomial; an undershooting window gives a large,
        usually sign-flipped value. ``mode`` overrides ``(-1)^i`` (needed for N-D
        grids). Returns ``lambda_max``, ``beta``, ``alpha``, ``checkerboard_ratio``
        (None if nothing is free), ``corner_mode_norm2`` and ``free_set_empty``.
        """
        if mode is None:
            self._corner_mode(self._pi_v)
        else:
            self._copy(self._pi_v, mode)
        if self.selection is not None:
            self._mask(self._pi_v, self.selection)
        self._pi_normalize(self._pi_v, self._pi_acc)
        ee = float(self._pi_acc[None])
        # An empty selection leaves nothing to probe: report it, not 0/0 = nan.
        ratio = None
        if ee > 0.0:
            self.apply(self._pi_w, self._pi_v)
            self._pi_rayleigh(self._pi_v, self._pi_w, self._pi_acc)
            e_minv_e = float(self._pi_acc[None])
            self._A_apply(self._pi_u, self._pi_v)
            self._pi_rayleigh(self._pi_v, self._pi_u, self._pi_acc)
            e_a_e = float(self._pi_acc[None])
            ratio = e_minv_e * e_a_e / (ee * ee)
        return {
            "lambda_max": None if self.lambda_max is None else float(self.lambda_max),
            "beta": float(self.beta),
            "alpha": float(self.alpha),
            "checkerboard_ratio": ratio,
            "corner_mode_norm2": ee,
            "free_set_empty": not ee > 0.0,
        }

    def set_spectrum(self, lambda_max: float) -> None:
        """``beta = max(inflate * lambda_max, 1e-30)``, ``alpha = rho * beta``.

        The floor keeps ``delta > 0`` for a degenerate (all-zero) spectrum.
        """
        self.lambda_max = float(lambda_max)
        beta = self.inflate * float(lambda_max)
        self.beta = max(beta, 1e-30)
        self.alpha = self.rho * self.beta

    @ti.kernel
    def _mask(self, v: ti.template(), s: ti.template()):
        """``v *= s`` (zero constrained DOFs)."""
        ti.loop_config(block_dim=256)
        for i in v:
            v[i] = v[i] * s[i]

    @ti.kernel
    def _cheb_step(
        self,
        res: ti.template(),
        Bp: ti.template(),
        p: ti.template(),
        y: ti.template(),
        c1: ti.f64,
        c2: ti.f64,
    ):
        """Fused step: ``res -= Bp``; ``p = c1 p + c2 res``; ``y += p``."""
        ti.loop_config(block_dim=256)
        for i in res:
            res[i] -= Bp[i]
            p[i] = c1 * p[i] + c2 * res[i]
            y[i] += p[i]

    def apply(self, z, r):
        """``z = M^-1 r``: ``degree`` Chebyshev steps on ``B y = R r`` from ``y_0 = 0``, ``z = R y``."""
        if self.beta <= 0.0:
            self.estimate()

        theta = 0.5 * (self.beta + self.alpha)
        delta = 0.5 * (self.beta - self.alpha)
        sigma = theta / delta
        rho_k = 1.0 / sigma

        # Mask both c and z: the recurrence keeps held entries at zero only for a
        # BC-lifted A_apply. If A couples free and held rows this approximates
        # (A^-1)_FF, not (A_FF)^-1 (59 % apart measured); mask inside the operator
        # instead (MaskedScalarChebyshevInverse).
        self._scale_R(self._c, r)
        if self.selection is not None:
            self._mask(self._c, self.selection)

        # y_0 = 0  =>  res_0 = c,  p_0 = (1/theta) c,  y_1 = p_0.
        self._zero(self._y)
        self._copy(self._res, self._c)
        self._copy(self._p, self._res)
        self._scale_inplace(self._p, 1.0 / theta)
        self._copy(self._y, self._p)

        for _k in range(1, self.degree):
            self._apply_B(self._Bp, self._p)
            rho_next = 1.0 / (2.0 * sigma - rho_k)
            c1 = rho_next * rho_k
            c2 = 2.0 * rho_next / delta
            self._cheb_step(self._res, self._Bp, self._p, self._y, c1, c2)
            rho_k = rho_next

        self._scale_R(z, self._y)
        if self.selection is not None:
            self._mask(z, self.selection)

    @ti.kernel
    def _zero(self, v: ti.template()):
        ti.loop_config(block_dim=256)
        for i in v:
            v[i] = 0.0

    @ti.kernel
    def _copy(self, dst: ti.template(), src: ti.template()):
        ti.loop_config(block_dim=256)
        for i in src:
            dst[i] = src[i]

    @ti.kernel
    def _scale_inplace(self, v: ti.template(), a: ti.f64):
        ti.loop_config(block_dim=256)
        for i in v:
            v[i] = a * v[i]
