"""Surface-jump composite-voxel equilibrium (Chen et al. 2021): ``solve_local_czm[_batch]``.

``eps_bar = f_y eps_y + f_m eps_m + a_Gamma sym(s (x) n)`` (tensorial shear; ``a_Gamma
= A_Gamma/V`` is not the paper's ``eta``), with ``(sigma_y - sigma_m) n = 0`` and
``sigma_y n = t(s, z_n)``; ``C_alg = sigma_bar_eps - sigma_bar_ql g_ql^-1 g_eps``.
Bulk damage enters as per-constituent scalars ``g_a`` (``g_a = 1`` is bitwise
undegraded); accepted ``z_n`` is read, never written.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ticonstit.CohesiveChen2021 import Chen2021HostParams, resolve_chen2021_params
from ticonstit.PFF.ModalAmorDamage import (
    mandel_from_tensor_host,
    mandel_from_tensor_host_batch,
    modal_amor_closed_flags_host,
    modal_amor_closed_mask_host_batch,
    modal_amor_split_host,
    modal_amor_split_host_batch,
    tensor_from_mandel_host,
    tensor_from_mandel_host_batch,
)
from ticonstit.utils.elastic_tensor import (
    contract_C4,
    modal_amor_basis_from_c4,
    tensor4_to_voigt_pattern2,
    voigt_pattern2_to_tensor4,
)

_NEWTON_MAX_ITER = 25
_LS_MAX = 12
_LS_C = 1.0e-4
_FD_EPS = 1.0e-8
_SINGULAR = 1.0e-14


def interface_frame(normal_xyz):
    """Orthonormal ``(n, t1, t2)`` with ``n`` unitized."""
    n = np.asarray(normal_xyz, dtype=np.float64).reshape(3)
    n_norm = float(np.linalg.norm(n))
    if n_norm < 1.0e-14:
        raise ValueError("interface normal must be non-zero")
    n = n / n_norm
    helper = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(n[0]) > 0.9:
        helper = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    t1 = np.cross(helper, n)
    t1 = t1 / float(np.linalg.norm(t1))
    t2 = np.cross(n, t1)
    return n, t1, t2


def _sym_s_n(s, n):
    """``sym(s (x) n) = 0.5 (s(x)n + n(x)s)``: tensorial shear, not engineering."""
    s = np.asarray(s, dtype=np.float64).reshape(3)
    n = np.asarray(n, dtype=np.float64).reshape(3)
    return 0.5 * (np.outer(s, n) + np.outer(n, s))


def _inplane(eps, n):
    p = np.eye(3, dtype=np.float64) - np.outer(n, n)
    return p @ np.asarray(eps, dtype=np.float64) @ p


def _anti_components(eps, n, t1, t2):
    eps = np.asarray(eps, dtype=np.float64)
    return np.array(
        [float(n @ eps @ n), float(t1 @ eps @ n), float(t2 @ eps @ n)],
        dtype=np.float64,
    )


def _anti_tensors(n, t1, t2):
    n_n = np.outer(n, n)
    s1 = np.outer(n, t1) + np.outer(t1, n)
    s2 = np.outer(n, t2) + np.outer(t2, n)
    return n_n, s1, s2


def _strain_from_anti(eps_parallel, anti, n_n, s1, s2):
    return eps_parallel + anti[0] * n_n + anti[1] * s1 + anti[2] * s2


def _voigt6(sym33):
    a = np.asarray(sym33, dtype=np.float64)
    return np.array(
        [a[0, 0], a[1, 1], a[2, 2], a[0, 1], a[0, 2], a[1, 2]],
        dtype=np.float64,
    )


def _unit_voigt_strain(alpha):
    """Symmetric 3x3 with Voigt slot ``alpha`` = 1 in both off-diagonals (Pattern-2 column)."""
    pairs = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
    i, j = pairs[int(alpha)]
    e = np.zeros((3, 3), dtype=np.float64)
    e[i, j] = 1.0
    e[j, i] = 1.0
    return e


def _chen2021_host(s_n, s_t1, s_t2, z_n, params: Chen2021HostParams):
    """Frictionless interface trial at frozen ``z_n`` (NumPy; does not write history)."""
    s_n = float(s_n)
    s_t1 = float(s_t1)
    s_t2 = float(s_t2)
    z_n = float(z_n)
    sn_pos = max(s_n, 0.0)
    sn_neg = min(s_n, 0.0)
    st2n = s_t1 * s_t1 + s_t2 * s_t2
    q = float(np.sqrt((sn_pos / params.s0n) ** 2 + st2n / (params.s0t * params.s0t)))
    if q <= 1.0:
        zhat = 0.0
    else:
        zhat = min(1.0, (q - 1.0) / (params.eta * q))
    z = max(z_n, zhat)
    t = np.array(
        [
            params.K_n * sn_neg + (1.0 - z) * params.K_n * sn_pos,
            (1.0 - z) * params.K_t * s_t1,
            (1.0 - z) * params.K_t * s_t2,
        ],
        dtype=np.float64,
    )
    c = np.zeros((3, 3), dtype=np.float64)
    c[0, 0] = (1.0 - z) * params.K_n if s_n > 0.0 else params.K_n
    c[1, 1] = (1.0 - z) * params.K_t
    c[2, 2] = (1.0 - z) * params.K_t
    active = (q > 1.0) and (zhat < 1.0) and (zhat >= z_n)
    if active:
        inv = 1.0 / (params.eta * q * q)
        dq = np.zeros(3, dtype=np.float64)
        if s_n > 0.0:
            dq[0] = sn_pos / (q * params.s0n * params.s0n)
        dq[1] = s_t1 / (q * params.s0t * params.s0t)
        dq[2] = s_t2 / (q * params.s0t * params.s0t)
        v = np.array(
            [params.K_n * sn_pos, params.K_t * s_t1, params.K_t * s_t2],
            dtype=np.float64,
        )
        c -= np.outer(v, inv * dq)
    return t, c, z, zhat, q


@dataclass
class LocalCZMResult:
    """Host evaluation of the surface-jump laminate solve."""

    stress_bar: np.ndarray
    C_alg: np.ndarray
    C_alg_p2: np.ndarray
    s: np.ndarray
    t: np.ndarray
    z: float
    zhat: float
    opening_q: float
    eps_yarn: np.ndarray
    eps_matrix: np.ndarray
    sigma_yarn: np.ndarray
    sigma_matrix: np.ndarray
    #: Split energies at the recovered constituent strains (scalar law: psi- = 0).
    psi_plus_yarn: float
    psi_minus_yarn: float
    psi_plus_matrix: float
    psi_minus_matrix: float
    q_l: np.ndarray
    traction_residual: float
    kinematics_residual: float
    converged: bool
    iterations: int
    free_phase: str
    #: Bit ``a`` set iff traceful mode ``a`` is closed; always 0 under the scalar law.
    closed_yarn: int = 0
    closed_matrix: int = 0


def _s_global(s_basis, n, t1, t2):
    """Interface-basis ``(s_n, s_t1, s_t2)`` to global separation."""
    return s_basis[0] * n + s_basis[1] * t1 + s_basis[2] * t2


def _assemble_phases(q, eps_bar, f_y, f_m, a_gamma, n, t1, t2, n_n, s1, s2, free):
    eps_par = _inplane(eps_bar, n)
    anti_bar = _anti_components(eps_bar, n, t1, t2)
    s_basis = q[3:6].copy()
    s_vec = _s_global(s_basis, n, t1, t2)
    # a_Gamma sym(s (x) n) contributes (a_Gamma s_n, a_Gamma s_t / 2) to the anti-plane strain.
    jump_anti = a_gamma * np.array([s_basis[0], 0.5 * s_basis[1], 0.5 * s_basis[2]])
    jump = a_gamma * _sym_s_n(s_vec, n)
    if free == "yarn":
        anti_y = q[:3]
        anti_m = (anti_bar - f_y * anti_y - jump_anti) / f_m
        eps_y = _strain_from_anti(eps_par, anti_y, n_n, s1, s2)
        eps_m = _strain_from_anti(eps_par, anti_m, n_n, s1, s2)
    else:
        anti_m = q[:3]
        anti_y = (anti_bar - f_m * anti_m - jump_anti) / f_y
        eps_m = _strain_from_anti(eps_par, anti_m, n_n, s1, s2)
        eps_y = _strain_from_anti(eps_par, anti_y, n_n, s1, s2)
    return eps_y, eps_m, s_vec, jump, s_basis


CONSTITUENT_SPLITS = ("scalar", "modal_amor")


class _ScalarSplit:
    """Scalar law ``sigma_a = g_a (C_a : eps_a)``: ``psi+`` is the full energy, ``psi- = 0``."""

    kind = "scalar"

    def __init__(self, C4):
        self._C4 = np.asarray(C4, dtype=np.float64)

    def response(self, eps, g):
        sigma = g * contract_C4(self._C4, eps)
        psi_plus = 0.5 * float(np.einsum("ij,ij->", eps, contract_C4(self._C4, eps)))
        return sigma, psi_plus, 0.0

    def linearize(self, eps, g):
        """``deps -> g (C : deps)``; ``g * contract_C4(C, deps)`` order kept for bitwise reproducibility."""
        C4 = self._C4
        return lambda deps: g * contract_C4(C4, deps)

    def closed_mask(self, eps):
        return 0

    def response_batch(self, eps, g):
        ce = np.einsum("ijkl,nkl->nij", self._C4, eps)
        sigma = g[:, None, None] * ce
        psi_plus = 0.5 * np.einsum("nij,nij->n", eps, ce)
        return sigma, psi_plus, np.zeros(psi_plus.shape, dtype=np.float64)

    def linearize_batch(self, eps, g):
        """Row-wise twin of :meth:`linearize`."""
        C4 = self._C4
        return lambda deps: g[:, None, None] * np.einsum("ijkl,nkl->nij", C4, deps)

    def closed_mask_batch(self, eps):
        return np.zeros(np.asarray(eps).shape[0], dtype=np.int32)


class _ModalAmorSplit:
    """Modal-Amor split at the constituent's own strain; basis per ``C``, closed set per strain."""

    kind = "modal_amor"

    def __init__(self, C4):
        self._basis = modal_amor_basis_from_c4(np.asarray(C4, dtype=np.float64))

    @property
    def basis(self):
        return self._basis

    def response(self, eps, g):
        sigma, _tangent, psi_plus, psi_minus = modal_amor_split_host(self._basis, eps, g)
        return sigma, psi_plus, psi_minus

    def linearize(self, eps, g):
        """``deps -> C_alg(eps, g) : deps`` at the current closed set."""
        _sigma, tangent_mandel, _plus, _minus = modal_amor_split_host(self._basis, eps, g)

        def apply(deps):
            return tensor_from_mandel_host(tangent_mandel @ mandel_from_tensor_host(deps))

        return apply

    def closed_mask(self, eps):
        flags = modal_amor_closed_flags_host(self._basis, eps)
        return int(sum(1 << a for a in range(6) if flags[a]))

    def response_batch(self, eps, g):
        sigma, _tangent, psi_plus, psi_minus = modal_amor_split_host_batch(self._basis, eps, g)
        return sigma, psi_plus, psi_minus

    def linearize_batch(self, eps, g):
        """``deps (k,3,3) -> C_alg(eps_k, g_k) : deps_k`` with one ``(k, 6, 6)`` tangent block."""
        _sigma, tangent_mandel, _plus, _minus = modal_amor_split_host_batch(self._basis, eps, g)

        def apply(deps):
            return tensor_from_mandel_host_batch(
                np.einsum("nab,nb->na", tangent_mandel, mandel_from_tensor_host_batch(deps))
            )

        return apply

    def closed_mask_batch(self, eps):
        return modal_amor_closed_mask_host_batch(self._basis, eps)


def resolve_constituent_split(C4, split):
    """Build one constituent's law (``"scalar"`` or ``"modal_amor"``) from its stiffness."""
    if split == "scalar":
        return _ScalarSplit(C4)
    if split == "modal_amor":
        return _ModalAmorSplit(C4)
    raise ValueError(f"unknown constituent split {split!r}; expected one of {CONSTITUENT_SPLITS}")


def _residual_fields(
    q,
    eps_bar,
    C_y,
    C_m,
    f_y,
    f_m,
    a_gamma,
    n,
    t1,
    t2,
    n_n,
    s1,
    s2,
    z_n,
    params,
    free,
    g_y,
    g_m,
    law_y,
    law_m,
):
    q_basis = np.column_stack((n, t1, t2))
    eps_y, eps_m, s_vec, jump, s_basis = _assemble_phases(
        q, eps_bar, f_y, f_m, a_gamma, n, t1, t2, n_n, s1, s2, free
    )
    # Split the intact constituent elasticity before condensation; the condensed tangent is non-symmetric.
    sig_y, psi_y_plus, psi_y_minus = law_y.response(eps_y, g_y)
    sig_m, psi_m_plus, psi_m_minus = law_m.response(eps_m, g_m)
    t_y = sig_y @ n
    t_m = sig_m @ n
    t_basis, dt_ds, z, zhat, opening_q = _chen2021_host(
        float(s_basis[0]), float(s_basis[1]), float(s_basis[2]), z_n, params
    )
    t_law = q_basis @ t_basis
    g = np.concatenate([t_y - t_m, t_y - t_law])
    sig_bar = f_y * sig_y + f_m * sig_m
    kin = eps_bar - (f_y * eps_y + f_m * eps_m + jump)
    return {
        "g": g,
        "sig_bar": sig_bar,
        "sig_y": sig_y,
        "sig_m": sig_m,
        "eps_y": eps_y,
        "eps_m": eps_m,
        "psi_y_plus": float(psi_y_plus),
        "psi_y_minus": float(psi_y_minus),
        "psi_m_plus": float(psi_m_plus),
        "psi_m_minus": float(psi_m_minus),
        "lin_y": law_y.linearize(eps_y, g_y),
        "lin_m": law_m.linearize(eps_m, g_m),
        "closed_y": law_y.closed_mask(eps_y),
        "closed_m": law_m.closed_mask(eps_m),
        "s": s_vec,
        "t": t_law,
        "t_basis": t_basis,
        "dt_ds": dt_ds,
        "z": z,
        "zhat": zhat,
        "opening_q": opening_q,
        "kin": kin,
        "q_basis": q_basis,
    }


def _deps_free(k, n_n, s1, s2):
    if k == 0:
        return n_n
    if k == 1:
        return s1
    return s2


def _analytic_g_q(state, f_y, f_m, a_gamma, n, n_n, s1, s2, free):
    """Analytic ``dg/dq_l`` at frozen ``z_n``."""
    g_q = np.zeros((6, 6), dtype=np.float64)
    sig_q = np.zeros((6, 6), dtype=np.float64)
    # Rebuilt every iteration: under a strain-dependent split the closed set moves with the iterate.
    lin_y = state["lin_y"]
    lin_m = state["lin_m"]
    q_basis = state["q_basis"]
    dt_global = q_basis @ state["dt_ds"]
    fy_over = f_y / f_m if free == "yarn" else f_m / f_y
    a_over = a_gamma / (f_m if free == "yarn" else f_y)
    for k in range(6):
        if k < 3:
            deps_free = _deps_free(k, n_n, s1, s2)
            if free == "yarn":
                deps_y = deps_free
                deps_m = -fy_over * deps_free
            else:
                deps_m = deps_free
                deps_y = -fy_over * deps_free
            dt_law = np.zeros(3, dtype=np.float64)
        else:
            s_idx = k - 3
            scale = 1.0 if s_idx == 0 else 0.5
            tensor = n_n if s_idx == 0 else (s1 if s_idx == 1 else s2)
            if free == "yarn":
                deps_y = np.zeros((3, 3), dtype=np.float64)
                deps_m = -(a_over * scale) * tensor
            else:
                deps_m = np.zeros((3, 3), dtype=np.float64)
                deps_y = -(a_over * scale) * tensor
            dt_law = dt_global[:, s_idx]
        dsig_y = lin_y(deps_y)
        dsig_m = lin_m(deps_m)
        dty = dsig_y @ n
        dtm = dsig_m @ n
        g_q[:3, k] = dty - dtm
        g_q[3:, k] = dty - dt_law
        dsig = f_y * dsig_y + f_m * dsig_m
        sig_q[:, k] = _voigt6(dsig)
    return g_q, sig_q


def _fd_eps_columns(q, eps_bar, args):
    g_eps = np.zeros((6, 6), dtype=np.float64)
    sig_eps = np.zeros((6, 6), dtype=np.float64)
    for alpha in range(6):
        de = _FD_EPS * _unit_voigt_strain(alpha)
        plus = _residual_fields(q, eps_bar + de, *args)
        minus = _residual_fields(q, eps_bar - de, *args)
        g_eps[:, alpha] = (plus["g"] - minus["g"]) / (2.0 * _FD_EPS)
        sig_eps[:, alpha] = (_voigt6(plus["sig_bar"]) - _voigt6(minus["sig_bar"])) / (2.0 * _FD_EPS)
    return g_eps, sig_eps


def solve_local_czm(
    eps_bar,
    C_yarn,
    C_matrix,
    f_yarn,
    f_matrix,
    a_gamma,
    normal_xyz,
    z_n,
    params: Chen2021HostParams,
    q_l=None,
    *,
    g_yarn=1.0,
    g_matrix=1.0,
    split_yarn="scalar",
    split_matrix="scalar",
    max_iter=_NEWTON_MAX_ITER,
    residual_tol=None,
    return_tangent=True,
):
    """Safeguarded Newton for the six local unknowns at frozen ``z_n``.

    Unknowns ``q_l = [anti_free(3), s(3)]``; the larger bulk fraction is the free
    constituent. ``g_yarn``/``g_matrix`` are constituent degradations (default 1.0);
    ``split_yarn``/``split_matrix`` select each law. Returns average stress and the
    major-symmetrised condensed ``C_alg``.
    """
    f_y = float(f_yarn)
    f_m = float(f_matrix)
    a_gamma = float(a_gamma)
    if min(f_y, f_m) <= 0.0 or abs(f_y + f_m - 1.0) > 1.0e-8:
        raise ValueError(f"bulk fractions must be positive and sum to 1; got {f_y}, {f_m}")
    if a_gamma <= 0.0:
        raise ValueError(f"a_Gamma must be positive; got {a_gamma}")
    n, t1, t2 = interface_frame(normal_xyz)
    n_n, s1, s2 = _anti_tensors(n, t1, t2)
    free = "yarn" if f_y >= f_m else "matrix"
    C_y = np.asarray(C_yarn, dtype=np.float64)
    C_m = np.asarray(C_matrix, dtype=np.float64)
    eps_bar = np.asarray(eps_bar, dtype=np.float64)
    g_y = float(g_yarn)
    g_m = float(g_matrix)
    if not (g_y > 0.0 and g_m > 0.0):
        raise ValueError(
            f"constituent degradations must be positive; got g_yarn={g_y}, g_matrix={g_m}. "
            "A zero residual stiffness makes the local laminate Jacobian singular."
        )
    args = (
        C_y,
        C_m,
        f_y,
        f_m,
        a_gamma,
        n,
        t1,
        t2,
        n_n,
        s1,
        s2,
        float(z_n),
        params,
        free,
        g_y,
        g_m,
        resolve_constituent_split(C_y, split_yarn),
        resolve_constituent_split(C_m, split_matrix),
    )
    if q_l is None:
        q = np.zeros(6, dtype=np.float64)
        q[:3] = _anti_components(eps_bar, n, t1, t2)
    else:
        q = np.asarray(q_l, dtype=np.float64).reshape(6).copy()
    scale = float(min(params.t0n, params.t0t))
    if residual_tol is None:
        residual_tol = 1.0e-10 * max(scale, 1.0)
    state = _residual_fields(q, eps_bar, *args)
    rnorm = float(np.linalg.norm(state["g"]))
    converged = False
    it = 0
    for it in range(1, int(max_iter) + 1):
        if rnorm <= residual_tol:
            converged = True
            break
        _ = it
        g_q, _sig_q = _analytic_g_q(state, f_y, f_m, a_gamma, n, n_n, s1, s2, free)
        try:
            dq = -np.linalg.solve(g_q, state["g"])
        except np.linalg.LinAlgError as exc:
            raise RuntimeError("local CZM Jacobian is singular") from exc
        alpha = 1.0
        accepted = False
        for _ in range(_LS_MAX):
            q_try = q + alpha * dq
            st_try = _residual_fields(q_try, eps_bar, *args)
            r_try = float(np.linalg.norm(st_try["g"]))
            if r_try <= rnorm * (1.0 - _LS_C * alpha):
                q = q_try
                state = st_try
                rnorm = r_try
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            q = q + alpha * dq
            state = _residual_fields(q, eps_bar, *args)
            rnorm = float(np.linalg.norm(state["g"]))
    if rnorm <= residual_tol:
        converged = True
    if return_tangent:
        g_q, sig_q = _analytic_g_q(state, f_y, f_m, a_gamma, n, n_n, s1, s2, free)
        g_eps, sig_eps = _fd_eps_columns(q, eps_bar, args)
        try:
            # FD columns are Pattern-2 (see ``_unit_voigt_strain``); Pattern-1 doubles shear stress.
            cond6 = sig_eps - sig_q @ np.linalg.solve(g_q, g_eps)
            cond = voigt_pattern2_to_tensor4(cond6)
            cond = 0.5 * (cond + np.transpose(cond, (2, 3, 0, 1)))
        except np.linalg.LinAlgError as exc:
            raise RuntimeError("local CZM condensed-tangent solve failed") from exc
    else:
        cond = np.zeros((3, 3, 3, 3), dtype=np.float64)
    kin_res = float(np.max(np.abs(state["kin"])))
    return LocalCZMResult(
        stress_bar=state["sig_bar"],
        C_alg=cond,
        C_alg_p2=tensor4_to_voigt_pattern2(cond),
        s=state["s"],
        t=state["t"],
        z=float(state["z"]),
        zhat=float(state["zhat"]),
        opening_q=float(state["opening_q"]),
        eps_yarn=state["eps_y"],
        eps_matrix=state["eps_m"],
        sigma_yarn=state["sig_y"],
        sigma_matrix=state["sig_m"],
        psi_plus_yarn=state["psi_y_plus"],
        psi_minus_yarn=state["psi_y_minus"],
        psi_plus_matrix=state["psi_m_plus"],
        psi_minus_matrix=state["psi_m_minus"],
        q_l=q,
        traction_residual=rnorm / max(scale, 1.0),
        kinematics_residual=kin_res,
        converged=bool(converged),
        iterations=int(it),
        free_phase=free,
        closed_yarn=int(state["closed_y"]),
        closed_matrix=int(state["closed_m"]),
    )


def power_identity_residual(
    result: LocalCZMResult,
    deps_bar,
    C_yarn,
    C_matrix,
    f_yarn,
    f_matrix,
    a_gamma,
    normal_xyz,
    z_n,
    params: Chen2021HostParams,
    *,
    h=1.0e-8,
    work_scale=None,
):
    """Relative residual of ``sigma_bar:deps_bar = sum f_a sigma_a:deps_a + a_Gamma t.ds`` (FD, frozen ``z_n``)."""
    n, _t1, _t2 = interface_frame(normal_xyz)
    deps = np.asarray(deps_bar, dtype=np.float64)
    eps0 = (
        f_yarn * result.eps_yarn
        + f_matrix * result.eps_matrix
        + float(a_gamma) * _sym_s_n(result.s, n)
    )
    shifted = solve_local_czm(
        eps0 + h * deps,
        C_yarn,
        C_matrix,
        f_yarn,
        f_matrix,
        a_gamma,
        normal_xyz,
        z_n,
        params,
        q_l=result.q_l,
    )
    deps_y = (shifted.eps_yarn - result.eps_yarn) / h
    deps_m = (shifted.eps_matrix - result.eps_matrix) / h
    ds = (shifted.s - result.s) / h
    lhs = float(np.tensordot(result.stress_bar, deps))
    rhs = (
        float(f_yarn) * float(np.tensordot(result.sigma_yarn, deps_y))
        + float(f_matrix) * float(np.tensordot(result.sigma_matrix, deps_m))
        + float(a_gamma) * float(result.t @ ds)
    )
    if work_scale is None:
        work_scale = max(
            abs(lhs),
            abs(rhs),
            float(min(params.t0n, params.t0t)) * max(params.s0n, params.s0t),
        )
    return abs(lhs - rhs) / max(work_scale, 1.0e-30)


# Batched evaluation: same equations as solve_local_czm, analytic eps-columns.
# Unlike the scalar routine it does not major-symmetrise C_alg: on the active damage
# branch the rank-one secant update makes the exact tangent nonsymmetric.


def _interface_frames(normals):
    """Vectorised :func:`interface_frame` over a ``(k, 3)`` normal array."""
    n = np.asarray(normals, dtype=np.float64).reshape(-1, 3)
    norm = np.linalg.norm(n, axis=1)
    if np.any(norm < 1.0e-14):
        raise ValueError("interface normal must be non-zero")
    n = n / norm[:, None]
    helper = np.tile(np.array([1.0, 0.0, 0.0]), (n.shape[0], 1))
    helper[np.abs(n[:, 0]) > 0.9] = np.array([0.0, 1.0, 0.0])
    t1 = np.cross(helper, n)
    t1 = t1 / np.linalg.norm(t1, axis=1)[:, None]
    t2 = np.cross(n, t1)
    return n, t1, t2


def _chen2021_host_batch(s_basis, z_n, params: Chen2021HostParams):
    """Vectorised frictionless trial at frozen ``z_n``."""
    s_n = s_basis[:, 0]
    s_t1 = s_basis[:, 1]
    s_t2 = s_basis[:, 2]
    sn_pos = np.maximum(s_n, 0.0)
    sn_neg = np.minimum(s_n, 0.0)
    st2n = s_t1 * s_t1 + s_t2 * s_t2
    q = np.sqrt((sn_pos / params.s0n) ** 2 + st2n / (params.s0t * params.s0t))
    soft = q > 1.0
    q_safe = np.where(soft, q, 1.0)
    zhat = np.where(soft, np.minimum(1.0, (q - 1.0) / (params.eta * q_safe)), 0.0)
    z = np.maximum(z_n, zhat)
    k = s_basis.shape[0]
    t = np.empty((k, 3), dtype=np.float64)
    t[:, 0] = params.K_n * sn_neg + (1.0 - z) * params.K_n * sn_pos
    t[:, 1] = (1.0 - z) * params.K_t * s_t1
    t[:, 2] = (1.0 - z) * params.K_t * s_t2
    c = np.zeros((k, 3, 3), dtype=np.float64)
    c[:, 0, 0] = np.where(s_n > 0.0, (1.0 - z) * params.K_n, params.K_n)
    c[:, 1, 1] = (1.0 - z) * params.K_t
    c[:, 2, 2] = (1.0 - z) * params.K_t
    active = soft & (zhat < 1.0) & (zhat >= z_n)
    if np.any(active):
        inv = np.where(active, 1.0 / (params.eta * q_safe * q_safe), 0.0)
        dq = np.zeros((k, 3), dtype=np.float64)
        dq[:, 0] = np.where(s_n > 0.0, sn_pos / (q_safe * params.s0n * params.s0n), 0.0)
        dq[:, 1] = s_t1 / (q_safe * params.s0t * params.s0t)
        dq[:, 2] = s_t2 / (q_safe * params.s0t * params.s0t)
        v = np.empty((k, 3), dtype=np.float64)
        v[:, 0] = params.K_n * sn_pos
        v[:, 1] = params.K_t * s_t1
        v[:, 2] = params.K_t * s_t2
        dz = inv[:, None] * dq
        c -= v[:, :, None] * dz[:, None, :]
    return t, c, z, zhat, q


class _BatchContext:
    """Per-voxel geometry/material constants shared by every batch evaluation."""

    __slots__ = (
        "C_m",
        "C_y",
        "a_gamma",
        "a_over",
        "eps_bar",
        "f_matrix",
        "f_over",
        "f_yarn",
        "free_is_yarn",
        "g_m",
        "g_y",
        "law_m",
        "law_y",
        "n",
        "n_n",
        "params",
        "q_basis",
        "s1",
        "s2",
        "t1",
        "t2",
        "z_n",
    )

    def __init__(
        self,
        eps_bar,
        C_yarn,
        C_matrix,
        f_yarn,
        f_matrix,
        a_gamma,
        normals,
        z_n,
        params,
        g_yarn=None,
        g_matrix=None,
        split_yarn="scalar",
        split_matrix="scalar",
    ):
        self.eps_bar = np.ascontiguousarray(eps_bar, dtype=np.float64).reshape(-1, 3, 3)
        k = self.eps_bar.shape[0]
        self.f_yarn = np.asarray(f_yarn, dtype=np.float64).reshape(k)
        self.f_matrix = np.asarray(f_matrix, dtype=np.float64).reshape(k)
        self.a_gamma = np.asarray(a_gamma, dtype=np.float64).reshape(k)
        self.z_n = np.asarray(z_n, dtype=np.float64).reshape(k)
        if np.any(np.minimum(self.f_yarn, self.f_matrix) <= 0.0) or np.any(
            np.abs(self.f_yarn + self.f_matrix - 1.0) > 1.0e-8
        ):
            raise ValueError("bulk fractions must be positive and sum to 1")
        if np.any(self.a_gamma <= 0.0):
            raise ValueError("a_Gamma must be positive")
        self.C_y = np.asarray(C_yarn, dtype=np.float64)
        self.C_m = np.asarray(C_matrix, dtype=np.float64)
        self.law_y = resolve_constituent_split(self.C_y, split_yarn)
        self.law_m = resolve_constituent_split(self.C_m, split_matrix)
        # ``None`` -> exactly 1.0 (bitwise undegraded).
        self.g_y = (
            np.ones(k, dtype=np.float64)
            if g_yarn is None
            else np.asarray(g_yarn, dtype=np.float64).reshape(k)
        )
        self.g_m = (
            np.ones(k, dtype=np.float64)
            if g_matrix is None
            else np.asarray(g_matrix, dtype=np.float64).reshape(k)
        )
        if np.any(self.g_y <= 0.0) or np.any(self.g_m <= 0.0):
            raise ValueError(
                "constituent degradations must be positive; a zero residual stiffness "
                "makes the local laminate Jacobian singular"
            )
        self.params = params
        n, t1, t2 = _interface_frames(normals)
        self.n, self.t1, self.t2 = n, t1, t2
        self.q_basis = np.stack((n, t1, t2), axis=2)
        self.n_n = n[:, :, None] * n[:, None, :]
        self.s1 = n[:, :, None] * t1[:, None, :] + t1[:, :, None] * n[:, None, :]
        self.s2 = n[:, :, None] * t2[:, None, :] + t2[:, :, None] * n[:, None, :]
        self.free_is_yarn = self.f_yarn >= self.f_matrix
        f_free = np.where(self.free_is_yarn, self.f_yarn, self.f_matrix)
        f_oth = 1.0 - f_free
        self.f_over = f_free / f_oth
        self.a_over = self.a_gamma / f_oth


def _select(mask, a, b):
    return np.where(mask.reshape((-1,) + (1,) * (a.ndim - 1)), a, b)


def _strain_from_anti_batch(eps_par, anti, ctx):
    return (
        eps_par
        + anti[:, 0, None, None] * ctx.n_n
        + anti[:, 1, None, None] * ctx.s1
        + anti[:, 2, None, None] * ctx.s2
    )


def _residual_fields_batch(q, ctx):
    """Batched twin of :func:`_residual_fields` (identical six equations)."""
    n = ctx.n
    eye = np.eye(3, dtype=np.float64)
    proj = eye[None, :, :] - ctx.n_n
    eps_par = np.einsum("kia,kab,kbj->kij", proj, ctx.eps_bar, proj)
    anti_bar = np.stack(
        (
            np.einsum("ki,kij,kj->k", n, ctx.eps_bar, n),
            np.einsum("ki,kij,kj->k", ctx.t1, ctx.eps_bar, n),
            np.einsum("ki,kij,kj->k", ctx.t2, ctx.eps_bar, n),
        ),
        axis=1,
    )
    s_basis = q[:, 3:6]
    jump_anti = ctx.a_gamma[:, None] * np.stack(
        (s_basis[:, 0], 0.5 * s_basis[:, 1], 0.5 * s_basis[:, 2]), axis=1
    )
    a_free = q[:, 0:3]
    f_free = np.where(ctx.free_is_yarn, ctx.f_yarn, ctx.f_matrix)
    f_oth = 1.0 - f_free
    a_oth = (anti_bar - f_free[:, None] * a_free - jump_anti) / f_oth[:, None]
    eps_free = _strain_from_anti_batch(eps_par, a_free, ctx)
    eps_oth = _strain_from_anti_batch(eps_par, a_oth, ctx)
    eps_y = _select(ctx.free_is_yarn, eps_free, eps_oth)
    eps_m = _select(ctx.free_is_yarn, eps_oth, eps_free)
    sig_y, psi_y_plus, psi_y_minus = ctx.law_y.response_batch(eps_y, ctx.g_y)
    sig_m, psi_m_plus, psi_m_minus = ctx.law_m.response_batch(eps_m, ctx.g_m)
    t_y = np.einsum("kij,kj->ki", sig_y, n)
    t_m = np.einsum("kij,kj->ki", sig_m, n)
    t_basis, dt_ds, z, zhat, opening_q = _chen2021_host_batch(s_basis, ctx.z_n, ctx.params)
    t_law = np.einsum("kij,kj->ki", ctx.q_basis, t_basis)
    g = np.concatenate([t_y - t_m, t_y - t_law], axis=1)
    sig_bar = ctx.f_yarn[:, None, None] * sig_y + ctx.f_matrix[:, None, None] * sig_m
    s_vec = np.einsum("kij,kj->ki", ctx.q_basis, s_basis)
    jump = (
        ctx.a_gamma[:, None, None]
        * 0.5
        * (s_vec[:, :, None] * n[:, None, :] + n[:, :, None] * s_vec[:, None, :])
    )
    kin = ctx.eps_bar - (
        ctx.f_yarn[:, None, None] * eps_y + ctx.f_matrix[:, None, None] * eps_m + jump
    )
    return {
        "g": g,
        "sig_bar": sig_bar,
        "sig_y": sig_y,
        "sig_m": sig_m,
        "eps_y": eps_y,
        "eps_m": eps_m,
        "psi_y_plus": psi_y_plus,
        "psi_y_minus": psi_y_minus,
        "psi_m_plus": psi_m_plus,
        "psi_m_minus": psi_m_minus,
        "lin_y": ctx.law_y.linearize_batch(eps_y, ctx.g_y),
        "lin_m": ctx.law_m.linearize_batch(eps_m, ctx.g_m),
        "closed_y": ctx.law_y.closed_mask_batch(eps_y),
        "closed_m": ctx.law_m.closed_mask_batch(eps_m),
        "s": s_vec,
        "s_basis": s_basis,
        "t": t_law,
        "t_basis": t_basis,
        "dt_ds": dt_ds,
        "z": z,
        "zhat": zhat,
        "opening_q": opening_q,
        "kin": kin,
        "eps_par": eps_par,
    }


def _voigt6_batch(sym33):
    return np.stack(
        (
            sym33[:, 0, 0],
            sym33[:, 1, 1],
            sym33[:, 2, 2],
            sym33[:, 0, 1],
            sym33[:, 0, 2],
            sym33[:, 1, 2],
        ),
        axis=1,
    )


def _column_blocks(deps_free, deps_oth, ctx, lin_y, lin_m):
    """Constituent stress/traction sensitivities for one perturbation column."""
    deps_y = _select(ctx.free_is_yarn, deps_free, deps_oth)
    deps_m = _select(ctx.free_is_yarn, deps_oth, deps_free)
    dsig_y = lin_y(deps_y)
    dsig_m = lin_m(deps_m)
    dty = np.einsum("kij,kj->ki", dsig_y, ctx.n)
    dtm = np.einsum("kij,kj->ki", dsig_m, ctx.n)
    dsig = ctx.f_yarn[:, None, None] * dsig_y + ctx.f_matrix[:, None, None] * dsig_m
    return dty, dtm, dsig


def _analytic_g_q_batch(state, ctx):
    """Batched twin of :func:`_analytic_g_q` at frozen ``z_n``."""
    k = ctx.eps_bar.shape[0]
    g_q = np.zeros((k, 6, 6), dtype=np.float64)
    sig_q = np.zeros((k, 6, 6), dtype=np.float64)
    dt_global = np.einsum("kij,kjl->kil", ctx.q_basis, state["dt_ds"])
    zeros33 = np.zeros((k, 3, 3), dtype=np.float64)
    tensors = (ctx.n_n, ctx.s1, ctx.s2)
    for col in range(6):
        if col < 3:
            base = tensors[col]
            deps_free = base
            deps_oth = -ctx.f_over[:, None, None] * base
            dt_law = None
        else:
            s_idx = col - 3
            scale = 1.0 if s_idx == 0 else 0.5
            base = tensors[s_idx]
            deps_free = zeros33
            deps_oth = -(ctx.a_over * scale)[:, None, None] * base
            dt_law = dt_global[:, :, s_idx]
        dty, dtm, dsig = _column_blocks(deps_free, deps_oth, ctx, state["lin_y"], state["lin_m"])
        g_q[:, 0:3, col] = dty - dtm
        g_q[:, 3:6, col] = dty if dt_law is None else dty - dt_law
        sig_q[:, :, col] = _voigt6_batch(dsig)
    return g_q, sig_q


def _analytic_eps_columns_batch(state, ctx):
    """Analytic ``dg/deps_bar`` and ``dsigma_bar/deps_bar`` (Pattern-2) at frozen ``q_l``."""
    k = ctx.eps_bar.shape[0]
    g_eps = np.zeros((k, 6, 6), dtype=np.float64)
    sig_eps = np.zeros((k, 6, 6), dtype=np.float64)
    eye = np.eye(3, dtype=np.float64)
    proj = eye[None, :, :] - ctx.n_n
    f_free = np.where(ctx.free_is_yarn, ctx.f_yarn, ctx.f_matrix)
    f_oth = 1.0 - f_free
    for alpha in range(6):
        e_a = _unit_voigt_strain(alpha)
        deps_par = np.einsum("kia,ab,kbj->kij", proj, e_a, proj)
        anti = np.stack(
            (
                np.einsum("ki,ij,kj->k", ctx.n, e_a, ctx.n),
                np.einsum("ki,ij,kj->k", ctx.t1, e_a, ctx.n),
                np.einsum("ki,ij,kj->k", ctx.t2, e_a, ctx.n),
            ),
            axis=1,
        )
        deps_free = deps_par
        deps_oth = deps_par + _strain_from_anti_batch(
            np.zeros_like(deps_par), anti / f_oth[:, None], ctx
        )
        dty, dtm, dsig = _column_blocks(deps_free, deps_oth, ctx, state["lin_y"], state["lin_m"])
        g_eps[:, 0:3, alpha] = dty - dtm
        g_eps[:, 3:6, alpha] = dty
        sig_eps[:, :, alpha] = _voigt6_batch(dsig)
    return g_eps, sig_eps


def _analytic_degradation_columns_batch(state, ctx):
    """``dg/dg_yarn`` and ``dg/dg_matrix`` at frozen ``q``, ``eps_bar`` and branch.

    ``dg/dg_y = [dt_y/dg_y ; dt_y/dg_y]``, ``dg/dg_m = [-dt_m/dg_m ; 0]``. The laws are
    affine in ``g``, so ``dsigma/dg = sigma(g=1) - sigma(g=0) = sigma^+`` exactly; it is
    also returned for the psi-drive chain rule.
    """
    ones_y = np.ones_like(ctx.g_y)
    ones_m = np.ones_like(ctx.g_m)
    zeros_y = np.zeros_like(ctx.g_y)
    zeros_m = np.zeros_like(ctx.g_m)
    sig_y_plus = (
        ctx.law_y.response_batch(state["eps_y"], ones_y)[0]
        - ctx.law_y.response_batch(state["eps_y"], zeros_y)[0]
    )
    sig_m_plus = (
        ctx.law_m.response_batch(state["eps_m"], ones_m)[0]
        - ctx.law_m.response_batch(state["eps_m"], zeros_m)[0]
    )
    dty = np.einsum("kij,kj->ki", sig_y_plus, ctx.n)
    dtm = np.einsum("kij,kj->ki", sig_m_plus, ctx.n)
    zero3 = np.zeros_like(dtm)
    g_gy = np.concatenate([dty, dty], axis=1)
    g_gm = np.concatenate([-dtm, zero3], axis=1)
    return g_gy, g_gm, sig_y_plus, sig_m_plus


def _strain_columns_from_q_batch(dq, ctx):
    """``(d eps_free, d eps_oth)`` for a perturbation ``dq`` at frozen ``eps_bar``."""
    f_free = np.where(ctx.free_is_yarn, ctx.f_yarn, ctx.f_matrix)
    f_oth = 1.0 - f_free
    d_a_free = dq[:, 0:3]
    d_s = dq[:, 3:6]
    d_jump_anti = ctx.a_gamma[:, None] * np.stack(
        (d_s[:, 0], 0.5 * d_s[:, 1], 0.5 * d_s[:, 2]), axis=1
    )
    d_a_oth = (-f_free[:, None] * d_a_free - d_jump_anti) / f_oth[:, None]
    zeros = np.zeros_like(ctx.n_n)
    return (
        _strain_from_anti_batch(zeros, d_a_free, ctx),
        _strain_from_anti_batch(zeros, d_a_oth, ctx),
    )


def local_czm_drive_derivative_batch(state, ctx, dg_yarn, dg_matrix):
    """IFT derivative ``dq/dd = -g_q^-1 dg/dd`` of the recovered drive quantities.

    ``dg_yarn``/``dg_matrix`` are the degradation slopes ``dg_a/dd`` of the same scalar
    damage (summed into one RHS). Returns ``(dtrace_yarn, dtrace_matrix, dpsi_plus_yarn,
    dpsi_plus_matrix)``. Contact, closed set and ``z_n`` are fixed; reject on a flip.
    """
    dg_yarn = np.asarray(dg_yarn, dtype=np.float64)
    dg_matrix = np.asarray(dg_matrix, dtype=np.float64)
    g_q, _sig_q = _analytic_g_q_batch(state, ctx)
    g_gy, g_gm, sig_y_plus, sig_m_plus = _analytic_degradation_columns_batch(state, ctx)
    rhs = g_gy * dg_yarn[:, None] + g_gm * dg_matrix[:, None]
    try:
        dq = -np.linalg.solve(g_q, rhs[:, :, None])[:, :, 0]
    except np.linalg.LinAlgError as exc:
        raise RuntimeError("local CZM drive-derivative solve failed") from exc
    deps_free, deps_oth = _strain_columns_from_q_batch(dq, ctx)
    deps_y = _select(ctx.free_is_yarn, deps_free, deps_oth)
    deps_m = _select(ctx.free_is_yarn, deps_oth, deps_free)
    return (
        np.trace(deps_y, axis1=1, axis2=2),
        np.trace(deps_m, axis1=1, axis2=2),
        np.einsum("kij,kij->k", sig_y_plus, deps_y),
        np.einsum("kij,kij->k", sig_m_plus, deps_m),
    )


@dataclass
class LocalCZMBatchResult:
    """Batched host evaluation of the surface-jump laminate solve."""

    stress_bar: np.ndarray
    C_alg_p2: np.ndarray
    s: np.ndarray
    s_basis: np.ndarray
    t: np.ndarray
    t_basis: np.ndarray
    z: np.ndarray
    zhat: np.ndarray
    opening_q: np.ndarray
    eps_yarn: np.ndarray
    eps_matrix: np.ndarray
    sigma_yarn: np.ndarray
    sigma_matrix: np.ndarray
    q_l: np.ndarray
    traction_residual: np.ndarray
    kinematics_residual: np.ndarray
    converged: np.ndarray
    iterations: int
    #: Split energies at the recovered constituent strains, ``(k,)`` each.
    psi_plus_yarn: np.ndarray | None = None
    psi_minus_yarn: np.ndarray | None = None
    psi_plus_matrix: np.ndarray | None = None
    psi_minus_matrix: np.ndarray | None = None
    #: Per-voxel closed-set bitmasks, ``(k,)`` int32; ``0`` under the scalar law.
    closed_yarn: np.ndarray | None = None
    closed_matrix: np.ndarray | None = None
    #: Local ``d/dd`` of the drive quantities (only with ``dg_yarn``/``dg_matrix``); no global term.
    dtrace_yarn: np.ndarray | None = None
    dtrace_matrix: np.ndarray | None = None
    dpsi_plus_yarn: np.ndarray | None = None
    dpsi_plus_matrix: np.ndarray | None = None


def solve_local_czm_batch(
    eps_bar,
    C_yarn,
    C_matrix,
    f_yarn,
    f_matrix,
    a_gamma,
    normals,
    z_n,
    params: Chen2021HostParams,
    q_l=None,
    *,
    g_yarn=None,
    g_matrix=None,
    split_yarn="scalar",
    split_matrix="scalar",
    max_iter=_NEWTON_MAX_ITER,
    residual_tol=None,
    return_tangent=True,
    dg_yarn=None,
    dg_matrix=None,
):
    """Safeguarded Newton on every voxel of a compact local-CZM record.

    Same equations and free-constituent rule as :func:`solve_local_czm`, per-voxel line
    search; returns the exact (unsymmetrised) Pattern-2 tangent. ``g_yarn``/``g_matrix``
    are ``(k,)`` arrays or ``None``.
    """
    ctx = _BatchContext(
        eps_bar,
        C_yarn,
        C_matrix,
        f_yarn,
        f_matrix,
        a_gamma,
        normals,
        z_n,
        params,
        g_yarn=g_yarn,
        g_matrix=g_matrix,
        split_yarn=split_yarn,
        split_matrix=split_matrix,
    )
    k = ctx.eps_bar.shape[0]
    if q_l is None:
        q = np.zeros((k, 6), dtype=np.float64)
        q[:, 0] = np.einsum("ki,kij,kj->k", ctx.n, ctx.eps_bar, ctx.n)
        q[:, 1] = np.einsum("ki,kij,kj->k", ctx.t1, ctx.eps_bar, ctx.n)
        q[:, 2] = np.einsum("ki,kij,kj->k", ctx.t2, ctx.eps_bar, ctx.n)
    else:
        q = np.array(q_l, dtype=np.float64).reshape(k, 6)
    scale = float(min(params.t0n, params.t0t))
    if residual_tol is None:
        residual_tol = 1.0e-10 * max(scale, 1.0)
    state = _residual_fields_batch(q, ctx)
    rnorm = np.linalg.norm(state["g"], axis=1)
    it = 0
    for it in range(1, int(max_iter) + 1):
        done = rnorm <= residual_tol
        if bool(np.all(done)):
            break
        _ = it
        g_q, _ = _analytic_g_q_batch(state, ctx)
        dq = np.zeros((k, 6), dtype=np.float64)
        live = ~done
        try:
            dq[live] = -np.linalg.solve(g_q[live], state["g"][live][:, :, None])[:, :, 0]
        except np.linalg.LinAlgError as exc:
            raise RuntimeError("local CZM batch Jacobian is singular") from exc
        alpha = np.ones(k, dtype=np.float64)
        accepted = done.copy()
        for _ in range(_LS_MAX):
            trial = ~accepted
            if not bool(np.any(trial)):
                break
            q_try = q.copy()
            q_try[trial] += alpha[trial, None] * dq[trial]
            st_try = _residual_fields_batch(q_try, ctx)
            r_try = np.linalg.norm(st_try["g"], axis=1)
            ok = trial & (r_try <= rnorm * (1.0 - _LS_C * alpha))
            if np.any(ok):
                q[ok] = q_try[ok]
                accepted |= ok
            shrink = trial & ~ok
            alpha[shrink] *= 0.5
        stalled = ~accepted
        if np.any(stalled):
            # As in the scalar path: take the last trial step and let the convergence gate judge.
            q[stalled] += alpha[stalled, None] * dq[stalled]
        state = _residual_fields_batch(q, ctx)
        rnorm = np.linalg.norm(state["g"], axis=1)
    converged = rnorm <= residual_tol
    if return_tangent:
        g_q, sig_q = _analytic_g_q_batch(state, ctx)
        g_eps, sig_eps = _analytic_eps_columns_batch(state, ctx)
        try:
            cond = sig_eps - sig_q @ np.linalg.solve(g_q, g_eps)
        except np.linalg.LinAlgError as exc:
            raise RuntimeError("local CZM batch condensed-tangent solve failed") from exc
    else:
        cond = np.zeros((k, 6, 6), dtype=np.float64)
    drive_derivative = (None, None, None, None)
    if dg_yarn is not None or dg_matrix is not None:
        zeros = np.zeros(k, dtype=np.float64)
        drive_derivative = local_czm_drive_derivative_batch(
            state,
            ctx,
            zeros if dg_yarn is None else np.broadcast_to(dg_yarn, (k,)),
            zeros if dg_matrix is None else np.broadcast_to(dg_matrix, (k,)),
        )
    return LocalCZMBatchResult(
        stress_bar=state["sig_bar"],
        C_alg_p2=cond,
        s=state["s"],
        s_basis=state["s_basis"],
        t=state["t"],
        t_basis=state["t_basis"],
        z=state["z"],
        zhat=state["zhat"],
        opening_q=state["opening_q"],
        eps_yarn=state["eps_y"],
        eps_matrix=state["eps_m"],
        sigma_yarn=state["sig_y"],
        sigma_matrix=state["sig_m"],
        q_l=q,
        traction_residual=rnorm / max(scale, 1.0),
        kinematics_residual=np.max(np.abs(state["kin"]), axis=(1, 2)),
        converged=converged,
        iterations=int(it),
        psi_plus_yarn=state["psi_y_plus"],
        psi_minus_yarn=state["psi_y_minus"],
        psi_plus_matrix=state["psi_m_plus"],
        psi_minus_matrix=state["psi_m_minus"],
        closed_yarn=state["closed_y"],
        closed_matrix=state["closed_m"],
        dtrace_yarn=drive_derivative[0],
        dtrace_matrix=drive_derivative[1],
        dpsi_plus_yarn=drive_derivative[2],
        dpsi_plus_matrix=drive_derivative[3],
    )


def kinematics_reconstructed(result: LocalCZMResult, a_gamma, normal_xyz, f_yarn, f_matrix):
    """``f_y eps_y + f_m eps_m + a_Gamma sym(s (x) n)`` from recovered fields."""
    n, _t1, _t2 = interface_frame(normal_xyz)
    return (
        float(f_yarn) * result.eps_yarn
        + float(f_matrix) * result.eps_matrix
        + float(a_gamma) * _sym_s_n(result.s, n)
    )


__all__ = [
    "LocalCZMBatchResult",
    "LocalCZMResult",
    "interface_frame",
    "kinematics_reconstructed",
    "power_identity_residual",
    "resolve_chen2021_params",
    "solve_local_czm",
    "solve_local_czm_batch",
]
