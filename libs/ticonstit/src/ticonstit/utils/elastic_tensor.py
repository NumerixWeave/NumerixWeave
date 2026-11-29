"""Host-side elastic 4-tensor / Voigt / Mandel conversions.

Voigt order is ``(00, 11, 22, 01, 02, 12)``. Pattern-2 scales shear *columns*
by 2 so that ``σ_6 = C_P2 @ ε_6`` for a tensorial 6-vector. Symmetry and SPD
are checked on the 4-tensor or its Mandel matrix, never on Pattern-2.
"""

from __future__ import annotations

from types import MappingProxyType

import numpy as np

VOIGT_INDICES: tuple[tuple[int, int], ...] = (
    (0, 0),
    (1, 1),
    (2, 2),
    (0, 1),
    (0, 2),
    (1, 2),
)

_SHEAR_WEIGHT = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0], dtype=np.float64)


def _as_c4(C, name: str = "C4") -> np.ndarray:
    C4 = np.asarray(C, dtype=np.float64)
    if C4.shape != (3, 3, 3, 3):
        raise ValueError(f"{name} must have shape (3, 3, 3, 3), got {C4.shape}")
    if not np.all(np.isfinite(C4)):
        raise ValueError(f"{name} must be finite")
    return C4


def _as_c6(C, name: str = "C6") -> np.ndarray:
    C6 = np.asarray(C, dtype=np.float64)
    if C6.shape != (6, 6):
        raise ValueError(f"{name} must have shape (6, 6), got {C6.shape}")
    if not np.all(np.isfinite(C6)):
        raise ValueError(f"{name} must be finite")
    return C6


def voigt_pattern1_to_tensor4(C6: np.ndarray) -> np.ndarray:
    """Lift a Pattern-1 (tensorial, unscaled) 6×6 stiffness to a 4-tensor."""
    C6 = _as_c6(C6, "Pattern-1 Voigt matrix")
    C4 = np.zeros((3, 3, 3, 3), dtype=np.float64)
    for a, (i, j) in enumerate(VOIGT_INDICES):
        for b, (k, l) in enumerate(VOIGT_INDICES):
            val = C6[a, b]
            C4[i, j, k, l] = val
            C4[j, i, k, l] = val
            C4[i, j, l, k] = val
            C4[j, i, l, k] = val
    return C4


def tensor4_to_voigt_pattern1(C4: np.ndarray) -> np.ndarray:
    """Project a 4-tensor to Pattern-1: ``C6[α,β] = C_ijkl`` (no shear scale)."""
    C4 = _as_c4(C4)
    C6 = np.zeros((6, 6), dtype=np.float64)
    for a, (i, j) in enumerate(VOIGT_INDICES):
        for b, (k, l) in enumerate(VOIGT_INDICES):
            C6[a, b] = C4[i, j, k, l]
    return C6


def tensor4_to_voigt_pattern2(C4: np.ndarray) -> np.ndarray:
    """Project a 4-tensor to Pattern-2: ``C6[α,β] = w_β C_ijkl``.

    ``w_β = 1`` if ``k = l`` else ``2``. The 6×6 matrix is generally not
    symmetric and is never the source of truth for symmetry or SPD.
    """
    C4 = _as_c4(C4)
    C6 = np.zeros((6, 6), dtype=np.float64)
    for a, (i, j) in enumerate(VOIGT_INDICES):
        for b, (k, l) in enumerate(VOIGT_INDICES):
            weight = 1.0 if k == l else 2.0
            C6[a, b] = C4[i, j, k, l] * weight
    return C6


def tensor4_to_mandel(C4: np.ndarray) -> np.ndarray:
    """Orthonormal Mandel 6×6: ``(C_M)_{αβ} = √(w_α w_β) C_ijkl``."""
    C4 = _as_c4(C4)
    scale = np.sqrt(_SHEAR_WEIGHT)
    C6 = np.zeros((6, 6), dtype=np.float64)
    for a, (i, j) in enumerate(VOIGT_INDICES):
        for b, (k, l) in enumerate(VOIGT_INDICES):
            C6[a, b] = scale[a] * scale[b] * C4[i, j, k, l]
    return C6


def mandel_to_tensor4(C_mandel: np.ndarray) -> np.ndarray:
    """Inverse of :func:`tensor4_to_mandel` (minor-symmetric lift)."""
    C_mandel = _as_c6(C_mandel, "Mandel matrix")
    scale = np.sqrt(_SHEAR_WEIGHT)
    C6_p1 = C_mandel / np.outer(scale, scale)
    return voigt_pattern1_to_tensor4(C6_p1)


def isotropic_C4(lam: float, mu: float) -> np.ndarray:
    """Isotropic stiffness ``C_ijkl = λ δ_ij δ_kl + μ (δ_ik δ_jl + δ_il δ_jk)``."""
    lam_f = float(lam)
    mu_f = float(mu)
    if not np.isfinite(lam_f) or not np.isfinite(mu_f):
        raise ValueError("λ and μ must be finite")
    eye = np.eye(3, dtype=np.float64)
    return lam_f * np.einsum("ij,kl->ijkl", eye, eye) + mu_f * (
        np.einsum("ik,jl->ijkl", eye, eye) + np.einsum("il,jk->ijkl", eye, eye)
    )


def lame_from_KG(K: float, G: float) -> tuple[float, float]:
    """Lamé pair ``(λ, μ)`` from bulk and shear moduli."""
    K_f = float(K)
    G_f = float(G)
    if not np.isfinite(K_f) or not np.isfinite(G_f):
        raise ValueError("K and G must be finite")
    return K_f - (2.0 / 3.0) * G_f, G_f


def lame_from_Ev(E: float, nu: float) -> tuple[float, float]:
    """Lamé pair ``(λ, μ)`` from Young's modulus and Poisson's ratio."""
    E_f = float(E)
    nu_f = float(nu)
    if not np.isfinite(E_f) or not np.isfinite(nu_f):
        raise ValueError("E and ν must be finite")
    denom_mu = 2.0 * (1.0 + nu_f)
    denom_lam = (1.0 + nu_f) * (1.0 - 2.0 * nu_f)
    if denom_mu == 0.0 or denom_lam == 0.0:
        raise ValueError("E, ν yield a vanishing Lamé denominator")
    return E_f * nu_f / denom_lam, E_f / denom_mu


def isotropic_C4_from_KG(K: float, G: float) -> np.ndarray:
    return isotropic_C4(*lame_from_KG(K, G))


def isotropic_C4_from_Ev(E: float, nu: float) -> np.ndarray:
    return isotropic_C4(*lame_from_Ev(E, nu))


def bulk_modulus_from_tensor4(C4: np.ndarray) -> float:
    """Return ``K_eff = (1/9) C_iijj``, basis-independent and exactly ``K`` for an isotropic ``C``."""
    C4 = _as_c4(C4)
    return float(np.einsum("iijj->", C4)) / 9.0


def shear_modulus_from_tensor4(C4: np.ndarray) -> float:
    """Return ``mu_eff = (C_ijij − C_iijj/3)/10``, exactly ``mu`` for an isotropic ``C``.

    With :func:`bulk_modulus_from_tensor4` it is the L2 projection of ``C`` onto
    the isotropic family; for an anisotropic ``C`` a classical Amor split built on
    it is not the Amor split of ``C`` (use the modal split).
    """
    C4 = _as_c4(C4)
    return float(np.einsum("ijij->", C4) - np.einsum("iijj->", C4) / 3.0) / 10.0


def bulk_modulus_from_voigt_pattern2(C6: np.ndarray) -> float:
    """:func:`bulk_modulus_from_tensor4` from a Pattern-2 (or Pattern-1) 6×6: the normal block needs no weight correction."""
    C6 = _as_c6(C6, "Pattern-2 Voigt matrix")
    return float(C6[:3, :3].sum()) / 9.0


def bulk_modulus_from_voigt_pattern2_batch(C6_batch: np.ndarray) -> np.ndarray:
    """Vectorised :func:`bulk_modulus_from_voigt_pattern2` over ``(n, 6, 6)``; returns ``(n,)``."""
    C = np.asarray(C6_batch, dtype=np.float64)
    if C.ndim != 3 or C.shape[1:] != (6, 6):
        raise ValueError(f"C6_batch must have shape (n, 6, 6), got {C.shape}")
    if not np.all(np.isfinite(C)):
        raise ValueError("C6_batch must be finite")
    return C[:, :3, :3].sum(axis=(1, 2)) / 9.0


def validate_minor_major_symmetry(C4: np.ndarray, *, atol: float = 1e-10) -> None:
    """Raise if ``C4`` lacks minor (``ij``/``kl``) or major (``ijkl↔klij``) symmetry."""
    C4 = _as_c4(C4)
    if not np.allclose(C4, np.swapaxes(C4, 0, 1), atol=atol, rtol=0.0):
        raise ValueError("C4 lacks minor symmetry C_ijkl = C_jikl")
    if not np.allclose(C4, np.swapaxes(C4, 2, 3), atol=atol, rtol=0.0):
        raise ValueError("C4 lacks minor symmetry C_ijkl = C_ijlk")
    if not np.allclose(C4, np.transpose(C4, (2, 3, 0, 1)), atol=atol, rtol=0.0):
        raise ValueError("C4 lacks major symmetry C_ijkl = C_klij")


def validate_spd_mandel(C4: np.ndarray, *, eig_floor: float = 0.0) -> None:
    """SPD check on the Mandel 6×6 of ``C4``. Never Cholesky a Pattern-2 matrix."""
    C4 = _as_c4(C4)
    C_mandel = tensor4_to_mandel(C4)
    if not np.allclose(C_mandel, C_mandel.T, atol=1e-10, rtol=0.0):
        raise ValueError("Mandel matrix is not symmetric; C4 lacks major symmetry")
    evals = np.linalg.eigvalsh(C_mandel)
    if evals.min() <= eig_floor:
        raise ValueError(f"C4 is not Mandel-SPD (min eigenvalue {evals.min()!r} <= {eig_floor!r})")


def acoustic_tensor(C4: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Acoustic (Christoffel) tensor ``Γ_ik = C_ijkl n_j n_l`` for the unit direction of ``direction``.

    The plane-wave speeds along ``n`` are ``sqrt(eig(Γ) / ρ)``.
    """
    C4 = _as_c4(C4)
    n = np.asarray(direction, dtype=np.float64)
    norm = np.linalg.norm(n)
    if n.shape != (3,) or not np.isfinite(norm) or norm == 0.0:
        raise ValueError(f"direction must be a finite nonzero 3-vector, got {direction!r}")
    n = n / norm
    return np.einsum("ijkl,j,l->ik", C4, n, n)


def max_acoustic_modulus_bound(C4: np.ndarray) -> float:
    """Upper bound on ``max_n λ_max(Γ(n))`` over all propagation directions ``n``.

    Two rigorous bounds hold for a stiffness with minor and major symmetry and a
    positive semidefinite Mandel matrix; the smaller one is returned:

    - Trace: ``Γ(n)`` is positive semidefinite, so ``λ_max(Γ) <= tr Γ(n) = n·V n <=
      λ_max(V)`` with ``V_jl = C_ijil``.
    - Mandel: ``a·Γ(n) a = S:C:S`` with ``S = sym(a⊗n)`` and ``|S|² = (1 + (a·n)²)/2 <= 1``
      for unit ``a`` and ``n``, so ``λ_max(Γ) <= λ_max(C_Mandel)``.

    Both are invariant under a rotation of the material (``V`` rotates as a second-order
    tensor, the Mandel matrix by an orthogonal 6×6 similarity), so a per-element
    orientation does not change the bound. The Mandel bound is never more than three times
    the true maximum: the leading Mandel eigentensor ``s`` (unit norm) has an eigenvalue of
    magnitude at least ``1/√3``, and choosing ``a`` and ``n`` along its eigenvector gives
    ``a·Γ(n) a >= λ_max(C_Mandel) (a·s n)² >= λ_max(C_Mandel) / 3``. The returned value is
    therefore within a factor 3 of the true maximum (``√3`` in wave speed); an isotropic
    stiffness with Poisson ratio 0.3 is bounded within 1.57 (1.25 in wave speed).

    Raises:
        ValueError: ``C4`` lacks minor or major symmetry (relative tolerance 1e-10) or has a
            negative Mandel eigenvalue.
    """
    C4 = _as_c4(C4)
    scale = float(np.max(np.abs(C4)))
    if scale == 0.0:
        return 0.0
    validate_minor_major_symmetry(C4 / scale)
    mandel = tensor4_to_mandel(C4)
    mandel = 0.5 * (mandel + mandel.T)
    eigenvalues = np.linalg.eigvalsh(mandel)
    if eigenvalues[0] < -1.0e-12 * scale:
        raise ValueError(
            f"stiffness is not positive semidefinite (Mandel eigenvalue {eigenvalues[0]!r})"
        )
    trace_tensor = np.einsum("ijil->jl", C4)
    trace_bound = float(np.linalg.eigvalsh(0.5 * (trace_tensor + trace_tensor.T))[-1])
    return min(float(eigenvalues[-1]), trace_bound)


def max_wave_speed_bound(C4: np.ndarray, rho: float) -> float:
    """Upper bound on the largest plane-wave speed ``sqrt(max_n λ_max(Γ(n)) / ρ)``.

    Uses :func:`max_acoustic_modulus_bound`, so it never underestimates the true maximum and
    exceeds it by at most a factor ``√3``. Units follow the inputs (Pa and kg/m³ give m/s).
    """
    density = float(rho)
    if not np.isfinite(density) or density <= 0.0:
        raise ValueError(f"rho must be finite and positive, got {rho!r}")
    return float(np.sqrt(max_acoustic_modulus_bound(C4) / density))


def contract_C4(C4: np.ndarray, strain: np.ndarray) -> np.ndarray:
    """``σ = C : ε`` for a 3×3 strain."""
    C4 = _as_c4(C4)
    eps = np.asarray(strain, dtype=np.float64)
    if eps.shape != (3, 3):
        raise ValueError(f"strain must have shape (3, 3), got {eps.shape}")
    return np.einsum("ijkl,kl->ij", C4, eps)


def contract_voigt_pattern2(C6: np.ndarray, strain: np.ndarray) -> np.ndarray:
    """Return the 3×3 stress ``σ = C : ε`` from a Pattern-2 6×6 and a 3×3 strain.

    The strain enters as the plain tensorial 6-vector (shears not doubled); Pattern-2
    is the convention model surfaces call ``is_eng=2``.
    """
    C6 = _as_c6(C6, "Pattern-2 Voigt matrix")
    eps = np.asarray(strain, dtype=np.float64)
    if eps.shape != (3, 3):
        raise ValueError(f"strain must have shape (3, 3), got {eps.shape}")
    e = 0.5 * (eps + eps.T)
    v6 = np.array([e[0, 0], e[1, 1], e[2, 2], e[0, 1], e[0, 2], e[1, 2]])
    s = C6 @ v6
    return np.array(
        [
            [s[0], s[3], s[4]],
            [s[3], s[1], s[5]],
            [s[4], s[5], s[2]],
        ]
    )


def strain_energy(C4: np.ndarray, strain: np.ndarray) -> float:
    """``ε : C : ε`` (twice the quadratic strain energy if ``C`` is major-symmetric)."""
    eps = np.asarray(strain, dtype=np.float64)
    return float(np.einsum("ij,ij->", eps, contract_C4(C4, eps)))


def orthotropic_C4_from_engineering_constants(
    E1: float,
    E2: float,
    E3: float,
    nu12: float,
    nu13: float,
    nu23: float,
    G12: float,
    G13: float,
    G23: float,
) -> np.ndarray:
    """Return the orthotropic stiffness 4-tensor from the nine engineering constants.

    Shear slots follow this module's Voigt order ``(xx, yy, zz, xy, xz, yz)``, so
    ``3 -> G12, 4 -> G13, 5 -> G23``. ``nu_ij = −ε_j/ε_i`` under uniaxial stress
    along ``i``, so ``S[i, j] = −nu_ij/E_i``. ``G23`` is independent (no
    transverse-isotropy relation imposed).

    Raises:
        ValueError: for a non-positive modulus or a stiffness that is not Mandel-SPD.
    """
    moduli = {
        "E1": E1,
        "E2": E2,
        "E3": E3,
        "G12": G12,
        "G13": G13,
        "G23": G23,
    }
    for name, value in moduli.items():
        v = float(value)
        if not np.isfinite(v) or v <= 0.0:
            raise ValueError(f"{name} must be finite and strictly positive, got {v!r}")
    for name, value in {"nu12": nu12, "nu13": nu13, "nu23": nu23}.items():
        if not np.isfinite(float(value)):
            raise ValueError(f"{name} must be finite, got {value!r}")

    E1_f, E2_f, E3_f = float(E1), float(E2), float(E3)
    S = np.zeros((6, 6), dtype=np.float64)
    S[0, 0] = 1.0 / E1_f
    S[1, 1] = 1.0 / E2_f
    S[2, 2] = 1.0 / E3_f
    S[0, 1] = S[1, 0] = -float(nu12) / E1_f
    S[0, 2] = S[2, 0] = -float(nu13) / E1_f
    S[1, 2] = S[2, 1] = -float(nu23) / E2_f
    # Shear diagonal 1/G, so the lifted tensor has C_1212 = G12 (not 2·G12).
    S[3, 3] = 1.0 / float(G12)
    S[4, 4] = 1.0 / float(G13)
    S[5, 5] = 1.0 / float(G23)

    try:
        C6 = np.linalg.inv(S)
    except np.linalg.LinAlgError as exc:  # pragma: no cover — guarded by SPD below
        raise ValueError("engineering constants give a singular compliance") from exc
    C6 = 0.5 * (C6 + C6.T)
    C4 = voigt_pattern1_to_tensor4(C6)
    validate_minor_major_symmetry(C4)
    try:
        validate_spd_mandel(C4)
    except ValueError as exc:
        raise ValueError(
            "engineering constants are not thermodynamically admissible "
            f"(stiffness is not Mandel-SPD): {exc}"
        ) from exc
    return C4


def isotropic_projection_KG(C4: np.ndarray) -> tuple[float, float]:
    """Return the Voigt (uniform-strain) isotropic projection ``(K, G)``: ``9K = C_iijj``, ``30G = 3C_ijij − C_iijj``.

    Exact on the isotropic family, an upper bound otherwise.
    """
    C4 = _as_c4(C4)
    c_iijj = float(np.einsum("iijj->", C4))
    c_ijij = float(np.einsum("ijij->", C4))
    K = c_iijj / 9.0
    G = (3.0 * c_ijij - c_iijj) / 30.0
    return K, G


def voigt_mixture_C4(
    stiffnesses: list[np.ndarray] | tuple[np.ndarray, ...],
    fractions: list[float] | tuple[float, ...] | np.ndarray,
) -> np.ndarray:
    """Voigt average ``C_V = Σ_p c_p C^{(p)}`` for two or more phases."""
    if len(stiffnesses) != len(fractions):
        raise ValueError("stiffnesses and fractions must have the same length")
    if len(stiffnesses) < 1:
        raise ValueError("voigt_mixture_C4 requires at least one phase")
    weights = np.asarray(fractions, dtype=np.float64)
    if not np.all(np.isfinite(weights)):
        raise ValueError("fractions must be finite")
    if np.any(weights < 0.0):
        raise ValueError("fractions must be non-negative")
    C_v = np.zeros((3, 3, 3, 3), dtype=np.float64)
    for C_p, c_p in zip(stiffnesses, weights, strict=True):
        C_v += float(c_p) * _as_c4(C_p, "mixture stiffness")
    return C_v


def voigt_pattern2_to_tensor4(C6: np.ndarray) -> np.ndarray:
    """Inverse of :func:`tensor4_to_voigt_pattern2` (minor-symmetric lift); no symmetry or SPD check.

    Pattern-2 is nonsymmetric: lift through this before any eigensolver.
    """
    C6 = _as_c6(C6, "Pattern-2 Voigt matrix")
    C6_p1 = C6 / _SHEAR_WEIGHT[np.newaxis, :]
    return voigt_pattern1_to_tensor4(C6_p1)


# Modal-Amor basis: mode a is opening (degraded) iff tr(M_a)·<ε, M_a> > 0; traceless
# modes are always degraded. Isotropic limit is Amor. SVD rank filters are absolute,
# because a relative filter reads the ~1e-16 roundoff of an exactly-zero complement as rank 1.

#: Hydrostatic direction ``h`` in Mandel order ``(00, 11, 22, 01, 02, 12)``.
MANDEL_HYDROSTATIC: np.ndarray = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
MANDEL_HYDROSTATIC.flags.writeable = False

#: Default tolerances of :func:`modal_amor_basis_from_c4`.
MODAL_AMOR_TOLERANCES: dict[str, float] = {
    "eigenvalue_rtol": 1.0e-10,
    "eigenvalue_atol": 0.0,
    "lambda_min_floor": 0.0,
    "trace_atol": 1.0e-10,
    "reconstruction_rtol": 2.0e-10,
    "reconstruction_atol": 0.0,
    "symmetry_rtol": 1.0e-10,
    "symmetry_atol": 0.0,
    "svd_rank_rtol": 1.0e-10,
    "sign_atol": 1.0e-14,
}


class ModalAmorBasis:
    """Immutable stiffness-eigenmode basis for the ``modal_amor`` split.

    Share one instance between the mechanical evaluator and the phase-field drive
    so that ``sigma = d psi / d eps`` holds.

    Attributes:
        C_mandel: operational ``C_hat = Σ_a v_a⊗v_a`` (6×6), applied in place of the input.
        eigenvalues: ``(6,)`` clustered eigenvalues, descending.
        modes, weighted_modes: ``(6, 6)`` unit and ``sqrt(lambda_a)``-weighted modes as rows.
        traces: ``(6,)`` ``tr(M_a) = m_a · h``; ``traceful_indices`` have ``|tr| > trace_atol``.
        skew_ratio, reconstruction_residual: relative Frobenius norms.
    """

    __slots__ = (
        "C_mandel",
        "cluster_sizes",
        "eigenvalues",
        "modes",
        "reconstruction_residual",
        "skew_ratio",
        "symmetrized",
        "tolerances",
        "traceful_indices",
        "traces",
        "weighted_modes",
    )

    def __init__(
        self,
        *,
        C_mandel: np.ndarray,
        eigenvalues: np.ndarray,
        modes: np.ndarray,
        weighted_modes: np.ndarray,
        traces: np.ndarray,
        traceful_indices: tuple[int, ...],
        cluster_sizes: tuple[int, ...],
        symmetrized: bool,
        skew_ratio: float,
        reconstruction_residual: float,
        tolerances: dict[str, float],
    ) -> None:
        for name, array in (
            ("C_mandel", C_mandel),
            ("eigenvalues", eigenvalues),
            ("modes", modes),
            ("weighted_modes", weighted_modes),
            ("traces", traces),
        ):
            frozen = np.array(array, dtype=np.float64)
            frozen.flags.writeable = False
            object.__setattr__(self, name, frozen)
        object.__setattr__(self, "traceful_indices", tuple(int(a) for a in traceful_indices))
        object.__setattr__(self, "cluster_sizes", tuple(int(k) for k in cluster_sizes))
        object.__setattr__(self, "symmetrized", bool(symmetrized))
        object.__setattr__(self, "skew_ratio", float(skew_ratio))
        object.__setattr__(self, "reconstruction_residual", float(reconstruction_residual))
        object.__setattr__(self, "tolerances", MappingProxyType(dict(tolerances)))

    def __setattr__(self, name: str, value: object) -> None:  # pragma: no cover - guard
        raise AttributeError("ModalAmorBasis is immutable")

    def __delattr__(self, name: str) -> None:  # pragma: no cover - guard
        raise AttributeError("ModalAmorBasis is immutable")

    @property
    def n_traceful(self) -> int:
        return len(self.traceful_indices)

    def __repr__(self) -> str:  # pragma: no cover - debug aid
        return (
            f"ModalAmorBasis(n_traceful={self.n_traceful}, "
            f"cluster_sizes={self.cluster_sizes}, "
            f"reconstruction_residual={self.reconstruction_residual:.3e}, "
            f"symmetrized={self.symmetrized})"
        )


def _modal_amor_sign_fix(mode: np.ndarray, sign_atol: float) -> np.ndarray:
    """Flip ``mode`` so its first component with ``|m_i| > sign_atol`` is positive."""
    for i in range(6):
        value = float(mode[i])
        if abs(value) > sign_atol:
            return np.array(-mode if value < 0.0 else mode, dtype=np.float64)
    raise ValueError("modal_amor_basis: zero mode")


def _modal_amor_lex_sort(columns: list[np.ndarray]) -> list[np.ndarray]:
    """Sort modes in descending lexicographic order of the Mandel 6-tuple."""
    return sorted(columns, key=lambda m: tuple(float(x) for x in m), reverse=True)


def modal_amor_basis_from_c4(
    C4: np.ndarray,
    *,
    eigenvalue_rtol: float = 1.0e-10,
    eigenvalue_atol: float = 0.0,
    lambda_min_floor: float = 0.0,
    trace_atol: float = 1.0e-10,
    reconstruction_rtol: float = 2.0e-10,
    reconstruction_atol: float = 0.0,
    symmetry_rtol: float = 1.0e-10,
    symmetry_atol: float = 0.0,
    svd_rank_rtol: float = 1.0e-10,
    sign_atol: float = 1.0e-14,
) -> ModalAmorBasis:
    """Build the ``modal_amor`` eigenmode basis of a Mandel-SPD ``C4`` (host, f64); fails closed.

    Symmetrises the Mandel matrix (relative skew above ``symmetry_rtol`` raises),
    clusters eigenvalues by width ``eigenvalue_rtol·max|λ| + eigenvalue_atol`` (one
    mean eigenvalue per eigenspace), and within each eigenspace takes one mode along
    the projection of ``h`` plus an exactly ``h``-orthogonal complement. Do not widen
    ``eigenvalue_rtol`` to rescue a reconstruction miss: merging traceful modes
    doubles ``psi+``. A Pattern-2 input must go through
    :func:`modal_amor_basis_from_voigt_pattern2`.

    Raises:
        ValueError: on skew, non-SPD, rank, or reconstruction failure.
    """
    C4 = _as_c4(C4)
    C_raw = tensor4_to_mandel(C4)

    C_sym = 0.5 * (C_raw + C_raw.T)
    C_skew = 0.5 * (C_raw - C_raw.T)
    sym_norm = float(np.linalg.norm(C_sym))
    if sym_norm == 0.0:
        raise ValueError("modal_amor_basis: Mandel symmetric part is identically zero")
    skew_norm = float(np.linalg.norm(C_skew))
    rho = skew_norm / sym_norm
    if rho > symmetry_rtol and skew_norm > symmetry_atol:
        raise ValueError(
            "modal_amor_basis: Mandel not symmetric "
            f"(relative Frobenius skew {rho:.6e} > symmetry_rtol {symmetry_rtol:.6e})"
        )
    symmetrized = skew_norm > 0.0

    raw_values, raw_vectors = np.linalg.eigh(C_sym)
    lambda_scale = float(np.max(np.abs(raw_values)))
    if float(np.min(raw_values)) <= lambda_min_floor:
        raise ValueError(
            "modal_amor_basis: C4 is not Mandel-SPD (raw minimum eigenvalue "
            f"{float(np.min(raw_values)):.6e} <= lambda_min_floor {lambda_min_floor!r})"
        )

    order = np.argsort(raw_values)[::-1]
    values = raw_values[order]
    vectors = raw_vectors[:, order]

    # Complete linkage on cluster width over the descending spectrum.
    width = eigenvalue_rtol * lambda_scale + eigenvalue_atol
    clusters: list[list[int]] = []
    start = 0
    for index in range(1, 6):
        if values[start] - values[index] <= width:
            continue
        clusters.append(list(range(start, index)))
        start = index
    clusters.append(list(range(start, 6)))

    modes: list[np.ndarray] = []
    eigenvalues: list[float] = []
    cluster_sizes: list[int] = []
    for members in clusters:
        k = len(members)
        common = float(np.mean(values[members]))
        if common <= lambda_min_floor:
            raise ValueError(
                "modal_amor_basis: clustered eigenvalue "
                f"{common:.6e} <= lambda_min_floor {lambda_min_floor!r}"
            )

        V = vectors[:, members]
        U, singular, _ = np.linalg.svd(V, full_matrices=False)
        U = U[:, singular > svd_rank_rtol]
        if U.shape[1] != k:
            raise ValueError(f"modal_amor_basis: cluster rank {U.shape[1]} != multiplicity {k}")
        projection = U @ (U.T @ MANDEL_HYDROSTATIC)
        tau = float(np.linalg.norm(projection))
        if tau <= trace_atol:
            fixed = [_modal_amor_sign_fix(U[:, i], sign_atol) for i in range(k)]
            cluster_modes = _modal_amor_lex_sort(fixed)
        else:
            traced = projection / tau
            complement = U - np.outer(traced, traced @ U)
            Uw, singular_w, _ = np.linalg.svd(complement, full_matrices=False)
            keep_w = singular_w > svd_rank_rtol
            rank_w = int(np.count_nonzero(keep_w))
            if rank_w != k - 1:
                raise ValueError(
                    f"modal_amor_basis: cluster rank {rank_w} != multiplicity - 1 "
                    f"({k - 1}) for the traceless complement"
                )
            fixed = [_modal_amor_sign_fix(Uw[:, i], sign_atol) for i in range(rank_w)]
            cluster_modes = [np.array(traced, dtype=np.float64), *_modal_amor_lex_sort(fixed)]

        modes.extend(cluster_modes)
        eigenvalues.extend([common] * k)
        cluster_sizes.append(k)

    mode_array = np.asarray(modes, dtype=np.float64).reshape(6, 6)
    eigenvalue_array = np.asarray(eigenvalues, dtype=np.float64)
    weighted = np.sqrt(eigenvalue_array)[:, np.newaxis] * mode_array
    traces = mode_array @ MANDEL_HYDROSTATIC
    traceful = tuple(int(a) for a in range(6) if abs(float(traces[a])) > trace_atol)

    C_hat = weighted.T @ weighted
    C_hat = 0.5 * (C_hat + C_hat.T)
    residual = float(np.linalg.norm(C_hat - C_sym))
    if residual > reconstruction_rtol * sym_norm + reconstruction_atol:
        raise ValueError(
            "modal_amor_basis: reconstruction "
            f"||C_hat - C_sym||_F / ||C_sym||_F = {residual / sym_norm:.6e} exceeds "
            f"reconstruction_rtol {reconstruction_rtol:.6e}"
        )

    return ModalAmorBasis(
        C_mandel=C_hat,
        eigenvalues=eigenvalue_array,
        modes=mode_array,
        weighted_modes=weighted,
        traces=traces,
        traceful_indices=traceful,
        cluster_sizes=tuple(cluster_sizes),
        symmetrized=symmetrized,
        skew_ratio=rho,
        reconstruction_residual=residual / sym_norm,
        tolerances={
            "eigenvalue_rtol": float(eigenvalue_rtol),
            "eigenvalue_atol": float(eigenvalue_atol),
            "lambda_min_floor": float(lambda_min_floor),
            "trace_atol": float(trace_atol),
            "reconstruction_rtol": float(reconstruction_rtol),
            "reconstruction_atol": float(reconstruction_atol),
            "symmetry_rtol": float(symmetry_rtol),
            "symmetry_atol": float(symmetry_atol),
            "svd_rank_rtol": float(svd_rank_rtol),
            "sign_atol": float(sign_atol),
        },
    )


def modal_amor_basis_from_voigt_pattern2(
    C6: np.ndarray,
    *,
    eigenvalue_rtol: float = 1.0e-10,
    eigenvalue_atol: float = 0.0,
    lambda_min_floor: float = 0.0,
    trace_atol: float = 1.0e-10,
    reconstruction_rtol: float = 2.0e-10,
    reconstruction_atol: float = 0.0,
    symmetry_rtol: float = 1.0e-10,
    symmetry_atol: float = 0.0,
    svd_rank_rtol: float = 1.0e-10,
    sign_atol: float = 1.0e-14,
) -> ModalAmorBasis:
    """:func:`modal_amor_basis_from_c4` for a stored Pattern-2 stiffness, lifted to ``C4`` first."""
    return modal_amor_basis_from_c4(
        voigt_pattern2_to_tensor4(C6),
        eigenvalue_rtol=eigenvalue_rtol,
        eigenvalue_atol=eigenvalue_atol,
        lambda_min_floor=lambda_min_floor,
        trace_atol=trace_atol,
        reconstruction_rtol=reconstruction_rtol,
        reconstruction_atol=reconstruction_atol,
        symmetry_rtol=symmetry_rtol,
        symmetry_atol=symmetry_atol,
        svd_rank_rtol=svd_rank_rtol,
        sign_atol=sign_atol,
    )


class AxialModalAmorBasis(ModalAmorBasis):
    """Modal-Amor factorisation whose row 0 is the C-orthogonal fiber-axis mode.

    ``C_M = w_0 w_0ᵀ + Σ_{b=1..5} w_b w_bᵀ`` with ``q = C_M e_a``, ``E_a = e_a·q``,
    ``w_0 = q/sqrt(E_a)`` and ``w_b`` the eigenpairs of ``C_perp = C_M − q qᵀ/E_a``.
    Row 0 opens iff the fiber-direction stress ``q·ε_M > 0``; it is not an
    eigenmode of ``C_M`` in general. Extra attributes: ``axis``, ``fiber_index``
    (0), ``E_axial``, ``q_mandel``, ``e_axis_mandel``, ``complement_eigenvalues``,
    ``h_dot_w0``, ``complement_rank`` (5).
    """

    __slots__ = (
        "E_axial",
        "axis",
        "complement_eigenvalues",
        "complement_rank",
        "e_axis_mandel",
        "fiber_index",
        "h_dot_w0",
        "q_mandel",
    )

    def __init__(
        self,
        *,
        axis: np.ndarray,
        E_axial: float,
        q_mandel: np.ndarray,
        e_axis_mandel: np.ndarray,
        complement_eigenvalues: np.ndarray,
        h_dot_w0: float,
        complement_rank: int,
        **basis_fields,
    ) -> None:
        super().__init__(**basis_fields)
        for name, array in (
            ("axis", axis),
            ("q_mandel", q_mandel),
            ("e_axis_mandel", e_axis_mandel),
            ("complement_eigenvalues", complement_eigenvalues),
        ):
            frozen = np.array(array, dtype=np.float64)
            frozen.flags.writeable = False
            object.__setattr__(self, name, frozen)
        object.__setattr__(self, "fiber_index", 0)
        object.__setattr__(self, "E_axial", float(E_axial))
        object.__setattr__(self, "h_dot_w0", float(h_dot_w0))
        object.__setattr__(self, "complement_rank", int(complement_rank))

    def __repr__(self) -> str:  # pragma: no cover - debug aid
        return (
            f"AxialModalAmorBasis(axis={tuple(float(x) for x in self.axis)}, "
            f"E_axial={self.E_axial:.6e}, n_traceful={self.n_traceful}, "
            f"reconstruction_residual={self.reconstruction_residual:.3e})"
        )


def axial_modal_amor_basis_from_c4(
    C4: np.ndarray,
    axis,
    *,
    trace_atol: float = 1.0e-10,
    reconstruction_rtol: float = 2.0e-10,
    eigenvalue_rtol: float = 1.0e-10,
    rank_rtol: float = 1.0e-10,
    symmetry_rtol: float = 1.0e-10,
    lattice_axis_atol: float = 1.0e-12,
    svd_rank_rtol: float = 1.0e-10,
    sign_atol: float = 1.0e-14,
) -> AxialModalAmorBasis:
    """Build the :class:`AxialModalAmorBasis` for a lattice ``axis`` (``±e_x, ±e_y, ±e_z``); fails closed.

    Requires ``E_a > 0``, ``rank(C_perp) = 5`` with positive eigenvalues on the
    complement of ``e_a``, and ``h·w_0 > trace_atol``; clustering and basis fixing
    of the five complement modes follow :func:`modal_amor_basis_from_c4`.

    Raises:
        ValueError: naming the failed check.
    """
    C4 = _as_c4(C4)
    C_raw = tensor4_to_mandel(C4)
    C_sym = 0.5 * (C_raw + C_raw.T)
    C_skew = 0.5 * (C_raw - C_raw.T)
    sym_norm = float(np.linalg.norm(C_sym))
    if sym_norm == 0.0:
        raise ValueError("axial_modal_amor_basis: Mandel symmetric part is identically zero")
    skew_norm = float(np.linalg.norm(C_skew))
    rho = skew_norm / sym_norm
    if rho > symmetry_rtol:
        raise ValueError(
            "axial_modal_amor_basis: Mandel not symmetric "
            f"(relative Frobenius skew {rho:.6e} > symmetry_rtol {symmetry_rtol:.6e})"
        )
    symmetrized = skew_norm > 0.0

    a_raw = np.asarray(axis, dtype=np.float64)
    if a_raw.shape != (3,):
        raise ValueError(f"axial_modal_amor_basis: axis must have shape (3,), got {a_raw.shape}")
    if not np.all(np.isfinite(a_raw)):
        raise ValueError("axial_modal_amor_basis: axis must be finite")
    a_norm = float(np.linalg.norm(a_raw))
    if a_norm == 0.0:
        raise ValueError("axial_modal_amor_basis: axis is zero")
    a_unit = a_raw / a_norm
    k = int(np.argmax(np.abs(a_unit)))
    sign = 1.0 if a_unit[k] > 0.0 else -1.0
    lattice = np.zeros(3, dtype=np.float64)
    lattice[k] = sign
    if float(np.max(np.abs(a_unit - lattice))) > lattice_axis_atol:
        raise ValueError(
            "axial_modal_amor_basis: axis is not a lattice axis "
            f"(normalised {tuple(float(x) for x in a_unit)} differs from +-e_{k} by "
            f"{float(np.max(np.abs(a_unit - lattice))):.3e} > lattice_axis_atol "
            f"{lattice_axis_atol:.3e})"
        )
    e_axis = np.zeros(6, dtype=np.float64)
    e_axis[k] = 1.0  # Mandel(a (x) a) for a = +-e_k (sign-free)

    E_axial = float(C_sym[k, k])
    if not E_axial > 0.0:
        raise ValueError(f"axial_modal_amor_basis: E_a = C_aaaa = {E_axial:.6e} <= 0")
    q = np.array(C_sym[:, k], dtype=np.float64)
    w0 = q / np.sqrt(E_axial)

    # Eigenpairs on the exact complement of e_a (5x5 block without slot k).
    C_perp = C_sym - np.outer(q, q) / E_axial
    C_perp = 0.5 * (C_perp + C_perp.T)
    full_mu = np.linalg.eigvalsh(C_perp)
    mu_scale = float(np.max(np.abs(full_mu)))
    if mu_scale == 0.0:
        raise ValueError("axial_modal_amor_basis: rank(C_perp) = 0 != 5")
    rank = int(np.count_nonzero(np.abs(full_mu) > rank_rtol * mu_scale))
    if rank != 5:
        raise ValueError(
            f"axial_modal_amor_basis: rank(C_perp) = {rank} != 5 (rank_rtol {rank_rtol:.3e})"
        )
    keep = [i for i in range(6) if i != k]
    C5 = C_perp[np.ix_(keep, keep)]
    raw_mu, raw_v5 = np.linalg.eigh(C5)
    if float(np.min(raw_mu)) <= 0.0:
        raise ValueError(
            f"axial_modal_amor_basis: min mu_b = {float(np.min(raw_mu)):.6e} <= 0 "
            "(C_perp is not positive on the complement of e_a)"
        )
    order = np.argsort(raw_mu)[::-1]
    values = raw_mu[order]
    vectors = np.zeros((6, 5), dtype=np.float64)
    vectors[keep, :] = raw_v5[:, order]

    width = eigenvalue_rtol * float(np.max(np.abs(values)))
    clusters: list[list[int]] = []
    start = 0
    for index in range(1, 5):
        if values[start] - values[index] <= width:
            continue
        clusters.append(list(range(start, index)))
        start = index
    clusters.append(list(range(start, 5)))

    comp_modes: list[np.ndarray] = []
    comp_values: list[float] = []
    cluster_sizes: list[int] = [1]
    for members in clusters:
        m = len(members)
        common = float(np.mean(values[members]))
        V = vectors[:, members]
        U, singular, _ = np.linalg.svd(V, full_matrices=False)
        U = U[:, singular > svd_rank_rtol]
        if U.shape[1] != m:
            raise ValueError(
                f"axial_modal_amor_basis: complement cluster rank {U.shape[1]} != multiplicity {m}"
            )
        projection = U @ (U.T @ MANDEL_HYDROSTATIC)
        tau = float(np.linalg.norm(projection))
        if tau <= trace_atol:
            fixed = [_modal_amor_sign_fix(U[:, i], sign_atol) for i in range(m)]
            cluster_modes = _modal_amor_lex_sort(fixed)
        else:
            traced = projection / tau
            complement = U - np.outer(traced, traced @ U)
            Uw, singular_w, _ = np.linalg.svd(complement, full_matrices=False)
            rank_w = int(np.count_nonzero(singular_w > svd_rank_rtol))
            if rank_w != m - 1:
                raise ValueError(
                    f"axial_modal_amor_basis: complement cluster rank {rank_w} != "
                    f"multiplicity - 1 ({m - 1}) for the traceless complement"
                )
            fixed = [_modal_amor_sign_fix(Uw[:, i], sign_atol) for i in range(rank_w)]
            cluster_modes = [np.array(traced, dtype=np.float64), *_modal_amor_lex_sort(fixed)]
        comp_modes.extend(cluster_modes)
        comp_values.extend([common] * m)
        cluster_sizes.append(m)

    comp_mode_array = np.asarray(comp_modes, dtype=np.float64).reshape(5, 6)
    # The SVD may reintroduce roundoff in slot k, which is exactly zero.
    comp_mode_array[:, k] = 0.0
    comp_value_array = np.asarray(comp_values, dtype=np.float64)

    h_dot_w0 = float(w0 @ MANDEL_HYDROSTATIC)
    if not h_dot_w0 > trace_atol:
        raise ValueError(
            f"axial_modal_amor_basis: h . w_0 = {h_dot_w0:.6e} <= trace_atol {trace_atol:.3e} "
            "(fiber tension would not be an opening mode)"
        )

    w0_norm = float(np.linalg.norm(w0))
    weighted = np.vstack([w0, np.sqrt(comp_value_array)[:, np.newaxis] * comp_mode_array])
    mode_array = np.vstack([w0 / w0_norm, comp_mode_array])
    eigenvalue_array = np.concatenate([[w0_norm * w0_norm], comp_value_array])
    traces = mode_array @ MANDEL_HYDROSTATIC
    traceful = tuple([0] + [a for a in range(1, 6) if abs(float(traces[a])) > trace_atol])

    C_hat = weighted.T @ weighted
    C_hat = 0.5 * (C_hat + C_hat.T)
    residual = float(np.linalg.norm(C_hat - C_sym))
    if residual > reconstruction_rtol * sym_norm:
        raise ValueError(
            "axial_modal_amor_basis: reconstruction "
            f"||C_hat - C_sym||_F / ||C_sym||_F = {residual / sym_norm:.6e} exceeds "
            f"reconstruction_rtol {reconstruction_rtol:.6e}"
        )

    return AxialModalAmorBasis(
        axis=lattice,
        E_axial=E_axial,
        q_mandel=q,
        e_axis_mandel=e_axis,
        complement_eigenvalues=comp_value_array,
        h_dot_w0=h_dot_w0,
        complement_rank=rank,
        C_mandel=C_hat,
        eigenvalues=eigenvalue_array,
        modes=mode_array,
        weighted_modes=weighted,
        traces=traces,
        traceful_indices=traceful,
        cluster_sizes=tuple(cluster_sizes),
        symmetrized=symmetrized,
        skew_ratio=rho,
        reconstruction_residual=residual / sym_norm,
        tolerances={
            "trace_atol": float(trace_atol),
            "reconstruction_rtol": float(reconstruction_rtol),
            "eigenvalue_rtol": float(eigenvalue_rtol),
            "rank_rtol": float(rank_rtol),
            "symmetry_rtol": float(symmetry_rtol),
            "lattice_axis_atol": float(lattice_axis_atol),
            "svd_rank_rtol": float(svd_rank_rtol),
            "sign_atol": float(sign_atol),
        },
    )
