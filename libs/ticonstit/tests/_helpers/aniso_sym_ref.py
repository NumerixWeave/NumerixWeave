"""SymPy orientation oracle for the anisotropic local-orientation core.

Independent, exact (symbolic) ground truth for the local-material-orientation
capability of `ticonstit` (consumed by `apps/tifem` and `apps/tifft`).  Pure ``sympy`` + ``numpy``, **no
Taichi** — importable like the sibling :mod:`_goose_fs_ref` GooseFFT oracle.

Why an *energy-first* oracle
----------------------------
A constitutive law is specified here by **only its material-frame strain energy
``W``**.  Both the stress and the consistent tangent are then obtained by
symbolic differentiation:

    stress  = ∂W/∂(measure)            (PK1 P, PK2 S, or small-strain σ)
    tangent = ∂(stress)/∂(measure)     (∂P/∂F, ∂S/∂E, or ∂σ/∂ε)

The orientation enters by composing ``W`` with the **pulled-back** measure
``M = Rᵀ X R`` (R = reference-frame material orientation, *constant* under TL),
and differentiating w.r.t. the **global** variable ``X``.  Two consequences make
this the right testing backend:

* Differentiating the scalar ``W(RᵀXR)`` w.r.t. the global ``X`` *automatically*
  produces the global (push-forward) stress ``R·stress_mat·Rᵀ`` and the global
  tangent ``R4_rotate(tangent_mat, R)`` — so the rotate-in/rotate-out (``A2``)
  transformation is validated *implicitly*, with no hand-derived push-forward.
* The tangent is the literal second derivative of the energy, so it cannot drift
  from the stress, which rules out tangent-transcription errors.

Conventions (match ``ticonstit``)
---------------------------------
* **Rotation** ``R``: columns are the material basis vectors expressed in global
  coords (R maps material→global).  Pull-back ``M = Rᵀ X R``; push-forward
  ``X = R M Rᵀ``.  This is the convention baked into ``math_utils.R4_rotate``
  (``C_ijkl = R_im R_jn R_ko R_lp C_mnop``) and ``ElasticAnisotropic``.
* **R4 layout**: flat index ``i*27 + j*9 + k*3 + l`` for ``T_ijkl`` (== the
  ``math_utils.R4`` 81-vector).  PK1 tangent ``A4[i,j,k,l] = ∂P_ij/∂F_kl``.
* **Voigt-6**: tensorial (``is_eng=2``), order ``(00,11,22,01,02,12)`` — matches
  ``ElasticAnisotropic._voigt_to_tensor`` (Pattern-1, no factor-2 in storage;
  the work metric ``G=diag(1,1,1,2,2,2)`` lives in the FE assembly, not here).
* **GooseFFT bridge**: ``goose_K4[j,i,k,l] = A4[i,j,k,l]`` (first-pair swap),
  so :func:`goose_K4_from_pk1_tangent` cross-checks against
  :func:`_goose_fs_ref.goose_stvk`.
"""

from __future__ import annotations

import itertools
from typing import ClassVar

import numpy as np
import sympy as sp

# ---------------------------------------------------------------------------
# Conventions
# ---------------------------------------------------------------------------
VOIGT_INDICES = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def r4_index(i: int, j: int, k: int, l: int) -> int:
    """Flat index of ``T_ijkl`` in the ticonstit ``R4`` 81-vector layout."""
    return i * 27 + j * 9 + k * 3 + l


# ---------------------------------------------------------------------------
# Rotation builders — every input form normalizes to a validated proper R.
# (The dense per-voxel fallback stores quaternions/axis-angle to dodge gimbal
#  lock; the palette stores the 3x3 these produce.)
# ---------------------------------------------------------------------------
def _skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=float)


def R_from_axis_angle(axis, angle: float) -> np.ndarray:
    """Rodrigues' rotation: gimbal-free, the basis for ``tm.rot_by_axis``."""
    n = np.asarray(axis, dtype=float)
    norm = np.linalg.norm(n)
    if norm == 0.0:
        raise ValueError("axis must be non-zero")
    n = n / norm
    K = _skew(n)
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


def R_from_quaternion(q) -> np.ndarray:
    """Unit-quaternion (w, x, y, z) -> rotation matrix.  Gimbal-free."""
    w, x, y, z = (float(c) for c in q)
    n = np.sqrt(w * w + x * x + y * y + z * z)
    if n == 0.0:
        raise ValueError("quaternion must be non-zero")
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )


def R_from_euler_xyz(ax: float, ay: float, az: float) -> np.ndarray:
    """Extrinsic x-y-z Euler angles -> R = Rz @ Ry @ Rx.  Gimbal-prone (input
    convenience only); the in-kernel store is R or a quaternion, never angles."""
    cx, sx = np.cos(ax), np.sin(ax)
    cy, sy = np.cos(ay), np.sin(ay)
    cz, sz = np.cos(az), np.sin(az)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=float)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=float)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=float)
    return Rz @ Ry @ Rx


def R_from_two_vectors(e1, e2) -> np.ndarray:
    """Build an *orthonormal* frame R from a primary direction ``e1`` and an
    in-plane ``e2`` (Gram-Schmidt: ``e2`` is projected off ``e1``; columns are
    the material basis in global coords).

    Use only for the orthonormal **symmetry axes** of an orthotropic law — NOT
    for non-orthogonal fibre families: the projection silently discards the true
    ``e1``-``e2`` angle.  For non-orthogonal weaves/braids, give each tow its own
    direction via :func:`structural_tensor` instead of forcing one frame."""
    a = np.asarray(e1, dtype=float)
    na = np.linalg.norm(a)
    if na < 1e-14:
        raise ValueError("e1 must be non-zero")
    a = a / na
    b = np.asarray(e2, dtype=float)
    b = b - (b @ a) * a
    nb = np.linalg.norm(b)
    if nb < 1e-14:
        raise ValueError("e1 and e2 are collinear")
    b = b / nb
    c = np.cross(a, b)
    return np.column_stack([a, b, c])


def is_rotation(R, tol: float = 1e-10) -> bool:
    """True iff R is a proper orthonormal rotation (RᵀR = I, det = +1)."""
    R = np.asarray(R, dtype=float)
    if R.shape != (3, 3):
        return False
    # rtol=0.0 so the declared atol is the true threshold (numpy's default
    # rtol=1e-5 would widen it ~1000x near 1.0).
    if not np.allclose(R.T @ R, np.eye(3), atol=tol, rtol=0.0):
        return False
    return abs(np.linalg.det(R) - 1.0) < tol


def structural_tensor(a) -> np.ndarray:
    """Unit structural tensor ``A = â ⊗ â`` for a fibre direction ``a``.

    The frame-indifferent representation of a fibre family: sign-free
    (``A(a) == A(-a)``, matching that a fibre has no head/tail), interpolates as
    a tensor (the dominant eigenvector is the mean direction, the spread encodes
    dispersion), and is the natural energy argument (``I4 = A:C``).  Prefer this
    over a raw direction vector for stored / spatially-interpolated fields."""
    a = np.asarray(a, dtype=float)
    na = np.linalg.norm(a)
    if na < 1e-14:
        raise ValueError("fibre direction must be non-zero")
    a = a / na
    return np.outer(a, a)


# ---------------------------------------------------------------------------
# Tensor-algebra bridges (numpy) — mirror ticonstit's layout exactly.
# ---------------------------------------------------------------------------
def rotate2(X, R) -> np.ndarray:
    """Push a 2nd-order tensor material->global: ``R X Rᵀ``."""
    R = np.asarray(R, dtype=float)
    return R @ np.asarray(X, dtype=float) @ R.T


def rotate4(C4, R) -> np.ndarray:
    """Rotate a 4th-order tensor: ``C_ijkl = R_im R_jn R_ko R_lp C_mnop``.

    Numpy twin of ``math_utils.R4_rotate`` (same index convention)."""
    R = np.asarray(R, dtype=float)
    return np.einsum("im,jn,ko,lp,mnop->ijkl", R, R, R, R, np.asarray(C4, dtype=float))


def voigt6_to_tensor4(C6) -> np.ndarray:
    """Tensorial 6x6 Voigt -> 3x3x3x3 (matches ElasticAnisotropic._voigt_to_tensor)."""
    C6 = np.asarray(C6, dtype=float)
    T = np.zeros((3, 3, 3, 3), dtype=float)
    for a, (i, j) in enumerate(VOIGT_INDICES):
        for b, (k, l) in enumerate(VOIGT_INDICES):
            v = C6[a, b]
            for p, q in ((i, j), (j, i)):
                for r, s in ((k, l), (l, k)):
                    T[p, q, r, s] = v
    return T


def tensor4_to_voigt6_tensorial(C4) -> np.ndarray:
    """3x3x3x3 -> 6x6 Voigt, **Pattern-1** (no shear scaling): ``C6[a,b] =
    C4[i,j,k,l]``.  Matches ``ElasticAnisotropic._tensor_to_voigt``; the work
    metric ``G=diag(1,1,1,2,2,2)`` is applied separately (FE assembly /
    ``MechBase._voigt_metric``), so ``σ_v = C6 @ G @ ε_v``.  Use for parity with
    ``ElasticAnisotropic.rotate_voigt_stiffness``."""
    C4 = np.asarray(C4, dtype=float)
    C6 = np.zeros((6, 6), dtype=float)
    for a, (i, j) in enumerate(VOIGT_INDICES):
        for b, (k, l) in enumerate(VOIGT_INDICES):
            C6[a, b] = C4[i, j, k, l]
    return C6


def tensor4_to_voigt6_direct(C4) -> np.ndarray:
    """3x3x3x3 -> 6x6 Voigt, **Pattern-2** (shear columns ``b∈{3,4,5}`` scaled by
    2): ``C6[a,b] = C4[i,j,k,l] * (2 if k!=l else 1)``.  Direct multiplication
    with a tensorial Voigt strain (no shear doubling on ``ε_v``) then gives the
    correct stress: ``σ_v = C6 @ ε_v``.  Matches ``HyperElastic._tensor4_to_voigt``
    — the convention the tifem PK2 (``∂S/∂E``) boundary consumes."""
    C4 = np.asarray(C4, dtype=float)
    C6 = np.zeros((6, 6), dtype=float)
    for a, (i, j) in enumerate(VOIGT_INDICES):
        for b, (k, l) in enumerate(VOIGT_INDICES):
            C6[a, b] = C4[i, j, k, l] * (2.0 if k != l else 1.0)
    return C6


def r4_vec_from_tensor4(C4) -> np.ndarray:
    """3x3x3x3 -> length-81 vector in the ticonstit ``R4`` layout."""
    C4 = np.asarray(C4, dtype=float)
    v = np.zeros(81, dtype=float)
    for i, j, k, l in itertools.product(range(3), repeat=4):
        v[r4_index(i, j, k, l)] = C4[i, j, k, l]
    return v


def goose_K4_from_pk1_tangent(A4) -> np.ndarray:
    """ticonstit PK1 tangent ``A4_ijkl = ∂P_ij/∂F_kl`` -> GooseFFT operator ``K4``
    (first-pair swap ``K4_jikl = A4_ijkl``)."""
    return np.asarray(A4, dtype=float).transpose(1, 0, 2, 3)


# ---------------------------------------------------------------------------
# Isotropic reference stiffness (deviatoric/volumetric split, == goose_stvk C4)
# ---------------------------------------------------------------------------
_I = np.eye(3)
_II = np.einsum("ij,kl->ijkl", _I, _I)
_I4rt = np.einsum("ik,jl->ijkl", _I, _I)  # δ_ik δ_jl (identity-on-contraction)
_I4s = 0.5 * (_I4rt + np.einsum("il,jk->ijkl", _I, _I))


def iso_C4(K: float, mu: float) -> np.ndarray:
    """Isotropic 4th-order stiffness ``K·II + 2μ·(I4s - II/3)`` (goose convention)."""
    return K * _II + 2.0 * mu * (_I4s - _II / 3.0)


# ---------------------------------------------------------------------------
# The oracle
# ---------------------------------------------------------------------------
class SymOrientedMaterial:
    """Symbolic oracle for an *oriented* constitutive law.

    Parameters
    ----------
    law : {"aniso_elastic", "stvk", "neo_hookean", "hgo"}
        Material-frame energy family.
    params : dict
        Law parameters.  ``aniso_elastic`` -> ``C_voigt`` (6x6 tensorial Voigt);
        ``stvk`` -> ``K`` (bulk) & ``mu``; ``neo_hookean``/``hgo`` -> ``mu`` &
        ``kappa`` (bulk) — these match ``HyperElasticNeoHookean(mu, kappa)``'s
        isochoric/volumetric split ``½μ(J^{-2/3}I₁−3)+½κ(J−1)²`` so the oracle is
        a faithful parity reference for that model.
        ``hgo`` fibre families: either a single ``a0`` (material-frame unit
        direction, default ``[1, 0, 0]``) with ``k1``/``k2``, or ``fibers`` = a
        list of ``{"a0", "k1", "k2"}`` (one per tow; families need NOT be
        orthogonal — non-orthogonal weaves/braids are exact).  NOTE: by default
        the fibre term is a **smooth bilateral** ``(I₄−1)²`` (stiffens in
        compression too) — intentional for a smooth, everywhere-differentiable
        oracle.  Pass ``tension_only=True`` for the **production** tension-only
        ``⟨I₄−1⟩₊²`` bracket: fibres carry load only in
        tension (``I4 > 1``); for ``I4 < 1`` the fibre term and its stress /
        tangent contribution are **exactly zero**, so the model reduces to the
        pure Neo-Hookean matrix.  The bracket is built with ``sympy.Piecewise``
        (NOT ``Max``) so the symbolic first/second derivatives stay free of
        ``DiracDelta`` — the bracket is C¹ but not C² (``d²W/dI4²`` jumps at
        ``I4 = 1``: 0 below, finite above), so sample states away from exactly
        ``I4 = 1``.
    tension_only : bool, optional
        Only meaningful for ``law="hgo"``.  Default ``False`` (smooth bilateral
        reference).  ``True`` selects the production ``⟨I₄−1⟩₊²`` bracket.
    R : (3, 3) array-like, optional
        Reference-frame material orientation (proper rotation).  Defaults to I.

    Supported measures per law:
        aniso_elastic -> small, pk2, pk1 ;  stvk -> pk1, pk2 ;
        neo_hookean/hgo -> pk1.
    """

    _SUPPORTED: ClassVar[dict] = {
        # ``aniso_elastic`` is an anisotropic St.-Venant–Kirchhoff law
        # (``S = C4 : E`` with a constant anisotropic ``C4``).  It supports the
        # small-strain measure, the PK2 finite-strain measure, AND the PK1
        # finite-strain measure (energy ``W = ½ E:C4:E`` differentiated w.r.t.
        # ``F``).  The PK1 path is the ground truth for
        # ``ElasticAnisotropic.eval_pk1``: the SAME StVK push-forward
        # as ``stvk``, only the ``C4`` source differs.
        "aniso_elastic": ("small", "pk2", "pk1"),
        "stvk": ("pk1", "pk2"),
        "neo_hookean": ("pk1",),
        "hgo": ("pk1",),
    }

    def __init__(self, law: str, params: dict | None = None, R=None, tension_only: bool = False):
        if law not in self._SUPPORTED:
            raise ValueError(f"unknown law {law!r}; expected {set(self._SUPPORTED)}")
        self.law = law
        self.params = dict(params or {})
        # Production tension-only ⟨I4−1⟩₊² bracket (HGO only); default is the
        # smooth bilateral (I4−1)² reference.  Stored on the instance so the
        # cached lambdify build reflects the chosen bracket.
        self.tension_only = bool(tension_only)
        self.R = np.eye(3) if R is None else np.asarray(R, dtype=float)
        if not is_rotation(self.R):
            raise ValueError("R must be a proper rotation (RᵀR=I, det=+1)")
        self._cache: dict[str, tuple] = {}

    # -- law data ----------------------------------------------------------
    def _C4(self) -> np.ndarray:
        p = self.params
        if self.law == "aniso_elastic":
            return voigt6_to_tensor4(p["C_voigt"])
        return iso_C4(float(p["K"]), float(p["mu"]))

    def _energy(self, M: sp.Matrix, measure: str):
        """Material-frame strain energy as a sympy scalar in the entries of M
        (M is the pulled-back measure: ε, E, or F depending on ``measure``)."""
        if measure in ("small", "pk2") and self.law in ("aniso_elastic", "stvk"):
            C4 = self._C4()
            # ½ Σ M_ij C4_ijkl M_kl  (M is the strain measure ε or E)
            W = sp.Integer(0)
            for i, j, k, l in itertools.product(range(3), repeat=4):
                c = C4[i, j, k, l]
                if c != 0.0:
                    W += sp.Float(c) * M[i, j] * M[k, l]
            return W / 2

        # --- finite-strain PK1 energies (M is the deformation gradient F) ---
        if measure != "pk1":
            raise ValueError(f"law {self.law!r} does not support measure {measure!r}")

        Cg = M.T * M  # right Cauchy-Green
        J = M.det()

        if self.law in ("stvk", "aniso_elastic"):
            # St.-Venant–Kirchhoff PK1 energy ``W = ½ E:C4:E`` (E = ½(FᵀF−I)).
            # ``stvk`` uses the isotropic ``C4``; ``aniso_elastic`` uses the
            # constant anisotropic ``C4`` (``self._C4()`` selects by law) — the
            # measure transform itself is identical.
            E = (Cg - sp.eye(3)) / 2
            C4 = self._C4()
            W = sp.Integer(0)
            for i, j, k, l in itertools.product(range(3), repeat=4):
                c = C4[i, j, k, l]
                if c != 0.0:
                    W += sp.Float(c) * E[i, j] * E[k, l]
            return W / 2

        # Compressible Neo-Hookean — isochoric/volumetric split, matching
        # ticonstit.HyperElastic.HyperElasticNeoHookean(mu, kappa) so the oracle
        # is a parity reference for it: W = ½μ(J^{-2/3} I₁ − 3) + ½κ(J−1)².
        # Stress-free at F=I.
        mu = float(self.params["mu"])
        kappa = float(self.params["kappa"])
        I1 = Cg.trace()
        W = (
            sp.Float(mu) / 2 * (J ** sp.Rational(-2, 3) * I1 - 3)
            + sp.Float(kappa) / 2 * (J - 1) ** 2
        )
        if self.law == "neo_hookean":
            return W

        # HGO fibre energy, summed over N fibre families.  Each family direction
        # a0_k is in the material frame, so orientation enters via the pulled-back
        # M.  Families need NOT be orthogonal (non-orthogonal weaves/braids):
        # each I4_k = (a0_k⊗a0_k):C is an independent invariant, so superposing
        # terms represents any inter-tow angle exactly — no skewed frame / metric
        # machinery.
        #
        # Bracket choice (the F5 forward item):
        #   * default            -> SMOOTH BILATERAL (I4-1)^2 (stiffens in
        #     compression too); everywhere-differentiable reference.
        #   * tension_only=True  -> PRODUCTION ⟨I4-1⟩₊^2 = <max(I4-1, 0)>^2.
        #     Fibres carry load only in tension (I4 > 1); for I4 < 1 the fibre
        #     term and its stress/tangent are EXACTLY zero, so the law reduces to
        #     the pure Neo-Hookean matrix.  Built with sympy.Piecewise (NOT Max)
        #     so the symbolic stress/tangent stay DiracDelta-free; C¹ but not C²
        #     (d²W/dI4² jumps at I4=1) — sample away from exactly I4=1.
        fibres = self.params.get("fibers")
        if fibres is None:
            fibres = [
                {
                    "a0": self.params.get("a0", [1.0, 0.0, 0.0]),
                    "k1": self.params["k1"],
                    "k2": self.params["k2"],
                }
            ]
        for fam in fibres:
            a0 = np.asarray(fam["a0"], dtype=float)
            na = np.linalg.norm(a0)
            if na < 1e-14:
                raise ValueError("fibre direction a0 must be non-zero")
            a0 = sp.Matrix((a0 / na).tolist())
            I4 = (a0.T * Cg * a0)[0, 0]
            k1 = sp.Float(fam.get("k1", self.params.get("k1")))
            k2 = sp.Float(fam.get("k2", self.params.get("k2")))
            if self.tension_only:
                # ⟨I4-1⟩₊^2 via Piecewise (DiracDelta-free derivatives).
                bracket = sp.Piecewise(((I4 - 1) ** 2, I4 > 1), (sp.Integer(0), True))
            else:
                bracket = (I4 - 1) ** 2
            W += k1 / (2 * k2) * (sp.exp(k2 * bracket) - 1)
        return W

    # -- build / evaluate --------------------------------------------------
    def _build(self, measure: str):
        if measure not in self._cache:
            x = sp.symbols("x0:9", real=True)
            X = sp.Matrix(3, 3, x)
            Rs = sp.Matrix(self.R.tolist())
            M = Rs.T * X * Rs  # pull global -> material frame
            W = self._energy(M, measure)
            stress = [sp.diff(W, X[i, j]) for i in range(3) for j in range(3)]
            tangent = [
                sp.diff(stress[i * 3 + j], X[k, l])
                for i in range(3)
                for j in range(3)
                for k in range(3)
                for l in range(3)
            ]
            sfn = sp.lambdify(x, stress, modules="numpy", cse=True)
            tfn = sp.lambdify(x, tangent, modules="numpy", cse=True)
            self._cache[measure] = (sfn, tfn)
        return self._cache[measure]

    def _eval(self, measure: str, Xnum):
        if measure not in self._SUPPORTED[self.law]:
            raise ValueError(
                f"law {self.law!r} supports {self._SUPPORTED[self.law]}, not {measure!r}"
            )
        sfn, tfn = self._build(measure)
        v = np.asarray(Xnum, dtype=float).reshape(9)
        stress = np.asarray(sfn(*v), dtype=float).reshape(3, 3)
        # tangent flat list is in r4 order (i,j,k,l) -> reshape is exact.
        A4 = np.asarray(tfn(*v), dtype=float).reshape(3, 3, 3, 3)
        return stress, A4

    def eval_pk1(self, F):
        """Finite strain.  Returns ``(P 3x3, A4 3x3x3x3)`` with ``A4_ijkl =
        ∂P_ij/∂F_kl``.  Use :func:`r4_vec_from_tensor4` for the ticonstit R4
        vector and :func:`goose_K4_from_pk1_tangent` for the GooseFFT bridge."""
        return self._eval("pk1", F)

    def eval_pk2(self, E):
        """Finite strain.  Returns ``(S 3x3, C4 3x3x3x3)`` with ``C4_ijkl =
        ∂S_ij/∂E_kl``.  For the tifem PK2 boundary use the Pattern-2 bridge
        ``tensor4_to_voigt6_direct(C4)`` (== ``HyperElastic._tensor4_to_voigt``)."""
        return self._eval("pk2", E)

    def eval_small(self, eps):
        """Small strain.  Returns ``(σ 3x3, C4 3x3x3x3)`` with ``C4_ijkl =
        ∂σ_ij/∂ε_kl``.  For ``aniso_elastic`` the Pattern-1 bridge
        ``tensor4_to_voigt6_tensorial(C4)`` equals
        ``ElasticAnisotropic.rotate_voigt_stiffness(C_voigt, R)``."""
        return self._eval("small", eps)


# ===========================================================================
#  Hill (1948) small-strain anisotropic-plasticity reference
# ===========================================================================
#
# Independent numpy-only ground truth for the production
# ``ticonstit.Stress_models.HillPlasticity`` small-strain Hill return map.  It
# is the *spec*, authored before the Taichi model (oracle-first): it pins
#   (a) the Hill equivalent-stress metric and its exact J2 reduction,
#   (b) the associative small-strain return map (radial-return generalisation),
#   (c) the consistent algorithmic tangent ∂σ/∂ε of that return map, and
#   (d) the A3 orientation: a Hill law in the material frame, evaluated in the
#       global frame by rotating ε in (ε_mat = Rᵀ ε R) and σ / tangent out.
#
# Everything here is plain numpy on FULL 3×3×3×3 / 3×3 tensors — NO Voigt, NO
# metric folding, NO Taichi — so a parity failure points unambiguously at the
# production Voigt/metric bookkeeping rather than at a shared helper.
#
# Conventions (match the rest of this module + ticonstit):
#   * R maps material→global; pull-back ε_mat = Rᵀ ε R, push σ = R σ_mat Rᵀ,
#     4th-order push  C_ijkl = R_im R_jn R_ko R_lp C_mat_mnop  (== rotate4).
#   * Stress / strain are symmetric 3×3; the elastic law is isotropic
#     (Lamé λ, μ) so C^e is frame-indifferent and orientation enters ONLY
#     through the Hill metric.
#   * Hardening R(p) is supplied as a python callable returning (R, dR/dp);
#     the production model reuses its ``PlasticityModels`` hardening laws.

# Material-frame Hill structural-tensor builder, on full 3×3×3×3 tensors.
#
# Hill equivalent stress:  σ_eq² = σ : P : σ  with, in the material axes,
#   σ_eq² = F(σ22−σ33)² + G(σ33−σ11)² + H(σ11−σ22)² + 2L σ23² + 2M σ13² + 2N σ12²
# (Hill 1948).  The 6 coefficients live in the material frame; orientation is
# applied by rotating the 4th-order P with R (rotate4) — the A3 form.


def hill_P_tensor(F, G, H, L, M, N) -> np.ndarray:
    """Material-frame Hill metric as a full minor-symmetric 3×3×3×3 tensor ``P``
    with ``σ_eq² = σ_ij P_ijkl σ_kl`` for a symmetric stress ``σ``.

    Built so that with the **isotropic** choice ``F=G=H=1/2`` and
    ``L=M=N=3/2`` the metric is exactly the J2 deviatoric projector scaled by
    3/2, i.e. ``σ_eq = sqrt(3/2 · s:s) = σ_VM`` (von Mises).  The normal
    (11,22,33) block carries the ``F,G,H`` differences; each shear pair
    ``(ij),(ji)`` splits the ``2·{L,M,N}·σ_ij²`` weight symmetrically so that
    the full-tensor double contraction reproduces the scalar form above with
    no Voigt factor-of-2 bookkeeping.
    """
    P = np.zeros((3, 3, 3, 3), dtype=float)

    # Normal block: σ_eq²|normal = F(σ22−σ33)² + G(σ33−σ11)² + H(σ11−σ22)².
    # Expand to the quadratic-form coefficients Q[a,b] with
    #   σ_eq²|normal = Σ_ab Q[a,b] σ_aa σ_bb,  a,b ∈ {0,1,2}.
    Q = np.array(
        [
            [G + H, -H, -G],
            [-H, F + H, -F],
            [-G, -F, F + G],
        ],
        dtype=float,
    )
    for a in range(3):
        for b in range(3):
            P[a, a, b, b] = Q[a, b]

    # Shear block: σ_eq²|shear = 2L σ23² + 2M σ13² + 2N σ12².  For each pair
    # (i,j), i<j, the four index permutations (ij,ij),(ij,ji),(ji,ij),(ji,ji)
    # of a *symmetric* σ each carry σ_ij², so distributing the weight ``w`` as
    # w/2 on each of the four entries gives 4·(w/2)·σ_ij² = 2w σ_ij² with
    # w = {N (12), M (13), L (23)}.  Minor symmetry P_ijkl=P_jikl=P_ijlk holds.
    pair_w = {(0, 1): N, (0, 2): M, (1, 2): L}
    for (i, j), w in pair_w.items():
        half = w / 2.0
        for p, q in ((i, j), (j, i)):
            for r, s in ((i, j), (j, i)):
                P[p, q, r, s] = half
    return P


def hill_sigma_eq(sigma, P) -> float:
    """Hill equivalent stress ``sqrt(σ : P : σ)`` for symmetric 3×3 ``σ``."""
    val = np.einsum("ij,ijkl,kl->", sigma, P, sigma)
    return float(np.sqrt(max(val, 0.0)))


def hill_flow_direction(sigma, P, sigma_eq=None) -> np.ndarray:
    """Hill flow direction ``r = (P:σ)/σ_eq = ∂σ_eq/∂σ`` (associative)."""
    if sigma_eq is None:
        sigma_eq = hill_sigma_eq(sigma, P)
    Ps = np.einsum("ijkl,kl->ij", P, sigma)
    return Ps / max(sigma_eq, 1e-300)


def iso_elastic_C4_lame(lam: float, mu: float) -> np.ndarray:
    """Isotropic 4th-order elastic stiffness ``C_ijkl = λ δ_ij δ_kl +
    μ(δ_ik δ_jl + δ_il δ_jk)`` (minor- and major-symmetric)."""
    return lam * _II + 2.0 * mu * _I4s


class HillReference:
    """numpy-only small-strain Hill (1948) elastoplastic return-map oracle.

    The associative return map with isotropic hardening, on full symmetric
    3×3 tensors.  No Voigt, no Taichi — the independent spec the production
    ``HillPlasticity`` model is validated against.

    Parameters
    ----------
    lam, mu : float
        Isotropic elastic Lamé parameters.
    coeffs : (F, G, H, L, M, N)
        Hill coefficients in the **material** frame.  ``(0.5, 0.5, 0.5, 1.5,
        1.5, 1.5)`` is the J2 (von Mises) limit.
    hardening : callable ``p -> (R, dR/dp)``
        Isotropic flow stress ``R(p)`` and its derivative.  ``p`` is the
        accumulated Hill-equivalent plastic strain (work-conjugate to σ_eq:
        the consistency variable Δλ *is* Δp here, because the flow potential
        equals the yield function and σ_eq is 1-homogeneous in σ).
    R : (3,3) array-like, optional
        Reference-frame material orientation (proper rotation).  Default I.
        Orientation is applied to the Hill metric P via ``rotate4`` (A3).
    """

    def __init__(self, lam, mu, coeffs, hardening, R=None):
        self.lam = float(lam)
        self.mu = float(mu)
        self.coeffs = tuple(float(c) for c in coeffs)
        self.hardening = hardening
        self.R = np.eye(3) if R is None else np.asarray(R, dtype=float)
        if not is_rotation(self.R):
            raise ValueError("R must be a proper rotation (RᵀR=I, det=+1)")
        self.C4 = iso_elastic_C4_lame(self.lam, self.mu)
        # Material-frame Hill metric, then rotate material→global (A3).  For
        # R = I this is the material-frame metric unchanged.
        P_mat = hill_P_tensor(*self.coeffs)
        self.P = rotate4(P_mat, self.R)

    # -- public scalar helpers (used by the J2-reduction test directly) ----
    def sigma_eq(self, sigma) -> float:
        """Hill equivalent stress in the GLOBAL frame at this orientation."""
        return hill_sigma_eq(np.asarray(sigma, dtype=float), self.P)

    def flow_direction(self, sigma) -> np.ndarray:
        """Hill flow direction ``∂σ_eq/∂σ`` in the global frame."""
        return hill_flow_direction(np.asarray(sigma, dtype=float), self.P)

    # -- the return map ----------------------------------------------------
    def _double(self, C4, T):
        return np.einsum("ijkl,kl->ij", C4, T)

    def return_map(self, eps_tr, p_n, *, tol=1e-12, max_iter=50):
        """Associative small-strain Hill return map.

        Total-strain driver: ``σ_tr = C^e : ε_tr`` is the trial stress from the
        *current total* strain (stress-free reference; plastic strain is folded
        into the history through ``ε_tr = ε − ε^p_n`` by the caller, or — as the
        tests do — by passing the elastic trial strain directly).

        Returns a dict: ``sigma`` (3×3), ``p`` (scalar), ``dlam`` (Δλ=Δp),
        ``Cep`` (6×6 consistent tangent ``∂σ_raw/∂ε_raw`` in the repo's RAW
        tensorial Voigt convention — order ``(00,11,22,01,02,12)``, no
        engineering-shear doubling, so ``σ_raw6 = Cep6 @ ε_raw6``; the SAME
        convention ``HillPlasticity.consistent_tangent`` returns),
        ``plastic`` (bool), ``converged`` (bool).
        """
        eps_tr = np.asarray(eps_tr, dtype=float)
        sigma_tr = self._double(self.C4, eps_tr)

        R0, _ = self.hardening(p_n)
        seq_tr = self.sigma_eq(sigma_tr)
        f_tr = seq_tr - R0

        if f_tr <= tol * max(R0, 1.0):
            # Elastic step: tangent is the elastic stiffness, returned in the
            # repo's RAW tensorial Voigt 6×6 convention (∂σ_raw/∂ε_raw).  Here
            # ``self.C4`` is the PURE tensorial stiffness (not pre-folded), so
            # its raw 6×6 needs Pattern-2 doubling on the off-diagonal columns
            # (``double_offdiag_cols=True``) — then σ_raw6 = Cep6 @ ε_raw6 and
            # the shear-diagonal entry equals 2μ.
            return {
                "sigma": sigma_tr,
                "p": p_n,
                "dlam": 0.0,
                "Cep": self._t4_to_m6(self.C4, double_offdiag_cols=True),
                "plastic": False,
                "converged": True,
            }

        # Plastic corrector.  Unknowns: σ (3×3 sym) and Δλ.  Residual system
        #   Rσ = σ − σ_tr + Δλ C^e : r(σ) = 0        (return-map flow rule)
        #   f  = σ_eq(σ) − R(p_n + Δλ)       = 0     (consistency)
        # solved by a full coupled Newton on the symmetric stress + Δλ.  r =
        # (P:σ)/σ_eq, and dr/dσ is needed for the tangent of Rσ.
        sigma = sigma_tr.copy()
        dlam = 0.0
        converged = False
        for _ in range(max_iter):
            seq = self.sigma_eq(sigma)
            Ps = self._double(self.P, sigma)  # P:σ
            r = Ps / max(seq, 1e-300)  # flow direction
            p = p_n + dlam
            Rp, h = self.hardening(p)

            Rsig = sigma - sigma_tr + dlam * self._double(self.C4, r)
            f = seq - Rp

            # ∂r/∂σ = (P)/σ_eq − (P:σ)⊗(∂σ_eq/∂σ)/σ_eq²
            #        = (P − r⊗(P:σ)/σ_eq)/σ_eq = (P − r⊗r... ) handled tensorially
            dr_dsig = (self.P - np.einsum("ij,kl->ijkl", r, Ps) / max(seq, 1e-300)) / max(
                seq, 1e-300
            )
            # ∂Rσ/∂σ = I4s + Δλ C^e : ∂r/∂σ ;  ∂Rσ/∂Δλ = C^e : r
            dRsig_dsig = _I4s + dlam * np.einsum("ijmn,mnkl->ijkl", self.C4, dr_dsig)
            dRsig_ddlam = self._double(self.C4, r)
            # ∂f/∂σ = r ;  ∂f/∂Δλ = −h
            # Assemble the 7×7 Newton system (6 sym-stress comps + Δλ).
            sol = self._solve_coupled(dRsig_dsig, dRsig_ddlam, r, -h, Rsig, f)
            dsigma, ddlam = sol
            sigma = sigma + dsigma
            dlam = dlam + ddlam

            if np.linalg.norm(dsigma) <= tol * max(seq_tr, 1.0) and abs(ddlam) <= tol:
                converged = True
                break

        p_final = p_n + dlam
        # Hardening modulus at the converged accumulated plastic strain, threaded
        # to the tangent assembly (which needs ∂R/∂p at the solution).
        _, self._h_at_solution = self.hardening(p_final)
        Cep = self._consistent_tangent(sigma, dlam)
        return {
            "sigma": sigma,
            "p": p_final,
            "dlam": dlam,
            "Cep": Cep,
            "plastic": True,
            "converged": converged,
        }

    # -- linear algebra on symmetric-tensor unknowns -----------------------
    _SYM = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))

    @classmethod
    def _t2v(cls, T):
        """Symmetric 3×3 -> length-6 vector (no factor-2; raw components)."""
        return np.array([T[i, j] for (i, j) in cls._SYM], dtype=float)

    @classmethod
    def _v2t(cls, v):
        T = np.zeros((3, 3), dtype=float)
        for a, (i, j) in enumerate(cls._SYM):
            T[i, j] = v[a]
            T[j, i] = v[a]
        return T

    @classmethod
    def _t4_to_m6(cls, C4, *, double_offdiag_cols):
        """Symmetric 3×3×3×3 acting on a symmetric tensor -> 6×6 matrix on the
        6-vector of *raw* components.  The contraction ``C4:T`` sums over the
        full k,l, so the off-diagonal columns (kl ∈ {01,02,12}) must be doubled
        to fold in the (lk) twin when T is stored as a single raw component."""
        M = np.zeros((6, 6), dtype=float)
        for a, (i, j) in enumerate(cls._SYM):
            for b, (k, l) in enumerate(cls._SYM):
                fac = 2.0 if (double_offdiag_cols and k != l) else 1.0
                M[a, b] = C4[i, j, k, l] * fac
        return M

    def _solve_coupled(self, dRsig_dsig, dRsig_ddlam, dfd_sig, dfd_dlam, Rsig, f):
        """Solve the coupled 7×7 (6 sym-stress + Δλ) linear Newton system
        ``[[A, b],[c^T, d]] [dσ; dΔλ] = −[Rσ; f]`` and return (dσ 3×3, dΔλ)."""
        A = self._t4_to_m6(dRsig_dsig, double_offdiag_cols=True)
        b = self._t2v(dRsig_ddlam)
        # f's stress-gradient is r:dσ over the FULL tensor, so double off-diag.
        c = np.array(
            [dfd_sig[i, j] * (2.0 if i != j else 1.0) for (i, j) in self._SYM],
            dtype=float,
        )
        K = np.zeros((7, 7), dtype=float)
        K[:6, :6] = A
        K[:6, 6] = b
        K[6, :6] = c
        K[6, 6] = dfd_dlam
        rhs = np.concatenate([-self._t2v(Rsig), [-f]])
        sol = np.linalg.solve(K, rhs)
        return self._v2t(sol[:6]), float(sol[6])

    def _consistent_tangent(self, sigma, dlam):
        """Consistent algorithmic tangent ``Cep6 = ∂σ_raw/∂ε_raw`` of the
        converged Hill return map, as a **6×6 matrix in the repo's RAW tensorial
        Voigt convention** — the SAME convention
        ``HillPlasticity.consistent_tangent`` returns, and the one
        :func:`HillReference._t2v` / :func:`HillReference._v2t` use:
        component order ``(00,11,22,01,02,12)`` with NO engineering-shear
        doubling on the strain vector, so ``σ_raw6 = Cep6 @ ε_raw6``.

        Derived by implicit differentiation of the residual system w.r.t. ε_tr
        (only ``σ_tr = C^e:ε_tr`` depends on ε_tr):

            ∂Rσ/∂σ · dσ + ∂Rσ/∂Δλ · dΔλ = C^e dε_tr
            r : dσ − h dΔλ                = 0

        Eliminating dΔλ and solving the 7×7 system gives the chord-exact
        algorithmic tangent.  Each raw strain basis direction ``e_b`` is a
        *symmetric* unit perturbation (``Eps[k,l]=Eps[l,k]=1``), so the off-
        diagonal legs of the resulting ``dσ`` are ALREADY folded — the stored
        column ``Cep6[:,b] = _t2v(dσ)`` is exactly ``∂σ_raw/∂ε_(kl)_raw`` with
        no further factor-2.  (Equivalently this is
        ``_t4_to_m6(Cep4, double_offdiag_cols=False)`` of the pre-folded
        4-tensor — NOT the Pattern-2 doubling the elastic branch needs.)

        In the converged elastic limit Δλ→0 it reduces to C^e (raw 6×6).
        Validated in the tests both against a central-difference of the raw
        return map and DIRECTLY against the production
        ``HillPlasticity.consistent_tangent`` at ~1e-10.
        """
        seq = self.sigma_eq(sigma)
        Ps = self._double(self.P, sigma)
        r = Ps / max(seq, 1e-300)
        # Hardening modulus h = dR/dp at the converged accumulated plastic
        # strain p_final.  ``return_map`` evaluates it (it knows p_final) and
        # threads it here via ``self._h_at_solution`` just before this call.
        h = self._h_at_solution
        dr_dsig = (self.P - np.einsum("ij,kl->ijkl", r, Ps) / max(seq, 1e-300)) / max(seq, 1e-300)
        dRsig_dsig = _I4s + dlam * np.einsum("ijmn,mnkl->ijkl", self.C4, dr_dsig)
        dRsig_ddlam = self._double(self.C4, r)

        A = self._t4_to_m6(dRsig_dsig, double_offdiag_cols=True)
        b = self._t2v(dRsig_ddlam)
        c = np.array(
            [r[i, j] * (2.0 if i != j else 1.0) for (i, j) in self._SYM],
            dtype=float,
        )
        # Full 7×7 with RHS = [C^e dε_tr ; 0]; invert once, apply to each of the
        # 6 sym strain basis directions to assemble the 6×6 tangent, then lift.
        K = np.zeros((7, 7), dtype=float)
        K[:6, :6] = A
        K[:6, 6] = b
        K[6, :6] = c
        K[6, 6] = -h
        Kinv = np.linalg.inv(K)

        # Assemble the raw 6×6 directly: column b is ∂σ_raw/∂ε_(kl)_raw for the
        # b-th raw component.  Because each strain basis direction Eps is a
        # *symmetric* unit perturbation, the resulting dσ already folds in the
        # (lk) twin — so Cep6[:,b] = _t2v(dσ) is the raw tangent with NO further
        # off-diagonal doubling (matches the production raw 6×6).
        Cep6 = np.zeros((6, 6), dtype=float)
        for b_idx, (k, l) in enumerate(self._SYM):
            # Strain basis direction (symmetric); off-diagonals get the twin.
            Eps = np.zeros((3, 3))
            Eps[k, l] = 1.0
            Eps[l, k] = 1.0
            rhs_sigma = self._double(self.C4, Eps)
            rhs = np.concatenate([self._t2v(rhs_sigma), [0.0]])
            sol = Kinv @ rhs
            dsig = self._v2t(sol[:6])
            Cep6[:, b_idx] = self._t2v(dsig)
        return Cep6


# ===========================================================================
#  Hill (1948) FINITE-STRAIN (log-strain / Hencky) plasticity reference
# ===========================================================================
#
# Independent numpy-only ground truth for the production
# ``ticonstit.LogStrainHill`` finite-strain Hill return map.  Authored BEFORE
# the Taichi model (oracle-first): it is the *spec* the model is validated
# against, generalising the J2 (von-Mises) GooseFFT log-strain oracle
# ``_goose_fs_ref.goose_logstrain_j2`` by swapping the J2 metric for the Hill
# metric in **Hencky (log-strain) space**.
#
# Stress-measure / conjugacy (the subtle part of the task).  In log-strain
# elasto-plasticity the stress work-conjugate to the Hencky (logarithmic) strain
# ``lnbe = log(b_e)`` is the **Kirchhoff / Mandel stress τ** (symmetric and
# coaxial for an isotropic elastic response).  The Hill metric therefore acts on
# ``τ``:
#
#     σ_eq² = τ : P_hill : τ ,        r = (P_hill : τ) / σ_eq   (associative)
#
# exactly mirroring the small-strain ``HillReference`` with the substitutions
#     small strain ε_tr   →  trial Hencky strain  lnbe_s
#     small-strain σ      →  Kirchhoff stress     τ
#     elastic stiffness C →  Hencky→Kirchhoff modulus  Cbar = ½ C4e
# (``τ = ½ C4e : lnbe`` holds throughout the return map, see ``LogStrainJ2``).
#
# Everything here is plain numpy on FULL 3×3×3×3 / 3×3 tensors, with the matrix
# log / its linearization computed by ``np.linalg.eig`` (independent of the
# production ``ti.sym_eig`` path), so a parity failure points unambiguously at
# the production Voigt/metric/push-forward bookkeeping, not a shared helper.
#
# Conventions (match the rest of this module + ticonstit):
#   * R maps material→global; the Hill metric is rotated material→global by R
#     (A3, ``rotate4``).  The elastic law is isotropic so orientation enters
#     ONLY through ``P_hill``.
#   * PK1 tangent layout ``A4[i,j,k,l] = ∂P_ij/∂F_kl`` (ticonstit), i.e. the
#     GooseFFT operator ``K4`` first-pair-swapped (``A4 = K4[j,i,k,l]``).


def _hencky_iso_C4e(K: float, mu: float) -> np.ndarray:
    """GooseFFT elastic moduli ``C4e = K·II + 2μ(I4s − ⅓ II)`` (full 4-tensor).

    NOTE the Hencky→Kirchhoff modulus is ``Cbar = ½ C4e`` (``τ = ½ C4e:lnbe``)."""
    return K * _II + 2.0 * mu * (_I4s - _II / 3.0)


class HillReferenceHencky:
    """numpy-only finite-strain (log-strain / Hencky) Hill return-map oracle.

    The Hill generalisation of the GooseFFT log-strain J2 model: an associative
    closest-point return map in Hencky space with the Hill metric on the
    Kirchhoff stress, isotropic linear hardening, and the consistent tangent
    ``∂P_ij/∂F_kl`` pushed through the log-strain linearisation.  Stateless: a
    pure function of ``(F, F_t, be_t, ep_t)``; the caller owns the per-voxel
    ``be``/``ep`` history.

    Parameters
    ----------
    K, mu : float
        Isotropic bulk and shear moduli.
    H : float
        Linear isotropic-hardening modulus (≥ 0): ``R(p) = tauy0 + H·p``.
    tauy0 : float
        Initial yield stress in the Kirchhoff measure (> 0).
    coeffs : (F, G, H, L, M, N)
        Hill coefficients in the **material** frame.  ``(0.5,0.5,0.5,1.5,1.5,
        1.5)`` is the J2 (von-Mises) limit, where this reduces *exactly* to
        ``goose_logstrain_j2``.
    R : (3, 3) array-like, optional
        Reference-frame material orientation (proper rotation).  Default I.
        Applied to the Hill metric via ``rotate4`` (A3).
    """

    _SYM = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))

    def __init__(self, K, mu, H, tauy0, coeffs, R=None):
        self.K = float(K)
        self.mu = float(mu)
        self.H = float(H)
        self.tauy0 = float(tauy0)
        self.coeffs = tuple(float(c) for c in coeffs)
        self.R = np.eye(3) if R is None else np.asarray(R, dtype=float)
        if not is_rotation(self.R):
            raise ValueError("R must be a proper rotation (RᵀR=I, det=+1)")
        # Elastic moduli C4e and the Hencky→Kirchhoff modulus Cbar = ½ C4e.
        self.C4e = _hencky_iso_C4e(self.K, self.mu)
        self.Cbar = 0.5 * self.C4e
        # Material-frame Hill metric, rotated material→global (A3).
        self.P = rotate4(hill_P_tensor(*self.coeffs), self.R)

    # -- scalar / tensor helpers (Kirchhoff-stress Hill metric) ------------
    @staticmethod
    def _double(C4, T):
        return np.einsum("ijkl,kl->ij", C4, T)

    def sigma_eq(self, tau) -> float:
        """Hill equivalent (Kirchhoff) stress ``sqrt(τ : P : τ)`` (global frame)."""
        return hill_sigma_eq(np.asarray(tau, dtype=float), self.P)

    def flow_direction(self, tau, seq=None) -> np.ndarray:
        """Hill flow direction ``r = (P:τ)/σ_eq = ∂σ_eq/∂τ`` (associative)."""
        return hill_flow_direction(np.asarray(tau, dtype=float), self.P, seq)

    # -- log-strain spectral helpers (np.linalg.eigh — independent path) ----
    @staticmethod
    def _spec(A):
        """Orthonormal spectral decomposition of a symmetric operand.

        ``A`` is ``be`` or its Hencky log, symmetric by construction.  Every
        helper below forms a spectral sum ``Σ_k f(λ_k) v_k v_k^T``, which is
        correct ONLY for an orthonormal eigenbasis.  ``np.linalg.eig`` is the
        general non-symmetric solver: on a degenerate spectrum it returns an
        arbitrary, not necessarily orthonormal, basis of the repeated
        eigenspace, silently corrupting the reconstruction.  ``eigh`` has no
        such failure mode.  The explicit symmetrization is an exact no-op on
        well-formed input and only removes the dependence on which triangle
        ``eigh`` reads.  see lesson L127
        """
        return np.linalg.eigh(0.5 * (A + A.T))

    @staticmethod
    def _ln2(A):
        vals, vecs = HillReferenceHencky._spec(A)
        return sum(np.log(vals[k]) * np.outer(vecs[:, k], vecs[:, k]) for k in range(3))

    @staticmethod
    def _exp2(A):
        vals, vecs = HillReferenceHencky._spec(A)
        return sum(np.exp(vals[k]) * np.outer(vecs[:, k], vecs[:, k]) for k in range(3))

    @classmethod
    def _dln2_d2(cls, A):
        """``d log(A)/dA`` as a 3×3×3×3 (GooseFFT ``dln2_d2``, relative guard)."""
        vals, vecs = cls._spec(A)
        K4 = np.zeros((3, 3, 3, 3))
        for m in range(3):
            for n in range(3):
                lam_m, lam_n = vals[m], vals[n]
                if abs(lam_n - lam_m) < 1e-6 * max(abs(lam_m), abs(lam_n)):
                    gc = 1.0 / (0.5 * (lam_m + lam_n))
                else:
                    gc = (np.log(lam_n) - np.log(lam_m)) / (lam_n - lam_m)
                vmn = np.outer(vecs[:, m], vecs[:, n])
                K4 = K4 + gc * np.einsum("ij,kl->ijkl", vmn, vmn)
        return K4

    # -- Voigt bookkeeping for the coupled 7×7 (same as HillReference) ------
    @classmethod
    def _t2v(cls, T):
        return np.array([T[i, j] for (i, j) in cls._SYM], dtype=float)

    @classmethod
    def _v2t(cls, v):
        T = np.zeros((3, 3), dtype=float)
        for a, (i, j) in enumerate(cls._SYM):
            T[i, j] = v[a]
            T[j, i] = v[a]
        return T

    @classmethod
    def _t4_to_m6(cls, C4, *, double_offdiag_cols):
        M = np.zeros((6, 6), dtype=float)
        for a, (i, j) in enumerate(cls._SYM):
            for b, (k, l) in enumerate(cls._SYM):
                fac = 2.0 if (double_offdiag_cols and k != l) else 1.0
                M[a, b] = C4[i, j, k, l] * fac
        return M

    # -- the Hencky-space return map ---------------------------------------
    #
    # Plastic-multiplier convention (the conjugacy subtlety; matches the J2
    # substrate ``goose_logstrain_j2`` exactly).  The plastic Hencky-strain
    # increment is ``Δε_p = 2 Δγ r`` with the Hill flow direction
    # ``r = (P:τ)/σ_eq = ∂σ_eq/∂τ`` and ``Δγ`` the accumulated-plastic-strain
    # increment (``ep += Δγ``, yield ``R(ep) = tauy0 + H·ep``).  The factor 2 is
    # the standard relation between the plastic multiplier and the equivalent
    # plastic strain (von-Mises: ``Δε_p = 2 dγ N``, ``N = 3/2 s/σ_eq``); keeping
    # it here makes the isotropic-coefficient limit reduce *exactly* to the J2
    # substrate with the SAME ``(tauy0, H)``.  In
    # the iso limit ``Cbar:r = μ r`` so ``2 Δγ Cbar:r = 2 Δγ μ r`` reproduces
    # GooseFFT's ``τ = τ_s − 2 dγ μ N`` and ``lnbe = lnbe_s − 2 dγ N``.
    def _return_map_hencky(self, lnbe_s, ep_t, *, tol=1e-12, max_iter=50):
        """Coupled closest-point return map in Hencky space.

        Unknowns: Kirchhoff stress τ (3×3 sym) and Δγ.  Residual system
            Rτ = τ − τ_s + 2 Δγ Cbar : r(τ) = 0       (flow rule, Kirchhoff space)
            f  = σ_eq(τ) − (tauy0 + H(ep_t+Δγ)) = 0    (consistency)
        with ``τ_s = Cbar : lnbe_s``, ``r = (P:τ)/σ_eq``.  Returns
        ``(tau, lnbe, dgamma, plastic)`` where ``lnbe = lnbe_s − 2 Δγ r``.

        Reduces to the scalar radial return (and ``goose_logstrain_j2``) in the
        isotropic-coefficient limit.
        """
        tau_s = self._double(self.Cbar, lnbe_s)
        seq_tr = self.sigma_eq(tau_s)
        R0 = self.tauy0 + self.H * ep_t
        f_tr = seq_tr - R0

        if f_tr <= tol * max(R0, 1.0):
            return tau_s, lnbe_s.copy(), 0.0, False

        tau = tau_s.copy()
        dgamma = 0.0
        for _ in range(max_iter):
            seq = self.sigma_eq(tau)
            Ps = self._double(self.P, tau)
            r = Ps / max(seq, 1e-300)
            Rp = self.tauy0 + self.H * (ep_t + dgamma)
            h = self.H

            Rtau = tau - tau_s + 2.0 * dgamma * self._double(self.Cbar, r)
            f = seq - Rp

            # ∂r/∂τ = (P − r⊗(P:τ)/σ_eq)/σ_eq
            dr_dtau = (self.P - np.einsum("ij,kl->ijkl", r, Ps) / max(seq, 1e-300)) / max(
                seq, 1e-300
            )
            dRtau_dtau = _I4s + 2.0 * dgamma * np.einsum("ijmn,mnkl->ijkl", self.Cbar, dr_dtau)
            dRtau_ddg = 2.0 * self._double(self.Cbar, r)

            dtau, ddg = self._solve_coupled(dRtau_dtau, dRtau_ddg, r, -h, Rtau, f)
            tau = tau + dtau
            dgamma = dgamma + ddg
            if np.linalg.norm(dtau) <= tol * max(seq_tr, 1.0) and abs(ddg) <= tol:
                break

        lnbe = lnbe_s - 2.0 * dgamma * r
        return tau, lnbe, dgamma, True

    def _solve_coupled(self, dRsig_dsig, dRsig_ddlam, dfd_sig, dfd_dlam, Rsig, f):
        """Solve the coupled 7×7 (6 sym-stress + Δγ) Newton system; identical
        bookkeeping to ``HillReference._solve_coupled``."""
        A = self._t4_to_m6(dRsig_dsig, double_offdiag_cols=True)
        b = self._t2v(dRsig_ddlam)
        c = np.array(
            [dfd_sig[i, j] * (2.0 if i != j else 1.0) for (i, j) in self._SYM],
            dtype=float,
        )
        Kmat = np.zeros((7, 7), dtype=float)
        Kmat[:6, :6] = A
        Kmat[:6, 6] = b
        Kmat[6, :6] = c
        Kmat[6, 6] = dfd_dlam
        rhs = np.concatenate([-self._t2v(Rsig), [-f]])
        sol = np.linalg.solve(Kmat, rhs)
        return self._v2t(sol[:6]), float(sol[6])

    def _algorithmic_modulus_hencky(self, tau, dgamma, plastic):
        """Hencky-space algorithmic modulus ``Cep4 = ∂τ/∂lnbe_s`` (full 4-tensor).

        Implicit differentiation of the CONVERGED return-map system w.r.t. the
        trial Hencky strain ``lnbe_s`` (only ``τ_s = Cbar:lnbe_s`` depends on it).
        In the elastic branch returns ``Cbar`` exactly.  This is the Hencky-space
        analogue of ``HillReference._consistent_tangent`` (with ``C^e → Cbar``);
        it plays the role of ``C4ep`` in the GooseFFT J2 tangent (lines 161-169).

        Returned as a FULL minor-symmetric 3×3×3×3 (NOT a 6×6) so it composes
        with ``dlog_spd`` exactly as the J2 substrate's ``C4ep`` does — the
        contraction in ``constitutive`` is a genuine 4-tensor ``ddot44`` over the
        full ``k,l`` range, NOT a raw-Voigt product.

        Derivation (all full 4-tensors).  Differentiate the converged residuals
            Rτ = τ − Cbar:lnbe_s + 2Δγ Cbar:r(τ) = 0
            f  = σ_eq(τ) − R(ep_t+Δγ)            = 0
        w.r.t. lnbe_s.  With ``A4 = I4s + 2Δγ Cbar:(∂r/∂τ)`` and ``b = 2 Cbar:r``
        and ``∂f/∂τ = r``, ``∂f/∂Δγ = −h``:
            A4 : dτ + b dΔγ = Cbar : dlnbe_s ,    r : dτ − h dΔγ = 0
        Solve this coupled system **without dividing by ``h``** (so it stays
        regular at ``H=0``, perfect plasticity): apply Sherman–Morrison to the
        rank-1 ``(b ⊗ r)`` update, giving
            ``Cep4 = OpA⁻¹:Cbar − (OpA⁻¹b) ⊗ (r:OpA⁻¹:Cbar) / (h + r:OpA⁻¹:b)``
        with ``OpA`` the operator of ``A4``.  The denominator
        ``δ = h + r:OpA⁻¹:b`` is the ``3μ+H``-type effective modulus (>0 at
        ``H=0``); for ``H>0`` it is algebraically IDENTICAL to the eliminated form
        ``M4 = A4 + (b⊗r)/h``, ``Cep4 = M4⁻¹:Cbar`` (mirrors the production
        ``LogStrainHill`` H-regular fix).  The operator-on-symmetric-tensors
        inverse ``OpA⁻¹`` is taken on the
        space of symmetric 2-tensors: in the raw 6-component basis a 4-tensor
        ``T`` acts on a symmetric increment as ``(T:δ)_v = T6 · W · δ_v`` with the
        work metric ``W = diag(1,1,1,2,2,2)`` folding the off-diagonal twins, so
        the operator matrix is ``T6·W`` and its inverse maps back to ``W⁻¹·(T6·W)
        ⁻¹``.  Composing the inverse with ``Cbar`` and lifting to a 4-tensor
        yields ``Cep4``, FD-validated against ``∂P/∂F``.
        """
        if not plastic:
            return self.Cbar
        seq = self.sigma_eq(tau)
        Ps = self._double(self.P, tau)
        r = Ps / max(seq, 1e-300)
        h = self.H
        dr_dtau = (self.P - np.einsum("ij,kl->ijkl", r, Ps) / max(seq, 1e-300)) / max(seq, 1e-300)
        A4 = _I4s + 2.0 * dgamma * np.einsum("ijmn,mnkl->ijkl", self.Cbar, dr_dtau)
        b = 2.0 * self._double(self.Cbar, r)  # 3×3
        # H-regular consistent tangent (NO divide-by-h: finite at H=0, perfect
        # plasticity).  Raw-6 operator of a 4-tensor T acting on a raw strain δ is
        # ``T6·W`` (W = diag(1,1,1,2,2,2) folds the off-diagonal twins); the f-row
        # gradient ``r:dτ`` is ``(W·r_v)·dτ_v``.  Sherman–Morrison on the rank-1
        # ``(b⊗r)/h`` update concentrates h into a denominator δ that is > 0 at
        # H=0.  For H>0 this is algebraically identical to ``inv(M6·W)·Cbar6``.
        W = np.diag([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
        OpA = self._t4_to_m6(A4, double_offdiag_cols=False) @ W  # raw-6 op of A4
        Cbar6 = self._t4_to_m6(self.Cbar, double_offdiag_cols=False)
        b_v = self._t2v(b)  # raw-6 of b = 2 Cbar:r
        Wr = W @ self._t2v(r)  # f-row gradient (full contraction r:•)
        G = np.linalg.solve(OpA, Cbar6)  # OpA⁻¹ · Cbar6  (6×6)
        ainv_b = np.linalg.solve(OpA, b_v)  # OpA⁻¹ · b    (6,)
        wT = np.linalg.solve(OpA.T, Wr)  # (Wr)ᵀ OpA⁻¹  (6,)
        delta = h + wT @ b_v  # H-regular effective modulus (= 3μ+H-type, >0 at H=0)
        # Cep4 raw-6 read-off operator (T6 with Cep4[i,j,k,l] read off directly).
        Cep6 = G - np.outer(ainv_b, wT @ Cbar6) / delta
        # Lift the raw 6×6 (T6[a,b] = Cep4[i,j,k,l]) back to a minor-symmetric 4-tensor.
        Cep4 = np.zeros((3, 3, 3, 3), dtype=float)
        for a, (i, j) in enumerate(self._SYM):
            for bb, (k, l) in enumerate(self._SYM):
                v = Cep6[a, bb]
                Cep4[i, j, k, l] = v
                Cep4[j, i, k, l] = v
                Cep4[i, j, l, k] = v
                Cep4[j, i, l, k] = v
        return Cep4

    # -- full update: (P, dPdF, be, ep) ------------------------------------
    def constitutive(self, F, F_t, be_t, ep_t):
        """Full finite-strain Hill (Hencky) update returning ``(P, dPdF, be, ep)``.

        ``dPdF[i,j,k,l] = ∂P_ij/∂F_kl`` (ticonstit layout).  Mirrors the
        ``LogStrainJ2`` / GooseFFT push-forward exactly, substituting the Hill
        algorithmic Hencky modulus for the J2 ``C4ep``.
        """
        F = np.asarray(F, dtype=float)
        F_t = np.asarray(F_t, dtype=float)
        be_t = np.asarray(be_t, dtype=float)
        ep_t = float(ep_t)

        Finv = np.linalg.inv(F)
        Fdelta = F @ np.linalg.inv(F_t)
        be_s = Fdelta @ be_t @ Fdelta.T
        lnbe_s = self._ln2(be_s)

        tau, lnbe, dgamma, plastic = self._return_map_hencky(lnbe_s, ep_t)
        ep = ep_t + dgamma
        be = self._exp2(lnbe)
        P = tau @ Finv.T

        # ----- consistent tangent (GooseFFT push-forward; Hill C4ep) -----
        C4ep = self._algorithmic_modulus_hencky(tau, dgamma, plastic)
        dlnbe4_s = self._dln2_d2(be_s)
        dbe4_s = 2.0 * np.einsum("ijkl,lm->ijkm", _I4s, be_s)
        # K4 = C4ep : (dlnbe4_s : dbe4_s)   (ddot44 contracts the lk pair)
        K4 = np.einsum(
            "ijkl,lkmn->ijmn",
            C4ep,
            np.einsum("ijkl,lkmn->ijmn", dlnbe4_s, dbe4_s),
        )
        # geometric term  −I4rt·τ   via dot42(−I4rt, τ)
        K4 = np.einsum("ijkl,lm->ijkm", -_I4rt, tau) + K4
        # push-forward  F⁻¹(...)F⁻ᵀ
        K4 = np.einsum("ij,jkmn->ikmn", Finv, K4)
        K4 = np.einsum("ijkl,lm->ijkm", K4, Finv.T)
        # ticonstit ∂P_ij/∂F_kl == K4[j,i,k,l].
        dPdF = np.einsum("jikl->ijkl", K4)
        return P, dPdF, be, ep
