"""Frozen per-(element, Gauss point) linear elastic stiffness field (``ElasticField``).

StVK with a per-point stiffness: ``E = (F^T F - I)/2``, ``S_v = C[e, gp] @ E_v``. Input is
Pattern-1 tensorial Voigt (order 11 22 33 12 13 23) or Mandel; storage and kernel output are
Pattern-2 (shear columns x2), material frame. Kernel entry points take ``(element, gp)``
only, so a consumer without the index fails at JIT instead of reading one point.
"""

from __future__ import annotations

import numpy as np
import taichi as ti

from .ElasticAnisotropic import _validate_C

# Mandel shear order -> Mandel position of ticonstit's Voigt slots (11, 22, 33, 12, 13, 23).
_MANDEL_PERM: dict[str, tuple[int, ...]] = {
    "23-13-12": (0, 1, 2, 5, 4, 3),
    "12-13-23": (0, 1, 2, 3, 4, 5),
}
_MANDEL_SCALE = np.array([1.0, 1.0, 1.0, np.sqrt(2.0), np.sqrt(2.0), np.sqrt(2.0)])
_PATTERN2_COLUMN_SCALE = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])


def mandel_to_voigt_pattern1(C_mandel, shear_order: str) -> np.ndarray:
    """Batched ``(..., 6, 6)`` Mandel -> Pattern-1 Voigt: ``P1[a, b] = M[p_a, p_b] / (s_a s_b)``.

    ``shear_order`` ("23-13-12" Nye or "12-13-23") names the Mandel shear slot order;
    it is required so a permuted input cannot be accepted silently.
    """
    if shear_order not in _MANDEL_PERM:
        raise ValueError(f"shear_order must be one of {sorted(_MANDEL_PERM)}, got {shear_order!r}")
    M = _as_real_array(C_mandel, "C_mandel")
    if M.shape[-2:] != (6, 6):
        raise ValueError(f"C_mandel must have trailing shape (6, 6), got {M.shape}")
    p = np.asarray(_MANDEL_PERM[shear_order])
    M = M[..., p, :][..., :, p]
    return M / np.outer(_MANDEL_SCALE, _MANDEL_SCALE)


def voigt_pattern1_to_mandel(C_voigt, shear_order: str) -> np.ndarray:
    """Inverse of :func:`mandel_to_voigt_pattern1` (batched)."""
    if shear_order not in _MANDEL_PERM:
        raise ValueError(f"shear_order must be one of {sorted(_MANDEL_PERM)}, got {shear_order!r}")
    P = _as_real_array(C_voigt, "C_voigt")
    if P.shape[-2:] != (6, 6):
        raise ValueError(f"C_voigt must have trailing shape (6, 6), got {P.shape}")
    M_t = P * np.outer(_MANDEL_SCALE, _MANDEL_SCALE)  # Mandel, ticonstit slot order
    inv = np.argsort(np.asarray(_MANDEL_PERM[shear_order]))
    return M_t[..., inv, :][..., :, inv]


def _as_real_array(C, name: str) -> np.ndarray:
    a = np.asarray(C)
    if a.dtype == object or not (
        np.issubdtype(a.dtype, np.floating) or np.issubdtype(a.dtype, np.integer)
    ):
        raise TypeError(f"{name} must be a real numeric array, got dtype {a.dtype}")
    return a.astype(np.float64, copy=False)


@ti.data_oriented
class ElasticField:
    """Stateless linear elastic law with a per-(element, GP) stiffness field.

    ``params``: ``C_voigt`` (required, Pattern-1 SPD; initial uniform fill and
    ``C0_voigt_np``), ``rho``, and optionally ``n_elem``/``n_gp`` to allocate now
    (tifem calls :meth:`allocate` once the mesh is known).
    """

    requires_history = False
    # Not one constant stiffness: the "pre-rotate C once" fast path must not apply.
    is_linear_elastic = False
    requires_gp_index = True

    def __init__(self, params: dict, ti_type=ti.f64):
        self.float_ti = ti_type
        self.rho = float(params["rho"]) if params.get("rho") is not None else 0.0
        if "C_voigt" not in params:
            raise ValueError("ElasticField requires 'C_voigt' (initial uniform fill) in params.")
        C0 = np.array(params["C_voigt"], dtype=float)
        _validate_C(C0)
        self.C0_voigt_np = C0
        self.C_field = None
        self.n_elem = None
        self.n_gp = None
        # Diagnostic fill counter (initial fill included).
        self.n_fills = 0
        n_elem, n_gp = params.get("n_elem"), params.get("n_gp")
        if n_elem is not None or n_gp is not None:
            if n_elem is None or n_gp is None:
                raise ValueError("ElasticField: give both 'n_elem' and 'n_gp', or neither.")
            self.allocate(int(n_elem), int(n_gp))

    @property
    def is_allocated(self) -> bool:
        return self.C_field is not None

    def allocate(self, n_elem: int, n_gp: int) -> None:
        """Allocate and uniformly fill the field; idempotent for the same shape, error otherwise."""
        n_elem, n_gp = int(n_elem), int(n_gp)
        if n_elem <= 0 or n_gp <= 0:
            raise ValueError(
                f"ElasticField.allocate: need n_elem > 0 and n_gp > 0, got {n_elem}, {n_gp}"
            )
        if self.C_field is not None:
            if (self.n_elem, self.n_gp) != (n_elem, n_gp):
                raise ValueError(
                    f"ElasticField already allocated with shape ({self.n_elem}, {self.n_gp}); "
                    f"cannot re-allocate as ({n_elem}, {n_gp})."
                )
            return
        self.n_elem, self.n_gp = n_elem, n_gp
        self.C_field = ti.Matrix.field(6, 6, self.float_ti, shape=(n_elem, n_gp))
        self.set_C_voigt(self.C0_voigt_np)

    def _require_allocated(self) -> None:
        if self.C_field is None:
            raise RuntimeError(
                "ElasticField is not allocated yet: call allocate(n_elem, n_gp) "
                "(tifem does this when it builds the simulation)."
            )

    def _broadcast(self, C: np.ndarray, name: str) -> np.ndarray:
        shape = C.shape
        full = (self.n_elem, self.n_gp, 6, 6)
        if shape == (6, 6):
            return np.broadcast_to(C, full)
        if shape == (self.n_elem, 6, 6):
            return np.broadcast_to(C[:, None, :, :], full)
        if shape == full:
            return C
        raise ValueError(
            f"{name} must have shape (6, 6), ({self.n_elem}, 6, 6) or "
            f"({self.n_elem}, {self.n_gp}, 6, 6); got {shape}"
        )

    def set_C_voigt(self, C_voigt, *, check_spd: bool = True, sym_rtol: float = 1e-10) -> None:
        """Fill the field from a Pattern-1 tensorial Voigt stiffness and store it as Pattern-2.

        ``C_voigt`` is ``(6, 6)``, ``(n_elem, 6, 6)`` or ``(n_elem, n_gp, 6, 6)``; element
        index = consumer connectivity row (tifem ``Sim.ICON``), GP = quadrature order.
        Each point must be finite, symmetric to ``sym_rtol`` and (with ``check_spd``) SPD.
        """
        self._require_allocated()
        C = self._broadcast(_as_real_array(C_voigt, "C_voigt"), "C_voigt")
        if not np.all(np.isfinite(C)):
            raise ValueError("C_voigt contains non-finite entries")
        scale = np.abs(C).max(axis=(-2, -1), keepdims=True)
        asym = np.abs(C - np.swapaxes(C, -1, -2))
        if np.any(asym > sym_rtol * scale):
            idx = np.unravel_index(
                np.argmax((asym / np.maximum(scale, 1e-300)).max(axis=(-2, -1))), C.shape[:2]
            )
            raise ValueError(
                f"C_voigt is not symmetric at (element, gp) = {tuple(int(i) for i in idx)}"
            )
        if check_spd:
            # SPD is checked on the orthonormal Mandel form; Pattern-1 eigenvalues are not the tensor's.
            M = C * np.outer(_MANDEL_SCALE, _MANDEL_SCALE)
            eig_min = np.linalg.eigvalsh(0.5 * (M + np.swapaxes(M, -1, -2)))[..., 0]
            if np.any(eig_min <= 0.0):
                idx = np.unravel_index(np.argmin(eig_min), eig_min.shape)
                raise ValueError(
                    "C_voigt is not positive definite at (element, gp) = "
                    f"{tuple(int(i) for i in idx)} (min Mandel eigenvalue {eig_min[idx]:.3e})"
                )
        P2 = np.ascontiguousarray(C * _PATTERN2_COLUMN_SCALE, dtype=np.float64)
        self.C_field.from_numpy(P2)
        self.n_fills += 1

    def set_C_mandel(self, C_mandel, shear_order: str, *, check_spd: bool = True) -> None:
        """Fill the field from an orthonormal Mandel stiffness (shear scaled by sqrt 2)."""
        self.set_C_voigt(mandel_to_voigt_pattern1(C_mandel, shear_order), check_spd=check_spd)

    def get_C_voigt(self) -> np.ndarray:
        """Current field as Pattern-1 ``(n_elem, n_gp, 6, 6)`` (numpy copy)."""
        self._require_allocated()
        return self.C_field.to_numpy() / _PATTERN2_COLUMN_SCALE

    @ti.func
    def eval_pk2_gp(self, F, element, gp):
        """PK2 stress and Pattern-2 tangent ``C[e, gp]`` at ``(element, gp)`` (material frame)."""
        I = ti.Matrix.identity(self.float_ti, 3)
        E = 0.5 * (F.transpose() @ F - I)
        E_v = ti.Vector([E[0, 0], E[1, 1], E[2, 2], E[0, 1], E[0, 2], E[1, 2]], self.float_ti)
        C6 = self.C_field[element, gp]
        S_v = C6 @ E_v
        S = ti.Matrix(
            [
                [S_v[0], S_v[3], S_v[4]],
                [S_v[3], S_v[1], S_v[5]],
                [S_v[4], S_v[5], S_v[2]],
            ],
            self.float_ti,
        )
        return S, C6

    @ti.func
    def get_Lmat_gp(self, element, gp):
        """Small-strain Pattern-2 stiffness at ``(element, gp)``: ``sigma_v = C @ eps_v``, eps_12 not doubled."""
        return self.C_field[element, gp]
