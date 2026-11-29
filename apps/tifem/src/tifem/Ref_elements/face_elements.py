"""Pure-NumPy face reference elements for surface quadrature: ``FaceQuad4``, ``FaceQuad8``, ``FaceTri3``, ``FaceTri6``.

``GP_coords`` / ``GP_weights`` are generic quadrature data: with ``rule="newton_cotes"``
they are nodal points, not Gauss points. ``get_dN`` returns ``(nverts, 2)``.
"""

from __future__ import annotations

from typing import Literal

import numpy as np


def _gauss_legendre_2d(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (coords, weights) for an n x n tensor-product Gauss rule on [-1,1]^2."""
    pts, wts = np.polynomial.legendre.leggauss(n)
    xi = np.repeat(pts, n)
    eta = np.tile(pts, n)
    w = np.outer(wts, wts).ravel()
    return np.column_stack([xi, eta]), w


class FaceQuad4:
    """4-node bilinear quadrilateral on ``[-1, 1]^2``; weights sum to 4.

    Nodes 0(-1,-1), 1(+1,-1), 2(+1,+1), 3(-1,+1). ``rule="gauss"`` is 2x2 Gauss-Legendre;
    ``"newton_cotes"`` puts unit-weight points on the nodes (used for cohesive interfaces
    to avoid traction oscillations).
    """

    def __init__(self, rule: Literal["gauss", "newton_cotes"] = "gauss") -> None:
        self.nverts: int = 4
        if rule == "gauss":
            coords, weights = _gauss_legendre_2d(2)
        elif rule == "newton_cotes":
            coords = np.array(
                [
                    [-1.0, -1.0],
                    [1.0, -1.0],
                    [1.0, 1.0],
                    [-1.0, 1.0],
                ]
            )
            weights = np.ones(4)
        else:
            raise ValueError(
                f"Unknown quadrature rule {rule!r}; expected 'gauss' or 'newton_cotes'."
            )
        self.rule: str = rule
        self.nGP: int = len(weights)
        self.GP_weights: np.ndarray = weights
        self.GP_coords: list[tuple[float, float]] = [
            (float(coords[i, 0]), float(coords[i, 1])) for i in range(self.nGP)
        ]

    def ShapeFunction(self, xi: float, eta: float) -> np.ndarray:
        return 0.25 * np.array(
            [
                (1.0 - xi) * (1.0 - eta),
                (1.0 + xi) * (1.0 - eta),
                (1.0 + xi) * (1.0 + eta),
                (1.0 - xi) * (1.0 + eta),
            ]
        )

    def get_dN(self, xi: float, eta: float) -> np.ndarray:
        return 0.25 * np.array(
            [
                [-(1.0 - eta), -(1.0 - xi)],
                [(1.0 - eta), -(1.0 + xi)],
                [(1.0 + eta), (1.0 + xi)],
                [-(1.0 + eta), (1.0 - xi)],
            ]
        )


class FaceQuad8:
    """8-node serendipity quadrilateral on ``[-1, 1]^2``; weights sum to 4.

    Nodes: corners 0-3 as ``FaceQuad4``, mid-edges 4(0-1), 5(1-2), 6(2-3), 7(3-0).
    ``rule="gauss"`` is 3x3 Gauss-Legendre; ``"newton_cotes"`` is the nodal rule with
    corner weight -1/3 and mid-side 4/3, whose negative corner weights cure traction
    oscillations in Q8 cohesive interfaces (Schellekens & de Borst 1993).
    """

    def __init__(self, rule: Literal["gauss", "newton_cotes"] = "gauss") -> None:
        self.nverts: int = 8
        if rule == "gauss":
            coords, weights = _gauss_legendre_2d(3)
        elif rule == "newton_cotes":
            # w_i = ∫∫ N_i dxi deta over [-1,1]^2: corners -1/3, mid-sides 4/3.
            coords = np.array(
                [
                    [-1.0, -1.0],
                    [1.0, -1.0],
                    [1.0, 1.0],
                    [-1.0, 1.0],
                    [0.0, -1.0],
                    [1.0, 0.0],
                    [0.0, 1.0],
                    [-1.0, 0.0],
                ]
            )
            weights = np.array(
                [
                    -1.0 / 3.0,
                    -1.0 / 3.0,
                    -1.0 / 3.0,
                    -1.0 / 3.0,
                    4.0 / 3.0,
                    4.0 / 3.0,
                    4.0 / 3.0,
                    4.0 / 3.0,
                ]
            )
        else:
            raise ValueError(
                f"Unknown quadrature rule {rule!r}; expected 'gauss' or 'newton_cotes'."
            )
        self.rule: str = rule
        self.nGP: int = len(weights)
        self.GP_weights: np.ndarray = weights
        self.GP_coords: list[tuple[float, float]] = [
            (float(coords[i, 0]), float(coords[i, 1])) for i in range(self.nGP)
        ]

    _corner_xi = np.array([-1.0, 1.0, 1.0, -1.0])
    _corner_eta = np.array([-1.0, -1.0, 1.0, 1.0])

    def ShapeFunction(self, xi: float, eta: float) -> np.ndarray:
        N = np.empty(8)
        cx, ce = self._corner_xi, self._corner_eta
        for i in range(4):
            xii, etai = cx[i], ce[i]
            N[i] = 0.25 * (1.0 + xii * xi) * (1.0 + etai * eta) * (xii * xi + etai * eta - 1.0)
        N[4] = 0.5 * (1.0 - xi * xi) * (1.0 - eta)
        N[5] = 0.5 * (1.0 + xi) * (1.0 - eta * eta)
        N[6] = 0.5 * (1.0 - xi * xi) * (1.0 + eta)
        N[7] = 0.5 * (1.0 - xi) * (1.0 - eta * eta)
        return N

    def get_dN(self, xi: float, eta: float) -> np.ndarray:
        dN = np.empty((8, 2))
        cx, ce = self._corner_xi, self._corner_eta
        for i in range(4):
            xii, etai = cx[i], ce[i]
            dN[i, 0] = 0.25 * xii * (1.0 + etai * eta) * (2.0 * xii * xi + etai * eta)
            dN[i, 1] = 0.25 * etai * (1.0 + xii * xi) * (xii * xi + 2.0 * etai * eta)
        dN[4, 0] = -xi * (1.0 - eta)
        dN[4, 1] = -0.5 * (1.0 - xi * xi)
        dN[5, 0] = 0.5 * (1.0 - eta * eta)
        dN[5, 1] = -(1.0 + xi) * eta
        dN[6, 0] = -xi * (1.0 + eta)
        dN[6, 1] = 0.5 * (1.0 - xi * xi)
        dN[7, 0] = -0.5 * (1.0 - eta * eta)
        dN[7, 1] = -(1.0 - xi) * eta
        return dN


class FaceTri3:
    """3-node linear triangle, 3-point degree-2 rule on ``xi, eta >= 0, xi + eta <= 1``; weights sum to 0.5."""

    def __init__(self) -> None:
        self.nverts: int = 3
        self.nGP: int = 3
        self.GP_weights: np.ndarray = np.array([1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0])
        self.GP_coords: list[tuple[float, float]] = [
            (1.0 / 6.0, 1.0 / 6.0),
            (2.0 / 3.0, 1.0 / 6.0),
            (1.0 / 6.0, 2.0 / 3.0),
        ]

    def ShapeFunction(self, xi: float, eta: float) -> np.ndarray:
        return np.array([1.0 - xi - eta, xi, eta])

    def get_dN(self, xi: float, eta: float) -> np.ndarray:
        return np.array(
            [
                [-1.0, -1.0],
                [1.0, 0.0],
                [0.0, 1.0],
            ]
        )


class FaceTri6:
    """6-node quadratic triangle, 3-point degree-2 rule; weights sum to 0.5.

    Reference domain ``xi, eta >= 0, xi + eta <= 1``; nodes: vertices 0-2, mid-edges 3(0-1), 4(1-2), 5(2-0).
    """

    def __init__(self) -> None:
        self.nverts: int = 6
        self.nGP: int = 3
        self.GP_weights: np.ndarray = np.array([1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0])
        self.GP_coords: list[tuple[float, float]] = [
            (1.0 / 6.0, 1.0 / 6.0),
            (2.0 / 3.0, 1.0 / 6.0),
            (1.0 / 6.0, 2.0 / 3.0),
        ]

    def ShapeFunction(self, xi: float, eta: float) -> np.ndarray:
        lam = 1.0 - xi - eta  # barycentric coord for vertex 0
        return np.array(
            [
                lam * (2.0 * lam - 1.0),
                xi * (2.0 * xi - 1.0),
                eta * (2.0 * eta - 1.0),
                4.0 * lam * xi,
                4.0 * xi * eta,
                4.0 * eta * lam,
            ]
        )

    def get_dN(self, xi: float, eta: float) -> np.ndarray:
        lam = 1.0 - xi - eta
        return np.array(
            [
                [-(4.0 * lam - 1.0), -(4.0 * lam - 1.0)],
                [4.0 * xi - 1.0, 0.0],
                [0.0, 4.0 * eta - 1.0],
                [4.0 * (lam - xi), -4.0 * xi],
                [4.0 * eta, 4.0 * xi],
                [-4.0 * eta, 4.0 * (lam - eta)],
            ]
        )
