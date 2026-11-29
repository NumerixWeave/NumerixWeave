"""Gauss-point tabulation of HEX8/HEX20 shape functions for VTU post-processing."""

from __future__ import annotations

import numpy as np


class QuadratureTable:
    """Pre-tabulate shape-function values at Gauss points.

    Supports HEX20 (nGP=8) and HEX8 (nGP=1 reduced or 8 full). Stores ``Ng``
    (nGP, nv), reference gradients ``dNg`` (nGP, nv, 3) and ``GPs`` (nGP, 4)
    whose fourth column is the weight.
    """

    def __init__(self, nv: int = 20, nGP: int = 8) -> None:
        self.nv = nv
        self.nGP = nGP
        self.Ng: np.ndarray | None = None
        self.dNg: np.ndarray | None = None
        self.GPs: np.ndarray | None = None
        self._tabulate()

    def _tabulate(self) -> None:
        if self.nv == 20 and self.nGP == 8:
            self._tabulate_hex20()
        elif self.nv == 8 and self.nGP == 8:
            self._tabulate_hex8_full()
        elif self.nv == 8 and self.nGP == 1:
            self._tabulate_hex8_reduced()
        else:
            raise NotImplementedError(
                f"QuadratureTable not implemented for nv={self.nv}, nGP={self.nGP}"
            )

    # GP order matches tifem HEX8 fill_GPs (x slowest, z fastest) so SPR reads
    # runtime-dumped stress in the right order.
    def _tabulate_hex8_full(self) -> None:
        c = 1.0 / np.sqrt(3.0, dtype=np.float32)
        gp = np.empty([8, 3], np.float32)
        gp[:, 0] = [-c, -c, -c, -c, c, c, c, c]
        gp[:, 1] = [-c, -c, c, c, -c, -c, c, c]
        gp[:, 2] = [-c, c, -c, c, -c, c, -c, c]
        self.Ng = np.stack([self._shape_hex8(x, y, z) for x, y, z in gp], axis=0)
        self.dNg = np.stack(
            [self._central_diff_shape(self._shape_hex8, x, y, z) for x, y, z in gp],
            axis=0,
        )
        self.GPs = np.empty([8, 4], np.float32)
        self.GPs[:, :3] = gp
        self.GPs[:, 3] = 1.0

    def _tabulate_hex8_reduced(self) -> None:
        # Weight 8 = volume of [-1,1]^3.
        self.Ng = self._shape_hex8(0.0, 0.0, 0.0)[np.newaxis, :]
        self.dNg = self._central_diff_shape(self._shape_hex8, 0.0, 0.0, 0.0)[np.newaxis, :, :]
        self.GPs = np.array([[0.0, 0.0, 0.0, 8.0]], dtype=np.float32)

    @staticmethod
    def _shape_hex8(x: float, y: float, z: float, dtype=np.float32) -> np.ndarray:
        """HEX8 shape functions; nodes 0..7 = (---,+--,++-,-+-,--+,+-+,+++,-++)."""
        N = np.zeros(8, dtype)
        xm, ym, zm = 1.0 - x, 1.0 - y, 1.0 - z
        xp, yp, zp = 1.0 + x, 1.0 + y, 1.0 + z
        N[0] = 0.125 * xm * ym * zm
        N[1] = 0.125 * xp * ym * zm
        N[2] = 0.125 * xp * yp * zm
        N[3] = 0.125 * xm * yp * zm
        N[4] = 0.125 * xm * ym * zp
        N[5] = 0.125 * xp * ym * zp
        N[6] = 0.125 * xp * yp * zp
        N[7] = 0.125 * xm * yp * zp
        return N

    def _tabulate_hex20(self) -> None:
        s = 1 / np.sqrt(3, dtype=np.float32)
        gp = np.empty([8, 3], np.float32)
        gp[:, 0] = [-s, s, -s, s, -s, s, -s, s]
        gp[:, 1] = [-s, -s, s, s, -s, -s, s, s]
        gp[:, 2] = [-s, -s, -s, -s, s, s, s, s]

        self.Ng = np.stack([self._shape_hex20(x, y, z) for x, y, z in gp], axis=0)
        self.dNg = np.stack(
            [self._central_diff_shape(self._shape_hex20, x, y, z) for x, y, z in gp],
            axis=0,
        )
        self.GPs = np.empty([8, 4], np.float32)
        self.GPs[:, :3] = gp
        self.GPs[:, 3] = 1.0

    @staticmethod
    def _central_diff_shape(
        shape_fn, x: float, y: float, z: float, eps: float = 1.0e-6
    ) -> np.ndarray:
        """Central-difference reference gradients of a shape-function vector.

        Evaluated in float64: HEX8/HEX20 are at most quadratic in each coordinate, so the
        central difference is exact up to round-off. In float32 the shape values carry
        ~6e-8 rounding that the 2*eps divisor turned into 2-5 % gradient errors.
        """
        x, y, z = float(x), float(y), float(z)
        grads = np.empty((shape_fn(x, y, z).shape[0], 3), dtype=np.float64)
        deltas = ((eps, 0.0, 0.0), (0.0, eps, 0.0), (0.0, 0.0, eps))
        for axis, (dx, dy, dz) in enumerate(deltas):
            fwd = shape_fn(x + dx, y + dy, z + dz, dtype=np.float64)
            bwd = shape_fn(x - dx, y - dy, z - dz, dtype=np.float64)
            grads[:, axis] = (fwd - bwd) / (2.0 * eps)
        return grads.astype(np.float32)

    @staticmethod
    def _shape_hex20(x: float, y: float, z: float, dtype=np.float32) -> np.ndarray:
        """HEX20 shape functions at (xi, eta, zeta)."""
        N = np.zeros(20, dtype)
        xm, ym, zm = 1.0 - x, 1.0 - y, 1.0 - z
        xp, yp, zp = 1.0 + x, 1.0 + y, 1.0 + z
        omx2 = 1.0 - x * x
        omy2 = 1.0 - y * y
        omz2 = 1.0 - z * z
        N[0] = xm * ym * zm * (-2.0 - x - y - z) / 8.0
        N[1] = xp * ym * zm * (-2.0 + x - y - z) / 8.0
        N[2] = xp * yp * zm * (-2.0 + x + y - z) / 8.0
        N[3] = xm * yp * zm * (-2.0 - x + y - z) / 8.0
        N[4] = xm * ym * zp * (-2.0 - x - y + z) / 8.0
        N[5] = xp * ym * zp * (-2.0 + x - y + z) / 8.0
        N[6] = xp * yp * zp * (-2.0 + x + y + z) / 8.0
        N[7] = xm * yp * zp * (-2.0 - x + y + z) / 8.0
        N[8] = omx2 * ym * zm / 4.0
        N[9] = xp * omy2 * zm / 4.0
        N[10] = omx2 * yp * zm / 4.0
        N[11] = xm * omy2 * zm / 4.0
        N[12] = omx2 * ym * zp / 4.0
        N[13] = xp * omy2 * zp / 4.0
        N[14] = omx2 * yp * zp / 4.0
        N[15] = xm * omy2 * zp / 4.0
        N[16] = xm * ym * omz2 / 4.0
        N[17] = xp * ym * omz2 / 4.0
        N[18] = xp * yp * omz2 / 4.0
        N[19] = xm * yp * omz2 / 4.0
        return N

    def basis_at_gp(self, gp_index: int) -> np.ndarray:
        """Return the (nv,) shape-function values at Gauss point ``gp_index``."""
        if self.Ng is None:
            raise RuntimeError("QuadratureTable not yet tabulated")
        return self.Ng[gp_index]

    def evaluate_basis(self, gp_index: int) -> np.ndarray:
        """Alias for :meth:`basis_at_gp`."""
        return self.basis_at_gp(gp_index)

    def reference_gradients_at_gp(self, gp_index: int) -> np.ndarray:
        """Return reference-space shape gradients at the given GP index."""
        if self.dNg is None:
            raise RuntimeError("QuadratureTable reference gradients not yet tabulated")
        return self.dNg[gp_index]
