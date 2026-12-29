"""``LambdaDrive``: the prescribed motion of a path-following run as a function of lambda.

One amplitude drives all prescribed motion. A driven Dirichlet component takes
``u_D = v0 + lambda (v1 - v0)``; a driven roller's axis moves to ``c0 + lambda d``. Constant
Dirichlet values, fixed rollers and nodal loads do not depend on lambda.

``lambda`` lives in one device scalar (the path solver's ``lam``); every method that reads it
takes that field, so there is no host copy.

Derivative of the projected residual at fixed free displacement. With ``u_ref`` the
displacement-like field that holds ``v1 - v0`` on the driven DOFs and zero elsewhere,

    dR_f/dlambda = P (K_total u_ref) - sum_i K_c,i d_r(i),

where ``P`` zeroes the constrained DOFs and the second sum runs over the candidates of the
driven rollers (``RollerContact.add_dR_dlam``).
"""

from typing import Any

import numpy as np
import taichi as ti


@ti.data_oriented
class LambdaDrive:
    """Lambda-dependent Dirichlet values and roller amplitudes.

    Args:
        constraints: the displacement ``DirichletNodesVector`` (or ``None``).
        driven_pairs: ``(n_pairs, 2)`` int array of (node, component).
        v0, v1: ``(n_pairs,)`` start and end values of each driven pair.
        rollers: the ``RollerContact`` or ``None``.
        like_displacement: a displacement-like field (``u_ref`` is allocated like it).
    """

    def __init__(
        self,
        constraints: Any,
        driven_pairs: np.ndarray,
        v0: np.ndarray,
        v1: np.ndarray,
        rollers: Any,
        like_displacement: Any,
    ) -> None:
        pairs = np.asarray(driven_pairs, dtype=np.int32).reshape(-1, 2)
        v0 = np.asarray(v0, dtype=np.float64).reshape(-1)
        v1 = np.asarray(v1, dtype=np.float64).reshape(-1)
        if not (pairs.shape[0] == v0.size == v1.size):
            raise ValueError("driven pairs, v0 and v1 must have one row per pair")
        if pairs.shape[0] and constraints is None:
            raise ValueError("driven Dirichlet pairs need a displacement constraint")
        self.constraints = constraints
        self.rollers = rollers
        self.n_pairs = int(pairs.shape[0])
        self._pairs_np = pairs
        dtype = like_displacement.dtype
        self.u_ref = ti.Vector.field(3, dtype, shape=like_displacement.shape)
        u_ref = np.zeros((like_displacement.shape[0], 3), dtype=np.float64)
        if self.n_pairs:
            u_ref[pairs[:, 0], pairs[:, 1]] = v1 - v0
            np_f = np.float32 if dtype == ti.f32 else np.float64
            self._node = ti.field(ti.i32, shape=(self.n_pairs,))
            self._comp = ti.field(ti.i32, shape=(self.n_pairs,))
            self._v0 = ti.field(dtype, shape=(self.n_pairs,))
            self._dv = ti.field(dtype, shape=(self.n_pairs,))
            self._node.from_numpy(pairs[:, 0].copy())
            self._comp.from_numpy(pairs[:, 1].copy())
            self._v0.from_numpy(v0.astype(np_f))
            self._dv.from_numpy((v1 - v0).astype(np_f))
        self.u_ref.from_numpy(u_ref.astype(np.float32 if dtype == ti.f32 else np.float64))

    @property
    def has_dirichlet(self) -> bool:
        return self.n_pairs > 0

    @property
    def driven_nodes(self) -> np.ndarray:
        return np.unique(self._pairs_np[:, 0])

    @ti.kernel
    def _write_xD(self, xD: ti.template(), lam: ti.template()):
        for k in range(self.n_pairs):
            xD[self._node[k]][self._comp[k]] = self._v0[k] + lam[None] * self._dv[k]

    def apply(self, lam) -> None:
        """Write the prescribed values and roller amplitudes for ``lam[None]`` (device only)."""
        if self.n_pairs:
            self._write_xD(self.constraints.xD, lam)
        if self.rollers is not None:
            self.rollers.set_amplitude_from(lam)

    def dR_dlam(self, out, mech_op: Any, sim: Any) -> None:
        """``out = dR_f/dlambda`` with the stored tangent (call after the tangent assembly)."""
        if self.n_pairs:
            mech_op.apply_A(self.u_ref, sim, out)
            self.constraints.project_free(out, out)
        else:
            out.fill(0.0)
        if self.rollers is not None:
            self.rollers.add_dR_dlam(out)
        if self.constraints is not None:
            self.constraints.project_free(out, out)

    def fold_constraint(self, c) -> float:
        """Zero ``c`` on the constrained DOFs and return ``c_D . u_ref`` (host, once).

        The constrained part of a linear constraint ``c . du`` moves with lambda only, so it
        is carried by the lambda weight: ``c_lam += c_D . u_ref``.
        """
        if self.constraints is None:
            return 0.0
        c_np = np.asarray(c.to_numpy(), dtype=np.float64)
        mask = np.asarray(self.constraints.mask.to_numpy()) != 0
        folded = float(np.sum(c_np[mask] * np.asarray(self.u_ref.to_numpy())[mask]))
        c_np[mask] = 0.0
        c.from_numpy(c_np.astype(np.float32 if c.dtype == ti.f32 else np.float64))
        return folded
