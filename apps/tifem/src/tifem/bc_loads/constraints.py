from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import taichi as ti

from .utils import copy_field


class ConstraintPolicyBase(ABC):
    def __init__(self, *, name: str = ""):
        self.name = name

    def build(self, state: Any) -> None:
        return None

    @abstractmethod
    def project_free(self, x, out) -> None:
        """out = P(x). Must not mutate x."""
        raise NotImplementedError

    @abstractmethod
    def lift(self, x_hat, state: Any, out_full) -> None:
        """out_full = lift(x_hat). Must not mutate x_hat."""
        raise NotImplementedError

    @abstractmethod
    def apply_state(self, x_full, state: Any) -> None:
        """Enforce the Dirichlet values on ``x_full`` in place."""
        raise NotImplementedError


class IdentityConstraints(ConstraintPolicyBase):
    def project_free(self, x, out):
        copy_field(x, out)

    def lift(self, x_hat, state, out_full):
        copy_field(x_hat, out_full)

    def apply_state(self, x_full, state):
        return None


@ti.data_oriented
class DirichletNodesScalar(ConstraintPolicyBase):
    def __init__(self, mask, xD, *, name: str = "dirichlet_scalar"):
        super().__init__(name=name)
        self.mask = mask
        self.xD = xD

    def clear_all(self):
        self.mask.fill(0)
        self.xD.fill(0.0)

    def set_dirichlet(self, idx_np: np.ndarray, val_np: np.ndarray):
        """Set Dirichlet values at grouped indices ``idx_np`` (shape ``(N, layout_ndim)``).

        Use ``(N, 1)`` node ids for a 1-D nodal field; ``val_np`` has shape ``(N,)``.
        """
        for k in range(idx_np.shape[0]):
            index = tuple(int(x) for x in idx_np[k])
            self.mask[index] = 1
            self.xD[index] = float(val_np[k])

    @ti.kernel
    def _project(self, x: ti.template(), out: ti.template()):
        for I in ti.grouped(x):
            out[I] = 0.0 if self.mask[I] else x[I]

    def project_free(self, x, out):
        self._project(x, out)

    @ti.kernel
    def _apply_state(self, x_full: ti.template()):
        for I in ti.grouped(x_full):
            if self.mask[I]:
                x_full[I] = self.xD[I]

    def apply_state(self, x_full, state):
        self._apply_state(x_full)

    @ti.kernel
    def _lift(self, x_hat: ti.template(), out_full: ti.template()):
        for I in ti.grouped(out_full):
            out_full[I] = self.xD[I] if self.mask[I] else x_hat[I]

    def lift(self, x_hat, state, out_full):
        self._lift(x_hat, out_full)


@ti.data_oriented
class DirichletNodesVector(ConstraintPolicyBase):
    """Dirichlet constraints on a ``ti.Vector.field``; ``mask`` is an integer (i8) vector field."""

    def __init__(self, mask_vec, xD_vec, *, name: str = "dirichlet_vector"):
        super().__init__(name=name)
        self.mask = mask_vec
        self.xD = xD_vec

    def clear_all(self):
        self.mask.fill(0)
        self.xD.fill(0.0)

    def set_dirichlet(self, idx_np: np.ndarray, comps, vals_np: np.ndarray):
        """Constrain components ``comps`` of nodes ``idx_np`` (shape ``(N, 1)``).

        ``vals_np`` has shape ``(N, len(comps))``. Only the flat node-list layout
        is supported; values are cast to ``self.xD``'s dtype so an f32 run gets
        no f64 injection.
        """
        from tifem.Sim_managers.factories._bc_kernels import (
            write_dirichlet_mask_and_values,
        )

        n_rows = idx_np.shape[0]
        if n_rows == 0:
            return

        if idx_np.ndim != 2 or idx_np.shape[1] != 1:
            raise NotImplementedError(
                "DirichletNodesVector.set_dirichlet only supports the flat "
                "node-list layout (idx_np.shape == (N, 1)); got "
                f"shape={idx_np.shape}. Grid layouts must be flattened to "
                "a node list before dispatch."
            )

        n_comps = len(comps)
        n_pairs = n_rows * n_comps

        # Match self.xD's dtype so f32 runs get no silent f64 injection.
        value_dtype = getattr(self.xD, "dtype", ti.cfg.default_fp)
        value_np_dtype = np.float32 if value_dtype == ti.f32 else np.float64

        vals_arr = np.asarray(vals_np, dtype=value_np_dtype)
        expected_shape = (n_rows, n_comps)
        if vals_arr.shape != expected_shape:
            raise ValueError(
                "DirichletNodesVector.set_dirichlet expects vals_np with "
                f"shape {expected_shape} to match idx_np and comps; got "
                f"shape={vals_arr.shape}."
            )

        flat_nodes = np.repeat(idx_np[:, 0].astype(np.int32), n_comps)
        flat_comps = np.tile(np.asarray(comps, dtype=np.int32), n_rows)
        flat_vals = vals_arr.reshape(-1)

        node_idx_f = ti.field(ti.i32, shape=(n_pairs,))
        comp_idx_f = ti.field(ti.i32, shape=(n_pairs,))
        vals_f = ti.field(value_dtype, shape=(n_pairs,))
        node_idx_f.from_numpy(flat_nodes)
        comp_idx_f.from_numpy(flat_comps)
        vals_f.from_numpy(flat_vals)

        write_dirichlet_mask_and_values(
            self.mask,
            self.xD,
            node_idx_f,
            comp_idx_f,
            vals_f,
            n_pairs,
        )

    @ti.kernel
    def _project(self, x: ti.template(), out: ti.template()):
        for I in ti.grouped(x):
            for c in ti.static(range(x.n)):
                out[I][c] = 0.0 if self.mask[I][c] else x[I][c]

    def project_free(self, x, out):
        self._project(x, out)

    @ti.kernel
    def _apply_state(self, x_full: ti.template()):
        for I in ti.grouped(x_full):
            for c in ti.static(range(x_full.n)):
                if self.mask[I][c]:
                    x_full[I][c] = self.xD[I][c]

    def apply_state(self, x_full, state):
        self._apply_state(x_full)

    @ti.kernel
    def _lift(self, x_hat: ti.template(), out_full: ti.template()):
        for I in ti.grouped(out_full):
            for c in ti.static(range(out_full.n)):
                if self.mask[I][c]:
                    out_full[I][c] = self.xD[I][c]
                else:
                    out_full[I][c] = x_hat[I][c]

    def lift(self, x_hat, state, out_full):
        self._lift(x_hat, out_full)
