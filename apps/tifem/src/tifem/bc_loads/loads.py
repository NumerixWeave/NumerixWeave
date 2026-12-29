from abc import ABC, abstractmethod
from typing import Any

import taichi as ti

from .utils import zero_field


class ExternalLoadBase(ABC):
    def __init__(self, *, name: str = ""):
        self.name = name

    def build(self, state: Any) -> None:
        return None

    @abstractmethod
    def assemble_fext(self, state: Any, out_fext, *, add: bool = True) -> None:
        """Accumulate into out_fext. Must not allocate."""
        raise NotImplementedError

    def contributes_tangent(self) -> bool:
        return False

    def apply_Kext(self, v, state: Any, out_y) -> None:
        """If ``contributes_tangent()``, accumulate ``out_y += Kext * v``."""
        raise NotImplementedError

    def update_tangent(self, state: Any) -> None:
        """Refresh a stored load tangent at the current state; called with the bulk tangent."""
        return None

    def add_Kext_diagonal(self, out_diag, scale: float) -> None:
        """Accumulate ``out_diag[node][c] += scale * Kext[c, c]`` for the Jacobi diagonal."""
        return None

    def add_Kext_blocks(self, out_blocks, scale: float, positive_only: bool = False) -> None:
        """Accumulate ``out_blocks[node] += scale * Kext`` nodal 3x3 blocks (block Jacobi).

        ``positive_only`` asks for the positive part of ``-Kext`` only. A load whose tangent
        couples nodes has no such form and keeps this refusal.
        """
        raise NotImplementedError(f"load {self.name!r} gives no nodal tangent blocks")

    def tangent_node_blocks(self, positive_only: bool = False) -> Any:
        """Host ``(blocks, nodes)`` of the tangent the residual gains (``-Kext``), or ``None``.

        ``blocks`` is ``(n, 3, 3)`` and ``nodes`` is ``(n,)``; each block acts on one node.
        ``positive_only`` asks for its positive part only.
        """
        return None


@ti.data_oriented
class NodalLoadScalar(ExternalLoadBase):
    def __init__(self, idx, vals, *, name: str = "nodal_load_scalar"):
        super().__init__(name=name)
        self.idx = idx
        self.vals = vals
        self.n = vals.shape[0]

    @ti.kernel
    def _assemble(self, out_fext: ti.template()):
        for k in range(self.n):
            index = self.idx[k]
            out_fext[index] += self.vals[k]

    def assemble_fext(self, state, out_fext, *, add: bool = True):
        if not add:
            zero_field(out_fext)
        self._assemble(out_fext)


@ti.data_oriented
class NodalLoadVector(ExternalLoadBase):
    def __init__(self, idx, vals_vec, *, name: str = "nodal_load_vector"):
        super().__init__(name=name)
        self.idx = idx
        self.vals = vals_vec
        self.n = vals_vec.shape[0]

    @ti.kernel
    def _assemble(self, out_fext: ti.template()):
        for k in range(self.n):
            index = self.idx[k]
            out_fext[index] += self.vals[k]

    def assemble_fext(self, state, out_fext, *, add: bool = True):
        if not add:
            zero_field(out_fext)
        self._assemble(out_fext)


@ti.data_oriented
class SurfaceIntegralLoad(ExternalLoadBase):
    """Nodal forces from a boundary traction, ``f[a] += sum_q w_q N_a(q) t(q)``.

    ``build(state)`` copies the provider data into Taichi fields (call it
    again when the traction depends on ``state``); assembly is one kernel over faces.
    """

    def __init__(self, provider, face_ids, *, name: str = "surface_integral"):
        super().__init__(name=name)
        self.provider = provider
        self.face_ids = list(face_ids)
        self._built = False
        self.n_faces: int = len(face_ids)

    def build(self, state: Any) -> None:
        import numpy as np

        provider = self.provider
        face_ids = self.face_ids
        n_faces = self.n_faces

        max_nodes = 0
        max_qp = 0
        for fid in face_ids:
            nodes = provider.face_nodes(fid)
            max_nodes = max(max_nodes, len(nodes))
            max_qp = max(max_qp, provider.n_qp(fid))

        first_traction = provider.traction(face_ids[0], 0, state)
        dim = int(np.asarray(first_traction).shape[0])

        face_node_ids = np.zeros((n_faces, max_nodes), dtype=np.int32)
        n_nodes_per_face = np.zeros(n_faces, dtype=np.int32)
        n_qp_per_face = np.zeros(n_faces, dtype=np.int32)
        qp_weights = np.zeros((n_faces, max_qp), dtype=np.float64)
        shape_vals = np.zeros((n_faces, max_qp, max_nodes), dtype=np.float64)
        traction_vals = np.zeros((n_faces, max_qp, dim), dtype=np.float64)

        for fi, fid in enumerate(face_ids):
            nodes = provider.face_nodes(fid)
            n_nd = len(nodes)
            nq = provider.n_qp(fid)
            n_nodes_per_face[fi] = n_nd
            n_qp_per_face[fi] = nq
            for a, nid in enumerate(nodes):
                face_node_ids[fi, a] = nid
            for q in range(nq):
                qp_weights[fi, q] = provider.qp_weight(fid, q)
                t = np.asarray(provider.traction(fid, q, state), dtype=np.float64)
                traction_vals[fi, q, :] = t
                for a in range(n_nd):
                    shape_vals[fi, q, a] = provider.shape_N(fid, q, a)

        float_tp = ti.lang.impl.default_cfg().default_fp

        self._face_node_ids = ti.field(ti.i32, shape=(n_faces, max_nodes))
        self._n_nodes_per_face = ti.field(ti.i32, shape=(n_faces,))
        self._n_qp_per_face = ti.field(ti.i32, shape=(n_faces,))
        self._qp_weights = ti.field(float_tp, shape=(n_faces, max_qp))
        self._shape_vals = ti.field(float_tp, shape=(n_faces, max_qp, max_nodes))
        self._traction_vals = ti.Vector.field(dim, float_tp, shape=(n_faces, max_qp))

        self._face_node_ids.from_numpy(face_node_ids)
        self._n_nodes_per_face.from_numpy(n_nodes_per_face)
        self._n_qp_per_face.from_numpy(n_qp_per_face)
        self._qp_weights.from_numpy(qp_weights)
        self._shape_vals.from_numpy(shape_vals)
        self._traction_vals.from_numpy(traction_vals)

        self._dim = dim
        self._max_nodes = max_nodes
        self._max_qp = max_qp
        self._built = True

    @ti.kernel
    def _assemble_kernel(self, out_fext: ti.template()):
        for face_idx in range(self.n_faces):
            nq = self._n_qp_per_face[face_idx]
            n_nd = self._n_nodes_per_face[face_idx]
            for q in range(nq):
                w = self._qp_weights[face_idx, q]
                t = self._traction_vals[face_idx, q]
                for a in range(n_nd):
                    node_id = self._face_node_ids[face_idx, a]
                    N_a = self._shape_vals[face_idx, q, a]
                    out_fext[node_id] += (w * N_a) * t

    def assemble_fext(self, state, out_fext, *, add: bool = True):
        if not self._built:
            self.build(state)
        if not add:
            zero_field(out_fext)
        self._assemble_kernel(out_fext)
