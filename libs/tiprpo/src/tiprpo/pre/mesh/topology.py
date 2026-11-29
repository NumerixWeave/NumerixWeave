"""Mesh topology helpers (node-to-element maps, k-ring patches) for VTU post-processing."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp


class MeshTopology:
    """Build and cache element/node adjacency for connectivity ``conn`` (Ne, nv)."""

    def __init__(self, conn: np.ndarray, Np: int) -> None:
        self.conn = np.asarray(conn, dtype=np.int32, order="C")
        self.Ne, self.nv = self.conn.shape
        self.Np = Np

        self._node2ele_1ring: list[np.ndarray] | None = None
        self._ele_adj: list[np.ndarray] | None = None
        self._node2ele_csr: sp.csr_matrix | None = None

    def element_connectivity(self) -> np.ndarray:
        """Return the raw connectivity array (Ne, nv)."""
        return self.conn

    def build_patches(self, k_ring: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """Alias for :meth:`build_node_patches_k_ring`."""
        return self.build_node_patches_k_ring(k_ring=k_ring)

    def build_node_patches(self) -> tuple[np.ndarray, np.ndarray]:
        """Return CSR ``(node_ptr (Np+1,), flat)`` of incident elements per node."""
        inc = self._get_node2ele_1ring()
        counts = np.array([len(inc[i]) for i in range(self.Np)], np.int32)
        node_ptr = np.zeros(self.Np + 1, np.int32)
        node_ptr[1:] = np.cumsum(counts)
        flat = np.zeros(node_ptr[-1], np.int32)
        for i in range(self.Np):
            s = node_ptr[i]
            flat[s : s + counts[i]] = inc[i]
        return node_ptr, flat

    def build_element_patches_1ring(self) -> tuple[np.ndarray, np.ndarray]:
        """Return CSR ``(ele_ptr, ele_patch)``; patch of e = {e} U {elements sharing a node}."""
        inc = self._get_node2ele_1ring()

        patches: list[np.ndarray] = []
        for e in range(self.Ne):
            s = {e}
            for a in range(self.nv):
                node = self.conn[e, a]
                s.update(int(ee) for ee in inc[node])
            patches.append(np.array(sorted(s), dtype=np.int32))

        counts = np.fromiter(
            (len(patches[e]) for e in range(self.Ne)), dtype=np.int32, count=self.Ne
        )
        ele_ptr = np.empty(self.Ne + 1, np.int32)
        ele_ptr[0] = 0
        np.cumsum(counts, out=ele_ptr[1:])
        ele_patch = np.empty(ele_ptr[-1], np.int32)
        for e in range(self.Ne):
            s, t = ele_ptr[e], ele_ptr[e + 1]
            ele_patch[s:t] = patches[e]
        return ele_ptr, ele_patch

    def build_node_patches_k_ring(self, k_ring: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """Return CSR ``(node_ptr, patch_elems)``; ``k_ring > 1`` grows via element adjacency."""
        inc = self._get_node2ele_1ring()

        if k_ring <= 1:
            counts = np.fromiter(
                (len(inc[i]) for i in range(self.Np)), dtype=np.int32, count=self.Np
            )
            node_ptr = np.empty(self.Np + 1, np.int32)
            node_ptr[0] = 0
            np.cumsum(counts, out=node_ptr[1:])
            patch_elems = np.empty(node_ptr[-1], np.int32)
            for i in range(self.Np):
                s, t = node_ptr[i], node_ptr[i + 1]
                patch_elems[s:t] = inc[i]
            return node_ptr, patch_elems

        ele_adj = self._get_ele_adj()

        halo_lists: list[np.ndarray] = []
        for i in range(self.Np):
            cur = set(map(int, inc[i]))
            frontier = set(cur)
            for _ in range(1, k_ring):
                new_frontier: set[int] = set()
                for e in frontier:
                    new_frontier.update(map(int, ele_adj[e]))
                new_frontier -= cur
                if not new_frontier:
                    break
                cur |= new_frontier
                frontier = new_frontier
            halo_lists.append(np.fromiter(sorted(cur), dtype=np.int32))

        counts = np.fromiter(
            (len(halo_lists[i]) for i in range(self.Np)), dtype=np.int32, count=self.Np
        )
        node_ptr = np.empty(self.Np + 1, np.int32)
        node_ptr[0] = 0
        np.cumsum(counts, out=node_ptr[1:])
        patch_elems = np.empty(node_ptr[-1], np.int32)
        for i in range(self.Np):
            s, t = node_ptr[i], node_ptr[i + 1]
            patch_elems[s:t] = halo_lists[i]
        return node_ptr, patch_elems

    def _get_node2ele_csr(self) -> sp.csr_matrix:
        """Cached (Np, Ne) incidence matrix; ``tocsr()`` leaves row indices sorted."""
        if self._node2ele_csr is None:
            row = self.conn.ravel()
            col = np.repeat(np.arange(self.Ne), self.nv)
            data = np.ones(len(row), dtype=bool)
            self._node2ele_csr = sp.coo_matrix((data, (row, col)), shape=(self.Np, self.Ne)).tocsr()
        return self._node2ele_csr

    def _get_node2ele_1ring(self) -> list[np.ndarray]:
        if self._node2ele_1ring is None:
            if self.Ne == 0 or self.Np == 0:
                self._node2ele_1ring = [np.array([], dtype=np.int32) for _ in range(self.Np)]
            else:
                csr = self._get_node2ele_csr()
                splits = np.split(csr.indices, csr.indptr[1:-1])
                self._node2ele_1ring = [x.astype(np.int32) for x in splits]
        return self._node2ele_1ring

    def _get_ele_adj(self) -> list[np.ndarray]:
        if self._ele_adj is None:
            if self.Ne == 0 or self.Np == 0:
                self._ele_adj = [np.array([], dtype=np.int32) for _ in range(self.Ne)]
            else:
                node_to_elem = self._get_node2ele_csr()

                elem_to_elem = node_to_elem.T * node_to_elem
                elem_to_elem.setdiag(0)
                elem_to_elem.eliminate_zeros()
                # csr * csr does not sort column indices, unlike tocsr().
                elem_to_elem.sort_indices()

                splits = np.split(elem_to_elem.indices, elem_to_elem.indptr[1:-1])
                self._ele_adj = [x.astype(np.int32) for x in splits]
        return self._ele_adj
