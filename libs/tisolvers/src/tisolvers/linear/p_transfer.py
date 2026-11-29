"""Per-element-type p-prolongation tables (Q2 -> Q1) for hp-multigrid.

Entry points: :func:`get_p_table`, :func:`get_r_table`,
:func:`get_p_vector_form`, :class:`PTransferRegistry`. ``P[i, j] =
N_j^linear(xi_i)`` at fine node ``i`` (meshio/Abaqus node order), so rows sum
to 1; ``R_p = P_p^T``. Already-linear and unknown types map to identity.
"""

import numpy as np

# HEX8 corner parametric coordinates (r, s, t); ordering follows meshio/Abaqus C3D8.
_HEX8_CORNERS_RST = np.array(
    [
        [-1.0, -1.0, -1.0],
        [+1.0, -1.0, -1.0],
        [+1.0, +1.0, -1.0],
        [-1.0, +1.0, -1.0],
        [-1.0, -1.0, +1.0],
        [+1.0, -1.0, +1.0],
        [+1.0, +1.0, +1.0],
        [-1.0, +1.0, +1.0],
    ],
    dtype=np.float64,
)

# HEX20: 8 corners as HEX8, then 12 edge midpoints in meshio C3D20 order.
_HEX20_NODES_RST = np.array(
    [
        [-1.0, -1.0, -1.0],
        [+1.0, -1.0, -1.0],
        [+1.0, +1.0, -1.0],
        [-1.0, +1.0, -1.0],
        [-1.0, -1.0, +1.0],
        [+1.0, -1.0, +1.0],
        [+1.0, +1.0, +1.0],
        [-1.0, +1.0, +1.0],
        [0.0, -1.0, -1.0],  # 8  = mid(0,1)
        [+1.0, 0.0, -1.0],  # 9  = mid(1,2)
        [0.0, +1.0, -1.0],  # 10 = mid(2,3)
        [-1.0, 0.0, -1.0],  # 11 = mid(3,0)
        [0.0, -1.0, +1.0],  # 12 = mid(4,5)
        [+1.0, 0.0, +1.0],  # 13 = mid(5,6)
        [0.0, +1.0, +1.0],  # 14 = mid(6,7)
        [-1.0, 0.0, +1.0],  # 15 = mid(7,4)
        [-1.0, -1.0, 0.0],  # 16 = mid(0,4)
        [+1.0, -1.0, 0.0],  # 17 = mid(1,5)
        [+1.0, +1.0, 0.0],  # 18 = mid(2,6)
        [-1.0, +1.0, 0.0],  # 19 = mid(3,7)
    ],
    dtype=np.float64,
)

# Tet4 corner barycentric coordinates (L0, L1, L2, L3).
_TET4_CORNERS_BARY = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

# Tet10: 4 corners, then 6 edge midpoints in meshio C3D10 order.
_TET10_NODES_BARY = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.5, 0.5, 0.0, 0.0],  # 4 = mid(0,1)
        [0.0, 0.5, 0.5, 0.0],  # 5 = mid(1,2)
        [0.5, 0.0, 0.5, 0.0],  # 6 = mid(0,2)
        [0.5, 0.0, 0.0, 0.5],  # 7 = mid(0,3)
        [0.0, 0.5, 0.0, 0.5],  # 8 = mid(1,3)
        [0.0, 0.0, 0.5, 0.5],  # 9 = mid(2,3)
    ],
    dtype=np.float64,
)


def _hex8_shape_at(pts_rst: np.ndarray) -> np.ndarray:
    """``N[i, k]``: the 8 trilinear HEX8 shape functions at ``(n, 3)`` points ``(r, s, t)``."""
    r_k = _HEX8_CORNERS_RST[:, 0]
    s_k = _HEX8_CORNERS_RST[:, 1]
    t_k = _HEX8_CORNERS_RST[:, 2]
    r = pts_rst[:, 0:1]
    s = pts_rst[:, 1:2]
    t = pts_rst[:, 2:3]
    N = (1.0 + r_k * r) * (1.0 + s_k * s) * (1.0 + t_k * t) / 8.0
    return N


def _tet4_shape_at(pts_bary: np.ndarray) -> np.ndarray:
    """``N[i, k] = L_k``: the 4 Tet4 shape functions at ``(n, 4)`` barycentric points."""
    return pts_bary.copy()


def _build_hex20_to_hex8() -> np.ndarray:
    """HEX20 -> HEX8 table (20 x 8)."""
    return _hex8_shape_at(_HEX20_NODES_RST)


def _build_tet10_to_tet4() -> np.ndarray:
    """Tet10 -> Tet4 table (10 x 4)."""
    return _tet4_shape_at(_TET10_NODES_BARY)


_P_HEX20_TO_HEX8: np.ndarray = _build_hex20_to_hex8()
_P_TET10_TO_TET4: np.ndarray = _build_tet10_to_tet4()

_REGISTRY: dict[str, np.ndarray] = {
    "HEX20": _P_HEX20_TO_HEX8,
    "HEX8": np.eye(8, dtype=np.float64),
    "TET10": _P_TET10_TO_TET4,
    "TET4": np.eye(4, dtype=np.float64),
    "C3D20": _P_HEX20_TO_HEX8,
    "C3D20R": _P_HEX20_TO_HEX8,
    "C3D8": np.eye(8, dtype=np.float64),
    "C3D8R": np.eye(8, dtype=np.float64),
    "C3D10": _P_TET10_TO_TET4,
    "C3D4": np.eye(4, dtype=np.float64),
}

# Read-only: an in-place edit would break R_p == P_p^T for later callers.
for _tbl in _REGISTRY.values():
    _tbl.flags.writeable = False


def get_p_table(elem_type: str) -> np.ndarray:
    """Read-only ``(fine_nodes, coarse_nodes)`` float64 table for ``elem_type`` (case-insensitive).

    HEX20/C3D20(R) give 20x8, Tet10/C3D10 10x4, linear types identity; an
    unknown type gives an 8x8 identity with a ``RuntimeWarning``.
    """
    key = elem_type.upper()
    if key not in _REGISTRY:
        import warnings

        warnings.warn(
            f"p_transfer: unknown element type {elem_type!r}; returning 8x8 identity.",
            RuntimeWarning,
            stacklevel=2,
        )
        fallback = np.eye(8, dtype=np.float64)
        fallback.flags.writeable = False
        return fallback
    return _REGISTRY[key]


def get_r_table(elem_type: str) -> np.ndarray:
    """``R_p = P_p^T``, shape ``(coarse_nodes, fine_nodes)``, as a writable copy."""
    return get_p_table(elem_type).T.copy()


def get_p_vector_form(elem_type: str, ndof: int = 3) -> np.ndarray:
    """``P_u = P (x) I_ndof``, shape ``(fine_nodes * ndof, coarse_nodes * ndof)``."""
    P = get_p_table(elem_type)
    return np.kron(P, np.eye(ndof, dtype=np.float64))


class PTransferRegistry:
    """Keyed access to the p-transfer tables; ``R = P^T``."""

    def get_p(self, elem_type: str) -> np.ndarray:
        return get_p_table(elem_type)

    def get_r(self, elem_type: str) -> np.ndarray:
        return get_r_table(elem_type)

    def get_p_vector(self, elem_type: str, ndof: int = 3) -> np.ndarray:
        return get_p_vector_form(elem_type, ndof)

    def known_types(self) -> list[str]:
        return sorted(_REGISTRY.keys())
