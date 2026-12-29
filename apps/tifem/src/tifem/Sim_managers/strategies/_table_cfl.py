"""Element lengths of the explicit step for table elements without a geometric length formula.

The hexahedron and the tetrahedron have a length ``V / A_max`` whose limit ``C h / c`` was
calibrated by scans of element shapes. The 6-node wedge has none; its length comes from the
element itself. For one free element with the lumped mass ``M_e`` the Law integrator assembles
(HRZ over the table's mass rule) and the stiffness ``K_e`` of the table's stiffness rule, the
largest frequency is ``omega_e^2 = lambda_max(M_e^-1 K_e)``, and the length is
``h_e = 2 c / omega_e`` with ``c`` the P-wave speed. A step ``C h_e / c`` with ``C <= 1`` is
then within the limit ``2 / omega_e`` of that element.

For a lumped mass, the largest frequency of the assembled free mesh is at most the largest of
its free elements (the element eigenvalue inequality: the Rayleigh quotient of the assembly is
a weighted mean of those of its elements), and constraints only lower it. So
``dt = C min_e h_e / c`` is stable for the mesh for every ``C <= 1``.

``h_e`` must not depend on the material, since it serves every card: at a fixed P-wave modulus
``K_e`` is linear in ``mu`` and ``lambda_max`` is convex in ``K_e``, so the larger value of the
two ends, Poisson ratio 0 and 1/2, bounds every ratio between them
(``_stable_courant.poisson_ends``). With unit P-wave modulus and density, ``c = 1``.

numpy only; the work arrays of one block of elements take about 30 MB for the wedge.
"""

from __future__ import annotations

from typing import Any

import numpy as np

# Elements per block of the host computation.
_BLOCK = 4096
# (lame, mu) at unit P-wave modulus, Poisson ratio 0 and 1/2.
_POISSON_ENDS = ((0.0, 0.5), (1.0, 0.0))


def _elasticity(lame: float, mu: float) -> np.ndarray:
    """Isotropic stiffness for engineering strains ``(xx, yy, zz, xy, xz, yz)``."""
    D = np.zeros((6, 6))
    D[:3, :3] = lame
    D[np.arange(3), np.arange(3)] += 2.0 * mu
    D[np.arange(3, 6), np.arange(3, 6)] = mu
    return D


def _strain_operator(grad: np.ndarray) -> np.ndarray:
    """``B[..., 6, 3 n]`` (engineering shear) from ``grad[..., n, 3]`` = ``dN_a / dx_i``."""
    n = grad.shape[-2]
    B = np.zeros((*grad.shape[:-2], 6, 3 * n))
    gx, gy, gz = grad[..., 0], grad[..., 1], grad[..., 2]
    # column 3 a + c holds the displacement component c of node a
    B[..., 0, 0::3] = gx
    B[..., 1, 1::3] = gy
    B[..., 2, 2::3] = gz
    B[..., 3, 0::3] = gy
    B[..., 3, 1::3] = gx
    B[..., 4, 0::3] = gz
    B[..., 4, 2::3] = gx
    B[..., 5, 1::3] = gz
    B[..., 5, 2::3] = gy
    return B


def lumped_mass(x: np.ndarray, table: Any) -> np.ndarray:
    """HRZ-lumped nodal masses ``[e][a]`` at unit density, over the table's mass rule, as the
    Law integrator assembles them."""
    rule = table.mass
    J = np.einsum("eai,qak->eqik", x, rule.dN)
    volume = rule.weights[None, :] * np.abs(np.linalg.det(J))
    diagonal = np.einsum("eq,qa->ea", volume, rule.N * rule.N)
    return diagonal * (volume.sum(axis=1) / diagonal.sum(axis=1))[:, None]


def stiffness(x: np.ndarray, table: Any, lame: float, mu: float) -> np.ndarray:
    """Element stiffness matrices ``[e][3 n][3 n]`` of an isotropic material over the table's
    stiffness rule, degrees of freedom node by node."""
    rule = table.stiffness
    J = np.einsum("eai,qak->eqik", x, rule.dN)
    grad = np.einsum("qak,eqki->eqai", rule.dN, np.linalg.inv(J))
    B = _strain_operator(grad)
    weight = rule.weights[None, :] * np.abs(np.linalg.det(J))
    return np.einsum("eq,eqsi,st,eqtj->eij", weight, B, _elasticity(lame, mu), B)


def element_frequencies_sq(x: np.ndarray, table: Any, lame: float, mu: float) -> np.ndarray:
    """``lambda_max(M_e^-1 K_e)`` of each free element ``[e]`` at unit density."""
    mass = np.repeat(lumped_mass(x, table), 3, axis=1)
    scale = 1.0 / np.sqrt(mass)
    A = stiffness(x, table, lame, mu) * scale[:, :, None] * scale[:, None, :]
    return np.linalg.eigvalsh(A)[:, -1]


def table_element_lengths(
    coordinates: np.ndarray, connectivity: np.ndarray, table: Any
) -> np.ndarray:
    """``h_e = 2 / omega_e`` ``[e]`` of every element at unit P-wave modulus and density, the
    larger frequency of the two Poisson ends; ``connectivity`` is in the table's node order."""
    coordinates = np.asarray(coordinates, dtype=float)
    connectivity = np.asarray(connectivity)
    lengths = np.empty(len(connectivity))
    for first in range(0, len(connectivity), _BLOCK):
        x = coordinates[connectivity[first : first + _BLOCK]]
        largest = np.maximum.reduce(
            [element_frequencies_sq(x, table, lame, mu) for lame, mu in _POISSON_ENDS]
        )
        lengths[first : first + len(x)] = 2.0 / np.sqrt(largest)
    return lengths
