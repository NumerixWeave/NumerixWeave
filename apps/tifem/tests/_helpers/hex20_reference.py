"""NumPy reference of the 20-node serendipity hexahedron.

Shape functions and their derivatives are written here from the element's definition and
take the reference position of each node from the element's own coordinates, so they do not
depend on the node order of the connectivity. ``mass`` is the HRZ lump on the 27-point Gauss
rule, ``gradients`` the physical shape gradients at given reference points, ``internal_force``
the nodal force of a first Piola–Kirchhoff (or small-strain Cauchy) stress field.
"""

from __future__ import annotations

from itertools import product

import numpy as np

_VOIGT = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def _reference_nodes(x: np.ndarray) -> np.ndarray:
    """Reference coordinates (-1, 0, 1 per axis) of the nodes of one straight-edged brick."""
    low, high = x.min(axis=0), x.max(axis=0)
    return np.rint(2.0 * (x - low) / (high - low) - 1.0)


def shape(ref: np.ndarray, point) -> tuple[np.ndarray, np.ndarray]:
    """Shape functions (20,) and reference derivatives (20, 3) at ``point``."""
    point = np.asarray(point, dtype=np.float64)
    values = np.empty(20)
    derivatives = np.empty((20, 3))
    for a, node in enumerate(ref):
        mid = np.flatnonzero(node == 0)
        if mid.size == 0:
            factors = 1.0 + node * point
            bracket = (node * point).sum() - 2.0
            values[a] = factors.prod() * bracket / 8.0
            for axis in range(3):
                others = np.delete(factors, axis).prod()
                derivatives[a, axis] = node[axis] * others * (bracket + factors[axis]) / 8.0
        else:
            m = int(mid[0])
            b, c = (axis for axis in range(3) if axis != m)
            fb, fc = 1.0 + node[b] * point[b], 1.0 + node[c] * point[c]
            bubble = 1.0 - point[m] ** 2
            values[a] = bubble * fb * fc / 4.0
            derivatives[a, m] = -2.0 * point[m] * fb * fc / 4.0
            derivatives[a, b] = bubble * node[b] * fc / 4.0
            derivatives[a, c] = bubble * fb * node[c] / 4.0
    return values, derivatives


def gradients(
    position: np.ndarray, connectivity: np.ndarray, points: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Physical gradients ``(element, point, node, 3)`` and ``det J`` at reference ``points``."""
    grads = np.empty((len(connectivity), len(points), 20, 3))
    det = np.empty((len(connectivity), len(points)))
    for element, nodes in enumerate(connectivity):
        x = position[nodes]
        ref = _reference_nodes(x)
        for gp, point in enumerate(points):
            _, d_ref = shape(ref, point)
            jacobian = x.T @ d_ref
            grads[element, gp] = d_ref @ np.linalg.inv(jacobian)
            det[element, gp] = np.linalg.det(jacobian)
    return grads, det


def mass(position: np.ndarray, connectivity: np.ndarray, density: np.ndarray) -> np.ndarray:
    """HRZ-lumped nodal mass: the diagonal ``N_a^2`` integrals on the 27-point rule, scaled per
    element to the element's mass."""
    abscissa = np.sqrt(0.6) * np.array([-1.0, 0.0, 1.0])
    weight = np.array([5.0, 8.0, 5.0]) / 9.0
    nodal = np.zeros(len(position))
    for nodes, rho in zip(connectivity, density, strict=True):
        x = position[nodes]
        ref = _reference_nodes(x)
        diagonal = np.zeros(20)
        total = 0.0
        for i, j, k in product(range(3), repeat=3):
            values, d_ref = shape(ref, (abscissa[i], abscissa[j], abscissa[k]))
            volume = weight[i] * weight[j] * weight[k] * abs(np.linalg.det(x.T @ d_ref))
            diagonal += rho * volume * values**2
            total += rho * volume
        np.add.at(nodal, nodes, diagonal * total / diagonal.sum())
    return nodal


def small_strain(displacement, connectivity, grads) -> np.ndarray:
    """Tensorial Voigt strain ``(element, point, 6)`` of a nodal displacement."""
    grad_u = np.einsum("eni,egnj->egij", displacement[connectivity], grads)
    strain = 0.5 * (grad_u + grad_u.swapaxes(-1, -2))
    return np.stack([strain[..., i, j] for i, j in _VOIGT], axis=-1)


def deformation_gradient(displacement, connectivity, grads) -> np.ndarray:
    """``F = I + grad u`` per element and point."""
    return np.eye(3) + np.einsum("eni,egnj->egij", displacement[connectivity], grads)


def tensor(voigt: np.ndarray) -> np.ndarray:
    """Symmetric tensors of Voigt rows in the order xx, yy, zz, xy, xz, yz."""
    out = np.empty((*voigt.shape[:-1], 3, 3))
    for row, (i, j) in enumerate(_VOIGT):
        out[..., i, j] = out[..., j, i] = voigt[..., row]
    return out


def internal_force(n_nodes, connectivity, grads, det, weights, stress) -> np.ndarray:
    """Nodal force ``sum_gp P . grad N  w det J`` of the stress tensors ``(element, point, 3, 3)``.

    ``stress`` is the first Piola–Kirchhoff stress with reference gradients, or the Cauchy
    stress in small strain.
    """
    force = np.zeros((n_nodes, 3))
    element_force = np.einsum("egij,egnj,eg->eni", stress, grads, det * weights)
    np.add.at(force, connectivity, element_force)
    return force
