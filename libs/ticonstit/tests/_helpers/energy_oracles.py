"""Closed-form energy oracles used by several ticonstit tests (NumPy, f64)."""

import numpy as np

from ticonstit.utils.elastic_tensor import contract_C4


def strain_energy(C4: np.ndarray, strain: np.ndarray) -> float:
    """``ε : C : ε`` (twice the quadratic strain energy if ``C`` is major-symmetric)."""
    eps = np.asarray(strain, dtype=np.float64)
    return float(np.einsum("ij,ij->", eps, contract_C4(C4, eps)))


def surface_energy_per_area(Gc: float, ell_local, ell_gradient) -> float:
    r"""AT1/AT2 crack energy per area ``Gc sqrt(ell_gradient / ell_local)`` of a split length scale."""
    a = np.asarray(ell_local, dtype=float)
    b = np.asarray(ell_gradient, dtype=float)
    if np.any(a <= 0.0) or np.any(b <= 0.0):
        raise ValueError("ell_local and ell_gradient must be strictly positive")
    return float(Gc) * np.sqrt(b / a)
