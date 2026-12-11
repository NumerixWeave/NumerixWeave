"""Two-phase bulk phase-field closure fixtures shared by the bulk-PF unit tests."""

import numpy as np

from tifft.domains.composite_bulk_pf import (
    CompositeBulkPFClosure,
    resolve_constituent_bulk_pf_profile,
)

MATRIX_RAW = {"Gc": 0.038, "ell": 0.065, "xi": 1.0, "a1": 2.0, "a2": -0.5, "kappa": 1.0e-4}
YARN_RAW = {"Gc": 0.040, "ell": 0.065, "xi": 1.0, "a1": 2.0, "a2": -0.5, "kappa": 1.0e-4}


def matrix_yarn_profiles():
    matrix = resolve_constituent_bulk_pf_profile("matrix", 0, MATRIX_RAW, bulk_modulus=2.07e5)
    yarn = resolve_constituent_bulk_pf_profile("yarn", 1, YARN_RAW, bulk_modulus=1.07e5)
    return matrix, yarn


def random_two_phase_closure(dims, seed=4):
    """Matrix/yarn closure with a random yarn fraction in ``[0.2, 0.8]`` per voxel."""
    matrix, yarn = matrix_yarn_profiles()
    rng = np.random.default_rng(seed)
    f = np.zeros((*dims, 2))
    f[..., 1] = rng.uniform(0.2, 0.8, size=dims)
    f[..., 0] = 1.0 - f[..., 1]
    return CompositeBulkPFClosure((matrix, yarn), f)


def H_of_d(d, base):
    """``H_a(d) = base_a * (1 + 2.5 d + 0.8 d^2)``: a smooth drive that grows with damage."""
    return base * (1.0 + 2.5 * d + 0.8 * d * d)[..., None]


def dH_of_d(d, base):
    return base * (2.5 + 1.6 * d)[..., None]


def damage_state(dims, seed=9, d_val=0.33):
    """``(d, base, d_prev)`` with ``d_prev`` strictly below ``d``."""
    rng = np.random.default_rng(seed)
    d = np.full(dims, d_val) + rng.uniform(-0.05, 0.05, size=dims)
    base = 1.0e-3 * rng.uniform(0.5, 1.5, size=(*dims, 2))
    d_prev = d - rng.uniform(0.01, 0.09, size=dims)
    return d, base, d_prev
