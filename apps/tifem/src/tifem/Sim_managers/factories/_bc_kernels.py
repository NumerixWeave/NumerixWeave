"""Dirichlet write kernels for the BC factory.

Kept out of ``bc_factory.py``: under ``from __future__ import annotations`` Taichi
rejects the string-form ``ti.template()`` kernel annotations.
"""

import taichi as ti


@ti.kernel
def write_dirichlet_pairs(
    xD: ti.template(),
    node_idx: ti.template(),
    comp_idx: ti.template(),
    vals: ti.template(),
    n: ti.i32,
):
    """Write ``vals`` into the vector field ``xD`` at (node, comp) pairs, on device.

    see lesson L032 (no to_numpy/from_numpy round-trip).
    """
    for i in range(n):
        xD[node_idx[i]][comp_idx[i]] = vals[i]


@ti.kernel
def write_uniform_dirichlet_pairs(
    xD: ti.template(),
    node_idx: ti.template(),
    comp_idx: ti.template(),
    vals: ti.template(),
    n: ti.i32,
    value: ti.f64,
):
    """Apply the uniform value and retain it in the updater's rollback field.

    See lesson L20261111-2s1r.
    """
    for i in range(n):
        vals[i] = value
        xD[node_idx[i]][comp_idx[i]] = ti.cast(value, xD.dtype)


@ti.kernel
def write_scalar_dirichlet_pairs(
    xD: ti.template(),
    node_idx: ti.template(),
    vals: ti.template(),
    n: ti.i32,
):
    """Write ``vals`` into the scalar field ``xD`` at ``node_idx``."""
    for i in range(n):
        xD[node_idx[i]] = vals[i]


@ti.kernel
def write_dirichlet_mask_and_values(
    mask: ti.template(),
    xD: ti.template(),
    node_idx: ti.template(),
    comp_idx: ti.template(),
    vals: ti.template(),
    n: ti.i32,
):
    """Set ``mask = 1`` and ``xD = vals`` at each (node, comp) pair."""
    for i in range(n):
        mask[node_idx[i]][comp_idx[i]] = 1
        xD[node_idx[i]][comp_idx[i]] = vals[i]
