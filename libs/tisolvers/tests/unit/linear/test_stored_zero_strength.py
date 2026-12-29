"""Stored exact zeros are no connection: strength of connection and the built hierarchy are the
same with and without them, for every ``theta`` including 0.
"""

import numpy as np
import pytest

from tisolvers.linear import NpCSR, build_hierarchy
from tisolvers.linear.smoothed_aggregation import (
    block_strength_of_connection,
    strength_of_connection,
)
from tisolvers.linear.supernode_aggregation import supernode_strength_of_connection


def _laplacian_2d(m):
    """5-point Laplacian on an m x m grid as COO triplets, with a small shift."""
    rows, cols, vals = [], [], []
    for i in range(m):
        for j in range(m):
            r = i * m + j
            rows.append(r)
            cols.append(r)
            vals.append(4.0 + 1.0e-3)
            for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ii, jj = i + di, j + dj
                if 0 <= ii < m and 0 <= jj < m:
                    rows.append(r)
                    cols.append(ii * m + jj)
                    vals.append(-1.0)
    return np.array(rows), np.array(cols), np.array(vals)


def _with_and_without_zeros(m):
    """The same operator twice: plain, and with zeros stored on the diagonal neighbours."""
    rows, cols, vals = _laplacian_2d(m)
    n = m * m
    plain = NpCSR((vals, (rows, cols)), shape=(n, n))
    zr, zc = [], []
    for i in range(m - 1):
        for j in range(m - 1):
            a, b = i * m + j, (i + 1) * m + j + 1
            zr += [a, b]
            zc += [b, a]
    zeros = NpCSR(
        (
            np.concatenate([vals, np.zeros(len(zr))]),
            (np.concatenate([rows, zr]), np.concatenate([cols, zc])),
        ),
        shape=(n, n),
    )
    assert zeros.nnz == plain.nnz + len(zr)
    return plain, zeros


def _pattern(S):
    S = NpCSR(S)
    S.sort_indices()
    return S.indptr.tolist(), S.indices.tolist()


@pytest.mark.parametrize("theta", [0.0, 0.08])
def test_scalar_strength_ignores_stored_zeros(theta):
    plain, zeros = _with_and_without_zeros(6)
    assert _pattern(strength_of_connection(zeros, theta)) == _pattern(
        strength_of_connection(plain, theta)
    )


@pytest.mark.parametrize("theta", [0.0, 0.08])
def test_block_and_supernode_strength_ignore_all_zero_blocks(theta):
    plain, zeros = _with_and_without_zeros(6)  # 36 DOFs, 18 nodes of 2 DOFs
    node_of_dof = np.repeat(np.arange(18), 2)
    assert _pattern(block_strength_of_connection(zeros, 2, theta)) == _pattern(
        block_strength_of_connection(plain, 2, theta)
    )
    assert _pattern(supernode_strength_of_connection(zeros, node_of_dof, theta)) == _pattern(
        supernode_strength_of_connection(plain, node_of_dof, theta)
    )


@pytest.mark.parametrize("theta", [0.0, 0.08])
def test_hierarchy_is_the_same_with_stored_zeros(theta):
    plain, zeros = _with_and_without_zeros(12)
    ref = build_hierarchy(plain, theta=theta, max_coarse=8)
    got = build_hierarchy(zeros, theta=theta, max_coarse=8)
    assert [lvl.ndof for lvl in got] == [lvl.ndof for lvl in ref]
    for lg, lr in zip(got, ref, strict=True):
        np.testing.assert_allclose(lg.A_csr.toarray(), lr.A_csr.toarray(), rtol=1e-12, atol=1e-14)
        if lr.P_csr is not None:
            np.testing.assert_allclose(
                lg.P_csr.toarray(), lr.P_csr.toarray(), rtol=1e-12, atol=1e-14
            )
