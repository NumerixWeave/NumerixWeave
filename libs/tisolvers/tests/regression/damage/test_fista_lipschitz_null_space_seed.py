"""Regression: FISTA Lipschitz estimate must not collapse on a seed in A's null space.

An eroded FE mesh drops its dead elements from the phase-field operator, so the rows of
orphan nodes (pinned to d = d_old = 1) are zero. A warm start supported only on those dofs
gave ``A d = 0``, ``L = L_FLOOR`` and a 1e12 step that drove every free dof with a positive
gradient pull to the upper bound (fem/12, Gc_asb 1.5e4, step 245). see lesson L20261106-y014
"""

import numpy as np
import taichi as ti

from tisolvers.damage import DamageLayout, FISTASolver

NX = NY = 24
N_DEAD = 4  # columns i < N_DEAD are "orphan" dofs: zero rows and columns in A
C_REACT = 1.0


@ti.data_oriented
class _DeadBlockLaplacian:
    """``A = -Δ + c`` on the live dofs (reflected stencil), zero on the dead block."""

    def __init__(self, dtype=ti.f64):
        self.h = 1.0 / (NX - 1)
        self.d = ti.field(dtype=dtype, shape=(NX, NY))
        self.d_old = ti.field(dtype=dtype, shape=(NX, NY))
        self.rhs = ti.field(dtype=dtype, shape=(NX, NY))

    @ti.kernel
    def apply_A(self, y: ti.template(), x: ti.template()):
        h2 = self.h * self.h
        for i, j in y:
            if i < N_DEAD:
                y[i, j] = 0.0
            else:
                acc = C_REACT * x[i, j]
                for di, dj in ti.static(((-1, 0), (1, 0), (0, -1), (0, 1))):
                    ii = ti.min(ti.max(i + di, 0), NX - 1)
                    jj = ti.min(ti.max(j + dj, 0), NY - 1)
                    if ii < N_DEAD:  # dead neighbour: the dropped element couples nothing
                        ii = i
                        jj = j
                    acc += (x[i, j] - x[ii, jj]) / h2
                y[i, j] = acc


def _dense_live(h: float) -> np.ndarray:
    """Dense ``A`` restricted to the live dofs (row-major (i, j) over i >= N_DEAD)."""
    live = [(i, j) for i in range(N_DEAD, NX) for j in range(NY)]
    idx = {p: k for k, p in enumerate(live)}
    A = np.zeros((len(live), len(live)))
    for (i, j), r in idx.items():
        A[r, r] += C_REACT
        for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ii = min(max(i + di, 0), NX - 1)
            jj = min(max(j + dj, 0), NY - 1)
            if ii < N_DEAD:
                ii, jj = i, j
            A[r, r] += 1.0 / h**2
            A[r, idx[(ii, jj)]] -= 1.0 / h**2
    return A


def test_fista_lipschitz_null_space_seed_does_not_saturate():
    prob = _DeadBlockLaplacian()
    seed = np.zeros((NX, NY))
    seed[:N_DEAD, :] = 1.0  # damage only on the orphan dofs
    prob.d.from_numpy(seed)
    prob.d_old.from_numpy(seed)
    rhs = np.zeros((NX, NY))
    rhs[N_DEAD, NY // 2] = 50.0  # one positive drive next to the dead block
    prob.rhs.from_numpy(rhs)

    layout = DamageLayout(ndim=2, dims=(NX, NY), kind="scalar")
    solver = FISTASolver(layout, dtype=ti.f64)
    solver.set_operator(prob.apply_A)
    solver.set_rhs(prob.rhs)
    solver.finalize()

    A_live = _dense_live(prob.h)
    lam_max = float(np.linalg.eigvalsh(A_live).max())
    L = solver.estimate_lipschitz(prob.d)
    assert 0.5 * lam_max < L, f"null-space seed collapsed L: {L:.3e} vs lambda_max {lam_max:.3e}"

    prob.d.from_numpy(seed)
    result = solver.solve(prob.d, prob.d_old, max_iter=5000, tol=1e-10, verbose=0)
    assert result["lipschitz_clamped"] is False, result
    assert result["converged"], result

    d = prob.d.to_numpy()
    d_ref = np.linalg.solve(A_live, rhs[N_DEAD:, :].ravel()).reshape(NX - N_DEAD, NY)
    assert d_ref.min() >= 0.0 and d_ref.max() < 1.0, "reference must be box-inactive"
    np.testing.assert_allclose(d[N_DEAD:, :], d_ref, atol=1e-6)
    np.testing.assert_array_equal(d[:N_DEAD, :], 1.0)
    # Pre-fix: the 1e12 step saturates the live dofs the drive reaches.
    assert int((d[N_DEAD:, :] >= 1.0 - 1e-12).sum()) == 0
