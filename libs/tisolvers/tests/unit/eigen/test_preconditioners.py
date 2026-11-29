"""Fixed SPD residual preconditioners (Jacobi, Chebyshev) in scalar and block form: definiteness, spectral bounds and the SPD contract gate."""

import numpy as np
import pytest
import scipy.sparse as sp
import taichi as ti

from tisolvers.eigen import EigenStatus, LOBPCGSolver
from tisolvers.eigen.preconditioners import (
    ChebyshevPreconditioner,
    DeclaredSPDAction,
    JacobiPreconditioner,
    SPDContract,
    SPDQualificationError,
    attach_spd_preconditioner,
    estimate_lambda_max,
    gershgorin_upper_bound,
    probe_spd_action,
    qualify_spd_action,
)


@ti.data_oriented
class CSROperator:
    def __init__(self, matrix):
        matrix = sp.csr_matrix(matrix)
        self.n = matrix.shape[0]
        self.rows = ti.field(ti.i32, shape=self.n + 1)
        self.columns = ti.field(ti.i32, shape=matrix.nnz)
        self.data = ti.field(ti.f64, shape=matrix.nnz)
        self.rows.from_numpy(matrix.indptr.astype(np.int32))
        self.columns.from_numpy(matrix.indices.astype(np.int32))
        self.data.from_numpy(matrix.data.astype(np.float64))

    @ti.kernel
    def action(self, out: ti.template(), inp: ti.template()):
        for i in range(self.n):
            value = ti.cast(0.0, ti.f64)
            for entry in range(self.rows[i], self.rows[i + 1]):
                value += self.data[entry] * inp[self.columns[entry]]
            out[i] = value


def variable_diffusion(n, contrast=100.0, seed=3):
    coefficients = contrast ** np.random.default_rng(seed).uniform(0.0, 1.0, n + 1)
    return sp.diags(
        [-coefficients[1:-1], coefficients[:-1] + coefficients[1:], -coefficients[1:-1]],
        [-1, 0, 1],
        format="csr",
    )


def laplacian_3d(m):
    line = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(m, m))
    eye = sp.eye(m)
    return (
        sp.kron(sp.kron(line, eye), eye)
        + sp.kron(sp.kron(eye, line), eye)
        + sp.kron(sp.kron(eye, eye), line)
    ).tocsr()


def materialize(apply, n):
    """Dense matrix of a field action, column by column (test-only host export)."""
    unit = ti.field(ti.f64, shape=n)
    image = ti.field(ti.f64, shape=n)
    dense = np.zeros((n, n))
    for column in range(n):
        vector = np.zeros(n)
        vector[column] = 1.0
        unit.from_numpy(vector)
        apply(image, unit)
        dense[:, column] = image.to_numpy()
    return dense


def exact_lambda_max(matrix, inverse_diagonal=None):
    dense = matrix.toarray()
    if inverse_diagonal is not None:
        scale = np.sqrt(inverse_diagonal)
        dense = scale[:, None] * dense * scale[None, :]
    return float(np.linalg.eigvalsh(dense)[-1])


@pytest.mark.parametrize("degree", [1, 2, 5, 9])
@pytest.mark.parametrize("inner_kind", ["identity", "jacobi"])
def test_chebyshev_action_is_symmetric_positive_definite(degree, inner_kind):
    matrix = variable_diffusion(24)
    operator = CSROperator(matrix)
    inverse = 1.0 / matrix.diagonal()
    jacobi = JacobiPreconditioner(matrix.diagonal())
    inner = jacobi if inner_kind == "jacobi" else None
    upper = exact_lambda_max(matrix, inverse if inner is not None else None) * 1.05
    action = ChebyshevPreconditioner(
        operator.action, 24, upper / (10 * degree**2), upper, degree, inner=inner
    )
    dense = materialize(action.apply, 24)
    scale = np.abs(dense).max()
    np.testing.assert_allclose(dense, dense.T, atol=1e-13 * scale)
    assert np.linalg.eigvalsh(0.5 * (dense + dense.T))[0] > 0.0
    vectors = np.random.default_rng(11).standard_normal((24, 8))
    assert np.all(np.einsum("ij,ij->j", vectors, dense @ vectors) > 0.0)
    # The device recurrence is the Chebyshev semi-iteration polynomial p(M^-1 A) M^-1.
    inner_matrix = np.diag(inverse) if inner is not None else np.eye(24)
    residual, reference, search = np.eye(24), np.zeros((24, 24)), None
    for step, (a, b) in enumerate(action.coefficients):
        preconditioned = inner_matrix @ residual
        search = preconditioned if step == 0 else b * search + preconditioned
        reference += a * search
        residual = residual - a * (matrix @ search)
    np.testing.assert_allclose(dense, reference, rtol=1e-12, atol=1e-14 * scale)
    report = probe_spd_action(action, 24)
    assert report["minimum_rayleigh"] > 0.0


def test_jacobi_action_is_the_positive_reciprocal_diagonal():
    diagonal = np.linspace(0.5, 7.0, 10)
    action = JacobiPreconditioner(diagonal)
    np.testing.assert_allclose(materialize(action.apply, 10), np.diag(1.0 / diagonal), rtol=1e-15)
    assert callable(qualify_spd_action(action))
    assert action.operator_applications_per_apply == 0


@pytest.mark.parametrize("problem", ["diffusion", "laplacian_3d"])
@pytest.mark.parametrize("inner_kind", ["identity", "jacobi"])
def test_lambda_max_estimator_is_a_lower_bound_and_safety_covers_it(problem, inner_kind):
    matrix = variable_diffusion(200) if problem == "diffusion" else laplacian_3d(8)
    n = matrix.shape[0]
    operator = CSROperator(matrix)
    inverse = 1.0 / matrix.diagonal()
    inner = JacobiPreconditioner(matrix.diagonal()) if inner_kind == "jacobi" else None
    exact = exact_lambda_max(matrix, inverse if inner is not None else None)
    estimate = estimate_lambda_max(operator.action, n, inner=inner)
    assert estimate.rayleigh <= exact * (1.0 + 1e-12)
    assert estimate.upper >= exact
    assert estimate.upper == pytest.approx(1.1 * estimate.rayleigh)
    assert len(estimate.history) == 40 and estimate.operator_applications == 40
    # Rayleigh quotients of an SPD pencil rise monotonically towards lambda_max.
    assert np.all(np.diff(estimate.history) >= -1e-12 * exact)
    # Shorter iterations only under-estimate further: the reason for the defaults.
    short = estimate_lambda_max(operator.action, n, inner=inner, steps=5, safety=1.0)
    assert short.upper <= estimate.rayleigh
    bound = gershgorin_upper_bound(matrix, inverse if inner is not None else None)
    assert bound >= exact * (1.0 - 1e-14)


def test_even_degree_turns_indefinite_above_its_band_and_odd_degree_does_not():
    matrix = variable_diffusion(24)
    operator = CSROperator(matrix)
    exact = exact_lambda_max(matrix)
    under = 0.4 * exact  # deliberately violates the lam_hi >= lambda_max contract
    even = ChebyshevPreconditioner(operator.action, 24, under / 100, under, 8)
    odd = ChebyshevPreconditioner(operator.action, 24, under / 100, under, 9)
    even_dense = materialize(even.apply, 24)
    odd_dense = materialize(odd.apply, 24)
    assert np.linalg.eigvalsh(0.5 * (even_dense + even_dense.T))[0] < 0.0
    assert np.linalg.eigvalsh(0.5 * (odd_dense + odd_dense.T))[0] > 0.0


class _FixedStepCG:
    """k CG steps from zero: step lengths depend on the residual, so not linear."""

    spd_contract = SPDContract("fixed-step inner CG", linear=False)

    def __init__(self, matrix, steps):
        self.matrix = matrix.toarray()
        self.steps = steps

    def apply(self, out, inp):
        rhs = inp.to_numpy()
        x, r = np.zeros_like(rhs), rhs.copy()
        p, rr = r.copy(), r @ r
        for _ in range(self.steps):
            ap = self.matrix @ p
            alpha = rr / (p @ ap)
            x += alpha * p
            r -= alpha * ap
            rr, previous = r @ r, rr
            p = r + (rr / previous) * p
        out.from_numpy(x)


def test_fixed_iteration_inner_cg_is_rejected_as_a_nonlinear_action():
    matrix = variable_diffusion(24)
    cg = _FixedStepCG(matrix, steps=4)
    with pytest.raises(SPDQualificationError, match="not linear"):
        probe_spd_action(cg.apply, 24)
    with pytest.raises(SPDQualificationError, match="nonlinear inner solve"):
        qualify_spd_action(cg)
    solver = LOBPCGSolver(24, nev=1, block_size=2)
    with pytest.raises(SPDQualificationError):
        attach_spd_preconditioner(solver, cg)
    assert solver.preconditioner is None


def test_indefinite_inverse_and_undeclared_callables_are_rejected():
    diagonal = np.where(np.arange(16) % 4 == 0, 1.0, -1.0)
    field = ti.field(ti.f64, shape=16)
    field.from_numpy(diagonal)

    @ti.kernel
    def indefinite(out: ti.template(), inp: ti.template()):
        for i in range(16):
            out[i] = field[i] * inp[i]

    with pytest.raises(SPDQualificationError, match="Rayleigh"):
        probe_spd_action(indefinite, 16)
    with pytest.raises(SPDQualificationError, match="unqualified"):
        qualify_spd_action(indefinite)

    class ShiftInvert:
        spd_contract = SPDContract("shift-invert", positive_definite=False)

        def apply(self, out, inp):
            indefinite(out, inp)

    with pytest.raises(SPDQualificationError, match="indefinite"):
        qualify_spd_action(ShiftInvert())

    class InnerSolver:
        def solve(self, *args):
            return None

    with pytest.raises(SPDQualificationError, match="solver object"):
        qualify_spd_action(InnerSolver())
    with pytest.raises(SPDQualificationError):
        JacobiPreconditioner(diagonal)
    with pytest.raises(SPDQualificationError):
        JacobiPreconditioner(np.array([1.0, np.nan]))
    declared = DeclaredSPDAction(indefinite, name="caller assertion")
    assert qualify_spd_action(declared) is indefinite


def test_chebyshev_rejects_invalid_intervals_and_unqualified_inner_actions():
    operator = CSROperator(variable_diffusion(8))
    for lo, hi in [(0.0, 1.0), (-1.0, 1.0), (1.0, 1.0), (2.0, 1.0), (1e-3, np.inf)]:
        with pytest.raises(ValueError):
            ChebyshevPreconditioner(operator.action, 8, lo, hi, 5)
    with pytest.raises(ValueError):
        ChebyshevPreconditioner(operator.action, 8, 0.1, 1.0, 0)
    with pytest.raises(SPDQualificationError):
        ChebyshevPreconditioner(operator.action, 8, 0.1, 1.0, 5, inner=operator.action)
    with pytest.raises(SPDQualificationError):
        ChebyshevPreconditioner(
            operator.action, 8, 0.1, 1.0, 5, inner=_FixedStepCG(variable_diffusion(8), 2)
        )


def test_estimator_rejects_a_non_spd_operator():
    operator = CSROperator(-variable_diffusion(12))
    with pytest.raises(SPDQualificationError, match="not SPD"):
        estimate_lambda_max(operator.action, 12)
    with pytest.raises(ValueError):
        estimate_lambda_max(operator.action, 12, safety=0.9)


def test_set_preconditioner_enforces_declared_contracts_at_the_seam():
    """The solver seam itself rejects solver objects and declared non-SPD actions."""
    matrix = variable_diffusion(24)
    solver = LOBPCGSolver(24, nev=1, block_size=2)

    with pytest.raises(SPDQualificationError, match=r"solver object|nonlinear"):
        solver.set_preconditioner(_FixedStepCG(matrix, steps=4), spd=True)
    assert solver.preconditioner is None

    class ShiftInvert:
        spd_contract = SPDContract("shift-invert", positive_definite=False)

        def apply(self, out, inp):
            out.copy_from(inp)

    with pytest.raises(SPDQualificationError, match="indefinite"):
        solver.set_preconditioner(ShiftInvert(), spd=True)
    assert solver.preconditioner is None

    diagonal = np.asarray(matrix.diagonal())
    jacobi = JacobiPreconditioner(diagonal)
    solver.set_preconditioner(jacobi, spd=True)
    assert solver.preconditioner is not None
    ones = ti.field(ti.f64, shape=24)
    ones.fill(1.0)
    out = ti.field(ti.f64, shape=24)
    solver.preconditioner(out, ones)
    np.testing.assert_allclose(out.to_numpy(), 1.0 / diagonal, rtol=1e-15)

    scale = ti.field(ti.f64, shape=24)
    scale.fill(1.0)

    @ti.kernel
    def bare(out: ti.template(), inp: ti.template()):
        for i in range(24):
            out[i] = scale[i] * inp[i]

    solver.set_preconditioner(bare, spd=True)
    assert solver.preconditioner is bare


pytestmark = pytest.mark.unit


N = 40


DEGREE = 7


@ti.data_oriented
class Operator:
    """Dense SPD matrix with scalar and block callbacks of identical summation order."""

    def __init__(self, seed=8):
        rng = np.random.default_rng(seed)
        q, _ = np.linalg.qr(rng.normal(size=(N, N)))
        scaling = np.diag(np.geomspace(1.0, 5.0, N))
        self.dense = scaling @ ((q * np.geomspace(1.0, 50.0, N)) @ q.T) @ scaling
        self.dense = 0.5 * (self.dense + self.dense.T)
        self.matrix = ti.field(ti.f64, shape=(N, N))
        self.matrix.from_numpy(self.dense)
        self.scalar_calls = 0
        self.block_calls = 0

    def scalar(self, out, inp):
        self.scalar_calls += 1
        self._scalar(out, inp)

    def block(self, out, inp, columns):
        self.block_calls += 1
        self._block(out, inp, columns)

    @ti.kernel
    def _scalar(self, out: ti.template(), inp: ti.template()):
        for i in range(N):
            total = ti.cast(0.0, ti.f64)
            for k in range(N):
                total += self.matrix[i, k] * inp[k]
            out[i] = total

    @ti.kernel
    def _block(self, out: ti.template(), inp: ti.template(), columns: ti.template()):
        for i, j in ti.ndrange(N, columns):
            total = ti.cast(0.0, ti.f64)
            for k in range(N):
                total += self.matrix[i, k] * inp[k, j]
            out[i, j] = total


def _jacobi_lambda_max(dense):
    """lambda_max(D^-1 A) from the similar symmetric D^-1/2 A D^-1/2."""
    root = 1.0 / np.sqrt(np.diag(dense))
    return float(np.linalg.eigvalsh(root[:, None] * dense * root[None, :]).max())


def _scalar_reference(action, block_in, columns):
    """Apply the scalar form column by column."""
    column_in = ti.field(ti.f64, shape=N)
    column_out = ti.field(ti.f64, shape=N)
    data = block_in.to_numpy()
    result = np.zeros((N, columns))
    for j in range(columns):
        column_in.from_numpy(np.ascontiguousarray(data[:, j]))
        action.apply(column_out, column_in)
        result[:, j] = column_out.to_numpy()
    return result


def _block_input(width, seed=4):
    field = ti.field(ti.f64, shape=(N, width))
    field.from_numpy(np.random.default_rng(seed).normal(size=(N, width)))
    return field


def _same(callback, method):
    """Bound Taichi kernels do not compare equal; compare owner and kernel."""
    if hasattr(method, "_primal"):
        return callback._kernel_owner is method._kernel_owner and callback._primal is method._primal
    return callback == method


def _relative(block, reference):
    return np.abs(block - reference).max() / np.abs(reference).max()


@pytest.mark.parametrize("b", [1, 3, 8])
def test_jacobi_block_matches_scalar(b):
    operator = Operator()
    jacobi = JacobiPreconditioner(np.diag(operator.dense))
    width = 3 * b
    block_in, block_out = _block_input(width), ti.field(ti.f64, shape=(N, width))
    for columns in (b, width):
        jacobi.apply_block(block_out, block_in, columns)
        reference = _scalar_reference(jacobi, block_in, columns)
        assert _relative(block_out.to_numpy()[:, :columns], reference) <= 1e-14


@pytest.mark.parametrize("b", [1, 3, 8])
@pytest.mark.parametrize("inner_kind", ["identity", "jacobi", "callback"])
@pytest.mark.parametrize("block_operator", [True, False], ids=["block_A", "scalar_A"])
def test_chebyshev_block_matches_scalar_and_counts(b, inner_kind, block_operator):
    operator = Operator()
    width = 3 * b
    jacobi = JacobiPreconditioner(np.diag(operator.dense))
    inner = {
        "identity": None,
        "jacobi": jacobi,
        # A scalar-only declared inner action: adapted column by column.
        "callback": DeclaredSPDAction(jacobi.apply, name="jacobi[declared]"),
    }[inner_kind]
    lam_hi = 1.1 * _jacobi_lambda_max(operator.dense)
    if inner is None:
        lam_hi = 1.1 * float(np.linalg.eigvalsh(operator.dense).max())
    cheb = ChebyshevPreconditioner(
        operator.scalar,
        N,
        lam_hi / (10 * DEGREE**2),
        lam_hi,
        DEGREE,
        inner=inner,
        apply_A_block=operator.block if block_operator else None,
        block_columns=width,
    )
    assert cheb.operator_applications_per_apply == DEGREE - 1
    block_in, block_out = _block_input(width), ti.field(ti.f64, shape=(N, width))
    for columns in (b, width):
        operator.scalar_calls = operator.block_calls = 0
        cheb.apply_block(block_out, block_in, columns)
        # Per column: degree - 1 operator applications, as in the scalar form.
        if block_operator:
            assert (operator.block_calls, operator.scalar_calls) == (DEGREE - 1, 0)
        else:
            assert (operator.block_calls, operator.scalar_calls) == (0, (DEGREE - 1) * columns)
        block_result = block_out.to_numpy()[:, :columns]
        operator.scalar_calls = 0
        reference = _scalar_reference(cheb, block_in, columns)
        assert operator.scalar_calls == cheb.operator_applications_per_apply * columns
        assert _relative(block_result, reference) <= 1e-14


def test_spd_gate_admits_scalar_and_block_forms():
    operator = Operator()
    jacobi = JacobiPreconditioner(np.diag(operator.dense))
    assert _same(qualify_spd_action(jacobi), jacobi.apply)
    assert _same(qualify_spd_action(jacobi, block=True), jacobi.apply_block)
    cheb = ChebyshevPreconditioner(operator.scalar, N, 0.1, 10.0, 5, inner=jacobi)
    assert _same(qualify_spd_action(cheb), cheb.apply)
    with pytest.raises(SPDQualificationError, match="block_columns"):
        qualify_spd_action(cheb, block=True)
    blocked = ChebyshevPreconditioner(
        operator.scalar, N, 0.1, 10.0, 5, inner=jacobi, block_columns=6
    )
    assert _same(qualify_spd_action(blocked, block=True), blocked.apply_block)
    assert blocked.spd_contract == cheb.spd_contract
    # A declared caller kernel keeps registering its own apply under block=True.
    declared = DeclaredSPDAction(operator.block, name="caller block kernel")
    assert _same(qualify_spd_action(declared, block=True), declared.apply)
    with pytest.raises(ValueError):
        ChebyshevPreconditioner(operator.scalar, N, 0.1, 10.0, 5, block_columns=0)
    with pytest.raises(ValueError):
        ChebyshevPreconditioner(operator.scalar, N, 0.1, 10.0, 5, apply_A_block=3)


@pytest.mark.parametrize("kind", ["jacobi", "chebyshev"])
def test_solver_block_and_scalar_registration_agree(kind):
    b = 3
    results = {}
    for block in (False, True):
        operator = Operator()
        jacobi = JacobiPreconditioner(np.diag(operator.dense))
        action = jacobi
        if kind == "chebyshev":
            lam_hi = 1.1 * _jacobi_lambda_max(operator.dense)
            action = ChebyshevPreconditioner(
                operator.scalar,
                N,
                lam_hi / (10 * DEGREE**2),
                lam_hi,
                DEGREE,
                inner=jacobi,
                apply_A_block=operator.block,
                block_columns=3 * b,
            )
        solver = LOBPCGSolver(N, nev=2, block_size=b, maxiter=200, rtol=1e-9)
        solver.set_operator(operator.block, block=True)
        attach_spd_preconditioner(solver, action, block=block)
        assert solver.block_callbacks["preconditioner"] is block
        expected = action.apply_block if block else action.apply
        assert _same(solver.preconditioner, expected)
        start = ti.field(ti.f64, shape=(N, b))
        start.from_numpy(np.random.default_rng(12).normal(size=(N, b)))
        solver.solve_device(start)
        results[block] = solver.read_diagnostics()
    scalar, blocked = results[False], results[True]
    assert scalar["status"] == blocked["status"] == EigenStatus.CONVERGED
    assert scalar["iterations"] == blocked["iterations"]
    assert scalar["preconditioner_count"] == blocked["preconditioner_count"]
    exact = np.linalg.eigvalsh(Operator().dense)[:2]
    np.testing.assert_allclose(blocked["values"][:2], exact, rtol=1e-9)
    np.testing.assert_allclose(blocked["values"], scalar["values"], rtol=1e-12)
