"""``EngineDirectBackend`` and the backend selection of ``SparseDirectSolver``.

On any machine: the selection rules (``"auto"`` keeps the Taichi LU on a CPU, takes the
engine on CUDA only where ``_nw_engine.select_path`` qualifies it, refuses otherwise and
names the missing capability; ``"engine"`` forces it), and the phase ladder of the backend
driven through a fake ``ti.nw.sparse.DirectSolver`` (SciPy LU): analyse once, refactorise
with new values, analyse plus factorise again after status 19, every failure a False
``factorize``, release and a new analysis.

Device values (``set_device_source``), through the same fake: the engine reads the source's
own values array at every phase, one analysis per pattern revision, a nonfinite refresh is a
failed factorisation, the refusals by name, and a Newton solve that matches the CSR provider
route bit for bit.

A singular matrix that the engine factorises with status 0 (cuDSS does this for a zero
row) is caught by the solver's residual check on the solve: ``info`` 5, and Newton fails.

On CUDA with NW_Engine's ``sparse.direct_solver`` (skipped elsewhere): the real cuDSS
backend against SciPy on a small unsymmetric and a symmetric indefinite matrix (host values
and a device source), and the zero row.

The selection tests pin the arch they mean through ``sd._current_arch``, so they hold under
``TI_ARCH=cuda`` too.
"""

from typing import ClassVar

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import taichi as ti

import tisolvers.linear.sparse_direct as sd
from tisolvers import _nw_engine
from tisolvers.linear import (
    DIRECT_NO_SOLUTION,
    DIRECT_UNCERTIFIED,
    EngineDirectBackend,
    LayoutSpec,
    NpCSR,
    SparseDirectSolver,
    SparseDirectUnsupported,
    TaichiLUBackend,
)
from tisolvers.nonlinear import NewtonKrylov, NonlinLayout

RTOL64 = 1e-10


def _scalar1d(n):
    return LayoutSpec(ndim=1, dims=(n,), kind="scalar")


def _matrix(kind, n=24, seed=0):
    """A banded unsymmetric or symmetric indefinite matrix with a fixed pattern."""
    rng = np.random.default_rng(seed)
    pat = np.zeros((n, n), dtype=bool)
    for k in (-3, -1, 0, 1, 3):
        pat |= np.eye(n, k=k, dtype=bool)
    M = np.where(pat, rng.standard_normal((n, n)), 0.0)
    if kind == "symmetric_indefinite":
        M = 0.5 * (M + M.T) + np.diag(np.where(np.arange(n) % 2 == 0, 2.0, -2.0))
        eig = np.linalg.eigvalsh(M)
        assert (eig < 0).sum() >= 3 and (eig > 0).sum() >= 3
    else:
        M = M + 4.0 * np.eye(n)
        assert not np.allclose(M, M.T)
    return M, pat


def _csr(M, pat):
    rows, cols = np.nonzero(pat)
    return NpCSR((M[rows, cols], (rows, cols)), shape=M.shape)


def _vec(n):
    return ti.field(ti.f64, shape=n)


def _solve_with(solver, M, rhs):
    n = M.shape[0]
    b, x = _vec(n), _vec(n)
    b.from_numpy(rhs)
    info, _, _ = solver.solve(b, x)
    return info, x.to_numpy()


def _host_operator(M):
    """``y = M x`` on fields, on the host (the residual check's operator)."""

    def apply(y, x):
        y.from_numpy(M @ x.to_numpy())

    return apply


def _pin_cpu_arch(monkeypatch):
    """Make the selection see a CPU arch whatever program ``TI_ARCH`` started."""
    cpu = next(iter(sd._cpu_archs()))
    monkeypatch.setattr(sd, "_current_arch", lambda: cpu)


def _rel(x, ref):
    return np.linalg.norm(x - ref) / np.linalg.norm(ref)


# ----------------------------------------------------------------------------- fake engine
class _FakeEngine:
    """Stands for ``taichi.nw`` in ``_nw_engine``: provides ``sparse.direct_solver``.

    Capability version 32: ndarray operands only, so the solver copies b and x; the field
    operand tests raise it to 49.
    """

    CAPABILITIES_VERSION = 32

    def __init__(self, archs=("x64", "arm64", "cuda"), dtypes=("f64",)):
        self.archs, self.dtypes = archs, dtypes

    def supports(self, operation, *, dtype=None, arch=None, **_):
        return (
            operation == sd.ENGINE_DIRECT_OPERATION and dtype in self.dtypes and arch in self.archs
        )


@pytest.fixture
def fake_engine(monkeypatch):
    """Install a fake engine description; returns it so a test can narrow it."""
    engine = _FakeEngine()
    monkeypatch.setattr(_nw_engine, "engine", lambda: engine)
    monkeypatch.setattr(_nw_engine, "supports", lambda op, **q: engine.supports(op, **q))
    previous = _nw_engine.set_path_override(None)
    yield engine
    _nw_engine.set_path_override(previous)


class _FakeDirectSolver:
    """The ``ti.nw.sparse.DirectSolver`` protocol over SciPy's LU, with scripted statuses.

    ``script`` maps a phase name to a list of statuses returned by its next calls instead of
    running it (``"raise"`` raises the engine's ``TaichiRuntimeError``). Every instance is
    recorded in ``instances`` with the list of phases it ran.
    """

    instances: ClassVar[list] = []
    script: ClassVar[dict] = {}
    #: Factorise an exactly singular matrix with status 0 and solve by least squares, as
    #: cuDSS does for a zero row, instead of returning 19.
    accept_singular: ClassVar[bool] = False

    def __init__(self, indptr, indices, *, n, matrix_type="general"):
        self.ptr, self.cols, self.n = indptr.to_numpy(), indices.to_numpy(), n
        self.matrix_type = matrix_type
        self.state = "new"
        self.calls = []
        self.read = []  # the values array of every analyse / factorise / refactorise
        self.operands = []  # (b, x) of every solve
        self.status = 0  # of the last phase, as the engine's diagnostics report it
        self.lu = None
        self.closed = False
        type(self).instances.append(self)

    def _scripted(self, phase):
        queue = type(self).script.get(phase)
        if queue:
            status = queue.pop(0)
            if status == "raise":
                self.state = "broken"
                raise sd.TaichiRuntimeError(f"cudssExecute {phase} returned status 3")
            return status
        return None

    def _matrix(self, values):
        return sp.csr_matrix((values.to_numpy(), self.cols, self.ptr), shape=(self.n, self.n))

    def _has_zero_row(self, values):
        data = values.to_numpy()
        for r in range(self.n):
            row = data[self.ptr[r] : self.ptr[r + 1]]
            if row.size and np.all(row == 0.0):
                return True
        return False

    def analyse(self, values):
        assert self.state in ("new", "analysed", "factorised", "failed"), self.state
        self.calls.append("analyse")
        self.read.append(values)
        self.lu = None
        if type(self).zero_row_19 and self._has_zero_row(values):
            self.state = "new"
            self.status = 19
            return 19
        dense = self._matrix(values).toarray()
        self.analysed_singular = bool(
            np.all(np.isfinite(dense)) and np.linalg.matrix_rank(dense) < self.n
        )
        status = self._scripted("analyse")
        if status is None:
            status = 0 if np.all(np.isfinite(values.to_numpy())) else 2
        self.state = "analysed" if status == 0 else "new"
        self.status = status
        return status

    def _factor(self, phase, values):
        self.calls.append(phase)
        self.read.append(values)
        if type(self).zero_row_19 and self._has_zero_row(values):
            self.lu = None
            self.state = "failed"
            return 19
        status = self._scripted(phase)
        if status is None:
            data = values.to_numpy()
            if not np.all(np.isfinite(data)):
                status = 2
            else:
                try:
                    self.lu = spla.splu(self._matrix(values).tocsc())
                    status = 0
                except RuntimeError:  # exactly singular
                    self.lu = self._matrix(values).toarray() if self.accept_singular else None
                    status = 0 if self.accept_singular else 19
        if (
            status == 0
            and phase == "refactorise"
            and self.analysed_singular
            and type(self).stale_singular_analysis
        ):
            self.lu = "stale"
        self.state = "factorised" if status == 0 else "failed"
        return status

    def factorise(self, values):
        assert self.state in ("analysed", "factorised", "failed"), self.state
        self.status = self._factor("factorise", values)
        return self.status

    def refactorise(self, values):
        assert self.state == "factorised", self.state
        self.status = self._factor("refactorise", values)
        return self.status

    #: The fixed engine: analyse, factorise and refactorise return 19 for a non-empty row of
    #: explicit zeros without running the factorisation (analyse leaves the state "new").
    zero_row_19: ClassVar[bool] = False
    #: Refactorising on an analysis made from an exactly singular matrix reports status 0 but
    #: gives a factor whose solve is NaN (the stale pivot matching), as cuDSS was seen to do.
    stale_singular_analysis: ClassVar[bool] = False
    #: Raise this exception from ``solve`` for a field operand (an engine that cannot read it).
    refuse_fields: ClassVar[type | None] = None
    #: Status ``solve`` returns instead of solving.
    solve_status: ClassVar[int | None] = None

    def solve(self, b, x):
        assert self.state == "factorised", self.state
        assert b is not x
        is_field = not isinstance(b, ti.Ndarray) or not isinstance(x, ti.Ndarray)
        if is_field and type(self).refuse_fields is not None:
            raise type(self).refuse_fields("DirectSolver: b must be a scalar Taichi ndarray")
        self.calls.append("solve")
        self.operands.append((b, x))
        if type(self).solve_status is not None:
            x.from_numpy(np.full(x.to_numpy().shape, np.nan))
            return type(self).solve_status
        rhs = b.to_numpy().reshape(-1)  # a Vector.field(3) as its flat storage 3 * node + c
        if isinstance(self.lu, str):
            sol = np.full(rhs.shape, np.nan)
        elif isinstance(self.lu, np.ndarray):
            sol = np.linalg.lstsq(self.lu, rhs, rcond=None)[0]
        else:
            sol = self.lu.solve(rhs)
        x.from_numpy(sol.reshape(x.to_numpy().shape))
        return 0

    def diagnostics(self):
        return {"state": self.state, "status": self.status, "eta": 0.0, "wall_times": {}}

    def close(self):
        self.closed = True
        self.state = "closed"


@pytest.fixture
def fake_solver(monkeypatch, fake_engine):
    _FakeDirectSolver.instances = []
    _FakeDirectSolver.script = {}
    monkeypatch.setattr(_FakeDirectSolver, "accept_singular", False)
    monkeypatch.setattr(_FakeDirectSolver, "refuse_fields", None)
    monkeypatch.setattr(_FakeDirectSolver, "stale_singular_analysis", False)
    monkeypatch.setattr(_FakeDirectSolver, "zero_row_19", False)
    monkeypatch.setattr(_FakeDirectSolver, "solve_status", None)
    monkeypatch.setattr(sd, "_engine_direct_solver_class", lambda: _FakeDirectSolver)
    return _FakeDirectSolver


# ----------------------------------------------------------------------------- selection
def test_auto_keeps_the_taichi_lu_on_cpu_even_with_the_engine(monkeypatch, fake_engine):
    _pin_cpu_arch(monkeypatch)
    solver = SparseDirectSolver(_scalar1d(4))
    assert isinstance(solver.backend, TaichiLUBackend)
    assert sd.auto_backend_class(ti.f64) is TaichiLUBackend
    _nw_engine.set_path_override(_nw_engine.NATIVE)  # never consulted on a CPU
    assert isinstance(SparseDirectSolver(_scalar1d(4)).backend, TaichiLUBackend)


def test_auto_takes_the_engine_on_cuda_where_qualified(monkeypatch, fake_engine):
    monkeypatch.setattr(sd, "_current_arch", lambda: ti.cuda)
    solver = SparseDirectSolver(_scalar1d(4))
    assert isinstance(solver.backend, EngineDirectBackend)
    assert solver.backend.matrix_type == "general" and solver.backend.name == "engine"


def test_auto_refuses_on_cuda_without_the_capability(monkeypatch, fake_engine):
    monkeypatch.setattr(sd, "_current_arch", lambda: ti.cuda)
    fake_engine.archs = ("x64", "arm64")
    with pytest.raises(SparseDirectUnsupported, match=r"sparse\.direct_solver") as err:
        SparseDirectSolver(_scalar1d(4))
    assert "capability version 32" in str(err.value)
    assert "does not provide it" in str(err.value)
    assert "CPU only" in str(err.value)


def test_auto_names_the_forced_reference_path_on_cuda(monkeypatch, fake_engine):
    """The override is named only where it is the reason, not on an engine without the solver."""
    monkeypatch.setattr(sd, "_current_arch", lambda: ti.cuda)
    _nw_engine.set_path_override(_nw_engine.REFERENCE)
    with pytest.raises(SparseDirectUnsupported, match="reference path was forced") as err:
        sd.auto_backend_class(ti.f64)
    assert "set_path_override(None)" in str(err.value)
    assert "not qualified" not in str(err.value)
    assert isinstance(
        SparseDirectSolver(_scalar1d(4), backend="engine").backend, EngineDirectBackend
    )
    fake_engine.archs = ("x64", "arm64")
    with pytest.raises(SparseDirectUnsupported, match="does not provide it") as err:
        sd.auto_backend_class(ti.f64)
    assert "forced" not in str(err.value)


def test_auto_refuses_on_cuda_without_an_engine(monkeypatch):
    monkeypatch.setattr(sd, "_current_arch", lambda: ti.cuda)
    monkeypatch.setattr(_nw_engine, "engine", lambda: None)
    monkeypatch.setattr(_nw_engine, "supports", lambda *a, **k: False)
    with pytest.raises(SparseDirectUnsupported, match="not NW_Engine"):
        SparseDirectSolver(_scalar1d(4))


def test_auto_refuses_an_unqualified_triple(monkeypatch, fake_engine):
    # An engine that also offered f32 would still not be taken: only cuda f64 is qualified.
    monkeypatch.setattr(sd, "_current_arch", lambda: ti.cuda)
    fake_engine.dtypes = ("f32", "f64")
    with pytest.raises(SparseDirectUnsupported, match="not qualified"):
        SparseDirectSolver(_scalar1d(4), ti.f32)
    assert {(sd.ENGINE_DIRECT_OPERATION, "f64", "cuda")} == sd.ENGINE_DIRECT_QUALIFIED


def test_f32_is_refused_by_the_engine_backend(monkeypatch, fake_engine):
    monkeypatch.setattr(sd, "_current_arch", lambda: ti.cuda)
    with pytest.raises(SparseDirectUnsupported, match="f32"):
        SparseDirectSolver(_scalar1d(4), ti.f32)
    with pytest.raises(SparseDirectUnsupported, match="f32"):
        SparseDirectSolver(_scalar1d(4), ti.f32, backend="engine")


def test_engine_by_name_wherever_the_engine_provides_it(monkeypatch, fake_engine):
    _pin_cpu_arch(monkeypatch)
    solver = SparseDirectSolver(_scalar1d(4), backend="engine")
    assert isinstance(solver.backend, EngineDirectBackend)
    fake_engine.archs = ("cuda",)
    with pytest.raises(SparseDirectUnsupported, match="does not provide it"):
        SparseDirectSolver(_scalar1d(4), backend="engine")


def test_backend_names(fake_engine):
    with pytest.raises(ValueError, match="'auto', 'taichi_lu', 'engine'"):
        SparseDirectSolver(_scalar1d(4), backend="cudss")
    with pytest.raises(ValueError, match="matrix_type"):
        EngineDirectBackend(matrix_type="spd")


# ----------------------------------------------------------------------------- the ladder
def _engine_solver(M, pat, state=None, **kw):
    state = state if state is not None else {"M": M}
    solver = SparseDirectSolver(
        _scalar1d(M.shape[0]),
        csr_provider=lambda: _csr(state["M"], pat),
        backend=kw.pop("backend", "engine"),
        residual_check="matrix",
        **kw,
    )
    return solver, state


@pytest.mark.parametrize("kind", ["unsymmetric", "symmetric_indefinite"])
def test_fake_engine_matches_scipy_and_refactorises(fake_solver, kind):
    M, pat = _matrix(kind)
    n = M.shape[0]
    solver, state = _engine_solver(M, pat)
    rhs = np.random.default_rng(1).standard_normal(n)
    for k in range(4):
        state["M"] = _matrix(kind, seed=10 + k)[0]
        assert solver.factorize()
        info, x = _solve_with(solver, state["M"], rhs)
        assert info == 0
        assert _rel(x, spla.spsolve(sp.csr_matrix(state["M"]), rhs)) < RTOL64
    (engine,) = fake_solver.instances
    assert engine.calls == [
        "analyse",
        "factorise",
        "solve",
        *["refactorise", "solve"] * 3,
    ]
    assert engine.matrix_type == "general"
    diag = solver.last_solve_diagnostics["backend_diagnostics"]
    assert diag["n_analyses"] == 1 and diag["n_reanalyses"] == 0
    assert solver.backend_diagnostics["state"] == "factorised"


def test_two_right_hand_sides_share_one_factorisation(fake_solver):
    M, pat = _matrix("unsymmetric")
    solver, _ = _engine_solver(M, pat)
    rng = np.random.default_rng(2)
    for _ in range(2):
        rhs = rng.standard_normal(M.shape[0])
        info, x = _solve_with(solver, M, rhs)
        assert info == 0 and _rel(x, np.linalg.solve(M, rhs)) < RTOL64
    (engine,) = fake_solver.instances
    assert engine.calls == ["analyse", "factorise", "solve", "solve"]
    assert solver.n_factorizations == 1 and solver.n_solves == 2


@pytest.mark.parametrize("phase", ["refactorise", "factorise"])
def test_status_19_reanalyses_on_the_new_values(fake_solver, phase):
    M, pat = _matrix("symmetric_indefinite")
    solver, state = _engine_solver(M, pat)
    assert solver.factorize()
    if phase == "factorise":  # a failed refactorisation puts the next one on factorise
        fake_solver.script = {"refactorise": [2]}
        state["M"] = 2.0 * M
        solver.invalidate()
        assert solver.factorize() is False
    fake_solver.script = {phase: [19]}
    state["M"] = 3.0 * M
    solver.invalidate()
    assert solver.factorize()
    (engine,) = fake_solver.instances
    assert engine.calls[-3:] == [phase, "analyse", "factorise"]
    assert solver.backend.n_reanalyses == 1
    rhs = np.ones(M.shape[0])
    info, x = _solve_with(solver, state["M"], rhs)
    assert info == 0 and _rel(x, np.linalg.solve(state["M"], rhs)) < RTOL64


def test_status_19_twice_is_singular_and_a_failed_factorize(fake_solver):
    M, pat = _matrix("unsymmetric")
    solver, state = _engine_solver(M, pat)
    assert solver.factorize()
    fake_solver.script = {"refactorise": [19], "factorise": [19]}
    state["M"] = 2.0 * M
    solver.invalidate()
    assert solver.factorize() is False
    (engine,) = fake_solver.instances
    assert engine.calls[-3:] == ["refactorise", "analyse", "factorise"]
    b, x = _vec(M.shape[0]), _vec(M.shape[0])
    b.fill(1.0)
    x.fill(42.0)
    assert solver.solve(b, x)[0] == DIRECT_NO_SOLUTION
    assert np.all(x.to_numpy() == 42.0)
    # The next tangent factorises again (factorise, not refactorise, after a failure).
    state["M"] = M
    solver.invalidate()
    assert solver.factorize()
    assert engine.calls[-1] == "factorise"


def test_first_factorisation_singular_is_not_reanalysed(fake_solver):
    # A 19 straight after an analysis of the same values is final.
    M, pat = _matrix("unsymmetric")
    M[3, :] = 0.0
    solver, _ = _engine_solver(M, pat)
    assert solver.factorize() is False
    (engine,) = fake_solver.instances
    assert engine.calls == ["analyse", "factorise"]
    assert solver.backend.n_reanalyses == 0


def test_nonfinite_values_give_false_from_the_backend(fake_solver):
    M, pat = _matrix("unsymmetric")
    rows, cols = np.nonzero(pat)
    backend = EngineDirectBackend()
    backend.analyze(M.shape[0], rows, cols, M[rows, cols])
    data = M[rows, cols].copy()
    assert backend.factorize(data)
    data[5] = np.nan
    assert backend.factorize(data) is False
    assert backend.diagnostics()["state"] == "failed"
    with pytest.raises(RuntimeError, match="without a successful factorisation"):
        backend.solve()
    # The analysis is kept: the next good values factorise without a new analysis.
    assert backend.factorize(M[rows, cols])
    assert backend.n_analyses == 1


def test_nonfinite_first_values_leave_the_backend_unanalysed(fake_solver):
    M, pat = _matrix("unsymmetric")
    rows, cols = np.nonzero(pat)
    backend = EngineDirectBackend()
    data = M[rows, cols].copy()
    data[0] = np.inf
    backend.analyze(M.shape[0], rows, cols, data)
    assert backend.factorize(data) is False
    assert backend.factorize(M[rows, cols])
    assert fake_solver.instances[0].calls == ["analyse", "analyse", "factorise"]


@pytest.mark.parametrize("phase", ["refactorise", "factorise", "analyse"])
def test_engine_error_is_a_failed_factorize_and_the_solver_is_rebuilt(fake_solver, phase):
    M, pat = _matrix("unsymmetric")
    solver, _ = _engine_solver(M, pat)
    if phase != "analyse":
        assert solver.factorize()
        if phase == "factorise":
            fake_solver.script = {"refactorise": [2]}
            solver.invalidate()
            assert solver.factorize() is False
    fake_solver.script = {phase: ["raise"]}
    solver.invalidate()
    assert solver.factorize() is False
    assert fake_solver.instances[0].closed
    assert "TaichiRuntimeError" in solver.backend_diagnostics["error"]
    assert solver.backend.n_engine_errors == 1
    solver.invalidate()
    assert solver.factorize()
    assert len(fake_solver.instances) == 2
    assert fake_solver.instances[1].calls == ["analyse", "factorise"]
    rhs = np.ones(M.shape[0])
    info, x = _solve_with(solver, M, rhs)
    assert info == 0 and _rel(x, np.linalg.solve(M, rhs)) < RTOL64


def test_failed_engine_solve_is_no_solution(fake_solver, monkeypatch):
    M, pat = _matrix("unsymmetric")
    solver, _ = _engine_solver(M, pat)
    assert solver.factorize()
    monkeypatch.setattr(_FakeDirectSolver, "solve", lambda self, b, x: 2)
    b, x = _vec(M.shape[0]), _vec(M.shape[0])
    b.fill(1.0)
    x.fill(7.0)
    info, iters, _ = solver.solve(b, x)
    assert (info, iters) == (DIRECT_NO_SOLUTION, 1)
    assert np.all(x.to_numpy() == 7.0)


def test_release_closes_and_a_new_analysis_starts_over(fake_solver):
    M, pat = _matrix("symmetric_indefinite")
    solver, _ = _engine_solver(M, pat)
    assert solver.factorize()
    solver.release()
    assert fake_solver.instances[0].closed
    assert solver.factorize()
    assert len(fake_solver.instances) == 2
    assert fake_solver.instances[1].calls == ["analyse", "factorise"]
    assert solver.n_analyses == 2


def test_taichi_lu_reports_no_backend_diagnostics():
    if ti.lang.impl.current_cfg().arch not in sd._cpu_archs():
        pytest.skip("the Taichi LU backend runs on a CPU program only")
    M, pat = _matrix("unsymmetric")
    solver, _ = _engine_solver(M, pat, backend="taichi_lu")
    info, _ = _solve_with(solver, M, np.ones(M.shape[0]))
    assert info == 0
    assert "backend_diagnostics" not in solver.last_solve_diagnostics
    assert solver.backend_diagnostics == {}


# ----------------------------------------------------------------------------- zero row
def test_singular_matrix_factorised_with_status_0_fails_the_checked_solve(fake_solver):
    fake_solver.accept_singular = True
    M, pat = _matrix("unsymmetric")
    M[5, :] = 0.0
    solver = SparseDirectSolver(
        _scalar1d(M.shape[0]), csr_provider=lambda: _csr(M, pat), backend="engine"
    )
    solver.set_operator(_host_operator(M))
    assert solver.factorize()  # the engine reports success
    info, _ = _solve_with(solver, M, np.ones(M.shape[0]))
    assert info == DIRECT_UNCERTIFIED and not solver.last_solve_certified
    # Row 5 of b - M x is b_5 whatever x is.
    assert solver.last_solve_diagnostics["residual"] >= 1.0


def test_singular_tangent_factorised_with_status_0_fails_newton(fake_solver):
    """F_i = d_i x_i - 1 with d_0 = 0: the tangent and the operator have a zero row."""
    fake_solver.accept_singular = True
    n = 6
    d = np.concatenate([[0.0], 1.0 + 0.1 * np.arange(1, n)])
    tangent = NpCSR((d, (np.arange(n), np.arange(n))), shape=(n, n))
    lin = SparseDirectSolver(_scalar1d(n), csr_provider=lambda: tangent, backend="engine")
    layout = NonlinLayout.scalar(ndim=1, dims=(n,))
    newton = NewtonKrylov(layout, dtype=ti.f64, linear_solver=lin, method="direct")
    x = newton.build_field("x")
    F = newton.build_field("F")
    newton.place_fields(x, F)
    newton.finalize()
    d_field = ti.field(ti.f64, shape=n)
    d_field.from_numpy(d)

    @ti.kernel
    def residual():
        for i in x:
            F[i] = d_field[i] * x[i] - ti.f64(1.0)

    @ti.kernel
    def jvp(out: ti.template(), v: ti.template()):
        for i in x:
            out[i] = d_field[i] * v[i]

    newton.set_residual(residual)
    newton.set_jacobian_vector_product(jvp)
    newton.set_tangent_assembler(lambda: None)
    x.fill(0.0)
    res = newton.solve(x, F, max_iters=5, tol=1e-12, collect_history=True)
    assert lin.n_failed_factorizations == 0  # every factorisation reported success
    assert res["status"] == "failed"
    assert f"direct inner solve failed (info={DIRECT_UNCERTIFIED}" in res["reason"]
    # The residual check is at Newton's forcing term: the first direction (row 0 of the
    # residual is 1 against eta ||F|| with ||F|| = sqrt(6)) is accepted and solves rows 1 to
    # 5; once row 0 is all of ||F|| the next one is rejected and the solve fails.
    assert [h["direct_failure"] for h in res["history"]] == [0, DIRECT_UNCERTIFIED]
    np.testing.assert_allclose(x.to_numpy(), np.concatenate([[0.0], 1.0 / d[1:]]), rtol=1e-14)


# ----------------------------------------------------------------------------- real cuDSS
_HAS_ENGINE_CUDA = _nw_engine.supports(sd.ENGINE_DIRECT_OPERATION, dtype="f64", arch="cuda")
requires_engine_cuda = pytest.mark.skipif(
    not _HAS_ENGINE_CUDA,
    reason="needs NW_Engine with sparse.direct_solver on CUDA (capability version 32)",
)


def _init_cuda(taichi_suite_init):
    taichi_suite_init(arch=ti.cuda)
    if ti.lang.impl.current_cfg().arch != ti.cuda:
        pytest.skip("no CUDA device")


@requires_engine_cuda
@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["unsymmetric", "symmetric_indefinite"])
def test_cudss_matches_scipy_along_refactorisations(taichi_suite_init, kind):
    M0, pat = _matrix(kind, n=60)
    matrices = [_matrix(kind, n=60, seed=s)[0] for s in (0, 1, 2)]
    # Zero diagonal (needs pivoting) after an analysis of a matrix with a full diagonal.
    saddle = matrices[2].copy()
    saddle[np.arange(0, 60, 7), np.arange(0, 60, 7)] = 0.0
    matrices.append(saddle)
    rhs = np.random.default_rng(3).standard_normal(60)

    _init_cuda(taichi_suite_init)
    solver, state = _engine_solver(M0, pat, backend="auto")
    assert isinstance(solver.backend, EngineDirectBackend)
    for M in matrices:
        state["M"] = M
        solver.invalidate()
        assert solver.factorize(), solver.backend_diagnostics
        info, x = _solve_with(solver, M, rhs)
        x_ref = spla.spsolve(sp.csr_matrix(M).tocsc(), rhs)
        print(kind, solver.backend_diagnostics)
        assert info == 0, solver.last_solve_diagnostics
        assert _rel(x, x_ref) < RTOL64
    assert solver.backend.n_analyses == 1 + solver.backend.n_reanalyses


@requires_engine_cuda
@pytest.mark.gpu
def test_cudss_two_solves_on_one_factorisation(taichi_suite_init):
    _init_cuda(taichi_suite_init)
    M, pat = _matrix("unsymmetric", n=40)
    solver, _ = _engine_solver(M, pat, backend="auto")
    rng = np.random.default_rng(4)
    for _ in range(2):
        rhs = rng.standard_normal(40)
        info, x = _solve_with(solver, M, rhs)
        assert info == 0 and _rel(x, np.linalg.solve(M, rhs)) < RTOL64
    assert solver.n_factorizations == 1 and solver.n_solves == 2


@requires_engine_cuda
@pytest.mark.gpu
def test_cudss_nonfinite_values_are_a_false_factorize(taichi_suite_init):
    _init_cuda(taichi_suite_init)
    M, pat = _matrix("unsymmetric", n=40)
    rows, cols = np.nonzero(pat)
    backend = EngineDirectBackend()
    backend.analyze(40, rows, cols, M[rows, cols])
    assert backend.factorize(M[rows, cols])
    bad = M[rows, cols].copy()
    bad[3] = np.nan
    assert backend.factorize(bad) is False
    assert backend.factorize(M[rows, cols])
    # Release, then a new analysis on another pattern.
    backend.release()
    M2, pat2 = _matrix("symmetric_indefinite", n=30)
    rows2, cols2 = np.nonzero(pat2)
    backend.analyze(30, rows2, cols2, M2[rows2, cols2])
    assert backend.factorize(M2[rows2, cols2])
    backend.rhs.from_numpy(np.ones(30))
    x = backend.solve().to_numpy()
    assert _rel(x, np.linalg.solve(M2, np.ones(30))) < RTOL64
    backend.release()


@requires_engine_cuda
@pytest.mark.gpu
def test_cudss_zero_row_is_a_failed_solve(taichi_suite_init):
    """A matrix with a zero row (explicit zeros), on cuDSS. Engines up to the capability-49
    wheel factorise it with status 0 and the operator check rejects the solve (row 5 of
    b - A x is b_5 whatever x is); later engines return 19 from analyse or the first numeric
    phase, so the factorisation fails and nothing is solved. Either way no solve is
    certified, and Newton and arc length fail on such a tangent."""
    _init_cuda(taichi_suite_init)
    M, pat = _matrix("unsymmetric", n=40)
    M[5, :] = 0.0
    solver = SparseDirectSolver(_scalar1d(40), csr_provider=lambda: _csr(M, pat), backend="auto")
    solver.set_operator(_host_operator(M))
    factorised = solver.factorize()
    print("zero row: factorize", factorised, solver.backend_diagnostics)
    b, x = _vec(40), _vec(40)
    b.from_numpy(np.ones(40))
    info, iters, _ = solver.solve(b, x)
    print("zero row: info", info, solver.last_solve_diagnostics, solver.backend_diagnostics)
    _assert_zero_row_contract(solver, factorised, info, iters)
    _assert_zero_row_fails_newton_and_arc_length("auto")


# ----------------------------------------------------------------------------- device values
class _ValuesSource:
    """A device values source over a host matrix: ``refresh()`` writes the CSR values of
    ``state["M"]`` on ``state["pat"]`` into one persistent ``ti.ndarray``. ``nonfinite``
    makes the next refresh raise ``NonfiniteOperator``, as the device tangent assembly does.
    """

    def __init__(self, state):
        self.state = state
        self.pattern_revision = 0
        self.n_refreshes = 0
        self.nonfinite = False
        self._set_pattern()

    def _set_pattern(self):
        csr = sp.csr_matrix(np.where(self.state["pat"], 1.0, 0.0))
        csr.sort_indices()
        self.shape = csr.shape
        self.indptr = csr.indptr.astype(np.int32)
        self.indices = csr.indices.astype(np.int32)
        self.values = ti.ndarray(ti.f64, shape=(self.indices.shape[0],))

    def new_pattern(self, pat):
        self.state["pat"] = pat
        self.pattern_revision += 1
        self._set_pattern()

    def host_values(self):
        rows = np.repeat(np.arange(self.shape[0]), np.diff(self.indptr))
        return self.state["M"][rows, self.indices]

    def refresh(self):
        from tisolvers.linear import NonfiniteOperator

        if self.nonfinite:
            raise NonfiniteOperator("test source: a nonfinite tangent entry")
        self.values.from_numpy(self.host_values())
        self.n_refreshes += 1


def _device_solver(M, pat, residual_check="matrix", backend="engine"):
    state = {"M": M, "pat": pat}
    source = _ValuesSource(state)
    solver = SparseDirectSolver(
        _scalar1d(M.shape[0]), backend=backend, residual_check=residual_check
    )
    solver.set_device_source(source)
    return solver, source, state


@pytest.mark.parametrize("kind", ["unsymmetric", "symmetric_indefinite"])
def test_device_source_is_factorised_in_place_along_refreshes(fake_solver, kind):
    """Every factorize refreshes the source once and the engine reads the source's own
    values array (no upload into a backend copy); one analysis, then refactorisations."""
    M, pat = _matrix(kind)
    solver, source, state = _device_solver(M, pat)
    rhs = np.random.default_rng(5).standard_normal(M.shape[0])
    for k in range(4):
        state["M"] = _matrix(kind, seed=20 + k)[0]
        assert solver.factorize()
        assert source.n_refreshes == k + 1
        info, x = _solve_with(solver, state["M"], rhs)
        assert info == 0 and solver.last_solve_certified
        assert _rel(x, np.linalg.solve(state["M"], rhs)) < RTOL64
    (engine,) = fake_solver.instances
    assert engine.calls == ["analyse", "factorise", "solve", *["refactorise", "solve"] * 3]
    assert all(v is source.values for v in engine.read)
    assert solver.backend._values is source.values
    assert solver.n_analyses == 1 and solver.n_factorizations == 4


def test_device_source_operator_check_makes_no_host_snapshot(fake_solver):
    """In the default operator mode the factorised values are never copied to the host; the
    matrix mode copies them once per refresh, at its first solve."""
    M, pat = _matrix("unsymmetric")
    solver, source, _state = _device_solver(M, pat, residual_check="operator")
    solver.set_operator(_host_operator(M))
    rhs = np.random.default_rng(6).standard_normal(M.shape[0])
    info, x = _solve_with(solver, M, rhs)
    assert info == 0 and _rel(x, np.linalg.solve(M, rhs)) < RTOL64
    assert solver._csr is None

    solver.residual_check = "matrix"
    info, _ = _solve_with(solver, M, rhs)
    assert info == 0 and solver._csr is not None
    np.testing.assert_array_equal(solver._csr.data, source.host_values())


def test_device_source_new_pattern_revision_is_analysed_again(fake_solver):
    M, pat = _matrix("unsymmetric")
    solver, source, state = _device_solver(M, pat)
    assert solver.factorize()
    # Unchanged revision: refactorise on the same engine solver.
    assert solver.factorize()
    assert len(fake_solver.instances) == 1
    # A wider band under a new revision: a new analysis on the new arrays.
    M2, pat2 = _matrix("unsymmetric", seed=3)
    pat2 = pat2 | np.eye(M2.shape[0], k=5, dtype=bool)
    M2 = np.where(pat2, M2 + 0.1 * np.eye(M2.shape[0], k=5), 0.0)
    state["M"] = M2
    source.new_pattern(pat2)
    assert solver.factorize()
    assert len(fake_solver.instances) == 2 and fake_solver.instances[0].closed
    assert fake_solver.instances[1].calls == ["analyse", "factorise"]
    assert solver.n_analyses == 2
    rhs = np.ones(M2.shape[0])
    info, x = _solve_with(solver, M2, rhs)
    assert info == 0 and _rel(x, np.linalg.solve(M2, rhs)) < RTOL64


def test_device_source_nonfinite_is_a_failed_factorisation(fake_solver):
    """A NonfiniteOperator from the refresh, or a NaN the refresh did not report, gives a
    False factorize and info 2, and the next good refresh factorises again."""
    M, pat = _matrix("unsymmetric")
    solver, source, state = _device_solver(M, pat)
    rhs = np.ones(M.shape[0])
    assert solver.factorize()
    source.nonfinite = True
    assert solver.factorize() is False
    assert _solve_with(solver, M, rhs)[0] == DIRECT_NO_SOLUTION
    source.nonfinite = False
    bad = M.copy()
    bad[np.nonzero(pat)[0][4], np.nonzero(pat)[1][4]] = np.nan
    state["M"] = bad
    assert solver.factorize() is False
    assert solver.n_failed_factorizations == 2
    state["M"] = M
    assert solver.factorize()
    info, x = _solve_with(solver, M, rhs)
    assert info == 0 and _rel(x, np.linalg.solve(M, rhs)) < RTOL64


def test_device_source_refusals_by_name(fake_solver, monkeypatch):
    M, pat = _matrix("unsymmetric")
    state = {"M": M, "pat": pat}
    _pin_cpu_arch(monkeypatch)
    lu = SparseDirectSolver(_scalar1d(M.shape[0]), backend="taichi_lu")
    with pytest.raises(SparseDirectUnsupported, match="'taichi_lu' factorises host values only"):
        lu.set_device_source(_ValuesSource(state))
    engine = SparseDirectSolver(_scalar1d(M.shape[0] + 1), backend="engine")
    with pytest.raises(ValueError, match="the layout has 25 DOFs"):
        engine.set_device_source(_ValuesSource(state))
    solver, source, _ = _device_solver(M, pat)
    with pytest.raises(ValueError, match="device source is set"):
        solver.factorize(_csr(M, pat))
    backend = EngineDirectBackend()
    field = ti.field(ti.f64, shape=source.indices.shape[0])
    with pytest.raises(ValueError, match="scalar Taichi ndarray"):
        backend.analyze_device(M.shape[0], source.indptr, source.indices, field)
    f32 = ti.ndarray(ti.f32, shape=source.indices.shape[0])
    with pytest.raises(ValueError, match="must be f64"):
        backend.analyze_device(M.shape[0], source.indptr, source.indices, f32)
    with pytest.raises(NotImplementedError, match="takes no device values"):
        TaichiLUBackend().factorize_device()
    # set_device_source(None) returns to the provider: an explicit matrix is taken again.
    solver.set_device_source(None)
    assert solver.factorize(_csr(M, pat))


def _cubic_newton(lin, M, iterates, c):
    """Newton on F(x) = M x + c x^3 - 1 with the direct solver ``lin``. The tangent assembler
    appends the current iterate to ``iterates``; the matrix source reads the last one."""
    n = M.shape[0]
    layout = NonlinLayout.scalar(ndim=1, dims=(n,))
    newton = NewtonKrylov(layout, dtype=ti.f64, linear_solver=lin, method="direct")
    x = newton.build_field("x")
    F = newton.build_field("F")
    newton.place_fields(x, F)
    newton.finalize()
    Mf = ti.field(ti.f64, shape=(n, n))
    Mf.from_numpy(M)

    @ti.kernel
    def residual():
        for i in x:
            s = ti.f64(0.0)
            for j in range(n):
                s += Mf[i, j] * x[j]
            F[i] = s + ti.f64(c) * x[i] ** 3 - ti.f64(1.0)

    @ti.kernel
    def jvp(out: ti.template(), v: ti.template()):
        for i in x:
            s = ti.f64(0.0)
            for j in range(n):
                s += Mf[i, j] * v[j]
            out[i] = s + ti.f64(3.0 * c) * x[i] ** 2 * v[i]

    newton.set_residual(residual)
    newton.set_jacobian_vector_product(jvp)
    newton.set_tangent_assembler(lambda: iterates.append(x.to_numpy().copy()))
    x.fill(0.0)
    res = newton.solve(x, F, max_iters=20, tol=1e-12)
    return res, x.to_numpy()


def test_newton_through_a_device_source_matches_the_provider_route(fake_solver):
    """The same Newton solve with the tangent from a CSR provider and from a device source:
    the same iterates, bit for bit (the fake engine factorises the same numbers)."""
    M, pat = _matrix("unsymmetric", n=12)
    c = 0.3

    def tangent(x):
        return M + np.diag(3.0 * c * x**2)

    seen_host = []
    host = SparseDirectSolver(
        _scalar1d(12), backend="engine", csr_provider=lambda: _csr(tangent(seen_host[-1]), pat)
    )
    res_h, x_h = _cubic_newton(host, M, seen_host, c)

    seen_dev = []
    state = {"M": M, "pat": pat}
    source = _ValuesSource(state)
    fill = source.refresh

    def refresh():
        state["M"] = tangent(seen_dev[-1])
        fill()

    source.refresh = refresh
    device = SparseDirectSolver(_scalar1d(12), backend="engine")
    device.set_device_source(source)
    res_d, x_d = _cubic_newton(device, M, seen_dev, c)

    assert res_h["status"] == res_d["status"] == "converged"
    assert len(seen_host) == len(seen_dev) >= 3
    for a, b in zip(seen_host, seen_dev, strict=True):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(x_h, x_d)
    assert np.linalg.norm(M @ x_d + c * x_d**3 - 1.0) < 1e-10
    assert source.n_refreshes == device.n_factorizations == len(seen_dev)
    assert all(v is source.values for v in fake_solver.instances[-1].read)


@requires_engine_cuda
@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["unsymmetric", "symmetric_indefinite"])
def test_cudss_device_source_matches_scipy_along_refreshes(taichi_suite_init, kind):
    """cuDSS factorising the source's values ndarray in place, over refreshes."""
    _init_cuda(taichi_suite_init)
    M0, pat = _matrix(kind, n=60)
    solver, source, state = _device_solver(M0, pat, backend="auto")
    assert isinstance(solver.backend, EngineDirectBackend)
    rhs = np.random.default_rng(7).standard_normal(60)
    for seed in (0, 1, 2):
        state["M"] = _matrix(kind, n=60, seed=seed)[0]
        assert solver.factorize(), solver.backend_diagnostics
        info, x = _solve_with(solver, state["M"], rhs)
        assert info == 0, solver.last_solve_diagnostics
        assert _rel(x, spla.spsolve(sp.csr_matrix(state["M"]).tocsc(), rhs)) < RTOL64
    assert solver.backend._values is source.values
    assert solver.n_analyses == 1


# ----------------------------------------------------------------------------- field operands
def _layout_case(case, n=24):
    """``(layout, field factory)`` of a layout case on ``n`` DOFs."""
    if case == "scalar":
        layout = _scalar1d(n)
        return layout, lambda: ti.field(ti.f64, shape=n)
    if case == "vector3":
        layout = LayoutSpec(ndim=1, dims=(n // 3,), kind="vector", vec_dim=3)
        return layout, lambda: ti.Vector.field(3, ti.f64, shape=n // 3)
    if case == "vector2":
        layout = LayoutSpec(ndim=1, dims=(n // 2,), kind="vector", vec_dim=2)
        return layout, lambda: ti.Vector.field(2, ti.f64, shape=n // 2)
    if case == "scalar2d":
        layout = LayoutSpec(ndim=2, dims=(4, n // 4), kind="scalar")
        return layout, lambda: ti.field(ti.f64, shape=(4, n // 4))
    layout = LayoutSpec(ndim=1, dims=(n // 4,), kind="matrix", mat_dim=2)
    return layout, lambda: ti.Matrix.field(2, 2, ti.f64, shape=n // 4)


def _field_solve(case, version, fake_engine, monkeypatch, *, forbid_copies=False):
    """Solve M x = rhs on the layout case with an engine of capability ``version``."""
    fake_engine.CAPABILITIES_VERSION = version
    M, pat = _matrix("unsymmetric")
    layout, make = _layout_case(case)
    solver = SparseDirectSolver(layout, csr_provider=lambda: _csr(M, pat), backend="engine")
    b, x = make(), make()
    solver.set_operator(lambda y, v: y.from_numpy((M @ v.to_numpy().reshape(-1)).reshape(
        y.to_numpy().shape)))  # fmt: skip
    rhs = np.random.default_rng(8).standard_normal(M.shape[0])
    b.from_numpy(rhs.reshape(b.to_numpy().shape))
    if forbid_copies:

        def no_copy(*_a):
            raise AssertionError("a copy kernel ran on the field operand route")

        monkeypatch.setattr(sd, "_gather", no_copy)
        monkeypatch.setattr(sd, "_scatter", no_copy)
    info, iters, _ = solver.solve(b, x)
    return solver, b, x, info, iters, M, rhs


@pytest.mark.parametrize("case", ["scalar", "vector3"])
def test_capability_49_passes_the_fields_to_the_engine(fake_solver, fake_engine, monkeypatch, case):
    """A scalar f64 field of length n and a Vector.field(3) of n / 3 nodes go to the engine as
    they are (k = 3 * node + c): no gather or scatter kernel, the solve certified."""
    solver, b, x, info, iters, M, rhs = _field_solve(
        case, 49, fake_engine, monkeypatch, forbid_copies=True
    )
    assert (info, iters) == (0, 1) and solver.last_solve_certified
    assert solver.backend.field_operands is True
    (engine,) = fake_solver.instances
    ((b_seen, x_seen),) = engine.operands
    assert b_seen is b and x_seen is x
    assert solver.last_solve_diagnostics["operands"] == "fields"
    assert _rel(x.to_numpy().reshape(-1), np.linalg.solve(M, rhs)) < RTOL64


@pytest.mark.parametrize("case", ["vector2", "scalar2d", "matrix"])
def test_capability_49_copies_the_layouts_that_do_not_qualify(fake_solver, fake_engine,
                                                               monkeypatch, case):  # fmt: skip
    solver, _b, x, info, _, M, rhs = _field_solve(case, 49, fake_engine, monkeypatch)
    assert info == 0 and solver.last_solve_diagnostics["operands"] == "copies"
    ((b_seen, x_seen),) = fake_solver.instances[0].operands
    assert b_seen is solver.backend.rhs and x_seen is solver.backend._sol
    assert _rel(x.to_numpy().reshape(-1), np.linalg.solve(M, rhs)) < RTOL64


@pytest.mark.parametrize("case", ["scalar", "vector3"])
def test_older_engines_keep_the_copy_kernels(fake_solver, fake_engine, monkeypatch, case):
    solver, _b, x, info, _, M, rhs = _field_solve(case, 48, fake_engine, monkeypatch)
    assert info == 0 and solver.backend.field_operands is False
    assert solver.last_solve_diagnostics["operands"] == "copies"
    ((b_seen, _x),) = fake_solver.instances[0].operands
    assert b_seen is solver.backend.rhs
    assert _rel(x.to_numpy().reshape(-1), np.linalg.solve(M, rhs)) < RTOL64


def test_a_field_the_engine_refuses_falls_back_to_the_copies(fake_solver, fake_engine,
                                                              monkeypatch):  # fmt: skip
    fake_solver.refuse_fields = TypeError
    solver, _b, x, info, _, M, rhs = _field_solve("vector3", 49, fake_engine, monkeypatch)
    assert info == 0 and solver.last_solve_diagnostics["operands"] == "copies"
    assert _rel(x.to_numpy().reshape(-1), np.linalg.solve(M, rhs)) < RTOL64


def test_field_operands_nonfinite_rhs_and_failed_solve(fake_solver, fake_engine, monkeypatch):
    """A nonfinite b is refused before the engine solve, x untouched; a failed native solve
    (status 3) is info 2."""
    fake_engine.CAPABILITIES_VERSION = 49
    M, pat = _matrix("unsymmetric")
    n = M.shape[0]
    solver = SparseDirectSolver(_scalar1d(n), csr_provider=lambda: _csr(M, pat), backend="engine",
                                residual_check="matrix")  # fmt: skip
    b, x = _vec(n), _vec(n)
    rhs = np.ones(n)
    rhs[4] = np.inf
    b.from_numpy(rhs)
    x.fill(42.0)
    info, iters, _ = solver.solve(b, x)
    assert (info, iters) == (DIRECT_NO_SOLUTION, 0)
    assert np.all(x.to_numpy() == 42.0)
    assert fake_solver.instances[0].operands == []
    b.from_numpy(np.ones(n))
    fake_solver.solve_status = 3
    info, iters, _ = solver.solve(b, x)
    assert (info, iters) == (DIRECT_NO_SOLUTION, 1)
    assert solver.last_solve_diagnostics["failure"] == "native_solve_failed"
    assert not solver.last_solve_certified


@requires_engine_cuda
@pytest.mark.gpu
@pytest.mark.parametrize("case", ["scalar", "vector3"])
def test_cudss_field_operands(taichi_suite_init, case):
    """cuDSS reading b and writing x as fields (capability 49 and later; skipped before)."""
    _init_cuda(taichi_suite_init)
    if sd._engine_capabilities_version() < sd.ENGINE_FIELD_OPERANDS_VERSION:
        pytest.skip("needs engine capability version 49 (field operands)")
    M, pat = _matrix("unsymmetric", n=60)
    layout, make = _layout_case(case, n=60)
    solver = SparseDirectSolver(layout, csr_provider=lambda: _csr(M, pat), backend="auto",
                                residual_check="matrix")  # fmt: skip
    b, x = make(), make()
    rhs = np.random.default_rng(9).standard_normal(60)
    b.from_numpy(rhs.reshape(b.to_numpy().shape))
    info, _, _ = solver.solve(b, x)
    assert info == 0, solver.last_solve_diagnostics
    assert solver.last_solve_diagnostics["operands"] == "fields"
    assert _rel(x.to_numpy().reshape(-1), np.linalg.solve(M, rhs)) < RTOL64


# ----------------------------------------------------------------------------- recovery
@pytest.mark.parametrize("version", [32, 49], ids=["copies", "fields"])
def test_a_rejected_solve_makes_the_next_factorisation_start_afresh(
    fake_solver, fake_engine, version
):
    """A zero-row matrix factorises with status 0 and its solve is rejected; the next, regular
    matrix is not refactorised on that analysis (whose refactorisation would report 0 and not
    solve) but analysed afresh on a new engine solver, and solves. Both operand routes."""
    fake_engine.CAPABILITIES_VERSION = version
    fake_solver.accept_singular = True
    fake_solver.stale_singular_analysis = True
    M, pat = _matrix("unsymmetric")
    n = M.shape[0]
    Ms = M.copy()
    Ms[7, :] = 0.0
    state = {"M": Ms}
    solver = SparseDirectSolver(_scalar1d(n), csr_provider=lambda: _csr(state["M"], pat),
                                backend="engine", residual_check="matrix")  # fmt: skip
    b, x = _vec(n), _vec(n)
    rhs = np.random.default_rng(10).standard_normal(n)
    b.from_numpy(rhs)
    assert solver.factorize()  # status 0 on the zero row
    info, _, _ = solver.solve(b, x)
    assert info in (DIRECT_NO_SOLUTION, DIRECT_UNCERTIFIED) and not solver.last_solve_certified
    state["M"] = M
    assert solver.factorize()
    info, _, _ = solver.solve(b, x)
    assert info == 0, solver.last_solve_diagnostics
    assert _rel(x.to_numpy(), np.linalg.solve(M, rhs)) < RTOL64
    first, second = fake_solver.instances
    assert first.closed and second.calls[:2] == ["analyse", "factorise"]
    assert solver.backend_diagnostics["n_fresh_after_rejection"] == 1
    want = "fields" if version == 49 else "copies"
    assert solver.last_solve_diagnostics["operands"] == want


def test_without_a_fresh_start_the_stale_analysis_does_not_solve(fake_solver, fake_engine,
                                                                monkeypatch):  # fmt: skip
    """The fake reproduces the failure: refactorising on the singular analysis gives NaN."""
    monkeypatch.setattr(EngineDirectBackend, "note_rejected_solve", lambda self: None)
    fake_solver.accept_singular = True
    fake_solver.stale_singular_analysis = True
    M, pat = _matrix("unsymmetric")
    Ms = M.copy()
    Ms[7, :] = 0.0
    state = {"M": Ms}
    solver, _ = _engine_solver(Ms, pat, state=state)
    rhs = np.ones(M.shape[0])
    solver.factorize()
    _solve_with(solver, Ms, rhs)
    state["M"] = M
    assert solver.factorize()
    assert _solve_with(solver, M, rhs)[0] == DIRECT_NO_SOLUTION


@requires_engine_cuda
@pytest.mark.gpu
@pytest.mark.parametrize("route", ["copies", "fields"])
def test_cudss_singular_then_regular_recovers(taichi_suite_init, route):
    """cuDSS: a zero-row matrix, then a regular one on the same pattern, on both operand
    routes (the field route only from capability 49)."""
    _init_cuda(taichi_suite_init)
    M, pat = _matrix("unsymmetric", n=40)
    Ms = M.copy()
    Ms[7, :] = 0.0
    state = {"M": Ms}
    solver, _ = _engine_solver(Ms, pat, state=state, backend="auto")
    if route == "copies":
        solver.backend.field_operands = False
    elif not solver.backend.field_operands:
        pytest.skip("needs engine capability version 49 (field operands)")
    rhs = np.random.default_rng(11).standard_normal(40)
    print(route, "singular: factorize", solver.factorize(), solver.backend_diagnostics)
    info, _ = _solve_with(solver, Ms, rhs)
    print(route, "singular: solve", info, solver.last_solve_diagnostics)
    assert not solver.last_solve_certified
    state["M"] = M
    assert solver.factorize(), solver.backend_diagnostics
    info, x = _solve_with(solver, M, rhs)
    print(route, "regular: solve", info, solver.last_solve_diagnostics)
    assert info == 0 and solver.last_solve_diagnostics["operands"] == route
    assert _rel(x, np.linalg.solve(M, rhs)) < RTOL64


# ----------------------------------------------------------------------------- zero rows
def _assert_zero_row_contract(solver, factorised, info, iters):
    """The contract for a matrix with a zero row, whichever way the engine reports it."""
    assert not solver.last_solve_certified
    if factorised:
        # Factorised with status 0: the solve ran and its check rejected it.
        assert iters == 1 and info in (DIRECT_NO_SOLUTION, DIRECT_UNCERTIFIED)
    else:
        # Status 19 from analyse or the first numeric phase: no factors, no solve.
        assert (info, iters) == (DIRECT_NO_SOLUTION, 0) and solver.n_solves == 0
        assert solver.backend_diagnostics["status"] == 19


def _diag_problem(n):
    d = np.concatenate([[0.0], 1.0 + 0.1 * np.arange(1, n)])  # row 0 of the tangent is zero
    tangent = NpCSR((d, (np.arange(n), np.arange(n))), shape=(n, n))
    d_field = ti.field(ti.f64, shape=n)
    d_field.from_numpy(d)
    return tangent, d_field


def _assert_zero_row_fails_newton_and_arc_length(backend, n=6):
    """Newton on F_i = d_i x_i - 1 and an arc-length step on R_i = d_i u_i - lam, d_0 = 0:
    both end in a failure the integrations act on."""
    from tisolvers.nonlinear import ArcLengthSolver

    tangent, d_field = _diag_problem(n)
    layout = NonlinLayout.scalar(ndim=1, dims=(n,))

    lin = SparseDirectSolver(_scalar1d(n), csr_provider=lambda: tangent, backend=backend)
    newton = NewtonKrylov(layout, dtype=ti.f64, linear_solver=lin, method="direct")
    x = newton.build_field("x")
    F = newton.build_field("F")
    newton.place_fields(x, F)
    newton.finalize()

    @ti.kernel
    def residual():
        for i in x:
            F[i] = d_field[i] * x[i] - ti.f64(1.0)

    @ti.kernel
    def jvp(out: ti.template(), v: ti.template()):
        for i in x:
            out[i] = d_field[i] * v[i]

    newton.set_residual(residual)
    newton.set_jacobian_vector_product(jvp)
    newton.set_tangent_assembler(lambda: None)
    x.fill(0.0)
    res = newton.solve(x, F, max_iters=5, tol=1e-12)
    assert res["status"] == "failed" and "direct inner solve failed" in res["reason"]

    lin_arc = SparseDirectSolver(_scalar1d(n), csr_provider=lambda: tangent, backend=backend)
    arc = ArcLengthSolver(layout, linear_solver=lin_arc, psi=1.0, predictor="tangent")
    u = arc.build_field("u")
    R = arc.build_field("R")
    arc.place_fields(u, R)
    arc.finalize()
    lam = arc.lam

    @ti.kernel
    def arc_residual():
        for i in u:
            R[i] = d_field[i] * u[i] - lam[None]

    @ti.kernel
    def arc_jvp(out: ti.template(), v: ti.template()):
        for i in u:
            out[i] = d_field[i] * v[i]

    @ti.kernel
    def dR_dlam(out: ti.template()):
        for i in out:
            out[i] = ti.f64(-1.0)

    arc.set_residual(arc_residual)
    arc.set_jacobian_vector_product(arc_jvp)
    arc.set_load_derivative(dR_dlam)
    arc.set_tangent_assembler(lambda: None)
    u.fill(0.0)
    rec = arc.step(u, R, 0.1, tol=1e-9, step_idx=0)
    assert rec["failure"] is not None and "inner_solve" in rec["failure"], rec
    np.testing.assert_array_equal(u.to_numpy(), np.zeros(n))


@pytest.mark.parametrize("behaviour", ["status_0", "19_at_factorise", "19_at_analyse"])
def test_zero_row_contract_on_every_engine_behaviour(fake_solver, behaviour):
    """The three ways an engine reports a zero row: factorised with status 0 (the capability-49
    wheel), 19 from the first numeric phase, 19 from analyse (later engines)."""
    fake_solver.accept_singular = behaviour == "status_0"
    fake_solver.zero_row_19 = behaviour == "19_at_analyse"
    M, pat = _matrix("unsymmetric")
    M[5, :] = 0.0
    solver = SparseDirectSolver(_scalar1d(M.shape[0]), csr_provider=lambda: _csr(M, pat),
                                backend="engine")  # fmt: skip
    solver.set_operator(_host_operator(M))
    factorised = solver.factorize()
    assert factorised is (behaviour == "status_0")
    b, x = _vec(M.shape[0]), _vec(M.shape[0])
    b.from_numpy(np.ones(M.shape[0]))
    info, iters, _ = solver.solve(b, x)
    _assert_zero_row_contract(solver, factorised, info, iters)
    if behaviour == "19_at_analyse":
        assert fake_solver.instances[0].calls == ["analyse"]
    _assert_zero_row_fails_newton_and_arc_length("engine")


def test_analyse_19_then_a_good_matrix_analyses_and_factorises_again(fake_solver):
    """19 from analyse: a failed factorisation, the backend not left half-built (unanalysed,
    no factors, the engine solver in state "new"), and the next matrix runs analyse and
    factorise again on the same engine solver."""
    fake_solver.zero_row_19 = True
    M, pat = _matrix("unsymmetric")
    Mz = M.copy()
    Mz[5, :] = 0.0
    state = {"M": Mz}
    solver, _ = _engine_solver(Mz, pat, state=state)
    assert solver.factorize() is False
    backend = solver.backend
    (engine,) = fake_solver.instances
    assert engine.state == "new" and engine.calls == ["analyse"]
    assert not backend._analysed and not backend._engine_factorised and not backend._factorized
    assert _solve_with(solver, Mz, np.ones(M.shape[0]))[0] == DIRECT_NO_SOLUTION
    state["M"] = M
    assert solver.factorize()
    assert fake_solver.instances == [engine]
    assert engine.calls == ["analyse", "analyse", "factorise"]
    rhs = np.random.default_rng(12).standard_normal(M.shape[0])
    info, x = _solve_with(solver, M, rhs)
    assert info == 0 and _rel(x, np.linalg.solve(M, rhs)) < RTOL64


def test_analyse_19_on_the_fresh_start_after_a_rejected_solve(fake_solver):
    """A rejected solve, then a zero-row matrix: the fresh start closes the engine solver,
    the new one's analyse returns 19 (a failed factorisation, state "new"), and the next
    regular matrix analyses and factorises on it and solves."""
    M, pat = _matrix("unsymmetric")
    Mz = M.copy()
    Mz[5, :] = 0.0
    state = {"M": M}
    solver, _ = _engine_solver(M, pat, state=state)
    solver.set_operator(_host_operator(2.0 * M))  # the check rejects the first solve
    solver.residual_check = "operator"
    rhs = np.ones(M.shape[0])
    assert _solve_with(solver, M, rhs)[0] == DIRECT_UNCERTIFIED
    fake_solver.zero_row_19 = True
    state["M"] = Mz
    assert solver.factorize() is False
    first, second = fake_solver.instances
    assert first.closed and second.state == "new" and second.calls == ["analyse"]
    assert solver.backend_diagnostics["n_fresh_after_rejection"] == 1
    state["M"] = M
    solver.set_operator(_host_operator(M))
    assert solver.factorize()
    assert fake_solver.instances == [first, second]
    assert second.calls == ["analyse", "analyse", "factorise"]
    info, x = _solve_with(solver, M, rhs)
    assert info == 0 and _rel(x, np.linalg.solve(M, rhs)) < RTOL64
