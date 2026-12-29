"""``NewtonKrylov`` and ``ArcLengthSolver`` with an injected ``SparseDirectSolver``.

* The cyclic shift ``(S v)_i = v_{i-1 mod n}`` (eigenvalues: the ``n``-th roots of unity) is
  indefinite and unsymmetric; restarted GMRES with a cycle shorter than ``n`` makes no
  progress on it, the direct solve is exact.
* One factorisation per tangent assembly, shared by the predictor, residual and load
  direction solves of the arc-length iterate.
* A failed (non-finite matrix, or a backend factorisation that reports failure on a finite
  matrix: a zero pivot, an engine status, an engine error) or uncertified (stale matrix)
  direct solve is a failed inner solve: the arc length cuts back whatever
  ``reject_inner_failures`` says, Newton rejects the direction before the observer, the
  line search and the update.
* Refusals; the Krylov defaults are bitwise unchanged.
"""

import platform
import sys

import numpy as np
import pytest
import taichi as ti

from tisolvers.linear import (
    DIRECT_NO_SOLUTION,
    DIRECT_UNCERTIFIED,
    LayoutSpec,
    NpCSR,
    SparseDirectSolver,
    TaichiLUBackend,
)
from tisolvers.nonlinear import ArcLengthSolver, NewtonKrylov, NonlinLayout

pytestmark = pytest.mark.filterwarnings("ignore:.*restart=.*:UserWarning")


def _shift_csr(n, scale=1.0, nan=False):
    rows = np.arange(n)
    cols = (rows + n - 1) % n
    data = np.full(n, float(scale))
    if nan:
        data[0] = np.nan
    return NpCSR((data, (rows, cols)), shape=(n, n))


class _Provider:
    """Counts calls; ``bad[k]`` replaces the ``k``-th matrix (0-based) by ``"nan"`` / ``"stale"``."""

    def __init__(self, make, bad=None, always=None):
        self.make = make
        self.bad = dict(bad or {})
        self.always = always
        self.calls = 0

    def __call__(self):
        k = self.calls
        self.calls += 1
        mode = self.always or self.bad.get(k)
        return self.make(mode)


class _FailingLU(TaichiLUBackend):
    """Taichi LU whose ``factorize`` calls numbered in ``fail_on`` (0-based) report failure.

    Stands for a backend failure on a finite matrix: a zero pivot, engine status 19 after
    the re-analysis, or an engine error during a numeric phase.
    """

    def __init__(self, fail_on):
        super().__init__(ti.f64)
        self.fail_on = set(fail_on)
        self.calls = 0

    def factorize(self, data) -> bool:
        k = self.calls
        self.calls += 1
        ok = super().factorize(data)
        return ok and k not in self.fail_on


def _direct(n, provider, **kw):
    return SparseDirectSolver(
        LayoutSpec(ndim=1, dims=(n,), kind="scalar"), ti.f64, csr_provider=provider, **kw
    )


# ----------------------------------------------------------------------------- arc length
def _arc_shift(n, linear_solver=None, **kw):
    """R = S u - lam e_0: the path u(lam) = lam e_{n-1}."""
    kw.setdefault("psi", 1.0)
    kw.setdefault("predictor", "tangent")
    layout = NonlinLayout(ndim=1, dims=(n,), kind="scalar")
    solver = ArcLengthSolver(layout, linear_solver=linear_solver, **kw)
    u = solver.build_field("u")
    R = solver.build_field("R")
    solver.place_fields(u, R)
    solver.finalize()
    lam = solver.lam

    @ti.kernel
    def residual():
        for i in range(n):
            R[i] = u[(i + n - 1) % n]
        R[0] -= lam[None]

    @ti.kernel
    def jvp(out: ti.template(), v: ti.template()):
        for i in range(n):
            out[i] = v[(i + n - 1) % n]

    @ti.kernel
    def dR_dlam(out: ti.template()):
        for i in out:
            out[i] = 0.0
        out[0] = -1.0

    assemblies = []
    solver.set_residual(residual)
    solver.set_jacobian_vector_product(jvp)
    solver.set_load_derivative(dR_dlam)
    solver.set_tangent_assembler(lambda: assemblies.append(1))
    u.fill(0.0)
    return solver, u, R, assemblies


def _shift_matrix(n):
    def make(mode):
        if mode == "nan":
            return _shift_csr(n, nan=True)
        if mode == "stale":
            return _shift_csr(n, scale=2.0)
        return _shift_csr(n)

    return make


def _on_path(u, lam):
    expected = np.zeros(u.shape[0])
    expected[-1] = lam
    np.testing.assert_allclose(u.to_numpy(), expected, atol=1e-10)


class TestArcLengthDirect:
    def test_restarted_gmres_stalls_direct_converges(self):
        n = 40
        gm, u, R, _ = _arc_shift(
            n,
            method="gmres",
            krylov_restart=20,
            krylov_maxiter=100,
            reject_inner_failures=True,
            name="arc_gm20",
        )
        res = gm.solve(u, R, lam0=0.0, ds0=0.1, max_steps=3, tol=1e-9)
        assert res["status"] == "failed" and "inner_solve" in res["reason"]

        prov = _Provider(_shift_matrix(n))
        solver, u, R, assemblies = _arc_shift(n, _direct(n, prov), name="arc_direct")
        assert solver.method == "direct"
        res = solver.solve(u, R, lam0=0.0, ds0=0.1, max_steps=3, tol=1e-9, history="full")
        assert res["status"] == "max_steps", res["reason"]
        _on_path(u, res["lam"])
        assert res["total_cutbacks"] == 0
        # One factorisation per tangent assembly, shared by the a and b solves.
        assert solver.direct_refreshes == len(assemblies) == prov.calls
        assert solver.linear_solver.n_factorizations == len(assemblies)
        assert solver.linear_solver.n_analyses == 1
        # Linear path: each step is its tangent predictor (the b solve), the corrector
        # finds R = 0 at once.
        assert solver.linear_solver.n_solves == len(assemblies)

    @pytest.mark.parametrize("mode", ["nan", "stale", "pivot"])
    @pytest.mark.parametrize("reject", [False, True])
    def test_failed_predictor_solve_fails_the_step_untouched(self, mode, reject):
        # The predictor solves on the start state: a cut-back would repeat the same
        # factorisation and solve, so the step fails at once, as with
        # reject_inner_failures for a Krylov solve.
        n = 8
        prov = _Provider(_shift_matrix(n), bad={0: mode})
        backend = _FailingLU({0}) if mode == "pivot" else "auto"
        solver, u, R, _ = _arc_shift(
            n,
            _direct(n, prov, backend=backend),
            reject_inner_failures=reject,
            name=f"arc_pred_{mode}_{reject}",
        )
        rec = solver.step(u, R, 0.1, tol=1e-9, step_idx=0)
        assert rec["failure"] == "predictor_failed:inner_solve"
        assert rec["cutbacks"] == 0
        np.testing.assert_array_equal(u.to_numpy(), np.zeros(n))
        assert float(solver.lam.to_numpy()) == 0.0

    def test_persistently_stale_matrix_fails_the_step_with_state_restored(self):
        n = 8
        prov = _Provider(_shift_matrix(n), always="stale")
        solver, u, R, _ = _arc_shift(n, _direct(n, prov), max_cutbacks=2, name="arc_stale")
        u.from_numpy(np.zeros(n))
        rec = solver.step(u, R, 0.1, tol=1e-9, step_idx=0)
        assert rec["failure"] is not None and "inner_solve" in rec["failure"]
        np.testing.assert_array_equal(u.to_numpy(), np.zeros(n))
        assert float(solver.lam.to_numpy()) == 0.0

    @pytest.mark.parametrize("mode", ["nan", "stale", "pivot"])
    @pytest.mark.parametrize("reject", [False, True])
    @pytest.mark.parametrize("bad_call", [1, 2])
    def test_failed_corrector_solve_cuts_back(self, mode, reject, bad_call):
        n = 8
        # A nonlinear residual needs several corrector iterations. Assembly 0 is the
        # predictor, 1 the first corrector iteration, 2 the second.
        layout = NonlinLayout(ndim=1, dims=(n,), kind="scalar")
        state = {}

        def make(mode):
            x = state["u"].to_numpy()
            rows = np.concatenate([np.arange(n), np.arange(n)])
            cols = np.concatenate([np.arange(n), (np.arange(n) + 1) % n])
            data = np.concatenate([2.0 + 0.9 * x**2, np.full(n, -0.5)])
            if mode == "nan":
                data[0] = np.nan
            if mode == "stale":
                data = 2.0 * data
            return NpCSR((data, (rows, cols)), shape=(n, n))

        prov = _Provider(make, bad={bad_call: mode})
        backend = _FailingLU({bad_call}) if mode == "pivot" else "auto"
        lin = _direct(n, prov, backend=backend)
        solver = ArcLengthSolver(
            layout,
            linear_solver=lin,
            psi=1.0,
            predictor="tangent",
            reject_inner_failures=reject,
            name=f"arc_nl_{mode}_{reject}_{bad_call}",
        )
        seen = []
        orig = lin.solve

        def spy(*a, **k):
            out = orig(*a, **k)
            seen.append(out[0])
            return out

        lin.solve = spy
        u = solver.build_field("u")
        R = solver.build_field("R")
        solver.place_fields(u, R)
        solver.finalize()
        state["u"] = u
        lam = solver.lam

        @ti.kernel
        def residual():
            for i in range(n):
                R[i] = 2.0 * u[i] - 0.5 * u[(i + 1) % n] + 0.3 * u[i] ** 3
            R[0] -= lam[None]

        @ti.kernel
        def jvp(out: ti.template(), v: ti.template()):
            for i in range(n):
                out[i] = (2.0 + 0.9 * u[i] ** 2) * v[i] - 0.5 * v[(i + 1) % n]

        @ti.kernel
        def dR(out: ti.template()):
            for i in out:
                out[i] = 0.0
            out[0] = -1.0

        solver.set_residual(residual)
        solver.set_jacobian_vector_product(jvp)
        solver.set_load_derivative(dR)
        solver.set_tangent_assembler(lambda: None)
        u.fill(0.0)
        rec = solver.step(u, R, 1.5, tol=1e-10, step_idx=0)
        assert rec["cutbacks"] == 1 and rec["failure"] is None
        want = DIRECT_UNCERTIFIED if mode == "stale" else DIRECT_NO_SOLUTION
        i = seen.index(want)
        assert seen.count(want) == 1
        # The failed a = -K^-1 R ends the attempt: no load-direction solve after it, the
        # next solve is the predictor of the cut-back attempt (all certified from there).
        assert all(info == 0 for info in seen[i + 1 :])
        assert solver.direct_refreshes == prov.calls
        # Corrector iterations solve a and b on one factorisation.
        assert len(seen) > prov.calls + 1
        residual()
        assert np.linalg.norm(R.to_numpy()) < 1e-8
        residual()
        assert np.linalg.norm(R.to_numpy()) < 1e-8


# ----------------------------------------------------------------------------- Newton
def _nk_shift(n, linear_solver=None, **kw):
    """F = S x - e_0: the root x = e_{n-1}."""
    layout = NonlinLayout.scalar(ndim=1, dims=(n,))
    solver = NewtonKrylov(layout, dtype=ti.f64, linear_solver=linear_solver, **kw)
    x = solver.build_field("x")
    F = solver.build_field("F")
    solver.place_fields(x, F)
    solver.finalize()

    @ti.kernel
    def residual():
        for i in range(n):
            F[i] = x[(i + n - 1) % n]
        F[0] -= 1.0

    @ti.kernel
    def jvp(out: ti.template(), v: ti.template()):
        for i in range(n):
            out[i] = v[(i + n - 1) % n]

    solver.set_residual(residual)
    solver.set_jacobian_vector_product(jvp)
    x.fill(0.0)
    return solver, x, F


def _nk_cubic(n, prov_bad=None, fail_on=None, **kw):
    """F_i = x_i^3 + (1 + 0.1 i) x_i - 1, diagonal Jacobian assembled from x."""
    layout = NonlinLayout.scalar(ndim=1, dims=(n,))
    state = {}

    def make(mode):
        x = state["x"].to_numpy()
        d = 3.0 * x**2 + 1.0 + 0.1 * np.arange(n)
        if mode == "stale":
            d = -d  # ||F + J delta|| = 2 ||F||: above any forcing term
        if mode == "nan":
            d[0] = np.nan
        return NpCSR((d, (np.arange(n), np.arange(n))), shape=(n, n))

    prov = _Provider(make, bad=prov_bad)
    lin = _direct(n, prov, backend=_FailingLU(fail_on) if fail_on else "auto")
    solver = NewtonKrylov(layout, dtype=ti.f64, linear_solver=lin, method="direct", **kw)
    x = solver.build_field("x")
    F = solver.build_field("F")
    solver.place_fields(x, F)
    solver.finalize()
    state["x"] = x

    @ti.kernel
    def residual():
        for i in x:
            F[i] = x[i] ** 3 + (1.0 + 0.1 * i) * x[i] - 1.0

    @ti.kernel
    def jvp(out: ti.template(), v: ti.template()):
        for i in x:
            out[i] = (3.0 * x[i] ** 2 + 1.0 + 0.1 * i) * v[i]

    assemblies = []
    solver.set_residual(residual)
    solver.set_jacobian_vector_product(jvp)
    solver.set_tangent_assembler(lambda: assemblies.append(1))
    x.fill(2.0)
    return solver, x, F, prov, assemblies


class TestNewtonKrylovDirect:
    def test_restarted_gmres_stalls_direct_converges(self):
        n = 40
        gm, x, F = _nk_shift(
            n,
            method="gmres",
            krylov_restart=20,
            krylov_restart_max=20,
            krylov_maxiter=40,
            name="nk_gm20",
        )
        res = gm.solve(x, F, max_iters=5, tol=1e-10)
        assert res["status"] != "converged"

        lin = _direct(n, lambda: _shift_csr(n))
        solver, x, F = _nk_shift(n, lin, name="nk_direct")
        res = solver.solve(x, F, max_iters=5, tol=1e-10)
        assert res["status"] == "converged", res
        assert res["iters"] == 1
        expected = np.zeros(n)
        expected[-1] = 1.0
        np.testing.assert_allclose(x.to_numpy(), expected, atol=1e-12)

    def test_one_factorisation_per_tangent_assembly(self):
        solver, x, F, prov, assemblies = _nk_cubic(10, name="nk_cubic")
        res = solver.solve(x, F, max_iters=30, tol=1e-12, collect_history=True)
        assert res["status"] == "converged"
        assert solver.direct_refreshes == len(assemblies) == prov.calls == res["iters"]
        assert all(h["direct_failure"] == 0 for h in res["history"])

    def test_per_step_tangent_reuses_the_factorisation(self):
        solver, x, F, prov, assemblies = _nk_cubic(
            10, tangent_update_freq="per_step", name="nk_cubic_ps"
        )
        res = solver.solve(x, F, max_iters=60, tol=1e-12, collect_history=True)
        # The factors of x_0 serve every iteration (a chord method); each direction is
        # still certified against the forcing term with the exact operator at x.
        assert prov.calls == len(assemblies) == solver.direct_refreshes == 1
        assert res["iters"] > 1
        if res["status"] != "converged":
            assert "direct inner solve failed" in res["reason"]

    @pytest.mark.parametrize(
        ("mode", "info"),
        [("nan", DIRECT_NO_SOLUTION), ("stale", DIRECT_UNCERTIFIED), ("pivot", DIRECT_NO_SOLUTION)],
    )
    def test_failed_solve_rejects_direction_before_observer_and_step(self, mode, info):
        bad = {"fail_on": {1}} if mode == "pivot" else {"prov_bad": {1: mode}}
        solver, x, F, _, _ = _nk_cubic(6, name=f"nk_bad_{mode}", **bad)
        observed = []
        solver.direction_observer = lambda s, d: observed.append(d["krylov_info"])
        solver.finalize()
        rec0 = solver.step(x, F, iter_idx=0)
        assert rec0["direct_failure"] == 0 and observed == [0]
        x_before = x.to_numpy().copy()
        rec1 = solver.step(x, F, iter_idx=1)
        assert rec1["direct_failure"] == info == rec1["krylov_info"]
        assert observed == [0]  # not called for the rejected direction
        assert rec1["alpha"] == 0.0 and rec1["zero_direction"] and rec1["ls_backtracks"] == 0
        np.testing.assert_array_equal(x.to_numpy(), x_before)

    @pytest.mark.parametrize("mode", ["nan", "pivot"])
    def test_solve_reports_direct_failure(self, mode):
        bad = {"fail_on": {0}} if mode == "pivot" else {"prov_bad": {0: "nan"}}
        solver, x, F, _, _ = _nk_cubic(6, name=f"nk_bad_solve_{mode}", **bad)
        res = solver.solve(x, F, max_iters=5, tol=1e-12)
        assert res["status"] == "failed"
        assert "direct inner solve failed (info=2" in res["reason"]
        np.testing.assert_array_equal(x.to_numpy(), np.full(6, 2.0))

    def test_solve_linearized_refreshes(self):
        solver, x, F, prov, _ = _nk_cubic(6, name="nk_lin")
        rhs = solver.build_field("rhs")
        out = solver.build_field("out")
        solver.place_fields(rhs, out)
        solver.finalize()
        rhs.fill(1.0)
        info = solver.solve_linearized(x, F, rhs, out, atol=1e-12)
        assert info["krylov_info"] == 0 and prov.calls == 1
        np.testing.assert_allclose(out.to_numpy(), 1.0 / (13.0 + 0.1 * np.arange(6)))


# ----------------------------------------------------------------------------- refusals
class _FakePreconditioner:
    """Any preconditioner object: the direct path refuses it before using it."""

    def assemble(self):
        raise AssertionError("a direct inner solve must not assemble a preconditioner")


class TestRefusals:
    def _layout(self):
        return NonlinLayout.scalar(ndim=1, dims=(4,))

    @pytest.mark.parametrize("cls", [NewtonKrylov, ArcLengthSolver])
    def test_method_direct_needs_a_direct_solver(self, cls):
        with pytest.raises(ValueError, match="method='direct' needs linear_solver"):
            cls(self._layout(), method="direct")

    @pytest.mark.parametrize("cls", [NewtonKrylov, ArcLengthSolver])
    def test_direct_refuses_a_preconditioner(self, cls):
        lin = _direct(4, lambda: _shift_csr(4))
        pc = _FakePreconditioner()
        with pytest.raises(ValueError, match="preconditioner"):
            cls(self._layout(), linear_solver=lin, preconditioner=pc)

    def test_late_preconditioner_is_refused_at_refresh(self):
        lin = _direct(4, lambda: _shift_csr(4))
        solver, x, F = _nk_shift(4, lin, name="nk_late_pc")
        solver.preconditioner = _FakePreconditioner()
        with pytest.raises(ValueError, match="preconditioner"):
            solver.step(x, F)

    @pytest.mark.parametrize("cls", [NewtonKrylov, ArcLengthSolver])
    def test_direct_refuses_krylov_restart_max(self, cls):
        lin = _direct(4, lambda: _shift_csr(4))
        with pytest.raises(ValueError, match="krylov_restart_max"):
            cls(self._layout(), linear_solver=lin, krylov_restart_max=60)

    @pytest.mark.parametrize("cls", [NewtonKrylov, ArcLengthSolver])
    def test_krylov_defaults_are_not_direct(self, cls):
        solver = cls(self._layout(), name=f"plain_{cls.__name__}")
        assert solver.method == "gmres" and not solver._direct
        assert solver.direct_refreshes == 0


# ----------------------------------------------------------------------------- bitwise
_RECORDED_ON = sys.platform == "darwin" and platform.machine() == "arm64"


@pytest.mark.skipif(not _RECORDED_ON, reason="golden values recorded on macOS arm64 (CPU)")
class TestKrylovBitwiseUnchanged:
    """Values recorded with the solvers before the direct wiring (float.hex, exact)."""

    def test_arc_length_gmres_reject_inner(self):
        n = 12
        layout = NonlinLayout(ndim=1, dims=(n,), kind="scalar")
        s = ArcLengthSolver(
            layout,
            method="gmres",
            psi=1.0,
            predictor="tangent",
            reject_inner_failures=True,
            name="a_gmres_True",
        )
        u = s.build_field("u")
        R = s.build_field("R")
        s.place_fields(u, R)
        s.finalize()
        lam = s.lam

        @ti.kernel
        def residual():
            for i in range(n):
                R[i] = (2.0 + 0.1 * i) * u[i] - u[(i + 1) % n] * 0.5 + 0.3 * u[i] ** 3
            R[0] -= lam[None]

        @ti.kernel
        def jvp(out: ti.template(), v: ti.template()):
            for i in range(n):
                out[i] = (2.0 + 0.1 * i + 0.9 * u[i] ** 2) * v[i] - 0.5 * v[(i + 1) % n]

        @ti.kernel
        def dR(out: ti.template()):
            for i in out:
                out[i] = 0.0
            out[0] = -1.0

        s.set_residual(residual)
        s.set_jacobian_vector_product(jvp)
        s.set_load_derivative(dR)
        u.fill(0.0)
        r = s.solve(u, R, lam0=0.0, ds0=0.3, max_steps=5, tol=1e-10)
        assert float(r["lam"]).hex() == "0x1.af7931bd72876p+1"
        assert [float(v).hex() for v in u.to_numpy()[[0, 5, 11]]] == [
            "0x1.54d7cb1e02b7ap+0",
            "0x1.0628a570737abp-17",
            "0x1.b5dc464c1cc0fp-3",
        ]

    def test_newton_krylov_gmres(self):
        n = 10
        layout = NonlinLayout.scalar(ndim=1, dims=(n,))
        s = NewtonKrylov(layout, dtype=ti.f64, method="gmres", name="nk_gmres")
        x = s.build_field("x")
        F = s.build_field("F")
        s.place_fields(x, F)
        s.finalize()

        @ti.kernel
        def residual():
            for i in x:
                F[i] = x[i] ** 3 + (1.0 + 0.1 * i) * x[i] - 1.0

        s.set_residual(residual)
        x.fill(2.0)
        r = s.solve(x, F, max_iters=30, tol=1e-12, collect_history=True)
        assert [float(h["F_norm"]).hex() for h in r["history"]] == [
            "0x1.21933fd109555p+3",
            "0x1.19c81a5a59230p+1",
            "0x1.27a0ec434f5f2p-2",
            "0x1.db84297f1a7c3p-8",
            "0x1.a38b2565d6d8fp-18",
            "0x1.781ae1ce14131p-38",
            "0x1.779d24066a2d1p-44",
        ]
        assert float(x.to_numpy()[0]).hex() == "0x1.5d5a11e52f892p-1"
        assert "direct_failure" not in r["history"][0]
