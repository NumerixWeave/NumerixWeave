"""The Taichi local solve (``finite_local_solve_ti``) reproduces the NumPy one, iterate by iterate.

``max_iter = k`` returns the state after exactly ``k`` Newton steps, so sweeping
``k`` compares both twins at every accepted iterate (same ``a``, running
``backprojection_count`` and reason code) without a debug hook in production.
The twins agree to f64 round-off (LAPACK LU vs closed-form inverse), not bitwise.
"""


# NOTE: no ``from __future__ import annotations`` here on purpose. It would
# turn the ``@ti.kernel`` argument annotations below into strings, which
# Taichi cannot resolve ("Invalid type annotation").

import inspect

import numpy as np
import pytest
import taichi as ti
from _helpers.combo_finite_contract import f_bar, load_expected

from ticonstit.CompositeBoxel import (
    FINITE_LOCAL_FAILURE_REASONS,
    LocalSolverOptions,
    eval_composite_pair,
    finite_local_solve_ti,
)
from ticonstit.HyperElasticNeoHookeanLogJ import HyperElasticNeoHookeanLogJ

from ._helpers import (
    BENIGN_FIXTURES,
    CROSSING_FIXTURES,
    OVERSHOOT_CASES,
    SINGULAR_K_CASE,
    fixture_case,
    overshoot_laws,
    singular_k_law,
)

#: f64 parity band (the workspace ``ti.f64`` reference tolerance).
RTOL = 1e-10
ATOL = 1e-12

#: Keyed by the law *objects* (identity hash), which also keeps them alive —
#: an ``id()`` key would be reusable after a garbage collection and could
#: hand back a kernel compiled for different moduli.
_RUNNERS: dict = {}
_IO_FIELDS: list = []


def _io_fields():
    """One shared set of I/O fields for every kernel in this module.

    Allocated lazily (Taichi must be initialized first) and exactly once:
    a per-kernel set would add an SNode tree per law pair and exhaust the
    runtime's tree budget partway through the module.
    """
    if not _IO_FIELDS:
        _IO_FIELDS.extend(
            (
                ti.field(ti.i32, shape=4),
                ti.Vector.field(3, ti.f64, shape=()),
                ti.Matrix.field(3, 3, ti.f64, shape=()),
                ti.field(ti.f64, shape=81),
                ti.Matrix.field(3, 3, ti.f64, shape=()),
                ti.Vector.field(3, ti.f64, shape=()),
                ti.Vector.field(3, ti.f64, shape=()),
            )
        )
    return tuple(_IO_FIELDS)


def _ti_runner(law_plus, law_minus):
    """A cached kernel driving :func:`finite_local_solve_ti` for one law pair.

    One kernel per law pair, because the reference law stores ``λ``/``μ`` as
    Python floats and so bakes them in at compile time. ``max_iter`` and the
    tolerances are runtime kernel arguments, which is what lets the
    iteration sweep reuse a single compilation.
    """
    key = (law_plus, law_minus)
    runner = _RUNNERS.get(key)
    if runner is not None:
        return runner

    out_i, out_a, out_p, out_A, f_in, n_in, seed_in = _io_fields()

    @ti.kernel
    def _run(
        c_plus: ti.f64,
        sigma0: ti.f64,
        rel_tol: ti.f64,
        abs_tol: ti.f64,
        max_iter: ti.i32,
        warm_start: ti.i32,
        backproject: ti.i32,
    ):
        conv, reason, iters, nbp, a, P_eff, A_eff = finite_local_solve_ti(
            f_in[None],
            c_plus,
            n_in[None],
            seed_in[None],
            law_plus,
            law_minus,
            sigma0,
            rel_tol,
            abs_tol,
            max_iter,
            warm_start,
            backproject,
        )
        out_i[0] = conv
        out_i[1] = reason
        out_i[2] = iters
        out_i[3] = nbp
        out_a[None] = a
        out_p[None] = P_eff
        for k in range(81):
            out_A[k] = A_eff[k]

    def call(F_bar, c_plus, normal_xyz, a_seed, options):
        n = np.asarray(normal_xyz, dtype=np.float64).reshape(3)
        norm = float(np.linalg.norm(n))
        f_in[None] = np.ascontiguousarray(F_bar, dtype=np.float64).reshape(3, 3)
        n_in[None] = n / norm
        seed_in[None] = (
            np.zeros(3) if a_seed is None else np.asarray(a_seed, dtype=np.float64).reshape(3)
        )
        sigma0 = max(law_plus.reference_stress_scale(), law_minus.reference_stress_scale())
        _run(
            float(c_plus),
            float(sigma0),
            options.rel_tol,
            options.abs_tol,
            options.max_iter,
            1 if options.warm_start else 0,
            1 if options.selective_backprojection else 0,
        )
        codes = out_i.to_numpy()
        return {
            "converged": bool(codes[0]),
            "failure_reason": int(codes[1]),
            "iterations": int(codes[2]),
            "backprojection_count": int(codes[3]),
            "a": out_a.to_numpy(),
            "P_eff": out_p.to_numpy(),
            "A_eff_flat81": out_A.to_numpy(),
        }

    _RUNNERS[key] = call
    return call


def _numpy_solve(case: dict, options: LocalSolverOptions):
    return eval_composite_pair(
        case["F_bar"],
        case["c_plus"],
        case["normal_xyz"],
        case["a_seed"],
        case["law_plus"],
        case["law_minus"],
        options,
    )


def _taichi_solve(case: dict, options: LocalSolverOptions):
    return _ti_runner(case["law_plus"], case["law_minus"])(
        case["F_bar"], case["c_plus"], case["normal_xyz"], case["a_seed"], options
    )


def _case_from_fixture(name: str) -> dict:
    case = fixture_case(name)
    case.pop("record", None)
    return case


def _case_from_overshoot(case: dict) -> dict:
    law_plus, law_minus = overshoot_laws(case)
    return {
        "F_bar": case["F_bar"],
        "c_plus": case["c_plus"],
        "normal_xyz": case["normal_xyz"],
        "a_seed": None,
        "law_plus": law_plus,
        "law_minus": law_minus,
    }


#: Built **once** at import: every law object below is reused by every test
#: in this module, so the kernel cache compiles one kernel per law pair for
#: the whole file instead of one per test invocation.
OVERSHOOT_PARITY_CASES = {
    label: _case_from_overshoot(case) for label, case, _bound in OVERSHOOT_CASES
}


def _parity_cases():
    cases = {name: _case_from_fixture(name) for name in BENIGN_FIXTURES + CROSSING_FIXTURES}
    for label, case in OVERSHOOT_PARITY_CASES.items():
        cases[f"overshoot_{label}"] = case
    return cases


PARITY_CASES = _parity_cases()

#: Reused by the non-finite-input test, again to avoid a second compilation.
NONFINITE_CASE = dict(PARITY_CASES["moderate_contrast"])
NONFINITE_CASE["F_bar"] = np.array(
    [[1.0, 0.0, 0.0], [0.0, np.nan, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
)


def _invalid_macro_j_case():
    record = load_expected("invalid_macro_j")
    inputs = record["inputs"]
    return {
        "F_bar": f_bar(record),
        "c_plus": float(inputs["c_plus"]),
        "normal_xyz": np.asarray(inputs["normal_raw_xyz"], dtype=np.float64),
        "a_seed": None,
        "law_plus": HyperElasticNeoHookeanLogJ.from_E_nu(
            E=inputs["material_plus"]["E"], nu=inputs["material_plus"]["nu"]
        ),
        "law_minus": HyperElasticNeoHookeanLogJ.from_E_nu(
            E=inputs["material_minus"]["E"], nu=inputs["material_minus"]["nu"]
        ),
    }


def _singular_k_case():
    law = singular_k_law()
    return {
        "F_bar": SINGULAR_K_CASE["stretch"] * np.eye(3),
        "c_plus": SINGULAR_K_CASE["c_plus"],
        "normal_xyz": SINGULAR_K_CASE["normal_xyz"],
        "a_seed": None,
        "law_plus": law,
        "law_minus": law,
    }


INVALID_MACRO_J_CASE = _invalid_macro_j_case()
SINGULAR_K_PARITY_CASE = _singular_k_case()


def _assert_same_state(np_res, ti_res, context: str) -> None:
    assert ti_res["converged"] == np_res.converged, context
    assert ti_res["failure_reason"] == np_res.failure_reason, context
    assert ti_res["iterations"] == np_res.iterations, context
    assert ti_res["backprojection_count"] == np_res.backprojection_count, context
    scale = max(1.0, float(np.linalg.norm(np_res.a)))
    np.testing.assert_allclose(ti_res["a"], np_res.a, rtol=RTOL, atol=ATOL * scale, err_msg=context)


@pytest.mark.unit
@pytest.mark.parametrize("name", sorted(PARITY_CASES))
def test_taichi_twin_matches_numpy_iteration_by_iteration(name: str, skip_if_no_taichi) -> None:
    """Same iterates, same projections, same answer, over every ``max_iter = k`` truncation."""
    case = PARITY_CASES[name]
    full_np = _numpy_solve(case, LocalSolverOptions())
    full_ti = _taichi_solve(case, LocalSolverOptions())
    assert full_np.converged, f"{name}: NumPy reference did not converge"

    for k in range(1, max(full_np.iterations, 1) + 1):
        options = LocalSolverOptions(max_iter=k)
        _assert_same_state(
            _numpy_solve(case, options), _taichi_solve(case, options), f"{name} k={k}"
        )

    _assert_same_state(full_np, full_ti, f"{name} converged")
    p_scale = max(1.0, float(np.max(np.abs(full_np.P_eff))))
    np.testing.assert_allclose(
        full_ti["P_eff"], full_np.P_eff, rtol=RTOL, atol=ATOL * p_scale, err_msg=name
    )
    a_scale = max(1.0, float(np.max(np.abs(full_np.A_eff_flat81))))
    np.testing.assert_allclose(
        full_ti["A_eff_flat81"],
        full_np.A_eff_flat81,
        rtol=RTOL,
        atol=ATOL * a_scale,
        err_msg=name,
    )


@pytest.mark.unit
@pytest.mark.parametrize(("label", "case", "bound"), OVERSHOOT_CASES)
def test_taichi_twin_reproduces_the_unprojected_failure(
    label: str, case: dict, bound: str, skip_if_no_taichi
) -> None:
    """With the projection off, both twins fail identically (``code 4``)."""
    parity_case = OVERSHOOT_PARITY_CASES[label]
    with pytest.warns(UserWarning, match="diagnostic/test setting"):
        options = LocalSolverOptions(selective_backprojection=False)
    np_res = _numpy_solve(parity_case, options)
    ti_res = _taichi_solve(parity_case, options)
    assert np_res.failure_reason == FINITE_LOCAL_FAILURE_REASONS["nonpositive_phase_J"]
    _assert_same_state(np_res, ti_res, f"unprojected {label}")


@pytest.mark.unit
def test_taichi_twin_rejects_a_nonpositive_macro_jacobian(skip_if_no_taichi) -> None:
    """``det F̄ ≤ 0`` is gated before the interval is ever formed, on both sides."""
    case = INVALID_MACRO_J_CASE
    np_res = _numpy_solve(case, LocalSolverOptions())
    ti_res = _taichi_solve(case, LocalSolverOptions())
    assert np_res.failure_reason == FINITE_LOCAL_FAILURE_REASONS["nonpositive_macro_J"]
    _assert_same_state(np_res, ti_res, "invalid_macro_j")


@pytest.mark.unit
def test_taichi_twin_reports_nonfinite_input(skip_if_no_taichi) -> None:
    """A NaN in ``F̄`` is reason code 5 on both sides."""
    case = NONFINITE_CASE
    np_res = _numpy_solve(case, LocalSolverOptions())
    ti_res = _taichi_solve(case, LocalSolverOptions())
    assert np_res.failure_reason == FINITE_LOCAL_FAILURE_REASONS["nonfinite_input"]
    assert ti_res["failure_reason"] == np_res.failure_reason
    assert ti_res["converged"] is False


@pytest.mark.unit
def test_taichi_twin_reports_a_singular_laminate_jacobian(skip_if_no_taichi) -> None:
    """The rank-deficient acoustic tensor is ``singular_K`` on both sides."""
    case = SINGULAR_K_PARITY_CASE
    np_res = _numpy_solve(case, LocalSolverOptions())
    ti_res = _taichi_solve(case, LocalSolverOptions())
    assert np_res.failure_reason == FINITE_LOCAL_FAILURE_REASONS["singular_K"]
    _assert_same_state(np_res, ti_res, "singular_K")


@pytest.mark.unit
def test_taichi_signature_mirrors_the_host_argument_order() -> None:
    """Leading ``(F̄, c⁺, n, a_seed, law⁺, law⁻)`` order, then the unpacked options scalars."""
    params = tuple(inspect.signature(finite_local_solve_ti).parameters)
    assert params[:6] == (
        "F_bar",
        "c_plus",
        "normal_unit",
        "a_seed",
        "law_plus",
        "law_minus",
    )
    assert set(params[6:]) == {
        "sigma0",
        "rel_tol",
        "abs_tol",
        "max_iter",
        "warm_start",
        "backproject",
    }
