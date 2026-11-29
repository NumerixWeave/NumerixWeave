"""Finite-strain Nixon: the public factory stays guarded as not ready; the direct Hencky
block is certified on one smooth, self-similar segment (no knot transitions)."""

from __future__ import annotations

import gc
import os
from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti

import ticonstit.bricks.behaviour_factory as behaviour_factory
from ticonstit.bricks.anisotropic_plasticity import (
    AssociativeAnisotropicPlasticityBlock,
)
from ticonstit.bricks.behaviour_contracts import (
    FINITE_STRAIN_BEHAVIOUR_CONTRACT,
    BehaviourCompatibility,
)
from ticonstit.bricks.behaviour_factory import build_finite_strain_behaviour
from ticonstit.bricks.hencky_anisotropic import (
    HenckyAssociativePlasticityBlock,
    isotropic_hencky_raw_voigt_matrix,
)
from ticonstit.criteria.nixon_j2j3 import NixonCriterion, NixonParams
from ticonstit.Stress_models import NixonRateHardening

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

_K = 175_000.0
_MU = 80_769.23076923077
_KNOTS = (0.0, 0.02, 0.05, 0.10, 0.20, 0.40)
_EP0 = 0.01
_SEGMENT_LOWER = _KNOTS[0]
_SEGMENT_UPPER = _KNOTS[1]
_DT = 0.25
_FD_STEP = 2.0e-7

# A deliberately low, synthetic MPa-scale resistance keeps 1e-5--1e-4 strain
# increments plastic, which makes the small-strain limit a plasticity check.
# m=0 is the exact rate-independent Nixon specialization under test.
_HARDENING_CARD = {
    "sigma0": 1.0,
    "eps0": 0.012,
    "n": 0.19,
    "m": 0.0,
    "edot0": 0.001,
}

# Golden-card interpolation at peeq=0.01, repeated at every knot: a self-similar
# anisotropic surface (the shape cannot change across knots).
_ANISO_SHAPE = {
    "a2": 0.945,
    "a3": 1.160,
    "a4": 0.865,
    "c": 0.110,
    "a1": 1.0,
    "a5": 1.17,
    "a6": 0.91,
}
_ISOTROPIC_SHAPE = {
    "a2": 1.0,
    "a3": 1.0,
    "a4": 1.0,
    "c": 0.0,
    "a1": 1.0,
    "a5": 1.0,
    "a6": 1.0,
}

_I = np.eye(3)
_SYM = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
_LOAD = np.array([[1.0, 0.35, -0.12], [0.08, -0.55, 0.24], [-0.18, 0.11, -0.25]])
_SMALL_DIR = np.array([[1.0, 0.45, -0.20], [0.45, -0.70, 0.30], [-0.20, 0.30, -0.25]])
_F_PLASTIC = _I + 5.0e-4 * _LOAD


def _rotation(axis, angle):
    axis = np.asarray(axis, dtype=float)
    axis /= np.linalg.norm(axis)
    cross = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ]
    )
    return np.cos(angle) * _I + (1.0 - np.cos(angle)) * np.outer(axis, axis) + np.sin(angle) * cross


_Q = _rotation([0.2, -0.7, 0.5], 1.1)
_R1 = _rotation([0.3, 1.0, -0.6], 0.9)
_R2 = _rotation([-0.4, 0.2, 1.0], -1.3)


class _Context:
    ti_type = ti.f64


class _Elastic:
    def raw_voigt_matrix(self):
        return isotropic_hencky_raw_voigt_matrix(_K, _MU)


class _StressModel:
    def __init__(self, hardening):
        self.elastic = _Elastic()
        self.plastic = hardening


def _params(shape):
    def repeated(value):
        return (float(value),) * len(_KNOTS)

    return NixonParams(
        peeq_knots=_KNOTS,
        a2_values=repeated(shape["a2"]),
        a3_values=repeated(shape["a3"]),
        a4_values=repeated(shape["a4"]),
        c_values=repeated(shape["c"]),
        a1=shape["a1"],
        a5=shape["a5"],
        a6=shape["a6"],
    )


def _criterion(shape):
    return NixonCriterion(
        _params(shape),
        ti.f64,
        validate_admissibility=True,
    )


def _finite_block(shape):
    return HenckyAssociativePlasticityBlock(
        model_config={
            "model": "HenckyAssociativePlasticity",
            "K": _K,
            "mu": _MU,
            "max_iter": 60,
            "rel_tol": 1.0e-12,
            "abs_tol": 1.0e-12,
        },
        criterion=_criterion(shape),
        hardening=NixonRateHardening(_HARDENING_CARD, ti.f64),
        context=_Context(),
    )


def _small_block(shape):
    hardening = NixonRateHardening(_HARDENING_CARD, ti.f64)
    return AssociativeAnisotropicPlasticityBlock(
        _StressModel(hardening),
        _criterion(shape),
        ti_type=ti.f64,
        max_iter=60,
        rel_tol=1.0e-12,
        abs_tol=1.0e-12,
    )


_F_IN = None
_FT_IN = None
_BE_IN = None
_EP_IN = None
_DRIVERS = None
_P_OUT = None
_A_OUT = None
_BE_OUT = None
_SCALARS = None
_S6_IN = None
_S6_OUT = None
_C6_OUT = None
_BLOCKS = {}
_PK1_KERNELS = {}
_SMALL_KERNELS = {}


@pytest.fixture(scope="module")
def _taichi_cpu_f64():
    """Initialize the CFG-off CPU-f64 runtime used by the certification."""

    gc.collect()
    ti.reset()
    ti.init(
        arch=ti.cpu,
        default_fp=ti.f64,
        **_TI_CACHE,
        advanced_optimization=False,
    )
    global _F_IN, _FT_IN, _BE_IN, _EP_IN, _DRIVERS
    global _P_OUT, _A_OUT, _BE_OUT, _SCALARS, _S6_IN, _S6_OUT, _C6_OUT
    _F_IN = ti.Matrix.field(3, 3, ti.f64, shape=())
    _FT_IN = ti.Matrix.field(3, 3, ti.f64, shape=())
    _BE_IN = ti.Matrix.field(3, 3, ti.f64, shape=())
    _EP_IN = ti.field(ti.f64, shape=())
    _DRIVERS = ti.field(ti.f64, shape=3)
    _P_OUT = ti.field(ti.f64, shape=(3, 3))
    _A_OUT = ti.field(ti.f64, shape=81)
    _BE_OUT = ti.field(ti.f64, shape=(3, 3))
    _SCALARS = ti.field(ti.f64, shape=16)
    _S6_IN = ti.field(ti.f64, shape=(2, 6))
    _S6_OUT = ti.field(ti.f64, shape=8)
    _C6_OUT = ti.field(ti.f64, shape=(6, 6))
    yield
    gc.collect()
    ti.reset()


def _blocks():
    if not _BLOCKS:
        _BLOCKS["anisotropic"] = _finite_block(_ANISO_SHAPE)
        _BLOCKS["isotropic"] = _finite_block(_ISOTROPIC_SHAPE)
        _BLOCKS["small"] = _small_block(_ANISO_SHAPE)
    return _BLOCKS


def _pk1_kernel(block):
    if id(block) not in _PK1_KERNELS:

        @ti.kernel
        def drive():
            # One offloaded task: a top-level call of the block entry would split its inner loops
            # into separate tasks with misaligned tensor temporaries on CUDA (#934, L497).
            for _ in range(1):
                state = block.state_type(
                    F=_F_IN[None],
                    F_t=_FT_IN[None],
                    be_t=_BE_IN[None],
                    ep_t=_EP_IN[None],
                    dt=_DRIVERS[0],
                    temperature=_DRIVERS[1],
                    yield_scale=_DRIVERS[2],
                )
                (
                    P,
                    dPdF,
                    be,
                    ep,
                    tau,
                    dgamma,
                    iterations,
                    converged,
                    plastic,
                ) = block.eval_pk1_state_diagnostics(state, 0.0)
                for i, j in ti.ndrange(3, 3):
                    _P_OUT[i, j] = P[i, j]
                    _BE_OUT[i, j] = be[i, j]
                for index in range(81):
                    _A_OUT[index] = dPdF[index]
                _SCALARS[0] = ep
                _SCALARS[1] = dgamma
                _SCALARS[2] = iterations
                _SCALARS[3] = 1.0 if converged else 0.0
                _SCALARS[4] = 1.0 if plastic else 0.0
                for index in ti.static(range(6)):
                    i, j = ti.static(_SYM[index])
                    _SCALARS[5 + index] = tau[i, j]

        _PK1_KERNELS[id(block)] = drive
    return _PK1_KERNELS[id(block)]


def _small_kernel(block):
    if id(block) not in _SMALL_KERNELS:

        @ti.kernel
        def drive():
            sigma_n = ti.Vector([_S6_IN[0, i] for i in ti.static(range(6))])
            delta_eps = ti.Vector([_S6_IN[1, i] for i in ti.static(range(6))])
            (
                stress,
                peeq,
                _edot,
                _q,
                _j2,
                _dlam,
                _work,
                _iterations,
                _substeps,
                converged,
                tangent,
            ) = block.update_with_tangent(
                sigma_n,
                delta_eps,
                _EP0,
                _DT,
                300.0,
                1.0,
                0.0,
            )
            for i in ti.static(range(6)):
                _S6_OUT[i] = stress[i]
                for j in ti.static(range(6)):
                    _C6_OUT[i, j] = tangent[i, j]
            _S6_OUT[6] = peeq
            _S6_OUT[7] = 1.0 if converged else 0.0

        _SMALL_KERNELS[id(block)] = drive
    return _SMALL_KERNELS[id(block)]


def _v2t(values):
    tensor = np.zeros((3, 3))
    for value, (i, j) in zip(values, _SYM, strict=True):
        tensor[i, j] = value
        tensor[j, i] = value
    return tensor


def _t2v(tensor):
    return np.asarray([tensor[i, j] for i, j in _SYM])


def _rel_inf(observed, expected):
    scale = max(float(np.max(np.abs(expected))), 1.0e-300)
    return float(np.max(np.abs(observed - expected)) / scale)


def _assert_smooth_segment(result):
    assert result["converged"]
    assert result["plastic"]
    assert result["dgamma"] > 0.0
    assert _SEGMENT_LOWER < _EP0 < result["ep"] < _SEGMENT_UPPER
    assert result["ep"] - _EP0 < 0.25 * (_SEGMENT_UPPER - _EP0)
    assert np.isfinite(result["P"]).all()
    assert np.isfinite(result["A"]).all()
    assert np.isfinite(result["be"]).all()
    assert np.isfinite(result["tau"]).all()


def _run(block, F, *, F_t=_I, be_t=_I, ep_t=_EP0, dt=_DT):
    _F_IN[None] = F
    _FT_IN[None] = F_t
    _BE_IN[None] = be_t
    _EP_IN[None] = ep_t
    _DRIVERS[0] = dt
    _DRIVERS[1] = 300.0
    _DRIVERS[2] = 1.0
    _pk1_kernel(block)()
    scalars = _SCALARS.to_numpy()
    return {
        "P": _P_OUT.to_numpy(),
        "A": _A_OUT.to_numpy().reshape(3, 3, 3, 3),
        "be": _BE_OUT.to_numpy(),
        "ep": float(scalars[0]),
        "dgamma": float(scalars[1]),
        "iterations": round(scalars[2]),
        "converged": scalars[3] == 1.0,
        "plastic": scalars[4] == 1.0,
        "tau": _v2t(scalars[5:11]),
    }


def _run_small(block, delta_eps):
    for index in range(6):
        _S6_IN[0, index] = 0.0
        _S6_IN[1, index] = float(delta_eps[index])
    _small_kernel(block)()
    values = _S6_OUT.to_numpy()
    return {
        "stress": values[:6].copy(),
        "ep": float(values[6]),
        "converged": values[7] == 1.0,
        "tangent": _C6_OUT.to_numpy(),
    }


def _history_fixed_fd(block, F):
    derivative = np.zeros((3, 3, 3, 3))
    step = _FD_STEP * max(float(np.max(np.abs(F))), 1.0)
    for k in range(3):
        for l in range(3):
            plus = F.copy()
            minus = F.copy()
            plus[k, l] += step
            minus[k, l] -= step
            upper = _run(block, plus)
            lower = _run(block, minus)
            _assert_smooth_segment(upper)
            _assert_smooth_segment(lower)
            derivative[:, :, k, l] = (upper["P"] - lower["P"]) / (2.0 * step)
    return derivative


def _symmetric_voigt_operator(A4):
    matrix = np.zeros((6, 6))
    for row, (i, j) in enumerate(_SYM):
        for column, (k, l) in enumerate(_SYM):
            matrix[row, column] = A4[i, j, k, l] if k == l else A4[i, j, k, l] + A4[i, j, l, k]
    return matrix


@pytest.mark.slow
@pytest.mark.usefixtures("_taichi_cpu_f64")
class TestFiniteStrainNixonSmoothSegment:
    """Committed states stay strictly inside the first segment ``(0, 0.02)``."""

    def test_rate_independent_control_is_invariant_to_dt(self):
        """With m=0 stress, state, multiplier and tangent are invariant to dt."""
        block = _blocks()["anisotropic"]
        results = [_run(block, _F_PLASTIC, dt=dt) for dt in (1.0e-4, _DT, 100.0)]
        for result in results:
            _assert_smooth_segment(result)
        reference = results[1]
        for result in results:
            for key in ("P", "A", "be", "tau"):
                assert _rel_inf(result[key], reference[key]) < 2.0e-10, key
            assert abs(result["ep"] - reference["ep"]) < 2.0e-12
            assert abs(result["dgamma"] - reference["dgamma"]) < 2.0e-12

    def test_pk1_r4_tangent_matches_history_fixed_finite_difference(self):
        """All 81 dP_ij/dF_kl entries match a history-fixed central FD; the transposed pair does not."""
        block = _blocks()["anisotropic"]
        result = _run(block, _F_PLASTIC)
        _assert_smooth_segment(result)
        finite_difference = _history_fixed_fd(block, _F_PLASTIC)
        error = _rel_inf(result["A"], finite_difference)
        wrong_first_pair = _rel_inf(
            np.einsum("jikl->ijkl", result["A"]),
            finite_difference,
        )
        assert error < 5.0e-4, error
        # At this near-identity F the first-pair asymmetry is modest in absolute
        # terms, but the wrong convention remains more than three orders of
        # magnitude farther from the FD reference than the production tangent.
        assert wrong_first_pair > max(1.0e-5, 1.0e3 * error)

    def test_objectivity_for_isotropic_nixon_reduction(self):
        """The isotropic Nixon reduction obeys the rigid-rotation identities for tau, be, P and dP/dF."""
        block = _blocks()["isotropic"]
        plain = _run(block, _F_PLASTIC)
        rotated = _run(block, _Q @ _F_PLASTIC, F_t=_Q, be_t=_Q @ _I @ _Q.T)
        _assert_smooth_segment(plain)
        _assert_smooth_segment(rotated)
        assert np.max(np.abs(_Q @ plain["tau"] @ _Q.T - plain["tau"])) > 1.0e-3
        assert _rel_inf(rotated["tau"], _Q @ plain["tau"] @ _Q.T) < 2.0e-9
        assert _rel_inf(rotated["be"], _Q @ plain["be"] @ _Q.T) < 2.0e-9
        assert _rel_inf(rotated["P"], _Q @ plain["P"]) < 2.0e-9
        expected_A = np.einsum("im,kn,mjnl->ijkl", _Q, _Q, plain["A"])
        # Nixon's stress Hessian is numerical; its bounded FD noise enters the
        # algorithmic tangent while the stress/state identities remain tighter.
        assert _rel_inf(rotated["A"], expected_A) < 1.0e-7
        assert abs(rotated["ep"] - plain["ep"]) < 2.0e-11
        assert abs(rotated["dgamma"] - plain["dgamma"]) < 2.0e-11

    def test_external_material_orientation_protocol(self):
        """Material-frame pull-back/push-forward is covariant, orientation-sensitive, and stateless in the criterion."""
        block = _blocks()["anisotropic"]
        assert not any(
            hasattr(block.criterion, name)
            for name in ("R", "rotation", "orientation", "material_frame")
        )
        global_results = []
        probe = 1.0e-4 * _SMALL_DIR
        for rotation in (_R1, _R2):
            F_material = rotation.T @ _F_PLASTIC @ rotation
            material = _run(block, F_material)
            _assert_smooth_segment(material)
            P_global = rotation @ material["P"] @ rotation.T
            tau_global = rotation @ material["tau"] @ rotation.T
            A_global = np.einsum(
                "im,jn,ko,lp,mnop->ijkl",
                rotation,
                rotation,
                rotation,
                rotation,
                material["A"],
            )
            probe_material = rotation.T @ probe @ rotation
            material_action = np.einsum("ijkl,kl->ij", material["A"], probe_material)
            global_action = np.einsum("ijkl,kl->ij", A_global, probe)
            assert (
                _rel_inf(
                    global_action,
                    rotation @ material_action @ rotation.T,
                )
                < 2.0e-12
            )
            assert np.isclose(
                np.einsum("ij,ij->", P_global, probe),
                np.einsum("ij,ij->", material["P"], probe_material),
                rtol=2.0e-12,
                atol=2.0e-12,
            )
            global_results.append((P_global, tau_global))
        assert _rel_inf(global_results[0][0], global_results[1][0]) > 1.0e-3
        assert _rel_inf(global_results[0][1], global_results[1][1]) > 1.0e-3

    def test_small_strain_limit_matches_additive_nixon_block(self):
        """Finite and additive Nixon updates converge at first order as the strain shrinks."""
        finite = _blocks()["anisotropic"]
        small = _blocks()["small"]
        errors = {}
        for magnitude in (1.0e-4, 1.0e-5):
            eps = magnitude * _SMALL_DIR
            finite_result = _run(finite, _I + eps)
            small_result = _run_small(small, _t2v(eps))
            _assert_smooth_segment(finite_result)
            assert small_result["converged"]
            assert _EP0 < small_result["ep"] < _SEGMENT_UPPER
            assert small_result["ep"] - _EP0 < 0.25 * (_SEGMENT_UPPER - _EP0)

            elastic_scale = 2.0 * _MU * float(np.max(np.abs(eps)))
            stress_error = (
                np.max(np.abs(_t2v(finite_result["tau"]) - small_result["stress"])) / elastic_scale
            )
            tangent_error = _rel_inf(
                _symmetric_voigt_operator(finite_result["A"]),
                small_result["tangent"],
            )
            errors[magnitude] = (float(stress_error), tangent_error)
            assert abs(finite_result["ep"] - small_result["ep"]) < 2.0e-8

        assert errors[1.0e-4][0] < 2.0e-3
        assert errors[1.0e-5][0] < 2.0e-4
        assert 4.0 < errors[1.0e-4][0] / errors[1.0e-5][0] < 25.0
        assert errors[1.0e-4][1] < 2.0e-2
        assert errors[1.0e-5][1] < 2.0e-3
        assert 2.0 < errors[1.0e-4][1] / errors[1.0e-5][1] < 40.0


# Public factory guard (host side, no kernels).
class _GuardContext:
    ti_type = object()


class _SentinelFiniteStrainBehaviour:
    compatibility = BehaviourCompatibility(
        criteria=frozenset({"j2", "hill48", "yld2004_18p", "yld2011_27p"}),
        requires_hardening=True,
        requires_stress_model=False,
    )

    def __init__(self, *, model_config, criterion, hardening, context):
        self.arguments = (model_config, criterion, hardening, context)


def _build_guarded(criterion):
    return build_finite_strain_behaviour(
        {"model": "HenckyAssociativePlasticity", "K": 1.0, "mu": 0.5},
        criterion=criterion,
        hardening=object(),
        context=_GuardContext(),
    )


@pytest.mark.parametrize(
    "criterion",
    [
        {"model": "nixon_j2j3"},
        SimpleNamespace(model="nixon_j2j3"),
        SimpleNamespace(name="NIXON_J2J3"),
    ],
)
def test_finite_strain_nixon_is_explicitly_not_ready(criterion):
    with pytest.raises(NotImplementedError, match="not ready") as caught:
        _build_guarded(criterion)
    assert "nixon_j2j3" in str(caught.value).lower()


def test_nixon_guard_runs_before_registry_or_construction(monkeypatch):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("finite-strain Nixon reached materialization")

    monkeypatch.setattr(behaviour_factory, "_registered_behaviour", forbidden)
    monkeypatch.setattr(behaviour_factory, "_construct", forbidden)
    with pytest.raises(NotImplementedError, match="not ready"):
        _build_guarded({"model": "nixon_j2j3"})


@pytest.mark.parametrize("criterion_name", ["j2", "hill48", "yld2004_18p", "yld2011_27p"])
def test_supported_finite_strain_criteria_still_reach_factory(monkeypatch, criterion_name):
    calls = []

    def resolve(name, contract):
        calls.append((name, contract))
        return SimpleNamespace(cls=_SentinelFiniteStrainBehaviour)

    monkeypatch.setattr(behaviour_factory, "_registered_behaviour", resolve)
    criterion = {"model": criterion_name}
    hardening = object()
    context = object()
    model_config = {"model": "Sentinel"}
    result = build_finite_strain_behaviour(
        model_config,
        criterion=criterion,
        hardening=hardening,
        context=context,
    )
    assert isinstance(result, _SentinelFiniteStrainBehaviour)
    assert result.arguments == (model_config, criterion, hardening, context)
    assert calls == [("Sentinel", FINITE_STRAIN_BEHAVIOUR_CONTRACT)]
