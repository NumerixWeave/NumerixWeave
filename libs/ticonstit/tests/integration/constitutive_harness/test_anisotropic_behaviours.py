"""``build_evp_behaviour`` through the real brick registry: dispatch, rejection and execution."""

import numpy as np
import pytest
import taichi as ti
from _helpers.anisotropic_behaviour_helpers import (
    _C_RAW,
    _MU,
    _LinearHardening,
    _StressModel,
)
from constitutive_harness.harness import MaterialPointDriver
from constitutive_harness.taichi_behaviour_adapter import TaichiBehaviourAdapter

from ticonstit import registry
from ticonstit.bricks.anisotropic_plasticity import (
    AssociativeAnisotropicPlasticityBlock,
)
from ticonstit.bricks.behaviour_contracts import FINITE_STRAIN_BEHAVIOUR_CONTRACT
from ticonstit.bricks.behaviour_factory import build_evp_behaviour
from ticonstit.bricks.j2_behaviour import J2RadialReturnBehaviour
from ticonstit.criteria import Hill48Criterion, J2Criterion
from ticonstit.registry import LawSpec

_ANISO_HILL = (0.7, 0.45, 0.6, 1.4, 1.2, 1.6)


class _FactoryContext:
    ti_type = ti.f64


@pytest.fixture(autouse=True)
def _isolate_law_registry():
    """Snapshot/restore ``ticonstit.registry`` around every test."""
    snapshot = registry.snapshot_registry_for_tests()
    yield
    registry.restore_registry_for_tests(snapshot)


@ti.kernel
def _drive_j2_step(
    behaviour: ti.template(),
    sigma_n: ti.types.ndarray(dtype=ti.f64, ndim=1),
    delta_eps: ti.types.ndarray(dtype=ti.f64, ndim=1),
    peeq_n: ti.f64,
    stress_out: ti.types.ndarray(dtype=ti.f64, ndim=1),
    tangent_out: ti.types.ndarray(dtype=ti.f64, ndim=2),
    scalars_out: ti.types.ndarray(dtype=ti.f64, ndim=1),
):
    sigma = ti.Vector([sigma_n[i] for i in ti.static(range(6))])
    deps = ti.Vector([delta_eps[i] for i in ti.static(range(6))])
    C = ti.Matrix([[_C_RAW[i, j] for j in range(6)] for i in range(6)])
    dl, stress, peeq, tangent, ok = behaviour.update_with_tangent(
        sigma, deps, peeq_n, 1.0, 300.0, 1.0, C, _MU
    )
    for i in ti.static(range(6)):
        stress_out[i] = stress[i]
        for j in ti.static(range(6)):
            tangent_out[i, j] = tangent[i, j]
    scalars_out[0] = dl
    scalars_out[1] = peeq
    scalars_out[2] = 1.0 if ok else 0.0


def _run_j2_direct(behaviour, *, sigma_n, delta_eps, peeq_n):
    stress = np.empty(6, dtype=np.float64)
    tangent = np.empty((6, 6), dtype=np.float64)
    scalars = np.empty(3, dtype=np.float64)
    _drive_j2_step(
        behaviour,
        np.asarray(sigma_n, dtype=np.float64),
        np.asarray(delta_eps, dtype=np.float64),
        peeq_n,
        stress,
        tangent,
        scalars,
    )
    return stress, tangent, scalars[0], scalars[1], bool(scalars[2])


class TestDirectBehaviourDispatch:
    """Real-registry ``build_evp_behaviour`` dispatch and rejection."""

    def test_missing_behaviour_with_hill48_criterion_resolves_anisotropic_via_real_registry(
        self,
    ):
        hardening = _LinearHardening(modulus=35.0)
        behaviour = build_evp_behaviour(
            {"Criterion": {"model": "hill48"}},
            stress_model=_StressModel(hardening),
            criterion=Hill48Criterion(_ANISO_HILL),
            context=_FactoryContext(),
        )
        assert isinstance(behaviour, AssociativeAnisotropicPlasticityBlock)
        assert type(behaviour) is registry.get("brick", "AssociativeAnisotropicPlasticity").cls

    def test_explicit_j2_with_yld2004_criterion_raises_before_construction(self):
        material = {
            "Behaviour": {"model": "J2RadialReturn"},
            "Criterion": {"model": "yld2004_18p"},
        }
        with pytest.raises(ValueError, match=r"J2RadialReturn.*not compatible.*yld2004_18p"):
            build_evp_behaviour(
                material,
                stress_model=_LinearHardening(modulus=35.0),
                criterion={"model": "yld2004_18p"},
                context=_FactoryContext(),
            )

    def test_wrong_brick_contract_rejected_before_construction_via_real_registry(
        self,
    ):
        """The constructor raises if reached, so rejection must happen before construction."""

        class _WrongContractBrick:
            def __init__(self, **kwargs):
                raise AssertionError("construction must not be reached")

        registry.register(
            LawSpec(
                name="HarnessWrongContractProbe",
                kind="brick",
                cls=_WrongContractBrick,
                contract=FINITE_STRAIN_BEHAVIOUR_CONTRACT,
            )
        )
        material = {"Behaviour": {"model": "HarnessWrongContractProbe"}}

        with pytest.raises(
            ValueError,
            match=(
                r"HarnessWrongContractProbe.*contract "
                r"'FiniteStrainBehaviour_v1'; expected 'EVPBehaviour_v1'"
            ),
        ):
            build_evp_behaviour(
                material,
                stress_model=_LinearHardening(modulus=35.0),
                criterion=J2Criterion(),
                context=_FactoryContext(),
            )


class TestDirectBehaviourExecution:
    """Both shipping bricks resolved through ``build_evp_behaviour`` execute a plastic step."""

    def test_default_j2_behaviour_executes_and_engages_plastic_branch(self):
        hardening = _LinearHardening(modulus=35.0)
        behaviour = build_evp_behaviour(
            {},
            stress_model=hardening,
            criterion=J2Criterion(),
            context=_FactoryContext(),
        )
        sigma_n = [10.0, -3.0, 1.0, 2.0, -1.0, 4.0]
        stress, tangent, dlam, peeq, ok = _run_j2_direct(
            behaviour,
            sigma_n=sigma_n,
            delta_eps=[0.9, -0.35, -0.1, 0.12, -0.07, 0.16],
            peeq_n=0.08,
        )
        assert isinstance(behaviour, J2RadialReturnBehaviour)
        assert type(behaviour) is registry.get("brick", "J2RadialReturn").cls
        assert ok
        assert np.all(np.isfinite(stress))
        assert np.all(np.isfinite(tangent))
        assert dlam > 0.0  # genuinely plastic, not a no-op passthrough
        assert peeq > 0.08
        assert not np.allclose(stress, sigma_n)

    def test_explicit_anisotropic_behaviour_executes_and_engages_plastic_branch(self):
        hardening = _LinearHardening(modulus=35.0)
        behaviour = build_evp_behaviour(
            {
                "Behaviour": {"model": "AssociativeAnisotropicPlasticity"},
                "Criterion": {"model": "hill48"},
            },
            stress_model=_StressModel(hardening),
            criterion=Hill48Criterion(_ANISO_HILL),
            context=_FactoryContext(),
        )
        assert type(behaviour) is registry.get("brick", "AssociativeAnisotropicPlasticity").cls
        adapter = TaichiBehaviourAdapter(behaviour, criterion_params=1.0, temperature=300.0)
        state0 = adapter.initial_state()
        path = np.array([[0.9, -0.35, -0.1, 0.12, -0.07, 0.16]])

        result = MaterialPointDriver(adapter, dt=1.0).run(path, state0=state0)

        assert np.all(np.isfinite(result.sigma_history))
        assert result.iv_history["peeq"][-1] > 0.0  # genuinely plastic
        assert not np.allclose(result.sigma_history[-1], np.zeros(6))
