"""EVP behaviour/criterion selection through ``build_material`` and the real brick registry."""

import gc
import os

import numpy as np
import pytest
import taichi as ti

from ticonstit import registry
from ticonstit.bricks.anisotropic_plasticity import (
    AssociativeAnisotropicPlasticityBlock,
)
from ticonstit.bricks.behaviour_contracts import FINITE_STRAIN_BEHAVIOUR_CONTRACT
from ticonstit.bricks.behaviour_factory import (
    DEFAULT_EVP_BEHAVIOUR_BY_CRITERION,
    build_evp_behaviour,
    infer_evp_behaviour_name,
)
from ticonstit.bricks.j2_behaviour import J2RadialReturnBehaviour
from ticonstit.criteria import CRITERION_DEVICE_CONTRACT, validate_parameter_mapping
from ticonstit.EVP_Uni import constitutive_model as EVPConstitutiveModel
from ticonstit.EVP_Uni import make_stress_update_input
from ticonstit.Mat_Obj_builder import (
    _detect_family,
    build_material,
    build_material_objects,
    build_materials,
    list_families,
)

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}


@pytest.fixture(scope="module", autouse=True)
def taichi_env():
    """Single module-scoped Taichi init (arm64-safe: no mid-test re-init)."""
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)
    yield
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)


@pytest.fixture(autouse=True)
def _isolate_law_registry():
    snapshot = registry.snapshot_registry_for_tests()
    yield
    registry.restore_registry_for_tests(snapshot)


def _voce_material(material_id="voce"):
    return {
        "id": material_id,
        "type": "VoceHardening",
        "Elastic": {"E": 210.0e9, "nu": 0.3, "rho": 7800.0, "model": "isotropic"},
        "Plastic": {
            "sigma0": 400.0e6,
            "Q_inf": 200.0e6,
            "b": 10.0,
            "m": 0.0,
            "edot0": 1.0,
            "alpha": 0.0,
            "T_ref": 293.0,
        },
        "Thermal": {
            "thermal_expansion": 0.0,
            "specific_heat": 460.0,
            "QT_factor": 0.0,
        },
    }


def _expected_bulk_shear(elastic):
    E = float(elastic["E"])
    nu = float(elastic["nu"])
    K = E / (3.0 * (1.0 - 2.0 * nu))
    G = E / (2.0 * (1.0 + nu))
    return K, G


# One Stress_Update step whose strain increment engages the plastic branch.


@ti.kernel
def _run_stress_update_into(
    model: ti.template(),
    out_stress: ti.types.ndarray(dtype=ti.f64, ndim=1),
    out_scalars: ti.types.ndarray(dtype=ti.f64, ndim=1),
):
    D = ti.Vector([0.01, -0.003, -0.003, 0.0, 0.0, 0.0], ti.f64)
    stress = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], ti.f64)
    inp = make_stress_update_input(D, stress, 0.0, 293.0, 1.0)
    out = model.Stress_Update(inp)
    for i in ti.static(range(6)):
        out_stress[i] = out.stress[i]
    out_scalars[0] = out.peeq
    out_scalars[1] = ti.cast(out.converged, ti.f64)


def _run_model(model):
    """Drive one ``Stress_Update`` step and return ``(stress, peeq, converged)``."""
    stress = np.empty(6, dtype=np.float64)
    scalars = np.empty(2, dtype=np.float64)
    _run_stress_update_into(model, stress, scalars)
    return stress, float(scalars[0]), float(scalars[1])


# Structurally complete criterion/stress-model carriers, so the real
# AssociativeAnisotropicPlasticityBlock can be constructed through the registry.
_C_RAW = np.array(
    [
        [220.0, 65.0, 55.0, 0.0, 0.0, 0.0],
        [65.0, 195.0, 45.0, 0.0, 0.0, 0.0],
        [55.0, 45.0, 175.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 82.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 106.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 134.0],
    ],
    dtype=np.float64,
)


class _ElasticCarrier:
    def raw_voigt_matrix(self):
        return _C_RAW.copy()


class _HardeningCarrier:
    @ti.func
    def eval_components(self, peeq, edot, temperature, yield_scale):
        return 1.0e9, 1.0, 1.0, 0.0, 0.0, 0.0

    @ti.func
    def static_yield(self, peeq, temperature, yield_scale):
        return 1.0e9, 0.0

    @ti.func
    def get_dR(self, peeq, yield_scale=1.0):
        return 0.0

    @ti.func
    def get_dH(self, edot):
        return 0.0

    @ti.func
    def get_dQ(self, temperature):
        return 0.0


class _StressModel:
    def __init__(self):
        self.elastic = _ElasticCarrier()
        self.plastic = _HardeningCarrier()


class _AnisotropicCriterion:
    pressure_insensitive = True
    homogeneous_degree = 1
    associative = True
    evolving = False
    asymmetric = False
    sigma_ref = 1.0
    device_contract = CRITERION_DEVICE_CONTRACT
    name = "hill48"

    def validate_params(self, params: dict) -> None:
        validate_parameter_mapping(params)

    def make_param_type(self, ti_type):
        return ti_type

    @ti.func
    def value(self, sigma, peeq, params):
        return ti.sqrt(
            (sigma[0] - sigma[1]) ** 2
            + 1.7 * (sigma[1] - sigma[2]) ** 2
            + 0.45 * (sigma[2] - sigma[0]) ** 2
            + params * (2.2 * sigma[3] ** 2 + 3.4 * sigma[4] ** 2 + 4.6 * sigma[5] ** 2)
        )

    @ti.func
    def value_grad(self, sigma, peeq, params):
        q = self.value(sigma, peeq, params)
        zero = sigma - sigma
        return q, zero, q - q

    @ti.func
    def value_grad_hess(self, sigma, peeq, params):
        q = self.value(sigma, peeq, params)
        zero = sigma - sigma
        return q, zero, zero.outer_product(zero), q - q, zero


class _Hill48Criterion(_AnisotropicCriterion):
    name = "hill48"


class _Yld2004_18pCriterion(_AnisotropicCriterion):
    name = "yld2004_18p"


class _Yld2011_27pCriterion(_AnisotropicCriterion):
    name = "yld2011_27p"


class _NixonJ2J3Criterion(_AnisotropicCriterion):
    name = "nixon_j2j3"


_ANISOTROPIC_CRITERION_BY_NAME = {
    "hill48": _Hill48Criterion,
    "yld2004_18p": _Yld2004_18pCriterion,
    "yld2011_27p": _Yld2011_27pCriterion,
    "nixon_j2j3": _NixonJ2J3Criterion,
}

_STRESS_MODEL = _StressModel()
_J2_STRESS_MODEL = _HardeningCarrier()

_EXPECTED_CLASS_BY_CRITERION = {
    "j2": J2RadialReturnBehaviour,
    "hill48": AssociativeAnisotropicPlasticityBlock,
    "yld2004_18p": AssociativeAnisotropicPlasticityBlock,
    "yld2011_27p": AssociativeAnisotropicPlasticityBlock,
    "nixon_j2j3": AssociativeAnisotropicPlasticityBlock,
}


class _FactoryContext:
    ti_type = ti.f64


def _criterion_for(criterion_name: str):
    if criterion_name == "j2":
        return {"model": "j2"}
    return _ANISOTROPIC_CRITERION_BY_NAME[criterion_name]()


def _stress_model_for(criterion_name: str):
    return _J2_STRESS_MODEL if criterion_name == "j2" else _STRESS_MODEL


class TestEVPDispatchComposition:
    def test_behaviour_and_criterion_blocks_do_not_alter_family_inference(self):
        families_before = list_families()
        for criterion_name in (None, "j2", "hill48", "yld2004_18p", "yld2011_27p", "nixon_j2j3"):
            material = _voce_material(f"family_{criterion_name}")
            if criterion_name is not None:
                material["Criterion"] = {"model": criterion_name}
            assert _detect_family(material) == "evp"
            assert isinstance(build_material(material), EVPConstitutiveModel)
        with_behaviour = _voce_material("family_with_behaviour")
        with_behaviour["Behaviour"] = {"model": "AssociativeAnisotropicPlasticity"}
        with_behaviour["Criterion"] = {"model": "hill48"}
        assert _detect_family(with_behaviour) == "evp"
        assert isinstance(build_material(with_behaviour), EVPConstitutiveModel)
        assert list_families() == families_before == ["cohesive", "evp", "gtn", "hyperelastic"]

    def test_missing_behaviour_with_yld2011_criterion_resolves_anisotropic_through_build_material(
        self,
    ):
        material = _voce_material("yld2011_no_behaviour")
        material["Criterion"] = {"model": "yld2011_27p"}

        assert infer_evp_behaviour_name(material) == "AssociativeAnisotropicPlasticity"
        assert (
            registry.get("brick", "AssociativeAnisotropicPlasticity").cls
            is AssociativeAnisotropicPlasticityBlock
        )

        # build_material still returns the EVP_Uni model; it does not compose the
        # resolved brick into the returned object.
        model = build_material(material)
        assert isinstance(model, EVPConstitutiveModel)
        assert not isinstance(model, AssociativeAnisotropicPlasticityBlock)

        baseline = build_material(_voce_material("yld2011_baseline_no_criterion"))
        assert model.StressModel.elastic.K == baseline.StressModel.elastic.K
        assert model.StressModel.elastic.mu == baseline.StressModel.elastic.mu

    def test_explicit_incompatible_behaviour_criterion_raises_precise_valueerror_through_build_material(
        self,
    ):
        material = _voce_material("incompatible_yld2011")
        material["Behaviour"] = {"model": "J2RadialReturn"}
        material["Criterion"] = {"model": "yld2011_27p"}

        families_before = list_families()
        brick_laws_before = registry.list_laws("brick")

        with pytest.raises(ValueError, match=r"J2RadialReturn.*not compatible.*yld2011_27p"):
            build_material(material)

        assert list_families() == families_before
        assert registry.list_laws("brick") == brick_laws_before

    def test_associative_anisotropic_plasticity_rejects_incompatible_criterion(self):
        material = {
            "Behaviour": {"model": "AssociativeAnisotropicPlasticity"},
            "Criterion": {"model": "tresca"},
        }
        with pytest.raises(ValueError, match="AssociativeAnisotropicPlasticity") as excinfo:
            build_evp_behaviour(
                material,
                stress_model=_STRESS_MODEL,
                criterion={"model": "tresca"},
                context=_FactoryContext(),
            )
        assert "tresca" in str(excinfo.value)

    def test_wrong_brick_contract_registered_for_evp_family_rejected_before_construction(
        self,
    ):
        class _WrongContractBrick:
            def __init__(self, **kwargs):
                raise AssertionError("construction must not be reached")

        registry.register(
            registry.LawSpec(
                name="WrongContractProbe",
                kind="brick",
                cls=_WrongContractBrick,
                contract=FINITE_STRAIN_BEHAVIOUR_CONTRACT,
            )
        )
        material = _voce_material("wrong_contract_probe")
        material["Behaviour"] = {"model": "WrongContractProbe"}

        with pytest.raises(
            ValueError,
            match=(
                r"WrongContractProbe.*contract 'FiniteStrainBehaviour_v1'; "
                r"expected 'EVPBehaviour_v1'"
            ),
        ):
            build_material(material)

    def test_build_material_build_materials_and_shim_produce_equivalent_composition_for_explicit_behaviour(
        self,
    ):
        material = _voce_material("shim_equivalence_hill")
        material["Behaviour"] = {"model": "AssociativeAnisotropicPlasticity"}
        material["Criterion"] = {"model": "hill48"}
        assert infer_evp_behaviour_name(material) == "AssociativeAnisotropicPlasticity"

        direct = build_material(material)
        via_plural = build_materials([material])[material["id"]]
        via_shim = build_material_objects([material])[material["id"]]

        expected_K, expected_G = _expected_bulk_shear(material["Elastic"])
        for obj in (direct, via_plural, via_shim):
            assert type(obj) is EVPConstitutiveModel
            assert pytest.approx(expected_K, rel=1e-12) == obj.StressModel.elastic.K
            assert obj.StressModel.elastic.mu == pytest.approx(expected_G, rel=1e-12)
        assert (
            direct.StressModel.elastic.K
            == via_plural.StressModel.elastic.K
            == via_shim.StressModel.elastic.K
        )

    def test_full_default_evp_dispatch_table_resolves_real_shipping_bricks(self):
        assert set(DEFAULT_EVP_BEHAVIOUR_BY_CRITERION) == set(_EXPECTED_CLASS_BY_CRITERION)
        for criterion_name, behaviour_name in DEFAULT_EVP_BEHAVIOUR_BY_CRITERION.items():
            material = {"Criterion": {"model": criterion_name}}
            assert infer_evp_behaviour_name(material) == behaviour_name
            assert (
                registry.get("brick", behaviour_name).cls
                is (_EXPECTED_CLASS_BY_CRITERION[criterion_name])
            )
            built = build_evp_behaviour(
                material,
                stress_model=_stress_model_for(criterion_name),
                criterion=_criterion_for(criterion_name),
                context=_FactoryContext(),
            )
            assert type(built) is _EXPECTED_CLASS_BY_CRITERION[criterion_name]

    def test_composed_default_and_explicit_behaviours_execute_and_match_expected_numeric_path(
        self,
    ):
        """Omitted, explicit-J2 and Yld2011 criteria all run the same J2 EVP update."""
        omitted = _voce_material("execute_omitted")
        explicit_j2 = _voce_material("execute_explicit_j2")
        explicit_j2["Criterion"] = {"model": "j2"}
        non_default = _voce_material("execute_yld2011")
        non_default["Criterion"] = {"model": "yld2011_27p"}
        assert infer_evp_behaviour_name(omitted) == "J2RadialReturn"
        assert infer_evp_behaviour_name(explicit_j2) == "J2RadialReturn"

        results = {}
        for key, material in (
            ("omitted", omitted),
            ("explicit_j2", explicit_j2),
            ("non_default", non_default),
        ):
            stress, peeq, converged = _run_model(build_material(material))
            assert converged == 1.0
            assert np.all(np.isfinite(stress))
            assert peeq > 0.0  # genuinely engaged the plastic branch
            results[key] = (stress, peeq)

        np.testing.assert_array_equal(results["omitted"][0], results["explicit_j2"][0])
        np.testing.assert_array_equal(results["omitted"][0], results["non_default"][0])
        assert results["omitted"][1] == results["explicit_j2"][1] == results["non_default"][1]
