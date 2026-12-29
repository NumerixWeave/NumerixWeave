"""MaterialFactory turns validated MaterialConfig entries into ticonstit objects keyed by
material id, routing bulk, hyperelastic and cohesive materials to their builders."""

import gc
import os
import warnings
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import taichi as ti
from pydantic import ValidationError

from ticonstit.Cohesive import CohesiveLaw
from ticonstit.HyperElastic import HyperElasticNeoHookean, StVenantKirchhoff
from ticonstit.LogStrainJ2 import LogStrainJ2
from tifem.Sim_managers.config.schema import (
    CohesiveParams,
    ElasticParams,
    EOSParams,
    JohnsonCookParams,
    MaterialConfig,
    PFModelParams,
    PFParams,
    ThermalMaterialParams,
)
from tifem.Sim_managers.factories.material_factory import (
    MaterialFactory,
    _material_config_to_dict,
    gtn_material_options,
)

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}


@pytest.fixture(scope="module")
def taichi_env():
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    yield
    gc.collect()  # see lesson L507
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)


@pytest.fixture
def elastic_material():
    return MaterialConfig(
        id=0,
        regions=[1],
        type="Elastic",
        Elastic=ElasticParams(E=210000.0, nu=0.3, rho=7850.0),
    )


@pytest.fixture
def johnson_cook_material():
    return MaterialConfig(
        id=0,
        regions=[1],
        type="JohnsonCook",
        Elastic=ElasticParams(E=210000.0, nu=0.3, rho=7850.0),
        Plastic=JohnsonCookParams(
            A=350.0,
            B=525.0,
            n=0.45,
            C=0.015,
            m=1.1,
            edot0=1.0,
            T_ref=293.15,
            T_melt=1793.15,
        ),
        Thermal=ThermalMaterialParams(
            thermal_expansion=1.2e-5,
            specific_heat=460.0,
            QT_factor=0.9,
        ),
    )


@pytest.fixture
def pff_material():
    return MaterialConfig(
        id=1,
        regions=[2],
        type="JohnsonCook",
        Elastic=ElasticParams(E=210000.0, nu=0.3, rho=7850.0),
        Plastic=JohnsonCookParams(A=350.0, B=525.0, n=0.45),
        PF_model=PFModelParams(
            pf_type="asb",
            params=PFParams(Gc=0.05, ell=0.05, xi=1.0, a1=1.0, a2=0.0, kappa=1e-8),
        ),
    )


@pytest.fixture
def cohesive_material():
    return MaterialConfig(
        id=10,
        regions=[1],
        type="Cohesive",
        Cohesive=CohesiveParams(
            sigma_n=100e6,
            sigma_s=80e6,
            G_Ic=1e3,
            G_IIc=1e3,
            K_n=1e14,
            K_s=1e14,
            law="bilinear",
        ),
    )


class TestMaterialConfigToDict:
    def test_elastic_only_excludes_unset_blocks(self, elastic_material):
        d = _material_config_to_dict(elastic_material)
        assert d["id"] == 0
        assert d["regions"] == [1]
        assert d["type"] == "Elastic"
        assert (d["Elastic"]["E"], d["Elastic"]["nu"], d["Elastic"]["rho"]) == (
            210000.0,
            0.3,
            7850.0,
        )
        assert "Plastic" not in d
        assert "Thermal" not in d
        assert "PF_model" not in d

    def test_johnson_cook_full(self, johnson_cook_material):
        d = _material_config_to_dict(johnson_cook_material)
        assert d["type"] == "JohnsonCook"
        assert d["Plastic"]["A"] == 350.0
        assert d["Plastic"]["B"] == 525.0
        assert d["Plastic"]["T_melt"] == 1793.15
        assert d["Thermal"]["specific_heat"] == 460.0

    def test_pff_material(self, pff_material):
        d = _material_config_to_dict(pff_material)
        assert d["PF_model"]["pf_type"] == "asb"
        assert d["PF_model"]["params"]["Gc"] == 0.05
        assert d["PF_model"]["params"]["ell"] == 0.05

    @pytest.mark.parametrize("value", [None, 0.2])
    @pytest.mark.parametrize("generalized", [False, True])
    def test_the_drop_strain_of_a_generalized_gtn_card_is_dumped_only_when_changed(
        self, generalized, value
    ):
        """The generalized law refuses the key, which the schema fills in on every card."""
        card = {
            "id": 1,
            "regions": [1],
            "type": "VoceHardening",
            "Elastic": {"E": 2e5, "nu": 0.3, "rho": 7800.0},
            "Thermal": {"specific_heat": 1.0e-4, "QT_factor": 0.9},
            "Plastic": {
                "sigma0": 300.0,
                "Q_inf": 0.0,
                "b": 6.0,
                "edot0": 0.001,
                "m": 0.0,
                "alpha": 0.0,
                "T_ref": 293.0,
            },
            "GTN": {"q1": 1.5, "q2": 1.0, "fc": 0.15, "ff": 0.25, "f_N": 0.0},
        }
        if generalized:
            card["Criterion"] = {
                "model": "hill48",
                "params": dict(zip("FGHLMN", (0.4, 0.55, 0.5, 1.4, 1.6, 1.5), strict=True)),
            }
            card["Behaviour"] = {"model": "GeneralizedAnisotropicGTN"}
        if value is not None:
            card["GTN"]["coalescence_drop_strain"] = value
        dumped = _material_config_to_dict(MaterialConfig(**card))["GTN"]
        if generalized and value is None:
            assert "coalescence_drop_strain" not in dumped
        else:
            assert dumped["coalescence_drop_strain"] == (value or 0.05)


class TestBulkMaterialBuild:
    @patch("ticonstit.Mat_Obj_builder.build_materials")
    def test_forwards_raw_list_and_build_options(self, mock_build, elastic_material, pff_material):
        mock_build.return_value = {0: MagicMock(), 1: MagicMock()}

        result = MaterialFactory.create(
            [elastic_material, pff_material],
            ti_type=ti.f32,
            is_eng=1,
            stress_update_flag="Cut_Plane_Visco",
        )

        mock_build.assert_called_once()
        args, kwargs = mock_build.call_args
        assert [m["type"] for m in args[0]] == ["Elastic", "JohnsonCook"]
        assert kwargs["ti_type"] is ti.f32
        assert kwargs["is_eng"] == 1
        assert kwargs["Stress_Update_Flag"] == "Cut_Plane_Visco"
        assert result == mock_build.return_value

    def test_duplicate_ids_rejected(self):
        mat1 = MaterialConfig(
            id=0,
            regions=[1],
            type="Elastic",
            Elastic=ElasticParams(E=210000, nu=0.3, rho=7850),
        )
        mat2 = MaterialConfig(
            id=0,
            regions=[2],
            type="Elastic",
            Elastic=ElasticParams(E=100000, nu=0.25, rho=2700),
        )
        with pytest.raises(ValueError, match="Duplicate material IDs"):
            MaterialFactory.create([mat1, mat2])

    def test_elastic_builds_without_deprecation_warning(self, taichi_env):
        mat = MaterialConfig(
            id=0,
            regions=[0],
            type="Elastic",
            Elastic=ElasticParams(E=200e9, nu=0.3, rho=7800.0),
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            MaterialFactory.create([mat], ti_type=ti.f64)

        offenders = [
            w
            for w in caught
            if issubclass(w.category, DeprecationWarning)
            and ("Elastic" in str(w.message) or "PowerLawSimp" in str(w.message))
        ]
        assert not offenders, "\n".join(str(w.message) for w in offenders)


@pytest.mark.parametrize(
    "analysis, porous, expected",
    [
        ("quasi_static", True, {"gtn_coalesced_response": "limit_surface"}),
        ("implicit_dynamic", True, {"gtn_coalesced_response": "limit_surface"}),
        ("explicit_dynamic", True, {}),
        ("quasi_static", False, {}),
    ],
)
def test_coalesced_points_flow_on_the_implicit_routes_only(analysis, porous, expected):
    """Explicit dynamics removes a coalesced point itself and keeps the law's default."""
    config = SimpleNamespace(
        materials=[SimpleNamespace(GTN=None), SimpleNamespace(GTN={} if porous else None)],
        physics=SimpleNamespace(mechanics=SimpleNamespace(analysis_type=analysis)),
    )
    assert gtn_material_options(config) == expected


def _hyperelastic(he: dict) -> MaterialConfig:
    return MaterialConfig(id=1, regions=[0], type="HyperElastic", HyperElastic=he)


class TestHyperElasticModelSelection:
    @pytest.mark.parametrize(
        "he, cls",
        [
            ({"model": "neo_hookean", "mu": 10.0, "kappa": 100.0}, HyperElasticNeoHookean),
            ({"model": "stvenant_kirchhoff", "K": 120.0, "mu": 40.0}, StVenantKirchhoff),
            (
                {"model": "log_strain_j2", "K": 100.0, "mu": 30.0, "H": 1.0, "tauy0": 0.5},
                LogStrainJ2,
            ),
        ],
    )
    def test_each_model_builds_its_class(self, taichi_env, he, cls):
        objs = MaterialFactory.create([_hyperelastic(he)])
        assert isinstance(objs[1], cls)

    def test_missing_model_defaults_to_neo_hookean(self, taichi_env):
        objs = MaterialFactory.create([_hyperelastic({"mu": 10.0, "kappa": 100.0})])
        assert isinstance(objs[1], HyperElasticNeoHookean)

    def test_unknown_model_rejected_at_validation(self):
        with pytest.raises(ValidationError):
            _hyperelastic({"model": "mooney_rivlin", "mu": 1.0, "kappa": 10.0})

    def test_wrong_params_for_model_rejected(self):
        with pytest.raises(ValidationError):
            _hyperelastic({"model": "stvenant_kirchhoff", "mu": 40.0, "kappa": 100.0})


class TestCohesiveMaterialBuild:
    def test_builds_cohesive_law_with_config_values(self, taichi_env, cohesive_material):
        result = MaterialFactory.create([cohesive_material])

        law = result[cohesive_material.id]
        assert isinstance(law, CohesiveLaw)
        coh = cohesive_material.Cohesive
        assert law.sigma_n[None] == pytest.approx(coh.sigma_n)
        assert law.sigma_s[None] == pytest.approx(coh.sigma_s)
        assert law.K_n[None] == pytest.approx(coh.K_n)
        assert law.K_s[None] == pytest.approx(coh.K_s)
        assert law.G_Ic[None] == pytest.approx(coh.G_Ic)
        assert law.G_IIc[None] == pytest.approx(coh.G_IIc)
        assert law.law_kind == coh.law

    def test_cohesive_law_honours_f32_ti_type(self, taichi_env, cohesive_material):
        """Regression (issue #446): the workspace precision reaches CohesiveLaw."""
        law = MaterialFactory.create([cohesive_material], ti_type=ti.f32)[cohesive_material.id]
        assert law.float_ti is ti.f32
        assert law.sigma_n.dtype == ti.f32
        assert law.K_n.dtype == ti.f32
        assert law.G_Ic.dtype == ti.f32

    def test_bulk_material_alongside_cohesive_is_not_a_cohesive_law(
        self, taichi_env, cohesive_material
    ):
        elastic = MaterialConfig(
            id=1,
            regions=[0],
            type="Elastic",
            Elastic=ElasticParams(E=210e9, nu=0.3, rho=7800.0),
        )
        result = MaterialFactory.create([elastic, cohesive_material])

        assert not isinstance(result[elastic.id], CohesiveLaw)
        assert isinstance(result[cohesive_material.id], CohesiveLaw)


class TestEOSParameterMapping:
    """Every schema EOS key reaches ``EOS_functions.params`` (the schema's gamma0 is Gamma0)."""

    @staticmethod
    def _eos_material():
        return MaterialConfig(
            id=0,
            regions=[1],
            type="JohnsonCook",
            Elastic=ElasticParams(E=193e9, nu=0.29, rho=7900.0),
            Plastic=JohnsonCookParams(
                A=310e6, B=1000e6, n=0.65, C=0.07, m=1.0, edot0=1.0, T_ref=293.0, T_melt=1673.0
            ),
            Thermal=ThermalMaterialParams(specific_heat=440.0, QT_factor=0.9),
            EOS=EOSParams(C0=4570.0, S1=1.48, gamma0=1.75, a=0.43),
        )

    def test_dict_carries_ticonstit_keys(self):
        d = _material_config_to_dict(self._eos_material())
        assert d["EOS"]["eos_type"] == "Gruneisen"
        params = d["EOS"]["params"]
        assert "gamma0" not in params
        assert params["Gamma0"] == 1.75
        assert (params["C0"], params["S1"], params["a"], params["rho0"]) == (
            4570.0,
            1.48,
            0.43,
            7900.0,
        )

    def test_configured_gamma0_reaches_the_built_eos(self, taichi_env):
        constit = MaterialFactory.create([self._eos_material()])[0]
        p = constit.StressModel.EOS.params
        assert p.Gamma0 == pytest.approx(1.75, rel=1e-15)
        c0, s1 = p.C0, p.S1
        assert c0 == pytest.approx(4570.0, rel=1e-15)
        assert s1 == pytest.approx(1.48, rel=1e-15)
        assert p.a == pytest.approx(0.43, rel=1e-15)
        assert p.rho0 == pytest.approx(7900.0, rel=1e-15)
