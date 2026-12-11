"""``build_material`` / ``build_materials`` route every family through one registry;
the legacy ``build_*_objects`` shims and plasticity-law resolution agree with it."""

from __future__ import annotations

import gc
import importlib
import os

import numpy as np
import pytest
import taichi as ti

import ticonstit
from ticonstit import registry
from ticonstit.Cohesive import CohesiveLaw
from ticonstit.EVP_Uni import constitutive_model as EVPConstitutiveModel
from ticonstit.generated.plasticity.swift_voce import SwiftVoce
from ticonstit.GTN_Uni import constitutive_model as GTNConstitutiveModel
from ticonstit.HyperElastic import HyperElasticNeoHookean
from ticonstit.Mat_Obj_builder import (
    FamilyBuilder,
    _unregister_family_for_tests,
    build_cohesive_objects,
    build_gtn_objects,
    build_hyperelastic_objects,
    build_material,
    build_material_objects,
    build_materials,
    list_families,
    register_family,
)
from ticonstit.Stress_models.ElasticAnisotropic import ElasticAnisotropic
from ticonstit.Stress_models.PlasticityModels import (
    JohnsonCook,
    PowerLawModel,
    PowerLawSimp,
    PureElastic,
    VoceHardeningModel,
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
def _isolate_registry():
    """Snapshot/restore the session-global LAW registry around each test."""
    saved = registry.snapshot_registry_for_tests()
    yield
    registry.restore_registry_for_tests(saved)


def _evp_material(material_id="voce"):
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


def _gtn_material(material_id="voce_gtn"):
    m = _evp_material(material_id)
    m["GTN"] = {
        "q1": 1.5,
        "q2": 1.0,
        "fc": 0.15,
        "ff": 0.25,
        "f_N": 0.04,
        "nucleation_strain": 0.3,
        "gaussian_width": 0.1,
    }
    return m


def _cohesive_material(material_id=0):
    return {
        "id": material_id,
        "type": "Cohesive",
        "Cohesive": {
            "law_kind": "bilinear",
            "sigma_n": 100e6,
            "sigma_s": 80e6,
            "K_n": 1e12,
            "K_s": 1e12,
            "G_Ic": 1e3,
            "G_IIc": 1e3,
            "eta_visc": 0.0,
        },
    }


def _hyperelastic_material(material_id="hyper"):
    return {
        "id": material_id,
        "HyperElastic": {"model": "neo_hookean", "mu": 10.0, "kappa": 100.0},
    }


def _elastic_material(material_id="elastic"):
    """``type: Elastic``: the builder injects empty Plastic/Thermal blocks."""
    return {
        "id": material_id,
        "type": "Elastic",
        "Elastic": {"E": 210.0e9, "nu": 0.3, "rho": 7800.0, "model": "isotropic"},
    }


def _pf_material(material_id="voce_pf"):
    """VoceHardening EVP + ASB phase-field block."""
    m = _evp_material(material_id)
    m["PF_model"] = {
        "pf_type": "asb",
        "params": {"Gc": 1.0e4, "ell": 1.0e-3, "a1": 1.0, "a2": 0.0, "xi": 1.0},
    }
    return m


def _plastic_material(type_name, plastic, material_id):
    return {
        "id": material_id,
        "type": type_name,
        "Elastic": {"E": 210.0e9, "nu": 0.3, "rho": 7800.0, "model": "isotropic"},
        "Plastic": plastic,
        "Thermal": {"thermal_expansion": 0.0, "specific_heat": 460.0, "QT_factor": 0.0},
    }


_PLASTIC_CARDS = {
    "VoceHardening": {
        "sigma0": 400.0e6,
        "Q_inf": 200.0e6,
        "b": 10.0,
        "m": 0.0,
        "edot0": 1.0,
        "alpha": 0.0,
        "T_ref": 293.0,
    },
    "JohnsonCook": {
        "A": 350.0e6,
        "B": 275.0e6,
        "n": 0.36,
        "C": 0.022,
        "edot0": 1.0,
        "m": 1.0,
        "T_ref": 293.0,
        "T_melt": 1793.0,
    },
    "PowerLawModel": {
        "sigma0": 100.0e6,
        "eps0": 0.01,
        "n": 0.2,
        "edot0": 1.0,
        "m": 0.1,
        "k": 1.0,
        "T_melt": 1500.0,
    },
    "PowerLawSimp": {"sigma0": 200.0e6, "K": 500.0e6, "n": 0.3},
    "SwiftVoce": {
        "sigma0": 200.0e6,
        "Q_inf": 150.0e6,
        "b": 12.0,
        "K": 300.0e6,
        "n": 0.3,
        "p0": 1.0e-4,
        "edot0": 1.0e-3,
        "m": 0.02,
        "alpha": 5.0e-4,
        "T_ref": 300.0,
    },
}

_EXPECTED_PLASTIC_CLASS = {
    "VoceHardening": VoceHardeningModel,
    "JohnsonCook": JohnsonCook,
    "PowerLawModel": PowerLawModel,
    "PowerLawSimp": PowerLawSimp,
    "SwiftVoce": SwiftVoce,
}


def _expected_bulk_shear(elastic):
    E = float(elastic["E"])
    nu = float(elastic["nu"])
    return E / (3.0 * (1.0 - 2.0 * nu)), E / (2.0 * (1.0 + nu))


class TestFamilyRouting:
    def test_dispatch_infers_each_family(self):
        assert isinstance(build_material(_evp_material()), EVPConstitutiveModel)
        assert isinstance(build_material(_gtn_material()), GTNConstitutiveModel)
        assert isinstance(build_material(_cohesive_material()), CohesiveLaw)
        assert isinstance(build_material(_hyperelastic_material()), HyperElasticNeoHookean)

    def test_explicit_family_overrides_inference(self):
        obj = build_material(_gtn_material(), family="evp")
        assert isinstance(obj, EVPConstitutiveModel)
        assert not isinstance(obj, GTNConstitutiveModel)

    def test_unknown_family_raises_with_available(self):
        with pytest.raises(ValueError, match=r"Unknown material family 'nope'.*Available:"):
            build_material(_evp_material(), family="nope")


class TestShimEquivalence:
    @pytest.mark.parametrize(
        "make_material", [_elastic_material, _evp_material, _pf_material], ids=lambda f: f.__name__
    )
    def test_evp_entries_wire_identical_elastic_constants(self, make_material):
        """Unified, plural and legacy entries build the same EVP model and K/G."""
        material = make_material()
        expected_K, expected_G = _expected_bulk_shear(material["Elastic"])
        direct = build_material(material)
        via_plural = build_materials([material])[material["id"]]
        via_shim = build_material_objects([material])[material["id"]]
        for obj in (direct, via_plural, via_shim):
            assert type(obj) is EVPConstitutiveModel
            assert pytest.approx(expected_K, rel=1e-12) == obj.StressModel.elastic.K
            assert obj.StressModel.elastic.mu == pytest.approx(expected_G, rel=1e-12)
        assert (
            direct.StressModel.elastic.K
            == via_plural.StressModel.elastic.K
            == via_shim.StressModel.elastic.K
        )
        assert (direct.StressModel.PF_model is not None) is ("PF_model" in material)

    def test_gtn_shims_match_unified(self):
        via_mixed = build_material_objects([_gtn_material()])["voce_gtn"]
        via_standalone = build_gtn_objects([_gtn_material()])["voce_gtn"]
        direct = build_material(_gtn_material())
        assert type(via_mixed) is type(direct) is type(via_standalone)
        assert isinstance(direct, GTNConstitutiveModel)
        assert (
            via_mixed.StressModel.elastic.K
            == via_standalone.StressModel.elastic.K
            == direct.StressModel.elastic.K
        )
        for scalar in ("q1", "q2", "fc", "ff"):
            assert (
                getattr(via_mixed, scalar)
                == getattr(via_standalone, scalar)
                == getattr(direct, scalar)
                == _gtn_material()["GTN"][scalar]
            )

    def test_gtn_standalone_shim_rejects_non_gtn_material(self):
        with pytest.raises(ValueError, match=r"has no 'GTN' block"):
            build_gtn_objects([_evp_material()])

    def test_cohesive_shim_matches_unified(self):
        via_shim = build_cohesive_objects([_cohesive_material()])[0]
        direct = build_material(_cohesive_material())
        assert type(via_shim) is type(direct)
        assert isinstance(direct, CohesiveLaw)

    def test_hyperelastic_shim_matches_unified(self):
        via_shim = build_hyperelastic_objects([_hyperelastic_material()])["hyper"]
        direct = build_material(_hyperelastic_material())
        assert type(via_shim) is type(direct)
        assert isinstance(direct, HyperElasticNeoHookean)

    def test_build_materials_mixed_list(self):
        out = build_materials(
            [
                _evp_material("m_evp"),
                _gtn_material("m_gtn"),
                _cohesive_material("m_coh"),
                _hyperelastic_material("m_he"),
            ]
        )
        assert isinstance(out["m_evp"], EVPConstitutiveModel)
        assert isinstance(out["m_gtn"], GTNConstitutiveModel)
        assert isinstance(out["m_coh"], CohesiveLaw)
        assert isinstance(out["m_he"], HyperElasticNeoHookean)


class TestPlasticityLawResolution:
    @pytest.mark.parametrize("type_name", sorted(_PLASTIC_CARDS))
    def test_plasticity_type_resolves_through_the_law_registry(self, type_name):
        expected_cls = _EXPECTED_PLASTIC_CLASS[type_name]
        assert registry.get("plasticity", type_name).cls is expected_cls
        material = _plastic_material(type_name, dict(_PLASTIC_CARDS[type_name]), type_name)
        plastic = build_material_objects([material])[type_name].StressModel.plastic
        assert isinstance(plastic, expected_cls)
        if type_name == "SwiftVoce":
            # The Swift term reached the generated carrier (it defaults to K=0).
            assert plastic.K == 300.0e6

    def test_elastic_type_builds_pure_elastic_branch(self):
        built = build_material_objects([_elastic_material()])["elastic"]
        assert isinstance(built.StressModel.plastic, PureElastic)

    def test_generated_law_registration_is_idempotent(self):
        spec = registry.get("plasticity", "SwiftVoce")
        assert spec.kind == "plasticity"
        importlib.reload(ticonstit.generated)
        assert registry.get("plasticity", "SwiftVoce").cls is spec.cls
        assert registry.list_laws("plasticity").count("SwiftVoce") == 1

    def test_unknown_plasticity_type_names_law_and_material(self):
        bogus = {
            "id": "bogus",
            "type": "NoSuchPlasticityLaw",
            "Elastic": {"E": 210.0e9, "nu": 0.3, "rho": 7800.0, "model": "isotropic"},
            "Plastic": {},
            "Thermal": {},
        }
        with pytest.raises(ValueError, match=r"(?i)available") as exc_info:
            build_material_objects([bogus])
        assert "NoSuchPlasticityLaw" in str(exc_info.value)
        assert "bogus" in str(exc_info.value)

    def test_anisotropic_elastic_block_selects_elastic_anisotropic(self):
        rng = np.random.default_rng(7)
        A = rng.normal(size=(6, 6))
        material = _plastic_material("JohnsonCook", dict(_PLASTIC_CARDS["JohnsonCook"]), "aniso")
        material["Elastic"] = {"model": "anisotropic", "C_voigt": A @ A.T + np.eye(6) * 6.0}
        model = build_material_objects([material])["aniso"]
        assert isinstance(model.StressModel.elastic, ElasticAnisotropic)


class TestFamilyRegistry:
    def test_one_registry_entry_adds_a_family(self):
        """A new family routes by predicate, dict ``family`` key and kwarg."""
        sentinel_builds = []

        def _build_dummy(m, ctx):
            sentinel_builds.append((m["id"], ctx.ti_type))
            return ("dummy", m["id"])

        register_family(FamilyBuilder("dummy", lambda m: "Dummy" in m, _build_dummy))
        try:
            assert build_material({"id": 7, "Dummy": {}}) == ("dummy", 7)
            assert build_material({"id": 8, "family": "dummy"}) == ("dummy", 8)
            assert build_material({"id": 9}, family="dummy") == ("dummy", 9)
            assert sentinel_builds[0] == (7, ti.f64)
            # Appended after gtn in detect order, so a GTN block still wins.
            gtn_and_dummy = _gtn_material("both")
            gtn_and_dummy["Dummy"] = {}
            assert isinstance(build_material(gtn_and_dummy), GTNConstitutiveModel)
        finally:
            _unregister_family_for_tests("dummy")
        assert "dummy" not in list_families()

    def test_detect_before_reorders_inference(self):
        register_family(
            FamilyBuilder("dummy_pre", lambda m: "Dummy" in m, lambda m, ctx: "pre"),
            detect_before="cohesive",
        )
        try:
            both = _cohesive_material("coh_and_dummy")
            both["Dummy"] = {}
            assert build_material(both) == "pre"
            assert isinstance(build_material(_cohesive_material()), CohesiveLaw)
        finally:
            _unregister_family_for_tests("dummy_pre")

        with pytest.raises(ValueError, match=r"detect_before='nope' names no"):
            register_family(
                FamilyBuilder("dummy_bad", lambda m: False, lambda m, ctx: None),
                detect_before="nope",
            )
        assert "dummy_bad" not in list_families()

    def test_detect_before_requires_predicate(self):
        with pytest.raises(ValueError, match=r"no detection predicate"):
            register_family(
                FamilyBuilder("dummy_nodetect", None, lambda m, ctx: None),
                detect_before="gtn",
            )
        assert "dummy_nodetect" not in list_families()

    def test_register_family_refuses_overwrite(self):
        with pytest.raises(ValueError, match=r"Duplicate material family 'evp'"):
            register_family(FamilyBuilder("evp", None, lambda m, ctx: None))
        assert list_families() == ["cohesive", "evp", "gtn", "hyperelastic"]


class TestExplicitNoneBlocks:
    """Block keys set to ``None`` (a ``model_dump()`` without exclude_none) count as absent."""

    def test_none_blocks_route_to_evp_and_build(self):
        m = _evp_material("none_blocks")
        m.update(
            {"GTN": None, "Cohesive": None, "HyperElastic": None, "EOS": None, "PF_model": None}
        )
        direct = build_material(m)
        via_shim = build_material_objects([m])["none_blocks"]
        assert isinstance(direct, EVPConstitutiveModel)
        assert not isinstance(direct, GTNConstitutiveModel)
        assert type(via_shim) is type(direct)

    def test_cohesive_none_raises_clean_valueerror(self):
        with pytest.raises(ValueError, match=r"has no 'Cohesive' block"):
            build_material({"id": "c", "Cohesive": None}, family="cohesive")

    def test_gtn_standalone_shim_rejects_none_block(self):
        m = _evp_material("gtn_none")
        m["GTN"] = None
        with pytest.raises(ValueError, match=r"has no 'GTN' block"):
            build_gtn_objects([m])


def test_gtn_material_ignores_pf_model_block():
    """No porosity-dependent PF model exists, so GTN carries ``PF_model=None``."""
    m = _gtn_material("gtn_pf")
    m["PF_model"] = {"pf_type": "asb", "params": {"Gc": 1.0e4, "l0": 1.0e-4, "xi": 1.0}}
    via_shim = build_material_objects([m])["gtn_pf"]
    direct = build_material(m)
    assert isinstance(via_shim, GTNConstitutiveModel)
    assert isinstance(direct, GTNConstitutiveModel)
    assert via_shim.StressModel.PF_model is None
    assert direct.StressModel.PF_model is None


def test_gtn_local_return_tolerances_reach_the_law():
    """``GTN.local_tol_res`` / ``local_tol_inc`` replace the dtype defaults; absent keeps them."""
    default = build_material(_gtn_material("gtn_default_tol"))
    assert (default._tol_res_default, default._tol_inc_default) == (1e-6, 1e-10)
    m = _gtn_material("gtn_tight_tol")
    m["GTN"].update(local_tol_res=1e-13, local_tol_inc=1e-16)
    tight = build_material(m)
    assert (tight._tol_res_default, tight._tol_inc_default) == (1e-13, 1e-16)


@pytest.mark.parametrize("name", ["local_tol_res", "local_tol_inc"])
@pytest.mark.parametrize("value", [0.0, -1e-8, float("nan")])
def test_gtn_local_return_tolerances_refuse_non_positive(name, value):
    m = _gtn_material("gtn_bad_tol")
    m["GTN"][name] = value
    with pytest.raises(ValueError, match=name.removeprefix("local_")):
        build_material(m)
