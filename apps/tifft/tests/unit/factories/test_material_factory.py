"""``MaterialFactory``: config -> ticonstit constitutive models, builder projection and split gates.

Behaviour/Criterion and yarn-cohesive blocks reach ticonstit's builder; a
mechanical split the carrier cannot represent is refused at construction.
"""

from __future__ import annotations

import gc
import os

import numpy as np
import pytest
import taichi as ti

from ticonstit.bricks.behaviour_factory import infer_evp_behaviour_name
from ticonstit.LogStrainJ2 import LogStrainJ2
from ticonstit.Stress_models.PlasticityModels import PureElastic
from tifft.Sim_managers.config.schema import (
    BulkShearElasticParams,
    ElasticAnisotropicParams,
    MaterialConfig,
    PFModelParams,
    PFParams,
)
from tifft.Sim_managers.factories import MaterialFactory
from tifft.Sim_managers.factories.material_factory import (
    _to_builder_dict,
    _validate_spectral_mechanical_material,
)


@pytest.fixture(scope="module", autouse=True)
def _init_taichi():
    """One f64 CPU runtime per module, in the accepted CFG lane.

    TI_CFG_OPTIMIZATION=0 is the accepted CFG lane for finite-strain R4 tangents
    (see lesson L126) and keeps the registered Hencky + Yld
    compiles bounded (#889). Taichi reads it at ``ti.init``, so it is set BEFORE
    the init and restored afterwards (tifem's module fixture).
    """
    prev = os.environ.get("TI_CFG_OPTIMIZATION")
    os.environ["TI_CFG_OPTIMIZATION"] = "0"
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, kernel_profiler=False)
    yield
    if prev is None:
        os.environ.pop("TI_CFG_OPTIMIZATION", None)
    else:
        os.environ["TI_CFG_OPTIMIZATION"] = prev
    gc.collect()
    ti.reset()
    ti.init(default_fp=ti.f64, arch=ti.cpu)


def _elastic(material_id: int, elastic: dict | None = None, **blocks) -> MaterialConfig:
    payload = {
        "id": material_id,
        "type": "Elastic",
        "Elastic": elastic or {"E": 200e9, "nu": 0.3, "rho": 7800.0},
        **blocks,
    }
    return MaterialConfig.model_validate(payload)


class TestBuild:
    def test_elastic_phases_build_pure_elastic_models_per_id(self) -> None:
        out = MaterialFactory.create(
            [_elastic(1), _elastic(2, {"K": 1.6e11, "G": 7.7e10, "rho": 7800.0})]
        )
        assert set(out) == {1, 2}
        assert all(isinstance(m.StressModel.plastic, PureElastic) for m in out.values())

    def test_bulk_shear_params_convert_to_e_nu(self) -> None:
        K, G = 1.6e11, 7.7e10
        elastic = MaterialFactory.create([_elastic(1, {"K": K, "G": G, "rho": 7800.0})])[
            1
        ].StressModel.elastic
        assert pytest.approx(9.0 * K * G / (3.0 * K + G), rel=1e-12) == elastic.E
        assert elastic.nu == pytest.approx((3.0 * K - 2.0 * G) / (2.0 * (3.0 * K + G)), rel=1e-12)

    def test_caller_configs_are_not_mutated(self) -> None:
        cfg = _elastic(1)
        snapshot = cfg.model_dump()
        MaterialFactory.create([cfg])
        assert cfg.model_dump() == snapshot

    def test_j2_finite_strain_builds_a_log_strain_j2(self) -> None:
        cfg = MaterialConfig.model_validate(
            {
                "id": 3,
                "type": "J2FiniteStrain",
                "Plastic": {"K": 0.833e6, "mu": 0.386e6, "H": 0.004e6, "tauy0": 0.003e6},
            }
        )
        model = MaterialFactory.create([cfg], formulation="finite_strain")[3]
        assert isinstance(model, LogStrainJ2)
        assert model.requires_history is True
        assert (model.K, model.mu, model.H, model.tauy0) == pytest.approx(
            (0.833e6, 0.386e6, 0.004e6, 0.003e6)
        )


class TestBehaviourCriterionBlocks:
    def test_builder_dict_forwards_behaviour_and_criterion(self) -> None:
        cfg = _elastic(
            7,
            Behaviour={"model": "AssociativeAnisotropicPlasticity"},
            Criterion={"model": "hill48", "params": {"F": 0.5, "G": 0.5, "H": 0.5}},
        )
        projected = _to_builder_dict(cfg)
        assert projected["Behaviour"] == {"model": "AssociativeAnisotropicPlasticity"}
        assert projected["Criterion"]["model"] == "hill48"
        assert projected["Criterion"]["params"] == {"F": 0.5, "G": 0.5, "H": 0.5}

    def test_compatible_criterion_selects_the_non_j2_default_behaviour(self) -> None:
        cfg = _elastic(8, Criterion={"model": "hill48"})
        assert infer_evp_behaviour_name(_to_builder_dict(cfg)) == "AssociativeAnisotropicPlasticity"
        assert set(MaterialFactory.create([cfg])) == {8}

    def test_incompatible_behaviour_criterion_pair_raises_at_build(self) -> None:
        cfg = _elastic(9, Behaviour={"model": "J2RadialReturn"}, Criterion={"model": "hill48"})
        with pytest.raises(ValueError, match="not compatible with criterion"):
            MaterialFactory.create([cfg])

    def test_unsupported_behaviour_option_raises_at_build(self) -> None:
        cfg = _elastic(10, Behaviour={"model": "J2RadialReturn", "options": {"bogus_option": 1}})
        with pytest.raises(ValueError, match="Unsupported J2RadialReturn option"):
            MaterialFactory.create([cfg])


_YARN_BLOCK = {"normal": [0.0, 1.0, 0.0], "sigma_n": 60.0}
_YARN_PF = {"model": "smeared_cohesive", "Gc": 0.2, "ell": 0.065, "kappa": 1e-4}
_ISO = {"E": 1.0e5, "nu": 0.3, "rho": 1.0}


class TestYarnCohesiveProjection:
    def test_block_is_projected_onto_the_ticonstit_argpack(self) -> None:
        rng = np.random.default_rng(0)
        A = rng.normal(size=(6, 6))
        aniso = {
            "model": "anisotropic",
            "C_voigt": (A @ A.T + 6.0 * np.eye(6)).tolist(),
            "rho": 1.0,
        }
        yarn = {**_YARN_BLOCK, "sigma_s": 90.0, "beta": 50.0}
        cfg = _elastic(
            1, aniso, PF_model={"pf_type": "spall", "params": {**_YARN_PF, "yarn_cohesive": yarn}}
        )
        out = _to_builder_dict(cfg)
        params = out["PF_model"]["params"]
        assert "yarn_cohesive" not in params
        assert params["model"] == "smeared_cohesive"
        assert (params["sigma_n"], params["sigma_s"], params["beta"]) == (60.0, 90.0, 50.0)
        assert "G_IIc" not in params and params["bk_eta"] == 1.0
        # calibration-only reference modulus: the transverse modulus along n
        assert out["Elastic"]["E"] == pytest.approx(np.asarray(aniso["C_voigt"])[1, 1])
        assert out["Elastic"]["nu"] == 0.0
        assert out["Elastic"]["C_voigt"] == aniso["C_voigt"]

    def test_isotropic_carrier_keeps_its_own_moduli(self) -> None:
        cfg = _elastic(
            1,
            _ISO,
            PF_model={"pf_type": "spall", "params": {**_YARN_PF, "yarn_cohesive": _YARN_BLOCK}},
        )
        out = _to_builder_dict(cfg)
        assert (out["Elastic"]["E"], out["Elastic"]["nu"]) == (1.0e5, 0.3)

    def test_decks_without_the_block_are_untouched(self) -> None:
        cfg = _elastic(
            1,
            _ISO,
            PF_model={
                "pf_type": "spall",
                "params": {"Gc": 0.2, "ell": 0.065, "xi": 1.0, "a1": 1.0, "a2": 0.0},
            },
        )
        params = _to_builder_dict(cfg)["PF_model"]["params"]
        assert params["model"] == "canonical" and "yarn_cohesive" not in params
        assert not {"sigma_n", "sigma_s", "G_IIc", "bk_eta", "beta"} & set(params)


_ANISO_C = np.diag([30.0, 20.0, 10.0, 8.0, 7.0, 6.0]).tolist()
_MIEHE = PFParams(model="at2_miehe", Gc=4.7, ell=0.125, kappa=1.0e-6)


def _spectral_pf(mechanics: str = "isotropic") -> PFModelParams:
    return PFModelParams(pf_type="spectral", mechanical_degradation=mechanics, params=_MIEHE)


def _modal_pf(pf_type: str = "modal_amor", **kwargs) -> PFModelParams:
    return PFModelParams(
        pf_type=pf_type, mechanical_degradation="modal_amor", params=_MIEHE, **kwargs
    )


def _isotropic(pf: PFModelParams) -> MaterialConfig:
    return MaterialConfig(
        id=0, type="Elastic", Elastic=BulkShearElasticParams(K=17.3e3, G=8.0e3), PF_model=pf
    )


def _anisotropic(pf: PFModelParams) -> MaterialConfig:
    return MaterialConfig(
        id=0,
        type="Elastic",
        Elastic=ElasticAnisotropicParams(model="anisotropic", C_voigt=_ANISO_C),
        PF_model=pf,
    )


class TestMechanicalSplit:
    def test_drive_only_spectral_keeps_the_scalar_response(self) -> None:
        model = MaterialFactory.create([_isotropic(_spectral_pf())])[0]
        assert not callable(getattr(model, "eval_spectral_pf", None))
        assert not getattr(model, "uses_spectral_mechanical_split", False)

    def test_explicit_spectral_split_builds_the_ticonstit_split(self) -> None:
        model = MaterialFactory.create([_isotropic(_spectral_pf("spectral"))])[0]
        assert callable(model.eval_spectral_pf)
        assert callable(model.apply_spectral_pf_tangent)
        assert model.spectral_pf.uses_spectral_mechanical_split is True
        assert pytest.approx(17.3e3) == model.spectral_pf.K
        assert model.spectral_pf.mu == pytest.approx(8.0e3)

    def test_spectral_split_rejects_an_anisotropic_carrier(self) -> None:
        with pytest.raises(ValueError, match="does not support anisotropic elasticity"):
            MaterialFactory.create([_anisotropic(_spectral_pf("spectral"))])

    @pytest.mark.parametrize(
        "material",
        [_isotropic(_spectral_pf("spectral")), _anisotropic(_modal_pf())],
        ids=["spectral", "modal_amor"],
    )
    def test_split_requires_small_strain(self, material) -> None:
        with pytest.raises(ValueError, match="requires formulation='small_strain'"):
            MaterialFactory.create([material], formulation="finite_strain")

    def test_modal_amor_admits_an_anisotropic_carrier(self) -> None:
        model = MaterialFactory.create([_anisotropic(_modal_pf())])[0]
        assert model.mechanical_degradation == "modal_amor"
        assert callable(model.eval_spectral_pf)
        assert callable(model.apply_spectral_pf_tangent)
        assert model.modal_amor_basis.n_traceful >= 1
        assert not hasattr(model, "spectral_pf")

    def test_modal_amor_on_an_isotropic_carrier_is_the_amor_limit(self) -> None:
        eigenvalues = np.asarray(
            MaterialFactory.create([_isotropic(_modal_pf())])[0].modal_amor_basis.eigenvalues
        )
        assert eigenvalues[0] == pytest.approx(3.0 * 17.3e3, rel=1.0e-10)
        assert eigenvalues[-1] == pytest.approx(2.0 * 8.0e3, rel=1.0e-10)

    def test_allow_split_mismatch_needs_a_carrier_both_models_define(self) -> None:
        mismatched = _modal_pf(pf_type="spectral", allow_split_mismatch=True)
        assert (
            MaterialFactory.create([_isotropic(mismatched)])[0].mechanical_degradation
            == "modal_amor"
        )
        with pytest.raises(ValueError, match="requires pf_type='modal_amor'"):
            MaterialFactory.create([_anisotropic(mismatched)])

    def test_modal_amor_rejects_a_history_bearing_carrier(self) -> None:
        cfg = MaterialConfig(
            id=0,
            type="PowerLaw",
            Elastic=BulkShearElasticParams(K=17.3e3, G=8.0e3),
            Plastic={"A": 100.0, "B": 50.0, "n": 0.2},
            PF_model=_modal_pf(),
        )
        with pytest.raises(ValueError, match="requires a stateless Elastic material"):
            MaterialFactory.create([cfg])

    def test_factory_guard_backstops_the_orientation_fence(self) -> None:
        oriented = _anisotropic(_modal_pf()).model_copy(update={"orientation": object()})
        with pytest.raises(ValueError, match="runtime orientation palette"):
            _validate_spectral_mechanical_material(oriented, "small_strain")
