"""A ``GTN:`` block composes with any registered plasticity law and builds the
per-group parameter palette, update-flag and corrector selection of ``GTN_Uni``."""

from __future__ import annotations

import gc
import os

import numpy as np
import pytest
import taichi as ti

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}


@pytest.fixture(scope="module")
def taichi_env():
    """Single module-scoped Taichi init (arm64-safe: no mid-test re-init)."""
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)
    yield
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)


def _voce_plastic():
    return {
        "sigma0": 400.0e6,
        "Q_inf": 200.0e6,
        "b": 10.0,
        "m": 0.0,
        "edot0": 1.0,
        "alpha": 0.0,
        "T_ref": 293.0,
    }


def _johnsoncook_plastic():
    return {
        "A": 350.0e6,
        "B": 275.0e6,
        "n": 0.36,
        "C": 0.022,
        "edot0": 1.0,
        "m": 1.0,
        "T_ref": 293.0,
        "T_melt": 1793.0,
    }


def _thermal():
    return {
        "thermal_expansion": 0.0,
        "specific_heat": 460.0,
        "QT_factor": 0.0,
    }


def _gtn_block(**overrides):
    block = {
        "q1": 1.5,
        "q2": 1.0,
        "fc": 0.15,
        "ff": 0.25,
        "f_N": 0.04,
        "nucleation_strain": 0.3,  # demo-04 alias for eps_N
        "gaussian_width": 0.1,  # demo-04 alias for s_N
        "initial_void_fraction": 0.001,  # FE-owned, parse-tolerant reserved key
    }
    block.update(overrides)
    return block


def _voce_gtn_material(material_id="voce_gtn", **gtn_overrides):
    return {
        "id": material_id,
        "type": "VoceHardening",
        "Elastic": {"E": 210.0e9, "nu": 0.3, "rho": 7800.0, "model": "isotropic"},
        "Plastic": _voce_plastic(),
        "Thermal": _thermal(),
        "GTN": _gtn_block(**gtn_overrides),
    }


def _johnsoncook_gtn_material(material_id="jc_gtn", **gtn_overrides):
    return {
        "id": material_id,
        "type": "JohnsonCook",
        "Elastic": {"E": 210.0e9, "nu": 0.3, "rho": 7800.0, "model": "isotropic"},
        "Plastic": _johnsoncook_plastic(),
        "Thermal": _thermal(),
        "GTN": _gtn_block(**gtn_overrides),
    }


class TestGtnMaterialBuilder:
    def test_gtn_composes_with_voce_and_johnsoncook_in_one_call(self, taichi_env):
        from ticonstit.GTN_Uni import constitutive_model as GTNModel
        from ticonstit.Mat_Obj_builder import build_material_objects
        from ticonstit.Stress_models.PlasticityModels import (
            JohnsonCook,
            VoceHardeningModel,
        )

        objs = build_material_objects(
            [
                _voce_gtn_material("voce_gtn"),
                _johnsoncook_gtn_material("jc_gtn"),
            ]
        )

        assert set(objs) == {"voce_gtn", "jc_gtn"}
        assert all(isinstance(model, GTNModel) for model in objs.values())
        assert isinstance(objs["voce_gtn"].StressModel.plastic, VoceHardeningModel)
        assert isinstance(objs["jc_gtn"].StressModel.plastic, JohnsonCook)

    def test_update_flag_selects_return_map_and_tangent(self, taichi_env):
        from ticonstit.Mat_Obj_builder import build_material_objects

        impl = build_material_objects([_voce_gtn_material("voce_impl", update_flag="implicit")])[
            "voce_impl"
        ]
        rate = build_material_objects(
            [_voce_gtn_material("voce_rate", update_flag="rate_tangent")]
        )["voce_rate"]

        assert impl.GTN_Update_Flag == "Implicit"
        assert rate.GTN_Update_Flag == "Rate_Tangent"
        # get_Cep is aliased to the matching tangent in __init__.
        assert impl.get_Cep == impl.get_Cep_implicit
        assert rate.get_Cep == rate.get_Cep_rate_tangent

    def test_invalid_update_flag_raises(self, taichi_env):
        from ticonstit.Mat_Obj_builder import build_material_objects

        with pytest.raises(ValueError, match="update_flag"):
            build_material_objects([_voce_gtn_material("voce_bad", update_flag="explicit")])

    def test_corrector_threads_to_model(self, taichi_env):
        """``corrector`` reaches ``rate_tangent_corrector`` (default ``picard``)."""
        from ticonstit.Mat_Obj_builder import build_material_objects

        default = build_material_objects(
            [_voce_gtn_material("voce_corr_def", update_flag="rate_tangent")]
        )["voce_corr_def"]
        sbar = build_material_objects(
            [
                _voce_gtn_material(
                    "voce_corr_sbar",
                    update_flag="rate_tangent",
                    corrector="newton_sbar",
                )
            ]
        )["voce_corr_sbar"]

        assert default.rate_tangent_corrector == "picard"
        assert sbar.rate_tangent_corrector == "newton_sbar"

    def test_invalid_corrector_raises(self, taichi_env):
        from ticonstit.Mat_Obj_builder import build_material_objects

        with pytest.raises(ValueError, match="corrector"):
            build_material_objects([_voce_gtn_material("voce_corr_bad", corrector="bogus")])

    def test_coalesced_response_is_the_choice_of_the_caller(self, taichi_env):
        """``build_materials`` hands it to the implicit GTN cards; by default points freeze."""
        from ticonstit.Mat_Obj_builder import build_material, build_materials

        card = _voce_gtn_material("voce_limit", update_flag="implicit")
        assert build_material(card)._limit_surface is False
        chosen = build_materials([card], gtn_coalesced_response="limit_surface")
        assert chosen["voce_limit"]._limit_surface is True
        assert chosen["voce_limit"].coalescence_drop_strain == 0.05

    def test_the_drop_strain_of_the_card_reaches_the_law(self, taichi_env):
        from ticonstit.Mat_Obj_builder import build_materials

        card = _voce_gtn_material("voce_drop", update_flag="implicit", coalescence_drop_strain=0.2)
        chosen = build_materials([card], gtn_coalesced_response="limit_surface")
        assert chosen["voce_drop"].coalescence_drop_strain == 0.2

    def test_builds_param_palette_and_index(self, taichi_env):
        """The parsed GTN scalars land in the palette gather field; the element selects group 0."""
        from ticonstit.Mat_Obj_builder import build_material_objects

        model = build_material_objects([_voce_gtn_material("voce_palette")])["voce_palette"]

        assert model._has_param_palette is True
        assert model._n_gtn_groups == 1
        assert model._n_gtn_elements == 1

        # The gather field carries the parsed scalar set (q1,q2,q3,fc,ff,…) in
        # the canonical column order; group 0 is selected for the element.
        params = model._gtn_param_field.to_numpy()
        voce_names = ("sigma0", "Q_inf", "b", "edot0", "m", "alpha", "T_ref")
        assert model.param_row_names[13:] == (
            "K",
            "mu",
            "lame",
            "lame_2mu",
            "QT",
            "Cp",
            "rho",
            *(f"hardening_{name}" for name in voce_names),
        )
        assert params.shape == (1, 13 + 7 + len(voce_names))
        np.testing.assert_allclose(params[0, 0], 1.5)  # q1
        np.testing.assert_allclose(params[0, 1], 1.0)  # q2
        np.testing.assert_allclose(params[0, 2], 1.5 * 1.5)  # q3 = q1**2 default
        np.testing.assert_allclose(params[0, 3], 0.15)  # fc
        np.testing.assert_allclose(params[0, 4], 0.25)  # ff
        np.testing.assert_allclose(params[0, 7], 0.04)  # f_N
        np.testing.assert_allclose(params[0, 8], 0.1)  # s_N  (gaussian_width)
        np.testing.assert_allclose(params[0, 9], 0.3)  # eps_N (nucleation_strain)
        assert params[0, 11] == 0.0  # f_N_stress: no stress nucleation unless requested
        assert model.stress_nucleation is False

        # The material columns hold the card's elastic, heating and Voce values, as the
        # baked objects hold them, so the palette kernel reads the same numbers.
        col = {name: i for i, name in enumerate(model.param_row_names)}
        elastic = model.StressModel.elastic
        assert params[0, col["K"]] == elastic.K
        assert params[0, col["mu"]] == elastic.mu
        assert params[0, col["lame"]] == elastic.Lame
        assert params[0, col["lame_2mu"]] == elastic.Lame + 2 * elastic.mu
        assert params[0, col["Cp"]] == 460.0
        assert params[0, col["QT"]] == 0.0
        assert params[0, col["rho"]] == 7800.0
        np.testing.assert_array_equal(
            params[0, col["hardening_sigma0"] :],
            model.StressModel.plastic.default_param_row.values,
        )
        assert model._runtime_elastic and model._runtime_hardening and model._runtime_heating

        idx = model._gtn_group_index.to_numpy()
        assert idx.shape == (1,)
        assert int(idx[0]) == 0

    def test_stress_nucleation_block_configures_the_classical_law(self, taichi_env):
        """``GTN.stress_nucleation`` sets the stress law (Pa) of the model and its palette group."""
        from ticonstit.Mat_Obj_builder import build_material_objects

        block = {"enabled": True, "f_N": 0.02, "s_N": 5.0e7, "sig_N": 8.0e8}
        mat = _voce_gtn_material("voce_stress_nuc", stress_nucleation=block)
        model = build_material_objects([mat])["voce_stress_nuc"]
        assert model.stress_nucleation is True
        assert model._nuc_f_N_stress == 0.02
        assert model._nuc_s_N_stress == 5.0e7
        assert model._nuc_sig_N == 8.0e8
        params = model._gtn_param_field.to_numpy()
        np.testing.assert_array_equal(params[0, 10:13], [8.0e8, 0.02, 5.0e7])

        off = _voce_gtn_material("voce_stress_off", stress_nucleation={**block, "enabled": False})
        assert build_material_objects([off])["voce_stress_off"].stress_nucleation is False

    @pytest.mark.parametrize(
        ("block", "extra", "match"),
        [
            ({"enabled": True, "f_N": 0.02, "sig_N": 8.0e8}, {}, "s_N"),
            ({"f_N": 0.02, "s_N": 5.0e7}, {}, "sig_N"),
            ({"f_N": 0.02, "s_N": 5.0e7, "sig_N": 8.0e8, "mu": 1.0}, {}, "Unsupported"),
            ({"f_N": 0.02, "s_N": 5.0e7, "sig_N": 8.0e8}, {"sig_N": 9.0e8}, "top level"),
        ],
    )
    def test_stress_nucleation_block_is_validated(self, taichi_env, block, extra, match):
        from ticonstit.Mat_Obj_builder import build_material_objects

        mat = _voce_gtn_material("voce_stress_bad", stress_nucleation=block, **extra)
        with pytest.raises(ValueError, match=match):
            build_material_objects([mat])

    def test_palette_supports_multi_group_same_law(self, taichi_env):
        """Two groups with differing GTN parameters share one palette."""
        from ticonstit.GTN_Uni import GTNParamPalette

        groups = [
            {"q1": 1.5, "q2": 1.0, "fc": 0.15, "ff": 0.25, "f_N": 0.04},
            {"q1": 1.25, "q2": 0.9, "fc": 0.10, "ff": 0.30, "f_N": 0.02},
        ]
        # Two elements, one per group.
        palette = GTNParamPalette(groups, group_ids=[0, 1])
        assert palette.n_groups == 2
        # The two groups carry DIFFERENT scalar sets (not a duplicated no-op).
        assert not np.allclose(palette.resolve(0), palette.resolve(1))
        np.testing.assert_array_equal(palette.group_ids, np.array([0, 1], dtype=np.int32))

    def test_missing_required_gtn_key_raises(self, taichi_env):
        from ticonstit.Mat_Obj_builder import build_material_objects

        mat = _voce_gtn_material("voce_missing")
        del mat["GTN"]["ff"]
        with pytest.raises(ValueError, match="ff"):
            build_material_objects([mat])

    def test_canonical_eps_s_keys_accepted(self, taichi_env):
        """``eps_N`` / ``s_N`` are accepted alongside the demo aliases."""
        from ticonstit.Mat_Obj_builder import build_material_objects

        mat = _voce_gtn_material("voce_canon")
        # Replace the aliases with the canonical keys.
        mat["GTN"].pop("nucleation_strain")
        mat["GTN"].pop("gaussian_width")
        mat["GTN"]["eps_N"] = 0.35
        mat["GTN"]["s_N"] = 0.12
        model = build_material_objects([mat])["voce_canon"]
        params = model._gtn_param_field.to_numpy()
        np.testing.assert_allclose(params[0, 8], 0.12)  # s_N
        np.testing.assert_allclose(params[0, 9], 0.35)  # eps_N
