"""tifem and tifft MaterialFactory route through ticonstit's unified builder.

Both apps' ``MaterialFactory.create`` dispatch every constitutive family
through :func:`ticonstit.Mat_Obj_builder.build_materials` (issue #538): the
call partitions and kwargs are pinned with a patched builder, an unknown-family
error surfaces unmodified from ticonstit, and the real builds match a direct
ticonstit ``build_material`` call (rtol 1e-10) or the analytic K/G conversion.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest
import taichi as ti

from tifem.Sim_managers.config.schema import (
    CohesiveParams,
    ElasticParams,
    JohnsonCookParams,
    ThermalMaterialParams,
)
from tifem.Sim_managers.config.schema import (
    MaterialConfig as TifemMaterialConfig,
)
from tifem.Sim_managers.factories.material_factory import (
    MaterialFactory as TifemMaterialFactory,
)
from tifem.Sim_managers.factories.material_factory import (
    _material_config_to_dict,
)
from tifft.Sim_managers.config.schema import MaterialConfig as TifftMaterialConfig
from tifft.Sim_managers.factories import MaterialFactory as TifftMaterialFactory


def _tifem_elastic(material_id: int = 0) -> TifemMaterialConfig:
    return TifemMaterialConfig(
        id=material_id,
        regions=[1],
        type="Elastic",
        Elastic=ElasticParams(E=210.0e9, nu=0.3, rho=7800.0),
    )


def _tifem_hyperelastic(material_id: int = 1) -> TifemMaterialConfig:
    return TifemMaterialConfig(
        id=material_id,
        regions=[2],
        type="HyperElastic",
        HyperElastic={"model": "neo_hookean", "mu": 10.0e6, "kappa": 100.0e6},
    )


def _tifem_cohesive(material_id: int = 2) -> TifemMaterialConfig:
    return TifemMaterialConfig(
        id=material_id,
        regions=[3],
        type="Cohesive",
        Cohesive=CohesiveParams(
            sigma_n=100e6,
            sigma_s=80e6,
            G_Ic=1e3,
            G_IIc=1e3,
            K_n=1e12,
            K_s=1e12,
            law="bilinear",
        ),
    )


def _tifem_johnson_cook(material_id: int = 7) -> TifemMaterialConfig:
    return TifemMaterialConfig(
        id=material_id,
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


def _tifft_elastic_e_nu(material_id: int = 5) -> TifftMaterialConfig:
    return TifftMaterialConfig.model_validate(
        {
            "id": material_id,
            "type": "Elastic",
            "Elastic": {"E": 200e9, "nu": 0.3, "rho": 7800.0},
        }
    )


def _tifft_elastic_k_g(material_id: int = 9, K: float = 1.6e11, G: float = 7.7e10):
    return TifftMaterialConfig.model_validate(
        {
            "id": material_id,
            "type": "Elastic",
            "Elastic": {"K": K, "G": G, "rho": 7800.0},
        }
    )


class TestMaterialFactoryUnifiedBuilderRouting:
    """Both apps' material factories build through ticonstit.build_materials."""

    def test_tifem_material_factory_routes_through_build_material(self):
        """Verifies: tifem's MaterialFactory.create dispatches every
        constitutive branch (elastic/plastic/EVP, HyperElastic, Cohesive)
        through ticonstit's unified ``build_material``/``build_materials``
        entry points instead of calling the legacy
        ``build_material_objects``/``build_hyperelastic_objects``/
        ``build_cohesive_objects`` shims directly.
        Passes when: mocking/patching ``ticonstit.Mat_Obj_builder.build_material``
        (or ``build_materials``) and calling ``MaterialFactory.create`` with an
        elastic, a HyperElastic, and a Cohesive material shows the unified
        entry point is invoked (directly or via the family-aware shim) and the
        returned mapping is unchanged in shape and content.
        """
        elastic = _tifem_elastic(material_id=0)
        hyper = _tifem_hyperelastic(material_id=1)
        cohesive = _tifem_cohesive(material_id=2)

        with patch("ticonstit.Mat_Obj_builder.build_materials") as mock_build:
            mock_build.side_effect = [
                {1: "hyper-sentinel"},
                {2: "cohesive-sentinel"},
                {0: "evp-sentinel"},
            ]
            result = TifemMaterialFactory.create([elastic, hyper, cohesive])

        # Three partitions -> three unified-entry calls (hyperelastic,
        # cohesive, evp-or-gtn), in that order (matches the factory's
        # partition-build order).
        assert mock_build.call_count == 3
        call_families = [kwargs.get("family") for _, kwargs in mock_build.call_args_list]
        assert call_families == ["hyperelastic", "cohesive", None]

        # Each call's first positional arg is the raw materials list for its
        # own partition (never mixed across families).
        hyper_call_args, _ = mock_build.call_args_list[0]
        cohesive_call_args, _ = mock_build.call_args_list[1]
        evp_call_args, _ = mock_build.call_args_list[2]
        assert len(hyper_call_args[0]) == 1
        assert hyper_call_args[0][0]["HyperElastic"]["mu"] == pytest.approx(10.0e6)
        assert len(cohesive_call_args[0]) == 1
        assert cohesive_call_args[0][0]["type"] == "Cohesive"
        assert len(evp_call_args[0]) == 1
        assert evp_call_args[0][0]["type"] == "Elastic"

        # The merged mapping is exactly the union of what the three unified
        # calls returned.
        assert result == {
            1: "hyper-sentinel",
            2: "cohesive-sentinel",
            0: "evp-sentinel",
        }

    def test_tifft_material_factory_routes_through_build_material(self):
        """Verifies: tifft's MaterialFactory.create small_strain path
        dispatches through ``ticonstit.Mat_Obj_builder.build_material``/
        ``build_materials`` rather than calling ``build_material_objects``
        directly.
        Passes when: patching ``ticonstit.Mat_Obj_builder.build_material``
        (or ``build_materials``) and calling ``MaterialFactory.create`` for a
        small-strain Elastic material shows the unified entry point is
        invoked with the is_eng / Stress_Update_Flag / ti_type defaults and
        the resulting ``{material_id: model}`` mapping is returned unchanged.
        """
        cfg = _tifft_elastic_e_nu(material_id=5)

        with patch("ticonstit.Mat_Obj_builder.build_materials") as mock_build:
            mock_build.return_value = {5: "sentinel"}
            result = TifftMaterialFactory.create([cfg])

        mock_build.assert_called_once()
        args, kwargs = mock_build.call_args
        raw_list = args[0]
        assert len(raw_list) == 1
        assert raw_list[0]["id"] == 5
        assert raw_list[0]["type"] == "Elastic"
        # Defaults: is_eng=2, Closest_Point_Projection, ti.f64.
        assert kwargs["is_eng"] == 2
        assert kwargs["Stress_Update_Flag"] == "Closest_Point_Projection"
        assert kwargs["ti_type"] is ti.f64
        assert "family" not in kwargs  # inference, not a forced family
        assert result == {5: "sentinel"}

    def test_unknown_family_error_surfaces_from_ticonstit(self):
        """Verifies: an unknown material family raises ticonstit's own error.

        Passes when: with ``build_materials`` raising the unknown-family
        ``ValueError``, both apps' ``MaterialFactory.create`` propagate it
        unchanged instead of swallowing or reinterpreting it.
        """
        unknown_family_error = ValueError(
            "Unknown material family 'nope'. Available: ['cohesive', 'evp', 'gtn', 'hyperelastic']"
        )

        with (
            patch(
                "ticonstit.Mat_Obj_builder.build_materials",
                side_effect=unknown_family_error,
            ),
            pytest.raises(ValueError, match=r"Unknown material family 'nope'"),
        ):
            TifemMaterialFactory.create([_tifem_elastic()])

        with (
            patch(
                "ticonstit.Mat_Obj_builder.build_materials",
                side_effect=unknown_family_error,
            ),
            pytest.raises(ValueError, match=r"Unknown material family 'nope'"),
        ):
            TifftMaterialFactory.create([_tifft_elastic_e_nu()])

    def test_factories_match_direct_ticonstit_builds(self):
        """Verifies: the factories build the same objects as ticonstit directly.

        Passes when: the tifem JohnsonCook and Elastic routes match a direct
        ``ticonstit.Mat_Obj_builder.build_material`` call on the same raw dict
        (rtol=1e-10), tifft's bulk-shear {K, G} card converts to the analytic
        {E, nu}, and a mixed-phase tifft list yields one model per id.
        """
        from ticonstit.Mat_Obj_builder import build_material as ticonstit_build_material

        # --- tifem: JohnsonCook EVP route, real (unmocked) build compared
        # param-for-param against a direct ticonstit build_material call on
        # the identical raw dict, independent of the app-level partitioning.
        jc_cfg = _tifem_johnson_cook(material_id=7)
        via_tifem_factory = TifemMaterialFactory.create([jc_cfg])[7]
        direct = ticonstit_build_material(
            _material_config_to_dict(jc_cfg), family="evp", ti_type=ti.f64
        )
        assert type(via_tifem_factory) is type(direct)
        assert (
            pytest.approx(direct.StressModel.elastic.E, rel=1e-10)
            == via_tifem_factory.StressModel.elastic.E
        )
        assert via_tifem_factory.StressModel.elastic.nu == pytest.approx(
            direct.StressModel.elastic.nu, rel=1e-10
        )
        assert via_tifem_factory.StressModel.elastic.rho == pytest.approx(
            direct.StressModel.elastic.rho, rel=1e-10
        )

        # --- tifem: plain Elastic route through the hyperelastic-free,
        # cohesive-free evp partition -- object type unchanged.
        elastic_cfg = _tifem_elastic(material_id=0)
        via_tifem_elastic = TifemMaterialFactory.create([elastic_cfg])[0]
        assert pytest.approx(210.0e9, rel=1e-10) == via_tifem_elastic.StressModel.elastic.E

        # --- tifft: bulk-shear {K, G} -> {E, nu} conversion (schema level)
        # compared to the analytic formula.
        K, G = 1.6e11, 7.7e10
        kg_cfg = _tifft_elastic_k_g(material_id=9, K=K, G=G)
        via_tifft_kg = TifftMaterialFactory.create([kg_cfg])[9]
        expected_E = 9.0 * K * G / (3.0 * K + G)
        expected_nu = (3.0 * K - 2.0 * G) / (2.0 * (3.0 * K + G))
        assert pytest.approx(expected_E, rel=1e-12) == via_tifft_kg.StressModel.elastic.E
        assert via_tifft_kg.StressModel.elastic.nu == pytest.approx(expected_nu, rel=1e-12)

        # --- tifft: mixed-phase list (two Elastic phases) -> a model per id.
        enu_cfg = _tifft_elastic_e_nu(material_id=11)
        mixed = TifftMaterialFactory.create([enu_cfg, _tifft_elastic_k_g(material_id=12)])
        assert set(mixed.keys()) == {11, 12}
