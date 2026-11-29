"""config_from_legacy converts a legacy manager name plus its constructor kwargs into a
validated SimConfig with the matching physics, analysis type and solver."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tifem.Sim_managers.config.migration import (
    _extract_material_from_law,
    _extract_materials,
    _infer_element_type,
    config_from_legacy,
    supported_managers,
)
from tifem.Sim_managers.config.schema import SimConfig


class TestInferElementType:
    @pytest.mark.parametrize(
        "element, expected",
        [
            (type("Hexahedron8R", (), {}), "hex8"),
            (type("Hex20", (), {}), "hex20"),
            (type("Tet4", (), {}), "tet4"),
            (type("Tet10", (), {}), "tet10"),
            ("hex8", "hex8"),
        ],
    )
    def test_infers_element_type(self, element, expected):
        assert _infer_element_type(element) == expected

    def test_unknown_raises(self):
        with pytest.raises(ValueError, match="Cannot infer"):
            _infer_element_type("pyramid5")


class TestExtractMaterial:
    def test_from_law_with_attributes(self):
        JohnsonCook = type("JohnsonCook", (), {"E": 200000.0, "nu": 0.3, "rho": 7800.0})
        law = JohnsonCook()
        mat = _extract_material_from_law(law, material_id=2)
        assert mat.id == 2
        assert mat.Elastic.E == 200000.0
        assert mat.type == "JohnsonCook"

    def test_from_law_fallback(self):
        law = SimpleNamespace()
        mat = _extract_material_from_law(law, material_id=0)
        assert mat.Elastic is not None
        assert mat.Elastic.E == 210000.0

    def test_extract_multiple_laws(self):
        laws = [
            SimpleNamespace(E=210000.0, nu=0.3, rho=7850.0),
            SimpleNamespace(E=70000.0, nu=0.33, rho=2700.0),
        ]
        mats = _extract_materials({"Constitutive_Laws": laws})
        assert len(mats) == 2
        assert mats[0].id == 0
        assert mats[1].id == 1

    def test_extract_no_law_fallback(self):
        mats = _extract_materials({})
        assert len(mats) == 1
        assert mats[0].type == "Elastic"


class TestConfigFromLegacyQSMech:
    def test_basic_qs_mech(self):
        result = config_from_legacy(
            "Sim_QS_Mech",
            mesh_file="cube.inp",
            Element_Type=type("Hexahedron8R", (), {}),
            steps=50,
            sim_name="test_qs",
        )
        assert isinstance(result, SimConfig)
        assert result.name == "test_qs"
        assert result.mesh.element_type == "hex8"
        assert result.physics.mechanics.analysis_type == "quasi_static"
        assert result.solver.mechanical.type == "newton_krylov"
        assert result.solver.time.n_steps == 50


class TestConfigFromLegacyEVPPFF:
    def test_basic_evp_pff(self):
        result = config_from_legacy(
            "Sim_EVP_PFF",
            mesh_file="plate.inp",
            Element_Type=type("Hexahedron8R", (), {}),
            steps=500,
        )
        assert isinstance(result, SimConfig)
        assert result.physics.mechanics.analysis_type == "explicit_dynamic"
        assert result.physics.damage is not None
        assert result.physics.damage.enabled is True
        assert result.physics.damage.model == "phase_field"
        assert result.solver.mechanical.type == "explicit_central_diff"
        assert result.solver.damage is not None


class TestConfigFromLegacyDynGTN:
    def test_dyn_gtn_refuses_without_a_gtn_law(self):
        with pytest.raises(ValueError, match="Sim_Dyn_GTN cannot be converted"):
            config_from_legacy(
                "Sim_Dyn_GTN",
                mesh_file="bar.inp",
                Element_Type=type("Hexahedron8R", (), {}),
                steps=200,
            )


@pytest.mark.parametrize("manager", supported_managers())
def test_no_converter_emits_gtn_damage_without_a_gtn_material(manager):
    """A GTN-damage config needs a card with a GTN block; the manager refuses it otherwise."""
    kwargs = {"mesh_file": "cube.inp", "Element_Type": type("Hexahedron8R", (), {})}
    try:
        config = config_from_legacy(manager, **kwargs)
    except ValueError as exc:
        # Refusing is the honest outcome when the legacy arguments carry no GTN law.
        assert "GTN" in str(exc)
        return
    damage = config.physics.damage
    if damage is not None and damage.enabled and damage.model == "gtn":
        assert any(material.GTN is not None for material in config.materials)


class TestConfigFromLegacyViscoplastic:
    def test_basic_viscoplastic(self):
        result = config_from_legacy(
            "Sim_ViscoPlastic",
            mesh_file="taylor.inp",
            Element_Type=type("Hexahedron8R", (), {}),
            target_time=1e-4,
            sim_name="taylor",
        )
        assert isinstance(result, SimConfig)
        assert result.name == "taylor"
        assert result.physics.mechanics.analysis_type == "explicit_dynamic"
        assert result.solver.time.dt == "auto"
        assert result.physics.damage is None


class TestConfigFromLegacyHeat:
    def test_heat_implicit(self):
        result = config_from_legacy("SimHeatImplicit")
        assert isinstance(result, SimConfig)
        assert result.physics.mechanics.enabled is False
        assert result.physics.thermal is not None
        assert result.physics.thermal.enabled is True
        assert result.solver.thermal is not None
        assert result.solver.thermal.type == "implicit"

    def test_heat_explicit(self):
        result = config_from_legacy("SimHeatExplicit")
        assert isinstance(result, SimConfig)
        assert result.solver.thermal.type == "explicit"
        assert result.solver.time.dt == "auto"


class TestConfigFromLegacyUnified:
    def test_basic_unified(self):
        result = config_from_legacy(
            "Sim_Unified",
            solver_config={"dt_base": 0.005, "enable_adaptive": True},
        )
        assert isinstance(result, SimConfig)
        assert result.physics.thermal is not None
        assert result.physics.thermal.enabled is True
        assert result.solver.time.dt == 0.005
        assert result.solver.time.adaptive.enabled is True


class TestConfigFromLegacyEdgeCases:
    def test_unknown_manager_raises(self):
        with pytest.raises(ValueError, match="Unknown manager"):
            config_from_legacy("Sim_DoesNotExist")

    def test_supported_managers_list(self):
        managers = supported_managers()
        assert "Sim_QS_Mech" in managers
        assert "Sim_EVP_PFF" in managers
        assert "Sim_Dyn_GTN" in managers
        assert "Sim_ViscoPlastic" in managers
        assert "SimHeatImplicit" in managers
        assert "SimHeatExplicit" in managers
        assert "Sim_Unified" in managers
        assert len(managers) == 8
