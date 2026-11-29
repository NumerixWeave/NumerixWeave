"""``Physical`` block reconciliation with its mirrors, and the SimConfig density/cp gates.

``Physical`` owns rho / cp / taylor_quinney; ``Elastic.rho``, ``EOS.rho0``,
``Thermal.specific_heat`` and ``Thermal.QT_factor`` mirror it, and a
disagreement between the two is an error rather than a precedence rule.
"""

import math

import pytest
from pydantic import ValidationError

from tifem.Sim_managers.config.predicates import (
    material_requires_specific_heat,
    material_resolves_density,
    material_resolves_specific_heat,
    requires_specific_heat,
)
from tifem.Sim_managers.config.schema import (
    CohesiveParams,
    ElasticAnisotropicParams,
    ElasticParams,
    EOSParams,
    JohnsonCookParams,
    MaterialConfig,
    NeoHookeanParams,
    PhysicalParams,
    SimConfig,
    ThermalMaterialParams,
)

STEEL_RHO = 7850.0
COPPER_RHO = 8930.0

C_VOIGT = [
    [180.0e9, 6.0e9, 6.0e9, 0.0, 0.0, 0.0],
    [6.0e9, 12.0e9, 6.0e9, 0.0, 0.0, 0.0],
    [6.0e9, 6.0e9, 12.0e9, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 5.0e9, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 5.0e9, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 5.0e9],
]


def elastic(**kw) -> ElasticParams:
    """An isotropic elastic block; ``rho`` only when the caller asks for it."""
    return ElasticParams(E=200.0e9, nu=0.3, **kw)


def eos(**kw) -> EOSParams:
    """A Mie-Grueneisen block; ``rho0`` only when the caller asks for it."""
    return EOSParams(C0=3940.0, S1=1.489, gamma0=2.02, **kw)


def plastic() -> JohnsonCookParams:
    """A Johnson-Cook block, required to make an ``EOS`` block admissible."""
    return JohnsonCookParams(A=90.0e6, B=292.0e6, n=0.31)


def material(**kw) -> MaterialConfig:
    """A material carrying whatever blocks the caller passes."""
    return MaterialConfig(id=3, regions=[1], type="Elastic", **kw)


def reason(exc_info) -> str:
    """The single validation error message out of a pydantic wrapper."""
    errors = exc_info.value.errors()
    assert len(errors) == 1, errors
    return errors[0]["msg"]


class TestPhysicalParamsDeclaration:
    """The block's own field contract."""

    @pytest.mark.parametrize(
        ("kwargs", "field"),
        [
            ({"rho": 0.0}, "rho"),
            ({"cp": 0.0}, "cp"),
            ({"taylor_quinney": -0.1}, "taylor_quinney"),
            ({"taylor_quinney": 1.1}, "taylor_quinney"),
        ],
    )
    def test_out_of_range_values_rejected(self, kwargs, field):
        """Density and specific heat are strictly positive; 0 <= beta <= 1."""
        with pytest.raises(ValidationError) as exc_info:
            PhysicalParams(**kwargs)
        assert exc_info.value.errors()[0]["loc"] == (field,)

    def test_unknown_key_rejected(self):
        """``extra='forbid'``: a typo is a loud error, not a silently ignored key."""
        with pytest.raises(ValidationError):
            PhysicalParams(density=STEEL_RHO)

    def test_declared_before_every_constitutive_block(self):
        """The GUI renders the material form in ``model_fields`` order."""
        names = list(MaterialConfig.model_fields)
        constitutive = ("Elastic", "Plastic", "HyperElastic", "Thermal", "EOS", "Cohesive")
        assert all(names.index("Physical") < names.index(block) for block in constitutive)


class TestMirrorsAreOptional:
    def test_elastic_anisotropic_rho_optional(self):
        assert ElasticAnisotropicParams(model="anisotropic", C_voigt=C_VOIGT).rho is None

    def test_specific_heat_has_no_default(self):
        """The old 460.0 was one of four disagreeing defaults for the same quantity."""
        assert ThermalMaterialParams().specific_heat is None


class TestFourShapesDensityViaElastic:
    """rho, mirrored by ``Elastic.rho``."""

    def test_mirror_only_seeds_physical(self):
        mat = material(Elastic=elastic(rho=STEEL_RHO))
        assert mat.Physical is not None
        assert mat.Physical.rho == STEEL_RHO
        assert mat.Elastic.rho == STEEL_RHO

    def test_physical_only_fills_mirror(self):
        mat = material(Physical=PhysicalParams(rho=STEEL_RHO), Elastic=elastic())
        assert mat.Elastic.rho == STEEL_RHO
        assert mat.Physical.rho == STEEL_RHO

    def test_both_agreeing_is_a_no_op(self):
        mat = material(Physical=PhysicalParams(rho=STEEL_RHO), Elastic=elastic(rho=STEEL_RHO))
        assert (mat.Physical.rho, mat.Elastic.rho) == (STEEL_RHO, STEEL_RHO)

    def test_both_disagreeing_raises_naming_material_and_both_values(self):
        with pytest.raises(ValidationError) as exc_info:
            material(Physical=PhysicalParams(rho=STEEL_RHO), Elastic=elastic(rho=7830.0))
        msg = reason(exc_info)
        assert "id=3" in msg
        assert "7850.0" in msg and "7830.0" in msg
        assert "Physical.rho" in msg and "Elastic.rho" in msg

    def test_neither_present_is_a_no_op(self):
        """Requiredness is decided where ``analysis_type`` is visible, not here."""
        mat = MaterialConfig(id=3, regions=[1], type="HyperElastic")
        assert mat.Physical is None


class TestFourShapesDensityViaEOS:
    """rho, mirrored by ``EOS.rho0``."""

    def test_mirror_only_seeds_physical(self):
        mat = material(Elastic=elastic(rho=COPPER_RHO), Plastic=plastic(), EOS=eos(rho0=COPPER_RHO))
        assert mat.Physical.rho == COPPER_RHO

    def test_physical_only_fills_mirror(self):
        mat = material(
            Physical=PhysicalParams(rho=COPPER_RHO),
            Elastic=elastic(),
            Plastic=plastic(),
            EOS=eos(),
        )
        assert mat.EOS.rho0 == COPPER_RHO
        assert mat.Elastic.rho == COPPER_RHO

    def test_both_agreeing_is_a_no_op(self):
        mat = material(
            Physical=PhysicalParams(rho=COPPER_RHO),
            Elastic=elastic(rho=COPPER_RHO),
            Plastic=plastic(),
            EOS=eos(rho0=COPPER_RHO),
        )
        assert mat.EOS.rho0 == COPPER_RHO

    def test_both_disagreeing_raises(self):
        with pytest.raises(ValidationError) as exc_info:
            material(
                Physical=PhysicalParams(rho=COPPER_RHO),
                Elastic=elastic(rho=COPPER_RHO),
                Plastic=plastic(),
                EOS=eos(rho0=STEEL_RHO),
            )
        msg = reason(exc_info)
        assert "EOS.rho0" in msg and "8930.0" in msg and "7850.0" in msg
        assert "pre-compressed" in msg


class TestFourShapesSpecificHeat:
    """cp, mirrored by ``Thermal.specific_heat``."""

    def test_mirror_only_seeds_physical(self):
        mat = material(
            Elastic=elastic(rho=STEEL_RHO), Thermal=ThermalMaterialParams(specific_heat=460.0)
        )
        assert mat.Physical.cp == 460.0

    def test_physical_only_fills_mirror(self):
        mat = material(
            Physical=PhysicalParams(rho=STEEL_RHO, cp=460.0),
            Elastic=elastic(),
            Thermal=ThermalMaterialParams(),
        )
        assert mat.Thermal.specific_heat == 460.0

    def test_both_agreeing_is_a_no_op(self):
        mat = material(
            Physical=PhysicalParams(rho=STEEL_RHO, cp=460.0),
            Elastic=elastic(rho=STEEL_RHO),
            Thermal=ThermalMaterialParams(specific_heat=460.0),
        )
        assert mat.Thermal.specific_heat == 460.0

    def test_both_disagreeing_raises(self):
        with pytest.raises(ValidationError) as exc_info:
            material(
                Physical=PhysicalParams(rho=STEEL_RHO, cp=460.0),
                Elastic=elastic(rho=STEEL_RHO),
                Thermal=ThermalMaterialParams(specific_heat=385.0),
            )
        msg = reason(exc_info)
        assert "Physical.cp" in msg and "460.0" in msg and "385.0" in msg

    def test_cp_is_declarable_without_a_thermal_block(self):
        """Adiabatic (Taylor-Quinney) heating needs cp with no thermal PDE running."""
        mat = material(Physical=PhysicalParams(rho=STEEL_RHO, cp=460.0), Elastic=elastic())
        assert mat.Thermal is None
        assert mat.Physical.cp == 460.0


class TestFourShapesTaylorQuinney:
    """taylor_quinney, mirrored by ``Thermal.QT_factor``."""

    def test_mirror_only_seeds_physical(self):
        mat = material(
            Elastic=elastic(rho=STEEL_RHO),
            Thermal=ThermalMaterialParams(specific_heat=460.0, QT_factor=0.85),
        )
        assert mat.Physical.taylor_quinney == 0.85

    def test_physical_only_fills_mirror(self):
        mat = material(
            Physical=PhysicalParams(rho=STEEL_RHO, taylor_quinney=0.5),
            Elastic=elastic(),
            Thermal=ThermalMaterialParams(specific_heat=460.0),
        )
        assert mat.Thermal.QT_factor == 0.5

    def test_both_agreeing_is_a_no_op(self):
        mat = material(
            Physical=PhysicalParams(rho=STEEL_RHO, taylor_quinney=0.9),
            Elastic=elastic(rho=STEEL_RHO),
            Thermal=ThermalMaterialParams(specific_heat=460.0, QT_factor=0.9),
        )
        assert mat.Thermal.QT_factor == 0.9

    def test_both_disagreeing_raises(self):
        with pytest.raises(ValidationError) as exc_info:
            material(
                Physical=PhysicalParams(rho=STEEL_RHO, taylor_quinney=0.5),
                Elastic=elastic(rho=STEEL_RHO),
                Thermal=ThermalMaterialParams(specific_heat=460.0, QT_factor=0.9),
            )
        assert "Thermal.QT_factor" in reason(exc_info)

    def test_defaulted_qt_factor_is_a_target_not_a_source(self):
        """A default nobody wrote (QT_factor=0.9) is not reported as a disagreement."""
        mat = material(
            Physical=PhysicalParams(rho=STEEL_RHO, taylor_quinney=0.5),
            Elastic=elastic(),
            Thermal=ThermalMaterialParams(specific_heat=460.0),
        )
        assert mat.Thermal.QT_factor == 0.5

    def test_defaulted_qt_factor_does_not_seed_physical(self):
        """An unmigrated material keeps the historical 0.9 and claims nothing."""
        mat = material(
            Elastic=elastic(rho=STEEL_RHO),
            Thermal=ThermalMaterialParams(specific_heat=460.0),
        )
        assert mat.Thermal.QT_factor == 0.9
        assert mat.Physical.taylor_quinney is None

    @pytest.mark.parametrize(
        "thermal_qt,physical_qt,expected",
        [(None, None, None), (0.9, None, 0.9), (0.65, None, 0.65), (None, 0.55, 0.55)],
        ids=["default", "explicit-default", "explicit-other", "physical-override"],
    )
    def test_json_roundtrip_preserves_qt_declarations(self, thermal_qt, physical_qt, expected):
        thermal = {"specific_heat": 460.0}
        if thermal_qt is not None:
            thermal["QT_factor"] = thermal_qt
        mat = material(
            Physical=PhysicalParams(rho=STEEL_RHO, taylor_quinney=physical_qt),
            Elastic=elastic(),
            Thermal=ThermalMaterialParams.model_validate(thermal),
        )
        normalized = mat.model_dump(mode="json")
        assert normalized["Physical"]["taylor_quinney"] == expected
        assert normalized["Thermal"].get("QT_factor") == expected
        assert mat.model_dump()["Thermal"]["QT_factor"] == (0.9 if expected is None else expected)
        assert MaterialConfig.model_validate(normalized).model_dump(mode="json") == normalized

    def test_json_validation_rejects_conflicting_qt_declarations(self):
        normalized = material(
            Physical=PhysicalParams(rho=STEEL_RHO, taylor_quinney=0.55),
            Elastic=elastic(),
            Thermal=ThermalMaterialParams(specific_heat=460.0),
        ).model_dump(mode="json")
        normalized["Thermal"]["QT_factor"] = 0.9
        with pytest.raises(
            ValidationError, match=r"Physical\.taylor_quinney.*disagrees.*Thermal\.QT_factor"
        ):
            MaterialConfig.model_validate(normalized)


class TestMultipleMirrorsOfTheSameQuantity:
    """``Elastic.rho`` and ``EOS.rho0`` are two mirrors of one density."""

    def test_agreeing_mirrors_seed_physical(self):
        mat = material(Elastic=elastic(rho=COPPER_RHO), Plastic=plastic(), EOS=eos(rho0=COPPER_RHO))
        assert mat.Physical.rho == COPPER_RHO

    def test_disagreeing_mirrors_raise_without_picking_a_winner(self):
        with pytest.raises(ValidationError) as exc_info:
            material(Elastic=elastic(rho=COPPER_RHO), Plastic=plastic(), EOS=eos(rho0=STEEL_RHO))
        msg = reason(exc_info)
        assert "id=3" in msg
        assert "Elastic.rho" in msg and "EOS.rho0" in msg
        assert "8930.0" in msg and "7850.0" in msg

    def test_one_mirror_seeds_the_other(self):
        """``EOS.rho0`` is derived, so declaring the density once is enough."""
        mat = material(Elastic=elastic(rho=COPPER_RHO), Plastic=plastic(), EOS=eos())
        assert mat.EOS.rho0 == COPPER_RHO


class TestMandatoryDensityClauses:
    """The holes that making the mirrors optional would otherwise open."""

    def test_eos_without_any_density_raises_rather_than_defaulting_to_water(self):
        """``exclude_none=True`` would drop rho0 and the EOS would assume 1000.0."""
        with pytest.raises(ValidationError) as exc_info:
            MaterialConfig(
                id=4,
                regions=[1],
                type="JohnsonCook",
                Plastic=plastic(),
                EOS=eos(),
            )
        msg = reason(exc_info)
        assert "id=4" in msg
        assert "1000.0" in msg and "water" in msg

    def test_elastic_without_any_density_raises(self):
        """Pre-existing invariant: an ``Elastic`` block always had a density."""
        with pytest.raises(ValidationError) as exc_info:
            material(Elastic=elastic())
        msg = reason(exc_info)
        assert "id=3" in msg
        assert "no density from any source" in msg

    def test_physical_without_rho_does_not_satisfy_an_elastic_block(self):
        """A ``Physical`` block carrying only cp is still no density."""
        with pytest.raises(ValidationError) as exc_info:
            material(Physical=PhysicalParams(cp=460.0), Elastic=elastic())
        assert "no density from any source" in reason(exc_info)


class TestNoBlockIsEverCreated:
    """Back-fill writes into existing blocks only."""

    def test_hyperelastic_material_does_not_sprout_an_elastic_block(self):
        """That parasitic pattern is what the ``Physical`` block exists to remove."""
        mat = MaterialConfig(
            id=0,
            regions=[1],
            type="HyperElastic",
            Physical=PhysicalParams(rho=1000.0),
            HyperElastic=NeoHookeanParams(mu=1.0e6, kappa=2.0e9),
        )
        assert mat.Elastic is None
        assert mat.EOS is None
        assert mat.Physical.rho == 1000.0

    def test_cp_does_not_sprout_a_thermal_block(self):
        mat = material(Physical=PhysicalParams(rho=STEEL_RHO, cp=460.0), Elastic=elastic())
        assert mat.Thermal is None


class TestComparisonTolerance:
    """``math.isclose(rel_tol=1e-12)``, not ``==``."""

    def test_last_bit_noise_is_not_a_disagreement(self):
        """The GUI round-trips values through a unit conversion."""
        nudged = math.nextafter(STEEL_RHO, math.inf)
        assert nudged != STEEL_RHO
        mat = material(Physical=PhysicalParams(rho=STEEL_RHO), Elastic=elastic(rho=nudged))
        assert mat.Physical.rho == STEEL_RHO

    def test_a_real_disagreement_still_raises(self):
        with pytest.raises(ValidationError):
            material(Physical=PhysicalParams(rho=STEEL_RHO), Elastic=elastic(rho=7849.0))


class TestValidatorPlacementAndMode:
    """Where and how the validator runs is load-bearing, not incidental."""

    def test_runs_for_direct_construction_from_model_instances(self):
        """A ``mode='before'`` hook would see a model, not a dict, and skip this."""
        mat = MaterialConfig(
            id=3, regions=[1], type="Elastic", Elastic=ElasticParams(E=200.0e9, nu=0.3, rho=7850.0)
        )
        assert mat.Physical is not None and mat.Physical.rho == STEEL_RHO

    def test_runs_for_model_validate_from_a_dict(self):
        mat = MaterialConfig.model_validate(
            {
                "id": 3,
                "regions": [1],
                "type": "Elastic",
                "Elastic": {"E": 200.0e9, "nu": 0.3, "rho": STEEL_RHO},
            }
        )
        assert mat.Physical.rho == STEEL_RHO

    def test_structural_error_wins_over_the_density_error(self):
        """Declared last, so a Cohesive+Elastic material reports the real problem."""
        with pytest.raises(ValidationError) as exc_info:
            MaterialConfig(
                id=1,
                regions=[1],
                type="Cohesive",
                Elastic=elastic(),
                Cohesive=CohesiveParams(
                    sigma_n=1.0e8, sigma_s=1.0e8, G_Ic=100.0, G_IIc=100.0, K_n=1.0e13, K_s=1.0e13
                ),
            )
        assert "Cohesive cannot be combined with Elastic" in reason(exc_info)

    def test_reconciled_material_survives_a_dump_and_revalidate_round_trip(self):
        """Mutating ``self`` must be idempotent, not a one-way door."""
        mat = material(
            Elastic=elastic(rho=STEEL_RHO),
            Thermal=ThermalMaterialParams(specific_heat=460.0, QT_factor=0.9),
        )
        again = MaterialConfig.model_validate(mat.model_dump(exclude_none=True))
        assert again.Physical.rho == STEEL_RHO
        assert again.Elastic.rho == mat.Elastic.rho
        assert again.Thermal.specific_heat == mat.Thermal.specific_heat


class TestBackFillIsInvisibleToTheMaterialDump:
    """ticonstit reads the dumped dict and must keep seeing the mirrors."""

    def test_dump_of_a_migrated_material_carries_every_mirror(self):
        from tifem.Sim_managers.factories.material_factory import _material_config_to_dict

        migrated = material(
            Physical=PhysicalParams(rho=COPPER_RHO, cp=385.0, taylor_quinney=0.9),
            Elastic=elastic(),
            Plastic=plastic(),
            Thermal=ThermalMaterialParams(),
            EOS=eos(),
        )
        dumped = _material_config_to_dict(migrated)
        assert dumped["Elastic"]["rho"] == COPPER_RHO
        assert dumped["EOS"]["params"]["rho0"] == COPPER_RHO
        assert dumped["Thermal"]["specific_heat"] == 385.0
        assert dumped["Thermal"]["QT_factor"] == 0.9

    def test_migrated_and_unmigrated_materials_dump_identically(self):
        from tifem.Sim_managers.factories.material_factory import _material_config_to_dict

        unmigrated = material(
            Elastic=elastic(rho=COPPER_RHO),
            Plastic=plastic(),
            Thermal=ThermalMaterialParams(specific_heat=385.0, QT_factor=0.9),
            EOS=eos(rho0=COPPER_RHO),
        )
        migrated = material(
            Physical=PhysicalParams(rho=COPPER_RHO, cp=385.0, taylor_quinney=0.9),
            Elastic=elastic(),
            Plastic=plastic(),
            Thermal=ThermalMaterialParams(),
            EOS=eos(),
        )
        assert _material_config_to_dict(unmigrated) == _material_config_to_dict(migrated)


def _base_config(**overrides) -> dict:
    """Minimal valid SimConfig dict; callers override analysis / materials."""
    cfg = {
        "name": "physical_gate_test",
        "mesh": {"file": "mesh.inp", "element_type": "hex8"},
        "physics": {
            "mechanics": {
                "analysis_type": "quasi_static",
                "formulation": "total_lagrangian",
            },
        },
        "materials": [
            {
                "id": 0,
                "regions": [1],
                "type": "Elastic",
                "Elastic": {"E": 210.0e9, "nu": 0.3, "rho": 7850.0},
            }
        ],
        "boundary_conditions": {
            "dirichlet": [
                {
                    "field": "displacement",
                    "region": "bottom",
                    "components": ["x", "y", "z"],
                    "value": 0.0,
                }
            ]
        },
        "solver": {"time": {"total": 1.0, "dt": 0.001}},
    }
    for key, value in overrides.items():
        cfg[key] = value
    return cfg


def _reasons(exc_info: pytest.ExceptionInfo) -> str:
    errors = exc_info.value.errors()
    assert len(errors) >= 1, errors
    return " | ".join(e["msg"] for e in errors)


class TestDensityRequiredForDynamics:
    """``_validate_density_required_for_dynamics``."""

    def test_missing_density_on_explicit_dynamic_names_material_and_source_phrase(self):
        """HyperElastic-only material has no density from any source under dynamics."""
        cfg = _base_config(
            physics={
                "mechanics": {
                    "analysis_type": "explicit_dynamic",
                    "formulation": "total_lagrangian",
                },
            },
            materials=[
                {
                    "id": 7,
                    "regions": [1],
                    "type": "HyperElastic",
                    "HyperElastic": {"model": "neo_hookean", "mu": 1.0e6, "kappa": 2.0e9},
                }
            ],
            solver={
                "time": {"total": 1.0e-4, "dt": 1.0e-7},
                "mechanical": {"type": "explicit_central_diff"},
            },
        )
        with pytest.raises(ValidationError) as exc_info:
            SimConfig.model_validate(cfg)
        msg = _reasons(exc_info)
        assert "no density from any source" in msg
        assert "7" in msg
        assert "add a Physical block" not in msg
        assert "add a `Physical` block" not in msg

    def test_missing_density_on_implicit_dynamic_names_material(self):
        """The density gate covers implicit_dynamic as well as explicit_dynamic."""
        cfg = _base_config(
            physics={
                "mechanics": {
                    "analysis_type": "implicit_dynamic",
                    "formulation": "total_lagrangian",
                },
            },
            materials=[
                {
                    "id": 4,
                    "regions": [1],
                    "type": "HyperElastic",
                    "HyperElastic": {"model": "neo_hookean", "mu": 1.0e6, "kappa": 2.0e9},
                }
            ],
            solver={"time": {"total": 1.0e-3, "dt": 1.0e-5}},
        )
        with pytest.raises(ValidationError) as exc_info:
            SimConfig.model_validate(cfg)
        msg = _reasons(exc_info)
        assert "no density from any source" in msg
        assert "4" in msg
        assert "implicit_dynamic" in msg

    def test_multiple_materials_missing_density_are_all_named(self):
        """All density-free material ids appear together under dynamics."""
        cfg = _base_config(
            physics={
                "mechanics": {
                    "analysis_type": "explicit_dynamic",
                    "formulation": "total_lagrangian",
                },
            },
            materials=[
                {
                    "id": 1,
                    "regions": [1],
                    "type": "HyperElastic",
                    "HyperElastic": {"model": "neo_hookean", "mu": 1.0e6, "kappa": 2.0e9},
                },
                {
                    "id": 2,
                    "regions": [2],
                    "type": "HyperElastic",
                    "HyperElastic": {"model": "neo_hookean", "mu": 2.0e6, "kappa": 3.0e9},
                },
            ],
            solver={
                "time": {"total": 1.0e-4, "dt": 1.0e-7},
                "mechanical": {"type": "explicit_central_diff"},
            },
        )
        with pytest.raises(ValidationError) as exc_info:
            SimConfig.model_validate(cfg)
        msg = _reasons(exc_info)
        assert "no density from any source" in msg
        assert "1" in msg and "2" in msg

    def test_cohesive_not_exempt_under_dynamics(self):
        """Cohesive materials must still resolve a density under dynamics."""
        cfg = _base_config(
            physics={
                "mechanics": {
                    "analysis_type": "explicit_dynamic",
                    "formulation": "total_lagrangian",
                },
            },
            materials=[
                {
                    "id": 9,
                    "regions": [1],
                    "type": "Cohesive",
                    "Cohesive": {
                        "sigma_n": 10.0,
                        "sigma_s": 10.0,
                        "G_Ic": 1.0,
                        "G_IIc": 1.0,
                        "K_n": 1e6,
                        "K_s": 1e6,
                    },
                }
            ],
            solver={
                "time": {"total": 1.0e-4, "dt": 1.0e-7},
                "mechanical": {"type": "explicit_central_diff"},
            },
        )
        with pytest.raises(ValidationError) as exc_info:
            SimConfig.model_validate(cfg)
        msg = _reasons(exc_info)
        assert "no density from any source" in msg
        assert "9" in msg

    def test_elastic_rho_only_still_passes_under_dynamics(self):
        """Back-fill seeds Physical — unmigrated Elastic.rho configs stay green."""
        cfg = _base_config(
            physics={
                "mechanics": {
                    "analysis_type": "explicit_dynamic",
                    "formulation": "total_lagrangian",
                },
            },
            solver={
                "time": {"total": 1.0e-4, "dt": 1.0e-7},
                "mechanical": {"type": "explicit_central_diff"},
            },
        )
        sim = SimConfig.model_validate(cfg)
        assert material_resolves_density(sim.materials[0])
        assert sim.materials[0].Physical is not None
        assert sim.materials[0].Physical.rho == 7850.0

    def test_quasi_static_does_not_require_density(self):
        """QS can still load a density-free HyperElastic material."""
        cfg = _base_config(
            materials=[
                {
                    "id": 0,
                    "regions": [1],
                    "type": "HyperElastic",
                    "HyperElastic": {"model": "neo_hookean", "mu": 1.0e6, "kappa": 2.0e9},
                }
            ],
        )
        sim = SimConfig.model_validate(cfg)
        assert not material_resolves_density(sim.materials[0])


class TestCpRequiredForPlasticWork:
    """``_validate_cp_required_for_plastic_work``."""

    def test_missing_cp_on_plastic_material_names_material(self):
        """Plastic without Thermal.specific_heat / Physical.cp fails loud."""
        cfg = _base_config(
            materials=[
                {
                    "id": 3,
                    "regions": [1],
                    "type": "JohnsonCook",
                    "Elastic": {"E": 210.0e9, "nu": 0.3, "rho": 7850.0},
                    "Plastic": {
                        "A": 350.0e6,
                        "B": 525.0e6,
                        "n": 0.45,
                    },
                }
            ],
        )
        with pytest.raises(ValidationError) as exc_info:
            SimConfig.model_validate(cfg)
        msg = _reasons(exc_info)
        assert "3" in msg
        assert "specific heat" in msg.lower() or "Physical.cp" in msg
        assert material_requires_specific_heat(type("M", (), {"Plastic": object(), "GTN": None})())

    def test_missing_cp_on_gtn_material_names_material(self):
        """GTN without Thermal.specific_heat / Physical.cp fails loud."""
        cfg = _base_config(
            physics={
                "mechanics": {
                    "analysis_type": "quasi_static",
                    "formulation": "total_lagrangian",
                },
                "damage": {"enabled": True, "model": "gtn"},
            },
            materials=[
                {
                    "id": 5,
                    "regions": [1],
                    "type": "Elastic",
                    "Elastic": {"E": 210.0e9, "nu": 0.3, "rho": 7850.0},
                    "GTN": {"fc": 0.1, "ff": 0.3},
                }
            ],
        )
        with pytest.raises(ValidationError) as exc_info:
            SimConfig.model_validate(cfg)
        msg = _reasons(exc_info)
        assert "5" in msg
        assert "specific heat" in msg.lower() or "Physical.cp" in msg

    def test_multiple_materials_missing_cp_are_all_named(self):
        """All Plastic/GTN materials missing cp are reported together."""
        cfg = _base_config(
            materials=[
                {
                    "id": 10,
                    "regions": [1],
                    "type": "JohnsonCook",
                    "Elastic": {"E": 210.0e9, "nu": 0.3, "rho": 7850.0},
                    "Plastic": {"A": 350.0e6, "B": 525.0e6, "n": 0.45},
                },
                {
                    "id": 11,
                    "regions": [2],
                    "type": "JohnsonCook",
                    "Elastic": {"E": 100.0e9, "nu": 0.3, "rho": 2700.0},
                    "Plastic": {"A": 100.0e6, "B": 200.0e6, "n": 0.3},
                },
            ],
        )
        with pytest.raises(ValidationError) as exc_info:
            SimConfig.model_validate(cfg)
        msg = _reasons(exc_info)
        assert "10" in msg and "11" in msg
        assert "specific heat" in msg.lower() or "Physical.cp" in msg

    def test_thermal_specific_heat_mirror_still_passes(self):
        """Unmigrated Thermal.specific_heat seeds Physical.cp."""
        cfg = _base_config(
            materials=[
                {
                    "id": 0,
                    "regions": [1],
                    "type": "JohnsonCook",
                    "Elastic": {"E": 210.0e9, "nu": 0.3, "rho": 7850.0},
                    "Plastic": {"A": 350.0e6, "B": 525.0e6, "n": 0.45},
                    "Thermal": {"specific_heat": 460.0, "QT_factor": 0.9},
                }
            ],
        )
        sim = SimConfig.model_validate(cfg)
        assert requires_specific_heat(sim)
        assert material_resolves_specific_heat(sim.materials[0])
        assert sim.materials[0].Physical.cp == 460.0

    def test_physical_cp_without_thermal_block_passes(self):
        """Adiabatic shape: Physical.cp alone, no Thermal block."""
        cfg = _base_config(
            materials=[
                {
                    "id": 0,
                    "regions": [1],
                    "type": "JohnsonCook",
                    "Physical": {"rho": 7850.0, "cp": 450.0, "taylor_quinney": 0.9},
                    "Elastic": {"E": 210.0e9, "nu": 0.3},
                    "Plastic": {"A": 350.0e6, "B": 525.0e6, "n": 0.45},
                }
            ],
        )
        sim = SimConfig.model_validate(cfg)
        assert sim.materials[0].Thermal is None
        assert sim.materials[0].Physical.cp == 450.0


@pytest.mark.parametrize("invalid", [0.0, -2.0, math.nan, math.inf, -math.inf])
def test_initial_material_temperature_requires_finite_positive_kelvin(invalid):
    with pytest.raises(ValidationError, match="initial_temperature"):
        ThermalMaterialParams(initial_temperature=invalid)


def test_initial_material_temperature_serializes_only_when_authored():
    from tifem.Sim_managers.factories.material_factory import _material_config_to_dict

    absent = material(Thermal=ThermalMaterialParams())
    assert "initial_temperature" not in absent.model_dump(mode="json")["Thermal"]
    authored = material(Thermal=ThermalMaterialParams(initial_temperature=425.0))
    dump = authored.model_dump(mode="json")
    assert dump["Thermal"]["initial_temperature"] == 425.0
    assert MaterialConfig.model_validate(dump).model_dump(mode="json") == dump
    assert "initial_temperature" not in _material_config_to_dict(authored)["Thermal"]
