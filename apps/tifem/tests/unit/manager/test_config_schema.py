"""SimConfig and its sub-models accept valid configs and reject missing fields, unknown
literals, extra keys and inconsistent cross-field combinations."""

import warnings

import pytest
from pydantic import ValidationError

from tifem.Sim_managers.config.schema import (
    AdaptiveTimeConfig,
    DamageConfig,
    DirichletBC,
    ElasticParams,
    GTNParams,
    GTNStressNucleationConfig,
    JohnsonCookParams,
    MaterialConfig,
    MechanicalSolverConfig,
    MechanicsConfig,
    MeshConfig,
    OptimizationConfig,
    OutputConfig,
    PhysicsConfig,
    PowerLawRateParams,
    SimConfig,
    ThermalConfig,
    TimeConfig,
    TimeIntegratorConfig,
    TimeVaryingValue,
)


@pytest.fixture
def minimal_config_dict():
    return {
        "name": "test_sim",
        "mesh": {"file": "mesh.inp", "element_type": "hex8"},
        "physics": {
            "mechanics": {"analysis_type": "quasi_static"},
        },
        "materials": [
            {
                "id": 0,
                "regions": [1],
                "type": "Elastic",
                "Elastic": {"E": 210000.0, "nu": 0.3, "rho": 7850.0},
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


@pytest.fixture
def full_config_dict():
    """Explicit-dynamic thermo-mechanical phase-field config exercising every block."""
    return {
        "version": "1.0",
        "name": "evp_pff_tensile_test",
        # canonical default a1 = 1 is below the AT1 onset floor m + a2 = 2
        "allow_pfczm_nonconvex_onset": True,
        "mesh": {"file": "meshes/tensile_specimen.inp", "element_type": "hex8"},
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "total_lagrangian",
                "analysis_type": "explicit_dynamic",
            },
            "thermal": {
                "enabled": True,
                "coupling": "sequential",
                "initial_temperature": 293.15,
            },
            "damage": {
                "enabled": True,
                "model": "phase_field",
                "coupling": "staggered",
                "pf_type": "asb",
            },
        },
        "materials": [
            {
                "id": 0,
                "regions": [1],
                "type": "JohnsonCook",
                "Elastic": {"E": 210000.0, "nu": 0.3, "rho": 7850.0},
                "Thermal": {
                    "thermal_expansion": 1.2e-5,
                    "specific_heat": 460.0,
                    "QT_factor": 0.9,
                },
                "Plastic": {
                    "A": 350.0,
                    "B": 525.0,
                    "n": 0.45,
                    "C": 0.015,
                    "m": 1.1,
                    "edot0": 1.0,
                    "T_ref": 293.15,
                    "T_melt": 1793.15,
                },
                "PF_model": {
                    "pf_type": "asb",
                    "params": {
                        "Gc": 0.05,
                        "ell": 0.05,
                        "a1": 1.0,
                        "a2": 0.0,
                        "kappa": 1e-8,
                        "xi": 1,
                        "m": 2.0,
                        "eta_d": 1e-6,
                    },
                },
            }
        ],
        "boundary_conditions": {
            "dirichlet": [
                {
                    "field": "displacement",
                    "region": "bottom",
                    "components": ["x", "y", "z"],
                    "value": 0.0,
                },
                {
                    "field": "displacement",
                    "region": "top",
                    "components": ["y"],
                    "value": {
                        "type": "ramp",
                        "start": 0.0,
                        "end": 0.5,
                        "t_start": 0.0,
                        "t_end": 0.001,
                    },
                },
                {"field": "temperature", "region": "all", "value": 293.15},
            ],
            "loads": [],
        },
        "solver": {
            "time": {
                "total": 0.001,
                "dt": "auto",
                "adaptive": False,
                "cfl_factor": 0.8,
            },
            "mechanical": {"type": "explicit_central_diff"},
            "damage": {
                "type": "staggered_iteration",
                "stagger_tol": 1e-6,
                "max_stagger": 10,
                "phi_solver": {
                    "type": "cg",
                    "rtol": 1e-8,
                    "maxiter": 500,
                    "preconditioner": "diagonal",
                },
            },
            "thermal": {"type": "implicit"},
        },
        "output": {
            "directory": "results/evp_pff_tensile/",
            "frequency": 100,
            "format": "vtu",
            "fields": [
                "displacement",
                "velocity",
                "stress",
                "strain",
                "plastic_strain",
                "temperature",
                "damage",
                "history",
            ],
        },
        "optimization": {
            "field_allocation": "adaptive",
            "compact_threshold": 0.3,
            "ti_type": "f64",
        },
    }


class TestValidConfigs:
    def test_minimal_config(self, minimal_config_dict):
        config = SimConfig.model_validate(minimal_config_dict)
        assert config.name == "test_sim"
        assert config.mesh.element_type == "hex8"
        assert config.physics.mechanics.analysis_type == "quasi_static"

    def test_full_config(self, full_config_dict):
        config = SimConfig.model_validate(full_config_dict)
        assert config.name == "evp_pff_tensile_test"
        assert config.physics.mechanics.analysis_type == "explicit_dynamic"
        assert config.physics.thermal.enabled is True
        assert config.physics.damage.enabled is True
        assert config.physics.damage.model == "phase_field"
        assert config.solver.damage is not None
        assert config.solver.thermal is not None
        assert config.optimization.ti_type == "f64"

    def test_dirichlet_value_is_constant_or_time_varying(self):
        ramp = DirichletBC(
            field="displacement",
            region="top",
            components=["y"],
            value={"type": "ramp", "start": 0.0, "end": 0.5, "t_start": 0.0, "t_end": 1.0},
        )
        assert isinstance(ramp.value, TimeVaryingValue)
        assert ramp.value.type == "ramp"
        constant = DirichletBC(field="displacement", region="bottom", value=0.0)
        assert constant.value == 0.0

    @pytest.mark.parametrize("dt", ["auto", 0.001])
    def test_dt_is_auto_or_numeric(self, dt):
        assert TimeConfig(total=1.0, dt=dt).dt == dt


class TestRequiredFields:
    @pytest.mark.parametrize("key", ["name", "mesh", "materials"])
    def test_missing_top_level_key(self, minimal_config_dict, key):
        del minimal_config_dict[key]
        with pytest.raises(ValidationError, match=key):
            SimConfig.model_validate(minimal_config_dict)

    def test_empty_materials(self, minimal_config_dict):
        minimal_config_dict["materials"] = []
        with pytest.raises(ValidationError, match="materials"):
            SimConfig.model_validate(minimal_config_dict)

    def test_missing_solver_time(self, minimal_config_dict):
        minimal_config_dict["solver"] = {}
        with pytest.raises(ValidationError, match="time"):
            SimConfig.model_validate(minimal_config_dict)

    @pytest.mark.parametrize(
        "model, kwargs, match",
        [
            (ElasticParams, {"nu": 0.3, "rho": 7850.0}, "E"),
            (MeshConfig, {"element_type": "hex8"}, "file"),
        ],
    )
    def test_missing_sub_model_field(self, model, kwargs, match):
        with pytest.raises(ValidationError, match=match):
            model(**kwargs)


class TestLiteralAndExtraKeyRejection:
    @pytest.mark.parametrize(
        "model, kwargs, match",
        [
            (MeshConfig, {"file": "mesh.inp", "element_type": "hex27"}, "element_type"),
            (MechanicsConfig, {"formulation": "corotational"}, "formulation"),
            (MechanicsConfig, {"analysis_type": "modal"}, "analysis_type"),
            (DamageConfig, {"model": "czm"}, "model"),
            (DamageConfig, {"solver_approach": "direct"}, "solver_approach"),
            (MechanicalSolverConfig, {"type": "direct_lu"}, "type"),
            (OutputConfig, {"format": "hdf5"}, "format"),
            (DirichletBC, {"field": "acceleration", "region": "top", "value": 0.0}, "field"),
            (OptimizationConfig, {"field_allocation": "sparse"}, "field_allocation"),
            (PhysicsConfig, {"coupling_mode": "fully_coupled"}, "coupling_mode"),
        ],
    )
    def test_unknown_literal_rejected(self, model, kwargs, match):
        with pytest.raises(ValidationError, match=match):
            model(**kwargs)

    @pytest.mark.parametrize(
        "model, kwargs, match",
        [
            (
                MeshConfig,
                {"file": "mesh.inp", "element_type": "hex8", "elment_type": "hex8"},
                "elment_type",
            ),
            (MechanicalSolverConfig, {"tolerence": 1e-6}, "tolerence"),
            (TimeIntegratorConfig, {"type": "central_difference", "alpha": 0.1}, "alpha"),
        ],
    )
    def test_extra_key_rejected(self, model, kwargs, match):
        with pytest.raises(ValidationError, match=match):
            model(**kwargs)

    def test_simconfig_extra_key_rejected(self, minimal_config_dict):
        minimal_config_dict["physcs"] = {}
        with pytest.raises(ValidationError, match="physcs"):
            SimConfig.model_validate(minimal_config_dict)


class TestHex8FullAlias:
    def test_alias_is_in_json_schema_and_normalises(self):
        element_schema = MeshConfig.model_json_schema()["properties"]["element_type"]
        assert "hex8_full" in element_schema["enum"]

        mesh = MeshConfig(file="mesh.inp", element_type="hex8_full")
        assert mesh.model_dump()["element_type"] == "hex8"
        assert mesh.integration == "full"

    def test_alias_rejects_reduced_conflict(self):
        with pytest.raises(ValidationError, match="hex8_full"):
            MeshConfig(file="mesh.inp", element_type="hex8_full", integration="reduced")


class TestCrossFieldValidation:
    def test_damage_enabled_with_solver_ok(self, minimal_config_dict):
        minimal_config_dict["physics"]["damage"] = {"enabled": True, "model": "phase_field"}
        minimal_config_dict["solver"]["damage"] = {"type": "staggered_iteration"}
        assert SimConfig.model_validate(minimal_config_dict).solver.damage is not None

    def test_damage_disabled_no_solver_ok(self, minimal_config_dict):
        minimal_config_dict["physics"]["damage"] = {"enabled": False, "model": "none"}
        assert SimConfig.model_validate(minimal_config_dict).solver.damage is None

    def test_damage_solver_approach_requires_solver(self, minimal_config_dict):
        minimal_config_dict["physics"]["damage"] = {
            "enabled": True,
            "model": "phase_field",
            "solver_approach": "damage_solver",
        }
        with pytest.raises(ValidationError, match="solver_approach='damage_solver'"):
            SimConfig.model_validate(minimal_config_dict)

    @pytest.mark.parametrize(
        "damage", [{"model": "phase_field", "solver_approach": "history"}, {"model": "gtn"}]
    )
    def test_history_and_gtn_need_no_damage_solver(self, minimal_config_dict, damage):
        minimal_config_dict["physics"]["damage"] = {"enabled": True, **damage}
        config = SimConfig.model_validate(minimal_config_dict)
        assert config.physics.damage.model == damage["model"]

    def test_thermal_enabled_requires_solver(self, minimal_config_dict):
        minimal_config_dict["physics"]["thermal"] = {"enabled": True}
        with pytest.raises(ValidationError, match=r"solver\.thermal"):
            SimConfig.model_validate(minimal_config_dict)

    def test_thermal_enabled_with_solver_ok(self, minimal_config_dict):
        minimal_config_dict["physics"]["thermal"] = {"enabled": True}
        minimal_config_dict["solver"]["thermal"] = {"type": "implicit"}
        assert SimConfig.model_validate(minimal_config_dict).solver.thermal is not None

    def test_explicit_solver_needs_dynamic_analysis(self, minimal_config_dict):
        minimal_config_dict["solver"]["mechanical"] = {"type": "explicit_central_diff"}
        with pytest.raises(ValidationError, match="explicit_central_diff"):
            SimConfig.model_validate(minimal_config_dict)

    def test_explicit_solver_with_dynamic_ok(self, minimal_config_dict):
        minimal_config_dict["physics"]["mechanics"]["analysis_type"] = "explicit_dynamic"
        minimal_config_dict["solver"]["mechanical"] = {"type": "explicit_central_diff"}
        config = SimConfig.model_validate(minimal_config_dict)
        assert config.solver.mechanical.type == "explicit_central_diff"


class TestMaterialConstraints:
    def test_negative_youngs_modulus(self):
        with pytest.raises(ValidationError, match="E"):
            ElasticParams(E=-1.0, nu=0.3, rho=7850.0)

    def test_poisson_ratio_too_high(self):
        with pytest.raises(ValidationError, match="nu"):
            ElasticParams(E=210000.0, nu=0.5, rho=7850.0)

    def test_johnson_cook_t_melt_above_t_ref(self):
        assert JohnsonCookParams(A=350.0, B=525.0, n=0.45).A == 350.0
        with pytest.raises(ValidationError, match="T_melt"):
            JohnsonCookParams(A=350.0, B=525.0, n=0.45, T_ref=300.0, T_melt=200.0)

    @pytest.mark.parametrize("m", [0.0, -0.5])
    def test_johnson_cook_thermal_exponent_must_be_positive(self, m):
        assert JohnsonCookParams(A=350.0, B=525.0, n=0.45, m=0.01).m == 0.01
        with pytest.raises(ValidationError, match="Johnson-Cook m must be > 0"):
            JohnsonCookParams(A=350.0, B=525.0, n=0.45, m=m)

    def test_rate_exponent_m_may_be_zero_on_power_law(self):
        assert PowerLawRateParams(sigma0=300.0, eps0=0.002, n=0.1, m=0.0, k=0.0).m == 0.0

    def test_pf_viscosity_must_be_non_negative(self):
        assert DamageConfig(pf_viscosity=1e-3).pf_viscosity == 1e-3
        with pytest.raises(ValidationError, match="pf_viscosity"):
            DamageConfig(pf_viscosity=-0.1)


class TestCohesiveSchema:
    def test_material_config_rejects_cohesive_plus_elastic(self):
        with pytest.raises(ValidationError):
            MaterialConfig(
                id=1,
                regions=[2],
                type="Cohesive",
                Cohesive={
                    "sigma_n": 50.0,
                    "sigma_s": 80.0,
                    "G_Ic": 0.3,
                    "G_IIc": 0.8,
                    "K_n": 1e6,
                    "K_s": 1e6,
                },
                Elastic={"E": 210000.0, "nu": 0.3, "rho": 7850.0},
            )

    @pytest.mark.parametrize("quadrature", ["newton_cotes", "gauss"])
    def test_mesh_accepts_cohesive_block_beside_bulk_element(self, quadrature):
        mesh = MeshConfig(
            file="mesh.inp",
            element_type="hex20",
            cohesive_block="cohesive_quad8",
            cohesive_quadrature=quadrature,
        )
        assert mesh.element_type == "hex20"
        assert mesh.cohesive_block == "cohesive_quad8"
        assert mesh.cohesive_quadrature == quadrature


class TestCouplingMode:
    def test_single_physics_when_only_mechanics(self):
        pc = PhysicsConfig(mechanics=MechanicsConfig(enabled=True), coupling_mode="staggered")
        assert pc.coupling_mode == "single_physics"

    @pytest.mark.parametrize("requested", ["staggered", "single_physics"])
    def test_multi_physics_is_staggered(self, requested):
        pc = PhysicsConfig(
            mechanics=MechanicsConfig(enabled=True),
            thermal=ThermalConfig(enabled=True),
            coupling_mode=requested,
        )
        assert pc.coupling_mode == "staggered"

    def test_monolithic_preserved_at_physics_level(self):
        pc = PhysicsConfig(
            mechanics=MechanicsConfig(enabled=True),
            damage=DamageConfig(enabled=True, model="phase_field"),
            coupling_mode="monolithic",
        )
        assert pc.coupling_mode == "monolithic"

    def test_monolithic_needs_mechanics_and_damage(self):
        with pytest.raises(ValidationError, match=r"enable physics\.mechanics and physics\.damage"):
            PhysicsConfig(mechanics=MechanicsConfig(enabled=True), coupling_mode="monolithic")

    @pytest.mark.parametrize(
        "physics, solver, match",
        [
            pytest.param(
                {"thermal": {"enabled": True, "coupling": "monolithic"}},
                {"thermal": {"type": "implicit"}},
                r"[Mm]onolithic.*thermal",
                id="thermal",
            ),
            pytest.param(
                {"damage": {"enabled": True, "model": "phase_field", "coupling": "monolithic"}},
                {},
                r"[Mm]onolithic.*damage",
                id="damage",
            ),
        ],
    )
    def test_monolithic_rejected_at_simconfig(self, minimal_config_dict, physics, solver, match):
        minimal_config_dict["physics"].update(physics)
        minimal_config_dict["solver"].update(solver)
        with pytest.raises(NotImplementedError, match=match):
            SimConfig(**minimal_config_dict)


@pytest.mark.parametrize("analysis", ["quasi_static", "implicit_dynamic", "explicit_dynamic"])
@pytest.mark.parametrize("solver_type", ["lbfgs", "fr_ncg"])
def test_energy_minimisers_are_refused_at_simconfig(minimal_config_dict, analysis, solver_type):
    """L-BFGS and FR-NCG need an energy that no tifem route supplies, on any route."""
    minimal_config_dict["physics"]["mechanics"]["analysis_type"] = analysis
    minimal_config_dict["solver"]["mechanical"] = {"type": solver_type}
    with pytest.raises(ValidationError) as excinfo:
        SimConfig(**minimal_config_dict)
    message = str(excinfo.value)
    assert f"type='{solver_type}' is not available in tifem" in message
    # The refusal names the solvers that do run on each analysis.
    assert "newton_krylov or newton_raphson for quasi_static and implicit_dynamic" in message
    assert "explicit_central_diff for explicit_dynamic" in message


def test_residual_solver_is_required_by_the_mechanical_sub_solver():
    """A nonlinear solver without a residual interface is refused, not skipped."""
    from types import SimpleNamespace

    from tifem.Sim_managers.strategies.sub_solvers.mechanical import _require_residual_solver

    _require_residual_solver(None)
    _require_residual_solver(SimpleNamespace(set_residual=lambda fn: None))
    with pytest.raises(TypeError, match="has no set_residual"):
        _require_residual_solver(SimpleNamespace(set_objective=lambda fn: None))


def _gtn_material(**gtn) -> dict:
    return {
        "id": 0,
        "regions": [1],
        "type": "Elastic",
        "Elastic": {"E": 210000.0, "nu": 0.3, "rho": 7850.0},
        "Physical": {"cp": 460.0},
        "GTN": {"fc": 0.1, "ff": 0.3, **gtn},
    }


class TestGTNDamageModel:
    @pytest.mark.parametrize(
        "analysis_type, mechanical",
        [("quasi_static", None), ("explicit_dynamic", {"type": "explicit_central_diff"})],
    )
    def test_gtn_validates_for_implicit_and_explicit_analysis(
        self, minimal_config_dict, analysis_type, mechanical
    ):
        """Issue #553: runnable pairs are enforced by the orchestrator, not the schema."""
        minimal_config_dict["physics"]["mechanics"]["analysis_type"] = analysis_type
        minimal_config_dict["physics"]["damage"] = {"enabled": True, "model": "gtn"}
        minimal_config_dict["materials"] = [_gtn_material()]
        if mechanical is not None:
            minimal_config_dict["solver"]["mechanical"] = mechanical
        config = SimConfig(**minimal_config_dict)
        assert config.physics.damage.model == "gtn"
        assert config.physics.mechanics.analysis_type == analysis_type

    @pytest.mark.parametrize(
        "analysis_type, mechanical",
        [
            ("quasi_static", None),
            ("quasi_static", {"type": "newton_raphson"}),
            ("implicit_dynamic", None),
        ],
    )
    def test_rate_tangent_is_refused_on_implicit_routes(
        self, minimal_config_dict, analysis_type, mechanical
    ):
        minimal_config_dict["physics"]["mechanics"]["analysis_type"] = analysis_type
        minimal_config_dict["physics"]["damage"] = {"enabled": True, "model": "gtn"}
        minimal_config_dict["materials"] = [_gtn_material(update_flag="rate_tangent")]
        if mechanical is not None:
            minimal_config_dict["solver"]["mechanical"] = mechanical
        with pytest.raises(
            ValidationError,
            match=rf"update_flag='rate_tangent' requires.*analysis_type='{analysis_type}'",
        ):
            SimConfig(**minimal_config_dict)

    @pytest.mark.parametrize(
        "update_flag, mech_type",
        [
            ("rate_tangent", "explicit_central_diff"),
            ("rate_tangent", "newton_krylov"),
            ("implicit", "newton_krylov"),
        ],
    )
    def test_explicit_dynamics_admits_both_update_flags_without_warning(
        self, minimal_config_dict, update_flag, mech_type
    ):
        """Explicit dynamics steps by central difference whatever the mechanical solver type."""
        minimal_config_dict["physics"]["mechanics"]["analysis_type"] = "explicit_dynamic"
        minimal_config_dict["physics"]["damage"] = {"enabled": True, "model": "gtn"}
        minimal_config_dict["materials"] = [_gtn_material(update_flag=update_flag)]
        minimal_config_dict["solver"]["mechanical"] = {"type": mech_type}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            config = SimConfig(**minimal_config_dict)
        assert config.materials[0].GTN.update_flag == update_flag
        assert not [w for w in caught if "rate_tangent" in str(w.message)]


class TestGTNParams:
    def test_eight_key_block_validates(self):
        g = GTNParams(
            q1=1.5,
            q2=1.0,
            fc=0.15,
            ff=0.25,
            f_N=0.04,
            nucleation_strain=0.3,
            gaussian_width=0.1,
            initial_void_fraction=0.001,
        )
        assert g.fc == 0.15 and g.ff == 0.25

    @pytest.mark.parametrize("fc, ff", [(0.3, 0.25), (0.2, 0.2)])
    def test_fc_must_be_below_ff(self, fc, ff):
        with pytest.raises(ValidationError, match="fc must be less than ff"):
            GTNParams(fc=fc, ff=ff)

    @pytest.mark.parametrize(
        "key, value",
        [
            ("update_flag", "implicit"),
            ("update_flag", "rate_tangent"),
            ("corrector", "newton_sbar"),
        ],
    )
    def test_literal_accepts(self, key, value):
        assert getattr(GTNParams(fc=0.1, ff=0.3, **{key: value}), key) == value

    @pytest.mark.parametrize(
        "key, value",
        [
            ("update_flag", "Implicit"),
            ("update_flag", "picard"),
            ("corrector", "bogus"),
            ("corrector", "Newton_Sbar"),
            ("not_a_real_key", 1.0),
        ],
    )
    def test_literal_and_extra_key_rejected(self, key, value):
        with pytest.raises(ValidationError):
            GTNParams(fc=0.1, ff=0.3, **{key: value})

    def test_stress_nucleation_block_validates(self):
        g = GTNParams(fc=0.1, ff=0.3, stress_nucleation={"f_N": 0.02, "s_N": 0.2, "sig_N": 2.0e9})
        assert isinstance(g.stress_nucleation, GTNStressNucleationConfig)
        assert g.stress_nucleation.sig_N == 2.0e9
        assert g.stress_nucleation.enabled is True

    @pytest.mark.parametrize("kwargs", [{"sig_N": 0.0}, {"bogus": 1.0}])
    def test_stress_nucleation_rejects(self, kwargs):
        with pytest.raises(ValidationError):
            GTNStressNucleationConfig(**kwargs)

    def test_reserved_seams_accept_dicts(self):
        g = GTNParams(
            fc=0.1, ff=0.3, shear={"k_w": 3.0}, gld={"aspect": 2.0}, eos={"type": "mie_gruneisen"}
        )
        assert g.shear == {"k_w": 3.0}
        assert g.gld == {"aspect": 2.0}
        assert g.eos == {"type": "mie_gruneisen"}


class TestTimeIntegratorConfig:
    @pytest.mark.parametrize(
        "kwargs, attr, value",
        [
            ({"type": "hht_alpha", "hht_alpha": 0.1}, "hht_alpha", 0.1),
            ({"type": "generalized_alpha", "spectral_radius": 0.8}, "spectral_radius", 0.8),
            ({"type": "explicit_newmark", "explicit_gamma": 0.6}, "explicit_gamma", 0.6),
        ],
    )
    def test_scheme_parameter_accepted(self, kwargs, attr, value):
        assert getattr(TimeIntegratorConfig(**kwargs), attr) == value

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"type": "hht_alpha"}, "hht_alpha"),
            ({"type": "hht_alpha", "hht_alpha": 0.5}, "hht_alpha"),
            ({"type": "generalized_alpha"}, "spectral_radius"),
            ({"type": "generalized_alpha", "spectral_radius": 0.0}, "spectral_radius"),
            ({"type": "explicit_newmark", "explicit_gamma": 0.3}, "explicit_gamma"),
        ],
    )
    def test_scheme_parameter_missing_or_out_of_range(self, kwargs, match):
        with pytest.raises(ValidationError, match=match):
            TimeIntegratorConfig(**kwargs)


class TestAdaptiveTimeConfig:
    def test_enabled_valid(self):
        assert AdaptiveTimeConfig(enabled=True, dt_min=1e-10, dt_max=1e-3).enabled is True

    def test_dt_min_ge_dt_max_rejected_only_when_enabled(self):
        with pytest.raises(ValidationError, match="dt_min"):
            AdaptiveTimeConfig(enabled=True, dt_min=1e-3, dt_max=1e-6)
        assert AdaptiveTimeConfig(enabled=False, dt_min=1.0, dt_max=0.5).enabled is False

    def test_invalid_strategy(self):
        with pytest.raises(ValidationError, match="strategy"):
            AdaptiveTimeConfig(strategy="random")

    @pytest.mark.parametrize(
        "adaptive, enabled",
        [(False, False), (True, True), ({"enabled": True, "dt_min": 1e-9, "dt_max": 1e-3}, True)],
    )
    def test_time_config_coerces_adaptive(self, adaptive, enabled):
        tc = TimeConfig(total=1.0, dt=0.001, adaptive=adaptive)
        assert tc.adaptive.enabled is enabled

    def test_time_config_integrator_override(self):
        tc = TimeConfig(total=1.0, dt=0.001, integrator={"type": "hht_alpha", "hht_alpha": 0.2})
        assert tc.integrator.type == "hht_alpha"
        assert tc.integrator.hht_alpha == 0.2


class TestMCVThermal:
    def _as_mcv(self, cfg: dict, *, tau: float | None = 1.0e-9, **thermal):
        cfg["solver"]["thermal"] = {"type": "implicit_mcv", **thermal}
        cfg["allow_experimental"] = True  # implicit_mcv is experimental
        if tau is not None:
            cfg["materials"][0]["Thermal"]["tau_relaxation"] = tau
        return cfg

    def test_implicit_mcv_accepted_with_tau(self, full_config_dict):
        config = SimConfig.model_validate(self._as_mcv(full_config_dict))
        assert config.solver.thermal.type == "implicit_mcv"
        assert config.materials[0].Thermal.tau_relaxation == 1.0e-9
        assert config.solver.thermal.mcv_beta == 0.25
        assert config.solver.thermal.mcv_gamma == 0.5

    def test_refused_with_quasi_static_mechanics_only(self):
        """That stagger steps backward Euler and never reads the relaxation time."""
        cfg = _aniso_elastic_config("small_strain")
        cfg["materials"][0]["Elastic"] = {"E": 1.0e5, "nu": 0.3, "rho": 1.0}
        cfg["materials"][0]["Thermal"] = {"specific_heat": 1.0, "conductivity": 1.0}
        cfg["physics"]["thermal"] = {"enabled": True}
        cfg = self._as_mcv(cfg)
        with pytest.raises(ValidationError, match=r"solver\.thermal\.type='implicit_mcv'") as exc:
            SimConfig.model_validate(cfg)
        assert "physics.mechanics.analysis_type='quasi_static'" in str(exc.value)

        cfg["physics"]["mechanics"]["analysis_type"] = "implicit_dynamic"
        SimConfig.model_validate(cfg)
        cfg["physics"]["mechanics"] = {"enabled": False}
        cfg["boundary_conditions"] = {"dirichlet": []}
        assert SimConfig.model_validate(cfg).physics.mechanics.analysis_type == "quasi_static"

    def test_missing_tau_rejected_naming_the_material(self, full_config_dict):
        with pytest.raises(ValidationError, match="tau_relaxation") as exc:
            SimConfig.model_validate(self._as_mcv(full_config_dict, tau=None))
        assert "0" in str(exc.value)

    def test_material_tau_must_be_positive(self, full_config_dict):
        with pytest.raises(ValidationError):
            SimConfig.model_validate(self._as_mcv(full_config_dict, tau=-1.0e-9))

    def test_unstable_newmark_rejected(self, full_config_dict):
        cfg = self._as_mcv(full_config_dict, mcv_beta=0.1, mcv_gamma=0.6)
        with pytest.raises(ValidationError, match="stability"):
            SimConfig.model_validate(cfg)

    def test_linear_accel_scheme_label_accepted(self, full_config_dict):
        cfg = self._as_mcv(
            full_config_dict, mcv_time_scheme="newmark_linear_accel", mcv_beta=0.25, mcv_gamma=0.5
        )
        assert (
            SimConfig.model_validate(cfg).solver.thermal.mcv_time_scheme == "newmark_linear_accel"
        )

    def test_dsource_dt_requires_sequential_coupling(self, full_config_dict):
        cfg = self._as_mcv(full_config_dict, include_dsource_dt=True)
        cfg["physics"]["thermal"]["coupling"] = "staggered"
        with pytest.raises(ValidationError, match="include_dsource_dt"):
            SimConfig.model_validate(cfg)

        cfg["physics"]["thermal"]["coupling"] = "sequential"
        assert SimConfig.model_validate(cfg).solver.thermal.include_dsource_dt is True

    def test_fourier_path_needs_no_tau(self, full_config_dict):
        config = SimConfig.model_validate(full_config_dict)
        assert config.solver.thermal.type == "implicit"
        assert config.materials[0].Thermal.tau_relaxation is None


_ANISO_C_VOIGT = [
    [180.0, 6.0, 6.0, 0.0, 0.0, 0.0],
    [6.0, 12.0, 6.0, 0.0, 0.0, 0.0],
    [6.0, 6.0, 12.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 5.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 5.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 5.0],
]


def _aniso_elastic_config(formulation: str) -> dict:
    return {
        "name": "aniso_test",
        "mesh": {"file": "mesh.inp", "element_type": "hex8"},
        "physics": {
            "mechanics": {
                "formulation": formulation,
                "analysis_type": "quasi_static",
            },
        },
        "materials": [
            {
                "id": 0,
                "regions": [1],
                "type": "Elastic",
                "Elastic": {
                    "model": "anisotropic",
                    "C_voigt": _ANISO_C_VOIGT,
                    "rho": 1600.0,
                },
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
        "solver": {"time": {"total": 1.0, "dt": 0.01}},
    }


class TestAnisotropicElasticFormulationGuard:
    """Anisotropic elastic needs total_lagrangian: the small-strain / UL Voigt pattern
    would under-count shear stiffness by ~2x."""

    @pytest.mark.parametrize("formulation", ["small_strain", "updated_lagrangian"])
    def test_rejected_outside_total_lagrangian(self, formulation):
        with pytest.raises(ValidationError, match="anisotropic"):
            SimConfig.model_validate(_aniso_elastic_config(formulation))

    def test_accepted_under_total_lagrangian(self):
        config = SimConfig.model_validate(_aniso_elastic_config("total_lagrangian"))
        assert config.materials[0].Elastic.model == "anisotropic"
        assert config.physics.mechanics.formulation == "total_lagrangian"

    @pytest.mark.parametrize("linear_solver", ["cg", "direct"])
    def test_rejected_with_phase_field_damage(self, linear_solver):
        """The drive would read zero moduli and the stress an unrotated stiffness."""
        cfg = _aniso_elastic_config("total_lagrangian")
        card = cfg["materials"][0]
        card["PF_model"] = {
            "pf_type": "spall",
            "params": {"model": "at2_miehe", "Gc": 1.0, "ell": 0.5},
        }
        cfg["physics"]["damage"] = {"enabled": True, "model": "phase_field", "pf_type": "spall"}
        cfg["allow_experimental"] = True
        cfg["solver"]["mechanical"] = {"linear_solver": linear_solver, "preconditioner": "none"}
        with pytest.raises(ValidationError) as exc:
            SimConfig.model_validate(cfg)
        assert "materials[0].Elastic.model='anisotropic'" in str(exc.value)
        assert "phase-field damage" in str(exc.value)

        card["Elastic"] = {"E": 1.0e5, "nu": 0.3, "rho": 1.0}
        assert SimConfig.model_validate(cfg).materials[0].PF_model.pf_type == "spall"

    def test_isotropic_elastic_accepted_under_small_strain(self, minimal_config_dict):
        minimal_config_dict["physics"] = {
            "mechanics": {"formulation": "small_strain", "analysis_type": "quasi_static"}
        }
        config = SimConfig.model_validate(minimal_config_dict)
        assert config.materials[0].Elastic.model == "isotropic"
