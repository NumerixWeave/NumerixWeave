"""FIELD_REGISTRY groups and the physics gating of compute_required_fields and
get_old_state_pairs."""

from pathlib import Path

import pytest

from tifem.Sim_managers.allocation.field_registry import (
    FIELD_REGISTRY,
    FIELD_TYPES,
    FieldDescriptor,
    FieldLevel,
    FieldShape,
    compute_required_fields,
    current_field_name,
    get_old_state_pairs,
    in_place_aliases,
)
from tifem.Sim_managers.config.schema import (
    DamageConfig,
    InitialDamageVoxelConfig,
    MechanicsConfig,
    PhysicsConfig,
    ThermalConfig,
)

PLASTIC_FIELDS = ("PEEQ", "EPrate", "El_Temp")
PLASTIC_OLD_FIELDS = ("PEEQ0", "EPrate0", "El_Temp0")
SHEAR_FIELDS = frozenset(
    {
        "Phi_shear",
        "dPhi_shear",
        "Phi0_shear",
        "Force_phi_shear",
        "PF_GlobalDiag_shear",
        "KPF_shear",
    }
)
VOXEL_SEED = InitialDamageVoxelConfig(type="voxel", path=Path("dummy_seed.npz"), spacing=1e-3)


def _mech(analysis_type: str = "quasi_static", **kwargs) -> PhysicsConfig:
    return PhysicsConfig(
        mechanics=MechanicsConfig(enabled=True, analysis_type=analysis_type), **kwargs
    )


def _pf(pf_type=None, solver_approach="history", initial_damage=None) -> PhysicsConfig:
    return _mech(
        damage=DamageConfig(
            enabled=True,
            model="phase_field",
            pf_type=pf_type,
            solver_approach=solver_approach,
            initial_damage=initial_damage,
        )
    )


def _thermal_only() -> PhysicsConfig:
    return PhysicsConfig(
        mechanics=MechanicsConfig(enabled=False), thermal=ThermalConfig(enabled=True)
    )


class TestRegistryStructure:
    def test_registry_categories_present(self):
        assert set(FIELD_REGISTRY) == {
            "mesh",
            "mechanics_core",
            "mechanics_dynamic",
            "plasticity",
            "eigenstrain_rate_form",
            "eigenstrain_rate_rotation",
            "finite_strain_plasticity",
            "phase_field",
            "phase_field_effective_stress",
            "phase_field_history",
            "phase_field_coupled",
            "phase_field_history_coupled",
            "phase_field_explicit",
            "phase_field_coupled_explicit",
            "phase_field_drive",
            "phase_field_crack_normal",
            "gtn_damage",
            "generalized_gtn_state",
            "thermal",
            "thermal_mcv",
        }

    def test_field_types_flattened_lookup(self):
        for name in ("Displacement", "Phi", "Temperature", "VolFrc"):
            assert name in FIELD_TYPES

    def test_no_duplicate_field_names_within_category(self):
        for category, fields in FIELD_REGISTRY.items():
            names = [fd.name for fd in fields]
            assert len(names) == len(set(names)), f"Duplicates in {category}: {names}"

    def test_field_descriptor_is_frozen(self):
        fd = FieldDescriptor("test", FieldLevel.NODAL, FieldShape.SCALAR)
        with pytest.raises(AttributeError):
            fd.name = "other"

    def test_phase_field_history_and_coupled_groups(self):
        assert "History" not in [fd.name for fd in FIELD_REGISTRY["phase_field"]]
        for group, name, archive in (
            ("phase_field_history", "History", "History0"),
            ("phase_field_history_coupled", "History_shear", "History0_shear"),
        ):
            fd, fd0 = FIELD_REGISTRY[group]
            assert (fd.name, fd.level, fd.shape) == (name, FieldLevel.GP, FieldShape.SCALAR)
            assert (fd0.name, fd0.level, fd0.shape) == (archive, FieldLevel.GP, FieldShape.SCALAR)
            assert not fd.is_old_state
            # Committed copy: a step archive, updated in place where the route has none.
            assert (fd0.is_old_state, fd0.route, fd0.in_place) == (True, "step_archive", True)
            assert current_field_name(archive) == name

        by_name = {fd.name: fd for fd in FIELD_REGISTRY["phase_field_coupled"]}
        assert set(by_name) == SHEAR_FIELDS
        assert all(fd.shape == FieldShape.SCALAR for fd in by_name.values())
        element = {"KPF_shear"}
        for name, fd in by_name.items():
            assert fd.level == (FieldLevel.ELEMENT if name in element else FieldLevel.NODAL)
        assert by_name["Phi0_shear"].is_old_state is True
        assert by_name["Phi_shear"].is_old_state is False


class TestComputeRequiredFields:
    def test_pure_elastic_quasi_static(self):
        fields = compute_required_fields(_mech())
        assert {"Displacement", "Stress", "Strain", "ICON"} <= fields
        assert not {"Velocity", "Mass", "Phi", "VolFrc"} & fields

    def test_elastic_dynamic(self):
        fields = compute_required_fields(_mech("explicit_dynamic"))
        assert {"Displacement", "Velocity", "Velocity0", "Acceleration", "Mass", "Time"} <= fields

    def test_elastic_plus_pff(self):
        fields = compute_required_fields(
            _mech(damage=DamageConfig(enabled=True, model="phase_field"))
        )
        assert {"Displacement", "Stress", "Phi", "dPhi", "Phi0", "History", "KPF"} <= fields
        assert "VolFrc" not in fields

    def test_dynamic_plus_gtn(self):
        fields = compute_required_fields(
            _mech("explicit_dynamic", damage=DamageConfig(enabled=True, model="gtn"))
        )
        assert {"Velocity", "Mass", "VolFrc", "Hydro", "SNUMX", "Frac"} <= fields
        assert not {"Phi", "History"} & fields

    def test_damage_disabled_no_damage_fields(self):
        fields = compute_required_fields(_mech(damage=DamageConfig(enabled=False, model="none")))
        assert not {"Phi", "VolFrc"} & fields

    def test_full_coupled(self):
        config = _mech(
            "explicit_dynamic",
            thermal=ThermalConfig(enabled=True),
            damage=DamageConfig(enabled=True, model="phase_field"),
        )
        fields = compute_required_fields(config)
        assert {"Displacement", "Velocity", "Mass", "Temperature", "Phi", "History"} <= fields

    def test_mechanics_disabled_no_fields(self):
        assert (
            len(compute_required_fields(PhysicsConfig(mechanics=MechanicsConfig(enabled=False))))
            == 0
        )

    def test_thermal_fourier(self):
        fields = compute_required_fields(_thermal_only())
        assert {"Temperature", "Heat_Flux", "Lumped_Capacity", "K_thermal"} <= fields
        assert not {"Displacement", "Temperature_dot", "Temperature_ddot"} & fields

    def test_thermal_only_allocates_the_mesh_fields(self):
        # The manager writes ICON / position and fills Vol0 for every run; a thermal-only run
        # must not need mechanics to get them (it crashed on FieldSet.ICON before).
        fields = compute_required_fields(_thermal_only())
        assert {"position", "ICON", "Vol0", "material", "orient_id"} <= fields
        assert not {"Stress", "Force", "Ktangent"} & fields

    def test_thermal_mcv_allocates_extra_state(self):
        fields = compute_required_fields(_thermal_only(), thermal_hyperbolic=True)
        assert {"Temperature", "Temperature_dot", "Temperature_ddot"} <= fields

    def test_thermal_mcv_flag_inert_when_thermal_disabled(self):
        fields = compute_required_fields(_mech(), thermal_hyperbolic=True)
        assert not {"Temperature_dot", "Temperature_ddot"} & fields

    @pytest.mark.parametrize(
        "analysis_type, has_old_state",
        [("quasi_static", True), ("implicit_dynamic", True), ("explicit_dynamic", False)],
    )
    def test_plasticity_fields_and_implicit_old_state(self, analysis_type, has_old_state):
        fields = compute_required_fields(_mech(analysis_type), has_plasticity=True)
        assert set(PLASTIC_FIELDS) <= fields
        assert (set(PLASTIC_OLD_FIELDS) <= fields) is has_old_state
        if not has_old_state:
            assert not set(PLASTIC_OLD_FIELDS) & fields

    @pytest.mark.parametrize("has_plasticity", [False, True])
    def test_plastic_fields_follow_has_plasticity_with_phase_field(self, has_plasticity):
        fields = compute_required_fields(_pf(), has_plasticity=has_plasticity)
        assert "Phi" in fields
        for name in PLASTIC_FIELDS:
            assert (name in fields) is has_plasticity

    def test_no_plasticity_fields_by_default(self):
        assert not set(PLASTIC_FIELDS) & compute_required_fields(_mech())


class TestPhaseFieldGating:
    @pytest.mark.parametrize(
        "pf_type, solver_approach, expect_shear, expect_history, expect_history_shear",
        [
            pytest.param(
                "coupled", "damage_solver", True, False, False, id="coupled-damage_solver"
            ),
            pytest.param("coupled", "history", True, True, True, id="coupled-history"),
            pytest.param("spall", "damage_solver", False, False, False, id="single-damage_solver"),
            pytest.param("spall", "history", False, True, False, id="single-history"),
        ],
    )
    def test_field_presence_matrix(
        self, pf_type, solver_approach, expect_shear, expect_history, expect_history_shear
    ):
        fields = compute_required_fields(_pf(pf_type, solver_approach))

        assert {"Phi", "dPhi", "Phi0", "Force_phi", "PF_GlobalDiag", "KPF"} <= fields
        assert ("History" in fields) is expect_history
        assert ("History_shear" in fields) is expect_history_shear
        if expect_shear:
            assert fields >= SHEAR_FIELDS
        else:
            assert not SHEAR_FIELDS & fields

    def test_pf_drive_fields_follow_the_requested_subset(self):
        """Drive state is allocated per name, never by default, and only with phase field."""
        drive = frozenset({"W_p_dev", "psi_vol_eos_full"})
        all_drive = {fd.name for fd in FIELD_REGISTRY["phase_field_drive"]}
        assert not all_drive & compute_required_fields(_pf("coupled", "damage_solver"))
        got = compute_required_fields(_pf("coupled", "damage_solver"), pf_drive_fields=drive)
        # quasi-static: each requested field comes with its implicit-route archive
        assert all_drive & got == drive | {"W_p_dev0", "psi_vol_eos_full0"}
        assert not all_drive & compute_required_fields(_mech(), pf_drive_fields=drive)

    def test_pf_drive_archives_are_old_state_pairs_on_the_implicit_route_only(self):
        drive = frozenset({"W_p_dev"})
        pairs = dict(get_old_state_pairs(_pf("asb", "damage_solver"), pf_drive_fields=drive))
        assert pairs["W_p_dev"] == "W_p_dev0"
        assert "W_p_dev" not in dict(get_old_state_pairs(_pf("asb", "damage_solver")))
        explicit = PhysicsConfig(
            mechanics=MechanicsConfig(enabled=True, analysis_type="explicit_dynamic"),
            damage=DamageConfig(
                enabled=True, model="phase_field", pf_type="asb", solver_approach="explicit"
            ),
        )
        assert "W_p_dev" not in dict(get_old_state_pairs(explicit, pf_drive_fields=drive))

    def test_effective_stress_is_archived_with_phase_field_from_physics_alone(self):
        pairs = dict(get_old_state_pairs(_pf("coupled", "damage_solver")))
        assert pairs["Stress_eff"] == "Stress_eff0"
        assert "Stress_eff" not in compute_required_fields(_mech())

    def test_initial_damage_forces_history_allocation(self):
        fields = compute_required_fields(_pf("spall", "damage_solver", [VOXEL_SEED]))
        assert "History" in fields

    def test_coupled_initial_damage_forces_both_history_fields(self):
        fields = compute_required_fields(_pf("coupled", "damage_solver", [VOXEL_SEED]))
        assert {"History", "History_shear"} <= fields
        assert fields >= SHEAR_FIELDS


class TestGetOldStatePairs:
    def test_quasi_static_pairs(self):
        pairs = dict(get_old_state_pairs(_mech()))
        assert pairs["Displacement"] == "Displacement0"
        assert pairs["Stress"] == "Stress0"
        assert pairs["Strain"] == "Strain0"
        assert "Velocity" not in pairs

    def test_dynamic_pairs_include_velocity(self):
        assert dict(get_old_state_pairs(_mech("explicit_dynamic")))["Velocity"] == "Velocity0"

    def test_pff_pairs_include_phi(self):
        assert dict(get_old_state_pairs(_pf()))["Phi"] == "Phi0"

    def test_coupled_pairs_include_phi_shear(self):
        assert ("Phi_shear", "Phi0_shear") in get_old_state_pairs(_pf("coupled"))

    def test_history_pairs_commit_the_pf_history(self):
        assert ("History", "History0") in get_old_state_pairs(_pf())
        coupled = get_old_state_pairs(_pf("coupled"))
        assert {("History", "History0"), ("History_shear", "History0_shear")} <= set(coupled)

    def test_plastic_pairs_require_has_plasticity(self):
        assert not set(PLASTIC_FIELDS) & dict(get_old_state_pairs(_mech())).keys()

        plastic = dict(get_old_state_pairs(_mech(), has_plasticity=True))
        assert [plastic[n] for n in PLASTIC_FIELDS] == list(PLASTIC_OLD_FIELDS)

    def test_explicit_plastic_pairs_omitted(self):
        pairs = dict(get_old_state_pairs(_mech("explicit_dynamic"), has_plasticity=True))
        assert not set(PLASTIC_FIELDS) & pairs.keys()

    @pytest.mark.parametrize(
        ("analysis_type", "plastic", "eigenstrains", "thermal", "allocated"),
        [
            ("quasi_static", True, ["thermal"], False, True),
            ("implicit_dynamic", True, ["thermal"], False, True),
            # Explicit dynamics: the adiabatic drive only (thermal PDE off).
            ("explicit_dynamic", True, ["thermal"], False, True),
            ("explicit_dynamic", True, ["thermal"], True, False),
            ("explicit_dynamic", True, [], False, False),
            ("explicit_dynamic", False, ["thermal"], False, False),
            ("quasi_static", False, ["thermal"], False, False),
            ("quasi_static", True, [], False, False),
        ],
    )
    def test_rate_form_eigenstrain_start_temperature_pair(
        self, analysis_type, plastic, eigenstrains, thermal, allocated
    ):
        physics = PhysicsConfig(
            mechanics=MechanicsConfig(
                enabled=True, analysis_type=analysis_type, eigenstrains=eigenstrains
            ),
            thermal=ThermalConfig(enabled=thermal),
        )
        fields = compute_required_fields(physics, has_plasticity=plastic)
        assert ({"EigTemp", "EigTemp0"} <= fields) is allocated
        assert not ({"EigTemp", "EigTemp0"} & fields) or allocated
        pairs = dict(get_old_state_pairs(physics, has_plasticity=plastic))
        assert (pairs.get("EigTemp") == "EigTemp0") is allocated

    @pytest.mark.parametrize("rotation", [False, True])
    def test_rate_form_eigenstrain_rotation_follows_its_flag(self, rotation):
        physics = PhysicsConfig(mechanics=MechanicsConfig(enabled=True, eigenstrains=["thermal"]))
        fields = compute_required_fields(
            physics, has_plasticity=True, eigenstrain_rotation=rotation
        )
        assert ({"EigRot", "EigRot0"} <= fields) is rotation
        pairs = dict(
            get_old_state_pairs(physics, has_plasticity=True, eigenstrain_rotation=rotation)
        )
        assert (pairs.get("EigRot") == "EigRot0") is rotation
        # Without rate-form plasticity the flag allocates nothing.
        assert not {"EigRot", "EigRot0"} & compute_required_fields(
            physics, eigenstrain_rotation=True
        )

    def test_finite_strain_plasticity_pairs_follow_flag(self):
        on = dict(get_old_state_pairs(_mech(), has_finite_strain_plasticity=True))
        assert on["be_t"] == "be_t0"
        assert on["ep_t"] == "ep_t0"

        off = dict(get_old_state_pairs(_mech(), has_finite_strain_plasticity=False))
        assert not {"be_t", "ep_t"} & off.keys()

    def test_mechanical_swap_pairs_include_finite_strain_history(self):
        from tifem.Sim_managers.config.schema import LogStrainJ2Params, MaterialConfig
        from tifem.Sim_managers.strategies.sub_solvers.mechanical import (
            _mechanical_swap_pairs,
        )

        mat = MaterialConfig(
            id=0,
            regions=[1],
            type="test",
            HyperElastic=LogStrainJ2Params(
                model="log_strain_j2", K=1e9, mu=4e8, H=0.0, tauy0=200e6
            ),
        )
        stub_config = type("_StubConfig", (), {"materials": [mat], "physics": _mech()})()
        pairs = dict(_mechanical_swap_pairs(stub_config))
        assert pairs["be_t"] == "be_t0"
        assert pairs["ep_t"] == "ep_t0"


#: Route-gated fields the explicit TL phase-field forward-Euler route never reads.
_FE_DEAD = frozenset(
    {
        "Ktangent",
        "GlobalDiag",
        "dU",
        "KPF",
        "KPF_shear",
        "PF_GlobalDiag",
        "PF_GlobalDiag_shear",
        "Stress0",
        "Strain0",
        "EPrate",
        "material",
    }
)


#: Step archives the forward-Euler route updates in place, with the current field they alias.
_FE_IN_PLACE = {
    "Velocity0": "Velocity",
    "Stress_eff0": "Stress_eff",
    "Phi0": "Phi",
    "Phi0_shear": "Phi_shear",
}


def _route_config(
    analysis_type="explicit_dynamic",
    formulation="total_lagrangian",
    damage_model="phase_field",
    solver_approach="explicit",
    thermal=False,
    element_dump=False,
):
    """Duck-typed SimConfig for ``predicates.allocation_route`` (it reads attributes only)."""
    from types import SimpleNamespace

    damage = (
        None
        if damage_model is None
        else SimpleNamespace(enabled=True, model=damage_model, solver_approach=solver_approach)
    )
    return SimpleNamespace(
        physics=SimpleNamespace(
            mechanics=SimpleNamespace(
                enabled=True, analysis_type=analysis_type, formulation=formulation
            ),
            damage=damage,
            thermal=SimpleNamespace(enabled=True) if thermal else None,
        ),
        output=SimpleNamespace(element_dump=SimpleNamespace(enabled=element_dump)),
        materials=[],
    )


class TestAllocationRoute:
    """``allocation_route`` drops a field only on the routes that never read it."""

    def _required(self, physics, **route_kw):
        from tifem.Sim_managers.config.predicates import allocation_route

        route = allocation_route(_route_config(**route_kw))
        return compute_required_fields(physics, has_plasticity=True, route=route)

    def test_explicit_tl_forward_euler_route_drops_the_dead_set(self):
        physics = _mech(
            "explicit_dynamic",
            damage=DamageConfig(
                enabled=True, model="phase_field", pf_type="coupled", solver_approach="explicit"
            ),
        )
        fields = self._required(physics)
        assert not ((_FE_DEAD | _FE_IN_PLACE.keys() | {"dPhi", "dPhi_shear"}) & fields)
        assert {"Stress", "Strain", "Stress_eff", "PEEQ", "Phi_shear", "Velocity"} <= fields
        # route=None (physics-only callers) keeps everything
        unrouted = compute_required_fields(physics, has_plasticity=True)
        assert {"Ktangent", "KPF", "Stress0", "EPrate", "Stress_eff0", "dPhi"} <= unrouted
        # The dropped step archives name their current fields; the other gated ones vanish.
        assert in_place_aliases(unrouted, fields) == _FE_IN_PLACE

    @pytest.mark.parametrize("solver_approach", ["history", "damage_solver"])
    def test_stagger_routes_keep_separate_step_archives(self, solver_approach):
        """The explicit PF stagger loop re-runs a pass from the archives: they stay separate."""
        physics = _mech(
            "explicit_dynamic",
            damage=DamageConfig(
                enabled=True,
                model="phase_field",
                pf_type="coupled",
                solver_approach=solver_approach,
            ),
        )
        fields = self._required(physics, solver_approach=solver_approach)
        assert set(_FE_IN_PLACE) | {"dPhi", "dPhi_shear"} <= fields
        unrouted = compute_required_fields(physics, has_plasticity=True)
        assert in_place_aliases(unrouted, fields) == {}

    def test_current_field_name(self):
        assert current_field_name("Displacement0") == "Displacement"
        assert current_field_name("Phi0_shear") == "Phi_shear"
        assert current_field_name("Stress_eff0") == "Stress_eff"

    def test_only_old_state_archives_are_in_place(self):
        for fd in FIELD_TYPES.values():
            if fd.in_place:
                assert fd.is_old_state and fd.route is not None, fd.name

    @pytest.mark.parametrize(
        "route_kw, kept",
        [
            (
                {"analysis_type": "quasi_static", "solver_approach": "history"},
                _FE_DEAD - {"material"},
            ),
            ({"analysis_type": "implicit_dynamic", "damage_model": None}, {"Ktangent", "Stress0"}),
            ({"formulation": "small_strain"}, {"Stress0", "Strain0"}),
            (
                {"solver_approach": "history"},
                {"KPF", "PF_GlobalDiag", "Stress_eff0", "Phi0", "Velocity0", "dPhi"},
            ),
            ({"damage_model": "gtn"}, {"Velocity0", "Phi0", "dPhi"}),
            ({"damage_model": "gtn"}, {"EPrate", "Stress0", "Strain0"}),
            ({"damage_model": None}, {"EPrate", "Stress0"}),
            ({"thermal": True}, _FE_DEAD),
            ({"element_dump": True}, {"Ktangent", "GlobalDiag"}),
        ],
    )
    def test_routes_that_read_a_field_keep_it(self, route_kw, kept):
        from tifem.Sim_managers.config.predicates import allocation_route

        route = allocation_route(_route_config(**route_kw))
        gated = {name for name, fd in FIELD_TYPES.items() if fd.route is not None}
        on = {name for name in gated if getattr(route, FIELD_TYPES[name].route)}
        assert set(kept) <= on

    @pytest.mark.parametrize("analysis", ["quasi_static", "implicit_dynamic", "explicit_dynamic"])
    @pytest.mark.parametrize("card", ["none", "classical", "generalized"])
    def test_the_strain_since_coalescence_is_kept_where_the_law_reads_it(self, analysis, card):
        from types import SimpleNamespace

        from tifem.Sim_managers.config.predicates import allocation_route

        config = _route_config(analysis_type=analysis, damage_model="gtn")
        behaviour = SimpleNamespace(model="gtn_nahshon_hutchinson")
        gtn = {
            "none": SimpleNamespace(GTN=None),
            "classical": SimpleNamespace(GTN=SimpleNamespace(), Behaviour=None),
            "generalized": SimpleNamespace(GTN=SimpleNamespace(), Behaviour=behaviour),
        }[card]
        config.materials = [SimpleNamespace(GTN=None), gtn]
        physics = _mech(analysis, damage=DamageConfig(enabled=True, model="gtn"))
        fields = compute_required_fields(
            physics, has_plasticity=True, route=allocation_route(config)
        )
        expected = analysis != "explicit_dynamic" and card == "classical"
        assert ({"CoalStrain", "CoalStrain0"} <= fields) is expected
        assert expected or not {"CoalStrain", "CoalStrain0"} & fields
        assert current_field_name("CoalStrain0") == "CoalStrain"

    def test_explicit_routes_drop_the_mechanical_tangent(self):
        from tifem.Sim_managers.config.predicates import allocation_route

        for damage_model in (None, "gtn", "phase_field"):
            route = allocation_route(_route_config(damage_model=damage_model))
            assert route.mech_tangent is False
            assert route.element_tangent is False

    @pytest.mark.parametrize("analysis", ["quasi_static", "implicit_dynamic"])
    def test_the_quadrature_tangent_drops_the_element_matrices_only(self, analysis):
        from tifem.Sim_managers.config.predicates import allocation_route

        config = _route_config(analysis_type=analysis, damage_model=None)
        physics = _mech(analysis)
        stored = compute_required_fields(physics, route=allocation_route(config))
        config.physics.mechanics.element_tangent = "quadrature"
        quadrature = compute_required_fields(physics, route=allocation_route(config))
        assert stored - quadrature == {"Ktangent"}
        assert quadrature < stored and {"GlobalDiag", "dU"} <= quadrature
