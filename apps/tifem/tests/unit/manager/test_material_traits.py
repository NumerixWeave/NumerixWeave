"""Material traits distinguish declared law inputs from active FEM channels."""

from types import SimpleNamespace

import numpy as np
import pytest

from tifem.Mesh.DomainManager import DomainManager
from tifem.Sim_managers.allocation.mat_phys_id_builder import build
from tifem.Sim_managers.config.material_traits import (
    RetainedTemperature,
    resolve_material_traits,
    validate_domain_material_routes,
)
from tifem.Sim_managers.config.schema import (
    DamageConfig,
    MechanicsConfig,
    PhysicsConfig,
    ThermalConfig,
)


def _card(material_id=7, **blocks):
    return SimpleNamespace(id=material_id, regions=[material_id], **blocks)


def _config(physics, *materials):
    return SimpleNamespace(physics=physics, materials=materials)


def _domains(*material_indices):
    return [
        SimpleNamespace(mat=index, did=domain_id)
        for domain_id, index in enumerate(material_indices)
    ]


@pytest.mark.parametrize(
    ("pf_type", "channels"),
    [("asb", ("shear",)), ("spall", ("spall",)), ("coupled", ("spall", "shear"))],
)
def test_homogeneous_pf_selects_material_channels(pf_type, channels):
    card = _card(PF_model=SimpleNamespace(pf_type=pf_type))
    physics = PhysicsConfig(damage=DamageConfig(enabled=True, model="phase_field", pf_type=pf_type))
    traits = resolve_material_traits(card, physics)
    assert traits.declared_pf_channels == channels
    assert traits.active_pf_channels == channels
    assert resolve_material_traits(card, PhysicsConfig()).active_pf_channels == ()
    validate_domain_material_routes(_config(physics, card), _domains(0, 0))


def test_generalized_gtn_auxiliary_pf_is_not_a_pde():
    card = _card(
        GTN=object(),
        Plastic=object(),
        Behaviour=SimpleNamespace(model="GeneralizedAnisotropicGTN"),
        PF_model=SimpleNamespace(pf_type="coupled"),
    )
    physics = PhysicsConfig(damage=DamageConfig(enabled=True, model="gtn"))
    traits = resolve_material_traits(card, physics)
    assert traits.gtn and traits.active_gtn
    assert not traits.rate_form_plasticity
    assert traits.declared_pf_channels == ("spall", "shear")
    assert traits.active_pf_channels == ()
    assert not resolve_material_traits(card, PhysicsConfig()).active_gtn
    validate_domain_material_routes(_config(physics, card), _domains(0))


def test_finite_strain_history_is_distinct_from_rate_form_plasticity():
    card = _card(HyperElastic=SimpleNamespace(model="log_strain_associative"))
    traits = resolve_material_traits(card, PhysicsConfig())
    assert traits.finite_strain_history
    assert not traits.rate_form_plasticity


def test_homogeneous_thermal_keeps_existing_card_defaults():
    card = _card(Thermal=SimpleNamespace(conductivity=20.0))
    physics = PhysicsConfig(
        mechanics=MechanicsConfig(enabled=False),
        thermal=ThermalConfig(enabled=True),
    )
    traits = resolve_material_traits(card, physics)
    assert traits.thermal_pde
    assert not traits.mechanics_active
    assert traits.retained_temperature is None
    validate_domain_material_routes(_config(physics, card), _domains(0))


@pytest.mark.parametrize(
    ("scheme", "times"),
    [("implicit_mcv", (0.0, 0.0)), ("implicit_mcv", (0.2, 0.2)), ("implicit", (0.2, 0.07))],
)
def test_thermal_relaxation_check_only_uses_owned_active_cards(scheme, times):
    physics = PhysicsConfig(
        mechanics=MechanicsConfig(enabled=False), thermal=ThermalConfig(enabled=True)
    )
    cards = [
        _card(owner, Thermal=SimpleNamespace(tau_relaxation=tau))
        for owner, tau in zip((7, 101), times, strict=True)
    ]
    cards.extend(
        (
            _card(103, Thermal=SimpleNamespace(tau_relaxation=0.15)),
            _card(107, Thermal=SimpleNamespace(tau_relaxation=0.1, enabled=False)),
        )
    )
    config = _config(physics, *cards)
    config.solver = SimpleNamespace(thermal=SimpleNamespace(type=scheme))
    validate_domain_material_routes(config, _domains(0, 1, 0))


def test_inactive_thermal_card_retains_gp_temperature_and_refuses_unwired_pde():
    card = _card(101, Thermal=SimpleNamespace(enabled=False), Plastic=object())
    physics = PhysicsConfig(thermal=ThermalConfig(enabled=True, initial_temperature=310.0))
    traits = resolve_material_traits(card, physics)
    assert not traits.thermal_pde
    assert traits.retained_temperature == RetainedTemperature(310.0, adiabatic_heating=True)
    with pytest.raises(NotImplementedError, match=r"material ID 101 in domain 0.*Thermal\.enabled"):
        validate_domain_material_routes(_config(physics, card), _domains(0))


def test_cohesive_card_owns_no_bulk_channels():
    card = _card(Cohesive=object())
    physics = PhysicsConfig(thermal=ThermalConfig(enabled=True))
    traits = resolve_material_traits(card, physics)
    assert traits.is_cohesive
    assert not traits.mechanics_active
    assert not traits.thermal_pde
    assert traits.retained_temperature is None
    with pytest.raises(ValueError, match="cohesive material cannot own a bulk domain"):
        validate_domain_material_routes(_config(physics, card), _domains(0))


def test_partial_phase_field_refuses_first_unsupported_owner():
    card = _card(PF_model=SimpleNamespace(pf_type="asb"))
    config = _config(
        PhysicsConfig(damage=DamageConfig(enabled=True, model="phase_field")),
        card,
        _card(101),
    )
    with pytest.raises(NotImplementedError, match=r"material ID 101 in domain 1.*phase_field"):
        validate_domain_material_routes(config, _domains(0, 1))


def test_gtn_runs_beside_cards_without_a_damage_law(caplog):
    """Under ``gtn`` a card is classified by its own law: a card without a damage block runs
    undamaged, and setup logs each card's law and damage law."""
    physics = PhysicsConfig(damage=DamageConfig(enabled=True, model="gtn"))
    config = _config(physics, _card(GTN=SimpleNamespace()), _card(101))
    with caplog.at_level("INFO", logger="tifem.Sim_managers.config.material_traits"):
        validate_domain_material_routes(config, _domains(0, 1))
    assert resolve_material_traits(config.materials[0], physics).active_gtn
    assert not resolve_material_traits(config.materials[1], physics).active_gtn
    lines = [record.getMessage() for record in caplog.records]
    assert any("damage law GTN" in line for line in lines)
    assert any("material ID 101" in line and "damage law none" in line for line in lines)


@pytest.mark.parametrize("formulation", ["small_strain", "updated_lagrangian"])
def test_gtn_refuses_a_formulation_its_integrators_do_not_implement(formulation):
    """The GTN integrators run total-Lagrangian kinematics whatever the formulation says, so
    any other formulation is refused instead of running that update under another name."""
    physics = PhysicsConfig(
        mechanics=MechanicsConfig(formulation=formulation),
        damage=DamageConfig(enabled=True, model="gtn"),
    )
    config = _config(physics, _card(GTN=SimpleNamespace()))
    with pytest.raises(ValueError, match=r"requires physics\.mechanics\.formulation='total_lagr"):
        validate_domain_material_routes(config, _domains(0))
    physics = PhysicsConfig(
        mechanics=MechanicsConfig(formulation="total_lagrangian"),
        damage=DamageConfig(enabled=True, model="gtn"),
    )
    validate_domain_material_routes(_config(physics, _card(GTN=SimpleNamespace())), _domains(0))


def test_conflicting_damage_family_on_a_card_is_refused():
    """A card that declares the other family is an error; it is never run undamaged."""
    gtn = PhysicsConfig(damage=DamageConfig(enabled=True, model="gtn"))
    config = _config(
        gtn, _card(GTN=SimpleNamespace()), _card(101, PF_model=SimpleNamespace(pf_type="spall"))
    )
    with pytest.raises(ValueError, match=r"material ID 101 in domain 1.*phase-field law"):
        validate_domain_material_routes(config, _domains(0, 1))
    with pytest.raises(ValueError, match="requires a GTN law on at least one"):
        validate_domain_material_routes(_config(gtn, _card(), _card(101)), _domains(0, 1))
    phase = PhysicsConfig(damage=DamageConfig(enabled=True, model="phase_field"))
    config = _config(
        phase, _card(PF_model=SimpleNamespace(pf_type="spall")), _card(101, GTN=SimpleNamespace())
    )
    with pytest.raises(
        ValueError, match=r"material ID 101 in domain 1.*conflicts with its GTN law"
    ):
        validate_domain_material_routes(config, _domains(0, 1))


def test_conflicting_global_pf_type_is_refused():
    card = _card(PF_model=SimpleNamespace(pf_type="spall"))
    physics = PhysicsConfig(damage=DamageConfig(enabled=True, model="phase_field", pf_type="asb"))
    with pytest.raises(ValueError, match=r"damage\.pf_type='asb' conflicts"):
        validate_domain_material_routes(_config(physics, card), _domains(0))


def test_gtn_card_under_damage_model_none_is_refused_by_the_route_check():
    """The domain route check refuses a GTN card when the damage model is ``none``. The schema
    refuses such a deck earlier; this guards the check for callers that skip the schema."""
    card = _card(GTN=object(), Plastic=object())
    physics = PhysicsConfig(damage=DamageConfig(enabled=True, model="none"))
    with pytest.raises(ValueError, match=r"damage\.model='none' conflicts with its damage law"):
        validate_domain_material_routes(_config(physics, card), _domains(0))


def test_auto_describes_channels_and_refuses_dispatch_before_support():
    card = _card(PF_model=SimpleNamespace(pf_type="spall"))
    physics = SimpleNamespace(damage=SimpleNamespace(enabled=True, model="auto"))
    assert resolve_material_traits(card, physics).active_pf_channels == ("spall",)
    with pytest.raises(NotImplementedError, match=r"damage\.model='auto'"):
        validate_domain_material_routes(_config(physics, card), _domains(0))


def test_element_flags_track_active_physics_on_interleaved_sparse_owners():
    materials = [
        _card(7, PF_model=SimpleNamespace(pf_type="spall")),
        _card(101, GTN=object(), PF_model=SimpleNamespace(pf_type="asb")),
    ]
    mesh = SimpleNamespace(
        NELM=4,
        el_type_names=["hexahedron"],
        El_dict={
            "hexahedron": {
                "global_offset": 0,
                "cell_sets": {7: [0, 2], 101: [1, 3]},
            }
        },
    )
    physics = SimpleNamespace(
        damage=SimpleNamespace(enabled=True, model="auto"),
        thermal=ThermalConfig(enabled=True),
    )
    owner, flags = build(_config(physics, *materials), mesh)
    np.testing.assert_array_equal(owner, [0, 1, 0, 1])
    base = DomainManager.PHYS_ELASTIC | DomainManager.PHYS_THERMAL
    spall = base | DomainManager.PHYS_PFF | DomainManager.PHYS_SPALL
    gtn = base | DomainManager.PHYS_GTN | DomainManager.PHYS_PLASTIC
    np.testing.assert_array_equal(flags, [spall, gtn, spall, gtn])
    reversed_owner, reversed_flags = build(_config(physics, *materials[::-1]), mesh)
    np.testing.assert_array_equal(reversed_owner, 1 - owner)
    np.testing.assert_array_equal(reversed_flags, flags)
