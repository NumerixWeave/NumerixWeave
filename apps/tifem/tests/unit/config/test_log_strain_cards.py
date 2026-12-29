"""Which decks with ``log_strain_*`` cards are refused by name, for either form of the tangent.

Only cards that own elements count, so a mix is refused once the domains are known.
"""

import copy
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from tifem.Sim_managers.config.material_traits import validate_domain_material_routes
from tifem.Sim_managers.config.schema import SimConfig

HILL = {"F": 0.3, "G": 0.9, "Hc": 0.6, "L": 3.0, "M": 1.0, "N": 2.0}
LAWS = {
    "log_strain_j2": {"H": 1.0, "tauy0": 0.5},
    "log_strain_hill": {"H": 1.0, "tauy0": 0.5, **HILL},
    "log_strain_associative": {
        "Plastic": {"type": "PowerLawSimp", "sigma0": 1.0, "K": 1.0, "n": 1.0},
        "Criterion": {"model": "j2"},
    },
}
RUNS = {
    "stored": {},
    "quadrature": {"element_tangent": "quadrature"},
    "dynamic": {"analysis_type": "implicit_dynamic"},
    "explicit": {"analysis_type": "explicit_dynamic", "geometric_stiffness": False},
}


def _card(index, name, rho=7850.0, **law):
    """Card ``index`` on region ``index + 1``: ``"elastic"`` or a hyperelastic model."""
    card = {"id": index, "regions": [index + 1], "Physical": {"rho": rho}}
    if name == "elastic":
        return {**card, "type": "Elastic", "Elastic": {"E": 78.0, "nu": 0.3}}
    if name == "neo_hookean":
        block = {"model": name, "kappa": 100.0, "mu": 30.0}
        return {**card, "type": "HyperElastic", "HyperElastic": block}
    block = {"model": name, "K": 100.0, "mu": 30.0, **copy.deepcopy(LAWS[name]), **law}
    return {**card, "type": "HyperElastic", "HyperElastic": block}


def _deck(cards, run="stored", formulation="total_lagrangian"):
    return {
        "name": "log_strain_cards",
        "allow_experimental": True,
        "mesh": {"file": "mesh.inp", "element_type": "hex8"},
        "physics": {
            "mechanics": {"formulation": formulation, "analysis_type": "quasi_static", **RUNS[run]}
        },
        "materials": cards,
        "boundary_conditions": {
            "dirichlet": [
                {"field": "displacement", "region": "z0", "components": ["x", "y", "z"], "value": 0}
            ]
        },
        "solver": {
            "time": {"total": 1.0, "dt": 1.0},
            "mechanical": {"linear_solver": "cg", "preconditioner": "diagonal"},
        },
    }


def _validate(cards, owners, run="stored", formulation="total_lagrangian"):
    """Validate the deck, then the routes of the domains that ``owners`` name by list index."""
    config = SimConfig.model_validate(_deck(copy.deepcopy(cards), run, formulation))
    domains = [SimpleNamespace(mat=index, did=did) for did, index in enumerate(owners)]
    validate_domain_material_routes(config, domains)
    return config


MIXES = {
    "hill-elastic": [_card(0, "log_strain_hill"), _card(1, "elastic")],
    "elastic-j2": [_card(0, "elastic"), _card(1, "log_strain_j2")],
    "j2-hill": [_card(0, "log_strain_j2"), _card(1, "log_strain_hill")],
    "two-j2-laws": [_card(0, "log_strain_j2"), _card(1, "log_strain_j2", mu=40.0)],
    "two-hill-laws": [_card(0, "log_strain_hill"), _card(1, "log_strain_hill", tauy0=0.6)],
    "hill-neo-hookean": [_card(0, "log_strain_hill"), _card(1, "neo_hookean")],
    "associative-elastic": [_card(0, "log_strain_associative"), _card(1, "elastic")],
    "associative-j2": [_card(0, "log_strain_associative"), _card(1, "log_strain_j2")],
}


@pytest.mark.parametrize("run", RUNS)
@pytest.mark.parametrize("mix", MIXES)
def test_two_regions_with_different_laws_are_refused_and_both_cards_named(mix, run):
    with pytest.raises(NotImplementedError, match="no route gives each region its own") as error:
        _validate(MIXES[mix], (0, 1), run)
    for card in MIXES[mix]:
        name = card.get("HyperElastic", {}).get("model", "Elastic")
        assert f"id {card['id']} ({name})" in str(error.value)
    assert ("coefficients of J2" in str(error.value)) is (mix == "j2-hill")


@pytest.mark.parametrize("mix", MIXES)
@pytest.mark.parametrize("owner", [0, 1])
def test_a_card_without_elements_does_not_count(mix, owner):
    _validate(MIXES[mix], (owner, owner))


@pytest.mark.parametrize("run", RUNS)
@pytest.mark.parametrize("model", ["log_strain_j2", "log_strain_hill", "log_strain_associative"])
def test_small_strain_is_refused_and_the_card_named(model, run):
    deck = _deck([_card(0, model)], run, formulation="small_strain")
    with pytest.raises(ValidationError, match="'total_lagrangian' \\(got 'small_strain'\\)") as e:
        SimConfig.model_validate(deck)
    assert f"id 0 ({model})" in str(e.value)


def test_small_strain_is_refused_for_the_cards_that_own_elements():
    cards = MIXES["hill-elastic"]
    with pytest.raises(NotImplementedError, match=r"materials id 0 \(log_strain_hill\).*small"):
        _validate(cards, (0, 1), formulation="small_strain")
    _validate(cards, (1,), formulation="small_strain")


@pytest.mark.parametrize("run", RUNS)
@pytest.mark.parametrize("model", ["log_strain_j2", "log_strain_hill"])
def test_one_law_on_two_regions_is_accepted_with_a_density_of_its_own(model, run):
    # A value written out equals the default of the other card.
    cards = [_card(0, model), _card(1, model, rho=2700.0, tauy0=0.5)]
    config = _validate(cards, (0, 1), run)
    assert [card.Physical.rho for card in config.materials] == [7850.0, 2700.0]


def test_a_run_without_mechanics_is_not_refused():
    config = _validate([_card(0, "log_strain_j2")], (0,))
    config.materials.append(config.materials[0].model_copy(update={"id": 1, "HyperElastic": None}))
    domains = [SimpleNamespace(mat=index, did=index) for index in range(2)]
    with pytest.raises(NotImplementedError, match="different laws"):
        validate_domain_material_routes(config, domains)
    config.physics.mechanics.enabled = False
    validate_domain_material_routes(config, domains)
