"""Decks with several cards on a route that evaluates one law on all elements.

The law and the orientation of an element come from its own card: a first card without elements
passes on neither its hardening nor its density, and an oriented card does not turn the elements
of another card. Every deck is driven by one displacement of all nodes, so each element must give
the stress and the temperature of a run with its card alone.
"""

import copy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from _helpers.quadrature_tangent import LAWS, build_model, step_displacement

pytestmark = [
    pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test"),
    pytest.mark.small_models,
]

TURNED = {"input_form": "euler_xyz", "ax": 0.3, "ay": -0.4, "az": 0.7}
FIBRES = [{"a0": [1.0, 0.0, 0.0], "k1": 2000.0, "k2": 10.0}]
HGO = {
    "type": "HyperElastic",
    "HyperElastic": {"model": "hgo", "mu": 400.0, "kappa": 900.0, "fibers": FIBRES},
    "Physical": {"rho": 1.0},
}
ORTHOTROPIC_LAWS = {
    "hill": LAWS["hencky_hill"],
    "associative_hill": LAWS["associative_hill48"],
    "hgo": HGO,
}
GTN = {
    **LAWS["viscoplastic"],
    "GTN": {
        "q1": 1.5,
        "q2": 1.0,
        "fc": 0.12,
        "ff": 0.25,
        "initial_void_fraction": 0.01,
        "f_N": 0.0,
        "update_flag": "implicit",
    },
}


def _card(law, orientation=None, rho=None, **changes):
    """A copy of ``law`` with its own orientation, density and values of the hyperelastic block."""
    card = {k: v for k, v in copy.deepcopy(law).items() if k != "orientation"}
    if orientation is not None:
        card["orientation"] = orientation
    if rho is not None:
        card.setdefault("Elastic" if "Elastic" in card else "Physical", {})["rho"] = rho
    if changes:
        card["HyperElastic"].update(changes)
    return card


def _response(directory, cards):
    """Stress, plastic strain and temperature of one step; ``cards`` are ``(regions, card)``.

    The mesh has the elements of region 0 and 1 in turn, and region 99 without elements.
    """

    def edit(raw):
        path = Path(raw["mesh"]["file"])
        path.write_text(path.read_text() + "*ELSET, ELSET=99\n")
        raw["materials"] = [
            {"id": 10 + i, "regions": regions, **copy.deepcopy(card)}
            for i, (regions, card) in enumerate(cards)
        ]
        if any("GTN" in card for _, card in cards):
            raw["physics"]["damage"] = {"enabled": True, "model": "gtn"}

    model = build_model(
        directory, "hex8", "total_lagrangian", ("isotropic", "isotropic"), edit=edit
    )
    sim, points = model.sim, model.local.points
    u0, u = step_displacement(points, np.zeros_like(points))
    sim.dt = 0.1
    sim.Displacement0.from_numpy(0.0 * u0)
    sim.Displacement.from_numpy(u - u0)
    model.op.assemble_residual(None, None, None)
    out = {"stress": sim.Stress.to_numpy()}
    for name in ("ep_t", "PEEQ", "El_Temp"):
        if hasattr(sim, name):
            out[name] = getattr(sim, name).to_numpy()
    out["rotation"] = sim.R_palette.to_numpy()[sim.orient_id.to_numpy()]
    return out


def _assert_same(result, expected, rows=slice(None)):
    assert result.keys() == expected.keys()
    for name, value in expected.items():
        np.testing.assert_allclose(
            result[name][rows], value[rows], rtol=1.0e-9, atol=1.0e-9 * np.abs(value).max()
        )


@pytest.mark.parametrize("law", [LAWS["viscoplastic"], GTN], ids=["plastic", "gtn"])
def test_plastic_heating_uses_the_density_of_the_card_that_owns_the_elements(tmp_path, law):
    owner = _card(law, rho=1.0)
    alone = _response(tmp_path / "alone", [([0, 1], owner)])
    rise = alone["El_Temp"].max() - 293.0
    assert rise > 1.0e-3
    result = _response(tmp_path / "both", [([99], _card(law, rho=2.9)), ([0, 1], owner)])
    _assert_same(result, alone)


@pytest.mark.parametrize("unused_first", [True, False], ids=["first", "last"])
@pytest.mark.parametrize(
    "unused",
    [
        _card(LAWS["hencky_j2"], tauy0=3.0),
        LAWS["isotropic"],
        LAWS["associative_j2"],
        LAWS["plastic"],
        _card(LAWS["hencky_hill"], {"palette": [TURNED]}),
    ],
    ids=["other-j2", "elastic", "associative", "plastic", "oriented-hill"],
)
def test_a_card_without_elements_changes_nothing(tmp_path, unused, unused_first):
    owner = LAWS["hencky_j2"]
    alone = _response(tmp_path / "alone", [([0, 1], owner)])
    assert alone["ep_t"].min() > 0.0
    cards = [([0, 1], owner)]
    cards.insert(0 if unused_first else 1, ([99], unused))
    result = _response(tmp_path / "both", cards)
    _assert_same({name: result[name] for name in alone}, alone)


@pytest.mark.parametrize(
    "assignments",
    [[{"orient_id": 0, "regions": [0]}], []],
    ids=["assigned", "whole-card"],
)
@pytest.mark.parametrize("name", ORTHOTROPIC_LAWS)
@pytest.mark.parametrize("oriented_first", [True, False], ids=["first", "second"])
def test_an_orientation_turns_the_elements_of_its_card_only(
    tmp_path, name, assignments, oriented_first
):
    law = ORTHOTROPIC_LAWS[name]
    turned = _card(law, {"palette": [TURNED], "assignments": assignments})
    straight = _card(law)
    everywhere = _response(tmp_path / "turned", [([0, 1], _card(law, {"palette": [TURNED]}))])
    nowhere = _response(tmp_path / "straight", [([0, 1], straight)])
    difference = np.abs(everywhere["stress"] - nowhere["stress"]).max()
    assert difference > 0.02 * np.abs(nowhere["stress"]).max()

    cards = [([0], turned), ([1], straight)]
    result = _response(tmp_path / "both", cards if oriented_first else cards[::-1])
    _assert_same(result, everywhere, slice(0, None, 2))
    _assert_same(result, nowhere, slice(1, None, 2))


@pytest.mark.parametrize(("regions", "closest"), [([98], 99), ([0, 5], 1)])
def test_a_region_that_the_mesh_does_not_have_stops_the_set_up(tmp_path, regions, closest):
    """Before, the first card gave the law of the whole mesh although it had no element."""
    law = LAWS["hencky_j2"]
    with (
        patch("tifem.Sim_managers.factories.element_factory.ElementFactory.for_config") as element,
        pytest.raises(RuntimeError) as error,
    ):
        _response(tmp_path, [(regions, _card(law, tauy0=3.0)), ([0, 1], law)])
    element.assert_not_called()
    text = str(error.value)
    assert f"(id=10).regions: the mesh has no region {regions[-1]};" in text
    assert f"the closest is {closest}" in text
    assert "of the mesh are: 0, 1, 99." in text


def test_an_assignment_to_the_elements_of_another_card_is_refused(tmp_path):
    law = LAWS["hencky_hill"]
    foreign = {"palette": [TURNED], "assignments": [{"orient_id": 0, "regions": [1]}]}
    with pytest.raises(RuntimeError, match=r"Material ID 10 orientation assigns region 1"):
        _response(tmp_path, [([0], _card(law, foreign)), ([1], _card(law))])


def test_cards_that_own_elements_with_different_laws_are_refused(tmp_path):
    law = LAWS["hencky_j2"]
    with pytest.raises(NotImplementedError, match=r"id 10 .*id 11 .*different laws"):
        _response(tmp_path, [([0], law), ([1], _card(law, tauy0=3.0))])
