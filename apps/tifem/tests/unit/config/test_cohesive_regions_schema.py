"""Schema of ``mesh.cohesive_regions`` (experimental): regions of one cohesive interface."""

from __future__ import annotations

import pytest
from _helpers.roller_decks import deck, elastic, fixed
from pydantic import ValidationError

from nw_capabilities.experimental import experimental_options_in_use
from tifem.Sim_managers.config.schema import CohesiveRegion, MeshConfig, SimConfig

BOX = {"min": [0.0, 0.0, -1.0], "max": [1.0, 1.0, 1.0]}
LAW = {
    "law": "bk",
    "sigma_n": 30.0e6,
    "sigma_s": 60.0e6,
    "G_Ic": 280.0,
    "G_IIc": 800.0,
    "K_n": 1.0e14,
    "K_s": 1.0e14,
}


def _mesh(regions, **blocks) -> MeshConfig:
    blocks = blocks or {"cohesive_block": "COH"}
    return MeshConfig(file="mesh.inp", element_type="hex8", cohesive_regions=regions, **blocks)


def _error(regions, **blocks) -> str:
    with pytest.raises(ValidationError) as info:
        _mesh(regions, **blocks)
    return str(info.value)


def test_default_is_no_regions() -> None:
    assert (
        MeshConfig(file="mesh.inp", element_type="hex8", cohesive_block="COH").cohesive_regions
        is None
    )


@pytest.mark.parametrize(
    ("selector", "effect"),
    [
        ({"element_set": "COH_LEFT"}, {"scale": {"strength": 0.999, "toughness": 0.998}}),
        ({"node_set": "flaw_nodes"}, {"law": LAW}),
        ({"box": BOX}, {"initial_damage": 1.0}),
        ({"sphere": {"center": [0, 0, 0], "radius": 2.0e-3}}, {"initial_damage": 0.0}),
    ],
    ids=["element_set_scale", "node_set_law", "box_damage", "sphere_damage"],
)
def test_one_selector_and_one_effect_are_accepted(selector, effect) -> None:
    (region,) = _mesh([{"name": "r", **selector, **effect}]).cohesive_regions
    assert region.selector == next(iter(selector))
    assert region.effect == next(iter(effect))


def test_scale_factors_resolve_groups_to_modes() -> None:
    region = CohesiveRegion(name="r", box=BOX, scale={"strength": 0.5, "G_IIc": 3.0, "K_n": 2.0})
    assert region.scale.factors() == {"sigma_n": 0.5, "sigma_s": 0.5, "G_IIc": 3.0, "K_n": 2.0}


@pytest.mark.parametrize(
    ("region", "message"),
    [
        ({"box": BOX}, "region 'r' gives 0 effects []"),
        ({"scale": {"K_n": 2.0}}, "region 'r' gives 0 selectors []"),
        (
            {"box": BOX, "node_set": "n", "initial_damage": 1.0},
            "region 'r' gives 2 selectors ['node_set', 'box']",
        ),
        (
            {"box": BOX, "initial_damage": 1.0, "scale": {"K_n": 2.0}},
            "region 'r' gives 2 effects ['scale', 'initial_damage']",
        ),
        ({"box": BOX, "initial_damage": 1.5}, "region 'r': initial_damage=1.5 must lie in [0, 1]"),
        ({"box": BOX, "initial_damage": -0.1}, "region 'r': initial_damage=-0.1 must lie in"),
        (
            {"box": {"min": [1, 0, 0], "max": [0, 1, 1]}, "initial_damage": 1.0},
            "region 'r': box.min[0]=1.0 is above box.max[0]=0.0",
        ),
        (
            {"sphere": {"center": [0, 0, 0], "radius": 0.0}, "initial_damage": 1.0},
            "region 'r': sphere.radius=0.0 must be positive and finite",
        ),
        ({"box": BOX, "scale": {"K_s": -1.0}}, "region 'r': scale.K_s=-1.0 must be positive"),
        ({"box": BOX, "scale": {}}, "region 'r': scale gives no factor"),
        (
            {"box": BOX, "scale": {"toughness": 0.5, "G_Ic": 0.2}},
            "region 'r': scale.toughness and scale.G_Ic both scale G_Ic",
        ),
        ({"node_set": " ", "initial_damage": 1.0}, "region 'r': node_set is blank"),
        ({"box": BOX, "scale": {"strength": 0.5, "shear": 1.0}}, "shear"),
    ],
    ids=[
        "no_effect",
        "no_selector",
        "two_selectors",
        "two_effects",
        "damage_above_one",
        "damage_below_zero",
        "inverted_box",
        "zero_radius",
        "negative_factor",
        "empty_scale",
        "group_and_mode",
        "blank_set",
        "unknown_scale_key",
    ],
)
def test_invalid_regions_are_refused_by_name_and_key(region, message) -> None:
    assert message in _error([{"name": "r", **region}])


def test_names_are_distinct_and_the_list_is_not_empty() -> None:
    twice = [{"name": "r", "box": BOX, "initial_damage": 1.0}] * 2
    assert "mesh.cohesive_regions[1].name: 'r' is also the name of" in _error(twice)
    assert "mesh.cohesive_regions is an empty list" in _error([])


def test_regions_need_an_interface() -> None:
    message = _error([{"name": "r", "box": BOX, "initial_damage": 1.0}], dim=3)
    assert "mesh.cohesive_regions needs a cohesive interface" in message


def test_regions_beside_a_precrack_block_alone_are_accepted() -> None:
    mesh = _mesh([{"name": "r", "box": BOX, "scale": {"K_n": 2.0}}], precrack_block="COH_PRE")
    assert mesh.cohesive_regions[0].name == "r"


def _deck(tmp_path, *, opt_in: bool) -> dict:
    raw = deck(
        tmp_path,
        rollers=None,
        dirichlet=[fixed("bottom")],
        materials=[
            elastic(0, [1], 200.0e9),
            {"id": 1, "regions": [9], "type": "Cohesive", "Cohesive": LAW},
        ],
    )
    raw["allow_experimental"] = opt_in
    raw["mesh"]["cohesive_block"] = "COH"
    raw["mesh"]["cohesive_regions"] = [{"name": "r", "box": BOX, "initial_damage": 1.0}]
    return raw


def test_regions_are_experimental(tmp_path) -> None:
    with pytest.raises(ValidationError) as info:
        SimConfig(**_deck(tmp_path, opt_in=False))
    assert "mesh.cohesive_regions" in str(info.value)
    assert "allow_experimental: true" in str(info.value)

    config = SimConfig(**_deck(tmp_path, opt_in=True))
    assert "mesh.cohesive_regions" in experimental_options_in_use(config)
