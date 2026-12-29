"""Schema of ``mesh.precrack_block`` (experimental): a second cohesive block that starts failed."""

from __future__ import annotations

import pytest
from _helpers.roller_decks import deck, elastic, fixed
from pydantic import ValidationError

from nw_capabilities.experimental import experimental_options_in_use
from tifem.Sim_managers.config.schema import MeshConfig, SimConfig


def _raw(
    tmp_path, *, opt_in: bool, precrack: str | None = "COH_PRE", intact: str | None = "COH"
) -> dict:
    cohesive = {
        "id": 1,
        "regions": [9],
        "type": "Cohesive",
        "Cohesive": {
            "law": "bilinear",
            "sigma_n": 30.0e6,
            "sigma_s": 60.0e6,
            "G_Ic": 280.0,
            "G_IIc": 800.0,
            "K_n": 1.0e14,
            "K_s": 1.0e14,
        },
    }
    raw = deck(
        tmp_path,
        rollers=None,
        dirichlet=[fixed("bottom")],
        materials=[elastic(0, [1], 200.0e9), cohesive],
    )
    raw["allow_experimental"] = opt_in
    if intact is not None:
        raw["mesh"]["cohesive_block"] = intact
    if precrack is not None:
        raw["mesh"]["precrack_block"] = precrack
    return raw


def test_default_is_no_precrack_block() -> None:
    mesh = MeshConfig(file="mesh.inp", element_type="hex8", cohesive_block="COH")
    assert mesh.precrack_block is None


def test_precrack_block_beside_a_cohesive_block_is_accepted() -> None:
    mesh = MeshConfig(
        file="mesh.inp", element_type="hex8", cohesive_block="COH", precrack_block="COH_PRE"
    )
    assert (mesh.cohesive_block, mesh.precrack_block) == ("COH", "COH_PRE")


def test_precrack_block_alone_is_the_whole_interface() -> None:
    """Every face pre-cracked: the mesh has no intact block to name."""
    mesh = MeshConfig(file="mesh.inp", element_type="hex8", precrack_block="COH_PRE")
    assert (mesh.cohesive_block, mesh.precrack_block) == (None, "COH_PRE")


def test_interface_predicates_count_a_precrack_block_alone() -> None:
    from tifem.Sim_managers.config.predicates import cohesive_block_names, has_cohesive_interface

    def mesh(**blocks):
        return MeshConfig(file="mesh.inp", element_type="hex8", **blocks)

    assert not has_cohesive_interface(mesh())
    assert cohesive_block_names(mesh()) == ()
    assert has_cohesive_interface(mesh(cohesive_block="COH"))
    assert cohesive_block_names(mesh(cohesive_block="COH")) == (("cohesive_block", "COH"),)
    assert has_cohesive_interface(mesh(precrack_block="COH_PRE"))
    assert cohesive_block_names(mesh(precrack_block="COH_PRE")) == (("precrack_block", "COH_PRE"),)
    # The intact block comes first, whatever the order of the keys.
    both = mesh(precrack_block="COH_PRE", cohesive_block="COH")
    assert has_cohesive_interface(both)
    assert cohesive_block_names(both) == (
        ("cohesive_block", "COH"),
        ("precrack_block", "COH_PRE"),
    )


@pytest.mark.parametrize(
    "unsupported",
    [{"hourglass_control": "deviatoric_fluctuation"}, {"volumetric": "fbar"}],
    ids=["hourglass_control", "fbar"],
)
def test_precrack_block_alone_is_refused_where_a_cohesive_block_is(unsupported) -> None:
    with pytest.raises(ValidationError, match=r"mesh\.precrack_block"):
        MeshConfig(file="mesh.inp", element_type="hex8", precrack_block="COH_PRE", **unsupported)


def test_precrack_block_equal_to_the_cohesive_block_is_refused() -> None:
    with pytest.raises(ValidationError, match="name the same block"):
        MeshConfig(file="mesh.inp", element_type="hex8", cohesive_block="COH", precrack_block="COH")


@pytest.mark.parametrize(
    ("cohesive", "precrack", "blank"),
    [
        ("", "COH_PRE", "cohesive_block"),
        ("   ", "COH_PRE", "cohesive_block"),
        ("COH", "", "precrack_block"),
        ("COH", " \t", "precrack_block"),
        ("", None, "cohesive_block"),
    ],
)
def test_blank_block_names_are_refused(cohesive, precrack, blank) -> None:
    """A blank name would read as "no block" and drop the interface, or the pre-crack."""
    with pytest.raises(ValidationError, match=rf"mesh\.{blank} is blank"):
        MeshConfig(
            file="mesh.inp",
            element_type="hex8",
            cohesive_block=cohesive,
            precrack_block=precrack,
        )


@pytest.mark.parametrize("intact", ["COH", None], ids=["beside_cohesive_block", "alone"])
def test_precrack_block_needs_the_experimental_opt_in(tmp_path, intact) -> None:
    with pytest.raises(ValidationError) as caught:
        SimConfig(**_raw(tmp_path, opt_in=False, intact=intact))
    message = str(caught.value)
    assert "mesh.precrack_block" in message
    assert "allow_experimental: true" in message


@pytest.mark.parametrize("intact", ["COH", None], ids=["beside_cohesive_block", "alone"])
def test_precrack_block_with_the_opt_in_is_listed_as_experimental(tmp_path, intact) -> None:
    config = SimConfig(**_raw(tmp_path, opt_in=True, intact=intact))
    assert (config.mesh.cohesive_block, config.mesh.precrack_block) == (intact, "COH_PRE")
    in_use = experimental_options_in_use(config)
    assert len(in_use) == 1 and "mesh.precrack_block" in in_use[0]


def test_cohesive_block_alone_needs_no_opt_in(tmp_path) -> None:
    config = SimConfig(**_raw(tmp_path, opt_in=False, precrack=None))
    assert experimental_options_in_use(config) == ()


def test_checkpoints_of_a_cohesive_run_have_no_uncaptured_interface_state(tmp_path) -> None:
    """The interface history is saved, so a cohesive run may restart from its checkpoints."""
    from tifem.Sim_managers.strategies.checkpoint import uncaptured_checkpoint_state

    for intact, precrack in (("COH", None), ("COH", "COH_PRE"), (None, "COH_PRE")):
        config = SimConfig(**_raw(tmp_path, opt_in=True, precrack=precrack, intact=intact))
        assert uncaptured_checkpoint_state(config, None, grouped_erosion=False) == ()
