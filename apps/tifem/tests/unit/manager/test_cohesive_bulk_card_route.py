"""A cohesive block runs beside one active bulk card; several bulk cards are refused by name.

Only the single-integrator route assembles the cohesive terms and it binds one bulk law, so a
second bulk card would silently lose either its law or the cohesive terms. The active cards are
counted from the material index of each bulk element, so two cards with equal parameters (one
constitutive row) still count twice. Real manager construction is covered in
``tests/integration/manager/test_roller_cohesive_decks.py``.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from tifem.Sim_managers.factories.operator_factory import (
    _refuse_cohesive_with_several_bulk_cards,
)


def _card(card_id: int, card_type: str, *, cohesive: bool = False):
    return SimpleNamespace(id=card_id, type=card_type, Cohesive=object() if cohesive else None)


def _sim(*material_index_by_element: int):
    """A sim whose bulk elements carry these indices into ``config.materials``."""
    return SimpleNamespace(
        domain_manager=SimpleNamespace(mat_id_orig=np.asarray(material_index_by_element))
    )


def _config(cards, block="COH"):
    return SimpleNamespace(mesh=SimpleNamespace(cohesive_block=block), materials=cards)


_CARDS = [_card(0, "Elastic"), _card(2, "Elastic"), _card(1, "Cohesive", cohesive=True)]


def test_two_active_bulk_cards_are_refused_by_name():
    with pytest.raises(NotImplementedError) as info:
        _refuse_cohesive_with_several_bulk_cards(_config(_CARDS), _sim(0, 1, 1))
    text = str(info.value)
    assert "mesh.cohesive_block='COH'" in text
    assert "got 2" in text
    assert "id 0 (Elastic)" in text and "id 2 (Elastic)" in text
    assert "id 1" not in text


def test_a_card_with_no_elements_does_not_count():
    _refuse_cohesive_with_several_bulk_cards(_config(_CARDS), _sim(0, 0))


def test_without_a_domain_manager_every_bulk_card_counts():
    with pytest.raises(NotImplementedError, match="got 2"):
        _refuse_cohesive_with_several_bulk_cards(_config(_CARDS), SimpleNamespace())


@pytest.mark.parametrize("block", [None, "", object()])
def test_no_cohesive_block_is_never_refused(block):
    _refuse_cohesive_with_several_bulk_cards(_config(_CARDS, block), _sim(0, 1))


def test_an_interface_of_pre_cracked_faces_only_is_refused_the_same_way():
    """``mesh.precrack_block`` without ``mesh.cohesive_block`` is a cohesive interface too."""
    config = SimpleNamespace(
        mesh=SimpleNamespace(cohesive_block=None, precrack_block="COH_PRE"), materials=_CARDS
    )
    with pytest.raises(NotImplementedError) as info:
        _refuse_cohesive_with_several_bulk_cards(config, _sim(0, 1))
    text = str(info.value)
    assert "mesh.precrack_block='COH_PRE' runs with one bulk material card only" in text
    assert "id 0 (Elastic)" in text and "id 2 (Elastic)" in text
    # One active bulk card beside it is the supported case.
    _refuse_cohesive_with_several_bulk_cards(config, _sim(0, 0))
