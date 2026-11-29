"""Material grouping preserves original-order ownership and concrete objects."""

from types import SimpleNamespace

import numpy as np
import pytest

from tifem.Sim_managers.config.schema import ElasticParams, MaterialConfig
from tifem.Sim_managers.factories.material_factory import build_constitutive_groups
from tifem.Sim_managers.factories.operator_factory import _per_material_groups


@pytest.mark.parametrize("count", [1, 2, 8, 32, 128])
@pytest.mark.parametrize("reverse_cards", [False, True])
def test_interleaved_material_buckets_visit_every_element_once(count, reverse_cards):
    cards = [
        MaterialConfig(
            id=7 + 94 * i,
            regions=[i],
            type="Elastic",
            Elastic=ElasticParams(E=100.0 + i, nu=0.3, rho=1.0),
        )
        for i in range(count)
    ]
    stable_ids = np.array([card.id for card in cards])[np.arange(256) % count]
    if reverse_cards:
        cards.reverse()
    row_for_id = {card.id: i for i, card in enumerate(cards)}
    material_indices = np.array([row_for_id[mid] for mid in stable_ids])
    concrete = {card.id: object() for card in cards}
    groups, parameter_rows = build_constitutive_groups(
        cards, material_indices, strain_formulation="small_strain", prebuilt=concrete
    )
    sim = SimpleNamespace(_constitutive_groups=groups, _materials=concrete)
    blocks = _per_material_groups(sim)
    assert len(blocks) == count
    assert len(parameter_rows) == len(stable_ids)
    visits = np.zeros(256, dtype=int)
    for block in blocks:
        mid = block.param_rows[0]["id"]
        assert block.constitutive is concrete[mid]
        np.testing.assert_array_equal(block.element_ids, np.flatnonzero(stable_ids == mid))
        visits[block.element_ids] += 1
    np.testing.assert_array_equal(visits, 1)
