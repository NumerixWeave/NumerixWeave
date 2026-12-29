"""tifem and tifft read the same ``composite_boxel.interface`` cards: single and per pair.

Both take the keys of a body-labelled geometry (tiprpo format version 2, any number of phases):
a card keyed by ``bodies`` and a ``pair`` of any phase ids, ``[p, p]`` included. tifft's
pairwise bundle has no body labels and phases 0-3 only, so it refuses such cards when the run is
built (``tests/unit/domains/test_local_czm_fields.py``); validation is the same.
"""

import pytest

CARD = {"t0n": 30.0e6, "t0t": 40.0e6, "GIc": 100.0, "GIIc": 150.0, "eta_shape": 0.98}


def _classes():
    from tifem.Sim_managers.config import composite_boxel as fem
    from tifft.Sim_managers.config import schema as fft

    return fem, fft


def test_card_keys_types_and_defaults_are_identical():
    fem, fft = _classes()
    for name in ("CompositeBoxelInterfaceConfig", "CompositeBoxelPairInterfaceConfig"):
        a, b = getattr(fem, name).model_fields, getattr(fft, name).model_fields
        assert a.keys() == b.keys(), name
        for key in b:
            assert a[key].annotation == b[key].annotation, (name, key)
            assert a[key].default == b[key].default, (name, key)


@pytest.mark.parametrize(
    "key",
    [
        {"pair": [0, 1]},
        {"pair": [1, 0]},
        {"pair": [2, 3]},
        {"pair": "default"},
        {"pair": [1, 1]},
        {"pair": [7, 4]},
        {"bodies": [3, 2]},
    ],
    ids=["01", "10", "23", "default", "11", "74", "bodies"],
)
def test_a_pair_card_parses_to_the_same_values(key):
    fem, fft = _classes()
    a = fem.CompositeBoxelPairInterfaceConfig(**CARD, **key)
    b = fft.CompositeBoxelPairInterfaceConfig(**CARD, **key)
    assert a.model_dump() == b.model_dump()
    assert (a.pair_key, a.body_key, a.card_key) == (b.pair_key, b.body_key, b.card_key)


@pytest.mark.parametrize(
    ("key", "reason"),
    [
        ({"pair": [-1, 2]}, r"phase ids in 0\.\.32766"),
        ({"pair": [0, 32767]}, r"phase ids in 0\.\.32766"),
        ({"bodies": [2, 2]}, "two different body ids"),
        ({}, "exactly one of 'pair'"),
        ({"pair": [0, 1], "bodies": [0, 1]}, "exactly one of 'pair'"),
    ],
)
def test_both_refuse_the_same_cards(key, reason):
    from pydantic import ValidationError

    fem, fft = _classes()
    for module in (fem, fft):
        with pytest.raises(ValidationError, match=reason):
            module.CompositeBoxelPairInterfaceConfig(**CARD, **key)


def test_both_take_tiprpos_phase_limit():
    from tiprpo.pre.microstructure.composite_boxel_mesh import MAX_PHASES

    fem, fft = _classes()
    assert fem.MAX_PHASE_ID == fft.COMPOSITE_MAX_PHASE_ID == MAX_PHASES - 1
