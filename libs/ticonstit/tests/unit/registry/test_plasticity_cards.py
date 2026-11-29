"""``plasticity_cards``: which generated laws an isotropic J2 card can run."""

from __future__ import annotations

import pytest

import ticonstit  # noqa: F401 (registers the generated laws at import)
from ticonstit import registry
from ticonstit.plasticity_cards import (
    SEPARABLE_GENERATED_CONTRACTS,
    check_generated_isotropic_card,
    isotropic_generated_laws,
)

ZERILLI_ARMSTRONG = {"C0": 1.0, "C1": 1.0, "C2": 0.0, "C3": 1e-3, "C4": 0.0, "C5": 1.0, "n": 1.0}


def test_isotropic_laws_exclude_the_kinematic_ones():
    laws = isotropic_generated_laws()
    assert {"SwiftVoce", "JohnsonCookGenerated", "ZerilliArmstrong"} <= set(laws)
    assert not {"ArmstrongFrederick", "Chaboche"} & set(laws)


def test_separable_contracts_exclude_the_coupled_law():
    contract = registry.get("plasticity", "ZerilliArmstrong").contract
    assert contract not in SEPARABLE_GENERATED_CONTRACTS
    assert registry.get("plasticity", "SwiftVoce").contract in SEPARABLE_GENERATED_CONTRACTS


def test_accepted_card_returns_floats():
    assert check_generated_isotropic_card("ZerilliArmstrong", ZERILLI_ARMSTRONG)["C5"] == 1.0


@pytest.mark.parametrize(
    ("law", "params", "message"),
    [
        ("Nope", {}, "unknown plasticity law 'Nope'"),
        ("VoceHardening", {}, "is hand-written"),
        ("Chaboche", {}, "KinematicHardening_v1.*backstress"),
        ("TabulatedIsotropic", {"table": [[0.0, 1.0]]}, "scalar parameters only"),
        ("ZerilliArmstrong", {**ZERILLI_ARMSTRONG, "C4": 2e-4}, "C4=0.0002 couples the strain"),
        ("SwiftVoce", {"sigma0": 1.0}, r"Missing required parameter\(s\)"),
    ],
)
def test_refusals_name_the_reason(law, params, message):
    with pytest.raises(ValueError, match=message):
        check_generated_isotropic_card(law, params)
