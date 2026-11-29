"""A tifft material card that names a generated (MechDSL) plasticity law is checked at load.

The ``Plastic`` mapping must hold the names the law declares (finite real scalars); kinematic,
table- or string-valued and rate-coupled laws are refused, and the non-separable
ZerilliArmstrong is refused on the Criterion/Behaviour bricks and in finite strain. Cards of
the hand-written laws are not checked, exactly as before.
"""

from __future__ import annotations

import math

import pytest
import taichi as ti
from pydantic import ValidationError

from tifft.Sim_managers.config.schema import BulkShearElasticParams, MaterialConfig

ELASTIC = BulkShearElasticParams(K=10_000.0, G=5_000.0)
SWIFT_VOCE = {"sigma0": 100.0, "Q_inf": 50.0, "b": 20.0, "K": 200.0, "n": 0.4, "p0": 1.0e-3}
ZERILLI_ARMSTRONG = {
    "C0": 40.0,
    "C1": 100.0,
    "C2": 0.0,
    "C3": 3.0e-3,
    "C4": 0.0,
    "C5": 200.0,
    "n": 1.0,
}


def _card(law, plastic, **extra):
    return MaterialConfig(id=0, type=law, Elastic=ELASTIC, Plastic=dict(plastic), **extra)


def test_generated_card_validates_with_its_parameters():
    card = _card("SwiftVoce", SWIFT_VOCE)
    assert card.Plastic == SWIFT_VOCE


def test_plastic_type_entry_must_match_the_card_type():
    assert _card("SwiftVoce", {**SWIFT_VOCE, "type": "SwiftVoce"}).type == "SwiftVoce"
    with pytest.raises(ValidationError, match=r"Plastic.type='ZerilliArmstrong' conflicts"):
        _card("SwiftVoce", {**SWIFT_VOCE, "type": "ZerilliArmstrong"})


@pytest.mark.parametrize(
    ("plastic", "message"),
    [
        ({"sigma0": 100.0, "b": 20.0}, r"Missing required parameter\(s\) \['Q_inf'\]"),
        ({**SWIFT_VOCE, "Q": 1.0}, r"Unknown parameter\(s\) \['Q'\]"),
        ({**SWIFT_VOCE, "b": True}, r"'b' of plasticity law 'SwiftVoce' must be a real scalar"),
        ({**SWIFT_VOCE, "b": math.inf}, r"'b' of plasticity law 'SwiftVoce' must be finite"),
    ],
    ids=["missing", "unknown", "bool", "inf"],
)
def test_bad_parameters_fail_with_the_law_message(plastic, message):
    with pytest.raises(ValidationError, match=message):
        _card("SwiftVoce", plastic)


@pytest.mark.parametrize(
    ("law", "plastic", "message"),
    [
        ("ArmstrongFrederick", {"C": 1.0e3, "gamma": 10.0, "sigma0": 100.0}, "backstress"),
        ("TabulatedIsotropic", {"table": [[0.0, 100.0], [0.1, 150.0]]}, "scalar parameters only"),
        ("ZerilliArmstrong", {**ZERILLI_ARMSTRONG, "variant": "FCC"}, "scalar parameters only"),
        ("ZerilliArmstrong", {**ZERILLI_ARMSTRONG, "C4": 1.0e-4}, "couples the strain rate"),
    ],
    ids=["kinematic", "table", "string", "rate_coupled"],
)
def test_laws_no_route_can_run_are_refused(law, plastic, message):
    with pytest.raises(ValidationError, match=message):
        _card(law, plastic)


@pytest.mark.parametrize(
    "extra",
    [
        {"Criterion": {"model": "hill48", "params": {"F": 0.5, "G": 0.5, "H": 0.5}}},
        {"Behaviour": {"model": "AssociativeAnisotropicPlasticity"}},
    ],
    ids=["criterion", "behaviour"],
)
def test_non_separable_law_is_refused_on_the_anisotropic_bricks(extra):
    with pytest.raises(ValidationError, match="non-separable"):
        _card("ZerilliArmstrong", ZERILLI_ARMSTRONG, **extra)


def test_separable_law_is_accepted_with_a_criterion():
    hill = {"F": 0.7, "G": 0.45, "H": 0.6, "L": 1.4, "M": 1.2, "N": 1.6}
    card = _card("SwiftVoce", SWIFT_VOCE, Criterion={"model": "hill48", "params": hill})
    assert card.Criterion.model == "hill48"


def test_non_separable_law_is_refused_in_finite_strain():
    from tifft.Sim_managers.factories.material_factory import MaterialFactory

    card = _card("ZerilliArmstrong", ZERILLI_ARMSTRONG)
    with pytest.raises(ValueError, match="finite-strain Hencky behaviour needs separate"):
        MaterialFactory.create([card], ti_type=ti.f64, formulation="finite_strain")


@pytest.mark.parametrize(
    ("law", "plastic"),
    [
        ("PowerLawSimp", {"sigma0": 100.0, "K": 200.0, "n": 0.2, "p0": 0.001}),
        (
            "VoceHardening",
            {"sigma0": 100.0, "Q_inf": 50.0, "b": 10.0, "m": 0.0, "edot0": 1.0, "alpha": 0.0},
        ),
    ],
)
def test_hand_written_law_cards_are_not_checked(law, plastic):
    # Hand-written laws declare no card parameters; their mapping passes through unchanged.
    assert _card(law, plastic).Plastic == plastic
