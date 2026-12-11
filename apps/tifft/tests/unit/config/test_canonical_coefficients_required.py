"""A ``canonical`` phase-field card must state ``xi``, ``a1`` and ``a2``.

``canonical`` passes the coefficients through and selects no law, so every route that reaches it
(``model: canonical``, no ``model`` key, each driver of a coupled card, ``composite_boxel.pf``)
refuses a card that leaves one of them out. With the coefficients stated, the card normalises to
exactly the argpack the former defaults gave.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError
from tifft_reference_deck import reference_deck

from ticonstit.PFF.normalize_pf_params import normalize_pf_params
from tifft.Sim_managers.config.schema import (
    CompositeBoxelPFParams,
    PFParams,
    SimConfig,
    pf_params_for_builder,
)

# The coefficients that were the defaults before they became required.
OLD_DEFAULTS = {"Gc": 4.7, "ell": 0.125, "xi": 1.0, "a1": 1.0, "a2": 0.0}
TIFFT_PRESETS = ("at2_miehe", "wu_pfczm", "smeared_cohesive")


def _assert_rule_message(message: str, missing: tuple[str, ...]) -> None:
    assert f"does not state {', '.join(missing)}." in message
    assert "coefficient pass-through and does not select a law" in message
    assert "m = 2, a1 = 2, a2 = -0.5, a3 = 0" in message
    for preset in TIFFT_PRESETS:
        assert f"model: {preset} is" in message
    assert "zhang_spall_pfczm" not in message  # not a tifft preset


@pytest.mark.parametrize(
    "missing",
    [("xi",), ("a1",), ("a2",), ("xi", "a1", "a2")],
    ids=lambda keys: "-".join(keys),
)
@pytest.mark.parametrize("cls", [PFParams, CompositeBoxelPFParams])
@pytest.mark.parametrize("model_key", [True, False], ids=["canonical", "no_model"])
def test_canonical_card_without_its_coefficients_is_refused(cls, missing, model_key):
    params = {**OLD_DEFAULTS, "model": "canonical"} if model_key else dict(OLD_DEFAULTS)
    for key in missing:
        params.pop(key)
    with pytest.raises(ValidationError) as caught:
        cls(**params)
    _assert_rule_message(str(caught.value), missing)


def test_material_card_in_a_deck_is_refused():
    deck = reference_deck()
    del deck["materials"][1]["PF_model"]["params"]["a1"]
    with pytest.raises(ValidationError) as caught:
        SimConfig.model_validate(deck)
    # params is a PFParams | CoupledPFParams union: the PFParams member carries the rule
    (error,) = [e for e in caught.value.errors() if "does not state" in e["msg"]]
    assert error["loc"][:2] == ("materials", 1)
    _assert_rule_message(error["msg"], ("a1",))


def test_each_driver_of_a_coupled_card_is_checked():
    deck = reference_deck()
    spall = {k: v for k, v in OLD_DEFAULTS.items() if k != "a2"}
    deck["materials"][0]["PF_model"] = {
        "pf_type": "coupled",
        "params": {"asb": dict(OLD_DEFAULTS), "spall": spall},
    }
    with pytest.raises(ValidationError) as caught:
        SimConfig.model_validate(deck)
    # params is a PFParams | CoupledPFParams union: the coupled member reports the spall driver
    (error,) = [e for e in caught.value.errors() if "does not state" in e["msg"]]
    assert "spall" in error["loc"] and "asb" not in error["loc"]
    _assert_rule_message(error["msg"], ("a2",))


def test_explicit_coefficients_normalise_to_the_former_default_argpack():
    got = normalize_pf_params(pf_params_for_builder(PFParams(**OLD_DEFAULTS)))
    expected = {
        "Gc": 4.7,
        "ell": 0.125,
        "kappa": 1e-8,  # the tifft schema default
        "xi": 1.0,
        "m": 2.0,
        "a1": 1.0,
        "a2": 0.0,
        "a3": 0.0,
        "eta_d": 1e-6,  # the tifft schema default
        "c_alpha": 0.0,
        "dev_degradation_beta": 1.0,
    }
    assert {k: got[k].hex() for k in expected} == {k: v.hex() for k, v in expected.items()}


@pytest.mark.parametrize(
    "params",
    [
        {"model": "at2_miehe", "Gc": 1.0, "ell": 1.0},
        {"model": "wu_pfczm", "Gc": 1.0, "ell": 1.0, "ft": 2.0},
    ],
    ids=["at2_miehe", "wu_pfczm"],
)
def test_presets_need_no_coefficients(params):
    assert PFParams(**params).a1 is None


def test_materials_on_different_laws_validate_and_keep_their_own_coefficients():
    """One deck may mix laws: each material is built with the coefficients of its own card."""
    import numpy as np

    from tifft.domains import MaterialDomainManager

    deck = reference_deck()  # carries allow_pfczm_nonconvex_onset: true
    deck["materials"][0]["PF_model"]["params"] = {
        "Gc": 4.7,
        "ell": 0.125,
        "xi": 1.0,
        "m": 2.0,
        "a1": 2.0,
        "a2": -0.5,
        "a3": 0.0,
    }
    deck["materials"][1]["PF_model"]["params"] = {
        "model": "wu_pfczm",
        "Gc": 1.7,
        "ell": 0.1875,
        "ft": 30.0,
    }
    cfg = SimConfig.model_validate(deck)
    phases = np.zeros((4, 4, 4), dtype=np.int32)
    phases.reshape(-1)[1::2] = 1
    mgr = MaterialDomainManager(phases=phases, materials=list(cfg.materials))
    K, G = 5.77e3, 1.0e3
    E = 9.0 * K * G / (3.0 * K + G)
    assert mgr.xi_by_mat.to_numpy()[:2].tolist() == [1.0, 2.0]
    assert mgr.a1_by_mat.to_numpy()[0] == 2.0
    assert mgr.a2_by_mat.to_numpy()[:2].tolist() == [-0.5, -0.5]
    assert mgr.a1_by_mat.to_numpy()[1] == pytest.approx(
        4.0 * E * 1.7 / (np.pi * 0.1875 * 30.0**2), rel=1e-12
    )
