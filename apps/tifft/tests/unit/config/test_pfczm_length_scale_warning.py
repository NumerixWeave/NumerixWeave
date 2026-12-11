"""Onset-convexity floor of every phase-field block (an error unless
``allow_pfczm_nonconvex_onset``), checked per crack function on ``canonical`` cards as on
``wu_pfczm``; for ``wu_pfczm``, ``ell > l_ch/4`` and a voxel spacing above ``ell/5`` warn."""

from __future__ import annotations

import warnings

import pytest
from pydantic import ValidationError
from tifft_reference_deck import reference_deck

from ticonstit.PFF.normalize_pf_params import PFCZMLengthScaleWarning
from tifft.Sim_managers.config.schema import SimConfig

# E = 9KG/(3K+G) = 2.08e4, Gc = 4.7 and ell = 0.125 on material 0: l_ch = E Gc/ft^2


QUADRATIC = {"m": 2.0, "a1": 2.0, "a2": -0.5, "a3": 0.0}


def _deck(ft: float, *, spacing: float = 0.02, **top) -> dict:
    deck = reference_deck()
    deck["allow_pfczm_nonconvex_onset"] = False
    deck["grid"]["spacing"] = spacing
    params = deck["materials"][0]["PF_model"]["params"]
    for key in ("xi", "a1", "a2"):  # the preset derives them
        params.pop(key)
    params.update({"model": "wu_pfczm", "ft": ft})
    deck["materials"][1]["PF_model"]["params"].update(QUADRATIC)
    return {**deck, **top}


def _canonical_deck(params0: dict, params1: dict | None = None, **top) -> dict:
    deck = reference_deck()
    deck["allow_pfczm_nonconvex_onset"] = False
    deck["materials"][0]["PF_model"]["params"].update(params0)
    deck["materials"][1]["PF_model"]["params"].update(QUADRATIC if params1 is None else params1)
    return {**deck, **top}


def _pfczm_warnings(deck: dict) -> list[str]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        SimConfig.model_validate(deck)
    return [str(w.message) for w in caught if issubclass(w.category, PFCZMLengthScaleWarning)]


def test_wu_pfczm_below_the_floor_is_an_error_naming_the_override():
    # ft = 1000: l_ch = 0.0977, a1 = 0.995 < 2
    with pytest.raises(ValidationError) as caught:
        SimConfig.model_validate(_deck(1000.0))
    message = str(caught.value)
    assert "material id=0 PF_model.params (model=wu_pfczm, softening=linear)" in message
    assert "m + a2 + 1/2 = 2" in message and "ell <= 0.06222" in message
    assert "allow_pfczm_nonconvex_onset: true" in message


def test_wu_pfczm_floor_override_validates_and_warns_once():
    (message,) = _pfczm_warnings(_deck(1000.0, allow_pfczm_nonconvex_onset=True))
    assert message.startswith("material id=0 PF_model.params (model=wu_pfczm, softening=linear)")
    assert message.endswith("Allowed by allow_pfczm_nonconvex_onset: true.")


def test_wu_pfczm_above_a_quarter_of_l_ch_is_advised():
    # ft = 500: l_ch = 0.391, a1 = 3.98 meets the floor but ell > l_ch/4 = 0.0978
    (message,) = _pfczm_warnings(_deck(500.0))
    assert "ell is above l_ch/4 = 0.09773" in message and "0.1 and 0.38 of l_ch" in message


def test_wu_pfczm_voxel_spacing_above_ell_over_5_is_advised():
    (message,) = _pfczm_warnings(_deck(100.0, spacing=0.0625))
    assert message == (
        "material id=0 PF_model.params: h = 0.0625, the largest voxel spacing, is above "
        "ell/5 = 0.025 (ell = 0.125). The PF-CZM papers resolve ell with h between ell/5 and "
        "ell/10; a coarser mesh smears the damage band and over-estimates the dissipated energy."
    )


def test_wu_pfczm_within_the_rules_is_silent():
    assert _pfczm_warnings(_deck(100.0)) == []


def test_canonical_card_below_its_floor_is_an_error_naming_its_law():
    with pytest.raises(ValidationError) as caught:
        SimConfig.model_validate(_canonical_deck({}))
    message = str(caught.value)
    assert "material id=0 PF_model.params (model=canonical, xi=1: alpha = d," in message
    assert "a1 = 1 is below m + a2 = 2" in message and "; a3 not set on the card" in message
    assert "m = 2, a1 = 2, a2 = -0.5, a3 = 0" in message
    assert "allow_pfczm_nonconvex_onset: true" in message
    assert "PF-CZM" not in message and "material id=1" not in message


def test_canonical_override_validates_and_warns_once():
    (message,) = _pfczm_warnings(_canonical_deck({"a1": 1.5}, allow_pfczm_nonconvex_onset=True))
    assert message.startswith("material id=0 PF_model.params (model=canonical, xi=1")
    assert "a1 = 1.5 is below m + a2 = 2" in message
    assert message.endswith("Allowed by allow_pfczm_nonconvex_onset: true.")


@pytest.mark.parametrize("xi", [0.0, 1.0, 2.0])
def test_admissible_canonical_card_is_silent(xi):
    assert _pfczm_warnings(_canonical_deck({"xi": xi, **QUADRATIC})) == []


def test_coupled_card_names_the_driver_below_its_floor():
    deck = _canonical_deck({})
    good = {"Gc": 4.7, "ell": 0.125, "xi": 1.0, **QUADRATIC}
    deck["materials"][0]["PF_model"] = {
        "pf_type": "coupled",
        "params": {"asb": good, "spall": {**good, "xi": 2.0, "a1": 1.9}},
    }
    with pytest.raises(ValidationError) as caught:
        SimConfig.model_validate(deck)
    message = str(caught.value)
    assert "material id=0 PF_model.params.spall (model=canonical, xi=2" in message
    assert "a1 = 1.9 is below m + a2 + 1/2 = 2" in message
    assert "PF_model.params.asb" not in message
