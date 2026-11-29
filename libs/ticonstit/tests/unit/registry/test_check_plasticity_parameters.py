"""``registry.check_plasticity_parameters``: a flat card mapping checked against the
parameter names a registered plasticity law declares."""

from __future__ import annotations

import math

import pytest

import ticonstit  # noqa: F401 (registers the hand-written and generated laws at import)
from ticonstit.registry import check_plasticity_parameters

SWIFT_VOCE = {"sigma0": 300.0e6, "Q_inf": 150.0e6, "b": 12.0}


def test_returns_floats_for_required_and_optional_names():
    params = {**SWIFT_VOCE, "K": 400, "n": 0.4}
    checked = check_plasticity_parameters("SwiftVoce", params)
    assert checked == {"sigma0": 300.0e6, "Q_inf": 150.0e6, "b": 12.0, "K": 400.0, "n": 0.4}
    assert all(type(value) is float for value in checked.values())


def test_unknown_law_lists_the_registered_laws():
    with pytest.raises(ValueError, match=r"Unknown plasticity law 'SwiftVoc'.*SwiftVoce"):
        check_plasticity_parameters("SwiftVoc", SWIFT_VOCE)


def test_law_without_declared_names_is_refused():
    # The hand-written laws register without required/optional names.
    with pytest.raises(ValueError, match="declares no parameter names"):
        check_plasticity_parameters("VoceHardening", {"sigma0": 1.0})


def test_unknown_parameter_names_the_declared_ones():
    with pytest.raises(ValueError, match=r"Unknown parameter\(s\) \['Q'\].*required="):
        check_plasticity_parameters("SwiftVoce", {**SWIFT_VOCE, "Q": 1.0})


def test_missing_required_parameter():
    params = {"sigma0": 300.0e6, "b": 12.0}
    with pytest.raises(ValueError, match=r"Missing required parameter\(s\) \['Q_inf'\]"):
        check_plasticity_parameters("SwiftVoce", params)


@pytest.mark.parametrize("value", [True, "1e6", None, [1.0, 2.0]])
def test_non_real_values_are_type_errors(value):
    with pytest.raises(TypeError, match="'b' of plasticity law 'SwiftVoce' must be a real scalar"):
        check_plasticity_parameters("SwiftVoce", {**SWIFT_VOCE, "b": value})


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_non_finite_values_are_refused(value):
    with pytest.raises(ValueError, match="must be finite"):
        check_plasticity_parameters("SwiftVoce", {**SWIFT_VOCE, "b": value})


def test_table_valued_parameter_is_not_a_scalar():
    table = [[0.0, 200.0e6], [0.1, 300.0e6]]
    with pytest.raises(TypeError, match="'table' of plasticity law 'TabulatedIsotropic'"):
        check_plasticity_parameters("TabulatedIsotropic", {"table": table})


def test_non_mapping_is_refused():
    with pytest.raises(TypeError, match="must be a mapping"):
        check_plasticity_parameters("SwiftVoce", [("sigma0", 1.0)])
