"""``amor_tension`` is a deprecated alias of the ``mean_stress_unilateral`` spall closure."""

from __future__ import annotations

import pytest

from ticonstit.bricks import damage_coupling as dc


def test_alias_resolves_to_the_same_closure_with_a_deprecation_warning():
    with pytest.warns(DeprecationWarning, match="'mean_stress_unilateral'"):
        resolved = dc.resolve_deviatoric_spall_closure("amor_tension")
    assert resolved is dc.spall_closure_mean_stress_unilateral
    assert dc.spall_closure_amor_tension is dc.spall_closure_mean_stress_unilateral
    with pytest.warns(DeprecationWarning):
        assert dc.canonical_deviatoric_spall_closure("AMOR_TENSION") == "mean_stress_unilateral"
    with pytest.warns(DeprecationWarning):
        assert not dc.closure_uses_crack_normal("amor_tension")


def test_current_names_do_not_warn(recwarn):
    for name in ("none", "mean_stress_unilateral", "crack_normal"):
        assert dc.canonical_deviatoric_spall_closure(name) == name
        dc.resolve_deviatoric_spall_closure(name)
    assert not [w for w in recwarn if issubclass(w.category, DeprecationWarning)]
    assert "amor_tension" not in dc.DEVIATORIC_SPALL_CLOSURES
