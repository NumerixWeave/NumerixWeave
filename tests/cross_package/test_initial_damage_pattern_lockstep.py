"""Schema lockstep for tifem / tifft InitialDamagePatternConfig pore plumbing."""

from __future__ import annotations

from typing import get_args

import pytest
from pydantic import ValidationError

from tifem.Sim_managers.config.schema import InitialDamagePatternConfig as FemPat
from tifft.Sim_managers.config.schema import InitialDamagePatternConfig as FftPat

_PORE_FIELDS = ("semi_axes", "exponent", "surface_eps", "fd_grad", "radius")
_EXPECTED_PATTERNS = {
    "penny",
    "cylinder_conic",
    "curved_band",
    "sphere",
    "ellipsoid",
    "superellipsoid",
}


def _constraint_map(info):
    """Compare FieldInfo.metadata (Gt/Ge/Le/MinLen), not descriptions."""
    out = {}
    for m in info.metadata:
        for attr in ("gt", "ge", "le", "lt", "min_length", "max_length"):
            if hasattr(m, attr):
                out[f"{type(m).__name__}.{attr}"] = getattr(m, attr)
    return out


def test_pattern_literals_match():
    assert set(get_args(FemPat.model_fields["pattern"].annotation)) == _EXPECTED_PATTERNS
    assert set(get_args(FftPat.model_fields["pattern"].annotation)) == _EXPECTED_PATTERNS


def test_radius_is_optional_on_both():
    assert FemPat.model_fields["radius"].is_required() is False
    assert FftPat.model_fields["radius"].is_required() is False


def test_pore_field_constraints_match():
    for name in _PORE_FIELDS:
        a, b = FemPat.model_fields[name], FftPat.model_fields[name]
        assert a.is_required() is b.is_required(), name
        assert _constraint_map(a) == _constraint_map(b), name


def test_new_validator_strings_match():
    shared = {
        "type": "pattern",
        "center": [0.0, 0.0, 0.0],
        "Gf": 1.0,
        "ft": 1.0,
        "E0": 1.0,
        "ell0": 1.0,
    }
    cases = [
        ({"pattern": "sphere"}, "requires 'radius'"),
        ({"pattern": "ellipsoid"}, "requires 'semi_axes'"),
        ({"pattern": "superellipsoid"}, "requires 'semi_axes'"),
    ]
    for extra, needle in cases:
        for model in (FemPat, FftPat):
            try:
                model(**shared, **extra)
            except ValidationError as exc:
                assert needle in str(exc)
            else:
                raise AssertionError(f"{model.__module__} accepted {extra}")


def test_at2_warning_substrings_match():
    shared = {
        "type": "pattern",
        "center": [0.0, 0.0, 0.0],
        "Gf": 1.0,
        "ft": 1.0,
        "E0": 1.0,
        "ell0": 1.0,
        "family": "at2",
    }
    for model in (FemPat, FftPat):
        with pytest.warns(UserWarning, match="profile"):
            model(**shared, pattern="sphere", radius=1.0, profile="gaussian")
        with pytest.warns(UserWarning, match="frac_need_clamp"):
            model(
                **shared,
                pattern="superellipsoid",
                exponent=8.0,
                semi_axes=[1, 1, 1],
                profile="exp",
            )
        with pytest.warns(UserWarning, match="ignores 'exponent'"):
            model(
                **shared,
                pattern="ellipsoid",
                semi_axes=[1, 1, 1],
                exponent=8.0,
                profile="exp",
            )
