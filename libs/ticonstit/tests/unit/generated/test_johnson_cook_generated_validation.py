"""``JohnsonCookGenerated`` rejects parameters outside the ``constraints`` of its law spec.

The constraints are read from ``laws/plasticity/johnson_cook.yaml``, so a regenerated carrier
that drops a check fails here. The same bounds are checked by the hand-written
``Stress_models.PlasticityModels.JohnsonCook``; the last test pins that the two agree.
"""

import math
import re
from pathlib import Path

import pytest
import yaml

from ticonstit import registry
from ticonstit.Stress_models.PlasticityModels import JohnsonCook as HandWrittenJohnsonCook

# Johnson-Cook 1983 OFHC copper, the law spec's canonical parameters.
_VALID = {
    "A": 90.0e6,
    "B": 292.0e6,
    "n_JC": 0.31,
    "C_JC": 0.025,
    "m_JC": 1.09,
    "T_ref": 298.0,
    "T_melt": 1356.0,
    "edot_ref": 1.0,
}

# Generated-law key -> hand-written JohnsonCook key (same physical parameter).
_HAND_WRITTEN_KEY = {
    "A": "A",
    "B": "B",
    "n_JC": "n",
    "C_JC": "C",
    "m_JC": "m",
    "T_ref": "T_ref",
    "T_melt": "T_melt",
    "edot_ref": "edot0",
}

_CONSTRAINT = re.compile(r"^\s*(\w+)\s*(>=|>)\s*(\w+|0)\s*$")


def _spec_constraints() -> list[str]:
    here = Path(__file__).resolve()
    for parent in here.parents:
        path = parent / "laws" / "plasticity" / "johnson_cook.yaml"
        if path.is_file():
            with path.open(encoding="utf-8") as fh:
                return yaml.safe_load(fh)["constraints"]
    raise AssertionError(f"laws/plasticity/johnson_cook.yaml not found above {here}")


def _violations(constraint: str) -> list[dict]:
    """Parameter sets that break ``constraint`` (boundary value, beyond it, and NaN)."""
    match = _CONSTRAINT.match(constraint)
    assert match, f"unsupported constraint form: {constraint!r}"
    lhs, op, rhs = match.groups()
    bound = 0.0 if rhs == "0" else _VALID[rhs]
    bad_values = [bound - 1.0, math.nan] + ([bound] if op == ">" else [])
    return [{**_VALID, lhs: value} for value in bad_values]


def _build_generated(params: dict):
    return registry.get("plasticity", "JohnsonCookGenerated").cls(params)


def test_valid_parameters_are_accepted():
    law = _build_generated(_VALID)
    assert law.T_melt > law.T_ref


def test_spec_declares_the_hand_written_bounds():
    assert sorted(_spec_constraints()) == sorted(
        ["edot_ref > 0", "m_JC > 0", "B >= 0", "n_JC >= 0", "C_JC >= 0", "T_melt > T_ref"]
    )


@pytest.mark.parametrize("constraint", _spec_constraints())
def test_every_spec_constraint_is_enforced(constraint):
    name = _CONSTRAINT.match(constraint).group(1)
    for params in _violations(constraint):
        with pytest.raises(ValueError, match=rf"JohnsonCookGenerated requires {name} >"):
            _build_generated(params)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"T_melt": 298.0}, r"T_melt > T_ref"),
        ({"T_melt": 200.0}, r"T_melt > T_ref"),
        ({"m_JC": 0.0}, r"m_JC > 0"),
        ({"m_JC": -1.0}, r"m_JC > 0"),
        ({"edot_ref": 0.0}, r"edot_ref > 0"),
        ({"edot_ref": -1.0}, r"edot_ref > 0"),
    ],
)
def test_degenerate_thermal_and_rate_parameters_are_rejected(override, message):
    with pytest.raises(ValueError, match=message):
        _build_generated({**_VALID, **override})


@pytest.mark.parametrize("constraint", _spec_constraints())
def test_hand_written_law_rejects_the_same_finite_violations(constraint):
    for params in _violations(constraint):
        if any(isinstance(v, float) and math.isnan(v) for v in params.values()):
            continue  # the hand-written >= 0 checks let NaN through; cards reject NaN earlier
        mapped = {_HAND_WRITTEN_KEY[k]: v for k, v in params.items()}
        with pytest.raises(ValueError, match="JohnsonCook requires"):
            HandWrittenJohnsonCook.make_params(mapped)
