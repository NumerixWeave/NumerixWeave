"""The finite-strain behaviour factory rejects the Nixon J2-J3 criterion as not ready and admits the other criteria."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti

import ticonstit.bricks.behaviour_factory as behaviour_factory
from ticonstit.bricks.behaviour_contracts import (
    FINITE_STRAIN_BEHAVIOUR_CONTRACT,
    BehaviourCompatibility,
)
from ticonstit.bricks.behaviour_factory import build_finite_strain_behaviour
from ticonstit.criteria.nixon_j2j3 import NixonCriterion, NixonParams
from ticonstit.Mat_Obj_builder import build_material
from ticonstit.Stress_models import NixonRateHardening

_ROOT = Path(__file__).resolve().parents[5]
_GOLDEN_PATH = _ROOT / "tests/oracles/data/nixon_goldens.npz"
_ORACLE_PATH = _ROOT / "libs/ticonstit/tests/_helpers/oracles/nixon_reference.py"

_spec = importlib.util.spec_from_file_location("_nixon_reference", _ORACLE_PATH)
assert _spec and _spec.loader
_oracle = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_oracle)

with np.load(_GOLDEN_PATH, allow_pickle=False) as _loaded:
    _GOLDEN = {name: _loaded[name].copy() for name in _loaded.files}

_KNOTS = tuple(float(v) for v in _GOLDEN["peeq_knots"])
_ROWS = tuple(tuple(float(v) for v in row) for row in _GOLDEN["coefficient_values"])
_FIXED = tuple(float(v) for v in _GOLDEN["a1_a5_a6"])
_HARDENING = dict(
    zip(
        ("sigma0", "eps0", "n", "m", "edot0"),
        (float(v) for v in _GOLDEN["hardening_parameters"]),
        strict=True,
    )
)


class _Context:
    ti_type = ti.f64


class _SentinelFiniteStrainBehaviour:
    compatibility = BehaviourCompatibility(
        criteria=frozenset({"j2", "hill48", "yld2004_18p", "yld2011_27p"}),
        requires_hardening=True,
        requires_stress_model=False,
    )

    def __init__(self, *, model_config, criterion, hardening, context):
        self.arguments = (model_config, criterion, hardening, context)


def _nixon_params():
    return NixonParams(
        peeq_knots=_KNOTS,
        a2_values=_ROWS[0],
        a3_values=_ROWS[1],
        a4_values=_ROWS[2],
        c_values=_ROWS[3],
        a1=_FIXED[0],
        a5=_FIXED[1],
        a6=_FIXED[2],
    )


def _nixon_material():
    young = float(_oracle.MATERIAL["young_modulus_mpa"])
    poisson = float(_oracle.MATERIAL["poisson_ratio"])
    return {
        "id": 87,
        "HyperElastic": {
            "model": "log_strain_associative",
            "K": young / (3.0 * (1.0 - 2.0 * poisson)),
            "mu": young / (2.0 * (1.0 + poisson)),
            "Criterion": {
                "model": "nixon_j2j3",
                "peeq_knots": _KNOTS,
                "a2_values": _ROWS[0],
                "a3_values": _ROWS[1],
                "a4_values": _ROWS[2],
                "c_values": _ROWS[3],
                "a1": _FIXED[0],
                "a5": _FIXED[1],
                "a6": _FIXED[2],
            },
            "Plastic": {"type": "NixonRateHardening", **_HARDENING},
        },
    }


def _direct_build(criterion):
    return build_finite_strain_behaviour(
        {"model": "HenckyAssociativePlasticity", "K": 1.0, "mu": 0.5},
        criterion=criterion,
        hardening=NixonRateHardening(_HARDENING, ti.f64),
        context=_Context(),
    )


def _install_sentinel_registry(monkeypatch):
    calls = []

    def resolve(name, contract):
        calls.append((name, contract))
        return SimpleNamespace(cls=_SentinelFiniteStrainBehaviour)

    monkeypatch.setattr(behaviour_factory, "_registered_behaviour", resolve)
    return calls


class TestNixonHenckyRejection:
    def test_direct_factory_rejects_concrete_nixon_as_not_ready(self):
        criterion = NixonCriterion(_nixon_params(), ti.f64)
        with pytest.raises(NotImplementedError, match="not ready") as caught:
            _direct_build(criterion)
        assert "nixon_j2j3" in str(caught.value).lower()

    @pytest.mark.parametrize("attribute", ["model", "name"])
    def test_duck_typed_nixon_component_cannot_bypass_guard(self, attribute):
        criterion = type("_NixonDouble", (), {attribute: "NiXoN_J2J3"})()
        with pytest.raises(NotImplementedError, match="not ready"):
            _direct_build(criterion)

    def test_guard_precedes_registry_lookup_and_brick_construction(self, monkeypatch):
        def forbidden(*_args, **_kwargs):
            raise AssertionError("registry and constructor path must not be reached")

        monkeypatch.setattr(behaviour_factory, "_registered_behaviour", forbidden)
        monkeypatch.setattr(behaviour_factory, "_construct", forbidden)
        with pytest.raises(NotImplementedError, match="not ready"):
            _direct_build({"model": "nixon_j2j3"})

    def test_log_strain_associative_builder_propagates_not_ready(self):
        with pytest.raises(NotImplementedError, match="not ready") as caught:
            build_material(_nixon_material())
        assert "nixon_j2j3" in str(caught.value).lower()

    @pytest.mark.parametrize("criterion_name", ["j2", "yld2004_18p"])
    def test_non_nixon_finite_strain_criteria_still_reach_construction(
        self, monkeypatch, criterion_name
    ):
        calls = _install_sentinel_registry(monkeypatch)
        criterion = {"model": criterion_name}
        hardening = object()
        context = object()
        config = {"model": "Sentinel"}
        result = build_finite_strain_behaviour(
            config,
            criterion=criterion,
            hardening=hardening,
            context=context,
        )
        assert isinstance(result, _SentinelFiniteStrainBehaviour)
        assert result.arguments == (config, criterion, hardening, context)
        assert calls == [("Sentinel", FINITE_STRAIN_BEHAVIOUR_CONTRACT)]
