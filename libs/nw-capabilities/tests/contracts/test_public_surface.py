"""The published surface: one list, immutable models, minor-tolerant models.

``nw_capabilities`` re-exports ``nw_capabilities.contracts`` verbatim. The two
lists are asserted equal here so the top-level package cannot drift behind the
contract package as C1-3/C1-4 add surface.
"""

from __future__ import annotations

import inspect

from pydantic import BaseModel, RootModel

import nw_capabilities
import nw_capabilities.contracts as contracts

# RootModel has no named fields, so ``extra`` is meaningless for it.
_EXTRA_EXEMPT = (RootModel,)

# A request, not data that is passed on: an option the service does not know must be refused.
_REFUSES_UNKNOWN_FIELDS = (contracts.RunOptions,)


def _public_models() -> list[type[BaseModel]]:
    return [
        obj
        for name in contracts.__all__
        if inspect.isclass(obj := getattr(contracts, name)) and issubclass(obj, BaseModel)
    ]


def test_the_top_level_package_re_exports_the_contract_package() -> None:
    assert nw_capabilities.__all__ == contracts.__all__
    for name in contracts.__all__:
        assert getattr(nw_capabilities, name) is getattr(contracts, name), name


def test_every_exported_name_resolves() -> None:
    for name in contracts.__all__:
        assert hasattr(contracts, name), name
    assert len(set(contracts.__all__)) == len(contracts.__all__)


def test_there_are_public_models_to_check() -> None:
    assert len(_public_models()) >= 20


def test_every_contract_model_is_immutable() -> None:
    """A contract object handed to a client must not be edited in place."""
    for model in _public_models():
        assert model.model_config.get("frozen") is True, model.__name__


def test_every_contract_model_tolerates_unknown_minor_fields() -> None:
    """D-014: a newer producer's compatible-minor field must survive, not crash."""
    for model in _public_models():
        if issubclass(model, _EXTRA_EXEMPT):
            continue
        if model in _REFUSES_UNKNOWN_FIELDS:
            assert model.model_config.get("extra") == "forbid", model.__name__
            continue
        assert model.model_config.get("extra") == "allow", model.__name__


def test_an_unknown_minor_field_survives_a_round_trip() -> None:
    payload = {
        "code": "provider_degraded",
        "message": "provider failed to load",
        "producer_version": {"major": 1, "minor": 3, "patch": 0},
        "retry_after_seconds": 30,
    }
    envelope = contracts.ErrorEnvelope.model_validate(payload)
    assert envelope.model_dump(mode="json")["retry_after_seconds"] == 30
