"""Entry-point enumeration is cheap; failures and collisions stay explicit."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest

from nw_capabilities.contracts import ErrorCode, ProviderDescriptor, SemanticVersion
from nw_capabilities.discovery import (
    DuplicateProviderIdError,
    discover_provider_descriptors,
    enumerate_provider_entry_points,
    find_provider,
    load_provider,
    load_provider_by_app_id,
)
from nw_capabilities.provider import ProviderRegistration

V1 = SemanticVersion(major=1, minor=0, patch=0)


@dataclass
class FakeEntryPoint:
    name: str
    target: Any
    distribution: str = "mock-dist"
    version: str = "1.0.0"
    value: str = "mock_provider:registration"
    group: str = "numerixweave.capability_providers"
    load_calls: int = 0

    @property
    def dist(self) -> Any:
        return SimpleNamespace(name=self.distribution, version=self.version)

    def load(self) -> Any:
        self.load_calls += 1
        if isinstance(self.target, BaseException):
            raise self.target
        return self.target


def _registration(app_id: str = "mockapp", distribution: str = "mock-dist") -> ProviderRegistration:
    descriptor = ProviderDescriptor(
        provider_id=f"{app_id}-provider",
        distribution=distribution,
        distribution_version="1.0.0",
        provider_api_version=V1,
    )
    return ProviderRegistration(
        app_id=app_id,
        descriptor=descriptor,
        provider_factory=lambda: object(),
    )


def test_enumeration_does_not_import_or_load_entry_point_targets() -> None:
    entry = FakeEntryPoint("mockapp", lambda: _registration())
    assert enumerate_provider_entry_points((entry,)) == (entry,)
    assert entry.load_calls == 0


def test_descriptor_discovery_loads_only_the_lightweight_registration() -> None:
    entry = FakeEntryPoint("mockapp", lambda: _registration())
    records = discover_provider_descriptors((entry,))

    assert len(records) == 1
    assert records[0].available
    assert records[0].descriptor == _registration().descriptor
    assert entry.load_calls == 1


def test_duplicate_app_ids_name_both_distributions() -> None:
    entries = (
        FakeEntryPoint("mockapp", lambda: _registration(distribution="first"), "first"),
        FakeEntryPoint("mockapp", lambda: _registration(distribution="second"), "second"),
    )
    with pytest.raises(DuplicateProviderIdError) as raised:
        discover_provider_descriptors(entries)

    assert raised.value.app_id == "mockapp"
    assert raised.value.distributions == ("first", "second")
    assert "first" in str(raised.value)
    assert "second" in str(raised.value)


def test_a_crashing_descriptor_factory_becomes_one_unavailable_record() -> None:
    entry = FakeEntryPoint("broken", RuntimeError("descriptor exploded"), "bad-dist")
    records = discover_provider_descriptors((entry,))

    assert len(records) == 1
    assert not records[0].available
    assert records[0].error is not None
    assert records[0].error.code == ErrorCode.PROVIDER_DEGRADED
    assert records[0].error.details["distribution"] == "bad-dist"
    assert "descriptor exploded" in records[0].error.message


def test_one_crashing_provider_does_not_hide_the_rest_of_the_listing() -> None:
    entries = (
        FakeEntryPoint("broken", RuntimeError("descriptor exploded"), "bad-dist"),
        FakeEntryPoint("mockapp", lambda: _registration(), "mock-dist"),
    )
    records = discover_provider_descriptors(entries)
    assert [record.app_id for record in records] == ["broken", "mockapp"]
    assert [record.available for record in records] == [False, True]


def test_an_incompatible_provider_major_is_listed_but_not_loadable() -> None:
    descriptor = ProviderDescriptor(
        provider_id="future-provider",
        distribution="future-dist",
        distribution_version="2.0.0",
        provider_api_version=SemanticVersion(major=2, minor=0, patch=0),
    )
    entry = FakeEntryPoint(
        "future",
        lambda: ProviderRegistration(
            app_id="future",
            descriptor=descriptor,
            provider_factory=lambda: object(),
        ),
        "future-dist",
    )
    record = discover_provider_descriptors((entry,))[0]

    assert not record.available
    assert record.incompatible
    assert record.error is not None
    assert record.error.code == ErrorCode.INCOMPATIBLE_PROVIDER_MAJOR
    assert load_provider(record).provider is None


def test_unknown_app_lookup_is_an_explicit_unavailable_result() -> None:
    records = discover_provider_descriptors((FakeEntryPoint("mockapp", lambda: _registration()),))
    assert find_provider(records, "missing") is None

    loaded = load_provider_by_app_id(records, "missing")
    assert not loaded.available
    assert loaded.error is not None
    assert loaded.error.code == ErrorCode.CAPABILITY_UNAVAILABLE
    assert loaded.error.details["app_id"] == "missing"


def test_a_crashing_selected_provider_is_contained_in_the_load_result() -> None:
    def crash() -> object:
        raise RuntimeError("implementation exploded")

    registered = _registration()
    entry = FakeEntryPoint(
        "mockapp",
        lambda: ProviderRegistration(
            app_id=registered.app_id,
            descriptor=registered.descriptor,
            provider_factory=crash,
        ),
    )
    record = discover_provider_descriptors((entry,))[0]
    loaded = load_provider(record)

    assert not loaded.available
    assert loaded.provider is None
    assert loaded.error is not None
    assert loaded.error.code == ErrorCode.PROVIDER_DEGRADED
    assert "implementation exploded" in loaded.error.message
