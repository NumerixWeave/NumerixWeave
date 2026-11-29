"""The conformance kit is reusable and reports all provider contract failures."""

from __future__ import annotations

from nw_capabilities.conformance import (
    ProviderConformanceError,
    assert_provider_conforms,
    check_provider_conformance,
)


def test_mock_provider_passes_the_reusable_conformance_suite() -> None:
    from nw_mock_provider import conformance_fixture, registration

    report = check_provider_conformance(registration().load(), conformance_fixture())
    assert report.passed, report.failures
    assert {
        "protocol",
        "manifest",
        "schemas",
        "authoring",
        "catalogs",
        "operations",
        "documents",
        "run",
    } <= {case.name for case in report.cases}
    assert_provider_conforms(registration().load(), conformance_fixture())


def test_conformance_collects_failures_instead_of_stopping_at_the_first_one() -> None:
    from nw_mock_provider import conformance_fixture, registration

    provider = registration().load()
    provider.schemas = lambda: ()
    provider.catalogs = lambda: ()

    report = check_provider_conformance(provider, conformance_fixture())
    assert not report.passed
    assert {failure.case for failure in report.failures} >= {"schemas", "authoring"}

    try:
        report.raise_for_failures()
    except ProviderConformanceError as error:
        assert "schemas" in str(error)
        assert "authoring" in str(error)
    else:  # pragma: no cover - assertion message is clearer than pytest.raises here
        raise AssertionError("a failing conformance report did not raise")
