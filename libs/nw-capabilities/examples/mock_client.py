"""Drive a capability provider without importing Studio or an application."""

from __future__ import annotations

import json
import sys

from nw_mock_provider import conformance_fixture, registration

from nw_capabilities.conformance import assert_provider_conforms
from nw_capabilities.contracts import RenderProfile, SourceFormat


def main() -> int:
    provider = registration().load()
    fixture = conformance_fixture()
    report = assert_provider_conforms(provider, fixture)
    parsed = provider.parse(fixture.content, fixture.source)
    if parsed.document is None:
        raise RuntimeError("the reference document did not parse")
    normalized = provider.normalize(parsed.document)
    rendered = provider.render(normalized, RenderProfile.CANONICAL, SourceFormat.JSON)
    run_spec = provider.prepare_run(parsed.document)
    payload = {
        "app_id": provider.manifest().app_id,
        "conformance": "passed" if report.passed else "failed",
        "rendered": json.loads(rendered.text),
        "run_argv": list(run_spec.argv),
        "studio_imported": any(
            name == "studio" or name.startswith("studio.") for name in sys.modules
        ),
    }
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
