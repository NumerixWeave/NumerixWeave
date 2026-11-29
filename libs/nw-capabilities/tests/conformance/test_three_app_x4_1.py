"""Aggregate document and neutral-boundary contract for all providers.

The individual provider suites own their application-specific assertions.  This
test deliberately uses only the public provider protocol to prove that the
same client-facing lifecycle holds across the classified repository corpus.
"""

from __future__ import annotations

import json
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from typing import Any

from nw_capabilities.contracts import DocumentSource, RenderProfile, SourceFormat
from tifem.capabilities.provider import TifemCapabilityProvider
from tifft.capabilities.provider import TifftCapabilityProvider
from tipf.capabilities.provider import TipfCapabilityProvider

REPO_ROOT = Path(__file__).resolve().parents[4]
CORPUS_MANIFEST = REPO_ROOT / "tests/_fixtures/capability_corpus/manifest.json"
BOUNDARY_CHECK = REPO_ROOT / "tools/check_studio_separation.py"


def _capability_boundary_violations() -> list[str]:
    """Load the repository boundary checker without relying on ``sys.path``."""

    spec = spec_from_file_location("_nw_check_studio_separation", BOUNDARY_CHECK)
    assert spec is not None and spec.loader is not None
    checker = module_from_spec(spec)
    spec.loader.exec_module(checker)
    return checker.capability_boundary_violations(REPO_ROOT)


def _providers() -> dict[str, Any]:
    """Construct independent providers; the neutral layer owns no app union."""

    return {
        "tifem": TifemCapabilityProvider(repository_root=REPO_ROOT),
        "tifft": TifftCapabilityProvider(repository_root=REPO_ROOT),
        "tipf": TipfCapabilityProvider(),
    }


def _source(entry: dict[str, Any]) -> DocumentSource:
    return DocumentSource(format=SourceFormat.YAML, path=entry["path"])


def test_full_classified_corpus_uses_one_protocol_lifecycle_per_app() -> None:
    entries = json.loads(CORPUS_MANIFEST.read_text(encoding="utf-8"))["entries"]
    assert Counter(entry["app"] for entry in entries) == {"tifem": 70, "tifft": 10, "tipf": 8}

    providers = _providers()
    observed: Counter[tuple[str, bool]] = Counter()
    for entry in entries:
        app_id = entry["app"]
        provider = providers[app_id]
        content = (REPO_ROOT / entry["path"]).read_bytes()
        source = _source(entry)

        # Recognition remains provider-owned.  The highest scoring provider
        # determines selection; this makes cross-app ambiguity visible rather
        # than relying on a filename or an app-id field in the source document.
        candidates = [
            candidate_provider.recognize(content, source)
            for candidate_provider in providers.values()
        ]
        best = max(candidates, key=lambda candidate: (candidate.score, candidate.app_id))
        assert best.app_id == app_id, entry["path"]

        parsed = provider.parse(content, source)
        assert parsed.ok and parsed.document is not None, entry["path"]
        evaluated = provider.evaluate(parsed.document)
        expected_valid = bool(entry["validation"]["ok"])
        assert evaluated.valid is expected_valid, (entry["path"], evaluated.diagnostics)
        observed[(app_id, evaluated.valid)] += 1
        if not evaluated.valid:
            continue

        normalized = provider.normalize(parsed.document)
        rendered = provider.render(normalized, RenderProfile.CANONICAL, SourceFormat.YAML)
        reparsed = provider.parse(rendered.text.encode("utf-8"), source)
        assert reparsed.ok and reparsed.document is not None, entry["path"]
        reevaluated = provider.evaluate(reparsed.document)
        assert reevaluated.valid, (entry["path"], reevaluated.diagnostics)
        assert provider.normalize(reparsed.document).normalized == normalized.normalized, entry[
            "path"
        ]

    assert observed == {
        ("tifem", True): 65,
        ("tifem", False): 5,
        ("tifft", True): 10,
        ("tipf", True): 7,
        ("tipf", False): 1,
    }


def test_generic_capability_source_has_no_app_dispatch_or_fixed_domain_path() -> None:
    """The shared protocol may block app imports, but it may not select one."""

    assert _capability_boundary_violations() == []

    source_root = REPO_ROOT / "libs/nw-capabilities/src/nw_capabilities"
    forbidden_paths = (
        "apps/tifem",
        "apps/tifft",
        "apps/tipf",
        "examples/fem",
        "examples/fft",
        "examples/pf",
    )
    offenders = [
        str(path.relative_to(REPO_ROOT))
        for path in source_root.rglob("*.py")
        if "server/compat" not in str(path.relative_to(source_root))
        and any(path_token in path.read_text(encoding="utf-8") for path_token in forbidden_paths)
    ]
    assert offenders == []
