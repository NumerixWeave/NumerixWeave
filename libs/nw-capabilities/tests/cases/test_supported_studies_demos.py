"""Current demonstration cases match a listed supported study."""

from __future__ import annotations

from pathlib import Path

import pytest
import tomllib
import yaml

from nw_capabilities.contracts import DocumentSource, SourceFormat
from nw_capabilities.supported_studies import SupportedStudies

REPO_ROOT = Path(__file__).resolve().parents[4]
STUDIES = SupportedStudies.load()
RETIRED = {
    entry["id"]
    for entry in tomllib.loads((REPO_ROOT / "examples/retired_demos.toml").read_text())["retired"]
}


def _normalize(app: str, path: Path) -> dict:
    source = DocumentSource(format=SourceFormat.YAML, path=str(path))
    content = path.read_bytes()
    if app == "tifem":
        from tifem.capabilities.documents import normalize_document, parse_document

        parsed = parse_document(content, source)
        assert parsed.ok and parsed.document is not None
        return normalize_document(parsed.document, repository_root=REPO_ROOT).normalized
    if app == "tifft":
        from tifft.capabilities.documents import normalize_document, parse_document

        parsed = parse_document(content, source)
        assert parsed.ok and parsed.document is not None
        return normalize_document(parsed.document, repository_root=REPO_ROOT).normalized
    from tipf.capabilities.documents import normalize_document, parse_document

    parsed = parse_document(content, source)
    assert parsed.ok and parsed.document is not None
    return normalize_document(parsed.document).normalized


def _cases() -> list[tuple[str, Path]]:
    found: list[tuple[str, Path]] = []
    for path in sorted((REPO_ROOT / "examples/fem/demos").glob("*/config.yaml")):
        if f"fem/{path.parent.name}" in RETIRED:
            continue
        found.append(("tifem", path))
    for path in sorted((REPO_ROOT / "examples/fft/demos").glob("*/config*.yaml")):
        found.append(("tifft", path))
    for path in sorted((REPO_ROOT / "examples/pf/demos").glob("*/config*.yaml")):
        authored = yaml.safe_load(path.read_text(encoding="utf-8"))
        if str(authored.get("version")) == "2.0" and authored.get("physics_complete") is not False:
            found.append(("tipf", path))
    return found


@pytest.mark.parametrize(("app", "path"), _cases(), ids=lambda item: getattr(item, "name", item))
def test_a_current_demo_matches_a_supported_study(app: str, path: Path) -> None:
    try:
        normalized = _normalize(app, path)
    except Exception as exc:
        if type(exc).__name__ != "DocumentRefusedError":
            raise
        pytest.skip(f"{path.parent.name} is not a normalizable case: {exc}")
    covered = STUDIES.covering(app, normalized)
    assert covered is not None, path
