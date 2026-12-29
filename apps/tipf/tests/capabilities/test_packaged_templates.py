"""Packaged TiPF templates match the checkout demos."""

from __future__ import annotations

from pathlib import Path

from tipf.capabilities.templates import build_templates

REPO_ROOT = Path(__file__).resolve().parents[4]
PACKAGED = Path(__file__).resolve().parents[2] / "src/tipf/capabilities/demo_templates"


def test_packaged_demo_yaml_matches_the_checkout() -> None:
    live = REPO_ROOT / "examples/pf/demos"
    packaged_configs = sorted(PACKAGED.glob("*/config*.yaml"))
    assert packaged_configs
    for packaged in packaged_configs:
        live_file = live / packaged.relative_to(PACKAGED)
        assert live_file.is_file()
        assert packaged.read_text(encoding="utf-8") == live_file.read_text(encoding="utf-8")


def test_templates_still_list_when_the_working_directory_is_not_a_checkout(
    tmp_path: Path,
) -> None:
    templates = build_templates(repository_root=tmp_path)
    expected = {
        path.relative_to(REPO_ROOT).as_posix()
        for path in (REPO_ROOT / "examples/pf/demos").glob("*/config*.yaml")
        if str(__import__("yaml").safe_load(path.read_text(encoding="utf-8")).get("version"))
        == "2.0"
    }
    assert {template.model_extra["source_path"] for template in templates} == expected
