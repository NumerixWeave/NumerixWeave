"""tools/build_capability_corpus.py: portable paths and the committed fixture."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TOOLS_DIR))

import build_capability_corpus as corpus

REPO_ROOT = TOOLS_DIR.parent
FIXTURE = REPO_ROOT / "tests" / "_fixtures" / "capability_corpus"
_HOME_PATH = re.compile(r"/(Users|home)/[A-Za-z0-9._-]+")


def test_relative_values_are_kept_as_written() -> None:
    assert corpus._portable_value("meshes/block.inp") == "meshes/block.inp"
    assert corpus._portable_value("../shared/mesh.inp") == "../shared/mesh.inp"


def test_absolute_value_inside_the_repository_becomes_repo_relative() -> None:
    inside = REPO_ROOT / "examples" / "meshes.json"
    assert corpus._portable_value(str(inside)) == "examples/meshes.json"
    assert corpus._portable_value(f"file://{inside}") == "examples/meshes.json"


def test_absolute_value_outside_the_repository_keeps_only_its_name() -> None:
    outside = REPO_ROOT.parent / "elsewhere" / "results" / "run.csv"
    assert corpus._portable_value(str(outside)) == "<absolute-outside-repo>/run.csv"


def test_messages_lose_repository_and_home_prefixes() -> None:
    msg = f"bad file {REPO_ROOT}/examples/x.yaml near {Path.home()}/scratch"
    scrubbed = corpus._scrub_message(msg)
    assert str(REPO_ROOT) not in scrubbed
    assert str(Path.home()) not in scrubbed
    assert "examples/x.yaml" in scrubbed


def test_committed_fixture_carries_no_machine_specific_path() -> None:
    for name in ("manifest.json", "golden.json", "recognition_oracle.json", "relative_paths.json"):
        text = (FIXTURE / name).read_text(encoding="utf-8")
        assert not _HOME_PATH.search(text), name


def test_manifest_names_this_generator_and_existing_configs() -> None:
    manifest = json.loads((FIXTURE / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["generated_by"] == corpus.SCRIPT_REL
    assert (REPO_ROOT / manifest["generated_by"]).is_file()
    assert manifest["discovery"]["command"] == corpus.DISCOVERY_CMD
    for entry in manifest["entries"]:
        assert (REPO_ROOT / entry["path"]).is_file(), entry["path"]
