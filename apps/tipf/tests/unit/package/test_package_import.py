"""tipf.__version__ matches the member's pyproject version."""

import tomllib
from pathlib import Path

import tipf


def test_version_matches_build_metadata():
    pyproject = Path(tipf.__file__).resolve().parents[2] / "pyproject.toml"
    project = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]
    assert tipf.__version__ == project["version"]
