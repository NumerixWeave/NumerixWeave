"""Descriptor discovery stays below application and accelerator imports."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import tomllib

from nw_capabilities.contracts import PROVIDER_ENTRY_POINT_GROUP


def test_mock_provider_is_registered_by_distribution_metadata_only() -> None:
    package_root = Path(__file__).resolve().parents[2]
    project = tomllib.loads(
        (package_root / "examples" / "mock_provider" / "pyproject.toml").read_text(encoding="utf-8")
    )
    assert project["project"]["entry-points"] == {
        PROVIDER_ENTRY_POINT_GROUP: {"mockapp": "nw_mock_provider:registration"}
    }
    assert project["project"]["dependencies"] == ["nw-capabilities>=0.3.0,<0.4"]


def test_descriptor_discovery_does_not_initialize_heavy_runtimes() -> None:
    package_root = Path(__file__).resolve().parents[2]
    mock_src = package_root / "examples" / "mock_provider" / "src"
    script = textwrap.dedent(
        """
        import importlib
        import sys
        from types import SimpleNamespace

        from nw_capabilities.discovery import discover_provider_descriptors

        class EntryPoint:
            name = "mockapp"
            group = "numerixweave.capability_providers"
            value = "nw_mock_provider:registration"
            dist = SimpleNamespace(name="nw-mock-provider", version="0.1.0")

            def load(self):
                return importlib.import_module("nw_mock_provider").registration

        records = discover_provider_descriptors((EntryPoint(),))
        assert records[0].available
        assert "nw_mock_provider.implementation" not in sys.modules
        forbidden = {"taichi", "torch", "tifem", "tifft", "tipf"}
        assert forbidden.isdisjoint(sys.modules), forbidden.intersection(sys.modules)
        """
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        path for path in (str(mock_src), env.get("PYTHONPATH", "")) if path
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout
