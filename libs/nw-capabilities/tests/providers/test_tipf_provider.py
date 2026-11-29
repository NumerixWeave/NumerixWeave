"""Installed-distribution boundary checks for the app-owned TiPF provider."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import tomllib

from nw_capabilities.contracts import PROVIDER_ENTRY_POINT_GROUP

REPO_ROOT = Path(__file__).resolve().parents[4]
TIPF_ROOT = REPO_ROOT / "apps/tipf"


def test_tipf_distribution_registers_import_light_descriptor() -> None:
    project = tomllib.loads((TIPF_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert project["project"]["entry-points"] == {
        PROVIDER_ENTRY_POINT_GROUP: {"tipf": "tipf_capability_descriptor:registration"}
    }
    # The distribution is `nw-` + the import name; the import stays `tipf`.
    assert project["project"]["name"] == "nw-tipf"
    assert "nw-capabilities>=0.2.0,<0.3" in project["project"]["dependencies"]
    assert project["tool"]["uv"]["build-backend"]["module-name"] == [
        "tipf",
        "tipf_capability_descriptor",
    ]


def test_tipf_descriptor_discovery_imports_no_app_or_heavy_module() -> None:
    script = textwrap.dedent(
        """
        import sys
        from types import SimpleNamespace

        from nw_capabilities.registry import ProviderRegistry, ProviderState

        class EntryPoint:
            name = "tipf"
            group = "numerixweave.capability_providers"
            value = "tipf_capability_descriptor:registration"
            dist = SimpleNamespace(name="nw-tipf", version="0.1.3")

        app = ProviderRegistry(entry_points=lambda: (EntryPoint(),)).inventory().apps[0]
        assert app.state is ProviderState.AVAILABLE, app
        forbidden = {"taichi", "tipf", "tifem", "tifft", "ticonstit", "tisolvers"}
        assert forbidden.isdisjoint(sys.modules), forbidden.intersection(sys.modules)
        assert not any(name.endswith("Sim_managers.config.schema") for name in sys.modules)
        """
    )
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        (str(TIPF_ROOT / "src"), str(REPO_ROOT / "libs/nw-capabilities/src"))
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout
