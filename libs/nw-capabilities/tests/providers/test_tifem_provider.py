"""F2-1 integration checks for the separately owned TiFEM provider."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import tomllib

from nw_capabilities.contracts import PROVIDER_ENTRY_POINT_GROUP

REPO_ROOT = Path(__file__).resolve().parents[4]
TIFEM_ROOT = REPO_ROOT / "apps" / "tifem"


def test_tifem_distribution_registers_the_light_descriptor() -> None:
    project = tomllib.loads((TIFEM_ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    assert project["project"]["entry-points"] == {
        PROVIDER_ENTRY_POINT_GROUP: {
            "tifem": "tifem_capability_descriptor:registration",
        }
    }
    # The distribution is `nw-` + the import name; the import stays `tifem`.
    assert project["project"]["name"] == "nw-tifem"
    assert "nw-capabilities>=0.2.0,<0.3" in project["project"]["dependencies"]
    assert project["tool"]["uv"]["build-backend"]["module-name"] == [
        "tifem",
        "tifem_capability_descriptor",
    ]


def test_tifem_descriptor_discovery_does_not_import_tifem_or_heavy_modules() -> None:
    script = textwrap.dedent(
        """
        import sys
        from types import SimpleNamespace

        from nw_capabilities.registry import ProviderRegistry, ProviderState

        class EntryPoint:
            name = "tifem"
            group = "numerixweave.capability_providers"
            value = "tifem_capability_descriptor:registration"
            dist = SimpleNamespace(name="nw-tifem", version="0.8.0")

        app = ProviderRegistry(entry_points=lambda: (EntryPoint(),)).inventory().apps[0]
        assert app.state is ProviderState.AVAILABLE, app
        forbidden = {"taichi", "tifem", "ticonstit", "tisolvers"}
        assert forbidden.isdisjoint(sys.modules), forbidden.intersection(sys.modules)
        assert not any(name.endswith("Sim_managers.config.schema") for name in sys.modules)
        """
    )
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        (str(TIFEM_ROOT / "src"), str(REPO_ROOT / "libs" / "nw-capabilities" / "src"))
    )

    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )

    assert completed.returncode == 0, completed.stderr or completed.stdout
