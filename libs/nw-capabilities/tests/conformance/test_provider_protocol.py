"""The public provider Protocol is runtime-checkable and data-only."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

from nw_capabilities.provider import ProviderRegistration, SimulationCapabilityProvider


def test_mock_provider_implements_the_runtime_protocol() -> None:
    from nw_mock_provider import registration

    registered = registration()
    assert isinstance(registered, ProviderRegistration)
    assert registered.app_id == "mockapp"
    assert registered.descriptor.provider_id == "mockapp-provider"

    provider = registered.load()
    assert isinstance(provider, SimulationCapabilityProvider)
    assert provider.manifest().app_id == registered.app_id


def test_loading_a_registration_is_explicitly_separate_from_reading_its_descriptor() -> None:
    package_root = Path(__file__).resolve().parents[2]
    mock_src = package_root / "examples" / "mock_provider" / "src"
    script = textwrap.dedent(
        """
        import sys
        from nw_mock_provider import registration

        assert "nw_mock_provider.implementation" not in sys.modules
        registered = registration()
        assert "nw_mock_provider.implementation" not in sys.modules

        registered.load()
        assert "nw_mock_provider.implementation" in sys.modules
        """
    )
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        path for path in (str(mock_src), environment.get("PYTHONPATH", "")) if path
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout
