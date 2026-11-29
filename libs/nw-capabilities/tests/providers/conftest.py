"""Provider-test access to the separately installable reference provider."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

MOCK_PROVIDER_SRC = Path(__file__).resolve().parents[2] / "examples" / "mock_provider" / "src"
PROVIDER_TESTS = Path(__file__).resolve().parent


@pytest.fixture(scope="session", autouse=True)
def _mock_provider_source_on_path() -> None:
    sys.path.insert(0, str(PROVIDER_TESTS))
    sys.path.insert(0, str(MOCK_PROVIDER_SRC))
    yield
    sys.path.remove(str(MOCK_PROVIDER_SRC))
    sys.path.remove(str(PROVIDER_TESTS))
