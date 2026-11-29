"""Fixtures for the reusable provider conformance tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

MOCK_PROVIDER_SRC = Path(__file__).resolve().parents[2] / "examples" / "mock_provider" / "src"


@pytest.fixture(scope="session", autouse=True)
def _mock_provider_on_path() -> None:
    sys.path.insert(0, str(MOCK_PROVIDER_SRC))
    yield
    sys.path.remove(str(MOCK_PROVIDER_SRC))
