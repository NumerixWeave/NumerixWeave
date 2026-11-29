"""Shared host fixtures for linear composite-boxel tests (no Taichi)."""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(20260817)
