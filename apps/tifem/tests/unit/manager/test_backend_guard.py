"""tifem refuses a Metal Taichi runtime with a clear error instead of an abort."""

from __future__ import annotations

import pytest

from tifem.Sim_managers.unified_manager import UnifiedSimManager
from tifem.utils import backend_guard
from tifem.utils.backend_guard import UnsupportedBackendError, ensure_supported_backend


@pytest.mark.parametrize("arch", ["x64", "arm64", "cuda", None])
def test_supported_archs_pass(arch):
    if arch is None:
        ensure_supported_backend()  # active test runtime (CPU or CUDA)
    else:
        ensure_supported_backend(arch)


def test_metal_is_rejected_with_scope():
    with pytest.raises(UnsupportedBackendError) as info:
        ensure_supported_backend("metal")
    message = str(info.value)
    assert "tifem is not supported" in message
    assert "tipf" in message and "f32" in message and "TI_BACKEND=cpu" in message


def test_unified_manager_fails_fast_on_metal(monkeypatch):
    monkeypatch.setattr(backend_guard, "active_arch_name", lambda: "metal")
    # The guard runs before the config is read, so no config is needed.
    with pytest.raises(UnsupportedBackendError, match="not supported on the Taichi 'metal'"):
        UnifiedSimManager(config=object())
