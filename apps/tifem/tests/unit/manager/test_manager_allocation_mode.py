"""Production layout selection refuses unmapped compact history fields when compact is explicit."""

from types import SimpleNamespace

import numpy as np
import pytest

from tifem.Mesh.DomainManager import DomainManager
from tifem.Sim_managers.allocation.field_allocator import (
    PHYS_PLASTIC,
    resolve_manager_allocation_mode,
)


def _domain_manager(plastic_count):
    physics = np.ones(4, dtype=np.int32)
    physics[:plastic_count] |= PHYS_PLASTIC
    manager = DomainManager(
        {0: np.arange(32, dtype=np.int32).reshape(4, 8)},
        np.zeros(4, dtype=np.int32),
        np.zeros(4, dtype=np.int32),
        physics,
        enable_morton_sort=False,
        min_domain_size=0,
    )
    manager.build_domains()
    return manager


@pytest.mark.parametrize("plastic_count", [0, 1, 4])
def test_explicit_global_preserves_original_order_for_any_support(plastic_count):
    config = SimpleNamespace(optimization=SimpleNamespace(field_allocation="global"))
    assert resolve_manager_allocation_mode(config, _domain_manager(plastic_count)) == "global"


@pytest.mark.parametrize("plastic_count", [0, 4])
def test_adaptive_full_or_empty_support_preserves_global_layout(plastic_count):
    config = SimpleNamespace(optimization=SimpleNamespace(field_allocation="adaptive"))
    assert resolve_manager_allocation_mode(config, _domain_manager(plastic_count)) == "global"


def test_adaptive_compact_selection_without_support_falls_back_to_global():
    config = SimpleNamespace(optimization=SimpleNamespace(field_allocation="adaptive"))
    assert resolve_manager_allocation_mode(config, _domain_manager(1)) == "global"


def test_explicit_compact_without_support_fails_before_allocation():
    config = SimpleNamespace(optimization=SimpleNamespace(field_allocation="compact"))
    with pytest.raises(NotImplementedError, match=r"resolves to 'compact'.*global state"):
        resolve_manager_allocation_mode(config, _domain_manager(4))
