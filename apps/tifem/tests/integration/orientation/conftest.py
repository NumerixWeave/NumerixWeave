"""Fresh Taichi runtime for every test in this directory, in the accepted CFG lane.

Several modules here build element harnesses (``Hexahedron8R`` and other
``@ti.data_oriented`` classes) that allocate ``ti.field`` objects into the live
SNode tree. Fields left alive by one test collide with a second instantiation
in a later test, so a function-scoped autouse fixture runs ``ti.reset()`` +
``ti.init()`` before each test. Module-level ``ti.init`` calls are superseded by
this reset for every test execution.

The lane is ``TI_CFG_OPTIMIZATION=0``: the oriented finite-strain routes compile
fused Hencky + Yld kernels, and under Taichi's default CFG optimizer that compile
is unbounded (issue #889: ``test_eos_coupling_composition.py`` was OOM-killed on
CUDA after 1 h 30 and on x64 after 35 min) and the R4 tangent
it produces is wrong (see lesson L126). Taichi reads the
variable at ``ti.init``, so it is set before the init and kept for the whole
test: the per-module ``_fresh_taichi`` fixtures in this directory re-init inside
it and inherit the lane. Same pattern as ``integration/elements/
test_tl_finite_strain_behaviour_assembly.py``.
"""

import gc
import os

import pytest
import taichi as ti


def _live_cfg_optimization():
    """The live ``cfg_optimization`` flag, or ``None`` when it cannot be read."""
    try:
        from taichi.lang import impl

        return bool(impl.current_cfg().cfg_optimization)
    except Exception:  # pragma: no cover - defensive, Taichi internals
        return None


@pytest.fixture(autouse=True)
def _taichi_reset():
    """Reset Taichi before every test in this directory, CFG optimizer off.

    Ensures each test starts with a clean SNode tree so that
    ``@ti.data_oriented`` field allocations inside harness constructors do not
    collide across tests that were collected from different modules, and that
    every kernel of the test compiles in the accepted CFG lane.
    """
    prev = os.environ.get("TI_CFG_OPTIMIZATION")
    os.environ["TI_CFG_OPTIMIZATION"] = "0"
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, log_level=ti.WARN)
    assert _live_cfg_optimization() is False, (
        "TI_CFG_OPTIMIZATION=0 did not take effect on the live Taichi config"
    )
    yield
    if prev is None:
        os.environ.pop("TI_CFG_OPTIMIZATION", None)
    else:
        os.environ["TI_CFG_OPTIMIZATION"] = prev
    # no runtime teardown needed — the next test's setup resets again
