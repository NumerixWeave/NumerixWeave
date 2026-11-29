"""conftest.py for the tifft anisotropic / orientation integration tests.

Problem: every aniso test module initialises Taichi at import time, and the
tifft orientation tests build ``@ti.data_oriented`` objects (``SimData``,
``MaterialDomainManager``) that allocate ``ti.field`` / ``ti.Matrix.field``
objects (``mat_id_ti``, ``R_palette``, per-voxel ``orient_id``, the
finite-strain ``F_t``/``be_t``/``ep_t`` history) into the live SNode tree.
Within a single pytest session all modules are collected before any test runs,
so when a later module's harness instantiates fresh fields after an earlier
module already allocated them, Taichi raises on re-allocation.

Fix: ``ti.reset()`` tears down the entire field arena and restores Taichi to its
initial state; the subsequent ``ti.init(...)`` brings it back up cleanly.
Running this as a *function*-scoped ``autouse`` fixture gives every test a fresh
Taichi context so no cross-test field pollution can occur.

Trade-off: per-test re-JIT. Acceptable for the integration-tier aniso suite.

Optimizer lane: the registered finite-strain route (``SimData`` with a Hencky
state brick) refuses Taichi's default CFG optimization, which silently corrupts
the fused dP/dF (see lesson L126), and the same default
flags blow the fused Hencky + Yld compile past the cluster memory cap (#889).
``_init_taichi`` below is tifem's module fixture: ``TI_CFG_OPTIMIZATION=0`` is
set BEFORE any ``ti.init`` in the module (the per-test resets here and in the
parent conftest omit the kwarg, so they inherit it) and restored afterwards.
"""

import gc
import os

import pytest
import taichi as ti


@pytest.fixture(scope="module", autouse=True)
def _init_taichi():
    """One f64 CPU runtime per module, in the accepted CFG lane.

    TI_CFG_OPTIMIZATION=0 is the accepted CFG lane for finite-strain R4 tangents
    (see lesson L126). Taichi reads it at ``ti.init``, so
    it is set BEFORE the init and restored afterwards.
    """
    prev = os.environ.get("TI_CFG_OPTIMIZATION")
    os.environ["TI_CFG_OPTIMIZATION"] = "0"
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, log_level=ti.WARN)
    yield
    if prev is None:
        os.environ.pop("TI_CFG_OPTIMIZATION", None)
    else:
        os.environ["TI_CFG_OPTIMIZATION"] = prev
    gc.collect()
    ti.reset()
    ti.init(default_fp=ti.f64, arch=ti.cpu)


@pytest.fixture(autouse=True)
def _taichi_reset():
    """Reset Taichi before every test in this directory.

    Ensures each test starts with a clean SNode tree so that the per-voxel
    ``R_palette`` / ``orient_id`` and finite-strain history field allocations
    inside ``SimData`` / ``MaterialDomainManager`` constructors do not collide
    across tests collected from different modules.
    """
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, log_level=ti.WARN)
    yield
    # no teardown needed — next test's setup will reset again
