"""Per-test Taichi isolation for the cross-app anisotropic-plasticity parity suite.

This directory drives BOTH ``apps/tifem`` and ``apps/tifft`` in the same
pytest session. Each app's own ``tests/conftest.py`` picks a different Taichi
lifecycle convention (tifft resets per-test; tifem inits once per session)
and neither applies here since this directory sits outside both trees.  Reset
+ reinit before AND after every test so a data-oriented class compiled for
one app/lane never leaks into the next.

``cfg_optimization=False`` is required, not cosmetic: tifem's registered
finite-strain TL route (``FEOperatorFactory``, the ``log_strain_associative``
path any of these tests exercise) refuses to arm itself under Taichi's CFG
optimizer, because the fused finite-strain ``dP/dF`` comes back near-zero but
finite under that optimizer while still reporting ``converged == 1`` -- a
silently wrong tangent. See lesson L126; ``apps/tifem/tests/conftest.py``'s own
session-scoped ``ti.init`` does not set this, and neither does
``apps/tifft/tests/conftest.py``'s, so this directory (which shares neither)
must set it explicitly.
"""

from __future__ import annotations

import gc
import os

import pytest
import taichi as ti

os.environ.setdefault("TI_CFG_OPTIMIZATION", "0")


@pytest.fixture(autouse=True)
def _fresh_taichi():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, log_level=ti.WARN, cfg_optimization=False)
    # Verify the resolved Taichi config, not just the argument/env var passed
    # in: a typo, a Taichi version that renames the field, or a stray env var
    # override elsewhere in the process could silently leave optimization on
    # while this still LOOKS configured correctly.
    assert ti.lang.impl.current_cfg().cfg_optimization is False, (
        "cfg_optimization did not take effect on the live Taichi config -- "
        "the finite-strain tifem lane's fail-loud guard "
        "(enable_finite_strain_state_route, lesson L126) "
        "needs this OFF to arm at all, and any other lane silently gets the "
        "documented near-zero-but-finite wrong-tangent risk if it is not."
    )
    yield
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, log_level=ti.WARN, cfg_optimization=False)
