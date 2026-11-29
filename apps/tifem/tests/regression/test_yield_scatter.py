"""Per-element yield-scatter factory hook ``component_factory._populate_yield_scale_field``.

``std == 0`` allocates no field (the integrator's ``hasattr`` guard then uses
1.0); a seed reproduces its field exactly; factors stay positive inside the
clip window and centre on 1.
"""

from __future__ import annotations

import gc
import os
from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti

from tifem.Sim_managers.factories import component_factory as cf

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}


@pytest.fixture(scope="module", autouse=True)
def _ti_env():
    gc.collect()
    ti.reset()
    ti.init(default_fp=ti.f64, arch=ti.cpu, **_TI_CACHE)
    yield
    gc.collect()
    ti.reset()
    ti.init(default_fp=ti.f64, arch=ti.cpu)


def _make_config(std: float, seed: int | None):
    """One material with the given scatter params (only the attrs the hook reads)."""
    mat = SimpleNamespace(yield_scatter_std=std, yield_scatter_seed=seed)
    return SimpleNamespace(materials=[mat])


def _populate(std: float, seed: int | None, nelm: int = 64) -> np.ndarray | None:
    """Run the factory hook and return the resulting numpy field (or None)."""
    sim = SimpleNamespace()
    cf._populate_yield_scale_field(
        sim=sim,
        config=_make_config(std, seed),
        ti_type=ti.f64,
        mat_id_src=np.zeros(nelm, dtype=np.int32),  # all elements → material 0
        nelm=nelm,
    )
    field = getattr(sim, "yield_scale_by_elem", None)
    if field is None:
        return None
    return field.to_numpy().reshape(-1)


def test_zero_std_allocates_no_field():
    assert _populate(std=0.0, seed=123) is None


def test_seed_reproduces_and_distinguishes_the_field():
    a = _populate(std=0.1, seed=20240611)
    b = _populate(std=0.1, seed=20240611)
    c = _populate(std=0.1, seed=2)
    assert a is not None and b is not None and c is not None
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c)


def test_factors_clipped_and_positive():
    ys = _populate(std=0.5, seed=7, nelm=4096)  # large std stresses the clip
    assert ys is not None
    assert np.all(np.isfinite(ys))
    assert float(ys.min()) > 0.0, "A_e = factor * A must stay positive"
    assert float(ys.min()) >= cf._YIELD_SCALE_LO - 1e-12
    assert float(ys.max()) <= cf._YIELD_SCALE_HI + 1e-12


def test_field_is_scattered_and_centered():
    ys = _populate(std=0.08, seed=20240611, nelm=4096)
    assert ys is not None
    assert float(ys.std()) > 0.0
    # 8% std with light clipping keeps the mean close to 1.
    assert float(ys.mean()) == pytest.approx(1.0, abs=0.02)


def test_seeded_material_scatter_survives_card_reorder():
    cards = [
        SimpleNamespace(id=7, yield_scatter_std=0.1, yield_scatter_seed=71),
        SimpleNamespace(id=101, yield_scatter_std=0.2, yield_scatter_seed=103),
    ]
    original = np.array([0, 1, 0, 1, 0, 1], dtype=np.int32)
    values = []
    for materials, indices in ((cards, original), (cards[::-1], 1 - original)):
        sim = SimpleNamespace()
        cf._populate_yield_scale_field(
            sim=sim,
            config=SimpleNamespace(materials=materials),
            ti_type=ti.f64,
            mat_id_src=indices,
            nelm=len(indices),
        )
        values.append(sim.yield_scale_by_elem.to_numpy())
    np.testing.assert_array_equal(*values)
    assert not np.array_equal(values[0][::2], values[0][1::2])
