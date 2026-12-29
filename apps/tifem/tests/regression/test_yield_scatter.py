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


def test_each_card_draws_its_own_stream_in_element_order():
    """Interleaved cards: the k-th element of a card takes draw k of that card's stream, and a
    card without scatter keeps the factor 1."""
    material = np.array([2, 0, 1, 0, 2, 2, 1, 0, 1, 2, 0], dtype=np.int32)
    cards = [
        _scatter_card(yield_scatter_halfwidth=0.2, yield_scatter_seed=71),
        _scatter_card(),
        _scatter_card(yield_scatter_halfwidth=0.1, yield_scatter_seed=103),
    ]
    expected = np.ones(len(material))
    for index, width, seed in ((0, 0.2, 71), (2, 0.1, 103)):
        draws = np.random.default_rng(seed).random(int((material == index).sum()))
        for draw, element in zip(draws, np.flatnonzero(material == index), strict=True):
            expected[element] = 1.0 + width * (2.0 * draw - 1.0)
    sim = SimpleNamespace()
    cf._populate_yield_scale_field(
        sim=sim,
        config=SimpleNamespace(materials=cards),
        ti_type=ti.f64,
        mat_id_src=material,
        nelm=len(material),
    )
    np.testing.assert_array_equal(sim.yield_scale_by_elem.to_numpy(), expected)


def _scatter_card(**scatter) -> SimpleNamespace:
    card = {
        "yield_scatter_std": 0.0,
        "yield_scatter_halfwidth": 0.0,
        "yield_scatter_seed": 20230105,
    }
    return SimpleNamespace(**{**card, **scatter})


def _scale(card, nelm: int, element_ids=None, count=None) -> np.ndarray:
    sim = SimpleNamespace()
    cf._populate_yield_scale_field(
        sim=sim,
        config=SimpleNamespace(materials=[card]),
        ti_type=ti.f64,
        mat_id_src=np.zeros(nelm, dtype=np.int32),
        nelm=nelm,
        global_element_ids=element_ids,
        global_elements=count,
    )
    return sim.yield_scale_by_elem.to_numpy().reshape(-1)


SCATTERS = pytest.mark.parametrize(
    "scatter", [{"yield_scatter_halfwidth": 0.2}, {"yield_scatter_std": 0.4}]
)


@SCATTERS
@pytest.mark.parametrize("chunk", [1, 7, 64, 1000])
def test_the_chunked_stream_is_the_one_shot_stream(monkeypatch, scatter, chunk):
    """The factors are those of one draw of the whole mesh, whatever the chunk length."""
    monkeypatch.setattr(cf, "_YIELD_DRAW_CHUNK", chunk)
    count = 257
    rng = np.random.default_rng(20230105)
    if "yield_scatter_halfwidth" in scatter:
        expected = 1.0 + 0.2 * (2.0 * rng.random(count) - 1.0)
    else:
        expected = np.clip(
            1.0 + 0.4 * rng.standard_normal(count), cf._YIELD_SCALE_LO, cf._YIELD_SCALE_HI
        )
    np.testing.assert_array_equal(_scale(_scatter_card(**scatter), count), expected)


@SCATTERS
def test_pieces_of_a_mesh_hold_the_serial_field(monkeypatch, scatter):
    """Interleaved pieces, one of them empty over whole chunks, take the serial bits."""
    monkeypatch.setattr(cf, "_YIELD_DRAW_CHUNK", 16)
    count = 101
    card = _scatter_card(**scatter)
    serial = _scale(card, count)
    ids = np.arange(count)
    tail = ids >= 70
    pieces = (ids[~tail & (ids % 3 != 0)], ids[~tail & (ids % 3 == 0)], ids[tail])
    np.testing.assert_array_equal(np.sort(np.concatenate(pieces)), ids)
    for piece in pieces:
        np.testing.assert_array_equal(_scale(card, len(piece), piece, count), serial[piece])


def test_scatter_on_a_piece_refuses_several_cards():
    cards = [_scatter_card(yield_scatter_std=0.1), _scatter_card(yield_scatter_std=0.1)]
    with pytest.raises(ValueError, match="exactly one material card"):
        cf._populate_yield_scale_field(
            sim=SimpleNamespace(),
            config=SimpleNamespace(materials=cards),
            ti_type=ti.f64,
            mat_id_src=np.zeros(2, dtype=np.int32),
            nelm=2,
            global_element_ids=np.array([0, 2]),
            global_elements=4,
        )
