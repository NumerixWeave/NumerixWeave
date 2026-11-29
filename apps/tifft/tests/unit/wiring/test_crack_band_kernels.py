"""The crack-band coarse space's kernels, on fields with a known answer.

The builder's outer behaviour needs a bridge (see
``integration/wiring/test_crack_band_coarse_space.py``); the three kernels
underneath it do not, and they are where an indexing or periodicity mistake
would hide: a band indicator off by one, a label sweep that does not wrap, a
tile probe that writes the wrong Mandel pair.
"""

import numpy as np
import pytest
import taichi as ti

from tifft.Sim_managers.wiring.crack_band_coarse_space import (
    LABEL_SWEEP_SLACK,
    _band_indicator,
    _propagate_labels,
    _seed_labels,
)

DIMS = (6, 4, 4)


def _scalar(dims=DIMS, dtype=ti.f64):
    return ti.field(dtype, shape=dims)


def _label_to_fixed_point(band, label):
    """Run the sweep to its fixed point, the way the builder does."""
    changed = ti.field(ti.i32, shape=())
    nx, ny, nz = DIMS
    _seed_labels(band, label, ny, nz)
    for sweep in range(LABEL_SWEEP_SLACK * max(DIMS)):
        changed[None] = 0
        _propagate_labels(band, label, changed, nx, ny, nz)
        if int(changed[None]) == 0:
            return sweep + 1
    return None


def test_the_band_indicator_is_a_strict_threshold_and_reports_its_volume():
    scalar, band = _scalar(), _scalar()
    values = np.arange(np.prod(DIMS), dtype=np.float64).reshape(DIMS)
    scalar.from_numpy(values)
    count = ti.field(ti.f64, shape=())
    _band_indicator(scalar, band, 10.0, count)
    got = band.to_numpy()
    assert np.array_equal(got, (values < 10.0).astype(np.float64))
    assert float(count[None]) == float((values < 10.0).sum())
    # strict: a voxel exactly at the cut is NOT in the band
    _band_indicator(scalar, band, 0.0, count)
    assert float(count[None]) == 0.0


def test_one_slab_is_one_component_and_the_labels_agree():
    band, label = _scalar(), ti.field(ti.i32, shape=DIMS)
    mask = np.zeros(DIMS)
    mask[2:4] = 1.0
    band.from_numpy(mask)
    sweeps = _label_to_fixed_point(band, label)
    assert sweeps is not None
    got = label.to_numpy()
    assert np.array_equal(got >= 0, mask > 0.5)
    assert np.unique(got[got >= 0]).size == 1


def test_two_disjoint_slabs_are_two_components():
    band, label = _scalar(), ti.field(ti.i32, shape=DIMS)
    mask = np.zeros(DIMS)
    mask[1] = 1.0
    mask[4] = 1.0
    band.from_numpy(mask)
    assert _label_to_fixed_point(band, label) is not None
    got = label.to_numpy()
    assert np.unique(got[got >= 0]).size == 2
    assert np.unique(got[1]).size == 1
    assert np.unique(got[4]).size == 1
    assert got[1, 0, 0] != got[4, 0, 0]


def test_the_sweep_wraps_periodically():
    """A band split across the ``x`` seam is ONE component, not two.

    The cell is periodic and the crack does not know where the array starts;
    a sweep without the wrap would report two components and build two sets of
    coarse columns for one crack.
    """
    band, label = _scalar(), ti.field(ti.i32, shape=DIMS)
    mask = np.zeros(DIMS)
    mask[0] = 1.0
    mask[DIMS[0] - 1] = 1.0
    band.from_numpy(mask)
    assert _label_to_fixed_point(band, label) is not None
    got = label.to_numpy()
    assert np.unique(got[got >= 0]).size == 1


def test_an_empty_band_labels_nothing_and_settles_at_once():
    band, label = _scalar(), ti.field(ti.i32, shape=DIMS)
    band.from_numpy(np.zeros(DIMS))
    assert _label_to_fixed_point(band, label) == 1
    assert (label.to_numpy() < 0).all()


def test_the_tile_probe_writes_one_mandel_tensor_on_one_tile(make_two_material_bridge):
    """The probe is :class:`StrainBlockAssembly`'s, restricted to a tile.

    The shear pair carries ``1/sqrt2`` on both entries, which is what makes the
    six columns of a tile an orthonormal basis of its strain space before the
    compatibility projection -- and a probe that wrote ``1`` on one entry would
    change the coarse space's scaling without changing anything visible.
    """
    from tifft.Sim_managers.wiring.crack_band_coarse_space import CrackBandCoarseSpace

    bridge = make_two_material_bridge(dims=(4, 4, 4))
    builder = CrackBandCoarseSpace(bridge.sim_data, threshold=0.5, aggregate=2)
    tags = np.zeros((4, 4, 4), dtype=np.int32)
    tags[:2] = 1
    builder.tag.from_numpy(tags)
    builder._tile_probe(1, 0, 0, 1.0)
    got = builder.probe.to_numpy()
    assert np.allclose(got[tags == 0], 0.0)
    inside = got[tags == 1]
    assert np.allclose(inside[:, 0, 0], 1.0)
    assert np.allclose(inside[:, 1, 1], 0.0)
    builder._tile_probe(1, 0, 1, 1.0 / np.sqrt(2.0))
    inside = builder.probe.to_numpy()[tags == 1]
    assert np.allclose(inside[:, 0, 1], 1.0 / np.sqrt(2.0))
    assert np.allclose(inside[:, 1, 0], 1.0 / np.sqrt(2.0))
    assert np.allclose(inside[:, 0, 0], 0.0)


def test_it_refuses_a_threshold_or_an_aggregate_outside_its_range(
    make_two_material_bridge,
):
    from tifft.Sim_managers.wiring.crack_band_coarse_space import CrackBandCoarseSpace

    bridge = make_two_material_bridge(dims=(4, 4, 4))
    for bad in (0.0, -1.0, 1.0, 2.0):
        with pytest.raises(ValueError, match="threshold"):
            CrackBandCoarseSpace(bridge.sim_data, threshold=bad, aggregate=2)
    for bad in (0, -1):
        with pytest.raises(ValueError, match="aggregate"):
            CrackBandCoarseSpace(bridge.sim_data, threshold=0.5, aggregate=bad)
