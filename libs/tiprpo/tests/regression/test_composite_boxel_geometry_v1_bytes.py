"""Version-1 composite-boxel geometry files keep their bytes.

Each SHA-256 is that of the NPZ of tiprpo 0.6.0 (before body labels) after rounding. The
interface normals and areas come from a PyTorch convolution whose round-off depends on the
processor, so the float arrays are rounded to 12 digits of their largest entry first.
``np.savez`` writes a fixed zip timestamp, so equal arrays give equal bytes.
"""

from __future__ import annotations

import dataclasses
import hashlib

import numpy as np
import pytest

from tiprpo.pre.microstructure.composite_boxel_mesh import (
    composite_boxel_geometry,
    write_composite_boxel_geometry,
)

pytest.importorskip("torch")

B = 8


def _axis_02():
    labels = np.zeros((3 * B, 2 * B, 2 * B), np.int64)
    labels[13:] = 2
    return labels, B, (2.0, 1.0, 0.5), {}


def _axis_03_flipped():
    labels = np.where(np.arange(2 * B)[:, None, None] >= 11, 3, 0) * np.ones((1, B, B), np.int64)
    return labels, B, 1.0, {"pairs": [(3, 0)]}


def _column_4():
    labels = np.ones((24, 4, 4), np.int64)
    labels[:11] = 0
    return labels, 4, 1.0e-3, {}


def _multi():
    labels = np.zeros((2 * B, B, B), np.int64)
    labels[:, :, 3:] = 1
    labels[:, :, 6:] = 2
    return labels, B, 1.0, {}


def _alternating_01():
    labels = np.zeros((6 * 4, 4, 4), np.int64)
    for k, lo in enumerate((0, 6, 11, 17)):
        labels[lo:] = k % 2
    return labels, 4, 1.0, {}


CASES = {
    "axis_02": (_axis_02, "0c446795f494ac29f4fee965d6408e916f96d85a744dcff48a17eb3fd3e491d1"),
    "axis_03_flipped": (
        _axis_03_flipped,
        "4fd5e86401fe0042c7ce0dfc394f4172378036f2ea331fa44928fe0bb538eaed",
    ),
    "column_4": (_column_4, "a933d17f931cfeffb3a46b864b7918a31284d1bda00d17b7ed8872142e8e360c"),
    "multi": (_multi, "962de3c571c82fe3c897a3710e883a53347fd6404298940b216c91c63a4a3749"),
    "alternating_01": (
        _alternating_01,
        "a857bff6b85a6ae7a8d1073021b0a5c457212d3a2902f0096086bd6cbc3581f0",
    ),
}


def _rounded(values):
    """``values`` to 12 digits of the largest entry, without negative zeros."""
    largest = np.abs(values).max(initial=0.0)
    if largest == 0.0:
        return np.zeros_like(values)
    scale = 10.0 ** np.ceil(np.log10(largest))
    return np.round(values / scale, 12) * scale + 0.0


@pytest.mark.parametrize("name", sorted(CASES))
def test_version_one_file_bytes_are_unchanged(name, tmp_path):
    build, expected = CASES[name]
    labels, block, h, kwargs = build()
    geom = composite_boxel_geometry(labels, block, h, **kwargs)
    floats = {
        field.name: _rounded(getattr(geom, field.name))
        for field in dataclasses.fields(geom)
        if getattr(getattr(geom, field.name), "dtype", np.dtype(int)).kind == "f"
    }
    geom = dataclasses.replace(geom, **floats)
    path = write_composite_boxel_geometry(tmp_path / f"{name}.npz", geom)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
