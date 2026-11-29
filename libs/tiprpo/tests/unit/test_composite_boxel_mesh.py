"""Composite-boxel geometry from a fine label image: classification, normals, area density, NPZ.

Analytic references: an axis-aligned plane cuts an element with ``a_gamma = 1/h_n``
and a unit axis normal; a 45-degree plane parallel to z cuts a box ``(h, h, hz)``
with chord ``sqrt(2) h sqrt(2 (1 - c))`` for ``c >= 1/2``, so
``a_gamma = sqrt(2) sqrt(2 (1 - c)) / h``.
"""

from __future__ import annotations

import numpy as np
import pytest

from tiprpo.pre.microstructure.composite_boxel_bundle import (
    KIND_MULTIPHASE,
    KIND_PAIR,
    KIND_PURE,
    MULTIPHASE_RUNTIME,
    PAIR_CODE,
    PAIR_CODE_NONE,
    PAIR_RUNTIME,
)
from tiprpo.pre.microstructure.composite_boxel_mesh import (
    composite_boxel_geometry,
    composite_boxel_hex8_mesh,
    load_composite_boxel_geometry,
    write_composite_boxel_geometry,
)

torch = pytest.importorskip("torch")

B = 8


def _centres(shape_fine, h_fine):
    axes = [(np.arange(n) + 0.5) * hf for n, hf in zip(shape_fine, h_fine)]
    return np.meshgrid(*axes, indexing="ij")


def _angle_deg(a, b):
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.degrees(np.arccos(np.clip(np.sum(a * b, axis=-1), -1.0, 1.0)))


def test_axis_plane_is_exact_on_an_anisotropic_element():
    h = (2.0, 1.0, 0.5)
    nx, ny, nz = 3, 2, 2
    labels = np.zeros((nx * B, ny * B, nz * B), dtype=np.int64)
    labels[13:, :, :] = 2  # phase 0 for fine x < 13: column ix = 1 is cut at 5/8
    geom = composite_boxel_geometry(labels, B, h)
    kind = geom.grid("kind")
    assert np.all(kind[1] == KIND_PAIR)
    assert np.all(kind[0] == KIND_PURE) and np.all(kind[2] == KIND_PURE)
    np.testing.assert_array_equal(geom.grid("mat_id")[0], 0)
    np.testing.assert_array_equal(geom.grid("mat_id")[2], 2)
    np.testing.assert_array_equal(geom.grid("mat_id")[1], PAIR_RUNTIME[(0, 2)])
    np.testing.assert_array_equal(geom.grid("pair_code")[1], PAIR_CODE[(0, 2)])
    np.testing.assert_array_equal(geom.grid("pair_code")[0], PAIR_CODE_NONE)
    np.testing.assert_array_equal(geom.grid("c_plus")[1], 5.0 / 8.0)
    # Plus = phase 0 at small x, so the normal points +x; a_gamma = 1 / h_x exactly.
    np.testing.assert_allclose(
        geom.grid("normal")[1], np.broadcast_to([1.0, 0.0, 0.0], (ny, nz, 3)), atol=1e-12
    )
    np.testing.assert_allclose(geom.grid("a_gamma")[1], 1.0 / h[0], rtol=1e-12)
    assert np.all(geom.a_gamma[geom.kind != KIND_PAIR] == 0.0)
    assert geom.pair_plus_phase[PAIR_CODE[(0, 2)]] == 0
    assert geom.pair_minus_phase[PAIR_CODE[(0, 2)]] == 2


def test_pair_orientation_override_flips_the_normal_and_the_fraction():
    labels = np.zeros((2 * B, B, B), dtype=np.int64)
    labels[11:] = 3
    default = composite_boxel_geometry(labels, B, 1.0)
    flipped = composite_boxel_geometry(labels, B, 1.0, pairs=[(3, 0)])
    sel = default.kind == KIND_PAIR
    np.testing.assert_allclose(flipped.c_plus[sel], 1.0 - default.c_plus[sel], rtol=0, atol=0)
    np.testing.assert_allclose(flipped.normal[sel], -default.normal[sel], atol=1e-12)
    np.testing.assert_allclose(flipped.a_gamma[sel], default.a_gamma[sel], rtol=1e-12)
    assert flipped.pair_plus_phase[PAIR_CODE[(0, 3)]] == 3


def test_three_phase_block_is_multiphase():
    labels = np.zeros((B, B, B), dtype=np.int64)
    labels[3:, :, :] = 1
    labels[6:, :4, :] = 2
    geom = composite_boxel_geometry(labels, B, 1.0)
    assert geom.kind[0] == KIND_MULTIPHASE
    assert geom.mat_id[0] == MULTIPHASE_RUNTIME
    assert geom.pair_code[0] == PAIR_CODE_NONE
    np.testing.assert_allclose(geom.phase_fractions[0].sum(), 1.0, rtol=0, atol=1e-15)


def test_oblique_plane_area_density_matches_the_analytic_chord():
    h = 1.5
    nx, ny, nz = 4, 4, 1
    X, Y, _Z = _centres((nx * B, ny * B, nz * B), (h / B,) * 3)
    # 45-degree plane x + y = 3h through the centres of blocks (0, 2), (1, 1), (2, 0).
    labels = np.where(X + Y - 3.0 * h < 1e-12, 0, 1).astype(np.int64)
    geom = composite_boxel_geometry(labels, B, h)
    n_true = np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0)
    grid_c = geom.grid("c_plus")
    grid_a = geom.grid("a_gamma")
    grid_n = geom.grid("normal")
    errors = []
    for ix, iy in ((0, 2), (1, 1), (2, 0)):
        c = grid_c[ix, iy, 0]
        assert c >= 0.5
        expect = np.sqrt(2.0) * np.sqrt(2.0 * (1.0 - c)) / h
        errors.append(abs(grid_a[ix, iy, 0] - expect) / expect)
        assert _angle_deg(grid_n[ix, iy, 0], n_true) < 1.0
    # Measured: 1.3e-16 (the staircase LS normal is exactly 45 degrees here).
    assert max(errors) < 1.0e-6


def _oblique_specimen():
    nx, ny, nz = 3, 4, 1
    X, Y, _Z = _centres((nx * B, ny * B, nz * B), (1.0 / B,) * 3)
    # Crosses both x faces (y = 3.17 at x = 0, y = 0.03 at x = 3).
    n_true = np.array([1.0, 0.7, 0.0]) / np.linalg.norm([1.0, 0.7, 0.0])
    labels = np.where(X * n_true[0] + Y * n_true[1] < 2.6, 1, 0).astype(np.int64)
    return labels, -n_true  # plus = phase 0 lies above the plane


def test_free_face_normals_are_not_wrapped():
    labels, n_out_of_plus = _oblique_specimen()
    free = composite_boxel_geometry(labels, B, 1.0, periodic_normals=False)
    wrapped = composite_boxel_geometry(labels, B, 1.0, periodic_normals=True)
    nx = free.shape_xyz[0]
    ix = free.grid("elem_id") % nx
    kind = free.grid("kind")
    c = free.grid("c_plus")
    face = (kind == KIND_PAIR) & ((ix == 0) | (ix == nx - 1)) & (c > 0.1) & (c < 0.9)
    assert np.count_nonzero(face) == 3
    err_free = _angle_deg(free.grid("normal")[face], n_out_of_plus)
    err_wrap = _angle_deg(wrapped.grid("normal")[face], n_out_of_plus)
    # Measured on this image: free 0.8 / 2.0 / 2.9 deg, periodic 20.4 / 50.1 / 60.3 deg.
    assert err_free.max() < 4.0
    assert err_wrap.min() > 15.0
    # Interior elements are unaffected by the choice.
    inner = (kind == KIND_PAIR) & (ix > 0) & (ix < nx - 1)
    np.testing.assert_allclose(
        free.grid("normal")[inner], wrapped.grid("normal")[inner], rtol=0, atol=1e-12
    )


def test_interface_strength_free_faces_vs_periodic_wrap():
    from tiprpo.pre.microstructure.combo_normal_torch import interface_strength_torch

    img = torch.zeros((4, 4, 8), dtype=torch.bool)
    img[:, :, :3] = True  # z-y-x: phase change along x at x = 3 and (wrapped) at x = 0
    free = interface_strength_torch(img, (1.0, 1.0, 2.0), periodic=False)
    wrap = interface_strength_torch(img, (1.0, 1.0, 2.0), periodic=True)
    np.testing.assert_allclose(free[:, :, 1:-1].numpy(), wrap[:, :, 1:-1].numpy(), atol=1e-12)
    assert float(free[:, :, 0].max()) == 0.0 and float(free[:, :, -1].max()) == 0.0
    assert float(wrap[:, :, 0].min()) > 0.1 and float(wrap[:, :, -1].min()) > 0.1


def test_mesh_and_geometry_agree_and_npz_round_trips(tmp_path):
    labels, _n = _oblique_specimen()
    mesh, geom = composite_boxel_hex8_mesh(labels, B, (1.0, 1.0, 1.0))
    np.testing.assert_array_equal(mesh.mat_id, geom.mat_id)
    assert mesh.n_elem == geom.n_elem
    centroids = mesh.points[mesh.cells].mean(axis=1)
    nx, ny, _nz = geom.shape_xyz
    e = geom.pair_elements(PAIR_CODE[(0, 1)])
    np.testing.assert_allclose(centroids[e, 0], e % nx + 0.5, atol=1e-12)
    np.testing.assert_allclose(centroids[e, 1], (e // nx) % ny + 0.5, atol=1e-12)

    path = write_composite_boxel_geometry(tmp_path / "geom.npz", geom)
    back = load_composite_boxel_geometry(path)
    for name in ("elem_id", "mat_id", "kind", "pair_code", "c_plus", "normal", "a_gamma"):
        np.testing.assert_array_equal(getattr(back, name), getattr(geom, name))
    assert back.shape_xyz == geom.shape_xyz
    assert back.element_size_xyz == geom.element_size_xyz
    assert back.periodic_normals is False


def test_loader_rejects_a_corrupted_pair_row(tmp_path):
    labels, _n = _oblique_specimen()
    geom = composite_boxel_geometry(labels, B, 1.0)
    path = write_composite_boxel_geometry(tmp_path / "geom.npz", geom)
    with np.load(path) as data:
        arrays = {k: np.array(data[k]) for k in data.files}
    e = int(geom.pair_elements(PAIR_CODE[(0, 1)])[0])
    arrays["a_gamma"][e] = 0.0
    np.savez(tmp_path / "bad.npz", **arrays)
    with pytest.raises(ValueError, match="a_gamma"):
        load_composite_boxel_geometry(tmp_path / "bad.npz")


def test_rejects_labels_outside_four_phases():
    with pytest.raises(ValueError, match=r"0\.\.3"):
        composite_boxel_geometry(np.full((B, B, B), 4, dtype=np.int64), B, 1.0)
    with pytest.raises(ValueError, match="divisible"):
        composite_boxel_geometry(np.zeros((B + 1, B, B), dtype=np.int64), B, 1.0)
