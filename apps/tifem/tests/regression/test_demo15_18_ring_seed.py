"""The shipped fem/15 and fem/18 configs seed two full, resolved ring cracks.

Builds the manager from each demo's ``config.yaml`` (no load step runs) and checks the
seeded nodal ``Phi``: on each ring plane the peak reaches 0.95 d0 at the ring radius, and
every 45-degree sector of each ring carries damage, so the seed is a full ring and not an
arc. Before the redesign the rings were short arcs on a 12^3 mesh (ell0/h = 0.24) and the
nodal peak was 6e-5.
"""

from __future__ import annotations

import gc
import os
from pathlib import Path

import numpy as np
import pytest
import yaml

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

_REPO_ROOT = Path(__file__).resolve().parents[4]
_DEMOS = _REPO_ROOT / "examples" / "fem" / "demos"
_CENTER_M = 12.5e-3
_RADIUS_M = 5.0e-3
_N_SECTORS = 8
# The ring planes are node planes, so every sector has a node within h/sqrt(2) of
# the ring line: its Gaussian sample is >= exp(-(h / (sqrt(2) ell))^2) = 0.74 at
# ell/h = 1.28. 0.5 leaves margin and still fails an arc, whose far sectors are ~0.
_SECTOR_FLOOR = 0.5


@pytest.fixture(
    scope="module",
    params=["15_qs_two_ring_cracks_shear_tension", "18_qs_two_ring_cracks_shear_tension"],
)
def seeded(request, tmp_path_factory, demo_meshes):
    demo_meshes("fem15_cube_n32")  # demos 15 and 18 share demo 15's meshes directory
    import taichi as ti
    from scipy.spatial import cKDTree

    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    demo = _DEMOS / request.param
    raw = yaml.safe_load((demo / "config.yaml").read_text(encoding="utf-8"))
    raw["mesh"]["file"] = str(demo / raw["mesh"]["file"])
    raw["output"]["directory"] = str(tmp_path_factory.mktemp("out"))
    gc.collect()  # see lesson L507
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.ERROR)
    manager = UnifiedSimManager(config=SimConfig(**raw))
    seeds = raw["physics"]["damage"]["initial_damage"]
    xyz = manager.position.to_numpy().astype(np.float64)
    out = {
        "phi": manager.Phi.to_numpy().astype(np.float64),
        "xyz": xyz,
        "history_max": float(np.max(manager.History.to_numpy())),
        "seeds": seeds,
        "h": float(np.median(cKDTree(xyz).query(xyz, k=2)[0][:, 1])),
    }
    del manager
    gc.collect()
    ti.reset()
    return out


def _ring_frame(xyz: np.ndarray, normal: list[float]):
    """In-plane radius, polar angle and out-of-plane offset about the ring centre."""
    axis = int(np.argmax(np.abs(normal)))
    rel = xyz - _CENTER_M
    in_plane = [a for a in range(3) if a != axis]
    u, v = rel[:, in_plane[0]], rel[:, in_plane[1]]
    return np.hypot(u, v), np.arctan2(v, u), rel[:, axis]


def test_seeds_match_the_redesign(seeded):
    for seed in seeded["seeds"]:
        assert seed["pattern"] == "curved_band"
        assert seed["family"] == "at1"
        assert seed["use_anisotropic_metric"] is False
        assert seed["ell0"] / seeded["h"] >= 1.0


def test_each_ring_peaks_at_its_radius(seeded):
    phi, xyz, h = seeded["phi"], seeded["xyz"], seeded["h"]
    for seed in seeded["seeds"]:
        d0 = seed["d0"]
        radius, _, offset = _ring_frame(xyz, seed["normal"])
        on_plane = np.abs(offset) < 0.5 * h
        assert phi[on_plane].max() >= 0.95 * d0
        peak = np.flatnonzero(on_plane)[np.argmax(phi[on_plane])]
        assert abs(radius[peak] - _RADIUS_M) <= h
    # Nothing outside the two ring tubes is damaged.
    near_any = np.zeros(phi.shape, dtype=bool)
    for seed in seeded["seeds"]:
        radius, _, offset = _ring_frame(xyz, seed["normal"])
        near_any |= np.hypot(radius - _RADIUS_M, offset) <= 4.0 * seed["ell0"]
    assert phi[~near_any].max() < 1.0e-5
    assert seeded["history_max"] > 0.0


def test_each_ring_is_full(seeded):
    phi, xyz, h = seeded["phi"], seeded["xyz"], seeded["h"]
    for seed in seeded["seeds"]:
        radius, angle, offset = _ring_frame(xyz, seed["normal"])
        tube = (np.abs(offset) < 0.5 * h) & (np.abs(radius - _RADIUS_M) <= h)
        sector = ((angle[tube] + np.pi) // (2.0 * np.pi / _N_SECTORS)).astype(int) % _N_SECTORS
        per_sector = np.zeros(_N_SECTORS)
        np.maximum.at(per_sector, sector, phi[tube])
        assert per_sector.min() >= _SECTOR_FLOOR * seed["d0"], per_sector
