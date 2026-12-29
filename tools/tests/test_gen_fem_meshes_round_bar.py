"""Geometry of the quarter notched round bar built by tools/gen_fem_meshes.py.

The bar has radius 5 and length 20 with a semicircular groove of radius 2.5 centred
at z = 10: the outer radius is ``5 - sqrt(2.5^2 - (z - 10)^2)`` for ``|z - 10| < 2.5``
and 5 elsewhere. Each mesh level below is checked against that profile from its nodes,
for element types and orientation, and for the four node sets the demos load.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

TOOLS_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TOOLS_DIR))

import gen_all_meshes as gam

R, L, Z_N, R_N = 5.0, 20.0, 10.0, 2.5
DEMO_ENTRY = "fem04_round_bar_quarter"

# Levels built straight from the generator: (h_mm, keyword arguments). The demo level
# comes from examples/meshes.json; "fine" halves its axial and cross-section sizes.
LEVELS: dict[str, tuple[float, dict]] = {
    "h1.0": (1.0, {}),
    "h0.5": (0.5, {}),
    "fine": (
        0.34,
        {
            "n_layers": 128,
            "gmsh_options": {
                "Mesh.MeshSizeMax": 0.1,
                "Mesh.Smoothing": 0,
                "Mesh.RecombineOptimizeTopology": 0,
            },
        },
    ),
}


def _need_gmsh() -> None:
    """Skip without gmsh, or fail when NW_REQUIRE_GMSH=1 demands it."""
    if gam.gmsh_available():
        return
    if gam.gmsh_required():
        pytest.fail(f"{gam.REQUIRE_GMSH_ENV}=1 but gmsh cannot be imported", pytrace=False)
    pytest.skip(f"gmsh missing; set {gam.REQUIRE_GMSH_ENV}=1 to make this a failure")


def _generator():
    import gen_fem_meshes

    return gen_fem_meshes


def profile(z: np.ndarray) -> np.ndarray:
    """Outer radius of the grooved bar at axial position ``z``."""
    dz = np.asarray(z, dtype=float) - Z_N
    inside = np.abs(dz) < R_N
    out = np.full(dz.shape, R)
    out[inside] = R - np.sqrt(R_N**2 - dz[inside] ** 2)
    return out


def _demo_entry():
    (entry,) = [e for e in gam.load_manifest() if e.name == DEMO_ENTRY]
    return entry


@pytest.fixture(scope="module")
def meshes(tmp_path_factory) -> dict[str, Path]:
    _need_gmsh()
    root = tmp_path_factory.mktemp("round_bar")
    gfm = _generator()
    built: dict[str, Path] = {}
    gen = _demo_entry().generator
    demo_kwargs = dict(gen.get("counts", {}))
    if "gmsh_options" in gen:
        demo_kwargs["gmsh_options"] = dict(gen["gmsh_options"])
    levels = {"demo": (float(gen["element_size_mm"]), demo_kwargs), **LEVELS}
    try:
        for name, (h_mm, kwargs) in levels.items():
            out = root / f"{name}.inp"
            gfm.gen_round_bar_quarter(h_mm, out, **kwargs)
            built[name] = out
    finally:
        gam._finalize_gmsh()
    return built


LEVEL_NAMES = ["demo", *LEVELS]


def test_demo_level_reproduces_the_manifest_digest(meshes):
    """On a reference processor the demo level built here is the file examples/meshes.json pins."""
    entry = _demo_entry()
    if not entry.digest_must_match:
        pytest.skip("this mesh depends on the processor; its digest holds on arm64 only")
    assert gam.sha256_of(meshes["demo"]) == entry.sha256


def _read(path: Path):
    import meshio

    return meshio.read(path)


def _layers(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Axial node layers, the outer radius on each and the largest layer spacing."""
    z = points[:, 2]
    r = np.hypot(points[:, 0], points[:, 1])
    zs = np.unique(np.round(z, 9))
    r_out = np.array([r[np.abs(z - zz) < 1e-9].max() for zz in zs])
    return zs, r_out, float(np.diff(zs).max())


@pytest.mark.parametrize("level", LEVEL_NAMES)
def test_outer_radius_follows_the_semicircular_groove(meshes, level):
    zs, r_out, h_z = _layers(_read(meshes[level]).points)
    tol = 1e-6 * h_z
    for z_req in (0.0, Z_N - R_N, Z_N, Z_N + R_N, L):
        assert np.any(np.abs(zs - z_req) < 1e-9), f"no node layer at z={z_req}"

    expected = profile(zs)
    worst = np.abs(r_out - expected).max()
    assert worst <= tol, f"outer radius departs from the groove profile by {worst:.3e}"

    at_root = r_out[np.argmin(np.abs(zs - Z_N))]
    assert at_root == pytest.approx(R_N, abs=tol)
    assert zs[np.argmin(r_out)] == pytest.approx(Z_N, abs=1e-9)
    outside = np.abs(zs - Z_N) >= R_N - 1e-9
    assert np.allclose(r_out[outside], R, atol=tol)

    below = zs <= Z_N + 1e-9
    above = zs >= Z_N - 1e-9
    assert np.all(np.diff(r_out[below]) <= tol), "radius rises towards the notch plane"
    assert np.all(np.diff(r_out[above]) >= -tol), "radius falls away from the notch plane"

    # Between neighbouring layers the radius changes no more than the profile does.
    allowed = np.abs(np.diff(expected)) + tol
    jumps = np.abs(np.diff(r_out))
    k = int(np.argmax(jumps - allowed))
    assert jumps[k] <= allowed[k], (
        f"radius jumps {jumps[k]:.4f} between z={zs[k]:.4f} and {zs[k + 1]:.4f}; "
        f"the profile allows {allowed[k]:.4f}"
    )


@pytest.mark.parametrize("level", LEVEL_NAMES)
def test_volume_is_positively_oriented_hexahedra_only(meshes, level):
    mesh = _read(meshes[level])
    types = {blk.type for blk in mesh.cells}
    assert types <= {"hexahedron", "quad"}, f"unexpected cell types {sorted(types)}"
    conn = np.vstack([blk.data for blk in mesh.cells if blk.type == "hexahedron"])
    x = mesh.points[conn]
    # Corner Jacobians of HEX8 (C3D8 order): edges to the three neighbours of each corner.
    neighbours = [(1, 3, 4), (2, 0, 5), (3, 1, 6), (0, 2, 7)]
    neighbours += [(7, 5, 0), (4, 6, 1), (5, 7, 2), (6, 4, 3)]
    for k, (a, b, c) in enumerate(neighbours):
        det = np.einsum(
            "ij,ij->i", np.cross(x[:, a] - x[:, k], x[:, b] - x[:, k]), x[:, c] - x[:, k]
        )
        assert det.min() > 0.0, f"{int(np.sum(det <= 0))} elements inverted at corner {k}"


@pytest.mark.parametrize("level", LEVEL_NAMES)
def test_node_sets_are_present_and_on_their_planes(meshes, level):
    mesh = _read(meshes[level])
    pts = mesh.points
    planes = {
        "sym_x": (0, 0.0),
        "sym_y": (1, 0.0),
        "fixed_end": (2, 0.0),
        "loaded_end": (2, L),
    }
    for name, (axis, value) in planes.items():
        assert name in mesh.point_sets, f"node set {name} missing"
        nodes = np.asarray(mesh.point_sets[name])
        on_plane = np.where(np.abs(pts[:, axis] - value) < 1e-9)[0]
        assert len(nodes) > 0
        assert np.all(np.abs(pts[nodes, axis] - value) < 1e-9), f"{name} leaves its plane"
        assert set(nodes.tolist()) == set(on_plane.tolist()), f"{name} misses plane nodes"


def test_layer_count_that_misses_the_shoulders_is_refused(tmp_path):
    _need_gmsh()
    gfm = _generator()
    try:
        with pytest.raises(ValueError, match="multiple of 8"):
            gfm.gen_round_bar_quarter(0.34, tmp_path / "bad.inp", n_layers=60)
    finally:
        gam._finalize_gmsh()
    assert not (tmp_path / "bad.inp").exists()


def test_cross_section_with_triangles_is_refused(tmp_path):
    """At MeshSizeMax 0.15 the recombined cross-section keeps triangles (wedges after the sweep)."""
    _need_gmsh()
    gfm = _generator()
    opts = {"Mesh.MeshSizeMax": 0.15, "Mesh.Smoothing": 0, "Mesh.RecombineOptimizeTopology": 0}
    try:
        with pytest.raises(ValueError, match="Prism"):
            gfm.gen_round_bar_quarter(0.34, tmp_path / "bad.inp", n_layers=64, gmsh_options=opts)
    finally:
        gam._finalize_gmsh()
    assert not (tmp_path / "bad.inp").exists()


def test_profile_helper_matches_the_documented_values():
    z = np.array([0.0, 7.5, 8.0, 10.0, 12.0, 12.5, 20.0])
    expected = [R, R, R - math.sqrt(R_N**2 - 4.0), R_N, R - math.sqrt(R_N**2 - 4.0), R, R]
    assert np.allclose(profile(z), expected)
