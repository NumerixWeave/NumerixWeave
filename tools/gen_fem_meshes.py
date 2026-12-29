"""Regenerate FEM demo meshes at a chosen element size.

The seven canonical gmsh geometries behind FEM demos 00-18 are each rebuilt
for a **target element edge length** ``h`` (mm) instead of hardcoded
transfinite node counts. The tool reads each demo's ``config.yaml`` and
overwrites the exact ``mesh.file`` it references, so a regenerated mesh is
picked up with no config edits and the named NSET/ELSETs the BCs depend on
are reproduced by geometric rule.

The demos' default meshes are not committed. ``examples/meshes.json`` lists them
with the exact calls into this module (element size plus explicit edge counts)
that reproduce them byte for byte; ``tools/gen_all_meshes.py`` runs those calls.

Geometry coverage (demo_id -> geometry):
    00, 10, 11, 15, 18 -> block (25^3 cube)
    01                 -> taylor_cylinder (R=3, L=25)
    02                 -> plate_hole_quarter (50x100x2.5, hole R=10)
    03, 13, 16         -> notched_bar (1x1x0.1 plate)
    04                 -> round_bar_quarter (R=5, L=20, notch r=2.5)
    05                 -> block_eighth (25^3 octant)
    12, 14, 17         -> impact_bar (5x5x50)

Demos 19/20/21/demo_RMT ship their own parametric generators (tube
``H_TARGET``, ``gen_mesh.py``, ``_gen_mesh.py``) and are out of scope here;
run those directly. For a geometry-agnostic finer mesh from any existing
``.inp``, ``tools/refine_hex_inp.py`` does uniform 1->8 subdivision (h -> h/2).

CLI:
    # one demo at h = 3 mm
    uv run python tools/gen_fem_meshes.py --demo 00 --element-size 3.0

    # every covered demo at h = 2 mm
    uv run python tools/gen_fem_meshes.py --demo all --element-size 2.0

    # list the demo -> geometry -> mesh-file mapping
    uv run python tools/gen_fem_meshes.py --list

Element size is a *target*: edge counts are ``round(L/h)`` per physical edge
length ``L``. The curved O-grid geometries (taylor_cylinder,
round_bar_quarter) and the OCC plate map ``h`` approximately — eyeball
element quality before trusting a production run at an unusual ``h``.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import tempfile
from pathlib import Path

import gmsh
import meshio
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEMOS_ROOT = REPO_ROOT / "examples" / "fem" / "demos"
# make_oct_cylinder_geo lives in the legacy mesh helpers.
sys.path.insert(0, str(REPO_ROOT / "apps" / "tifem" / "Data" / "Meshes"))

# demo_id (numeric prefix) -> geometry key.
GEOMETRY_BY_DEMO: dict[str, str] = {
    "00": "block",
    "01": "taylor_cylinder",
    "02": "plate_hole_quarter",
    "03": "notched_bar",
    "04": "round_bar_quarter",
    "05": "block_eighth",
    "10": "block",
    "11": "block",
    "12": "impact_bar",
    "13": "notched_bar",
    "14": "impact_bar",
    "15": "block",
    "16": "notched_bar",
    "17": "impact_bar",
    "18": "block",
}


def n_nodes(length_mm: float, h_mm: float) -> int:
    """Transfinite node count for an edge of physical ``length_mm`` at target ``h_mm``.

    ``round(L/h)`` elements -> ``round(L/h) + 1`` nodes, floored at 2 (one element).
    """
    return max(2, round(length_mm / h_mm) + 1)


# ---------------------------------------------------------------------------
# Demo discovery / config resolution
# ---------------------------------------------------------------------------
def demo_dir(demo_id: str) -> Path:
    """Resolve a numeric demo id (e.g. ``"00"``) to its directory."""
    matches = sorted(DEMOS_ROOT.glob(f"{demo_id}_*"))
    if not matches:
        raise FileNotFoundError(f"no demo directory matches {demo_id!r} under {DEMOS_ROOT}")
    return matches[0]


def mesh_path_for(demo_id: str) -> Path:
    """Absolute path of the ``.inp`` the demo's default config references."""
    d = demo_dir(demo_id)
    cfg = d / "config.yaml"
    if not cfg.exists():
        candidates = sorted(d.glob("*.yaml"))
        if not candidates:
            raise FileNotFoundError(f"no config yaml in {d}")
        cfg = candidates[0]
    raw = yaml.safe_load(cfg.read_text(encoding="utf-8")) or {}
    rel = raw.get("mesh", {}).get("file")
    if not rel:
        raise ValueError(f"{cfg} has no mesh.file")
    return (d / rel).resolve()


# ---------------------------------------------------------------------------
# gmsh setup + Abaqus conversion
# ---------------------------------------------------------------------------
# gmsh option name -> value before ``_apply_gmsh_options`` first changed it.
_OPTION_DEFAULTS: dict[str, float] = {}


def _setup(name: str) -> None:
    """Init gmsh, clear the model, undo earlier option overrides, set our Mesh.* options.

    gmsh is initialized without reading the user's ``~/.gmshrc`` /
    ``~/.gmsh-options``: options saved there (mesh size limits, smoothing,
    recombination) change the unstructured meshes and would make the output
    depend on the machine. Options survive ``gmsh.clear()``, so every option an
    earlier call set through ``_apply_gmsh_options`` is put back to the value it had
    before: otherwise the ``gmsh_options`` of one generator call (smoothing off, for
    example) would change the next mesh built in the same process. Do not use
    ``gmsh.option.restoreDefaults()`` for this: it deletes the user's ``~/.gmshrc``
    and ``~/.gmsh-options``.
    """
    if not gmsh.isInitialized():
        gmsh.initialize(readConfigFiles=False)
    for name, value in _OPTION_DEFAULTS.items():
        gmsh.option.setNumber(name, value)
    gmsh.clear()
    gmsh.model.add(name)
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
    gmsh.option.setNumber("Mesh.RecombineAll", 0)
    gmsh.option.setNumber("Mesh.Algorithm", 6)
    gmsh.option.setNumber("Mesh.Algorithm3D", 1)
    gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 1)
    gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 0)


def _apply_gmsh_options(options: dict[str, float] | None) -> None:
    """Set numeric gmsh options (``{"Mesh.MeshSizeMax": 0.2, ...}``) on top of the defaults.

    The value an option had before its first override is kept in ``_OPTION_DEFAULTS``
    so that ``_setup`` can put it back for the next mesh.
    """
    for name, value in (options or {}).items():
        _OPTION_DEFAULTS.setdefault(name, gmsh.option.getNumber(name))
        gmsh.option.setNumber(name, float(value))


def _convert_current_model_to_inp(out_inp: Path) -> None:
    """Write the current gmsh model to ``out_inp`` as an Abaqus mesh.

    Volume physical group(s) are emitted first so the tifem loader assigns
    region id 0 to the body; surface physical groups become both cell_sets
    (face connectivity for surface BCs) and point_sets (Dirichlet-by-region).
    Mirrors ``meshes_ex._convert_msh_to_inp`` but targets one explicit path.
    """
    out_inp.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".msh", delete=False) as tmp:
        msh_path = tmp.name
    try:
        gmsh.write(msh_path)
        m = meshio.read(msh_path)
    finally:
        try:
            os.unlink(msh_path)
        except OSError:
            pass

    def _indices(tag: int) -> list[np.ndarray]:
        per_block = []
        for blk_i, _ in enumerate(m.cells):
            phys = m.cell_data["gmsh:physical"][blk_i]
            idx = np.where(phys == tag)[0]
            per_block.append(idx.astype(np.int32) if len(idx) else np.array([], dtype=np.int32))
        return per_block

    cell_sets: dict[str, list[np.ndarray]] = {}
    for set_name, (tag, dim) in m.field_data.items():  # volume groups first
        if dim == 3:
            cell_sets[set_name] = _indices(tag)
    for set_name, (tag, dim) in m.field_data.items():  # then surface groups
        if dim == 2:
            cell_sets[set_name] = _indices(tag)

    point_sets: dict[str, np.ndarray] = {}
    for set_name, (tag, dim) in m.field_data.items():
        if dim != 2:
            continue
        nodes: set[int] = set()
        for blk_i, blk in enumerate(m.cells):
            phys = m.cell_data["gmsh:physical"][blk_i]
            idx = np.where(phys == tag)[0]
            if len(idx):
                nodes.update(blk.data[idx].flatten().tolist())
        point_sets[set_name] = np.array(sorted(nodes), dtype=np.int32)

    m.cell_sets = cell_sets
    m.point_sets = point_sets
    meshio.write(str(out_inp), m, file_format="abaqus")


def _tag_box_faces(groups: dict[str, list[int]]) -> None:
    """Add each non-empty {name: surface_tags} entry as a named physical group."""
    for name, ents in groups.items():
        if ents:
            t = gmsh.model.addPhysicalGroup(2, ents)
            gmsh.model.setPhysicalName(2, t, name)


# ---------------------------------------------------------------------------
# O-grid disk builder (quarter), reused by round_bar_quarter
# ---------------------------------------------------------------------------
def _build_quarter_ogrid_disk(R: float, a: float, n_inner: int, n_radial: int) -> list[int]:
    """Quarter O-grid disk in the +x+y quadrant (z=0). Returns surface tags."""
    geo = gmsh.model.geo
    s = R / math.sqrt(2.0)

    p_origin = geo.addPoint(0.0, 0.0, 0.0)
    p_a0 = geo.addPoint(a, 0.0, 0.0)
    p_aa = geo.addPoint(a, a, 0.0)
    p_0a = geo.addPoint(0.0, a, 0.0)
    q_R0 = geo.addPoint(R, 0.0, 0.0)
    q_ss = geo.addPoint(s, s, 0.0)
    q_0R = geo.addPoint(0.0, R, 0.0)

    L_bot = geo.addLine(p_origin, p_a0)
    L_right = geo.addLine(p_a0, p_aa)
    L_top = geo.addLine(p_aa, p_0a)
    L_left = geo.addLine(p_0a, p_origin)
    spoke_x = geo.addLine(p_a0, q_R0)
    spoke_diag = geo.addLine(p_aa, q_ss)
    spoke_y = geo.addLine(p_0a, q_0R)
    arc_E = geo.addCircleArc(q_R0, p_origin, q_ss)
    arc_N = geo.addCircleArc(q_ss, p_origin, q_0R)

    cl_inner = geo.addCurveLoop([L_bot, L_right, L_top, L_left])
    s_inner = geo.addPlaneSurface([cl_inner])
    cl_E = geo.addCurveLoop([spoke_x, arc_E, -spoke_diag, -L_right])
    s_E = geo.addPlaneSurface([cl_E])
    cl_N = geo.addCurveLoop([spoke_diag, arc_N, -spoke_y, -L_top])
    s_N = geo.addPlaneSurface([cl_N])

    geo.synchronize()
    for c_tag in (L_bot, L_right, L_top, L_left, arc_E, arc_N):
        gmsh.model.mesh.setTransfiniteCurve(c_tag, n_inner)
    for c_tag in (spoke_x, spoke_diag, spoke_y):
        gmsh.model.mesh.setTransfiniteCurve(c_tag, n_radial)
    for st in (s_inner, s_E, s_N):
        gmsh.model.mesh.setTransfiniteSurface(st)
        gmsh.model.mesh.setRecombine(2, st)
    return [s_inner, s_E, s_N]


# ---------------------------------------------------------------------------
# Geometry generators -- each builds the model + physical groups for target h,
# then writes the Abaqus mesh to out_inp.
# ---------------------------------------------------------------------------
def gen_block(h_mm: float, out_inp: Path) -> None:
    """25^3 mm block; union of all node/face sets used by demos 00/10/11/15/18."""
    _setup("block")
    L = 25.0
    box = gmsh.model.occ.addBox(0, 0, 0, L, L, L)
    gmsh.model.occ.synchronize()
    n = n_nodes(L, h_mm)
    gmsh.model.mesh.setTransfiniteVolume(box)
    for s in gmsh.model.getEntities(2):
        gmsh.model.mesh.setTransfiniteSurface(s[1])
        gmsh.model.mesh.setRecombine(2, s[1])
    for c in gmsh.model.getEntities(1):
        gmsh.model.mesh.setTransfiniteCurve(c[1], n)
    gmsh.model.setPhysicalName(3, gmsh.model.addPhysicalGroup(3, [box], 100), "0")

    sym_x, sym_y, sym_z, bottom, top, top_face, outer = [], [], [], [], [], [], []
    for s in gmsh.model.getEntities(2):
        xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(2, s[1])
        is_sx = abs(xmin) < 1e-5 and abs(xmax) < 1e-5
        is_sy = abs(ymin) < 1e-5 and abs(ymax) < 1e-5
        is_sz = abs(zmin) < 1e-5 and abs(zmax) < 1e-5
        if is_sx:
            sym_x.append(s[1])
        if is_sy:
            sym_y.append(s[1])
        if is_sz:
            sym_z.append(s[1])
            bottom.append(s[1])
        if abs(zmax - L) < 1e-5 and abs(zmin - L) < 1e-5:
            top.append(s[1])
            top_face.append(s[1])
        if not (is_sx or is_sy or is_sz):
            outer.append(s[1])
    _tag_box_faces(
        {
            "sym_x": sym_x,
            "sym_y": sym_y,
            "sym_z": sym_z,
            "bottom": bottom,
            "top": top,
            "top_face": top_face,
            "outer_surface": outer,
        }
    )
    gmsh.model.mesh.generate(3)
    _convert_current_model_to_inp(out_inp)


def gen_block_eighth(h_mm: float, out_inp: Path) -> None:
    """25^3 mm octant; sets sym_x/y/z + surface_nodes (demo 05)."""
    _setup("block_eighth")
    L = 25.0
    box = gmsh.model.occ.addBox(0, 0, 0, L, L, L)
    gmsh.model.occ.synchronize()
    n = n_nodes(L, h_mm)
    gmsh.model.mesh.setTransfiniteVolume(box)
    for s in gmsh.model.getEntities(2):
        gmsh.model.mesh.setTransfiniteSurface(s[1])
        gmsh.model.mesh.setRecombine(2, s[1])
    for c in gmsh.model.getEntities(1):
        gmsh.model.mesh.setTransfiniteCurve(c[1], n)
    gmsh.model.setPhysicalName(3, gmsh.model.addPhysicalGroup(3, [box], 100), "0")

    sym_x, sym_y, sym_z, surface = [], [], [], []
    for s in gmsh.model.getEntities(2):
        xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(2, s[1])
        if abs(xmin) < 1e-5 and abs(xmax) < 1e-5:
            sym_x.append(s[1])
        elif abs(ymin) < 1e-5 and abs(ymax) < 1e-5:
            sym_y.append(s[1])
        elif abs(zmin) < 1e-5 and abs(zmax) < 1e-5:
            sym_z.append(s[1])
        else:
            surface.append(s[1])
    _tag_box_faces({"sym_x": sym_x, "sym_y": sym_y, "sym_z": sym_z, "surface_nodes": surface})
    gmsh.model.mesh.generate(3)
    _convert_current_model_to_inp(out_inp)


def gen_notched_bar(
    h_mm: float, out_inp: Path, *, n_xy: int | None = None, n_z: int | None = None
) -> None:
    """1x1x0.1 mm plate (uniform; crack seeded in run.py). Sets bottom/top (demos 03/13/16).

    ``n_xy`` / ``n_z`` (edge node counts) override the counts derived from ``h_mm``.
    The shipped demo mesh is ``n_xy=51, n_z=2``: 50 x 50 elements in plane and one
    through the thickness, which no single ``h`` produces.
    """
    _setup("notched_bar")
    Lx, Ly, Lz = 1.0, 1.0, 0.1
    box = gmsh.model.occ.addBox(0, 0, 0, Lx, Ly, Lz)
    gmsh.model.occ.synchronize()
    n_xy = n_xy if n_xy is not None else n_nodes(Lx, h_mm)
    n_z = n_z if n_z is not None else n_nodes(Lz, h_mm)
    gmsh.model.mesh.setTransfiniteVolume(box)
    for s in gmsh.model.getEntities(2):
        gmsh.model.mesh.setTransfiniteSurface(s[1])
        gmsh.model.mesh.setRecombine(2, s[1])
    for c in gmsh.model.getEntities(1):
        bb = gmsh.model.getBoundingBox(1, c[1])
        length = max(abs(bb[3] - bb[0]), abs(bb[4] - bb[1]), abs(bb[5] - bb[2]))
        gmsh.model.mesh.setTransfiniteCurve(c[1], n_z if length < 0.5 else n_xy)
    gmsh.model.setPhysicalName(3, gmsh.model.addPhysicalGroup(3, [box], 100), "0")

    bottom, top = [], []
    for s in gmsh.model.getEntities(2):
        bb = gmsh.model.getBoundingBox(2, s[1])
        if abs(bb[1]) < 1e-5 and abs(bb[4]) < 1e-5:
            bottom.append(s[1])
        if abs(bb[1] - Ly) < 1e-5 and abs(bb[4] - Ly) < 1e-5:
            top.append(s[1])
    _tag_box_faces({"bottom": bottom, "top": top})
    gmsh.model.mesh.generate(3)
    _convert_current_model_to_inp(out_inp)


def gen_impact_bar(
    h_mm: float, out_inp: Path, *, n_xy: int | None = None, n_z: int | None = None
) -> None:
    """5x5x50 mm bar. Sets impact_face (z=0) / free_face (z=50) (demos 12/14/17).

    ``n_xy`` / ``n_z`` (edge node counts) override the counts derived from ``h_mm``.
    The shipped demo mesh is ``n_xy=11, n_z=51``: 0.5 mm across the section and
    1 mm along the bar.
    """
    _setup("impact_bar")
    Lx, Lz = 5.0, 50.0
    box = gmsh.model.occ.addBox(-2.5, -2.5, 0, Lx, Lx, Lz)
    gmsh.model.occ.synchronize()
    n_xy = n_xy if n_xy is not None else n_nodes(Lx, h_mm)
    n_z = n_z if n_z is not None else n_nodes(Lz, h_mm)
    gmsh.model.mesh.setTransfiniteVolume(box)
    for s in gmsh.model.getEntities(2):
        gmsh.model.mesh.setTransfiniteSurface(s[1])
        gmsh.model.mesh.setRecombine(2, s[1])
    for c in gmsh.model.getEntities(1):
        bb = gmsh.model.getBoundingBox(1, c[1])
        length = max(abs(bb[3] - bb[0]), abs(bb[4] - bb[1]), abs(bb[5] - bb[2]))
        gmsh.model.mesh.setTransfiniteCurve(c[1], n_z if length > 10.0 else n_xy)
    gmsh.model.setPhysicalName(3, gmsh.model.addPhysicalGroup(3, [box], 100), "0")

    impact_face, free_face = [], []
    for s in gmsh.model.getEntities(2):
        bb = gmsh.model.getBoundingBox(2, s[1])
        if abs(bb[2]) < 1e-5 and abs(bb[5]) < 1e-5:
            impact_face.append(s[1])
        if abs(bb[2] - Lz) < 1e-5 and abs(bb[5] - Lz) < 1e-5:
            free_face.append(s[1])
    _tag_box_faces({"impact_face": impact_face, "free_face": free_face})
    gmsh.model.mesh.generate(3)
    _convert_current_model_to_inp(out_inp)


def gen_plate_hole_quarter(
    h_mm: float, out_inp: Path, *, gmsh_options: dict[str, float] | None = None
) -> None:
    """50x100x2.5 mm quarter plate, hole R=10. setSize=h near hole, 2.5h far.

    ``gmsh_options`` are set after the generator's own options. The shipped demo mesh
    (123,186 HEX8, uniform 0.2 mm) is ``{"Mesh.MeshSizeMax": 0.2, "Mesh.Smoothing": 0,
    "Mesh.RecombineOptimizeTopology": 0}``; the size cap overrides the point sizes.
    """
    _setup("plate_hole_quarter")
    gmsh.option.setNumber("Mesh.RecombineAll", 1)
    gmsh.option.setNumber("Mesh.Algorithm", 8)
    gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 3)
    _apply_gmsh_options(gmsh_options)

    rect = gmsh.model.occ.addRectangle(0, 0, 0, 50, 100)
    disk = gmsh.model.occ.addDisk(0, 0, 0, 10, 10)
    cut, _ = gmsh.model.occ.cut([(2, rect)], [(2, disk)])
    gmsh.model.occ.synchronize()
    h_far = 2.5 * h_mm
    for p in gmsh.model.getEntities(0):
        coords = gmsh.model.getValue(0, p[1], [])
        r = math.sqrt(coords[0] ** 2 + coords[1] ** 2)
        gmsh.model.mesh.setSize([p], h_mm if r < 11 else h_far)
    for s in cut:
        gmsh.model.mesh.setRecombine(2, s[1])
    gmsh.model.occ.extrude(cut, 0, 0, 2.5, numElements=[1], recombine=True)
    gmsh.model.occ.synchronize()
    gmsh.model.setPhysicalName(
        3, gmsh.model.addPhysicalGroup(3, [v[1] for v in gmsh.model.getEntities(3)], 100), "0"
    )

    sym_x, sym_y, load_face = [], [], []
    for s in gmsh.model.getEntities(2):
        bb = gmsh.model.getBoundingBox(2, s[1])
        if abs(bb[0]) < 1e-5 and abs(bb[3]) < 1e-5:
            sym_x.append(s[1])
        if abs(bb[1]) < 1e-5 and abs(bb[4]) < 1e-5:
            sym_y.append(s[1])
        if abs(bb[1] - 100) < 1e-5 and abs(bb[4] - 100) < 1e-5:
            load_face.append(s[1])
    _tag_box_faces({"sym_x": sym_x, "sym_y": sym_y, "load_face": load_face})
    gmsh.model.mesh.generate(3)
    _convert_current_model_to_inp(out_inp)


def gen_round_bar_quarter(
    h_mm: float,
    out_inp: Path,
    *,
    n_layers: int | None = None,
    gmsh_options: dict[str, float] | None = None,
) -> None:
    """Quarter round bar R=5, L=20 with a semicircular groove of radius 2.5 centred at z=10.

    The outer radius is ``R - sqrt(r_n^2 - (z - 10)^2)`` for ``|z - 10| < r_n`` and ``R``
    elsewhere: 2.5 at the notch root (z = 10), back to 5 at the shoulders z = 7.5 and
    12.5. The straight bar is meshed first and its nodes are then moved radially, the
    outer surface onto the groove and the interior in proportion to the radius.

    With gmsh 4.15 the transfinite counts set on the cross-section curves do not reach
    the mesh: the cross-section is meshed unstructured from the global size options and
    then swept along the bar. ``n_layers`` (element layers along the bar) overrides the
    count derived from ``h_mm``; it must be a multiple of 8 so that the notch plane and
    both shoulders are node layers (the derived count is rounded to one). ``gmsh_options``
    are set after the generator's own options. The shipped demo mesh (44,480 HEX8) is
    ``n_layers=64`` with
    ``{"Mesh.MeshSizeMax": 0.2, "Mesh.Smoothing": 0, "Mesh.RecombineOptimizeTopology": 0}``.

    The unstructured cross-section is recombined into quadrilaterals, and at some sizes
    (``Mesh.MeshSizeMax`` 0.4 or 0.15, for example) gmsh leaves a few triangles, which
    the sweep turns into wedges. The tifem demos need hexahedra only, so such a mesh is
    refused with ``ValueError`` before anything is written; pick another size.
    """
    _setup("round_bar_quarter")
    gmsh.option.setNumber("Mesh.RecombineAll", 1)
    # The cross-section size comes from the size options (see above), so h_mm caps it
    # unless gmsh_options say otherwise.
    _apply_gmsh_options({"Mesh.MeshSizeMax": h_mm, **(gmsh_options or {})})
    R, L, z_n, r_n = 5.0, 20.0, 10.0, 2.5
    a = R / 2.0
    n_inner = n_nodes(a, h_mm)
    n_radial = n_nodes(R - a, h_mm)
    # Layers of L/8 = 2.5 mm hold the notch plane and both shoulders on node layers.
    n_z = n_layers if n_layers is not None else max(8, 8 * round(L / h_mm / 8))
    if n_z <= 0 or n_z % 8:
        raise ValueError(
            f"round_bar_quarter: n_layers={n_z} is not a positive multiple of 8, so "
            f"z={z_n - r_n:g}, {z_n:g} and {z_n + r_n:g} would not all be node layers"
        )

    surfaces = _build_quarter_ogrid_disk(R, a, n_inner, n_radial)
    gmsh.model.geo.extrude(
        [(2, st) for st in surfaces], 0.0, 0.0, L, numElements=[n_z], recombine=True
    )
    gmsh.model.geo.synchronize()
    gmsh.model.mesh.generate(3)

    volume_types = {
        gmsh.model.mesh.getElementProperties(t)[0] for t in gmsh.model.mesh.getElementTypes(3)
    }
    if volume_types != {"Hexahedron 8"}:
        raise ValueError(
            f"round_bar_quarter: h_mm={h_mm}, n_layers={n_z}, gmsh_options={gmsh_options} "
            f"gives volume elements {sorted(volume_types)}; the quad recombination of the "
            "cross-section left triangles. Use another element size."
        )

    # Radial node warp that carves the groove: every node of a layer is scaled by
    # R_local / R, so the outer surface lands on the groove and radial spacing shrinks
    # uniformly. A scale that grows with the radius instead (moving the surface but
    # not the axis) has a radial derivative of zero at the surface when R_local = R / 2
    # and inverts the outer elements at the notch root.
    # Layer z values come from the extrusion in floating point, so a node within
    # ``z_tol`` of a shoulder counts as on it: the profile has a vertical tangent there
    # and a round-off dz would move it visibly.
    z_tol = 1e-9 * L
    node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
    node_coords = node_coords.reshape(-1, 3)
    for i, tag in enumerate(node_tags):
        x, y, z = node_coords[i]
        dz = z - z_n
        if abs(dz) >= r_n - z_tol:
            continue
        if abs(dz) < z_tol:
            dz = 0.0
        scale = (R - math.sqrt(r_n * r_n - dz * dz)) / R
        gmsh.model.mesh.setNode(int(tag), [x * scale, y * scale, z], [])

    gmsh.model.setPhysicalName(
        3, gmsh.model.addPhysicalGroup(3, [v[1] for v in gmsh.model.getEntities(3)], 100), "0"
    )
    sym_x, sym_y, fixed_end, loaded_end = [], [], [], []
    for s in gmsh.model.getEntities(2):
        bb = gmsh.model.getBoundingBox(2, s[1])
        if abs(bb[0]) < 1e-5 and abs(bb[3]) < 1e-5:
            sym_x.append(s[1])
        if abs(bb[1]) < 1e-5 and abs(bb[4]) < 1e-5:
            sym_y.append(s[1])
        if abs(bb[2]) < 1e-5 and abs(bb[5]) < 1e-5:
            fixed_end.append(s[1])
        if abs(bb[2] - L) < 1e-5 and abs(bb[5] - L) < 1e-5:
            loaded_end.append(s[1])
    _tag_box_faces(
        {"sym_x": sym_x, "sym_y": sym_y, "fixed_end": fixed_end, "loaded_end": loaded_end}
    )
    _convert_current_model_to_inp(out_inp)


def gen_taylor_cylinder(
    h_mm: float, out_inp: Path, *, n_radial: int | None = None, n_axial: int | None = None
) -> None:
    """Full cylinder R=3, L=25 via the octagon O-grid template (impact_face at z=0).

    ``n_radial`` / ``n_axial`` override the counts derived from ``h_mm``. The shipped
    demo mesh is ``n_radial=10, n_axial=60`` (``h_mm=0.425`` gives the same counts).
    """
    from CylinderMesh import make_oct_cylinder_geo  # legacy helper, imported lazily

    _setup("taylor_cylinder")
    gmsh.option.setNumber("Mesh.RecombineAll", 1)
    R, L = 3.0, 25.0
    # n_radial drives the octagon O-grid density; n_axial the length layers.
    n_radial = n_radial if n_radial is not None else max(4, round(R / h_mm / 0.7))
    n_axial = n_axial if n_axial is not None else n_nodes(L, h_mm)

    geo_text = make_oct_cylinder_geo(
        height=L, radius=R, octagon_radius=R * 0.5, n_div=n_radial, inner_circle_scale=0.75
    )
    before_a = f"Transfinite Line {{57, 58, 59, 60, 61, 62, 63, 64}} = {n_radial};"
    after_a = f"Transfinite Line {{57, 58, 59, 60, 61, 62, 63, 64}} = {n_axial};"
    before_b = f"Transfinite Line {{65, 66, 67, 68, 69, 70, 71, 72, 129}} = {n_radial};"
    after_b = f"Transfinite Line {{65, 66, 67, 68, 69, 70, 71, 72, 129}} = {n_axial};"
    if before_a not in geo_text or before_b not in geo_text:
        raise RuntimeError(
            "make_oct_cylinder_geo template format changed - axial transfinite "
            "override would silently no-op. Re-derive the search strings."
        )
    geo_text = geo_text.replace(before_a, after_a).replace(before_b, after_b)
    geo_text = geo_text.replace('Physical Surface("bottom")', 'Physical Surface("impact_face")')
    geo_text = geo_text.replace('Physical Volume("cylinder")', 'Physical Volume("0")')

    with tempfile.NamedTemporaryFile(mode="w", suffix=".geo", delete=False) as tmp:
        tmp.write(geo_text)
        geo_path = tmp.name
    try:
        gmsh.open(geo_path)
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.mesh.generate(3)
        _convert_current_model_to_inp(out_inp)
    finally:
        try:
            os.unlink(geo_path)
        except OSError:
            pass


GENERATORS = {
    "block": gen_block,
    "block_eighth": gen_block_eighth,
    "notched_bar": gen_notched_bar,
    "impact_bar": gen_impact_bar,
    "plate_hole_quarter": gen_plate_hole_quarter,
    "round_bar_quarter": gen_round_bar_quarter,
    "taylor_cylinder": gen_taylor_cylinder,
}


def regenerate(demo_id: str, h_mm: float) -> Path:
    """Regenerate ``demo_id``'s mesh at target element size ``h_mm``; return the path."""
    geometry = GEOMETRY_BY_DEMO[demo_id]
    out_inp = mesh_path_for(demo_id)
    GENERATORS[geometry](h_mm, out_inp)
    return out_inp


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Regenerate FEM demo meshes at a chosen element size.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--demo",
        default="all",
        help="Demo id ('00'..'18') or 'all'. Default: all covered demos.",
    )
    parser.add_argument(
        "--element-size",
        type=float,
        metavar="H_MM",
        help="Target element edge length in mm.",
    )
    parser.add_argument("--list", action="store_true", help="List demo -> geometry -> mesh, exit.")
    args = parser.parse_args(argv)

    if args.list:
        print(f"{'demo':10s} {'geometry':20s} mesh.file")
        for did in sorted(GEOMETRY_BY_DEMO):
            try:
                mp = mesh_path_for(did).relative_to(REPO_ROOT)
            except (FileNotFoundError, ValueError) as exc:
                mp = f"<{exc}>"
            print(f"{did:10s} {GEOMETRY_BY_DEMO[did]:20s} {mp}")
        return 0

    if args.element_size is None or args.element_size <= 0:
        parser.error("--element-size H_MM (> 0) is required unless --list")

    if args.demo == "all":
        demo_ids = sorted(GEOMETRY_BY_DEMO)
    elif args.demo in GEOMETRY_BY_DEMO:
        demo_ids = [args.demo]
    else:
        parser.error(f"--demo {args.demo!r} not covered. Covered: {sorted(GEOMETRY_BY_DEMO)}")

    failures: list[tuple[str, Exception]] = []
    # Demos 16/17/18 share meshes/ with 13/14/15 via directory symlink, so
    # several demo ids resolve to one physical .inp. Generate each once.
    seen: set[Path] = set()
    try:
        for did in demo_ids:
            try:
                target = mesh_path_for(did)
                if target in seen:
                    print(
                        f"[=] demo {did} ({GEOMETRY_BY_DEMO[did]}) shares {target.name}, skipping"
                    )
                    continue
                out = regenerate(did, args.element_size)
                seen.add(target)
                print(
                    f"[+] demo {did} ({GEOMETRY_BY_DEMO[did]}) @ h={args.element_size} mm -> {out}"
                )
            except Exception as exc:  # keep going, report at the end
                print(f"[!] demo {did} FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
                failures.append((did, exc))
    finally:
        if gmsh.isInitialized():
            gmsh.finalize()

    if failures:
        print(f"\n{len(failures)} demo(s) failed: {[d for d, _ in failures]}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
