#!/usr/bin/env python3
"""
Mesh generator for the high-strain-rate Taylor spall demo suite.

Geometry: hollow cylinder (tube), 4340 steel. OD = 6 mm, L = 8 mm fixed.
Bore (=> wall thickness) and defect location vary by case (see CASES).

Loading axis = x. Impact face at x=0, free face at x=L.
Axial spall plane (1D estimate, tau ~ 1.0 us, c_l ~ 5850 m/s): x ~ 5.08 mm.

Mesh grading (three-tier, field-driven):
  bulk  ~200 um  | spall slab ~52 um | defect pocket ~18 um
  (pocket resolves the phase-field length l ~ 75 um with >=4 elements;
   production rerun: A_CRACK 0.150, H_FINE 0.009)

Cases:
  case1 : bore 2.5 (moderate wall) defect on spall plane  [cases 1-5 reuse]
  case6 : bore 2.5 defect offset to x=3.6 (location pair, no-fail)
  case7 : bore 3.0 (thin, w/OD 0.25) defect on plane — crossover, axial-leaning
  case8 : bore 4.2 (thin, w/OD 0.15) defect on plane — radial-dominant

Output: taylor_tube_<case>.msh (gmsh 2.2 ASCII) + physical groups
TUBE, IMPACT_FACE, FREE_FACE, OUTER_SURF, BORE_SURF.

Run:  python3 taylor_tube_mesh.py <case>
"""

import sys

import gmsh

# ----------------------------------------------------------------------
# Parameters (all in mm; solver should treat as SI after *1e-3 if needed)
# ----------------------------------------------------------------------
OD = 6.0  # outer diameter, fixed across all cases
L = 8.0  # axial length, fixed
R_out = OD / 2.0

X_SPALL = 5.08  # 1D estimate of axial spall plane (tau=1us, c_l=5850)
SLAB_LO = 4.3  # intermediate spall slab axial bounds
SLAB_HI = 5.9

H_BULK = 0.150  # 150 nominal -> ~200 um realized (far field)
H_SLAB = 0.042  # 42 nominal  -> ~52 um realized  (spall slab)
H_FINE = 0.013  # 13 nominal  -> ~18 um realized  (defect pocket)

A_CRACK = 0.300  # penny-crack diameter, fixed (production rerun: 0.150)

# ----------------------------------------------------------------------
# Case table. Each case fixes the bore diameter (=> wall thickness) and
# the axial defect location. Crack orientation is a CONFIG property, not
# a mesh property, so orientation-only variants share a mesh.
#
#   cases 1-5 : moderate wall (bore 2.5), defect on the spall plane
#   case  6   : moderate wall, defect offset toward impact (location pair)
#   case  7   : thin wall (bore 3.0, w/OD 0.25) — crossover, axial-leaning
#   case  8   : thin wall (bore 4.2, w/OD 0.15) — radial-dominant
#
# For thin walls a 300 um mid-wall crack is a large fraction of the wall,
# so the pocket must span essentially the local wall thickness: the
# radial pocket half-width is set to max(0.45, 0.6*wall).
# ----------------------------------------------------------------------
CASES = {
    "case1": {"bore": 2.5, "defect_x": X_SPALL},  # spall plane (cases 1-5 reuse)
    "case6": {"bore": 2.5, "defect_x": 3.6},  # offset toward impact
    "case7": {"bore": 3.0, "defect_x": X_SPALL},  # thin, crossover
    "case8": {"bore": 4.2, "defect_x": X_SPALL},  # thin, radial-dominant
}

CASE = sys.argv[1] if len(sys.argv) > 1 else "case1"
if CASE not in CASES:
    raise SystemExit(f"unknown case '{CASE}'; choose from {list(CASES)}")

ID = CASES[CASE]["bore"]
R_in = ID / 2.0
WALL = R_out - R_in
DEFECT_X = CASES[CASE]["defect_x"]
DEFECT_R = 0.5 * (R_out + R_in)  # mid-wall radial position
POCKET_RHW = max(0.45, 0.6 * WALL)  # radial pocket half-width (thin-wall aware)

gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 1)
gmsh.model.add("taylor_tube")

# ----------------------------------------------------------------------
# Build the tube as a boolean: outer cylinder minus inner cylinder.
# OCC kernel for clean cylinders + booleans.
# ----------------------------------------------------------------------
occ = gmsh.model.occ
outer = occ.addCylinder(0, 0, 0, L, 0, 0, R_out)  # axis along +x
inner = occ.addCylinder(0, 0, 0, L, 0, 0, R_in)
tube, _ = occ.cut([(3, outer)], [(3, inner)])
occ.synchronize()

tube_tag = tube[0][1]

# ----------------------------------------------------------------------
# Identify BC surfaces by their location (impact face x=0, free face x=L,
# outer lateral, inner bore).
# ----------------------------------------------------------------------
eps = 1e-6
surfs = gmsh.model.getEntities(2)

impact_faces, free_faces, outer_faces, bore_faces = [], [], [], []
for dim, tag in surfs:
    com = gmsh.model.occ.getCenterOfMass(dim, tag)
    x = com[0]
    # bounding box gives the radial extent (COM of a full shell sits on axis)
    xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(dim, tag)
    r_bb = max(abs(ymin), abs(ymax), abs(zmin), abs(zmax))
    x_span = xmax - xmin
    if x_span < 1e-3 and abs(x - 0.0) < 1e-3:
        impact_faces.append(tag)
    elif x_span < 1e-3 and abs(x - L) < 1e-3:
        free_faces.append(tag)
    elif r_bb > 0.5 * (R_out + R_in):  # lateral surface near OD
        outer_faces.append(tag)
    else:  # lateral surface near bore
        bore_faces.append(tag)

# ----------------------------------------------------------------------
# Three-tier graded mesh:
#   tier 1 (bulk)  : H_BULK everywhere by default
#   tier 2 (slab)  : H_SLAB inside the axial spall slab  [SLAB_LO, SLAB_HI]
#   tier 3 (pocket): H_FINE inside a small box around the planted crack
# Combined with a Min field so the finest applicable size wins.
# ----------------------------------------------------------------------
mesh = gmsh.model.mesh
field = mesh.field

# tier 2: axial slab across the full wall
slab = field.add("Box")
field.setNumber(slab, "VIn", H_SLAB)
field.setNumber(slab, "VOut", H_BULK)
field.setNumber(slab, "XMin", SLAB_LO)
field.setNumber(slab, "XMax", SLAB_HI)
field.setNumber(slab, "YMin", -R_out - 1.0)
field.setNumber(slab, "YMax", R_out + 1.0)
field.setNumber(slab, "ZMin", -R_out - 1.0)
field.setNumber(slab, "ZMax", R_out + 1.0)
field.setNumber(slab, "Thickness", 0.8)

# tier 3: defect pocket — a small box centred on the planted crack at its
# actual (x, y, z). Crack placed at mid-wall on the +y side by convention.
# Localising to the sector (not the full arc) keeps the fine count ~1-2 M.
DEF_Y = DEFECT_R
DEF_Z = 0.0
pocket = field.add("Box")
field.setNumber(pocket, "VIn", H_FINE)
field.setNumber(pocket, "VOut", H_BULK)
field.setNumber(pocket, "XMin", DEFECT_X - 0.35)
field.setNumber(pocket, "XMax", DEFECT_X + 0.35)
field.setNumber(pocket, "YMin", DEF_Y - POCKET_RHW)
field.setNumber(pocket, "YMax", DEF_Y + POCKET_RHW)
field.setNumber(pocket, "ZMin", DEF_Z - POCKET_RHW)
field.setNumber(pocket, "ZMax", DEF_Z + POCKET_RHW)
field.setNumber(pocket, "Thickness", 0.3)

combined = field.add("Min")
field.setNumbers(combined, "FieldsList", [slab, pocket])
field.setAsBackgroundMesh(combined)

# Disable size-from-geometry so the field governs
gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)

# Linear tets (set to 2 for quadratic if the element library wants it)
gmsh.option.setNumber("Mesh.ElementOrder", 1)
gmsh.option.setNumber("Mesh.Algorithm3D", 10)  # Delaunay: lower memory than HXT

# ----------------------------------------------------------------------
# Physical groups (named) so the config file references them by name.
# ----------------------------------------------------------------------
gmsh.model.addPhysicalGroup(3, [tube_tag], name="TUBE")
if impact_faces:
    gmsh.model.addPhysicalGroup(2, impact_faces, name="IMPACT_FACE")
if free_faces:
    gmsh.model.addPhysicalGroup(2, free_faces, name="FREE_FACE")
if outer_faces:
    gmsh.model.addPhysicalGroup(2, outer_faces, name="OUTER_SURF")
if bore_faces:
    gmsh.model.addPhysicalGroup(2, bore_faces, name="BORE_SURF")

# ----------------------------------------------------------------------
# Generate and report.
# ----------------------------------------------------------------------
mesh.generate(3)

nnodes = len(mesh.getNodes()[0])
etypes, etags, _ = mesh.getElements(3)
ntet = sum(len(t) for t in etags)

print("=" * 56)
print(f"MESH SUMMARY  [{CASE}]")
print("=" * 56)
print(f"  Nodes:           {nnodes:,}")
print(f"  Tet elements:    {ntet:,}")
print(f"  Bore / wall:     ID={ID:.2f} mm, wall={WALL:.2f} mm (w/OD={WALL / OD:.2f})")
print(f"  Defect centre:   x={DEFECT_X:.2f} mm, r={DEFECT_R:.3f} mm (mid-wall)")
print(f"  Pocket r-halfw:  {POCKET_RHW:.2f} mm")
print(f"  h_fine:          {H_FINE * 1e3:.0f} um  (defect pocket)")
print(f"  h_slab:          {H_SLAB * 1e3:.0f} um  (spall slab [{SLAB_LO},{SLAB_HI}] mm)")
print(f"  h_bulk:          {H_BULK * 1e3:.0f} um  (far field)")
print("  Phys groups:     TUBE, IMPACT_FACE, FREE_FACE, OUTER_SURF, BORE_SURF")
print("=" * 56)

gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
outname = f"taylor_tube_{CASE}.msh"  # written to the current directory
gmsh.write(outname)
print(f"Wrote {outname}")

gmsh.finalize()
