# %%
import gmsh

# %%
# def compact_tension(w = 10,r=0.5, meshsize=0.25,Sharp=False,MeshDim = 2):
w = 10
r = 0.5
meshsize = 0.25
Sharp = False
MeshDim = 2
gmsh.initialize()

gmsh.model.add("compact_tension")
geom = gmsh.model.occ
D = 0.25 * w

# Compact tension specimen
geom.addPoint(-w * 0.02886751345, r, 0, meshsize, 2)
geom.addPoint(-1.25 * w / 2, r, 0, meshsize, 3)
geom.addPoint(-1.25 * w / 2, 1.2 * w / 2, 0, meshsize, 4)
geom.addPoint(1.25 * w / 2, 1.2 * w / 2, 0, meshsize, 5)
geom.addPoint(1.25 * w / 2, -1.2 * w / 2, 0, meshsize, 6)
geom.addPoint(-1.25 * w / 2, -1.2 * w / 2, 0, meshsize, 7)
geom.addPoint(-1.25 * w / 2, -r, 0, meshsize, 8)
geom.addPoint(-w * 0.02886751345, -r, 0, meshsize, 9)

# Centers of round holes
geom.addPoint(-0.375 * w, -0.275 * w, 0, meshsize, 999)
geom.addPoint(-0.375 * w, 0.275 * w, 0, meshsize, 100)

# radius

geom.addPoint(-0.375 * w + D / 2, -0.275 * w, 0, meshsize, 900)
geom.addPoint(-0.375 * w - D / 2, -0.275 * w, 0, meshsize, 901)
geom.addPoint(-0.375 * w, -0.275 * w + D / 2, 0, meshsize, 902)
geom.addPoint(-0.375 * w, -0.275 * w - D / 2, 0, meshsize, 903)

geom.addPoint(-0.375 * w + D / 2, 0.275 * w, 0, meshsize, 101)
geom.addPoint(-0.375 * w - D / 2, 0.275 * w, 0, meshsize, 102)
geom.addPoint(-0.375 * w, 0.275 * w + D / 2, 0, meshsize, 103)
geom.addPoint(-0.375 * w, 0.275 * w - D / 2, 0, meshsize, 104)

# 100,924 is top of top hole
geom.add_circle_arc(102, 100, 101, 100)
geom.add_circle_arc(101, 100, 102, 101)
# 900,920 is top of bottom hole
geom.add_circle_arc(901, 999, 900, 900)
geom.add_circle_arc(900, 999, 901, 901)

geom.addCurveLoop([900, 901], 2)
geom.addCurveLoop([100, 101], 3)
# Outer lines before sharp y/n
geom.addLine(2, 3, 2)
geom.addLine(3, 4, 3)
geom.addLine(4, 5, 4)
geom.addLine(5, 6, 5)
geom.addLine(6, 7, 6)
geom.addLine(7, 8, 7)
geom.addLine(8, 9, 8)

# Lines 1,2 and 1,9 depending if sharp
if Sharp:
    geom.addPoint(0, 0, 0, meshsize, 1)
    geom.addLine(1, 2, 1)
    geom.addLine(1, 9, 9)
    geom.addCurveLoop([1, 2, 3, 4, 5, 6, 7, 8, 9], 1)
else:
    geom.addPoint(-w * 0.02886751345, 0, 0, meshsize, 1)
    geom.add_circle_arc(2, 1, 9, 1)
    geom.addCurveLoop([1, 2, 3, 4, 5, 6, 7, 8], 1)

geom.addPlaneSurface([1, 2, 3], 1)
geom.synchronize()
Vol = geom.extrude([(2, 1)], 0, 0, w / 2, numElements=[12])
geom.synchronize()
# %%
# find all surfaces in the mesh
surfaces = gmsh.model.getEntities(2)
# %%
# from surfaces look for the surface in the bounding box given by xmin,xmax,ymin,ymax
# and add it to the physical group


# %%
gmsh.model.addPhysicalGroup(3, [1], 1)
gmsh.model.setPhysicalName(3, 1, "CT")
gmsh.model.addPhysicalGroup(2, [12], 2)
gmsh.model.setPhysicalName(2, 2, "upper_hole_top_half")
gmsh.model.addPhysicalGroup(2, [10], 3)
gmsh.model.setPhysicalName(2, 3, "lower_hole_top_half")

geom.synchronize()
gmsh.model.mesh.generate(MeshDim)
gmsh.fltk.run()
# %%
# write the model to geo file
gmsh.write("compact_tension.geo_unrolled")
gmsh.model.mesh.generate(MeshDim)  # Generate the mesh, change to 3 for 3D.
gmsh.write("compact_tension.msh")  # Write the mesh to a .msh file

# if '-nopopup' not in sys.argv:
#     gmsh.fltk.run()
gmsh.finalize()

# Changing mesh to exodus format
# mesh = meshio.read('compact_tension.msh')
# meshio.write('compact_tension.e', mesh, file_format='exodus')

# compact_tension()

# %%
