# %%
import gmsh
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pygmsh

gmsh.initialize()


# %%
def plot_all_polygons_by_verts(polygons_verts, numbered=False):
    _fig, ax = plt.subplots()
    for poly_verts in polygons_verts:
        polygon = patches.Polygon(poly_verts[:, :2], closed=True, fill=None, edgecolor="r")
        ax.add_patch(polygon)
        # for each polygon vertice add a text label with its index
        if numbered:
            for i, vert in enumerate(poly_verts):
                sig_x = 1 if vert[0] > 0 else -1
                sig_y = 1 if vert[1] > 0 else -1
                offset_x = 3 * sig_x
                offset_y = 3 * sig_y
                ax.text(
                    vert[0] + offset_x,
                    vert[1] + offset_y,
                    str(i),
                    fontsize=12,
                    color="blue",
                )
    ax.set_xlim(-60, 60)
    ax.set_ylim(-10, 110)
    ax.set_aspect("equal", adjustable="box")
    plt.show()


# %%
w = 50
N = 30
a_crack = 0.9 * w
el_min = 0.1  # w/100
el_max = 2  # 2.5%w/10
Theta = 60  # angle of the crack notch with respect to the horizontal in degrees
# we want to set the notch width such that the line that defines the notch tip triangle has a length equal to el_min
# the length of this line is given by np.sqrt(Wnotch**2 +np.tan(np.deg2rad(Theta))**2*Wnotch**2) =>
#  el_min = Wnotch*np.sqrt(1+np.tan(np.deg2rad(Theta))**2)
# so Wnotch = el_min/np.sqrt(1+np.tan(np.deg2rad(Theta))**2)
tan_theta = np.tan(np.deg2rad(Theta))
Wnotch = 2.5 * el_min / np.sqrt(1 + tan_theta**2)

"""
we need the edge length of the notch tip triangle, we know that the crack tip is at [0,a_crack]
we also now that the notch width is 2*Wnotch, therefore the edge length of the triangle is given by the intersection of the line
x=Wnotch and y=-x*tan(Theta) + a_crack
so we need to find y(Wnotch) = -Wnotch*tan(Theta) + a_crack
"""

yc = -Wnotch * tan_theta + a_crack
xc = Wnotch
# the length of the triangle edge
Lx = 4
Ly = 16


# %%
# define the vertices of the inner and outer boxes and the notch
sample_verts = np.asarray(
    [
        [-Wnotch, 0, 0],
        [-w, 0, 0],
        [-w, 2 * w, 0],
        [w, 2 * w, 0],
        [w, 0, 0],
        [xc, 0, 0],
        [xc, yc, 0],
        [0, a_crack, 0],
        [-xc, yc, 0],
    ]
)

inner_box_verts = np.asarray(
    [
        [-Lx / 2, a_crack, 0],
        [-Lx / 2, a_crack + Ly, 0],
        [0, Ly + a_crack, 0],
        [Lx / 2, a_crack + Ly, 0],
        [Lx / 2, a_crack, 0],
        [0, a_crack, 0],
    ]
)
# we add a rectangle around the inner box to help with the meshing
# it will start at vert 8 of the sample and end at vert 6 of the sample
dl = np.abs(sample_verts[8][1] - sample_verts[7][1])
helper_box = np.asarray(
    [
        sample_verts[7],
        sample_verts[8],
        [inner_box_verts[1][0] - dl, sample_verts[8][1], 0],
        [inner_box_verts[1][0] - dl, inner_box_verts[1][1] + dl, 0],
        inner_box_verts[3] + np.asarray([dl, dl, 0]),
        inner_box_verts[4] + np.asarray([dl, -dl, 0]),
        sample_verts[6],
    ]
)
# we now dfine the set of polygons which combine to make the sample such that it can be meshed as structured
# the inner box is divided to 2 parts otherwise the notch pint will prevent transfinite declaration
inner_box_left = inner_box_verts[[0, 1, 2, 5]]
inner_box_right = inner_box_verts[[5, 2, 3, 4]]
plot_all_polygons_by_verts([helper_box], numbered=True)
# find the distance between vert 7 and 8 of helper box

# %%
# next we connect each vertice of the inner box to the corresponding vertice of the outer box
# the left top and right sides are simple so we start with them
trapezoid_left = np.asarray([helper_box[3], sample_verts[2], sample_verts[1], helper_box[2]])
trapezoid_right = np.asarray([helper_box[4], sample_verts[3], sample_verts[4], helper_box[5]])
trapezoid_upper = np.asarray([helper_box[3], sample_verts[2], sample_verts[3], helper_box[4]])
# intermdiate plot to see we are ok
plot_all_polygons_by_verts(
    [
        sample_verts,
        trapezoid_upper,
        trapezoid_right,
        trapezoid_left,
        inner_box_left,
        inner_box_right,
        helper_box,
    ]
)
# %%
# Now we go for the bottom left and bottom right trapezoids
trapezoid_bottom_left = np.asarray([helper_box[1], helper_box[2], sample_verts[1], sample_verts[0]])
trapezoid_bottom_right = np.asarray(
    [helper_box[6], helper_box[5], sample_verts[4], sample_verts[5]]
)
# final plot to see we are ok
plot_all_polygons_by_verts(
    [
        helper_box,
        trapezoid_upper,
        trapezoid_right,
        trapezoid_left,
        trapezoid_bottom_left,
        trapezoid_bottom_right,
        inner_box_left,
        inner_box_right,
    ],
    numbered=False,
)
# %%
Le = []
Np = []
with pygmsh.occ.Geometry() as geom:
    Surfaces = []
    # create the outer shape
    Fracture_box = geom.add_polygon(sample_verts)
    # we start by creating the inner box rectangle where the microstructure will be placed
    micro_box_L = geom.add_polygon(inner_box_left)
    micro_box_R = geom.add_polygon(inner_box_right)
    Surfaces.append(micro_box_L)
    Surfaces.append(micro_box_R)
    # next the helper box
    helper = geom.add_polygon(helper_box)
    Surfaces.append(helper)
    # and now the trapezoids
    trapezoid_L = geom.add_polygon(trapezoid_left)
    trapezoid_R = geom.add_polygon(trapezoid_right)
    trapezoid_U = geom.add_polygon(trapezoid_upper)
    trapezoid_BL = geom.add_polygon(trapezoid_bottom_left)
    trapezoid_BR = geom.add_polygon(trapezoid_bottom_right)
    Surfaces.extend([trapezoid_L, trapezoid_R, trapezoid_U, trapezoid_BL, trapezoid_BR])
    geom.synchronize()
    # we now fragment everything together to avoid overlapping lines and surfaces
    All_geo = gmsh.model.occ.fragment(
        Fracture_box.dim_tags, [shape.dim_tags[0] for shape in Surfaces]
    )
    geom.synchronize()
    # outer_geo = gmsh.model.occ.fuse(outer_shapes[0], [shape for shape in outer_shapes[1:]])
    geom.synchronize()
    # xmin = inner_box_verts[:,0].min(); xmax = inner_box_verts[:,0].max()
    # ymin = inner_box_verts[:,1].min(); ymax = inner_box_verts[:,1].max()
    xmin = helper_box[:, 0].min()
    xmax = helper_box[:, 0].max()
    ymin = helper_box[:, 1].min()
    ymax = helper_box[:, 1].max()
    gmsh.model.mesh.field.add("Box", 1)
    gmsh.model.mesh.field.setNumber(1, "VIn", el_min)
    gmsh.model.mesh.field.setNumber(1, "VOut", el_max)
    gmsh.model.mesh.field.setNumber(1, "XMin", xmin)
    gmsh.model.mesh.field.setNumber(1, "XMax", xmax)
    gmsh.model.mesh.field.setNumber(1, "YMin", ymin)
    gmsh.model.mesh.field.setNumber(1, "YMax", ymax)
    gmsh.model.mesh.field.setNumber(1, "Thickness", 20)
    geom.synchronize()
    gmsh.model.mesh.field.setAsBackgroundMesh(1)
    geom.synchronize()
    gmsh.option.setNumber("Mesh.Algorithm", 8)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMin", el_min)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", el_max)
    # Mesh.RecombinationAlgorithm 0: simple, 1: blossom, 2: simple full-quad, 3: blossom full-quad
    gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 0)
    # # Mesh settings for 20-node serendipity hexes in MSH v2.2
    gmsh.option.setNumber("Mesh.ElementOrder", 2)  # second order
    gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 1)  # serendipity (no internal bubble nodes)
    gmsh.option.setNumber("Mesh.RecombineAll", 1)  # in case something slips
    # gmsh.option.setNumber("Mesh.SaveAll", 0)                 # write only physical groups if they exist
    gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)  # .msh v2.2

    geom.synchronize()
    # set all surfaces as transfinite
    # for line in gmsh.model.getEntities(1):
    #     #we first check if the line is diagonal by checking that the two points that define it are not aligned either in x or y
    #     pts_id = gmsh.model.getBoundary([line])
    #     pt0=gmsh.model.getValue(pts_id[0][0],pts_id[0][1],[])
    #     pt1=gmsh.model.getValue(pts_id[1][0],pts_id[1][1],[])
    #     pts = [pt0,pt1]
    #     if not (math.isclose(pts[0][0],pts[1][0]) or math.isclose(pts[0][1],pts[1][1])):
    #         #diagonal line
    #         length = np.sqrt((pts[1][0]-pts[0][0])**2+(pts[1][1]-pts[0][1])**2)
    #         Le.append(length)
    #         n_elements = np.ceil(max(1,length*(np.mean(el_max//el_min)))).astype(int)

    #         gmsh.model.mesh.setTransfiniteCurve(line[1], n_elements+1)
    #         Np.append(n_elements+1)
    geom.synchronize()
    # now we mesh in 2d
    # print the geo file
    geom.save_geometry("ModeI_box.geo_unrolled")
    gmsh.model.mesh.generate(2)
    geom.synchronize()
    gmsh.write("Itest.msh")
    gmsh.write("Itest.vtk")
    gmsh.write("Itest.inp")

# %%
