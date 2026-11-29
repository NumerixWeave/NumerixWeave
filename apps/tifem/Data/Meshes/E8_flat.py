# %%
import gmsh
import numpy as np


def make_E8_Flat(
    params,
    lc_max,
    lc_gauge,
    model_name="dogbone",
    mesh_algo=8,
    sync=True,
    output_formats=None,
):
    """
    Build a 2D/3D ASTM E8/E8M-style flat tensile specimen using Gmsh OCC.

    Args:
        params: Dictionary with geometry parameters
        lc_max: Maximum element size (grip sections)
        lc_gauge: Target element size (gauge section)
        model_name: Output file name prefix
        mesh_algo: Mesh algorithm (8=DelQuad recommended for quads)
        sync: Generate mesh (True) or geometry only (False)
        output_formats: List of formats ['msh', 'vtk', 'inp'] or None for defaults

    Physical groups created:
        - "Specimen" (3D volume or 2D surface)
        - "LeftGrip" (surface for left boundary condition)
        - "RightGrip" (surface for right boundary condition)
    """
    if output_formats is None:
        output_formats = ["msh", "vtk"] if sync else []

    # --- unpack with validation ---
    W = params.get("W", 6.0)
    T = params.get("T", 3.0)
    R = params.get("R", 6.0)
    L = params.get("L", 100.0)
    A = params.get("A", 32.0)
    B = params.get("B", 30.0)
    C = params.get("C", 10.0)

    if W >= C:
        raise ValueError(f"Gauge width W={W} must be < grip width C={C}")
    if A >= L:
        raise ValueError(f"Reduced section length A={A} must be < overall length L={L}")
    if 2 * R > (C - W):
        print(f"Warning: Fillet radius R={R} may be too large for transition")

    try:
        gmsh.initialize()
        gmsh.model.add(model_name)

        # meshing options for quads/hex
        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", lc_gauge / 5)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", lc_max)
        gmsh.option.setNumber("Mesh.Algorithm", mesh_algo)
        # 1: MeshAdapt, 2: Automatic, 3: Initial mesh only, 5: Delaunay, 6: Frontal-Delaunay, 7: BAMG, 8: Frontal-Delaunay for Quads, 9: Packing of Parallelograms, 11: Quasi-structured Quad
        gmsh.option.setNumber("Mesh.RecombineAll", 1)
        gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 1)  # Blossom
        # 0: simple, 1: blossom, 2: simple full-quad, 3: blossom full-quad
        gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 1)  # All quads
        # 0: none, 1: all quadrangles, 2: all hexahedra, 3: barycentric
        gmsh.option.setNumber("Mesh.Algorithm3D", 4)  # 3D DelQuad
        # 1: Delaunay, 3: Initial mesh only, 4: Frontal, 7: MMG3D, 9: R-tree, 10: HXT
        gmsh.option.setNumber("Mesh.ElementOrder", 2)
        gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 1)  # serendipity
        # Improve quad quality
        gmsh.option.setNumber("Mesh.Smoothing", 5)  # Smoothing iterations
        gmsh.option.setNumber("Mesh.ElementOrder", 1)  # Linear elements

        occ = gmsh.model.occ

        # Coordinate references
        xL, xR = -L / 2.0, +L / 2.0
        xL_sh, xR_sh = -A / 2.0, +A / 2.0
        yTopGrip, yBotGrip = +C / 2.0, -C / 2.0
        yTopG, yBotG = +W / 2.0, -W / 2.0

        # Create points
        p1 = occ.addPoint(xL, yTopGrip, 0, lc_max)
        p2 = occ.addPoint(xL + B, yTopGrip, 0, lc_max)
        p3 = occ.addPoint(xL_sh, yTopG, 0, lc_gauge)
        p4 = occ.addPoint(xR_sh, yTopG, 0, lc_gauge)
        p5 = occ.addPoint(xR - B, yTopGrip, 0, lc_max)
        p6 = occ.addPoint(xR, yTopGrip, 0, lc_max)
        p7 = occ.addPoint(xR, yBotGrip, 0, lc_max)
        p8 = occ.addPoint(xR - B, yBotGrip, 0, lc_max)
        p9 = occ.addPoint(xR_sh, yBotG, 0, lc_gauge)
        p10 = occ.addPoint(xL_sh, yBotG, 0, lc_gauge)
        p11 = occ.addPoint(xL + B, yBotGrip, 0, lc_max)
        p12 = occ.addPoint(xL, yBotGrip, 0, lc_max)

        def get_arc_centerpoint(x1, y1, x2, y2, R):
            mid_x, mid_y = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            dx, dy = (x2 - x1), (y2 - y1)
            q = np.hypot(dx, dy)
            if q > 2 * R:
                raise ValueError(f"Points too far ({q:.3f}) for R={R}")
            if q == 0:
                raise ValueError("Points are identical")
            d = np.sqrt(R**2 - (q / 2) ** 2)
            dxn, dyn = dx / q, dy / q
            px, py = -dyn, dxn
            return (mid_x + d * px, mid_y + d * py), (mid_x - d * px, mid_y - d * py)

        # fillet centers
        cTL1, cTL2 = get_arc_centerpoint(xL + B, yTopGrip, xL_sh, yTopG, R)
        centerTL = occ.addPoint(*(cTL1 if cTL1[0] > cTL2[0] else cTL2), 0, lc_max)

        cTR1, cTR2 = get_arc_centerpoint(xR_sh, yTopG, xR - B, yTopGrip, R)
        centerTR = occ.addPoint(*(cTR1 if cTR1[0] < cTR2[0] else cTR2), 0, lc_max)

        cBR1, cBR2 = get_arc_centerpoint(xR - B, yBotGrip, xR_sh, yBotG, R)
        centerBR = occ.addPoint(*(cBR1 if cBR1[0] < cBR2[0] else cBR2), 0, lc_max)

        cBL1, cBL2 = get_arc_centerpoint(xL_sh, yBotG, xL + B, yBotGrip, R)
        centerBL = occ.addPoint(*(cBL1 if cBL1[0] > cBL2[0] else cBL2), 0, lc_max)

        # lines and arcs
        l1 = occ.addLine(p1, p2)
        c1 = occ.addCircleArc(p2, centerTL, p3)
        l2 = occ.addLine(p3, p4)
        c2 = occ.addCircleArc(p4, centerTR, p5)
        l3 = occ.addLine(p5, p6)
        l4 = occ.addLine(p6, p7)
        c3 = occ.addCircleArc(p8, centerBR, p9)
        l5 = occ.addLine(p7, p8)
        l6 = occ.addLine(p9, p10)
        c4 = occ.addCircleArc(p10, centerBL, p11)
        l7 = occ.addLine(p11, p12)
        l8 = occ.addLine(p12, p1)

        occ.synchronize()
        occ.removeAllDuplicates()
        occ.synchronize()

        # surface
        loop = occ.addCurveLoop([l1, c1, l2, c2, l3, l4, l5, c3, l6, c4, l7, l8])
        surf = occ.addPlaneSurface([loop])
        occ.synchronize()

        gmsh.model.mesh.setRecombine(2, surf)

        # Refined mesh field over gauge section with smooth transition
        # margin = max(R, lc_max)

        xmin, xmax = xL_sh, xR_sh
        ymin, ymax = yBotGrip, yTopGrip
        print(f"Refined mesh box: x[{xmin}, {xmax}], y[{ymin}, {ymax}]")

        # xmin, xmax = xL_sh - margin, xR_sh + margin
        # ymin, ymax = yBotG - margin, yTopG + margin

        gmsh.model.mesh.field.add("Box", 1)
        gmsh.model.mesh.field.setNumber(1, "VIn", lc_gauge)
        gmsh.model.mesh.field.setNumber(1, "VOut", lc_max)
        gmsh.model.mesh.field.setNumber(1, "XMin", xmin)
        gmsh.model.mesh.field.setNumber(1, "XMax", xmax)
        gmsh.model.mesh.field.setNumber(1, "YMin", ymin)
        gmsh.model.mesh.field.setNumber(1, "YMax", ymax)
        if T > 0:
            gmsh.model.mesh.field.setNumber(1, "ZMin", 0.0)
            gmsh.model.mesh.field.setNumber(1, "ZMax", T)
        gmsh.model.mesh.field.setNumber(1, "Thickness", R)
        gmsh.model.mesh.field.setAsBackgroundMesh(1)
        # gmsh.write(f"{model_name}2D.geo_unrolled")
        # gmsh.fltk.run()
        # Extrude to 3D if thickness is given
        if T > 0:
            nz = max(1, round(T / lc_gauge))
            occ.synchronize()

            extruded = occ.extrude([(2, surf)], 0, 0, T, numElements=[nz], recombine=True)
            occ.synchronize()

            volume_id = None
            all_surfaces = []

            for dim_tag in extruded:
                dim, tag = dim_tag
                if dim == 3:  # Volume
                    volume_id = tag
                elif dim == 2:  # Surface
                    all_surfaces.append(tag)

            if volume_id:
                boundary = gmsh.model.getBoundary([(3, volume_id)], oriented=False)
                all_surfaces = [tag for dim, tag in boundary if dim == 2]

            # Identify grip surfaces by their geometric location

            left_grip_surfaces = []
            right_grip_surfaces = []
            other_surfaces = []
            tolerance = 1e-6

            for surf_tag in all_surfaces:
                cog = gmsh.model.occ.getCenterOfMass(2, surf_tag)
                x_cog = cog[0]

                if x_cog <= (xL + B + tolerance):
                    left_grip_surfaces.append(surf_tag)

                elif x_cog >= (xR - B - tolerance):
                    right_grip_surfaces.append(surf_tag)
                else:
                    other_surfaces.append(surf_tag)

            # Alternative method: find surfaces at the extreme ends
            # This is more precise for the grip end faces
            left_end_surfaces = []
            right_end_surfaces = []

            for surf_tag in all_surfaces:
                # Get bounding box of surface
                bbox = gmsh.model.occ.getBoundingBox(2, surf_tag)
                xmin_surf, ymin_surf, zmin_surf = bbox[0], bbox[1], bbox[2]  # noqa: F841 (kept for readability at the call site)
                xmax_surf, ymax_surf, zmax_surf = bbox[3], bbox[4], bbox[5]  # noqa: F841 (kept for readability at the call site)

                # Check if this is a planar surface perpendicular to x-axis
                # (i.e., xmin ≈ xmax, meaning it's a YZ plane)
                is_yz_plane = abs(xmax_surf - xmin_surf) < tolerance

                if is_yz_plane:
                    # Left end face: at x = xL
                    if abs(xmin_surf - xL) < tolerance:
                        left_end_surfaces.append(surf_tag)
                    # Right end face: at x = xR
                    elif abs(xmin_surf - xR) < tolerance:
                        right_end_surfaces.append(surf_tag)

            # Create physical groups
            if volume_id:
                gmsh.model.addPhysicalGroup(3, [volume_id], 1)
                gmsh.model.setPhysicalName(3, 1, "Specimen")
                print(f"- Created volume physical group: Specimen (ID={volume_id})")

            if left_end_surfaces:
                gmsh.model.addPhysicalGroup(2, left_end_surfaces, 10)
                gmsh.model.setPhysicalName(2, 10, "LeftGrip")
                print(f"- Created LeftGrip (end face): {len(left_end_surfaces)} surface(s)")

            if right_end_surfaces:
                gmsh.model.addPhysicalGroup(2, right_end_surfaces, 11)
                gmsh.model.setPhysicalName(2, 11, "RightGrip")
                print(f"- Created RightGrip (end face): {len(right_end_surfaces)} surface(s)")

            # Create groups for ALL grip region surfaces (including top, bottom, sides)
            if left_grip_surfaces:
                gmsh.model.addPhysicalGroup(2, left_grip_surfaces, 20)
                gmsh.model.setPhysicalName(2, 20, "LeftGripRegion")
                print(
                    f"- Created LeftGripRegion (all surfaces): {len(left_grip_surfaces)} surface(s)"
                )

            if right_grip_surfaces:
                gmsh.model.addPhysicalGroup(2, right_grip_surfaces, 21)
                gmsh.model.setPhysicalName(2, 21, "RightGripRegion")
                print(
                    f"Created RightGripRegion (all surfaces): {len(right_grip_surfaces)} surface(s)"
                )

            # Optional: gauge region surfaces
            if other_surfaces:
                gmsh.model.addPhysicalGroup(2, other_surfaces, 30)
                gmsh.model.setPhysicalName(2, 30, "SomeRegion")
                print(f"Created SomeRegion: {len(other_surfaces)} surface(s)")

        else:
            # For 2D case: identify edges at the grips
            occ.synchronize()

            # Get all curves (edges) of the surface
            boundary = gmsh.model.getBoundary([(2, surf)], oriented=False)
            all_curves = [tag for dim, tag in boundary if dim == 1]

            left_grip_curves = []
            right_grip_curves = []

            for curve_tag in all_curves:
                bbox = gmsh.model.occ.getBoundingBox(1, curve_tag)
                xmin_curve, xmax_curve = bbox[0], bbox[3]

                # Left grip edge
                if abs(xmin_curve - xL) < 1e-6 and abs(xmax_curve - xL) < 1e-6:
                    left_grip_curves.append(curve_tag)
                # Right grip edge
                elif abs(xmin_curve - xR) < 1e-6 and abs(xmax_curve - xR) < 1e-6:
                    right_grip_curves.append(curve_tag)

            # Create physical groups for 2D
            gmsh.model.addPhysicalGroup(2, [surf], 1)
            gmsh.model.setPhysicalName(2, 1, "Specimen")

            if left_grip_curves:
                gmsh.model.addPhysicalGroup(1, left_grip_curves, 10)
                gmsh.model.setPhysicalName(1, 10, "LeftGrip")
                print("- Created left grip edge (2D)")

            if right_grip_curves:
                gmsh.model.addPhysicalGroup(1, right_grip_curves, 11)
                gmsh.model.setPhysicalName(1, 11, "RightGrip")
                print("- Created right grip edge (2D)")

        # Generate mesh
        if sync:
            dimension = 3 if T > 0 else 2
            gmsh.model.mesh.generate(dimension)
            print(f"Mesh generated ({dimension}D)")

        # Write output files
        gmsh.write(f"{model_name}.geo_unrolled")

        if sync:
            for fmt in output_formats:
                try:
                    gmsh.write(f"{model_name}.{fmt}")
                    print(f"- Wrote {model_name}.{fmt}")
                except Exception as e:
                    print(f"⚠ Could not write {fmt}: {e}")

        return True

    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback

        traceback.print_exc()
        return False
    finally:
        gmsh.finalize()


# Example usage with different configurations
if __name__ == "__main__":
    # Standard ASTM E8 specimen
    params_standard = {
        "G": 25.0,  # Gauge length
        "W": 6.0,  # Width of reduced section
        "T": 3.0,  # Thickness
        "R": 6.0,  # Fillet radius
        "L": 100.0,  # Overall length
        "A": 32.0,  # Length of reduced section
        "B": 30.0,  # Length of grip section
        "C": 10.0,  # Width of grip section
    }

    # Create 3D hex mesh
    success = make_E8_Flat(
        params_standard,
        lc_max=1.0,
        lc_gauge=0.25,
        model_name="dogbone_3d",
        mesh_algo=8,
        sync=True,
        output_formats=["msh", "vtk", "inp"],  # Multiple formats
    )
    # %%
    # Create 2D quad mesh
    params_2d = params_standard.copy()
    params_2d["T"] = 0  # No thickness = 2D

    success = make_E8_Flat(params_2d, lc_max=1.0, lc_gauge=0.25, model_name="dogbone_2d", sync=True)
    # %%
