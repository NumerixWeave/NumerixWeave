"""Meshes of 6-node wedges for tests, and writers of the four file formats tifem reads them from.

Wedges are listed in the Abaqus order (``C3D6``): the base triangle counter-clockwise seen from
the top triangle, then the top triangle in the same order. The writers are written by hand from
the format descriptions, not with meshio, so a test can check what meshio hands over:
``.inp`` and ``.msh`` (Gmsh 2.2 and 4.1 prisms) keep the Abaqus order, ``.vtk`` and ``.vtu``
write the order of VTK before 9.7, whose base triangle runs the other way round
(``REVERSED_BASE``). VTK 9.7 turned its wedge round to the Abaqus order; a file carries no mark
of which one it was written in (``VTK_ORDERS``).

Every geometry here is built from a structured grid of bricks, each split into two wedges by
the diagonal of its ``(x, y)`` face, so the same nodes also give a HEX8 mesh (``hex_grid``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

#: The Abaqus positions of a wedge with its base triangle the other way round.
REVERSED_BASE = (0, 2, 1, 3, 5, 4)
#: ``VTK_ORDERS[version][i]``: the Abaqus position of the node at VTK position ``i``. Before
#: VTK 9.7 the base triangle runs clockwise seen from the top one (VTK gives such a wedge a
#: positive volume and outward faces); from VTK 9.7 it runs counter-clockwise, as in Abaqus.
VTK_ORDERS = {"VTK before 9.7": REVERSED_BASE, "VTK 9.7": (0, 1, 2, 3, 4, 5)}


def _labels(nx, ny, nz):
    return np.array(
        [(i, j, k) for k in range(nz + 1) for j in range(ny + 1) for i in range(nx + 1)], float
    )


def _number(nx, ny):
    return lambda i, j, k: i + (nx + 1) * (j + (ny + 1) * k)


def wedge_grid(nx, ny, nz, *, size=(1.0, 1.0, 1.0), h=None, transform=None, perturb=0.0, seed=0):
    """``(nodes, wedges, labels)`` of ``nx * ny * nz`` bricks split into ``2 nx ny nz`` wedges.

    ``size`` is the extent of the block, or ``h`` the edge of every brick. ``transform`` maps
    the node array ``(n, 3)`` before ``perturb``, which moves every node by up to ``perturb``
    times the smallest brick edge. ``labels[n]`` are the grid indices ``(i, j, k)`` of node
    ``n``. Wedge ``2 b`` and ``2 b + 1`` come from brick ``b`` (bricks ``i`` fastest).
    """
    labels = _labels(nx, ny, nz)
    step = np.full(3, float(h)) if h is not None else np.asarray(size, float) / (nx, ny, nz)
    nodes = labels * step
    if transform is not None:
        nodes = np.asarray(transform(nodes), float)
    if perturb:
        rng = np.random.default_rng(seed)
        nodes = nodes + rng.uniform(-perturb, perturb, nodes.shape) * step.min()
    n = _number(nx, ny)
    wedges = []
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                p = [n(i, j, k), n(i + 1, j, k), n(i + 1, j + 1, k), n(i, j + 1, k)]
                q = [n(i, j, k + 1), n(i + 1, j, k + 1), n(i + 1, j + 1, k + 1), n(i, j + 1, k + 1)]
                wedges.append([p[0], p[1], p[2], q[0], q[1], q[2]])
                wedges.append([p[0], p[2], p[3], q[0], q[2], q[3]])
    return nodes, np.array(wedges, dtype=np.int64), labels.astype(int)


def hex_grid(nx, ny, nz, **kwargs):
    """``(nodes, hexes, labels)``: the bricks of ``wedge_grid`` with the same nodes, VTK order."""
    nodes, _, labels = wedge_grid(nx, ny, nz, **kwargs)
    n = _number(nx, ny)
    corners = [
        (0, 0, 0),
        (1, 0, 0),
        (1, 1, 0),
        (0, 1, 0),
        (0, 0, 1),
        (1, 0, 1),
        (1, 1, 1),
        (0, 1, 1),
    ]
    hexes = [
        [n(i + a, j + b, k + c) for a, b, c in corners]
        for k in range(nz)
        for j in range(ny)
        for i in range(nx)
    ]
    return nodes, np.array(hexes, dtype=np.int64), labels


def _product_rule(n_points):
    """``[(xi, eta, zeta, weight)]``: Gauss in ``zeta`` times a collapsed-square rule on the
    triangle, exact to degree ``2 n_points - 2`` on the triangle."""
    g, gw = np.polynomial.legendre.leggauss(n_points)
    rule = []
    for a, wa in zip(g, gw, strict=True):
        for b, wb in zip(g, gw, strict=True):
            s, t = (1 + a) / 2, (1 + b) / 2
            for zeta, wz in zip(g, gw, strict=True):
                rule.append((s * (1 - t), t, zeta, wa * wb * (1 - t) / 4.0 * wz))
    return rule


def volume(nodes, wedges, n_points=6):
    """Volume of each wedge, by an independent product rule (Gauss in ``zeta``, a degree-7
    collapsed-square rule on the triangle), exact for the polynomial ``det J`` of a wedge.
    Negative for a wedge whose base runs clockwise seen from its top."""
    x = np.asarray(nodes, float)[np.asarray(wedges)]
    out = np.zeros(len(wedges))
    for xi, eta, zeta, weight in _product_rule(n_points):
        out += weight * np.linalg.det(jacobian(x, xi, eta, zeta))
    return out


def volume_average(nodes, wedges, field, n_points=6):
    """``int f dV / int dV`` over each wedge of a function ``field`` of the positions
    ``[..., 3]``, by the rule of :func:`volume`."""
    x = np.asarray(nodes, float)[np.asarray(wedges)]
    total, weighted = np.zeros(len(wedges)), 0.0
    for xi, eta, zeta, weight in _product_rule(n_points):
        N, _ = shape(xi, eta, zeta)
        dV = weight * np.abs(np.linalg.det(jacobian(x, xi, eta, zeta)))
        total = total + dV
        weighted = weighted + dV[:, None] * np.atleast_1d(
            field(np.einsum("a,eai->ei", N, x))
        ).reshape(len(x), -1)
    return weighted / total[:, None]


def shape(xi, eta, zeta):
    """``N[a]`` and ``dN[a][k]`` of the linear wedge, Abaqus order, written out by hand."""
    L = np.array([1.0 - xi - eta, xi, eta])
    dL = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
    lo, hi = (1.0 - zeta) / 2.0, (1.0 + zeta) / 2.0
    N = np.concatenate([L * lo, L * hi])
    dN = np.zeros((6, 3))
    dN[:3, :2], dN[3:, :2] = dL * lo, dL * hi
    dN[:3, 2], dN[3:, 2] = -L / 2.0, L / 2.0
    return N, dN


def jacobian(x, xi, eta, zeta):
    """``J[e][i][k] = dx_i / dxi_k`` of the wedges ``x`` ``[e][a][i]`` at one point."""
    _, dN = shape(xi, eta, zeta)
    return np.einsum("eai,ak->eik", x, dN)


_G = 1.0 / np.sqrt(3.0)
#: The 6-point rule of the wedge, (xi, eta) at (1/6, 1/6), (2/3, 1/6), (1/6, 2/3) and
#: zeta = -+1/sqrt(3), each of weight 1/6.
POINTS = [(a, b, z) for z in (-_G, _G) for a, b in ((1 / 6, 1 / 6), (2 / 3, 1 / 6), (1 / 6, 2 / 3))]


def exact_frequency_sq(nodes, wedges, lame, mu, rho=1.0):
    """``omega_max^2`` of the free mesh with the HRZ-lumped mass, by a dense assembly."""
    n = len(nodes)
    K, M = np.zeros((3 * n, 3 * n)), np.zeros(3 * n)
    D = np.zeros((6, 6))
    D[:3, :3] = lame
    D[range(3), range(3)] += 2 * mu
    D[range(3, 6), range(3, 6)] = mu
    for w in wedges:
        x = nodes[w]
        Ke, me, volume = np.zeros((18, 18)), np.zeros(6), 0.0
        for p in POINTS:
            N, dN = shape(*p)
            J = x.T @ dN
            weight = np.linalg.det(J) / 6.0
            grad = dN @ np.linalg.inv(J)
            B = np.zeros((6, 18))
            for a, (gx, gy, gz) in enumerate(grad):
                B[:, 3 * a : 3 * a + 3] = [[gx, 0, 0], [0, gy, 0], [0, 0, gz],
                                           [gy, gx, 0], [gz, 0, gx], [0, gz, gy]]  # fmt: skip
            Ke += weight * B.T @ D @ B
            me += weight * rho * N * N
            volume += weight * rho
        me *= volume / me.sum()
        dofs = (3 * np.asarray(w)[:, None] + np.arange(3)).reshape(-1)
        K[np.ix_(dofs, dofs)] += Ke
        M[dofs] += np.repeat(me, 3)
    scale = 1.0 / np.sqrt(M)
    return float(np.linalg.eigvalsh(K * scale[:, None] * scale[None, :])[-1])


# -- writers ------------------------------------------------------------------------------


def _ids(values):
    values = [str(int(v) + 1) for v in values]
    return [", ".join(values[i : i + 12]) for i in range(0, len(values), 12)]


def write_inp(path, nodes, wedges, *, nsets=None, elsets=None, surfaces=None, node_ids=None):
    """Abaqus input: ``*NODE``, ``*ELEMENT, TYPE=C3D6`` in Abaqus order, the region element set
    ``0`` (all elements), ``nsets`` and ``elsets`` by name, and ``surfaces``, named lists of
    face node lists written as ``S3`` / ``S4`` elements and an element set of them. ``node_ids`` relabels the nodes in
    the file (default 1..n) to check that labels are not taken for positions."""
    nodes = np.asarray(nodes, float)
    labels = np.arange(1, len(nodes) + 1) if node_ids is None else np.asarray(node_ids)
    lines = ["*NODE"] + [
        f"{int(labels[i])}, {x!r}, {y!r}, {z!r}" for i, (x, y, z) in enumerate(nodes.tolist())
    ]
    lines.append("*ELEMENT, TYPE=C3D6")
    lines += [
        f"{e + 1}, " + ", ".join(str(int(labels[a])) for a in conn)
        for e, conn in enumerate(np.asarray(wedges))
    ]
    lines += ["*ELSET, ELSET=0", *_ids(range(len(wedges)))]
    for name, ids in (elsets or {}).items():
        lines += [f"*ELSET, ELSET={name}", *_ids(ids)]
    for name, ids in (nsets or {}).items():
        lines += [f"*NSET, NSET={name}", *[", ".join(str(int(labels[i])) for i in ids)]]
    # Face elements first, then their sets as *ELSET blocks: meshio 5.3 gives the wrong
    # members to an ELSET named on the *ELEMENT line itself.
    face_id = len(wedges)
    members = {}
    for name, faces in (surfaces or {}).items():
        for kind, size in (("S3", 3), ("S4", 4)):
            chosen = [f for f in faces if len(f) == size]
            if not chosen:
                continue
            lines.append(f"*ELEMENT, TYPE={kind}")
            for f in chosen:
                lines.append(f"{face_id + 1}, " + ", ".join(str(int(labels[a])) for a in f))
                members.setdefault(name, []).append(face_id)
                face_id += 1
    for name, ids in members.items():
        lines += [f"*ELSET, ELSET={name}", *_ids(ids)]
    Path(path).write_text("\n".join(lines) + "\n")
    return Path(path)


def write_msh(path, nodes, cells, *, version="2.2", physical=1, names=True, bounding=0,
              gmsh_type=6, faces=(), face_physical=1, face_names=None):  # fmt: skip
    """Gmsh ASCII mesh of volume cells of Gmsh type ``gmsh_type`` (6: prism, in Gmsh's order,
    which is Abaqus's; 5: hexahedron, VTK's order).

    ``physical`` is the physical volume of every cell, or one per cell. ``names`` writes a
    ``$PhysicalNames`` entry for each group: its tag as its name (True), the name given in a
    ``{tag: name}`` mapping, or no section at all (False). In version 4.1 the cells of each
    group form a volume entity of their own, bounded by ``bounding`` surface entities, as Gmsh
    writes them (meshio hands them over as a cell set ``gmsh:bounding_entities``).

    ``faces`` are triangles and quadrilaterals (node lists), written after the volume cells,
    in physical surface groups: ``face_physical``, one tag for all or one per face, named by
    ``face_names`` (``{tag: name}``) or left without a name. In version 4.1 the faces of each
    group form a surface entity of their own, numbered after the ``bounding`` ones.
    """
    nodes = np.asarray(nodes, float)
    cells = np.asarray(cells)
    n = len(nodes)
    tags = np.broadcast_to(np.asarray(physical, dtype=int), (len(cells),))
    groups = sorted(set(tags.tolist()))
    face_tags = np.broadcast_to(np.asarray(face_physical, dtype=int), (len(faces),)).tolist()
    face_groups = sorted(set(face_tags))
    face_type = {3: 2, 4: 3}  # Gmsh element types of the triangle and the quadrilateral
    if names is True:
        names = {t: str(t) for t in groups}
    entries = [f'3 {t} "{name}"' for t, name in (names or {}).items()]
    entries += [f'2 {t} "{name}"' for t, name in (face_names or {}).items()]
    lines = ["$MeshFormat", f"{version} 0 8", "$EndMeshFormat"]
    if entries:
        lines += ["$PhysicalNames", str(len(entries)), *entries, "$EndPhysicalNames"]
    count = len(cells) + len(faces)
    if version == "2.2":
        lines += ["$Nodes", str(n)]
        lines += [f"{i + 1} {x!r} {y!r} {z!r}" for i, (x, y, z) in enumerate(nodes.tolist())]
        lines += ["$EndNodes", "$Elements", str(count)]
        lines += [
            f"{e + 1} {gmsh_type} 2 {t} 1 " + " ".join(str(int(a) + 1) for a in conn)
            for e, (t, conn) in enumerate(zip(tags.tolist(), cells, strict=True))
        ]
        lines += [
            f"{len(cells) + f + 1} {face_type[len(face)]} 2 {t} {t} "
            + " ".join(str(int(a) + 1) for a in face)
            for f, (t, face) in enumerate(zip(face_tags, faces, strict=True))
        ]
        lines.append("$EndElements")
    elif version == "4.1":
        lo, hi = nodes.min(axis=0).tolist(), nodes.max(axis=0).tolist()
        box = " ".join(repr(v) for v in lo + hi)
        surfaces = " ".join(str(b + 1) for b in range(bounding))
        lines += ["$Entities", f"0 0 {len(face_groups)} {len(groups)}"]
        lines += [f"{bounding + k + 1} {box} 1 {t} 0" for k, t in enumerate(face_groups)]
        lines += [
            f"{k + 1} {box} 1 {t} {bounding}" + (f" {surfaces}" if bounding else "")
            for k, t in enumerate(groups)
        ]
        blocks = []
        for k, t in enumerate(groups):
            members = np.flatnonzero(tags == t)
            blocks.append([f"3 {k + 1} {gmsh_type} {len(members)}"])
            blocks[-1] += [
                f"{e + 1} " + " ".join(str(int(a) + 1) for a in cells[e]) for e in members
            ]
        number = len(cells)
        for k, t in enumerate(face_groups):
            for size, kind in face_type.items():
                chosen = [
                    f
                    for f, tag in zip(faces, face_tags, strict=True)
                    if tag == t and len(f) == size
                ]
                if chosen:
                    blocks.append([f"2 {bounding + k + 1} {kind} {len(chosen)}"])
                    for face in chosen:
                        number += 1
                        blocks[-1].append(f"{number} " + " ".join(str(int(a) + 1) for a in face))
        lines += ["$EndEntities", "$Nodes", f"1 {n} 1 {n}", f"3 1 0 {n}"]
        lines += [str(i + 1) for i in range(n)]
        lines += [f"{x!r} {y!r} {z!r}" for x, y, z in nodes.tolist()]
        lines += ["$EndNodes", "$Elements", f"{len(blocks)} {count} 1 {count}"]
        for block in blocks:
            lines += block
        lines.append("$EndElements")
    else:
        raise ValueError(version)
    Path(path).write_text("\n".join(lines) + "\n")
    return Path(path)


def _vtk_cells(wedges):
    return np.asarray(wedges)[:, list(REVERSED_BASE)]


def write_vtk(path, nodes, wedges):
    """Legacy VTK 4.2 ASCII unstructured grid, wedges (type 13) in the order of VTK before
    9.7."""
    nodes = np.asarray(nodes, float)
    cells = _vtk_cells(wedges)
    lines = ["# vtk DataFile Version 4.2", "wedges", "ASCII", "DATASET UNSTRUCTURED_GRID",
             f"POINTS {len(nodes)} double"]  # fmt: skip
    lines += [f"{x!r} {y!r} {z!r}" for x, y, z in nodes.tolist()]
    lines.append(f"CELLS {len(cells)} {7 * len(cells)}")
    lines += ["6 " + " ".join(str(int(a)) for a in c) for c in cells]
    lines += [f"CELL_TYPES {len(cells)}", *["13"] * len(cells)]
    Path(path).write_text("\n".join(lines) + "\n")
    return Path(path)


def write_vtu(path, nodes, wedges):
    """VTK XML unstructured grid, ASCII, wedges (type 13) in the order of VTK before 9.7."""
    nodes = np.asarray(nodes, float)
    cells = _vtk_cells(wedges)
    points = " ".join(f"{v!r}" for v in nodes.reshape(-1).tolist())
    conn = " ".join(str(int(a)) for a in cells.reshape(-1))
    offsets = " ".join(str(6 * (e + 1)) for e in range(len(cells)))
    types = " ".join(["13"] * len(cells))
    text = f"""<?xml version="1.0"?>
<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">
<UnstructuredGrid><Piece NumberOfPoints="{len(nodes)}" NumberOfCells="{len(cells)}">
<Points><DataArray type="Float64" NumberOfComponents="3" format="ascii">{points}</DataArray></Points>
<Cells>
<DataArray type="Int64" Name="connectivity" format="ascii">{conn}</DataArray>
<DataArray type="Int64" Name="offsets" format="ascii">{offsets}</DataArray>
<DataArray type="UInt8" Name="types" format="ascii">{types}</DataArray>
</Cells></Piece></UnstructuredGrid></VTKFile>
"""
    Path(path).write_text(text)
    return Path(path)


WRITERS = {
    ".inp": write_inp,
    ".msh": write_msh,
    ".vtk": write_vtk,
    ".vtu": write_vtu,
}


# -- a table in another node order ---------------------------------------------------------

#: A local renumbering of the example wedge table: new node ``a`` is its node ``ROTATION[a]``.
ROTATION = (2, 0, 1, 5, 3, 4)
#: A renumbering that takes the nodes from the two triangles in turn. Its VTK permutation is
#: not its own inverse in either VTK order, so a permutation applied the wrong way round is
#: seen.
INTERLEAVED = (0, 3, 1, 4, 2, 5)


def relabelled_document(document, order=ROTATION, vtk=None):
    """The ``element/1`` document of a wedge with its nodes renumbered, new node ``a`` being
    node ``order[a]``: node coordinates, shape functions, faces, edges and the VTK and Abaqus
    permutations follow; the points of the rules keep their order. ``vtk`` (a key of
    :data:`VTK_ORDERS`) first sets the VTK permutation of the document, given in the Abaqus
    order, to that order; :func:`use_vtk_order` lets the table check accept it."""
    document = dict(document)
    if vtk is not None:
        document["vtk"] = {**document["vtk"], "permutation": list(VTK_ORDERS[vtk])}
    inverse = [order.index(a) for a in range(6)]
    document["node_coords"] = [document["node_coords"][a] for a in order]
    rules = {}
    for key, rule in document["rules"].items():
        rules[key] = {**rule, "N": [[row[a] for a in order] for row in rule["N"]],
                      "dN": [[row[a] for a in order] for row in rule["dN"]]}  # fmt: skip
    document["rules"] = rules
    document["faces"] = [
        {**f, "nodes": [inverse[a] for a in f["nodes"]]} for f in document["faces"]
    ]
    document["edges"] = [[inverse[a] for a in e] for e in document["edges"]]
    for key in ("vtk", "abaqus"):
        document[key] = {**document[key],
                         "permutation": [inverse[a] for a in document[key]["permutation"]]}  # fmt: skip
    return document


def use_vtk_order(monkeypatch, vtk):
    """Let the table check of ticonstit take the wedge's VTK order to be ``vtk`` (a key of
    :data:`VTK_ORDERS`) for this test."""
    from dataclasses import replace

    from ticonstit.user_law import element_table

    known = element_table.CELL_TYPES[("wedge", 6)]
    nodes = known.abaqus_nodes[list(VTK_ORDERS[vtk])]
    monkeypatch.setitem(element_table.CELL_TYPES, ("wedge", 6), replace(known, vtk_nodes=nodes))


def install_wedge_table(site, monkeypatch, order=(0, 1, 2, 3, 4, 5), vtk="VTK 9.7"):
    """Install the example element package with its ``wedge6`` table renumbered by ``order``
    and in the VTK order ``vtk`` (:func:`relabelled_document`), for this test; returns the
    installed package directory."""
    import json
    import shutil

    from _helpers.law_package import law_packages

    use_vtk_order(monkeypatch, vtk)
    copy = Path(site).parent / "relabelled_elements_project"
    shutil.copytree(law_packages.ELEMENT_PROJECT, copy)
    path = law_packages.root_of(copy) / "elements" / "wedge6.json"
    document = json.loads(path.read_text("utf-8"))
    path.write_text(json.dumps(relabelled_document(document, tuple(order), vtk)))
    law_packages.edit_manifest(law_packages.root_of(copy), lambda manifest: None)
    target = law_packages.install_wheel(site, copy)
    law_packages.use_site(monkeypatch, site)
    return target
