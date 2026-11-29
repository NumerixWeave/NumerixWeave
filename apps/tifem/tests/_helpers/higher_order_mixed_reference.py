"""Independent reference geometry and polynomial quadrature for a higher-order mixed patch."""

from itertools import product

import numpy as np

HEX_CORNERS = np.array(
    [
        [-1, -1, -1],
        [1, -1, -1],
        [1, 1, -1],
        [-1, 1, -1],
        [-1, -1, 1],
        [1, -1, 1],
        [1, 1, 1],
        [-1, 1, 1],
    ]
)
HEX_EDGES = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
)
TET_CORNERS = np.vstack((np.zeros(3), np.eye(3)))
TET_EDGES = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))
HEX_REFERENCE = np.vstack((HEX_CORNERS, [HEX_CORNERS[[a, b]].mean(axis=0) for a, b in HEX_EDGES]))
TET_REFERENCE = np.vstack((TET_CORNERS, [TET_CORNERS[[a, b]].mean(axis=0) for a, b in TET_EDGES]))


def hex_shape(xi):
    corner_factors = 1 + HEX_CORNERS * xi
    corner = np.prod(corner_factors, axis=1) * (HEX_CORNERS @ xi - 2) / 8
    edges = []
    for node in HEX_REFERENCE[8:]:
        direction = node == 0
        linear = np.prod(1 + node[~direction] * xi[~direction])
        edges.append((1 - xi[direction][0] ** 2) * linear / 4)
    return np.concatenate((corner, edges))


def tet_shape(xi):
    bary = np.array([1 - sum(xi), *xi])
    return np.concatenate((bary * (2 * bary - 1), [4 * bary[a] * bary[b] for a, b in TET_EDGES]))


def reference_quadrature(kind, hex_gauss=27):
    if kind == "tet10":
        low = (5.0 - np.sqrt(5.0)) / 20.0
        high = 1.0 - 3.0 * low
        return [
            (np.full(3, low), 1 / 24),
            *[(np.where(np.arange(3) == axis, high, low), 1 / 24) for axis in range(3)],
        ]
    if hex_gauss == 8:
        point = 1 / np.sqrt(3)
        rule = ((-point, 1.0), (point, 1.0))
    else:
        point = np.sqrt(3 / 5)
        rule = ((-point, 5 / 9), (0.0, 8 / 9), (point, 5 / 9))
    return [
        (np.array([x, y, z]), wx * wy * wz) for (z, wz), (y, wy), (x, wx) in product(rule, repeat=3)
    ]


def gradients(kind, point):
    shape = hex_shape if kind == "hex20" else tet_shape
    h = 1.0e-30
    return np.column_stack([shape(point + 1j * h * direction).imag / h for direction in np.eye(3)])


def elasticity(young, poisson):
    lam = young * poisson / ((1 + poisson) * (1 - 2 * poisson))
    mu = young / (2 * (1 + poisson))
    C = np.diag([2 * mu] * 3 + [mu] * 3)
    C[:3, :3] += lam
    return C


def element_terms(kind, xyz, hex_gauss=27):
    for point, weight in reference_quadrature(kind, hex_gauss):
        natural = gradients(kind, point)
        J = xyz.T @ natural
        measure = weight * np.linalg.det(J)
        grad = natural @ np.linalg.inv(J)
        B = np.zeros((6, xyz.size))
        for axis in range(3):
            B[axis, axis::3] = grad[:, axis]
        for row, (i, j) in enumerate(((0, 1), (0, 2), (1, 2)), 3):
            B[row, i::3] = grad[:, j]
            B[row, j::3] = grad[:, i]
        yield B, measure


def enrich(points, conn, edges):
    locations = list(points)
    edges_to_nodes = {}
    enriched = []
    for nodes in conn:
        row = list(nodes)
        for i, j in edges:
            edge = tuple(sorted((int(nodes[i]), int(nodes[j]))))
            if edge not in edges_to_nodes:
                edges_to_nodes[edge] = len(locations)
                locations.append(points[list(edge)].mean(axis=0))
            row.append(edges_to_nodes[edge])
        enriched.append(row)
    return np.asarray(locations), np.asarray(enriched)


def geometry():
    hex_points = np.array([(x, y, z) for z in (0, 1) for y in (0, 1) for x in range(4)])
    hex_conn = np.array([0, 1, 5, 4, 8, 9, 13, 12]) + np.arange(2, -1, -1)[:, None]
    tet_points = np.array([[5, 0, 0], [5, 1, 0], [5, 0, 1], [6, 0, 0], [6, 1, 0], [6, 0, 1]])
    tet_conn = np.array([[0, 1, 2, 5], [0, 4, 1, 5], [0, 3, 4, 5]])
    h, hc = enrich(hex_points, hex_conn, HEX_EDGES)
    t, tc = enrich(tet_points, tet_conn, TET_EDGES)
    return np.vstack((h, t)), {"hex20": hc, "tet10": tc + len(h)}


def assembled(points, blocks, cards, owners, hex_gauss=27):
    K = np.zeros((points.size, points.size))
    local = {}
    for kind, conn in blocks.items():
        local[kind] = []
        for owner, nodes in zip(owners, conn, strict=True):
            C = cards[owner]
            dofs = (3 * nodes[:, None] + np.arange(3)).ravel()
            terms = tuple(element_terms(kind, points[nodes], hex_gauss))
            element = sum((B.T @ C @ B) * volume for B, volume in terms)
            K[np.ix_(dofs, dofs)] += element
            local[kind].append((dofs, element, C, terms))
    return K, local


def boundary_regions(points, blocks):
    """Prescribe axial extension with symmetry planes to remove rigid motion."""
    for kind, conn in blocks.items():
        nodes = np.unique(conn)
        coords = points[nodes]
        for axis in range(3):
            boundary = nodes[coords[:, axis] == coords[:, axis].min()]
            yield f"{kind}_zero_{axis}", boundary, axis, 0.0
        right = nodes[coords[:, 0] == coords[:, 0].max()]
        yield f"{kind}_right", right, 0, 0.04 if kind == "hex20" else 0.02


def constraints(points, blocks):
    prescribed = np.zeros_like(points)
    fixed = np.zeros(points.shape, dtype=bool)
    for _, nodes, axis, value in boundary_regions(points, blocks):
        fixed[nodes, axis] = True
        prescribed[nodes, axis] = value
    return prescribed, fixed


def write_mesh(path, owners):
    """Write quadratic connectivity with exact midpoint geometry and region sets."""
    import meshio

    points, blocks = geometry()
    mesh_types = {"hex20": "hexahedron20", "tet10": "tetra10"}
    regions = {owner: [] for owner in dict.fromkeys(owners)}
    cell_sets = {}
    for block_index in range(len(blocks)):
        for owner_index, (owner, region_ids) in enumerate(regions.items()):
            region = 10 * (block_index + 1) + owner_index
            region_ids.append(region)
            rows = [np.empty(0, dtype=int) for _ in blocks]
            rows[block_index] = np.flatnonzero(np.asarray(owners) == owner)
            cell_sets[str(region)] = rows
    meshio.write(
        path,
        meshio.Mesh(
            points,
            [(mesh_types[name], conn) for name, conn in blocks.items()],
            point_sets={name: ids for name, ids, _, _ in boundary_regions(points, blocks)},
            cell_sets=cell_sets,
        ),
    )
    return points, blocks, regions
