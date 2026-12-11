"""Structured HEX8 meshes and per-rank programs for the centroid-slab tests.

The programs run under ``tidist.testing.run_ranks``, which needs them importable by name.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def box_mesh(nx: int, ny: int, nz: int, spacing=(1.0, 1.0, 1.0)):
    """``(points, connectivity)`` of an ``nx x ny x nz`` grid of HEX8 cells (VTK corner order)."""
    hx, hy, hz = spacing
    ix, iy, iz = np.meshgrid(np.arange(nx + 1), np.arange(ny + 1), np.arange(nz + 1), indexing="ij")
    points = np.column_stack((ix.ravel() * hx, iy.ravel() * hy, iz.ravel() * hz)).astype(float)

    def node(i, j, k):
        return (i * (ny + 1) + j) * (nz + 1) + k

    cells = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                cells.append(
                    [
                        node(i, j, k),
                        node(i + 1, j, k),
                        node(i + 1, j + 1, k),
                        node(i, j + 1, k),
                        node(i, j, k + 1),
                        node(i + 1, j, k + 1),
                        node(i + 1, j + 1, k + 1),
                        node(i, j + 1, k + 1),
                    ]
                )
    return points, np.asarray(cells, dtype=np.int64)


def global_mesh(nx: int = 6, ny: int = 2, nz: int = 2):
    """A box with two regions (split at mid-x), a held face and a loaded corner set."""
    from tifem.parallel.local_mesh import GlobalMesh

    points, conn = box_mesh(nx, ny, nz, spacing=(1.0, 0.5, 0.25))
    centroids = points[conn].mean(axis=1)
    lower = np.flatnonzero(centroids[:, 0] < nx / 2)
    upper = np.flatnonzero(centroids[:, 0] >= nx / 2)
    held = np.flatnonzero(points[:, 0] == 0.0)
    top = np.flatnonzero(points[:, 2] == points[:, 2].max())
    # A listed order that is not ascending, to check that order is kept.
    loaded = top[::-1].copy()
    return GlobalMesh(
        points=points,
        connectivity=conn,
        element_sets={0: lower, 1: upper},
        point_sets={"held": held, "top": top, "loaded": loaded},
    )


def scatter_program(ctx, directory: str, fail_on_root: bool):
    """Scatter the local meshes of :func:`global_mesh` and summarise this rank's piece."""
    from tifem.parallel.decomposition import centroid_slab
    from tifem.parallel.local_mesh import scatter_local_meshes

    def build():
        if fail_on_root:
            raise ValueError("the global mesh could not be read")
        mesh = global_mesh()
        return mesh, centroid_slab(mesh.points, mesh.connectivity, ctx.size, "x")

    local = scatter_local_meshes(ctx, Path(directory), build, owned_only_sets=("loaded",))
    return {
        "rank": local.rank,
        "node_ids": local.node_ids.tolist(),
        "element_ids": local.element_ids.tolist(),
        "owned": local.owned_mask.tolist(),
        "loaded": local.node_ids[local.point_sets["loaded"]].tolist(),
    }


def output_program(ctx, directory: str, break_rank: int | None):
    """Publish this rank's partition shard and the index; optionally break one rank's write."""
    from tifem.parallel.decomposition import centroid_slab
    from tifem.parallel.local_mesh import build_local_mesh, rank_directory
    from tifem.parallel.output import (
        publish_partition_output,
        write_rank_record,
        write_run_record,
    )

    mesh = global_mesh()
    slab = centroid_slab(mesh.points, mesh.connectivity, ctx.size, "x")
    local = build_local_mesh(mesh, slab.pieces[ctx.rank], size=ctx.size, owned_only_sets=())
    root = Path(directory)
    if ctx.rank == break_rank:
        # A file where the rank directory should be makes the shard write fail.
        root.mkdir(parents=True, exist_ok=True)
        rank_directory(root, ctx.rank).write_text("not a directory")
    entries = publish_partition_output(
        ctx,
        root,
        local,
        axis=slab.axis,
        global_elements=len(mesh.connectivity),
        output_format="vtu",
    )
    write_rank_record(root, ctx, local, check_ghosts=0, debug=False, extra={"note": "test"})
    if ctx.rank == 0:
        write_run_record(
            root,
            ctx,
            entries,
            axis=slab.axis,
            global_elements=len(mesh.connectivity),
            check_ghosts=0,
            debug=False,
        )
    return entries
