"""Mesh-aware additive-Schwarz partition builders for TiFEM."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence

import numpy as np

from tisolvers.linear import AdditiveSchwarzPartition


def build_node_adjacency(elements: np.ndarray, nnodes: int) -> list[set[int]]:
    """Undirected nodal adjacency (nodes sharing an element); connectivity is zero-based."""
    if nnodes <= 0:
        raise ValueError("nnodes must be > 0")
    conn = np.asarray(elements, dtype=np.int64)
    if conn.ndim != 2:
        raise ValueError("elements must be a 2D connectivity array")
    if np.any(conn < 0) or np.any(conn >= nnodes):
        raise ValueError("elements contain node ids outside [0, nnodes)")

    adjacency = [set() for _ in range(nnodes)]
    for element in conn:
        unique_nodes = sorted({int(node) for node in element})
        for node in unique_nodes:
            adjacency[node].update(other for other in unique_nodes if other != node)
    return adjacency


def build_as_partition(
    adjacency: Sequence[set[int]],
    free_node_mask: np.ndarray,
    target_nodes_per_subdomain: int,
    overlap: int,
) -> AdditiveSchwarzPartition:
    """Build deterministic BFS chunks and graph-overlap patches for AS."""
    if target_nodes_per_subdomain <= 0:
        raise ValueError("target_nodes_per_subdomain must be > 0")
    if overlap < 0:
        raise ValueError("overlap must be >= 0")

    nnodes = len(adjacency)
    free = np.asarray(free_node_mask, dtype=bool)
    if free.shape != (nnodes,):
        raise ValueError("free_node_mask shape must match adjacency length")

    free_nodes = [node for node in range(nnodes) if free[node]]
    if not free_nodes:
        raise ValueError("at least one free node is required")

    cores = _bfs_core_chunks(adjacency, free, free_nodes, target_nodes_per_subdomain)
    patches = [_expand_patch(adjacency, core, free, overlap) for core in cores]

    core_offsets, core_indices = _pack_node_lists(cores)
    patch_offsets, patch_indices = _pack_node_lists(patches)
    return AdditiveSchwarzPartition(
        core_offsets=core_offsets,
        core_indices=core_indices,
        patch_offsets=patch_offsets,
        patch_indices=patch_indices,
        num_subdomains=len(cores),
        num_nodes=nnodes,
    )


def _bfs_core_chunks(
    adjacency: Sequence[set[int]],
    free: np.ndarray,
    free_nodes: list[int],
    target_nodes_per_subdomain: int,
) -> list[list[int]]:
    unassigned = set(free_nodes)
    cores: list[list[int]] = []

    while unassigned:
        seed = min(unassigned)
        queue: deque[int] = deque([seed])
        core: list[int] = []
        queued = {seed}

        while queue and len(core) < target_nodes_per_subdomain:
            node = queue.popleft()
            if node not in unassigned:
                continue
            unassigned.remove(node)
            core.append(node)
            for nbr in sorted(adjacency[node]):
                if free[nbr] and nbr in unassigned and nbr not in queued:
                    queue.append(nbr)
                    queued.add(nbr)

        # BFS front exhausted (disconnected graph): top up from the lowest remaining free nodes.
        while unassigned and len(core) < target_nodes_per_subdomain:
            node = min(unassigned)
            unassigned.remove(node)
            core.append(node)

        cores.append(sorted(core))
    return cores


def _expand_patch(
    adjacency: Sequence[set[int]], core: list[int], free: np.ndarray, overlap: int
) -> list[int]:
    patch = set(core)
    frontier = set(core)
    for _ in range(overlap):
        next_frontier: set[int] = set()
        for node in frontier:
            next_frontier.update(nbr for nbr in adjacency[node] if free[nbr])
        next_frontier -= patch
        patch.update(next_frontier)
        frontier = next_frontier
        if not frontier:
            break
    return sorted(patch)


def _pack_node_lists(node_lists: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    offsets = [0]
    flat: list[int] = []
    for nodes in node_lists:
        flat.extend(nodes)
        offsets.append(len(flat))
    return np.asarray(offsets, dtype=np.int32), np.asarray(flat, dtype=np.int32)
