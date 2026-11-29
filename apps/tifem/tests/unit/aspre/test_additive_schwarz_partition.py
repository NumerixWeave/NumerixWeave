"""Additive-Schwarz node partitions follow mesh adjacency, overlap and Dirichlet masks."""

import numpy as np

from tifem.Sim_managers.factories.as_partition import (
    build_as_partition,
    build_node_adjacency,
)
from tisolvers.linear import AdditiveSchwarzPreconditioner, LayoutSpec


def _hex8_pair() -> np.ndarray:
    return np.array(
        [
            [0, 1, 2, 3, 4, 5, 6, 7],
            [4, 5, 6, 7, 8, 9, 10, 11],
        ],
        dtype=np.int32,
    )


def test_build_node_adjacency_from_hex8_connectivity():
    adjacency = build_node_adjacency(_hex8_pair(), nnodes=12)
    assert 1 in adjacency[0]
    assert 7 in adjacency[0]
    assert 8 not in adjacency[0]
    assert 8 in adjacency[4]


def test_partition_excludes_dirichlet_only_nodes_when_requested():
    adjacency = build_node_adjacency(_hex8_pair(), nnodes=12)
    free = np.ones(12, dtype=bool)
    free[[0, 11]] = False
    partition = build_as_partition(adjacency, free, target_nodes_per_subdomain=4, overlap=1)
    assert 0 not in partition.core_indices
    assert 11 not in partition.core_indices
    assert 0 not in partition.patch_indices
    assert 11 not in partition.patch_indices


def test_partition_is_deterministic_for_shuffled_connectivity():
    elements = _hex8_pair()
    shuffled = elements[[1, 0]]
    adjacency = build_node_adjacency(elements, nnodes=12)
    shuffled_adjacency = build_node_adjacency(shuffled, nnodes=12)
    free = np.ones(12, dtype=bool)
    first = build_as_partition(adjacency, free, target_nodes_per_subdomain=5, overlap=1)
    second = build_as_partition(shuffled_adjacency, free, target_nodes_per_subdomain=5, overlap=1)
    np.testing.assert_array_equal(first.core_offsets, second.core_offsets)
    np.testing.assert_array_equal(first.core_indices, second.core_indices)
    np.testing.assert_array_equal(first.patch_offsets, second.patch_offsets)
    np.testing.assert_array_equal(first.patch_indices, second.patch_indices)


def test_overlap_expansion_uses_graph_distance():
    adjacency = [set() for _ in range(5)]
    for i in range(4):
        adjacency[i].add(i + 1)
        adjacency[i + 1].add(i)
    free = np.ones(5, dtype=bool)
    no_overlap = build_as_partition(adjacency, free, target_nodes_per_subdomain=2, overlap=0)
    with_overlap = build_as_partition(adjacency, free, target_nodes_per_subdomain=2, overlap=1)
    assert len(with_overlap.patch_nodes(0)) > len(no_overlap.patch_nodes(0))
    assert set(with_overlap.patch_nodes(0)) == {0, 1, 2}


def test_partition_can_construct_tisolvers_as_preconditioner():
    adjacency = build_node_adjacency(_hex8_pair(), nnodes=12)
    free = np.ones(12, dtype=bool)
    partition = build_as_partition(adjacency, free, target_nodes_per_subdomain=6, overlap=1)
    layout = LayoutSpec(ndim=1, dims=(12,), kind="scalar")
    preconditioner = AdditiveSchwarzPreconditioner(
        layout, block_shape=(6,), overlap=1, partition=partition
    )
    assert preconditioner.partition is partition
