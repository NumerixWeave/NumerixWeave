"""Element partitioning into uniform-physics domains for branch-free GPU kernels: ``DomainManager``.

Domains are contiguous (etype, material, physics) ranges. They follow the original runs
or are grouped by key with optional Morton sorting. Nodes keep their original numbering.
``DofMap`` gives compact DOF numbering for nodal fields active on a subset of domains.
"""

import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np
import taichi as ti


@dataclass
class DomainInfo:
    """Contiguous range [start, end) of permuted elements with one (etype, mat, phys) key."""

    did: int
    etype: int
    mat: int
    phys: int
    start: int
    end: int

    @property
    def nelem(self) -> int:
        """Number of elements in this domain."""
        return self.end - self.start

    def has_physics(self, flag: int) -> bool:
        """True if the physics bitmask contains ``flag``."""
        return (self.phys & flag) != 0

    @property
    def key(self) -> tuple[int, int, int]:
        """(etype, mat, phys) key."""
        return (self.etype, self.mat, self.phys)


@dataclass
class DofMap:
    """Compact DOF numbering for a nodal field that exists only on some domains.

    ``node2dof`` is (Nnodes,) with -1 for inactive nodes; ``conn_dof_per_domain[did]`` is the
    domain connectivity in DOF indices (-1 where inactive).
    """

    field_name: str
    nodes: np.ndarray  # (Ndof,) int32
    node2dof: np.ndarray  # (Nnodes,) int32
    dof2node: np.ndarray  # (Ndof,) int32
    conn_dof_per_domain: dict[int, np.ndarray]  # did -> (nelem, nverts) int32
    ndof: int

    node2dof_ti: ti.Field | None = None
    conn_dof_ti_per_domain: dict[int, ti.Field] = field(default_factory=dict)


class DomainManager:
    """Partitions elements into domains, owns the element permutation and the compact DOF maps.

    Connectivity is stored per element type, so mixed meshes need no padding. After
    ``build_domains()``, all element indexing is in permuted space; use
    ``map_element_perm_to_orig`` for output.
    """

    # Example physics bit flags.
    PHYS_ELASTIC = 0x01
    PHYS_PLASTIC = 0x02
    PHYS_EOS = 0x04
    PHYS_SPALL = 0x08
    PHYS_ASB = 0x10
    PHYS_PFF = 0x20
    PHYS_GTN = 0x40
    PHYS_THERMAL = 0x80

    def __init__(
        self,
        conn_per_type: dict[int, np.ndarray],
        etype_id: np.ndarray,
        mat_id: np.ndarray,
        phys_id: np.ndarray,
        centroids: np.ndarray | None = None,
        enable_permutation: bool = True,
        enable_morton_sort: bool = True,
        morton_bits: int = 16,
        min_domain_size: int = 256,
        nnodes: int | None = None,
    ):
        """Store element metadata; nothing is permuted until ``build_domains()``.

        Args:
            conn_per_type: {etype_id: (n_elems_of_type, nverts)}, elements in the same order as
                they appear with that type in ``etype_id``.
            phys_id: (NELM,) physics bitmask.
            centroids: (NELM, 3), needed for the Morton sort.
            min_domain_size: smaller domains trigger a warning.
            nnodes: inferred from the connectivity when omitted.
        """
        assert isinstance(conn_per_type, dict), "conn_per_type must be a dict"
        assert etype_id.ndim == 1, "etype_id must be 1D (NELM,)"
        assert mat_id.ndim == 1, "mat_id must be 1D (NELM,)"
        assert phys_id.ndim == 1, "phys_id must be 1D (NELM,)"

        NELM = etype_id.shape[0]
        assert mat_id.shape[0] == NELM
        assert phys_id.shape[0] == NELM

        for et, conn in conn_per_type.items():
            assert isinstance(et, (int, np.integer)), (
                f"conn_per_type key must be int, got {type(et)}"
            )
            assert conn.ndim == 2, f"conn for etype {et} must be 2D, got {conn.ndim}D"

        total_in_conn = sum(c.shape[0] for c in conn_per_type.values())
        assert total_in_conn == NELM, (
            f"Total elements in conn_per_type ({total_in_conn}) != NELM ({NELM})"
        )

        if centroids is not None:
            assert centroids.shape == (NELM, 3), "centroids must be (NELM, 3)"

        self.NELM = NELM
        self.conn_per_type = {int(et): c.astype(np.int32) for et, c in conn_per_type.items()}
        self.nverts_per_type = {int(et): c.shape[1] for et, c in conn_per_type.items()}
        self.etype_id_orig = etype_id.astype(np.int32)
        self.mat_id_orig = mat_id.astype(np.int32)
        self.phys_id_orig = phys_id.astype(np.int32)
        self.centroids = centroids.astype(np.float64) if centroids is not None else None

        if nnodes is not None:
            self.Nnodes = nnodes
        elif NELM > 0:
            self.Nnodes = (
                max((c.max() for c in self.conn_per_type.values() if c.size), default=-1) + 1
            )
        else:
            self.Nnodes = 0

        # _global_to_local[e_orig]: index of element e_orig within conn_per_type[its etype].
        self._global_to_local = np.empty(NELM, dtype=np.int32)
        unknown = np.setdiff1d(self.etype_id_orig, list(self.conn_per_type))
        assert unknown.size == 0, f"etype_id value {unknown[0]} not in conn_per_type keys"
        for etype, conn in self.conn_per_type.items():
            indices = np.flatnonzero(self.etype_id_orig == etype)
            assert indices.size == conn.shape[0], (
                f"Connectivity row count for etype {etype} differs from metadata count "
                f"{indices.size}"
            )
            self._global_to_local[indices] = np.arange(indices.size, dtype=np.int32)

        self.enable_permutation = enable_permutation
        self.enable_morton_sort = (
            enable_permutation and enable_morton_sort and centroids is not None
        )
        self.morton_bits = morton_bits
        self.min_domain_size = min_domain_size

        self.perm2orig: np.ndarray | None = None  # (NELM,) perm_idx -> orig_idx
        self.orig2perm: np.ndarray | None = None  # (NELM,) orig_idx -> perm_idx

        self._domain_conn: dict[int, np.ndarray] | None = None  # did -> (nelem, nverts)
        self.etype_id_perm: np.ndarray | None = None
        self.mat_id_perm: np.ndarray | None = None
        self.phys_id_perm: np.ndarray | None = None

        self.domains: list[DomainInfo] = []
        self._domain_ids_by_key: dict[tuple[int, int, int], list[int]] = {}

        self.dof_maps: dict[str, DofMap] = {}

        self._validated = False

    def build_domains(self) -> None:
        """Build homogeneous domain ranges, element maps, and per-domain connectivity."""
        print("DomainManager: Building domains and element permutation...")
        self._validated = False
        self.dof_maps.clear()

        domain_keys = np.column_stack(
            [self.etype_id_orig, self.mat_id_orig, self.phys_id_orig]
        )  # (NELM, 3)

        unique_keys, domain_id_orig = self._assign_domain_ids(domain_keys)

        if self.enable_permutation:
            perm2orig = np.argsort(domain_id_orig, kind="stable")
        else:
            perm2orig = np.arange(self.NELM, dtype=np.int32)

        # Find boundaries in traversal order so interleaved keys retain separate runs
        # when permutation is disabled. See lesson L20261111-3pks.
        self.domains = self._build_domain_ranges(domain_id_orig[perm2orig], unique_keys)
        self._domain_ids_by_key = {}
        for domain in self.domains:
            self._domain_ids_by_key.setdefault(domain.key, []).append(domain.did)

        if self.enable_permutation and self.enable_morton_sort and self.domains:
            self._apply_morton_sort_within_domains(perm2orig)

        orig2perm = np.empty(self.NELM, dtype=np.int32)
        orig2perm[perm2orig] = np.arange(self.NELM, dtype=np.int32)
        self.perm2orig = perm2orig
        self.orig2perm = orig2perm

        self._check_small_domains()

        self._apply_permutation_to_arrays()

        print(f"  Domain permutation complete. {len(self.domains)} domains.")
        for d in self.domains:
            nverts = self.nverts_per_type.get(d.etype, "?")
            print(
                f"    Domain {d.did}: etype={d.etype} (nverts={nverts}), mat={d.mat}, "
                f"phys=0x{d.phys:02X}, range=[{d.start}, {d.end}), nelem={d.nelem}"
            )

    def _assign_domain_ids(
        self, domain_keys: np.ndarray
    ) -> tuple[list[tuple[int, int, int]], np.ndarray]:
        """Return the unique (etype, mat, phys) keys in first-seen order and the (NELM,) domain IDs."""
        key_to_id = {}
        domain_id = np.empty(self.NELM, dtype=np.int32)
        for index, (etype, material, physics) in enumerate(domain_keys):
            key = (int(etype), int(material), int(physics))
            domain_id[index] = key_to_id.setdefault(key, len(key_to_id))
        return list(key_to_id), domain_id

    def _apply_morton_sort_within_domains(self, perm2orig: np.ndarray) -> None:
        """Sort each domain's slice of ``perm2orig`` stably by Morton code."""
        print("  Applying Morton (Z-order) sort within domains...")
        morton_keys = self._compute_morton_keys(self.centroids)
        for domain in self.domains:
            orig_indices = perm2orig[domain.start : domain.end]
            orig_indices[:] = orig_indices[np.argsort(morton_keys[orig_indices], kind="stable")]

    def _compute_morton_keys(self, centroids: np.ndarray) -> np.ndarray:
        """(NELM,) uint64 Morton codes of the centroids, ``morton_bits`` per axis, bits interleaved x, y, z."""
        mins = centroids.min(axis=0)
        maxs = centroids.max(axis=0)
        ranges = maxs - mins
        ranges = np.where(ranges > 0, ranges, 1.0)

        max_val = (1 << self.morton_bits) - 1
        coords_norm = ((centroids - mins) / ranges * max_val).astype(np.uint64)
        coords_norm = np.clip(coords_norm, 0, max_val)

        morton_keys = np.zeros(self.NELM, dtype=np.uint64)

        for i in range(self.morton_bits):
            morton_keys |= (coords_norm[:, 0] & (1 << i)) << (2 * i + 0)
            morton_keys |= (coords_norm[:, 1] & (1 << i)) << (2 * i + 1)
            morton_keys |= (coords_norm[:, 2] & (1 << i)) << (2 * i + 2)

        return morton_keys

    def _build_domain_ranges(
        self, domain_id_perm: np.ndarray, unique_keys: list[tuple[int, int, int]]
    ) -> list[DomainInfo]:
        """Find the maximal ranges of equal keys in the selected element order."""
        if domain_id_perm.size == 0:
            return []

        boundaries = np.concatenate(
            ([0], np.flatnonzero(domain_id_perm[1:] != domain_id_perm[:-1]) + 1, [self.NELM])
        )
        return [
            DomainInfo(did, *unique_keys[domain_id_perm[start]], int(start), int(end))
            for did, (start, end) in enumerate(pairwise(boundaries))
        ]

    def _check_small_domains(self) -> None:
        """Warn about domains smaller than ``min_domain_size`` (launch overhead)."""
        small_domains = [d for d in self.domains if d.nelem < self.min_domain_size]

        if small_domains:
            warnings.warn(
                f"Found {len(small_domains)} domains with < {self.min_domain_size} elements. "
                f"Small domains may cause kernel launch overhead. Consider merging or using "
                f"element lists for micro-domains.",
                UserWarning,
                stacklevel=2,
            )

    def _apply_permutation_to_arrays(self) -> None:
        """Apply permutation to all element-indexed arrays and build per-domain connectivity."""
        self.etype_id_perm = self.etype_id_orig[self.perm2orig]
        self.mat_id_perm = self.mat_id_orig[self.perm2orig]
        self.phys_id_perm = self.phys_id_orig[self.perm2orig]

        self._domain_conn = {}
        for d in self.domains:
            orig_indices = self.perm2orig[d.start : d.end]
            local_indices = self._global_to_local[orig_indices]
            self._domain_conn[d.did] = self.conn_per_type[d.etype][local_indices]

    def permute_element_array(self, A: np.ndarray) -> np.ndarray:
        """Reorder an element-indexed array (NELM, ...) into permuted order."""
        assert A.shape[0] == self.NELM, f"Array must have NELM={self.NELM} in first dim"
        assert self.perm2orig is not None, "Must call build_domains() first"

        return A[self.perm2orig]

    def permute_element_gp_array(self, B: np.ndarray) -> np.ndarray:
        """Reorder an (element, GP, ...) array into permuted order."""
        assert B.shape[0] == self.NELM, f"Array must have NELM={self.NELM} in first dim"
        assert self.perm2orig is not None, "Must call build_domains() first"

        return B[self.perm2orig]

    def get_domain_conn(self, did: int) -> np.ndarray:
        """Permuted connectivity (nelem, nverts) of domain ``did``."""
        assert self._domain_conn is not None, "Must call build_domains() first"
        assert did in self._domain_conn, f"Domain {did} not found"
        return self._domain_conn[did]

    def get_all_domain_conn(self) -> dict[int, np.ndarray]:
        """All permuted connectivities, keyed by domain ID."""
        assert self._domain_conn is not None, "Must call build_domains() first"
        return dict(self._domain_conn)

    def get_perm_maps(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (perm2orig, orig2perm): perm2orig[e_perm] = e_orig, orig2perm[e_orig] = e_perm."""
        assert self.perm2orig is not None, "Must call build_domains() first"
        return self.perm2orig, self.orig2perm

    def upload_domain_conn_ti(self, did: int, conn_ti: ti.Field) -> None:
        """Copy domain ``did``'s permuted connectivity into ``conn_ti`` (nelem, nverts)."""
        assert self._domain_conn is not None, "Must call build_domains() first"
        assert did in self._domain_conn, f"Domain {did} not found"
        conn_ti.from_numpy(self._domain_conn[did])

    def upload_element_array_ti(self, field: ti.Field, arr_np_perm: np.ndarray) -> None:
        """Copy an already-permuted element array into a Taichi field."""
        field.from_numpy(arr_np_perm)

    @staticmethod
    def create_ti_int_field_from_np(arr: np.ndarray, dtype: type = ti.i32) -> ti.Field | None:
        """New Taichi field filled from ``arr``, or None for an empty array."""
        if not arr.size:
            return None
        field = ti.field(dtype, shape=arr.shape)
        field.from_numpy(arr)
        return field

    def build_dof_map(
        self,
        field_name: str,
        domain_predicate: Callable[[DomainInfo], bool],
        create_ti_fields: bool = False,
    ) -> DofMap:
        """Build (and store) the compact DOF map of a nodal field active on domains matching ``domain_predicate``.

        Active nodes are those of active elements, numbered in ascending node order; with
        ``create_ti_fields`` the maps are uploaded to Taichi fields when there are active DOFs.
        """
        assert self._domain_conn is not None, "Must call build_domains() first"

        print(f"DomainManager: Building compact DOF map for '{field_name}'...")

        active_domains = [d for d in self.domains if domain_predicate(d)]
        n_active_elem = sum(d.nelem for d in active_domains)

        print(f"  Active elements: {n_active_elem}/{self.NELM}")

        if n_active_elem == 0:
            warnings.warn(f"No elements match predicate for field '{field_name}'", stacklevel=2)

        active_nodes_set = set()
        for domain in active_domains:
            conn = self._domain_conn[domain.did]
            active_nodes_set.update(conn.ravel().tolist())

        nodes = np.array(sorted(active_nodes_set), dtype=np.int32)
        ndof = len(nodes)

        print(f"  Active nodes (DOFs): {ndof}/{self.Nnodes}")

        node2dof = np.full(self.Nnodes, -1, dtype=np.int32)
        if ndof > 0:
            node2dof[nodes] = np.arange(ndof, dtype=np.int32)

        dof2node = nodes.copy()

        conn_dof_per_domain = {}
        for domain in self.domains:
            conn = self._domain_conn[domain.did]
            conn_dof_per_domain[domain.did] = node2dof[conn]

        dofmap = DofMap(
            field_name=field_name,
            nodes=nodes,
            node2dof=node2dof,
            dof2node=dof2node,
            conn_dof_per_domain=conn_dof_per_domain,
            ndof=ndof,
        )

        if create_ti_fields and ndof > 0:
            dofmap.node2dof_ti = ti.field(ti.i32, shape=self.Nnodes)
            dofmap.node2dof_ti.from_numpy(node2dof)

            dofmap.conn_dof_ti_per_domain = {}
            for did, conn_dof in conn_dof_per_domain.items():
                if conn_dof.size > 0:
                    ti_field = ti.field(ti.i32, shape=conn_dof.shape)
                    ti_field.from_numpy(conn_dof)
                    dofmap.conn_dof_ti_per_domain[did] = ti_field

        self.dof_maps[field_name] = dofmap

        print(f"  DOF map '{field_name}' built successfully.")

        return dofmap

    def map_element_perm_to_orig(self, elem_array_perm: np.ndarray) -> np.ndarray:
        """Element array from permuted to original order (for output)."""
        assert self.perm2orig is not None, "Must call build_domains() first"
        assert elem_array_perm.shape[0] == self.NELM

        elem_array_orig = np.empty_like(elem_array_perm)
        elem_array_orig[self.perm2orig] = elem_array_perm

        return elem_array_orig

    def map_element_orig_to_perm(self, elem_array_orig: np.ndarray) -> np.ndarray:
        """Element array from original to permuted order (e.g. for external element sets)."""
        assert self.perm2orig is not None, "Must call build_domains() first"
        assert elem_array_orig.shape[0] == self.NELM

        return elem_array_orig[self.perm2orig]

    def get_elements_of_domain(self, did: int, space: str = "perm") -> np.ndarray:
        """Element indices of domain ``did`` in ``space`` "perm" or "orig"."""
        assert 0 <= did < len(self.domains), f"Invalid domain ID {did}"

        domain = self.domains[did]

        if space == "perm":
            return np.arange(domain.start, domain.end, dtype=np.int32)
        elif space == "orig":
            return self.perm2orig[domain.start : domain.end]
        else:
            raise ValueError(f"Invalid space '{space}', must be 'perm' or 'orig'")

    def validate_permutation(self) -> bool:
        """Assert that perm2orig and orig2perm are mutually inverse permutations of range(NELM)."""
        print("Validating permutation maps...")

        assert self.perm2orig is not None, "Permutation not built"
        assert self.orig2perm is not None, "Permutation not built"

        assert self.perm2orig.shape == (self.NELM,)
        assert self.orig2perm.shape == (self.NELM,)

        if self.NELM:
            assert self.perm2orig.min() >= 0 and self.perm2orig.max() < self.NELM
            assert self.orig2perm.min() >= 0 and self.orig2perm.max() < self.NELM

        identity = np.arange(self.NELM)
        assert np.array_equal(self.orig2perm[self.perm2orig], identity), (
            "Permutation maps are not mutual inverses"
        )
        if not self.enable_permutation:
            assert np.array_equal(self.perm2orig, identity), (
                "Disabled permutation changed element order"
            )

        print("  Permutation maps valid")
        return True

    def validate_connectivity_bounds(self) -> bool:
        """Assert that every domain's node indices lie in [0, Nnodes)."""
        print("Validating connectivity bounds...")

        assert self._domain_conn is not None, "Connectivity not built"

        for did, conn in self._domain_conn.items():
            if conn.size == 0:
                continue
            min_node = conn.min()
            max_node = conn.max()

            assert min_node >= 0, f"Negative node ID in domain {did}: {min_node}"
            assert max_node < self.Nnodes, (
                f"Node ID {max_node} >= Nnodes={self.Nnodes} in domain {did}"
            )

        print(f"  Connectivity bounds valid across {len(self._domain_conn)} domains")
        return True

    def validate_domain_ranges(self) -> bool:
        """Assert that homogeneous domains partition [0, NELM) in element order."""
        print("Validating domain ranges...")
        assert self.perm2orig is not None, "Permutation not built"

        metadata = (
            ("element type", self.etype_id_orig, self.etype_id_perm),
            ("material", self.mat_id_orig, self.mat_id_perm),
            ("physics", self.phys_id_orig, self.phys_id_perm),
        )
        end = 0
        previous_key = None
        for did, domain in enumerate(self.domains):
            assert domain.did == did, f"Domain ID {domain.did} does not match position {did}"
            assert domain.start == end, f"Gap/overlap before domain {did}"
            assert domain.start < domain.end <= self.NELM, f"Invalid range for domain {did}"
            assert domain.key != previous_key, (
                f"Adjacent domains share the same key at domain {did}"
            )
            domain_slice = slice(domain.start, domain.end)
            members = self.perm2orig[domain_slice]
            for (name, orig, perm), expected in zip(metadata, domain.key, strict=True):
                assert np.all(orig[members] == expected), f"Domain {did} contains mismatched {name}"
                assert np.all(perm[domain_slice] == expected), (
                    f"Domain {did} contains mismatched permuted {name}"
                )
            end = domain.end
            previous_key = domain.key

        assert end == self.NELM, f"Domains don't end at NELM={self.NELM}"

        print(f"  Domain ranges valid: {len(self.domains)} domains partition [0, {self.NELM})")
        return True

    def validate_dof_map(self, dofmap: DofMap) -> bool:
        """Assert DOF-map consistency: inverse maps, index bounds, sorted nodes."""
        print(f"Validating DOF map '{dofmap.field_name}'...")

        for i in range(dofmap.ndof):
            node = dofmap.dof2node[i]
            dof_back = dofmap.node2dof[node]
            assert dof_back == i, f"DOF map inverse failed at DOF {i}"

        for did, conn_dof in dofmap.conn_dof_per_domain.items():
            valid_mask = conn_dof >= -1
            valid_mask &= conn_dof < dofmap.ndof
            assert valid_mask.all(), f"conn_dof has invalid indices in domain {did}"

        if dofmap.ndof > 1:
            assert np.all(dofmap.nodes[:-1] <= dofmap.nodes[1:]), "nodes not sorted"

        print(f"  DOF map '{dofmap.field_name}' valid: {dofmap.ndof} DOFs")
        return True

    def validate_all(self) -> bool:
        """Run all validation checks (raises ``AssertionError`` on failure)."""
        self._validated = False
        print("\n" + "=" * 60)
        print("DomainManager: Running full validation suite")
        print("=" * 60)

        self.validate_permutation()
        self.validate_connectivity_bounds()
        self.validate_domain_ranges()

        for _field_name, dofmap in self.dof_maps.items():
            self.validate_dof_map(dofmap)

        self._validated = True

        print("=" * 60)
        print("All validation checks passed")
        print("=" * 60 + "\n")

        return True

    def get_domain_by_key(self, etype: int, mat: int, phys: int) -> DomainInfo | None:
        """Return the unique domain for the key, or None when there are no matches."""
        domains = self.get_domains_by_key(etype, mat, phys)
        if len(domains) > 1:
            raise ValueError(f"Ambiguous domain key {(etype, mat, phys)}: {len(domains)} matches")
        return domains[0] if domains else None

    def get_domains_by_key(self, etype: int, mat: int, phys: int) -> list[DomainInfo]:
        """Return all matching domains in element order."""
        return [self.domains[did] for did in self._domain_ids_by_key.get((etype, mat, phys), ())]

    def get_domains_with_physics(self, phys_flag: int) -> list[DomainInfo]:
        """All domains whose physics bitmask contains ``phys_flag``."""
        return [d for d in self.domains if d.has_physics(phys_flag)]

    def print_summary(self) -> None:
        """Print the domain and DOF-map summary."""
        print("\n" + "=" * 60)
        print("DomainManager Summary")
        print("=" * 60)
        print(f"Elements: {self.NELM}")
        print(f"Nodes: {self.Nnodes}")
        print(f"Element types: {len(self.nverts_per_type)}")
        for et, nv in sorted(self.nverts_per_type.items()):
            print(f"  etype={et}: {nv} vertices/element")
        print(f"Permutation enabled: {self.enable_permutation}")
        print(f"Morton sort enabled: {self.enable_permutation and self.enable_morton_sort}")
        print(f"Validated: {self._validated}")
        print(f"\nDomains: {len(self.domains)}")

        for d in self.domains:
            nverts = self.nverts_per_type.get(d.etype, "?")
            print(
                f"  [{d.did}] etype={d.etype} (nverts={nverts}), mat={d.mat}, "
                f"phys=0x{d.phys:02X} | "
                f"range=[{d.start:6d}, {d.end:6d}) | nelem={d.nelem:6d}"
            )

        if self.dof_maps:
            print(f"\nDOF Maps: {len(self.dof_maps)}")
            for name, dofmap in self.dof_maps.items():
                percent = 100 * dofmap.ndof / self.Nnodes if self.Nnodes else 0.0
                print(f"  '{name}': {dofmap.ndof} DOFs / {self.Nnodes} nodes ({percent:.1f}%)")

        print("=" * 60 + "\n")


if __name__ == "__main__":
    """
    Standalone test/example for DomainManager with mixed element types.
    """
    print("DomainManager standalone test (mixed element types)\n")

    n_hex8 = 6000
    n_tet10 = 4000
    NELM = n_hex8 + n_tet10
    Nnodes = NELM * 2

    np.random.seed(42)

    conn_hex8 = np.random.randint(0, Nnodes, size=(n_hex8, 8), dtype=np.int32)
    conn_tet10 = np.random.randint(0, Nnodes, size=(n_tet10, 10), dtype=np.int32)

    conn_per_type = {0: conn_hex8, 1: conn_tet10}

    # etype 0 = hex8, 1 = tet10.
    etype_id = np.zeros(NELM, dtype=np.int32)
    etype_id[n_hex8:] = 1

    mat_id = np.random.randint(0, 3, size=NELM, dtype=np.int32)

    phys_id = np.zeros(NELM, dtype=np.int32)
    phys_id[:3000] = DomainManager.PHYS_ELASTIC
    phys_id[3000:6000] = DomainManager.PHYS_ELASTIC | DomainManager.PHYS_PLASTIC
    phys_id[6000:8000] = (
        DomainManager.PHYS_ELASTIC | DomainManager.PHYS_PLASTIC | DomainManager.PHYS_EOS
    )
    phys_id[8000:] = DomainManager.PHYS_ELASTIC | DomainManager.PHYS_PFF

    centroids = np.random.rand(NELM, 3).astype(np.float64) * 100.0

    dm = DomainManager(
        conn_per_type=conn_per_type,
        etype_id=etype_id,
        mat_id=mat_id,
        phys_id=phys_id,
        centroids=centroids,
        enable_permutation=True,
        enable_morton_sort=True,
        min_domain_size=100,
        nnodes=Nnodes,
    )

    dm.build_domains()

    dm.print_summary()

    for domain in dm.domains:
        conn = dm.get_domain_conn(domain.did)
        expected_nverts = dm.nverts_per_type[domain.etype]
        assert conn.shape == (domain.nelem, expected_nverts), (
            f"Domain {domain.did}: expected ({domain.nelem}, {expected_nverts}), got {conn.shape}"
        )
        print(f"  Domain {domain.did}: conn shape = {conn.shape}")

    dofmap_phi = dm.build_dof_map("phi", lambda d: d.has_physics(DomainManager.PHYS_PFF))

    dofmap_plastic = dm.build_dof_map(
        "plastic_vars", lambda d: d.has_physics(DomainManager.PHYS_PLASTIC)
    )

    dm.validate_all()

    stress_perm = np.random.rand(NELM, 6)
    stress_orig = dm.map_element_perm_to_orig(stress_perm)

    print("DomainManager test complete")
