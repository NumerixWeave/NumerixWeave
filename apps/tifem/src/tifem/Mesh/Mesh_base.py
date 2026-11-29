"""Mesh reading and domain bookkeeping: ``MeshClass_base``.

meshio tet names are normalised to tifem's "tetrahedron"/"tetrahedron10"; region IDs
come from cell-set names (``_resolve_region_id``).
"""

import logging
import re

import meshio
import numpy as np
import taichi as ti

from tifem.Mesh.DomainManager import DomainManager

logger = logging.getLogger(__name__)


# meshio names tets "tetra"/"tetra10"; tifem uses "tetrahedron"/"tetrahedron10". Normalise
# at read time, otherwise tet meshes silently load with NELM=0.
_MESHIO_CELL_TYPE_ALIASES = {
    "tetra": "tetrahedron",
    "tetra10": "tetrahedron10",
}


def _canonical_cell_type(cell_type: str) -> str:
    """Map a meshio cell-type name to tifem's canonical element-type name."""
    return _MESHIO_CELL_TYPE_ALIASES.get(cell_type, cell_type)


def _resolve_region_id(set_name: str, fallback_index: int) -> int:
    """Map a meshio cell-set name to an integer region ID.

    Tries, in order: a plain integer; ``gmsh:physical:<N>``, ``region_<N>``, ``Physical_<N>``,
    ``Surface_<N>[_*]`` / ``Volume_<N>[_*]``; else ``fallback_index`` (with a warning).
    """
    try:
        return int(set_name)
    except ValueError:
        pass

    _PATTERNS = [
        re.compile(r"^gmsh:physical:(\d+)$", re.IGNORECASE),
        re.compile(r"^region[_\s](\d+)", re.IGNORECASE),
        re.compile(r"^physical[_\s](\d+)", re.IGNORECASE),
        re.compile(r"^(?:surface|volume)[_\s](\d+)", re.IGNORECASE),
    ]
    for pat in _PATTERNS:
        m = pat.match(set_name)
        if m:
            return int(m.group(1))

    logger.warning(
        "Cell-set name %r could not be parsed to an integer region ID. "
        "Falling back to enumeration index %d. "
        "If this is wrong, rename the physical group in the mesh file to a plain integer.",
        set_name,
        fallback_index,
    )
    return fallback_index


"""
A newer version, adding a sort by material ID along with element type
"""


@ti.data_oriented
class MeshClass_base:
    """Mesh reader and element/material domain bookkeeping for tifem.

    ``El_dict[etype]`` holds connectivity, counts and the global element offset per element
    type; ``domains`` is keyed by (element_type_name, material_id). Coordinates are scaled
    by ``factor`` (default 1e-3, mm -> m).
    """

    def __init__(self, mesh_path, factor=1e-3, dim=3, *, mesh_selected=False):
        """Read ``mesh_path`` (any meshio format) and build the element-type tables."""
        self.float_ti = ti.f64
        self.surfaces = {}
        self.El_dict = {}
        self.dim = dim
        self._mesh_selected = mesh_selected
        self.supported_elements = [
            "tetrahedron",
            "tetrahedron10",
            "hexahedron",
            "hexahedron20",
        ]
        self.read_mesh(mesh_path, factor=factor)

        self._build_el_type_of_elem()

        # (el_type_name, mat_id) -> {"elem_idx": ti.field, "gp_idx": ti.field, "size": int}
        self.domains = {}

    def get_connectivity_per_type(self) -> dict[int, np.ndarray]:
        """Connectivity per integer element-type id, as DomainManager expects."""
        self._ensure_etype_tables()
        result = {}
        for et_name in self.el_type_names:
            et_id = self._etype_name_to_id[et_name]
            result[et_id] = self.El_dict[et_name]["connectivity"]
        return result

    def get_etype_id_array(self) -> np.ndarray:
        """(NELM,) int32 element-type id per global element."""
        return self.el_type_idx_of_elem.copy()

    def compute_centroids(self) -> np.ndarray:
        """(NELM, 3) float64 element centroids."""
        centroids = np.zeros((self.NELM, 3), dtype=np.float64)
        for et_name in self.el_type_names:
            conn = self.El_dict[et_name]["connectivity"]
            n_elems = self.El_dict[et_name]["num_els"]
            offset = self.El_dict[et_name]["global_offset"]
            centroids[offset : offset + n_elems] = self.XYZnp[conn].mean(axis=1)
        return centroids

    def build_domain_manager(self, mat_id_array, phys_id_array, **kwargs):
        """Build and validate a DomainManager over (etype, material, physics) for branch-free kernels.

        ``mat_id_array`` and ``phys_id_array`` are (NELM,) int32 (physics as a bitmask); extra
        keyword arguments go to ``DomainManager``.
        """
        self.domain_manager = DomainManager(
            conn_per_type=self.get_connectivity_per_type(),
            etype_id=self.get_etype_id_array(),
            mat_id=mat_id_array,
            phys_id=phys_id_array,
            centroids=self.compute_centroids(),
            nnodes=self.Nnodes,
            **kwargs,
        )
        self.domain_manager.build_domains()
        self.domain_manager.validate_all()
        return self.domain_manager

    def read_mesh(self, mesh_path, factor):
        """Read the mesh with meshio; ``factor=None`` skips coordinate scaling."""
        mesh = meshio.read(mesh_path)
        element_types = list(mesh.cells_dict.keys())
        logger.info(f"Element types in mesh file: {element_types}")
        sets_dict = list(mesh.cell_sets_dict.keys())
        logger.debug(f"Cell sets: {sets_dict}")

        self.N_el_types = 0
        self.NELM = 0
        self.el_type_names = []
        self.El_dict = {}

        global_el_offset = 0
        for _i, c in enumerate(mesh.cells):
            et = _canonical_cell_type(c.type)
            if (
                getattr(self, "_mesh_selected", False)
                and c.dim == 3
                and et not in self.supported_elements
            ):
                raise NotImplementedError(f"Unsupported volume element block {et!r}")
            if et in self.supported_elements:
                if getattr(self, "_mesh_selected", False) and et in self.El_dict:
                    raise NotImplementedError(
                        f"mesh.element_type='mesh' requires one mesh block per bulk type; "
                        f"found repeated {et!r} blocks"
                    )
                self.N_el_types += 1
                self.el_type_names.append(et)
                self.El_dict[et] = {}
                conn = c.data.astype(np.int32)
                self.El_dict[et]["connectivity"] = conn
                self.El_dict[et]["num_els"] = conn.shape[0]
                self.El_dict[et]["el_nverts"] = conn.shape[1]
                self.El_dict[et]["global_offset"] = global_el_offset
                self.El_dict[et]["cell_sets"] = {}
                global_el_offset += conn.shape[0]
                self.NELM += conn.shape[0]
                logger.info(
                    f"Element type: {et}, Elements: {conn.shape[0]}, Vertices/element: {conn.shape[1]}"
                )

        logger.info(f"Mesh summary: {self.N_el_types} element types, {self.NELM} total elements")
        logger.debug(f"Element types: {self.el_type_names}")

        # Region IDs are assigned only to cell sets that touch a supported volume type; face-only
        # sets would collide with volume IDs through the fallback and carry no material. Face
        # groups reach BCs through self.surfaces below.
        _resolved: dict[int, str] = {}
        fallback_idx = 0
        for set_name, et_map in mesh.cell_sets_dict.items():
            has_volume_cells = any(
                _canonical_cell_type(et_name) in self.El_dict
                and local_indices is not None
                and len(local_indices) > 0
                for et_name, local_indices in et_map.items()
            )
            if not has_volume_cells:
                logger.debug(
                    "Cell-set %r has no supported volume elements; "
                    "skipping region-id assignment (face groups are "
                    "exposed via self.surfaces).",
                    set_name,
                )
                continue

            region_id = _resolve_region_id(set_name, fallback_idx)
            fallback_idx += 1
            logger.info("Cell-set %r resolved to region_id=%d", set_name, region_id)

            # Two set names mapping to one region ID is a mesh error.
            if region_id in _resolved and _resolved[region_id] != set_name:
                raise ValueError(
                    f"Two cell-set names map to the same integer region ID {region_id}: "
                    f"{_resolved[region_id]!r} and {set_name!r}. "
                    "Fix the mesh file so each physical group has a unique numeric tag."
                )
            _resolved[region_id] = set_name

            for et_name, local_indices in et_map.items():
                et_name = _canonical_cell_type(et_name)
                if et_name not in self.El_dict:
                    continue
                if local_indices is None or len(local_indices) == 0:
                    continue
                self.El_dict[et_name]["cell_sets"][region_id] = np.asarray(
                    local_indices, dtype=np.int32
                )
        self.Nnodes = mesh.points.shape[0]
        logger.info(f"Number of nodes: {self.Nnodes}")
        self.XYZnp = mesh.points.astype(np.float64)
        if factor:
            self.XYZnp = self.XYZnp * factor
            logger.debug(f"Applied coordinate scaling factor: {factor}")

        self.point_sets: dict[str, np.ndarray] = {}
        if hasattr(mesh, "point_sets") and mesh.point_sets:
            for name, indices in mesh.point_sets.items():
                self.point_sets[name] = np.asarray(indices, dtype=np.int32)
            logger.info(f"Point sets loaded: {sorted(self.point_sets.keys())}")

        # self.surfaces[name] -> (Nf, n_face_verts) face connectivity for face-aware BCs, built
        # from cell sets of face types (quad / tri). Bespoke subclasses set it themselves.
        face_types = ("quad", "quad8", "triangle", "triangle6")
        for set_name, et_map in mesh.cell_sets_dict.items():
            face_arrays: list[np.ndarray] = []
            for et_name, local_indices in et_map.items():
                if et_name not in face_types:
                    continue
                if local_indices is None or len(local_indices) == 0:
                    continue
                for cell_block in mesh.cells:
                    if cell_block.type == et_name:
                        face_arrays.append(
                            cell_block.data[np.asarray(local_indices)].astype(np.int32)
                        )
                        break
            if face_arrays:
                self.surfaces[set_name] = (
                    face_arrays[0] if len(face_arrays) == 1 else np.concatenate(face_arrays, axis=0)
                )
        if self.surfaces:
            logger.info(f"Surfaces loaded: {sorted(self.surfaces.keys())}")

    def populate_cohesive_block(self, cohesive_block: str) -> bool:
        """Register an authored cohesive interface block into ``El_dict`` from the face surfaces.

        The mesh authors two coincident face sets, ``<cohesive_block>`` (bottom) and
        ``<cohesive_block>_top`` (row-paired); they are joined into the (n_elem, 2*nface)
        bottom-then-top connectivity ``CohesiveInterface`` expects. A single set that is already
        2*nface wide is taken as is. The block is kept out of ``el_type_names`` / ``NELM`` so
        bulk domain assignment never counts it. Returns False if the set is not found.
        see lesson L027
        """
        if not cohesive_block:
            return False

        if cohesive_block in self.El_dict:
            return True

        surfaces = getattr(self, "surfaces", None) or {}
        bottom = surfaces.get(cohesive_block)
        if bottom is None:
            return False

        bottom = np.asarray(bottom, dtype=np.int32)
        if bottom.ndim != 2:
            raise RuntimeError(
                f"Cohesive surface set {cohesive_block!r} must be a 2-D face "
                f"array (n_elem, nface); got ndim={bottom.ndim}, "
                f"shape={bottom.shape}."
            )

        # Top-face set is "<block>_top", matched case-insensitively (meshio may change case).
        top_name = f"{cohesive_block}_top"
        top = surfaces.get(top_name)
        if top is None:
            _wanted = top_name.casefold()
            top_name = next((k for k in surfaces if k.casefold() == _wanted), top_name)
            top = surfaces.get(top_name)
        if top is None:
            # A single set is accepted only at paired width (even, >= 8: quad4 -> 8, quad8 -> 16).
            if bottom.shape[1] % 2 == 0 and bottom.shape[1] >= 8:
                connectivity = bottom
            else:
                raise RuntimeError(
                    f"Cohesive block {cohesive_block!r}: found a single surface "
                    f"set with width {bottom.shape[1]} (not a paired 2*nface "
                    "connectivity), and no companion top-face set "
                    f"{cohesive_block}_top in mesh.surfaces "
                    f"(available: {sorted(surfaces.keys())!r}). Author the "
                    "interface as two coincident face sets "
                    f"{cohesive_block!r} (bottom) + {cohesive_block}_top (top), "
                    "or provide a single pre-paired (n_elem, 2*nface) block."
                )
        else:
            top = np.asarray(top, dtype=np.int32)
            if top.shape != bottom.shape:
                raise RuntimeError(
                    f"Cohesive block {cohesive_block!r}: bottom face set "
                    f"{cohesive_block!r} has shape {bottom.shape} but top face "
                    f"set {top_name!r} has shape {top.shape}; the two coincident "
                    "face sets must have identical shape (same element count and "
                    "same per-face node count) for column-wise bottom-then-top "
                    "pairing."
                )
            connectivity = np.concatenate([bottom, top], axis=1).astype(np.int32)

        self.El_dict[cohesive_block] = {
            "connectivity": connectivity,
            "num_els": int(connectivity.shape[0]),
            "el_nverts": int(connectivity.shape[1]),
            "global_offset": None,
            "cell_sets": {},
        }
        logger.info(
            "Cohesive block %r populated into El_dict: %d elements, "
            "%d nodes/element (2*nface paired). Kept OUT of el_type_names/NELM "
            "(bulk-exclusion invariant).",
            cohesive_block,
            connectivity.shape[0],
            connectivity.shape[1],
        )
        return True

    def get_nodes_by_region(self, name: str) -> np.ndarray | None:
        """Return node indices for a named point set, or None if not found."""
        return self.point_sets.get(name)

    def get_region_names(self) -> list[str]:
        """Return sorted list of available point set / region names."""
        return sorted(self.point_sets.keys())

    def _build_el_type_of_elem(self):
        """Map each global element id to its element-type name and index."""
        self.el_type_of_elem = np.empty(self.NELM, dtype=object)
        self.el_type_idx_of_elem = np.empty(self.NELM, dtype=np.int32)
        et_index_map = {et: i for i, et in enumerate(self.el_type_names)}
        for et in self.el_type_names:
            n = self.El_dict[et]["num_els"]
            off = self.El_dict[et]["global_offset"]
            self.el_type_of_elem[off : off + n] = et
            self.el_type_idx_of_elem[off : off + n] = et_index_map[et]

    def build_domains_from_gp_csv(self, gp_mat_csv_path):
        """Build ``domains`` from a CSV or .npy table of per-Gauss-point material IDs.

        Rows are ``elem_id, mat_id_gp0, ..., mat_id_gpN`` (0-based element IDs; -1 marks an
        unused GP). Raises ``ValueError`` on out-of-range or duplicate element IDs.
        """
        self._invalidate_domain_cache()

        if gp_mat_csv_path.endswith(".npy"):
            raw = np.load(gp_mat_csv_path)
        else:
            raw = np.loadtxt(gp_mat_csv_path, delimiter=",", dtype=np.int64)

        if raw.ndim == 1:
            raw = raw[None, :]

        elem_ids = raw[:, 0].astype(np.int64)
        mat_cols = raw[:, 1:]
        n_rows, n_gp_cols = mat_cols.shape

        if elem_ids.max() >= self.NELM or elem_ids.min() < 0:
            raise ValueError(
                f"Element IDs in file are out of range [0, {self.NELM - 1}]. "
                f"Found range: [{elem_ids.min()}, {elem_ids.max()}]"
            )

        unique_elem_ids, counts = np.unique(elem_ids, return_counts=True)
        if len(unique_elem_ids) != len(elem_ids):
            duplicates = unique_elem_ids[counts > 1]
            raise ValueError(
                f"CSV contains {len(elem_ids) - len(unique_elem_ids)} duplicate element IDs. "
                f"First few duplicates: {duplicates[:5]}"
            )

        gp_indices = np.arange(n_gp_cols)

        elem_ids_long = np.repeat(elem_ids, n_gp_cols)
        gp_ids_long = np.tile(gp_indices, n_rows)
        mat_ids_long = mat_cols.flatten()

        valid_mask = mat_ids_long >= 0
        elem_ids_final = elem_ids_long[valid_mask]
        gp_ids_final = gp_ids_long[valid_mask]
        mat_ids_final = mat_ids_long[valid_mask]

        # int32 type indices keep np.unique off object dtype.
        el_type_indices_final = self.el_type_idx_of_elem[elem_ids_final]

        # Integer-only structured keys so np.unique stays in C.
        dt = np.dtype([("el_type_idx", np.int32), ("mat_id", mat_ids_final.dtype)])
        domain_keys_arr = np.empty(len(el_type_indices_final), dtype=dt)
        domain_keys_arr["el_type_idx"] = el_type_indices_final
        domain_keys_arr["mat_id"] = mat_ids_final

        unique_domain_keys, inverse_indices = np.unique(domain_keys_arr, return_inverse=True)

        self.domains = {}
        for i, key_tuple in enumerate(unique_domain_keys):
            et_name = self.el_type_names[int(key_tuple["el_type_idx"])]
            key = (et_name, int(key_tuple["mat_id"]))
            mask = inverse_indices == i
            count = np.sum(mask)

            dom = {}
            dom["size"] = count
            dom["elem_idx"] = ti.field(dtype=ti.i32, shape=(count,))
            dom["gp_idx"] = ti.field(dtype=ti.i32, shape=(count,))

            dom["elem_idx"].from_numpy(elem_ids_final[mask].astype(np.int32))
            dom["gp_idx"].from_numpy(gp_ids_final[mask].astype(np.int32))

            self.domains[key] = dom

        logger.info(
            f"Built {len(self.domains)} domains from {n_rows} elements with {n_gp_cols} GPs each"
        )
        logger.debug(
            f"Domain keys: {list(self.domains.keys())[:10]}..."
            if len(self.domains) > 10
            else f"Domain keys: {list(self.domains.keys())}"
        )

    def _ensure_etype_tables(self):
        """Build the element-type id <-> name tables (from ``el_type_names``, else ``El_dict``)."""
        if hasattr(self, "_etype_id_to_name") and hasattr(self, "_etype_name_to_id"):
            return

        if hasattr(self, "el_type_names") and self.el_type_names:
            et_names = list(self.el_type_names)
        else:
            et_names = sorted(getattr(self, "El_dict", {}).keys())

        self._etype_id_to_name = dict(enumerate(et_names))
        self._etype_name_to_id = {n: i for i, n in enumerate(et_names)}

    def _etype_name(self, etid: int) -> str:
        self._ensure_etype_tables()
        return self._etype_id_to_name[int(etid)]

    def _etype_id(self, etname: str) -> int:
        self._ensure_etype_tables()
        return self._etype_name_to_id[etname]

    def get_domain_handle(self, el_type_name, mat_id):
        """Return (elem_idx_field, gp_idx_field, size) for a domain, or (None, None, 0)."""
        key = (el_type_name, int(mat_id))
        if key not in self.domains:
            return None, None, 0
        d = self.domains[key]
        return d["elem_idx"], d["gp_idx"], d["size"]

    def get_material_ids(self, el_type_name=None):
        """Sorted unique material IDs, optionally for one element type."""
        if not self.domains:
            return []

        if el_type_name:
            return sorted({mat_id for (et, mat_id) in self.domains if et == el_type_name})
        return sorted({mat_id for (_, mat_id) in self.domains})

    def get_element_types_with_domains(self):
        """Sorted element-type names that have domains."""
        if not self.domains:
            return []
        return sorted({et for (et, _) in self.domains})

    def get_domain_element_count(self, el_type_name, mat_id):
        """Number of unique elements in a domain (0 if absent)."""
        key = (el_type_name, int(mat_id))
        if key not in self.domains:
            return 0
        elems = self.domains[key]["elem_idx"].to_numpy()
        return len(np.unique(elems))

    def iter_domains(self):
        """Yield (element_type_name, material_id, domain_dict) for every domain."""
        for (et, mid), dom in self.domains.items():
            yield et, mid, dom

    def has_domain(self, el_type_name, mat_id):
        """True if a domain exists for this element type and material ID."""
        return (el_type_name, int(mat_id)) in self.domains

    def domain_stats(self, use_cache=True):
        """Per-domain statistics: {etype: {mat_id: {pairs, num_elements, sample_elems, sample_pairs}}}."""
        if use_cache and hasattr(self, "_cached_domain_stats"):
            return self._cached_domain_stats

        if not getattr(self, "domains", None):
            return {}

        summary = {}
        for (etname, mat_id), dom in self.domains.items():
            if etname not in summary:
                summary[etname] = {}

            elems_np = dom["elem_idx"].to_numpy()
            gps_np = dom["gp_idx"].to_numpy()

            pairs = elems_np.size
            uniq_elems = np.unique(elems_np)
            num_elements = uniq_elems.size

            k = min(8, pairs)
            if k > 0:
                sample_idx = np.linspace(0, pairs - 1, num=k, dtype=int)
                sample_pairs = np.stack([elems_np[sample_idx], gps_np[sample_idx]], axis=1)
                sample_elems = uniq_elems[: min(8, num_elements)]
            else:
                sample_pairs = np.empty((0, 2), dtype=np.int32)
                sample_elems = np.empty((0,), dtype=np.int32)

            summary[etname][int(mat_id)] = {
                "pairs": int(pairs),
                "num_elements": int(num_elements),
                "sample_elems": sample_elems,
                "sample_pairs": sample_pairs,
            }

        if use_cache:
            self._cached_domain_stats = summary
        return summary

    def _invalidate_domain_cache(self):
        """Drop cached domain statistics after the domains are rebuilt."""
        if hasattr(self, "_cached_domain_stats"):
            del self._cached_domain_stats

    def print_domain_summary(self):
        """Print domain sizes grouped by element type and material ID."""
        if not getattr(self, "domains", None):
            print("\n[Domain Summary] No domains found. Build them first.")
            return

        by_etname = {}
        for etname, mat_id in self.domains:
            by_etname.setdefault(etname, set()).add(int(mat_id))

        print("\n" + "=" * 70)
        print("DOMAIN SUMMARY (by element type, then by material id)")
        print("=" * 70)

        grand_pairs = 0
        grand_elems = set()

        for etname in sorted(by_etname.keys()):
            print(f"\nElement Type: {etname}")
            print("-" * 70)

            type_pairs = 0
            type_elems = set()

            for mat_id in sorted(by_etname[etname]):
                dom = self.domains[(etname, mat_id)]

                elems_np = dom["elem_idx"].to_numpy()
                pairs = int(elems_np.size)
                uniq_elems = set(np.unique(elems_np).tolist())

                type_pairs += pairs
                type_elems |= uniq_elems

                print(f"  Material {mat_id:6d} | elems: {len(uniq_elems):7d} | pairs: {pairs:9d}")

            grand_pairs += type_pairs
            grand_elems |= type_elems
            print("-" * 70)
            print(f"  Totals for {etname}: elems: {len(type_elems):7d} | pairs: {type_pairs:9d}")

        print("\n" + "=" * 70)
        print(f"GLOBAL TOTALS | unique elems: {len(grand_elems):7d} | pairs: {grand_pairs:9d}")
        print("=" * 70)


"""
A small test to build domains from a CSV file and mesh using the above MeshClass_base
we build a csv file for testing containing 82308 rows and 9 columns
each row contains element id and 8 material ids for 8 gauss points
which are random integer between 1 and 4
"""
