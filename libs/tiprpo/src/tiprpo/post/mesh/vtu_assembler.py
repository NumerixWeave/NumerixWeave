"""Assemble ``.vtu`` series from :class:`~tiprpo.post.fast_dump.FastDumpManager` dumps.

:class:`VTUAssembler` combines :class:`QuadratureTable`, :class:`MeshTopology`,
:class:`SPRRecovery` and :class:`VTUWriter`. Voigt-6 fields are tensorial
``[xx, yy, zz, xy, xz, yz]`` and are written as row-major 3x3 (9 components).

A dump whose manifest carries ``quadrature`` (an element with its own point rule) is read
with that rule: its points, weights and shape functions, in the order of the dumped
per-point fields, and the cell average of a point field is its volume average (weight times
``|det J|`` on the undeformed mesh). Other dumps use the built-in rule of
:class:`QuadratureTable`, and the cell average is the plain mean of the points. A field whose
record gives its ``location`` (node, element or point) is placed by it, others by length.
"""

from __future__ import annotations

import itertools
import json
import warnings
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import taichi as ti

from tiprpo.post.mesh.spr_recovery import SPRMethod, SPRRecovery
from tiprpo.post.mesh.vtu_writer import VTUWriter
from tiprpo.pre.mesh.quadrature_table import QuadratureTable
from tiprpo.pre.mesh.topology import MeshTopology


@ti.data_oriented
class VTUAssembler:
    """Assemble per-step ``.vtu`` files (plus optional GP point clouds) and ``series.pvd``.

    ``Patch_Size`` is the node-patch ring depth; the SPR knobs are documented
    on :class:`SPRRecovery`.
    """

    def __init__(
        self,
        dump_dir: str | Path,
        out_dir: str | Path | None = None,
        SPR_order: str = "Linear",
        Patch_Size: int = 1,
        SPR_Method: str | SPRMethod = "ne",
        K_R: float = 3.5,
        MIN_ROWS_FACTOR: int = 2,
        BLEND_C: float = 10.0,
    ):
        self.dump = Path(dump_dir)
        self.out = Path(out_dir or (self.dump / "vtu"))
        self.out.mkdir(parents=True, exist_ok=True)

        with open(self.dump / "manifest.json") as f:
            self.m = json.load(f)
        if self.m.get("nverts") is None:
            # no element is assumed: the cells are read by this count
            raise ValueError(f"{self.dump / 'manifest.json'} does not give nverts")

        self.X0 = self._load_bin(self.dump / "X0.bin", dtype=np.float32).reshape(-1, 3)
        self.conn = self._load_bin(self.dump / "conn.bin", dtype=np.int32).reshape(
            -1, self.m["nverts"]
        )
        self.types = self._load_bin(self.dump / "types.bin", dtype=np.uint8).reshape(-1)
        self.Np = int(self.m["Np"])
        self.Ne = int(self.m["Ne"])
        self.nv = int(self.m["nverts"])
        self.nGP = self._point_count()
        self.SPR_order = SPR_order
        self.Patch_Size = int(Patch_Size)

        quadrature = self.m.get("quadrature")
        # Shares of each point in its element's volume, ``[e][q]``; None for the built-in
        # elements, whose cell averages are plain means of their points.
        self._point_shares: np.ndarray | None = None
        if quadrature is None:
            self._quad = QuadratureTable(nv=self.nv, nGP=self.nGP)
            self.Ng = self._quad.Ng
            self.dNg = self._quad.dNg
            self.GPs = self._quad.GPs
        else:
            self.Ng, self.dNg, self.GPs = self._recorded_quadrature(quadrature)
            self._point_shares = self._volume_shares(quadrature)
        if self.Ng is None or self.dNg is None or self.GPs is None:
            raise RuntimeError(
                "QuadratureTable did not populate Ng/dNg/GPs; cannot initialize VTUAssembler"
            )

        self._topo = MeshTopology(self.conn, self.Np)
        node_ptr_np, patch_elems_np = self._topo.build_node_patches_k_ring(k_ring=self.Patch_Size)
        ele_ptr_np, ele_patch_np = self._topo.build_element_patches_1ring()
        node_inc_ptr_np, node_inc_flat_np = self._topo.build_node_patches()

        # SPRRecovery owns every Taichi field; the attributes below alias them.
        self._spr = SPRRecovery(
            Np=self.Np,
            Ne=self.Ne,
            nv=self.nv,
            nGP=self.nGP,
            SPR_order=SPR_order,
            SPR_Method=SPR_Method,
            K_R=K_R,
            MIN_ROWS_FACTOR=MIN_ROWS_FACTOR,
            BLEND_C=BLEND_C,
            conn=self.conn,
            X0=self.X0,
            node_ptr=node_ptr_np,
            patch_elems=patch_elems_np,
            ele_ptr=ele_ptr_np,
            ele_patch=ele_patch_np,
            node_inc_ptr=node_inc_ptr_np,
            node_inc_elems=node_inc_flat_np,
            Ng=self.Ng,
        )

        self._writer = VTUWriter()

        self.spr_method = self._spr.spr_method
        self.SPR = self._spr.SPR
        self.gp_scalar = self._spr.gp_scalar
        self.gp_xyz = self._spr.gp_xyz
        self.nodal_out = self._spr.nodal_out
        self.cell_out = self._spr.cell_out
        self.first_bad = self._spr.first_bad
        self.bad_count = self._spr.bad_count
        self.TiConn = self._spr.TiConn
        self.Ticurr = self._spr.Ticurr
        self.node_ptr = self._spr.node_ptr
        self.patch_elems = self._spr.patch_elems
        self.h_scale = self._spr.h_scale
        self.N_g = self._spr.N_g
        self.NCOEF = self._spr.NCOEF

        self._node2ele_1ring: list[np.ndarray] | None = None
        self._node2ele_halo: dict[int, list[np.ndarray]] = {}

    def _point_count(self) -> int:
        """``nGP`` of the manifest. A dump written before the manifest gave it holds 8-node
        hexahedra with 8 points each, and is read so, with a warning; any other dump without
        it is refused, since its per-point fields cannot be read without the count."""
        n_gp = self.m.get("nGP")
        if n_gp is not None:
            return int(n_gp)
        if self.nv == 8 and set(np.unique(self.types).tolist()) <= {12}:
            warnings.warn(
                f"{self.dump / 'manifest.json'} does not give nGP; its 8-node hexahedra are "
                "read with 8 integration points each, as dumps without the count always were",
                UserWarning,
                stacklevel=3,
            )
            return 8
        raise ValueError(
            f"{self.dump / 'manifest.json'} does not give nGP, the number of integration "
            f"points of its {self.nv}-node cells; only a dump of 8-node hexahedra is read "
            "without it"
        )

    def _recorded_quadrature(self, quadrature) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``Ng``, ``dNg`` and ``GPs`` from the rule recorded in the manifest, as float32 like
        the built-in tables; ``ValueError`` when its sizes differ from the manifest's."""
        try:
            points, weights, N, dN = (
                np.asarray(quadrature[key], dtype=np.float64)
                for key in ("points", "weights", "N", "dN")
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"unreadable quadrature in {self.dump / 'manifest.json'}") from exc
        expected = {"points": (self.nGP, 3), "weights": (self.nGP,), "N": (self.nGP, self.nv),
                    "dN": (self.nGP, self.nv, 3)}  # fmt: skip
        for key, array in zip(expected, (points, weights, N, dN), strict=True):
            if array.shape != expected[key]:
                raise ValueError(
                    f"quadrature {key} in {self.dump / 'manifest.json'} has shape "
                    f"{array.shape}, expected {expected[key]} for nGP={self.nGP}, "
                    f"nverts={self.nv}"
                )
        GPs = np.column_stack([points, weights]).astype(np.float32)
        return N.astype(np.float32), dN.astype(np.float32), GPs

    def _volume_shares(self, quadrature) -> np.ndarray:
        """``w_q |det J_eq| / sum_q w_q |det J_eq|`` of every element and point of the recorded
        rule, in the undeformed configuration: the weights that make a cell average of point
        values a volume average. ``|det J|`` does not depend on which way round the cells'
        nodes are numbered."""
        weights = np.asarray(quadrature["weights"], dtype=np.float64)
        dN = np.asarray(quadrature["dN"], dtype=np.float64)
        corners = np.asarray(self.X0, dtype=np.float64)[self.conn]
        jacobians = np.einsum("eai,qak->eqik", corners, dN)
        volumes = weights * np.abs(np.linalg.det(jacobians))
        totals = volumes.sum(axis=1, keepdims=True)
        if not np.all(totals > 0.0):
            raise ValueError(f"an element of {self.dump} has no volume")
        return volumes / totals

    def assemble(
        self,
        deformed: bool = True,
        gp_mode: str = "gp_points",
        include_fields: Iterable[str] | None = None,
        exclude_fields: Iterable[str] | None = None,
        steps: Iterable[int] | None = None,
        do_SPR: bool = True,
        spr_fields: Iterable[str] | None = None,
    ) -> Path:
        """Write the ``.vtu``/``.pvd`` series and return the output directory.

        ``von_mises`` and ``green_lagrange`` are derived only when named in ``include_fields``.
        With ``deformed`` the points move by the step's nodal field ``U`` where there is one;
        a field named otherwise (tifem's ``displacement``) never moves them.
        """
        include = set(include_fields) if include_fields else None
        exclude = set(exclude_fields) if exclude_fields else set()
        steps_list = sorted(steps if steps is not None else self.m["steps"])
        derive_von_mises = self._should_derive_von_mises(include, exclude)
        derive_green_lagrange = self._should_derive_green_lagrange(include, exclude)
        warned_von_mises_no_gp = False

        if do_SPR:
            self._ensure_node_patches()
        pvd_entries: list[tuple[float, str]] = []

        for i, step in enumerate(steps_list):
            print(f"Assembling step {step} ({i + 1}/{len(steps_list)})...")
            sd = self.dump / f"step_{step:06d}"
            if not sd.exists():
                print(f"[warn] missing {sd}, skipping")
                continue

            step_meta = self._load_step_meta(sd)

            self._spr.compute_h_scale_ti()
            pts = self.X0.copy()
            U_path = sd / "U.bin"
            if deformed and U_path.exists():
                U = self._load_from_meta(sd, "U").astype(np.float32)
                if U.shape == pts.shape:
                    pts += U

            PD, CD, GP = self._collect_fields(
                sd,
                include,
                exclude,
                derive_von_mises=derive_von_mises,
                derive_green_lagrange=derive_green_lagrange,
            )

            if (
                derive_von_mises
                and do_SPR
                and "von_mises" in CD
                and "von_mises" not in GP
                and not warned_von_mises_no_gp
            ):
                print(
                    "[warn] derived 'von_mises' came from cell-averaged stress; "
                    "SPR requires GP-resolved stress and was skipped for this field"
                )
                warned_von_mises_no_gp = True

            for name, A in GP.items():
                CD.update(self._gp_to_cell_avg(name, A))

            if do_SPR and GP:
                self._spr.prep_reference_geometry(self.X0)
                self._spr.patch_stats()
                print("patch rows (max/min/avg):", *self._spr.patch_row_stats())
                gp_list = self._select_spr_fields(GP.keys(), spr_fields)
                spr_names = self._spr_names(GP.keys(), reserved=(*PD, *CD))
                if len(gp_list):
                    for name in gp_list:
                        GPshape = GP[name].shape
                        print(name, GPshape)
                        if len(GPshape) == 2:
                            self.gp_scalar.from_numpy(
                                GP[name].reshape(self.Ne, self.nGP).astype(np.float32)
                            )
                            self.SPR()
                            self._spr.inspect_nodal_out()
                            if self.bad_count[None] > 0:
                                print(
                                    f"[warn] SPR bad nodal values for field '{name}': "
                                    f"count={self.bad_count[None]}, first index={self.first_bad[None]}"
                                )
                            self._spr.average_nodal_to_cell()
                            CD[spr_names[name]] = self.cell_out.to_numpy()
                        elif len(GPshape) == 3 and GPshape[2] == 6:
                            for comp in range(6):
                                gp_comp = GP[name][:, :, comp].reshape(self.Ne, self.nGP)
                                self.gp_scalar.from_numpy(gp_comp.astype(np.float32))
                                self.SPR()
                                self._spr.inspect_nodal_out()
                                if self.bad_count[None] > 0:
                                    print(
                                        f"[warn] SPR bad nodal values for field '{name}' "
                                        f"component {comp}: count={self.bad_count[None]}, "
                                        f"first index={self.first_bad[None]}"
                                    )
                                self._spr.average_nodal_to_cell()
                                if comp == 0:
                                    spr_comp_array = self.cell_out.to_numpy()[:, None]
                                else:
                                    spr_comp_array = np.hstack(
                                        (spr_comp_array, self.cell_out.to_numpy()[:, None])
                                    )
                            CD[spr_names[name]] = self._expand_voigt6_to_9(spr_comp_array)

            vtu_name = self._make_vtu_filename(step_meta=step_meta, step=step)
            self._writer.write_vtu(self.out / vtu_name, pts, self.conn, self.types, PD, CD)
            pvd_entries.append((float(step_meta.get("time", i)), vtu_name))

            if gp_mode == "gp_points" and GP:
                gp_pts, gp_conn, gp_types, gp_arrays = self._make_gp_cloud(pts, GP)
                self._writer.write_vtu(
                    self.out / self._make_vtu_filename(step_meta=step_meta, step=step, gp=True),
                    gp_pts,
                    gp_conn,
                    gp_types,
                    gp_arrays,
                    {},
                )

        self._writer.write_pvd(self.out / "series.pvd", pvd_entries)
        return self.out

    @staticmethod
    def _format_time_token(time_value: float) -> str:
        return f"{float(time_value):.12e}".replace("+", "")

    @classmethod
    def _make_vtu_filename(cls, *, step_meta: dict, step: int, gp: bool = False) -> str:
        """``time_<t:.12e>_step_<step:06d>[_gp].vtu``; ``step_<step:06d>[_gp].vtu`` when the dump
        carries no time (``step`` is the dump's step index, not the enumeration index)."""
        suffix = "_gp" if gp else ""
        time_value = step_meta.get("time")
        if time_value is None:
            return f"step_{step:06d}{suffix}.vtu"
        return f"time_{cls._format_time_token(float(time_value))}_step_{step:06d}{suffix}.vtu"

    def patch_stats(self):
        self._spr.patch_stats()

    def pretabulate_hex20_Ng(self):
        """No-op: ``QuadratureTable`` tabulates in ``__init__``."""
        pass

    def build_node_patches(self):
        return self._topo.build_node_patches()

    def build_element_patches_1ring(self):
        return self._topo.build_element_patches_1ring()

    def build_node_patches_k_ring(self, k_ring: int = 1):
        return self._topo.build_node_patches_k_ring(k_ring=k_ring)

    def inspect_nodal_out(self):
        self._spr.inspect_nodal_out()

    def evaluate_GP_global_coords(self):
        self._spr.evaluate_GP_global_coords()

    def compute_h_scale_ti(self):
        self._spr.compute_h_scale_ti()

    def average_nodal_to_cell(self):
        self._spr.average_nodal_to_cell()

    def _prep_reference_geometry(self):
        self._spr.prep_reference_geometry(self.X0)

    def _ensure_node_patches(self):
        import scipy.sparse as sp

        if self._node2ele_1ring is None:
            if self.Ne == 0 or self.Np == 0:
                self._node2ele_1ring = [np.array([], dtype=np.int32) for _ in range(self.Np)]
            else:
                elem_idx = np.repeat(np.arange(self.Ne), self.nv)
                node_idx = self.conn.flatten()
                data = np.ones(len(elem_idx), dtype=bool)
                csr = sp.coo_matrix((data, (node_idx, elem_idx)), shape=(self.Np, self.Ne)).tocsr()
                self._node2ele_1ring = np.split(
                    csr.indices.astype(np.int32, copy=False), csr.indptr[1:-1]
                )
                self._node2ele_csr = csr

        if self.Patch_Size <= 1:
            self._node2ele_halo[1] = self._node2ele_1ring
            return

        if not hasattr(self, "_ele_adj"):
            if self.Ne == 0:
                self._ele_adj = []
            else:
                if not hasattr(self, "_node2ele_csr"):
                    elem_idx = np.repeat(np.arange(self.Ne), self.nv)
                    node_idx = self.conn.flatten()
                    data = np.ones(len(elem_idx), dtype=bool)
                    self._node2ele_csr = sp.coo_matrix(
                        (data, (node_idx, elem_idx)), shape=(self.Np, self.Ne)
                    ).tocsr()

                csr = self._node2ele_csr
                elem_elem = csr.T.dot(csr)
                elem_elem.setdiag(0)
                elem_elem.eliminate_zeros()
                elem_elem.sort_indices()
                self._ele_adj = np.split(
                    elem_elem.indices.astype(np.int32, copy=False), elem_elem.indptr[1:-1]
                )

        halo = [None] * self.Np
        for i in range(self.Np):
            cur = set(map(int, self._node2ele_1ring[i]))
            frontier = set(cur)
            for _ in range(1, self.Patch_Size):
                new_frontier = set()
                for e in frontier:
                    new_frontier.update(map(int, self._ele_adj[e]))
                frontier = new_frontier - cur
                cur |= new_frontier
            halo[i] = np.array(sorted(cur), dtype=np.int32)
        self._node2ele_halo[self.Patch_Size] = halo

    @staticmethod
    def _load_bin(path: Path, dtype) -> np.ndarray:
        return np.fromfile(path, dtype=dtype)

    @staticmethod
    def _load_step_meta(step_dir: Path) -> dict:
        with open(step_dir / "meta.json") as f:
            return json.load(f)

    def _load_from_meta(self, step_dir: Path, name: str) -> np.ndarray:
        meta = self._load_step_meta(step_dir)
        spec = meta["fields"][name]
        shp = tuple(spec["shape"])
        dt = np.dtype(spec["dtype"])
        return self._load_bin(step_dir / f"{name}.bin", dtype=dt).reshape(shp)

    def _collect_fields(
        self,
        step_dir: Path,
        include: set | None,
        exclude: set,
        *,
        derive_von_mises: bool = False,
        derive_green_lagrange: bool = False,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
        meta = self._load_step_meta(step_dir)
        PD, CD, GP = {}, {}, {}
        for name in meta["fields"]:
            if include and name not in include:
                continue
            if name in exclude:
                continue
            spec = meta["fields"][name]
            shp = tuple(spec["shape"])
            dt = np.dtype(spec["dtype"])
            arr = self._load_bin(step_dir / f"{name}.bin", dtype=dt).reshape(shp)
            location = spec.get("location")
            if location is not None:
                self._place_field(name, arr, location, PD, CD, GP)
            elif shp[0] == self.Np:
                norm = self._normalize_point_or_cell(arr)
                if norm is not None:
                    PD[name] = norm
            elif shp[0] == self.Ne:
                if len(shp) >= 2 and shp[1] == self.nGP:
                    GP[name] = arr
                else:
                    norm = self._normalize_point_or_cell(arr)
                    if norm is not None:
                        CD[name] = norm

        if (
            derive_von_mises
            and "von_mises" not in PD
            and "von_mises" not in CD
            and "von_mises" not in GP
        ):
            stress_spec = meta["fields"].get("stress")
            if stress_spec is not None:
                shp = tuple(stress_spec["shape"])
                dt = np.dtype(stress_spec["dtype"])
                stress = self._load_bin(step_dir / "stress.bin", dtype=dt).reshape(shp)
                target, values = self._derive_von_mises_field(stress)
                if target is not None:
                    assert values is not None
                    if target == "gp":
                        GP["von_mises"] = values
                    else:
                        CD["von_mises"] = values

        if (
            derive_green_lagrange
            and "green_lagrange" not in PD
            and "green_lagrange" not in CD
            and "green_lagrange" not in GP
        ):
            disp_name = "displacement" if "displacement" in meta["fields"] else "U"
            disp_spec = meta["fields"].get(disp_name)
            if disp_spec is not None:
                shp = tuple(disp_spec["shape"])
                dt = np.dtype(disp_spec["dtype"])
                displacement = self._load_bin(step_dir / f"{disp_name}.bin", dtype=dt).reshape(shp)
                target, values = self._derive_green_lagrange_field(displacement)
                if target is not None:
                    assert values is not None
                    GP["green_lagrange"] = values
        return PD, CD, GP

    def _place_field(self, name, arr, location, PD, CD, GP) -> None:
        """Put a field into the point (``PD``), cell (``CD``) or integration point (``GP``) data
        by the ``location`` its record gives; a field whose values have no VTK form is left
        out, as without the record. ``ValueError`` for a location the shape does not fit."""
        rows = self.Np if location == "node" else self.Ne
        if location not in ("node", "element", "point") or arr.shape[:1] != (rows,):
            raise ValueError(
                f"field {name!r} of shape {arr.shape} cannot have location {location!r} "
                f"(Np={self.Np}, Ne={self.Ne}, nGP={self.nGP})"
            )
        if location == "point":
            if arr.ndim < 2 or arr.shape[1] != self.nGP:
                raise ValueError(f"point field {name!r} of shape {arr.shape} has no nGP column")
            GP[name] = arr
            return
        norm = self._normalize_point_or_cell(arr)
        if norm is not None:
            (PD if location == "node" else CD)[name] = norm

    @staticmethod
    def _should_derive_von_mises(include: set[str] | None, exclude: set[str]) -> bool:
        """``von_mises`` is opt-in via ``include_fields``."""
        return include is not None and "von_mises" in include and "von_mises" not in exclude

    @staticmethod
    def _should_derive_green_lagrange(include: set[str] | None, exclude: set[str]) -> bool:
        """Green-Lagrange strain is opt-in via ``include_fields``."""
        if include is None:
            return False
        aliases = {"green_lagrange", "green_lagrange_strain"}
        return bool(include & aliases) and "green_lagrange" not in exclude

    @staticmethod
    def _select_spr_fields(gp_names: Iterable[str], spr_fields: Iterable[str] | None) -> list[str]:
        """Return the GP fields to smooth; requesting ``stress`` also selects ``von_mises``."""
        available = list(gp_names)
        if spr_fields is None:
            return available

        selected = [name for name in spr_fields if name in available]
        if (
            "von_mises" in available
            and "von_mises" not in selected
            and ("von_mises" in spr_fields or "stress" in spr_fields)
        ):
            selected.append("von_mises")
        return selected

    def _derive_von_mises_field(
        self, stress: np.ndarray
    ) -> tuple[str, np.ndarray] | tuple[None, None]:
        """Return ``("gp"|"cell", von Mises)``, or ``(None, None)`` for an unsupported layout."""
        if stress.ndim == 2 and stress.shape[1] == 6:
            return "cell", self._von_mises_from_voigt6(stress).astype(np.float32)[:, None]
        if stress.ndim == 3 and stress.shape[1:] == (3, 3):
            return "cell", self._von_mises_from_tensor33(stress).astype(np.float32)[:, None]
        if stress.ndim == 3 and stress.shape[2] == 6:
            vm = self._von_mises_from_voigt6(stress)
            if stress.shape[1] == self.nGP:
                return "gp", vm.astype(np.float32)
            if stress.shape[1] == 1:
                return "cell", vm[:, :1].astype(np.float32)
        if stress.ndim == 4 and stress.shape[2:] == (3, 3):
            vm = self._von_mises_from_tensor33(stress)
            if stress.shape[1] == self.nGP:
                return "gp", vm.astype(np.float32)
            if stress.shape[1] == 1:
                return "cell", vm[:, :1].astype(np.float32)
        return None, None

    def _derive_green_lagrange_field(
        self, displacement: np.ndarray
    ) -> tuple[str, np.ndarray] | tuple[None, None]:
        """Return GP Green-Lagrange strain (Voigt-6) from nodal displacement, F = I + grad_X u."""
        if displacement.ndim != 2 or displacement.shape != (self.Np, 3):
            return None, None

        strain_gp = np.empty((self.Ne, self.nGP, 6), dtype=np.float32)
        eye = np.eye(3, dtype=np.float64)
        for e in range(self.Ne):
            conn = self.conn[e]
            x_ref = np.asarray(self.X0[conn], dtype=np.float64)
            u_elem = np.asarray(displacement[conn], dtype=np.float64)
            for gp in range(self.nGP):
                dN_dxi = np.asarray(self.dNg[gp], dtype=np.float64)
                jac = x_ref.T @ dN_dxi
                dN_dX = np.linalg.solve(jac.T, dN_dxi.T).T
                grad_u = u_elem.T @ dN_dX
                F = eye + grad_u
                E = 0.5 * (F.T @ F - eye)
                strain_gp[e, gp] = np.array(
                    [E[0, 0], E[1, 1], E[2, 2], E[0, 1], E[0, 2], E[1, 2]],
                    dtype=np.float32,
                )
        return "gp", strain_gp

    @staticmethod
    def _von_mises_from_voigt6(stress: np.ndarray) -> np.ndarray:
        """Return von Mises stress for tensorial Voigt ``[xx, yy, zz, xy, xz, yz]``."""
        sxx = stress[..., 0]
        syy = stress[..., 1]
        szz = stress[..., 2]
        sxy = stress[..., 3]
        sxz = stress[..., 4]
        syz = stress[..., 5]
        return np.sqrt(
            0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
            + 3.0 * (sxy**2 + sxz**2 + syz**2)
        )

    @staticmethod
    def _von_mises_from_tensor33(stress: np.ndarray) -> np.ndarray:
        """Return von Mises equivalent stress for symmetric ``3x3`` tensors."""
        mean = np.trace(stress, axis1=-2, axis2=-1) / 3.0
        dev = stress - mean[..., None, None] * np.eye(3, dtype=stress.dtype)
        return np.sqrt(1.5 * np.sum(dev * dev, axis=(-2, -1)))

    @staticmethod
    def _spr_names(names: Iterable[str], reserved: Iterable[str] = ()) -> dict[str, str]:
        """Cell array of the recovered nodal values of each point field of ``names``.

        ``<base>_cell_spr`` for ``<base>_gp``, else ``<name>_cell_spr``. A name already used by
        a field, by a cell average (:meth:`_gp_to_cell_avg`), by ``reserved`` or by another
        recovered field is not taken: the field's whole name is tried next (``p_gp_cell_spr``
        beside ``p``), then a number is added.
        """
        names = list(names)
        taken = {*names, *(f"{n.removesuffix('_gp')}_cell" for n in names), *reserved}
        chosen = {}
        for name in sorted(names, key=lambda n: n.endswith("_gp")):
            candidates = itertools.chain(
                (f"{name.removesuffix('_gp')}_cell_spr", f"{name}_cell_spr"),
                (f"{name}_cell_spr_{k}" for k in itertools.count(2)),
            )
            chosen[name] = next(c for c in candidates if c not in taken)
            taken.add(chosen[name])
        return {name: chosen[name] for name in names}

    def _gp_to_cell_avg(self, name: str, A: np.ndarray) -> dict[str, np.ndarray]:
        """The cell average of the point field ``name``: a volume average (weights times
        ``|det J|``) when the dump records the element's rule, else the plain mean of the
        points."""
        base = f"{name.removesuffix('_gp')}_cell" if name.endswith("_gp") else name
        if A.ndim == 2 and A.shape[1] == self.nGP:
            return {base: self._point_mean(A).astype(np.float32)[:, None]}
        if A.ndim == 3 and A.shape[1:] == (self.nGP, 3):
            return {base: self._point_mean(A).astype(np.float32)}
        if A.ndim == 3 and A.shape[1:] == (self.nGP, 6):
            Vavg6 = self._point_mean(A.reshape(self.Ne, self.nGP, 6)).astype(np.float32)
            return {base: self._expand_voigt6_to_9(Vavg6)}
        if A.ndim == 4 and A.shape[1:] == (self.nGP, 3, 3):
            return {base: self._point_mean(A.reshape(self.Ne, self.nGP, 9)).astype(np.float32)}
        return {}

    def _point_mean(self, A: np.ndarray) -> np.ndarray:
        """Mean over axis 1 (the points) of ``A [e][q]...``, by volume shares when known."""
        shares = getattr(self, "_point_shares", None)
        if shares is None:
            return A.mean(axis=1)
        values = np.asarray(A, dtype=np.float64)
        return np.einsum("eq,eq...->e...", shares, values)

    @staticmethod
    def _expand_voigt6_to_9(A: np.ndarray) -> np.ndarray:
        """Voigt [xx,yy,zz,xy,xz,yz] -> 3x3 flattened row-major (9 cols)."""
        N = A.shape[0]
        out = np.zeros((N, 9), dtype=np.float32)
        xx, yy, zz, xy, xz, yz = [A[:, i].astype(np.float32, copy=False) for i in range(6)]
        out[:, 0] = xx
        out[:, 4] = yy
        out[:, 8] = zz
        out[:, 1] = xy
        out[:, 3] = xy
        out[:, 2] = xz
        out[:, 6] = xz
        out[:, 5] = yz
        out[:, 7] = yz
        return out

    def _normalize_point_or_cell(self, A: np.ndarray) -> np.ndarray | None:
        if A.ndim == 1:
            return A.astype(np.float32)[:, None]
        if A.ndim == 2:
            if A.shape[1] in (1, 3, 9):
                return A.astype(np.float32)
            if A.shape[1] == 6:
                return self._expand_voigt6_to_9(A)
            return None
        if A.ndim == 3 and A.shape[1] == 1:
            return self._normalize_point_or_cell(A[:, 0, :])
        if A.ndim == 3 and A.shape[1:] == (3, 3):
            return A.reshape(-1, 9).astype(np.float32)
        return None

    def _make_gp_cloud(self, pts: np.ndarray, GP: dict[str, np.ndarray]):
        """One VTK vertex per integration point, at its place ``sum_a N_a(xi_q) x_a`` in the
        configuration ``pts``, with the point values; points in the order of the dump."""
        shape = np.asarray(self.Ng, dtype=np.float64)
        places = np.einsum("qa,eai->eqi", shape, np.asarray(pts, dtype=np.float64)[self.conn])
        gp_pts = places.reshape(-1, 3).astype(np.float32)
        n = gp_pts.shape[0]
        gp_conn = np.arange(n, dtype=np.int32).reshape(-1, 1)
        gp_types = np.full(n, 1, np.uint8)
        arrays = {
            "elem_id": np.repeat(np.arange(self.Ne, dtype=np.int32), self.nGP)[:, None],
            "gp_id": np.tile(np.arange(self.nGP, dtype=np.int32), self.Ne)[:, None],
        }
        for name, A in GP.items():
            if A.ndim == 2:
                arrays[name] = A.reshape(-1, 1).astype(np.float32)
            elif A.ndim == 3 and A.shape[2] in (3, 9):
                arrays[name] = A.reshape(-1, A.shape[2]).astype(np.float32)
            elif A.ndim == 3 and A.shape[2] == 6:
                arrays[name] = self._expand_voigt6_to_9(A.reshape(-1, 6))
            elif A.ndim == 4 and A.shape[2:] == (3, 3):
                arrays[name] = A.reshape(-1, 9).astype(np.float32)
        return gp_pts, gp_conn, gp_types, arrays

    @staticmethod
    def _write_pvd(path: str | Path, entries: Iterable[tuple[float, str]]):
        VTUWriter.write_pvd(path, entries)
