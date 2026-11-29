"""Structured HEX8 block mesh and 00_elastic_smoke config builder for hp_multigrid tests.

``StructuredHex8Mesh`` is an N x N x N HEX8 cube backed by the demo's
``gen_mesh.build_arrays`` and exposes the mesh surface ``UnifiedSimManager``
reads. ``smoke_raw_config`` loads ``examples/fem/demos/00_elastic_smoke`` and
applies the edits the hp_multigrid tests need (preconditioner choice,
integration rule, symmetry BCs, one step, no output).
"""

from __future__ import annotations

import gc
import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def demo_dir() -> Path:
    """Locate ``examples/fem/demos/00_elastic_smoke`` by walking up from here."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "examples" / "fem" / "demos" / "00_elastic_smoke"
        if (candidate / "config.yaml").is_file():
            return candidate
    raise FileNotFoundError(
        "could not locate examples/fem/demos/00_elastic_smoke from the test file"
    )


def _gen_mesh_module():
    """Import the demo's ``gen_mesh.py`` (the structured-block generator)."""
    gen_path = demo_dir() / "gen_mesh.py"
    if not gen_path.is_file():
        raise FileNotFoundError(f"missing structured-block generator: {gen_path}")
    spec = importlib.util.spec_from_file_location("_hpmg_gen_mesh", gen_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class StructuredHex8Mesh:
    """N x N x N HEX8 cube exposing the mesh surface ``UnifiedSimManager`` reads.

    Backed by the demo's ``gen_mesh.build_arrays`` so the refined sweep and the
    shipped demo come from ONE generator. Same mesh-object contract as
    ``_helpers.tiny_hex8_mesh.InMemoryHex8Mesh``.
    """

    def __init__(self, n: int) -> None:
        gen = _gen_mesh_module()
        points, cells, point_sets = gen.build_arrays(n)
        self.n = int(n)
        self.XYZnp = np.ascontiguousarray(points, dtype=np.float64)
        conn = np.ascontiguousarray(cells, dtype=np.int32)

        self.NELM = int(conn.shape[0])
        self.Nnodes = int(self.XYZnp.shape[0])
        self.el_type_names = ["hexahedron"]
        self.N_el_types = 1
        self.El_dict = {
            "hexahedron": {
                "connectivity": conn,
                "num_els": self.NELM,
                "el_nverts": 8,
                "global_offset": 0,
                "cell_sets": {0: np.arange(self.NELM, dtype=np.int32)},
            }
        }
        self.surfaces: dict[str, np.ndarray] = {}
        self.point_sets = {k: v.astype(np.int32) for k, v in point_sets.items()}

    def get_nodes_by_region(self, name: str) -> np.ndarray | None:
        return self.point_sets.get(name)

    def get_region_names(self) -> list[str]:
        return sorted(self.point_sets)

    def get_connectivity_per_type(self) -> dict[int, np.ndarray]:
        return {0: self.El_dict["hexahedron"]["connectivity"]}

    def get_etype_id_array(self) -> np.ndarray:
        return np.zeros(self.NELM, dtype=np.int32)

    def compute_centroids(self) -> np.ndarray:
        conn = self.El_dict["hexahedron"]["connectivity"]
        return self.XYZnp[conn].mean(axis=1)

    def build_domain_manager(
        self, mat_id_array: np.ndarray, phys_id_array: np.ndarray, **kwargs: Any
    ):
        from tifem.Mesh.DomainManager import DomainManager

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


def hp_multigrid_options() -> dict[str, Any]:
    """The ``hp_multigrid`` options block (smoother_steps=3 gave the flat curve)."""
    return {
        "theta": 0.08,
        "smoother_steps": 3,
        "max_coarse": 32,
        "num_levels": 25,
        "near_nullspace": True,
    }


def smoke_raw_config(
    tmp_path: Path, preconditioner: str, integration: str = "full"
) -> dict[str, Any]:
    """Load the 00_elastic_smoke YAML and apply the hp_multigrid test edits.

    Edits (vs the shipped demo):
      * ``preconditioner`` -> ``diagonal`` or ``hp_multigrid`` (plus its options
        block when selected) -- selects which precond the factory wires;
      * ``mesh.integration`` -> ``full`` (the shipped default; ``reduced`` only
        for the reduced-vs-full eigen-check);
      * add ``sym_x`` / ``sym_y`` Dirichlet BCs (u_x / u_y = 0) so the sweep
        meshes have no residual rigid-body modes, quarter-symmetry uniaxial
        tension -- the AMG coarsest factor is then non-singular;
      * single load step + no file output (operator build is sub-second);
      * point ``mesh.file`` at a tmp path (intercepted by the MeshFactory
        monkeypatch -- the structured mesh is built in memory).

    This builds only the *config* the manager is constructed from.
    """
    config_path = demo_dir() / "config.yaml"
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    raw["mesh"]["file"] = str(tmp_path / "block_struct.inp")
    raw["mesh"]["integration"] = integration

    raw["boundary_conditions"]["dirichlet"].extend(
        [
            {
                "field": "displacement",
                "region": "sym_x",
                "components": ["x"],
                "value": 0.0,
            },
            {
                "field": "displacement",
                "region": "sym_y",
                "components": ["y"],
                "value": 0.0,
            },
        ]
    )

    raw["solver"]["time"]["n_steps"] = 1
    raw["solver"]["time"]["total"] = 1.0
    raw["solver"]["time"]["dt"] = 1.0
    raw["solver"]["mechanical"]["preconditioner"] = preconditioner
    if preconditioner == "hp_multigrid":
        raw["solver"]["mechanical"]["hp_multigrid"] = hp_multigrid_options()

    raw["output"]["directory"] = str(tmp_path / f"out_{preconditioner}")
    raw["output"]["frequency"] = 1_000_000
    raw["output"]["fields"] = []
    return raw


def restore_session_taichi() -> None:
    """Re-init the conftest session Taichi program after the operator builds.

    Each operator build does ``ti.reset(); ti.init()`` for isolation, which
    leaves a fresh (non-session) program live. Per ``apps/tifem/tests/conftest.py``
    a fixture that re-inits Taichi must restore the session default in teardown,
    or later Taichi-using tests in the same process crash at ``ti.FieldsBuilder()``
    with ``prog == nullptr``. One reset+init here restores the documented
    session contract.
    """
    import taichi as ti

    gc.collect()
    ti.reset()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
