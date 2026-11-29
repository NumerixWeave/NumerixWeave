"""Fine / coarse-ordinary / ComBo campaign helpers (L7.2 / L7.3).

Numpy + live tifft bridges only. Tests never import tests; examples must
not import this module — they talk to production APIs.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any

import combo_fixtures
import numpy as np
import taichi as ti
from combo_builders import (
    FIXTURE_ROOT,
    combo_output_bridge,
    four_elastic,
    pad_material_configs_for_composite,
    params_for_fixture,
)

from tifft.domains import MaterialDomainManager
from tifft.domains.composite_boxel_fields import (
    attach_composite_compact_fields,
    descriptors_from_models,
    physical_c4s_from_models,
)
from tifft.domains.composite_boxel_output import (
    PHYSICAL_PHASE_IDS,
    SIX_LOAD_STRAIN_SCALE,
    assemble_ceff_pattern1,
    basis_strain,
    mandel_symmetry_error,
    pattern1_to_mandel,
    reset_small_strain,
    run_six_load_cases,
)
from tifft.Operators.GOps import GOps
from tifft.Sim_managers.config.schema import MechanicalSolverConfig
from tifft.Sim_managers.factories import MaterialFactory
from tifft.Sim_managers.factories.grid_factory import GridMetadata
from tifft.Sim_managers.factories.material_factory import (
    generate_composite_boxel_runtime_configs,
)
from tifft.Sim_managers.factories.solver_factory import SolverFactory
from tifft.Sim_managers.wiring.sim_data_bridge import SimDataBridge
from tiprpo.pre.microstructure.composite_boxel_bundle import (
    KIND_MULTIPHASE,
    KIND_PAIR,
    KIND_PURE,
    assemble_composite_boxel_bundle,
)
from tisolvers.utils.layout import Layout

# Geometry class labels — every reported ratio must carry one of these.
GEOMETRY_CLASS = {
    "planar_x": "axis_aligned",
    "planar_oblique": "oblique_in_plane",
    "four_phase_slabs": "four_phase_slabs",
    "multiphase_junction": "multiphase_junction",
}

MAJORITY_TIE_RULE = "per-block argmax of integer phase counts; ties take the lowest phase id"


def load_fine_labels(name: str) -> np.ndarray:
    path = FIXTURE_ROOT / name / "labels.npz"
    with np.load(path) as archive:
        return np.asarray(archive["phases"], dtype=np.int32)


def majority_vote_coarse(labels: np.ndarray, block_shape: tuple[int, int, int]) -> np.ndarray:
    """Naive staircased coarse voxelization of a fine label image.

    Each coarse boxel takes the majority physical phase in its block.
    Ties keep the lowest phase id (``np.argmax`` on a 4-bin count).
    """
    labels = np.asarray(labels, dtype=np.int32)
    if labels.ndim != 3:
        raise ValueError(f"fine labels must be 3-D, got shape {labels.shape}")
    sx, sy, sz = (int(s) for s in block_shape)
    nx, ny, nz = (int(s) for s in labels.shape)
    if nx % sx or ny % sy or nz % sz:
        raise ValueError(f"fine shape {labels.shape} is not divisible by block_shape {block_shape}")
    cx, cy, cz = nx // sx, ny // sy, nz // sz
    blocks = labels.reshape(cx, sx, cy, sy, cz, sz)
    blocks = np.transpose(blocks, (0, 2, 4, 1, 3, 5)).reshape(cx, cy, cz, sx * sy * sz)
    coarse = np.empty((cx, cy, cz), dtype=np.int32)
    for i in range(cx):
        for j in range(cy):
            for k in range(cz):
                counts = np.bincount(blocks[i, j, k], minlength=4)
                coarse[i, j, k] = int(np.argmax(counts))
    return coarse


def ordinary_elastic_bridge(
    phases: np.ndarray,
    *,
    rtol: float = 1e-10,
    maxiter: int = 400,
    sim_name: str = "ordinary_elastic",
) -> SimDataBridge:
    """Non-ComBo small-strain elastic bridge on an integer phase array."""
    phases = np.ascontiguousarray(phases, dtype=np.int32)
    dims = tuple(int(s) for s in phases.shape)
    physical = four_elastic()
    models = MaterialFactory.create(physical)
    nphases = max(int(phases.max()) + 1, max(models.keys()) + 1)
    grid = GridMetadata(dims=dims, spacing=(1.0, 1.0, 1.0), periodic=True)
    gops = GOps(dims, nphases, 1.0, freq="Standard", ndim=3, default_fp=ti.f64)
    mech_cfg = MechanicalSolverConfig(
        type="implicit_stag",
        linear_solver="cg",
        preconditioner="none",
        rtol=rtol,
        maxiter=maxiter,
    )
    layout = Layout(ndim=3, dims=dims, kind="matrix", mat_dim=3)
    solver_bundle = SolverFactory.build_mechanical(mech_cfg, layout, dtype=ti.f64)
    return SimDataBridge(
        grid=grid,
        materials=models,
        material_configs=physical,
        microstructure_phases=phases,
        gops=gops,
        mech_solver_bundle=solver_bundle,
        fft_backend=None,
        ti_type=ti.f64,
        mech_solver_cfg=mech_cfg,
        damage_enabled=False,
        sim_name=sim_name,
        output_folder="/tmp/tifft_combo_campaign",
        loading_fn=lambda _step: np.zeros((3, 3), dtype=np.float64),
        output_field_names=["stress", "strain"],
    )


def run_ordinary_six_load_cases(bridge: SimDataBridge) -> dict[str, Any]:
    """Six independent Voigt probes on an ordinary (non-ComBo) elastic lattice."""
    sd = bridge.sim_data
    stress_bars = np.zeros((6, 3, 3), dtype=np.float64)
    strain_bars = np.zeros((6, 3, 3), dtype=np.float64)
    phase_averages: dict[int, np.ndarray | None] = {}
    t_all = time.perf_counter()
    last_stress = None
    last_strain = None
    last_phases = np.asarray(bridge._microstructure_phases, dtype=np.int32)
    for alpha in range(6):
        applied = SIX_LOAD_STRAIN_SCALE * basis_strain(alpha)
        reset_small_strain(sd)
        result = bridge.mech_step(0, applied, 1.0)
        if not result.get("converged", False):
            raise RuntimeError(f"ordinary six-load-case {alpha} did not converge: {result}")
        stress = np.asarray(sd.stress.to_numpy(), dtype=np.float64)
        strain = np.asarray(sd.strain.to_numpy(), dtype=np.float64)
        stress_bars[alpha] = np.mean(stress, axis=(0, 1, 2))
        strain_bars[alpha] = np.mean(strain, axis=(0, 1, 2))
        last_stress = stress
        last_strain = strain
    wall = time.perf_counter() - t_all
    C_p1 = assemble_ceff_pattern1(stress_bars, strain_bars)
    C_m = pattern1_to_mandel(C_p1)
    assert last_stress is not None
    phase_averages, phase_mass = _ordinary_phase_averages(last_stress, last_phases)
    return {
        "C_eff_pattern1": C_p1,
        "C_eff_mandel": C_m,
        "symmetry_error": mandel_symmetry_error(C_m),
        "wall_time_s": wall,
        "phase_averages": phase_averages,
        "phase_mass": phase_mass,
        "last_stress": last_stress,
        "last_strain": last_strain,
    }


def _ordinary_phase_averages(
    stress: np.ndarray, phases: np.ndarray
) -> tuple[dict[int, np.ndarray | None], dict[int, float]]:
    averages: dict[int, np.ndarray | None] = {}
    mass: dict[int, float] = {}
    for p in PHYSICAL_PHASE_IDS:
        mask = phases == p
        n = float(np.count_nonzero(mask))
        mass[p] = n
        if n == 0.0:
            averages[p] = None
        else:
            averages[p] = np.mean(stress[mask], axis=0)
    return averages, mass


def frobenius_rel(a: np.ndarray, ref: np.ndarray) -> float:
    denom = max(float(np.linalg.norm(ref)), 1.0e-30)
    return float(np.linalg.norm(np.asarray(a) - np.asarray(ref)) / denom)


def compact_composite_nbytes(manager: Any) -> int:
    """Host bytes of compact pair/fallback fields. No full-lattice 6×6."""
    total = 0
    for domain in manager.domains:
        data = getattr(domain, "composite_data", None)
        if data is None:
            continue
        for name in ("C_eff_p2", "c_plus", "normal_xyz", "phase_fractions"):
            field = getattr(data, name, None)
            if field is not None and hasattr(field, "to_numpy"):
                total += int(np.asarray(field.to_numpy()).nbytes)
    return total


def named_field_shapes(root: object):
    stack: list[tuple[str, object]] = [("root", root)]
    seen: set[int] = set()
    while stack:
        name, obj = stack.pop()
        ident = id(obj)
        if ident in seen:
            continue
        seen.add(ident)
        shape = getattr(obj, "shape", None)
        if shape is not None and hasattr(obj, "to_numpy"):
            yield name, tuple(int(s) for s in shape)
        mapping = getattr(obj, "__dict__", None)
        if mapping is not None:
            for key, val in mapping.items():
                stack.append((f"{name}.{key}", val))
        if isinstance(obj, list | tuple):
            for i, val in enumerate(obj):
                stack.append((f"{name}[{i}]", val))


def dense_full_grid_tangent_shapes(manager: Any) -> list[tuple[str, tuple[int, ...]]]:
    """Shapes that look like a full-lattice 6×6 tangent (L4 invariant)."""
    shape = tuple(int(s) for s in manager._shape)
    banned = (*shape, 6, 6)
    hits = []
    for name, field_shape in named_field_shapes(manager):
        if field_shape == banned:
            hits.append((name, field_shape))
    return hits


def voxel_population_report(bundle: Any) -> dict[str, Any]:
    kind = np.asarray(bundle.kind)
    total = int(kind.size)
    counts = {
        "pure": int((kind == KIND_PURE).sum()),
        "pair": int((kind == KIND_PAIR).sum()),
        "fallback": int((kind == KIND_MULTIPHASE).sum()),
        "total": total,
    }
    fractions = {
        key: (counts[key] / total if total else 0.0) for key in ("pure", "pair", "fallback")
    }
    return {"counts": counts, "fractions": fractions}


def time_bundle_and_attach(name: str) -> dict[str, Any]:
    """CPU wall times for assembly and Route A tangent attach."""
    params = params_for_fixture(name)
    t0 = time.perf_counter()
    bundle = assemble_composite_boxel_bundle(params)
    t_assemble = time.perf_counter() - t0
    physical = four_elastic()
    models = MaterialFactory.create(
        physical,
        composite_materials=generate_composite_boxel_runtime_configs(params.pair_results),
    )
    padded = pad_material_configs_for_composite(physical, bundle.runtime_material_id)
    manager = MaterialDomainManager(
        phases=bundle.runtime_material_id, materials=padded, ti_type=ti.f64
    )
    manager.build_domains()
    pairs, mixture = descriptors_from_models(models)
    t1 = time.perf_counter()
    attach_composite_compact_fields(
        manager,
        bundle,
        physical_c4s_from_models(models),
        pairs,
        ti.f64,
        mixture_descriptor=mixture,
        route="A",
    )
    t_attach = time.perf_counter() - t1
    return {
        "bundle_assembly_s": float(t_assemble),
        "tangent_preprocess_s": float(t_attach),
        "manager": manager,
        "bundle": bundle,
        "models": models,
    }


@dataclass
class CampaignRecord:
    fixture: str
    geometry_class: str
    backend: str
    C_fine_mandel: np.ndarray
    C_coarse_mandel: np.ndarray
    C_combo_mandel: np.ndarray
    err_coarse_vs_fine: float
    err_combo_vs_fine: float
    combo_beats_coarse: bool
    majority_tie_rule: str
    fine_shape: tuple[int, int, int]
    coarse_shape: tuple[int, int, int]
    block_shape: tuple[int, int, int]
    populations: dict[str, Any]
    performance: dict[str, Any]
    phase_field_errors: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        for key in ("C_fine_mandel", "C_coarse_mandel", "C_combo_mandel"):
            payload[key] = np.asarray(payload[key], dtype=np.float64).tolist()
        return payload


def run_fine_coarse_combo_campaign(
    name: str,
    *,
    require_capability: str = "compact_k",
) -> CampaignRecord:
    """Fine ordinary vs majority-vote coarse vs ComBo on one L2 fixture."""
    combo_fixtures.requires(name, require_capability)
    geometry = GEOMETRY_CLASS[name]
    fine = load_fine_labels(name)
    params = params_for_fixture(name)
    block = tuple(int(s) for s in params.block_shape)
    coarse_phases = majority_vote_coarse(fine, block)

    timings = time_bundle_and_attach(name)
    combo_bridge = combo_output_bridge(name, ["stress"])
    combo_report = run_six_load_cases(combo_bridge)

    fine_bridge = ordinary_elastic_bridge(fine, sim_name=f"fine_{name}", maxiter=400)
    fine_report = run_ordinary_six_load_cases(fine_bridge)

    coarse_bridge = ordinary_elastic_bridge(coarse_phases, sim_name=f"majority_{name}", maxiter=400)
    coarse_report = run_ordinary_six_load_cases(coarse_bridge)

    C_fine = fine_report["C_eff_mandel"]
    C_coarse = coarse_report["C_eff_mandel"]
    C_combo = combo_report.C_eff_mandel
    err_coarse = frobenius_rel(C_coarse, C_fine)
    err_combo = frobenius_rel(C_combo, C_fine)

    phase_errors: dict[str, float] = {}
    for p in PHYSICAL_PHASE_IDS:
        fine_avg = fine_report["phase_averages"].get(p)
        combo_avg = combo_report.load_cases[-1].phase_averages.get(p)
        if fine_avg is None or combo_avg is None:
            continue
        phase_errors[f"phase_{p}_stress_rel"] = frobenius_rel(combo_avg, fine_avg)

    pops = voxel_population_report(timings["bundle"])
    compact_bytes = compact_composite_nbytes(combo_bridge.domain_manager)
    dense_hits = dense_full_grid_tangent_shapes(combo_bridge.domain_manager)
    nx, ny, nz = (int(s) for s in timings["bundle"].coarse_shape_xyz)
    dense_bytes = nx * ny * nz * 6 * 6 * 8
    performance = {
        "backend": "cpu",
        "geometry_class": geometry,
        "fixture": name,
        "bundle_assembly_s": timings["bundle_assembly_s"],
        "tangent_preprocess_s": timings["tangent_preprocess_s"],
        "fft_solve_s": float(combo_report.wall_time_s),
        "fine_fft_solve_s": float(fine_report["wall_time_s"]),
        "coarse_ordinary_fft_solve_s": float(coarse_report["wall_time_s"]),
        "compact_composite_bytes": int(compact_bytes),
        "hypothetical_dense_full_grid_tangent_bytes": int(dense_bytes),
        "dense_full_grid_tangent_allocated": bool(dense_hits),
        "voxel_fractions": pops["fractions"],
        "voxel_counts": pops["counts"],
    }
    return CampaignRecord(
        fixture=name,
        geometry_class=geometry,
        backend="cpu",
        C_fine_mandel=C_fine,
        C_coarse_mandel=C_coarse,
        C_combo_mandel=C_combo,
        err_coarse_vs_fine=err_coarse,
        err_combo_vs_fine=err_combo,
        combo_beats_coarse=err_combo < err_coarse,
        majority_tie_rule=MAJORITY_TIE_RULE,
        fine_shape=tuple(int(s) for s in fine.shape),
        coarse_shape=tuple(int(s) for s in coarse_phases.shape),
        block_shape=block,
        populations=pops,
        performance=performance,
        phase_field_errors=phase_errors,
    )
