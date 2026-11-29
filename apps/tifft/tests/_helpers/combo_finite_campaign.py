"""Finite-strain fine / coarse-ordinary / ComBo campaign helpers (Plan-2 F7).

The finite twin of ``combo_campaign``. Same three-model methodology — a
resolved **fine binary** reference, a staircased **majority-vote coarse**
ordinary model, and a **coarse ComBo** model on the same fine labels —
but driven under ``formulation="finite_strain"`` with log-``J``
Neo-Hookean constituents and the F5 ``NewtonKrylov`` + ``GMRES``
selection.

Two rules carried over from Plan 1 and worth restating:

* **Tests never import tests.** Helpers live here so the F7 modules can
  share one bridge builder instead of four copies of ``_build_bridge``.
  Helpers importing helpers is fine (this module reuses
  ``combo_campaign``'s majority vote so the tie rule stays singular).
* **Examples must not import this module.** ``examples/fft/`` talks to
  production APIs only.

The geometry builders here are *analytic*: a planar laminate whose exact
answer is ``ticonstit.eval_composite_pair`` at the laminate normal, and a
spherical inclusion whose ``c⁺``/normal come from the level set rather
than from a ComBoNormal HDF5. The committed four-phase bundle
(``four_phase_slabs``) is loaded through the real tiprpo assembler.
"""

# NOTE: no ``from __future__ import annotations`` — this module hands laws
# and domain managers to ti.template() consumers.

import importlib.util
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import taichi as ti
import yaml
from combo_campaign import frobenius_rel, majority_vote_coarse

from tifft.domains.composite_boxel_finite_output import PHYSICAL_PHASE_IDS
from tifft.Sim_managers.config.schema import (
    FFTSolverConfig,
    MaterialConfig,
    MechanicalSolverConfig,
)
from tifft.Sim_managers.factories.grid_factory import GridMetadata
from tifft.Sim_managers.factories.material_factory import (
    MaterialFactory,
    generate_composite_boxel_runtime_configs,
)
from tifft.Sim_managers.factories.operator_factory import OperatorFactory
from tifft.Sim_managers.factories.solver_factory import SolverFactory
from tifft.Sim_managers.wiring.sim_data_bridge import SimDataBridge
from tiprpo.pre.microstructure.composite_boxel_bundle import (
    assemble_composite_boxel_bundle,
)
from tiprpo.pre.microstructure.schema import CompositeBoxelBundleParams
from tisolvers.utils.layout import Layout

__all__ = [
    "FINITE_GEOMETRY_CLASS",
    "FIXTURE_ROOT",
    "FOUR_PHASE_EN",
    "PAIR_01_RUNTIME_ID",
    "SPHERE_TOLERANCE_BAND",
    "TAYLOR_RUNTIME_ID",
    "FiniteCampaignRecord",
    "cauchy_statistics",
    "finite_bridge",
    "four_neo_hookean",
    "frobenius_rel",
    "install_krylov_counter",
    "laminate_labels",
    "load_fine_labels",
    "load_frozen_finite_contract",
    "local_iteration_totals",
    "majority_vote_coarse",
    "neo_hookean_config",
    "params_for_fixture",
    "per_voxel_f",
    "per_voxel_pk1",
    "phase_averages_from_labels",
    "run_four_phase_finite_campaign",
    "sphere_combo_bundle",
    "sphere_labels",
    "uniform_pair_lattice",
]

_WORKSPACE_ROOT = Path(__file__).resolve().parents[4]

FIXTURE_ROOT = _WORKSPACE_ROOT / "libs" / "tiprpo" / "tests" / "_fixtures" / "composite_boxel"

_CONTRACT_PATH = (
    _WORKSPACE_ROOT / "libs" / "ticonstit" / "tests" / "_helpers" / "combo_finite_contract.py"
)

_CONTRACT_CACHE = {}


def load_frozen_finite_contract():
    """The F0 contract registry, loaded by file rather than transcribed.

    It lives in the *ticonstit* test tree, which is not on tifft's
    ``sys.path``; the F4/F6 tests already load it this way and for the same
    reason — a transcription would be a second copy of exactly what the
    ledger exists to keep singular.
    """
    module = _CONTRACT_CACHE.get("module")
    if module is None:
        spec = importlib.util.spec_from_file_location("combo_finite_contract_f7", _CONTRACT_PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _CONTRACT_CACHE["module"] = module
    return module


#: Runtime material IDs the composite partitioner emits (``runtime_ids.md``).
#: Only the two F7 uses are named; 5–9 are the remaining pair families.
PAIR_01_RUNTIME_ID = 4
TAYLOR_RUNTIME_ID = 10

#: Geometry-class labels. Every reported ratio must carry one, exactly as
#: Plan-1 L7.2 requires — an axis-aligned number is not the headline.
FINITE_GEOMETRY_CLASS = {
    "planar_laminate": "axis_aligned_laminate",
    "spherical_inclusion": "curved_interface",
    "four_phase_slabs": "four_phase_slabs",
}

#: Four distinct ``(E, ν)`` for the four physical phases. Deliberately the
#: same engineering moduli the *linear* four-phase deck uses, so the finite
#: campaign is the same microstructure with a different law rather than a
#: different problem. Contrast is 4× (phase 1 vs phase 2) — enough to make
#: the coarsening error visible, moderate enough that the fine reference
#: converges in a handful of Newton steps.
FOUR_PHASE_EN = ((100.0, 0.25), (200.0, 0.30), (50.0, 0.20), (150.0, 0.28))

#: Documented agreement band for the curved-interface benchmark (F7.1b).
#: A sphere is *not* a rank-one laminate: a single normal per boxel is an
#: approximation of a curved interface, so ComBo cannot reproduce the fine
#: binary reference exactly the way it reproduces a planar laminate. The
#: band is an assertion about the size of that modelling error, not a
#: solver tolerance.
SPHERE_TOLERANCE_BAND = 0.10


# ---------------------------------------------------------------------------
# Constituent laws
# ---------------------------------------------------------------------------


def neo_hookean_config(material_id, *, E=None, nu=None, lam=None, mu=None):
    """One ``HyperElasticNeoHookeanLogJ`` material entry (schema §13.1).

    Exactly one parameterization, ``(E, ν)`` or ``(λ, μ)`` — the schema's
    ``_exactly_one_parameterization`` rejects a mixture, which is the A7
    decision made executable.
    """
    params = {"model": "neo_hookean_logj"}
    if lam is not None or mu is not None:
        params["lam"] = float(lam)
        params["mu"] = float(mu)
    else:
        params["E"] = float(E)
        params["nu"] = float(nu)
    return MaterialConfig.model_validate(
        {
            "id": int(material_id),
            "type": "HyperElasticNeoHookeanLogJ",
            "NeoHookeanLogJ": params,
        }
    )


def four_neo_hookean():
    """The four distinct log-``J`` Neo-Hookean phases of the F7.2 RVE."""
    return [neo_hookean_config(i, E=E, nu=nu) for i, (E, nu) in enumerate(FOUR_PHASE_EN)]


# ---------------------------------------------------------------------------
# Bridges
# ---------------------------------------------------------------------------


def finite_bridge(
    dims,
    material_configs,
    phases,
    *,
    composite_bundle=None,
    sim_name="finite_campaign",
    output_folder="/tmp/tifft_combo_finite_campaign",
    output_field_names=("P", "F"),
    local_solver=None,
    rtol=1e-8,
    atol=1e-10,
    maxiter=400,
):
    """Live finite-strain ``SimDataBridge``, ComBo or ordinary.

    ``composite_bundle=None`` builds the **ordinary** (non-ComBo) model
    used for the fine binary reference and the majority-vote coarse
    comparison: no runtime materials are generated and no compact
    composite field is attached, so the lattice is plain per-voxel
    hyperelasticity. Passing a bundle switches on the F5 dispatch.

    ``linear_solver="gmres"`` is not a preference — the finite composite
    gate (plan F5.4) rejects CG/MINRES pending an operator measurement,
    and ``composite_runtime_materials_for`` raises on anything else.
    """
    kwargs = {}
    if composite_bundle is not None:
        kwargs["composite_materials"] = generate_composite_boxel_runtime_configs(
            finite=True, local_solver=local_solver
        )
    elif local_solver is not None:
        raise ValueError(
            "finite_bridge: local_solver is only meaningful for a ComBo "
            "bridge; an ordinary finite lattice runs no local Newton."
        )
    models = MaterialFactory.create(
        list(material_configs),
        ti_type=ti.f64,
        formulation="finite_strain",
        **kwargs,
    )
    dims = tuple(int(s) for s in dims)
    grid = GridMetadata(dims=list(dims), spacing=[1.0 / dims[0]] * 3, periodic=True)
    gops = OperatorFactory.build(
        cfg=FFTSolverConfig(backend="pytorch"),
        grid=grid,
        nphases=max(models.keys()) + 1,
        default_fp=ti.f64,
        formulation="finite_strain",
    )
    mech_cfg = MechanicalSolverConfig(
        type="newton_krylov",
        linear_solver="gmres",
        preconditioner="none",
        rtol=rtol,
        atol=atol,
        maxiter=maxiter,
    )
    layout = Layout(ndim=3, dims=dims, kind="matrix", mat_dim=3)
    solver_bundle = SolverFactory.build_mechanical(mech_cfg, layout, dtype=ti.f64)
    bridge = SimDataBridge(
        grid=grid,
        materials=models,
        material_configs=list(material_configs),
        microstructure_phases=np.ascontiguousarray(phases, dtype=np.int32),
        gops=gops,
        mech_solver_bundle=solver_bundle,
        fft_backend=None,
        ti_type=ti.f64,
        mech_solver_cfg=mech_cfg,
        damage_enabled=False,
        sim_name=sim_name,
        output_folder=str(output_folder),
        loading_fn=lambda _step: np.zeros((3, 3), dtype=np.float64),
        composite_bundle=composite_bundle,
        output_field_names=list(output_field_names),
        formulation="finite_strain",
    )
    return bridge, models


# ---------------------------------------------------------------------------
# Geometry builders
# ---------------------------------------------------------------------------


def laminate_labels(dims, c_plus, *, axis=0, plus_phase=0, minus_phase=1):
    """Fine binary labels for a planar laminate normal to ``axis``.

    ``c_plus`` must be an exact multiple of ``1 / dims[axis]`` so the
    voxelized fraction *is* the requested one — otherwise the fine
    reference silently solves a different laminate than the ComBo model.
    """
    dims = tuple(int(s) for s in dims)
    n = dims[axis]
    n_plus = c_plus * n
    if abs(n_plus - round(n_plus)) > 1e-12:
        raise ValueError(
            f"laminate_labels: c_plus={c_plus} is not resolvable on {n} voxels along axis {axis}"
        )
    n_plus = int(round(n_plus))  # noqa: RUF046 -- n_plus may be np.float64; keep the explicit int
    labels = np.full(dims, int(minus_phase), dtype=np.int32)
    index = [slice(None)] * 3
    index[axis] = slice(0, n_plus)
    labels[tuple(index)] = int(plus_phase)
    return labels


def uniform_pair_lattice(dims, c_plus, normal_xyz, *, plus_phase=0, minus_phase=1):
    """A lattice whose every voxel is the *same* pair(0,1) boxel.

    The macro field is then exactly homogeneous — every voxel sees ``F̄``,
    the FFT correction is zero, and the converged lattice answer must be
    the single-boxel ``eval_composite_pair`` result. That makes it the
    analytic oracle for the F5 dispatch: any disagreement is a wiring
    error, not a discretization error.
    """
    dims = tuple(int(s) for s in dims)
    if (plus_phase, minus_phase) != (0, 1):
        raise ValueError(
            "uniform_pair_lattice is wired to the pair(0,1) runtime family; "
            f"got ({plus_phase}, {minus_phase})"
        )
    phases = np.full(dims, PAIR_01_RUNTIME_ID, dtype=np.int32)
    c_field = np.full(dims, float(c_plus), dtype=np.float64)
    normals = np.zeros((*dims, 3), dtype=np.float64)
    normals[...] = np.asarray(normal_xyz, dtype=np.float64).reshape(3)
    fractions = np.zeros((*dims, 4), dtype=np.float64)
    fractions[..., plus_phase] = float(c_plus)
    fractions[..., minus_phase] = 1.0 - float(c_plus)
    bundle = SimpleNamespace(
        c_plus=c_field,
        normal_xyz=normals,
        physical_phase_fractions=fractions,
        coarse_shape_xyz=dims,
        runtime_material_id=phases,
    )
    return phases, bundle


def _sphere_centers(dims):
    """Cell-center coordinates on the unit cube for a ``dims`` lattice."""
    axes = [(np.arange(n) + 0.5) / float(n) for n in dims]
    return np.meshgrid(*axes, indexing="ij")


def sphere_labels(dims, radius, *, center=(0.5, 0.5, 0.5), inside_phase=1, outside_phase=0):
    """Fine binary labels for a centered spherical inclusion."""
    dims = tuple(int(s) for s in dims)
    X, Y, Z = _sphere_centers(dims)
    r2 = (X - center[0]) ** 2 + (Y - center[1]) ** 2 + (Z - center[2]) ** 2
    labels = np.where(r2 <= radius * radius, int(inside_phase), int(outside_phase)).astype(np.int32)
    return labels


def sphere_combo_bundle(fine_labels, block_shape, *, center=(0.5, 0.5, 0.5)):
    """Coarse ComBo geometry for a spherical inclusion, from the level set.

    Returns ``(runtime_material_id, bundle)`` where ``bundle`` carries the
    three arrays the F5 attach consumes. ``c⁺`` is the exact block volume
    fraction of the **plus** phase (0, the matrix); the normal points from
    plus to minus, i.e. inward along ``-r̂``, which for a centered sphere
    is the level-set gradient direction of the inclusion.

    Blocks that are entirely one phase stay ordinary voxels of that phase —
    a pair boxel with ``c⁺ ∈ {0, 1}`` is not admissible (plan §7.2), and
    manufacturing one would be a data error, not a degenerate boxel.
    """
    fine = np.asarray(fine_labels, dtype=np.int32)
    sx, sy, sz = (int(s) for s in block_shape)
    nx, ny, nz = fine.shape
    if nx % sx or ny % sy or nz % sz:
        raise ValueError(
            f"sphere_combo_bundle: fine shape {fine.shape} is not divisible "
            f"by block_shape {block_shape}"
        )
    cx, cy, cz = nx // sx, ny // sy, nz // sz
    blocks = fine.reshape(cx, sx, cy, sy, cz, sz)
    blocks = np.transpose(blocks, (0, 2, 4, 1, 3, 5)).reshape(cx, cy, cz, sx * sy * sz)
    n_block = float(sx * sy * sz)

    frac0 = (blocks == 0).sum(axis=-1) / n_block
    runtime = np.zeros((cx, cy, cz), dtype=np.int32)
    c_plus = np.zeros((cx, cy, cz), dtype=np.float64)
    normals = np.zeros((cx, cy, cz, 3), dtype=np.float64)
    fractions = np.zeros((cx, cy, cz, 4), dtype=np.float64)

    X, Y, Z = _sphere_centers((cx, cy, cz))
    for i in range(cx):
        for j in range(cy):
            for k in range(cz):
                f0 = float(frac0[i, j, k])
                fractions[i, j, k, 0] = f0
                fractions[i, j, k, 1] = 1.0 - f0
                if f0 >= 1.0:
                    runtime[i, j, k] = 0
                    continue
                if f0 <= 0.0:
                    runtime[i, j, k] = 1
                    continue
                runtime[i, j, k] = PAIR_01_RUNTIME_ID
                c_plus[i, j, k] = f0
                # plus (matrix) -> minus (inclusion) is inward: -r̂.
                r = np.array(
                    [
                        X[i, j, k] - center[0],
                        Y[i, j, k] - center[1],
                        Z[i, j, k] - center[2],
                    ],
                    dtype=np.float64,
                )
                norm = float(np.linalg.norm(r))
                normals[i, j, k] = -r / norm if norm > 0.0 else np.array([1.0, 0.0, 0.0])
    bundle = SimpleNamespace(
        c_plus=c_plus,
        normal_xyz=normals,
        physical_phase_fractions=fractions,
        coarse_shape_xyz=(cx, cy, cz),
        runtime_material_id=runtime,
    )
    return runtime, bundle


# ---------------------------------------------------------------------------
# Committed four-phase fixture
# ---------------------------------------------------------------------------


def load_fine_labels(name):
    with np.load(FIXTURE_ROOT / name / "labels.npz") as archive:
        return np.ascontiguousarray(archive["phases"], dtype=np.int32)


def params_for_fixture(name):
    """``CompositeBoxelBundleParams`` for a committed tiprpo fixture."""
    directory = FIXTURE_ROOT / name
    manifest = yaml.safe_load((directory / "manifest.yaml").read_text(encoding="utf-8"))
    meta = yaml.safe_load((directory / "meta.yaml").read_text(encoding="utf-8"))
    return CompositeBoxelBundleParams.model_validate(
        {
            "phase_ids": [0, 1, 2, 3],
            "fine_phase_labels": {
                "path": directory / "labels.npz",
                "dataset": "phases",
                "axis_order": "xyz",
            },
            "block_shape": list(meta["block_shape_xyz"]),
            "pair_results": [
                {
                    "plus_phase": entry["plus_phase"],
                    "minus_phase": entry["minus_phase"],
                    "path": directory / entry["path"],
                }
                for entry in manifest["pairs"]
            ],
        }
    )


# ---------------------------------------------------------------------------
# Measurements
# ---------------------------------------------------------------------------


def per_voxel_pk1(bridge):
    """``P`` on every voxel, ``(nx, ny, nz, 3, 3)``.

    The finite path's stress lives in the bridge's ``P`` field, not in
    ``sim_data.stress`` — that one is the small-strain Cauchy carrier and
    stays all-zero here. Reading it instead would make every comparison
    trivially ``0 == 0``.
    """
    return np.asarray(bridge.piola_stress.to_numpy(), dtype=np.float64)


def per_voxel_f(bridge):
    return np.asarray(bridge.deformation_gradient.to_numpy(), dtype=np.float64)


def phase_averages_from_labels(P_field, labels):
    """``⟨P⟩_p`` over an *ordinary* lattice, by physical label.

    The ComBo twin is ``recover_finite_physical_phase_fields``; this is the
    reference-model half of the same comparison. A phase with no voxels
    keeps its key and stores ``None``, exactly like the reconstruction.
    """
    labels = np.asarray(labels, dtype=np.int32)
    flat = P_field.reshape(-1, 3, 3)
    lab = labels.reshape(-1)
    averages = {}
    mass = {}
    for p in PHYSICAL_PHASE_IDS:
        mask = lab == p
        n = int(np.count_nonzero(mask))
        mass[p] = float(n)
        averages[p] = flat[mask].mean(axis=0) if n else None
    return averages, mass


def cauchy_statistics(P_field, F_field):
    """``σ = P Fᵀ / J`` statistics over a lattice (plan F7.2 tracking).

    Reports the ``J`` range together with the stress extrema, because a
    Cauchy statistic computed through a non-positive ``J`` is meaningless
    and the reader must be able to see that it did not happen.
    """
    P = P_field.reshape(-1, 3, 3)
    F = F_field.reshape(-1, 3, 3)
    J = np.linalg.det(F)
    sigma = np.einsum("nij,nkj->nik", P, F) / J[:, None, None]
    vm = np.sqrt(
        1.5
        * np.sum(
            (sigma - np.trace(sigma, axis1=1, axis2=2)[:, None, None] / 3.0 * np.eye(3)) ** 2,
            axis=(1, 2),
        )
    )
    return {
        "J_min": float(J.min()),
        "J_max": float(J.max()),
        "sigma_mean": sigma.mean(axis=0),
        "sigma_von_mises_min": float(vm.min()),
        "sigma_von_mises_max": float(vm.max()),
        "sigma_von_mises_mean": float(vm.mean()),
    }


def local_iteration_totals(domain_manager):
    """Local-Newton iteration and back-projection counts over pair boxels."""
    iterations = []
    projections = []
    for domain in domain_manager.domains:
        cache = getattr(domain, "composite_finite_cache", None)
        if cache is None or not hasattr(cache, "local_iterations"):
            continue
        iterations.append(np.asarray(cache.local_iterations.to_numpy(), dtype=np.int64))
        projections.append(np.asarray(cache.backprojection_count.to_numpy(), dtype=np.int64))
    if not iterations:
        return {"total": 0, "max": 0, "n_pair": 0, "projections_total": 0}
    it = np.concatenate(iterations)
    pr = np.concatenate(projections)
    return {
        "total": int(it.sum()),
        "max": int(it.max()),
        "n_pair": int(it.size),
        "projections_total": int(pr.sum()),
    }


def install_krylov_counter(bridge):
    """Make the inner Krylov iteration total visible for one bridge.

    tisolvers ``NewtonKrylov`` *does* report ``total_krylov_iters`` in its
    result dict, but ``SimManager.step`` keeps only ``iters`` and
    ``F_norm`` from it, so the number never reaches ``mech_step``. Wrapping
    the solver's ``solve`` is test-side instrumentation of an existing
    quantity — it changes no production behaviour and invents no number.

    Returns a mutable counter dict, or ``None`` when the bridge has no
    NewtonKrylov (the implicit-stagger path), so the F7.2 table records
    the absence rather than a fabricated zero.
    """
    sim_manager = getattr(bridge, "_sim_manager", None)
    ensure = getattr(sim_manager, "_ensure_nk", None)
    if ensure is None:
        return None
    counter = {"total": 0, "calls": 0}
    state = {"wrapped": False}

    def _wrap_solver():
        solver = sim_manager._nk
        if solver is None or state["wrapped"]:
            return
        original_solve = solver.solve

        def counting_solve(*args, **kwargs):
            result = original_solve(*args, **kwargs)
            counter["total"] += int(result.get("total_krylov_iters", 0))
            counter["calls"] += 1
            return result

        solver.solve = counting_solve
        state["wrapped"] = True

    # ``_nk`` is allocated lazily, inside the first ``step`` — it does not
    # exist yet at bridge construction — so the wrap has to ride on
    # ``_ensure_nk`` rather than on the (still ``None``) solver.
    original_ensure = ensure

    def counting_ensure(*args, **kwargs):
        result = original_ensure(*args, **kwargs)
        _wrap_solver()
        return result

    sim_manager._ensure_nk = counting_ensure
    _wrap_solver()
    return counter


def _counter_total(counter):
    """Krylov total from an :func:`install_krylov_counter` dict, or ``None``."""
    return None if counter is None else int(counter["total"])


# ---------------------------------------------------------------------------
# The F7.2 campaign
# ---------------------------------------------------------------------------


@dataclass
class FiniteCampaignRecord:
    """One fine / coarse-ordinary / coarse-ComBo finite-strain comparison."""

    fixture: str
    geometry_class: str
    backend: str
    F_bar: np.ndarray
    fine_shape: tuple
    coarse_shape: tuple
    block_shape: tuple
    P_fine: np.ndarray
    P_coarse: np.ndarray
    P_combo: np.ndarray
    err_coarse_vs_fine: float
    err_combo_vs_fine: float
    combo_beats_coarse: bool
    phase_averages_fine: dict
    phase_averages_coarse: dict
    phase_averages_combo: dict
    phase_err_coarse: dict
    phase_err_combo: dict
    cauchy_fine: dict
    cauchy_coarse: dict
    cauchy_combo: dict
    newton_iterations: dict
    krylov_iterations: dict
    local_iterations: dict
    populations: dict
    diagnostics: dict
    timings: dict
    residuals: dict
    combo_bridge: Any = field(default=None, repr=False)
    combo_models: dict = field(default_factory=dict, repr=False)

    def phase_margin(self, phase):
        """``err_coarse − err_combo`` for one phase; positive means ComBo won."""
        return self.phase_err_coarse[phase] - self.phase_err_combo[phase]

    def as_table(self):
        """Rendered comparison table (the F7.2 report body)."""
        lines = [
            f"F7.2 four-phase finite-strain RVE — fixture={self.fixture} "
            f"geometry_class={self.geometry_class} backend={self.backend}",
            f"  F_bar =\n{np.array2string(self.F_bar, precision=6)}",
            f"  shapes: fine={self.fine_shape} coarse={self.coarse_shape} block={self.block_shape}",
            "",
            "  model            ||P-P_fine||_F/||P_fine||_F   newton   krylov   wall_s",
        ]
        for key, err in (
            ("fine", 0.0),
            ("coarse_ordinary", self.err_coarse_vs_fine),
            ("coarse_combo", self.err_combo_vs_fine),
        ):
            lines.append(
                f"  {key:<16} {err:<28.6e} "
                f"{self.newton_iterations[key]:<8} "
                f"{self.krylov_iterations[key]!s:<8} "
                f"{self.timings[key]:.3f}"
            )
        lines.append("")
        lines.append("  phase-average PK1 relative error vs fine:")
        for p in PHYSICAL_PHASE_IDS:
            lines.append(
                f"    phase {p}: coarse_ordinary={self.phase_err_coarse[p]:.6e} "
                f"coarse_combo={self.phase_err_combo[p]:.6e} "
                f"margin={self.phase_margin(p):+.6e}"
            )
        lines.append("")
        for key, stats in (
            ("fine", self.cauchy_fine),
            ("coarse_ordinary", self.cauchy_coarse),
            ("coarse_combo", self.cauchy_combo),
        ):
            lines.append(
                f"  cauchy[{key}]: J in [{stats['J_min']:.6f}, "
                f"{stats['J_max']:.6f}] "
                f"vonMises in [{stats['sigma_von_mises_min']:.6e}, "
                f"{stats['sigma_von_mises_max']:.6e}] "
                f"mean={stats['sigma_von_mises_mean']:.6e}"
            )
        lines.append(f"  populations: {self.populations}")
        lines.append(f"  local Newton (pair boxels): {self.local_iterations}")
        lines.append(f"  diagnostics: {self.diagnostics}")
        return "\n".join(lines)


def run_four_phase_finite_campaign(
    dF,
    *,
    fixture="four_phase_slabs",
    tmp_path="/tmp/tifft_combo_finite_campaign",
):
    """Fine binary vs majority-vote coarse vs coarse ComBo, finite strain.

    One macro load increment ``F̄ = I + dF`` on all three models. The three
    bridges are built and solved in sequence on one Taichi runtime; the
    caller is responsible for ``ti.init``.
    """
    from tifft.domains.composite_boxel_finite_output import (
        finite_combo_diagnostics_report,
        recover_finite_physical_phase_fields,
    )

    dF = np.asarray(dF, dtype=np.float64).reshape(3, 3)
    F_bar = np.eye(3) + dF
    physical = four_neo_hookean()

    fine = load_fine_labels(fixture)
    params = params_for_fixture(fixture)
    block = tuple(int(s) for s in params.block_shape)
    coarse = majority_vote_coarse(fine, block)

    timings = {}
    newton = {}
    krylov = {}
    residuals = {}

    t0 = time.perf_counter()
    fine_bridge, _fine_models = finite_bridge(
        fine.shape,
        physical,
        fine,
        sim_name=f"f7_fine_{fixture}",
        output_folder=tmp_path,
    )
    fine_krylov = install_krylov_counter(fine_bridge)
    out_fine = fine_bridge.mech_step(0, dF, dt=1.0)
    timings["fine"] = time.perf_counter() - t0
    if not out_fine.get("converged", False):
        raise RuntimeError(f"fine finite reference did not converge: {out_fine}")
    newton["fine"] = int(out_fine["newton_iterations"])
    krylov["fine"] = _counter_total(fine_krylov)
    residuals["fine"] = float(out_fine["residual"])
    P_fine_field = per_voxel_pk1(fine_bridge)
    F_fine_field = per_voxel_f(fine_bridge)
    P_fine = fine_bridge.homogenize_P()
    avg_fine, _mass_fine = phase_averages_from_labels(P_fine_field, fine)
    cauchy_fine = cauchy_statistics(P_fine_field, F_fine_field)

    t0 = time.perf_counter()
    coarse_bridge, _coarse_models = finite_bridge(
        coarse.shape,
        physical,
        coarse,
        sim_name=f"f7_coarse_{fixture}",
        output_folder=tmp_path,
    )
    coarse_ordinary_krylov = install_krylov_counter(coarse_bridge)
    out_coarse = coarse_bridge.mech_step(0, dF, dt=1.0)
    timings["coarse_ordinary"] = time.perf_counter() - t0
    if not out_coarse.get("converged", False):
        raise RuntimeError(f"majority-vote coarse did not converge: {out_coarse}")
    newton["coarse_ordinary"] = int(out_coarse["newton_iterations"])
    krylov["coarse_ordinary"] = _counter_total(coarse_ordinary_krylov)
    residuals["coarse_ordinary"] = float(out_coarse["residual"])
    P_coarse_field = per_voxel_pk1(coarse_bridge)
    F_coarse_field = per_voxel_f(coarse_bridge)
    P_coarse = coarse_bridge.homogenize_P()
    avg_coarse, _mass_coarse = phase_averages_from_labels(P_coarse_field, coarse)
    cauchy_coarse = cauchy_statistics(P_coarse_field, F_coarse_field)

    bundle = assemble_composite_boxel_bundle(params)
    t0 = time.perf_counter()
    combo_bridge, combo_models = finite_bridge(
        tuple(int(s) for s in bundle.coarse_shape_xyz),
        physical,
        bundle.runtime_material_id,
        composite_bundle=bundle,
        sim_name=f"f7_combo_{fixture}",
        output_folder=tmp_path,
    )
    coarse_combo_krylov = install_krylov_counter(combo_bridge)
    out_combo = combo_bridge.mech_step(0, dF, dt=1.0)
    timings["coarse_combo"] = time.perf_counter() - t0
    if not out_combo.get("converged", False):
        raise RuntimeError(f"coarse ComBo did not converge: {out_combo}")
    newton["coarse_combo"] = int(out_combo["newton_iterations"])
    krylov["coarse_combo"] = _counter_total(coarse_combo_krylov)
    residuals["coarse_combo"] = float(out_combo["residual"])
    P_combo_field = per_voxel_pk1(combo_bridge)
    F_combo_field = per_voxel_f(combo_bridge)
    P_combo = combo_bridge.homogenize_P()
    cauchy_combo = cauchy_statistics(P_combo_field, F_combo_field)

    sd = combo_bridge._sim_data
    F_state = np.asarray(sd.strain.to_numpy(), dtype=np.float64)
    recon = recover_finite_physical_phase_fields(combo_bridge._dm, combo_models, F_state)
    report = finite_combo_diagnostics_report(combo_bridge._dm, F_state, sd)

    phase_err_coarse = {}
    phase_err_combo = {}
    for p in PHYSICAL_PHASE_IDS:
        reference = avg_fine[p]
        if reference is None:
            raise RuntimeError(f"fine reference has no phase-{p} voxels")
        phase_err_coarse[p] = (
            frobenius_rel(avg_coarse[p], reference) if avg_coarse[p] is not None else float("inf")
        )
        phase_err_combo[p] = (
            frobenius_rel(recon.pk1_averages[p], reference)
            if recon.pk1_averages[p] is not None
            else float("inf")
        )

    err_coarse = frobenius_rel(P_coarse, P_fine)
    err_combo = frobenius_rel(P_combo, P_fine)
    return FiniteCampaignRecord(
        fixture=fixture,
        geometry_class=FINITE_GEOMETRY_CLASS[fixture],
        backend="cpu",
        F_bar=F_bar,
        fine_shape=tuple(int(s) for s in fine.shape),
        coarse_shape=tuple(int(s) for s in coarse.shape),
        block_shape=block,
        P_fine=P_fine,
        P_coarse=P_coarse,
        P_combo=P_combo,
        err_coarse_vs_fine=err_coarse,
        err_combo_vs_fine=err_combo,
        combo_beats_coarse=err_combo < err_coarse,
        phase_averages_fine=avg_fine,
        phase_averages_coarse=avg_coarse,
        phase_averages_combo=dict(recon.pk1_averages),
        phase_err_coarse=phase_err_coarse,
        phase_err_combo=phase_err_combo,
        cauchy_fine=cauchy_fine,
        cauchy_coarse=cauchy_coarse,
        cauchy_combo=cauchy_combo,
        newton_iterations=newton,
        krylov_iterations=krylov,
        local_iterations=local_iteration_totals(combo_bridge._dm),
        populations=dict(report.populations),
        diagnostics=report.as_dict(),
        timings=timings,
        residuals=residuals,
        combo_bridge=combo_bridge,
        combo_models=combo_models,
    )
