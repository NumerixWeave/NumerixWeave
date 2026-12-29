#!/usr/bin/env python3
"""Public-beta demo V&V: run the demos by lane, digest their outputs, compare two hosts.

The bar (owner, 2026-11): a CUDA x64 run (on a GPU cluster) and a macOS arm64 CPU run must
agree, and each demo must also pass the strongest check its outputs allow. This tool
does the three parts with one demo list, so both hosts run exactly the same thing:

``run``      runs the demos of one lane (or ``all``) the way ``tools/run_all_demos.py``
             does (cwd = demo dir, ``python run.py [args]``, the same expected exit
             codes), but with the interpreter that runs this script, so it works inside
             a job environment where there is no ``uv``. After each demo it
             digests every file the demo wrote and appends the entry to
             ``<out>/digest.json`` (written after every demo, so a wall-time kill keeps
             the finished ones). Each entry records the start and end time of the demo
             process and its wall time (``wall_s``, process start-up included). With
             ``--native`` every run is followed by its ``@native`` twin (see below).
``compare``  diffs two sets of digests (CUDA x64 vs arm64 CPU) with per-demo tolerance
             classes and re-evaluates every per-demo check; exit 1 on any FAIL.
``list``     prints the lanes, the runs per host and the estimated wall time.
``summary``  prints the status and wall time of every run in each digest and, for an
             ``@native`` run, its wall time over that of the shipped run in the same digest.
``stage-meshes`` packs the FEM meshes the lanes need (``--all-demo-meshes``: every
             demo mesh, for the pytest suites) into
             ``dev/demo_vv/stage/fem_meshes.tar.gz`` under the workspace root (the folder
             holding ``tools/``; created on demand and ignored by git). A cluster upload that leaves the generated
             ``examples/fem/demos/*/meshes`` out unpacks this archive before the demos run.

Digest (schema ``nw-demo-vv-digest/1``): per run, the exit status, the Taichi arch the
run started on, and, for every array the demo wrote (FastDump / tifft chunk ``meta.json``
+ ``.bin`` pairs, ``.npz``, ``.npy``, ``.vti``), shape, dtype, non-finite count, min, max,
mean, absmax, L2 norm, per-component means for small trailing shapes, fractions above
0.1/0.5/0.9, and a sha256 of the bytes; label arrays (integers, <= 16 values) also keep
their counts and, up to LABEL_CELLS_MAX cells, the cells themselves. CSV columns and
numeric JSON leaves become scalars. ``frames`` lists the simulated time of every dumped
frame; long step series are subsampled to the first, the last and the frames nearest
1/3 and 2/3 of the time span, and compare pairs frames by time (``align_frames``).

Windows: the L-class FEM demos take hours to days on a Mac CPU. For those the lane also
runs a *window*, a derived config that keeps the first part of the same load path (the
BC ramps carry absolute ``t_end``, so a shorter ``solver.time.total`` is a prefix of the
full run). Both hosts run the window; the full run is CUDA-only and is judged by its
checks. Derived configs are written next to the original (``_vv_<tag>_<name>.yaml``, so
relative mesh paths resolve) and deleted after the run.

Native paths (``run --native``): a library that adapts an NW_Engine native operation ships
a ``_nw_engine`` module whose ``set_path_override("native")`` makes every adapted operation
of that library take the native path when its kernel compiles (``native_adapters`` finds
them, so a new adapter needs no change here). The ``@native`` twin of a run starts the same
``run.py`` with the same arguments after forcing every adapter to native, so it differs from
the shipped run only in the path of the adapted operations; its outputs are digested like any
other run. A native operation the engine lacks raises when its kernel compiles, so the twin
fails instead of falling back. The override lives in the demo's own process: a demo that
starts further Python processes runs them on the qualified-set rule. ``--native`` needs
NW_Engine (``taichi.nw``); upstream Taichi provides no native operation. The twin runs right
after the shipped run and loads from the offline kernel cache every kernel the override does
not change, so a native/shipped ratio compares like with like only when the shipped run also
started warm (run the lane twice, or on a warm cache slot).

    python tools/demo_vv.py list
    python tools/demo_vv.py run --lane vv_s --host arm64 --out results/demo_vv_arm64/vv_s
    python tools/demo_vv.py compare --a results/cluster/<job>/results/demo_vv/*/digest.json \\
        --b results/demo_vv_arm64/*/digest.json --out results/demo_vv_compare.json
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import copy
import glob
import hashlib
import json
import math
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import tarfile
import time
import warnings
import zlib
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
EXAMPLES_ROOT = REPO_ROOT / "examples"
STAGE_DIR = REPO_ROOT / "dev" / "demo_vv" / "stage"
MESH_ARCHIVE = STAGE_DIR / "fem_meshes.tar.gz"
SCHEMA = "nw-demo-vv-digest/1"
HOSTS = ("cuda", "arm64")
EXPECTED_ARCH = {"cuda": "cuda", "arm64": "arm64"}

sys.path.insert(0, str(TOOLS_DIR))
import run_all_demos  # noqa: E402  (sibling module: demo discovery and the retired list)

# ---------------------------------------------------------------------------------------
# Tolerance classes: the recommended cross-backend tolerances per kind of demo output.
# field_rtol applies to every statistic of a field: the array statistics (scaled by the
# larger absmax) and the CSV/JSON scalars that summarise a field (``vz_max``,
# ``von_mises_min``, ``max_damage``: a STAT_AFFIX on the quantity name, scaled by the
# quantity's scale, scalar_scales). scalar_rtol applies to the genuine scalar outputs
# (energies, reaction forces, wave speeds, check values), which integrate over the
# field and are smoother than any pointwise extreme of it; only the explicit class sets
# them apart (5e-2 vs 1e-3), the others hold both to one value. label_frac is the share
# of cells an integer / label array may change (``compare_labels``). A floor of 8 ulps
# of the stored dtype is applied on top, so an f32 FastDump never fails on its own
# rounding. Solver diagnostics and run-length bookkeeping are reported, not judged
# (DIAG_TOKENS, TIME_AXIS).
# ---------------------------------------------------------------------------------------
TOLERANCES: dict[str, dict[str, float]] = {
    "numpy": {"field_rtol": 1e-10, "scalar_rtol": 1e-10, "label_frac": 0.0},  # backend-free
    "linear": {"field_rtol": 1e-8, "scalar_rtol": 1e-8, "label_frac": 1e-3},  # linear solves
    "implicit": {"field_rtol": 1e-6, "scalar_rtol": 1e-6, "label_frac": 1e-3},  # Newton / QS
    "implicit_newton": {"field_rtol": 1e-4, "scalar_rtol": 1e-4, "label_frac": 1e-3},  # below
    "pf": {"field_rtol": 1e-8, "scalar_rtol": 1e-8, "label_frac": 1e-2},  # tipf explicit FD
    "atomic_f32": {"field_rtol": 1e-5, "scalar_rtol": 1e-5, "label_frac": 1e-3},  # f32 atomics
    "explicit": {"field_rtol": 5e-2, "scalar_rtol": 1e-3, "label_frac": 1e-3},  # dynamics
}
# Label budgets. A label array (an argmax of phase fields, a thresholded indicator) is
# piecewise constant: two backends that agree on the underlying fields to 1e-8 still
# flip every cell where the argmax is a tie, and a flip moves l2 by a whole label, not by
# rounding. So labels are judged by the share of cells that changed, never by l2. The
# NumPy class is bitwise (no backend in the loop, no tie can break differently). tipf
# labels sit on mirror-symmetric interfaces where a whole grid line can tie: 1e-2 is one
# line of a 100-cell grid, and pf/01a flips 9 of 1891 cells (4.8e-3). Elsewhere labels
# are generated microstructure (seeded, bitwise on both hosts) or a threshold of
# a solved field; 1e-3 lets a few tie cells through and still fails a moved phase region.
# implicit_newton: a nonlinear Newton-Krylov solve that stops on a relative residual
# (``||R|| < rtol ||R0||``) leaves a state error of up to cond(K) x rtol, and where the
# inexact Krylov solve inside it stops moves with the reduction order, so even two runs
# on one host differ by that much. fem/02 (rtol 1e-8, elastoplastic plate with a hole):
# two identical arm64 runs differ by 5-16e-6 relative with both converged, 0.4-5e-5 with
# nk_krylov_maxiter=1000 (scratchpad fem02diag, 2026-11-05), so the generic 1e-6 fails a
# converged run against itself. 1e-4 is twice the worst converged spread and no looser:
# a run that did not converge is caught by the log check (NONCONVERGENCE), not here.
# The class goes to a demo only on that evidence (same-host repeat runs differing beyond
# the implicit class with both converged), via the ``tol`` of its runs in LANES; fem/02 is
# the only one so far. fem/10, fem/04b, fem/22 and fem/23 solve at rtol 1e-6..1e-5 but
# have no repeat-run evidence and stay in ``implicit`` until they do.
LABEL_CELLS_MAX = 1 << 20  # label arrays up to this size are stored per cell in the digest

# Scalars that are timings, check errors or bookkeeping: recorded, not compared. Matched
# against the quantity name (``scalar_quantity``), so ``solve_s.final`` is a timing too.
SCALAR_SKIP = re.compile(
    r"elapsed|wall|duration|seconds|timestamp|time_s\b|_s$|error|host|profil|path|file|version",
    re.IGNORECASE,
)
# Solver diagnostics: residual norms, iteration counts, exit flags, line-search steps.
# They describe how a solve went, not the state it reached. A Krylov or Newton residual
# stops anywhere below its tolerance, and where it stops moves with the reduction order,
# so two backends that agree on the state to 1e-10 can disagree on the final residual by
# percent and on the iteration count by one. They are reported (``diagnostics``), never
# judged: a solve that really went wrong shows in the state arrays, the status or the
# checks. Matched on whole name tokens, so ``normal`` is not caught; a bare ``norm`` counts
# only next to a solver token (``linear_norm``, ``nk_initial_norm``), so the state
# quantity ``force_norm`` is still compared.
DIAG_TOKENS = frozenset(
    {"residual", "residuals", "resid", "rnorm", "iter", "iters", "iteration", "iterations"}
    | {"its", "nit", "niter", "backtracks", "flag", "flags", "ls", "krylov"}
)
SOLVER_TOKENS = frozenset(
    {"linear", "lin", "nk", "newton", "cg", "pcg", "gmres", "minres", "bicgstab", "solver"}
)
# A statistic of a quantity, not the quantity: stripped to group ``x_min``/``x_max``/... .
STAT_SUFFIX = re.compile(r"(\.(final|min|max|mean|n|len|sum)|\[\d+\])+$")
STAT_AFFIX = re.compile(r"((^|_)(min|max|mean|avg|abs|absmax)$)|(^(min|max|mean|avg)_)")
COUNT_STATS = (".n", ".len", ".sum")  # counts and sums do not set a quantity's scale
# Energy ledgers: a CSV with a ``balance`` column is an energy log (``E_*`` / ``W_*`` terms,
# ``KE``, and the closing residual ``balance``). Each of its terms is an f64 sum over ~1e5
# elements or nodes, so a term that is mathematically zero (``E_kin_other``, ``W_loads``,
# ``balance``) comes out as round-off at ~1e-14 of the largest term, and the two hosts
# round differently. A relative tolerance on such a zero is meaningless, so the terms of
# one ledger are held to ENERGY_LOG_EPS times the ledger's energy scale
# (``energy_log_scales``); ``balance_rel`` is already relative and is held to
# ENERGY_LOG_EPS itself. 1e-10 sits four orders above the round-off of such sums and far
# below any physical difference.
ENERGY_LOG_EPS = 1e-10
ENERGY_TERM = re.compile(r"^(E|W)_[A-Za-z0-9_]+$|^(KE|PE|SE|energy|balance)$", re.IGNORECASE)
# Run-length bookkeeping: the time axis and the step / row / frame counts. With a CFL-
# adaptive dt or time-interval dumps the two hosts take different numbers of steps over
# the same horizon, so the row count of a per-step log, the step index of a frame, the
# simulated time of row i and the dt are not comparable quantities. They are reported
# (``diagnostics``); the run length is judged once, by the final time each host reached
# (``run_length_problems``), and frames are aligned by time (``align_frames``). Matched on
# the last name component of the quantity (``steps[3].time`` -> ``time``), whole name only,
# so ``arrival_time`` or ``wave_speed`` is still compared.
TIME_AXIS = frozenset(
    {"time", "t", "dt", "step", "steps", "n_steps", "nsteps", "step_index", "steps_written"}
    | {"steps_requested", "frames", "n_frames", "wrote_output", "increment", "increments"}
)
RUN_LENGTH_STATS = (".n", ".len")  # row / list counts
STEP_TOKEN = re.compile(r"(?<![0-9])([0-9]{6,8})(?![0-9])")
MAX_SERIES = 4
SMALL_ARTIFACT_BYTES = 2_000_000
ARTIFACT_SUFFIXES = {".json", ".csv", ".txt", ".log", ".md", ".pvd"}


@dataclass(frozen=True)
class VVRun:
    """One demo invocation of the V&V plan."""

    demo_id: str
    tol: str
    tag: str = ""  # run-id suffix: "[case]" variants or "@win" windows
    args: tuple[str, ...] = ()
    hosts: tuple[str, ...] = HOSTS
    config: str | None = None  # tifem config to derive from (window / output overrides)
    window: dict[str, Any] | None = None  # {"total": s} or {"n_steps": k}
    output: dict[str, Any] | None = None  # output-block overrides for the derived config
    timeout_s: float = 3 * 3600
    est_cuda_min: float = 5.0  # estimated wall on an A100 (cold cache)
    est_arm64_min: float = 5.0  # estimated wall on an M2 Ultra (CPU f64)
    native: tuple[str, ...] = ()  # adapter modules forced to the native path ("@native")
    cpu_threads: int | None = None
    requires: tuple[str, ...] = ()  # REQUIREMENTS keys, checked before the run on their hosts
    checks_only: str = ""  # why the hosts are not compared: each is judged by its checks

    @property
    def run_id(self) -> str:
        return self.demo_id + self.tag

    @property
    def derived(self) -> bool:
        return self.window is not None or self.output is not None


def _w(
    demo_id: str,
    tol: str,
    config: str,
    window: dict,
    output: dict | None = None,
    tag: str = "@win",
    **kw,
):
    """The window run of an L-class FEM demo: both hosts. A demo with several windowed
    configs names each one in ``tag`` (``[case]@win``)."""
    return VVRun(
        demo_id,
        tol,
        tag=tag,
        config=config,
        window=window,
        output=output,
        **{"timeout_s": 1.5 * 3600, **kw},
    )


def _full(demo_id: str, tol: str, config: str | None = None, output: dict | None = None, **kw):
    """The full run of an L-class FEM demo: CUDA only, judged by its checks."""
    return VVRun(demo_id, tol, hosts=("cuda",), config=config, output=output, **kw)


@dataclass(frozen=True)
class HostSupport:
    """The hosts a demo runs on when they are fewer than ``HOSTS``, and why. A demo without
    an entry in ``HOST_SUPPORT`` must be compared on every host; one with an entry must have
    a run on exactly its hosts and none elsewhere (``host_support_problems``)."""

    hosts: tuple[str, ...]
    reason: str


HOST_SUPPORT: dict[str, HostSupport] = {}


def supported_hosts(demo_id: str, support: dict[str, HostSupport] | None = None) -> tuple:
    entry = (HOST_SUPPORT if support is None else support).get(demo_id)
    return HOSTS if entry is None else entry.hosts


def host_support_problems(
    runs: list[VVRun] | None = None,
    support: dict[str, HostSupport] | None = None,
    demos: list[str] | None = None,
) -> list[str]:
    """Every way the lanes and the host declarations disagree; empty when they agree.

    A declaration needs a reason and a non-empty proper subset of ``HOSTS``. Every demo
    needs one run on all of its supported hosts (all of ``HOSTS`` when it declares none),
    and no run on a host it does not support. A demo whose runs cover fewer hosts without a
    declaration is reported with the hosts it lacks."""
    runs = [r for _, r in all_runs()] if runs is None else runs
    support = HOST_SUPPORT if support is None else support
    demos = sorted({r.demo_id for r in runs}) if demos is None else demos
    out = []
    for demo_id, entry in sorted(support.items()):
        if not entry.reason.strip():
            out.append(f"{demo_id}: declares hosts {list(entry.hosts)} without a reason")
        if not entry.hosts or not set(entry.hosts) < set(HOSTS):
            out.append(
                f"{demo_id}: declared hosts {list(entry.hosts)} are not a proper subset of "
                f"{list(HOSTS)}"
            )
    for demo_id in demos:
        hosts = set(supported_hosts(demo_id, support))
        own = [r for r in runs if r.demo_id == demo_id]
        for r in own:
            extra = set(r.hosts) - hosts
            if extra:
                out.append(f"{r.run_id}: runs on {sorted(extra)}, which the demo does not support")
        if not any(set(r.hosts) == hosts for r in own):
            seen = set().union(*(set(r.hosts) for r in own)) if own else set()
            what = "declared hosts" if demo_id in support else "hosts (no declaration)"
            out.append(
                f"{demo_id}: no run on all of its {what} {sorted(hosts)}"
                + (f"; runs cover {sorted(seen)}" if own else "")
            )
    return out


# ------------------------------------------------------------------------- run requirements
# solver.mechanical.linear_solver: direct on CUDA is the tisolvers EngineDirectBackend:
# NW_Engine's sparse.direct_solver (ti.nw.sparse.DirectSolver, cuDSS, f64). Without it tifem
# refuses the config. From capability version 49 the solve passes b and x to cuDSS as fields
# (older engines copy them), and with sparse.assemble_csr_values_into the tangent values are
# built on the device (otherwise on the host, logged); neither is required.
CUDA_DIRECT_OPERATION = "sparse.direct_solver"
CUDA_FIELD_OPERANDS_VERSION = 49
CUDA_DEVICE_ASSEMBLY_OPERATION = "sparse.assemble_csr_values_into"
CUDSS_ENV = "TI_CUDSS_LIBRARY"


def cuda_direct_solver_requirements() -> dict[str, Any]:
    """What this interpreter's engine offers the CUDA direct solve. ``problem`` is None when
    the solve can run, else the reason it cannot."""
    info: dict[str, Any] = {
        "operation": CUDA_DIRECT_OPERATION,
        "capabilities_version": None,
        "field_operands": False,
        "device_assembly": False,
        CUDSS_ENV: os.environ.get(CUDSS_ENV),
        "problem": None,
    }
    try:
        import taichi as ti
    except ImportError as exc:
        info["problem"] = f"cannot import taichi: {exc}"
        return info
    nw = getattr(ti, "nw", None)
    version = getattr(nw, "CAPABILITIES_VERSION", 0) if nw is not None else 0
    version = version if isinstance(version, int) else 0
    info["capabilities_version"] = version or None

    def supports(operation: str) -> bool:
        try:
            return bool(nw.supports(operation, dtype="f64", arch="cuda"))
        except Exception:
            return False

    if nw is None or version < 1:
        info["problem"] = (
            "this Taichi is not NW_Engine (no taichi.nw): linear_solver direct on CUDA needs "
            f"NW_Engine's {CUDA_DIRECT_OPERATION} (ti.nw.sparse.DirectSolver, cuDSS)"
        )
        return info
    info["field_operands"] = version >= CUDA_FIELD_OPERANDS_VERSION
    info["device_assembly"] = supports(CUDA_DEVICE_ASSEMBLY_OPERATION)
    library = info[CUDSS_ENV]
    if not supports(CUDA_DIRECT_OPERATION):
        info["problem"] = (
            f"NW_Engine (capabilities version {version}) does not provide "
            f"{CUDA_DIRECT_OPERATION} for f64 on cuda"
        )
    elif getattr(getattr(nw, "sparse", None), "DirectSolver", None) is None:
        info["problem"] = (
            f"NW_Engine (capabilities version {version}) has no ti.nw.sparse.DirectSolver"
        )
    elif not library:
        info["problem"] = f"{CUDSS_ENV} is not set: the engine's cuDSS solver needs libcudss.so.1"
    elif not Path(library).is_file():
        info["problem"] = f"{CUDSS_ENV}={library} is not a file"
    return info


#: requirement -> (hosts it applies on, probe returning a dict with ``problem``)
REQUIREMENTS = {"cuda_direct_solver": (("cuda",), cuda_direct_solver_requirements)}


def blocked_entry(run: VVRun, reasons: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The digest entry of a run that did not start because a requirement is missing."""
    problems = [f"{name}: {reasons[name]['problem']}" for name in run.requires]
    return {
        "demo_id": run.demo_id,
        "tol": run.tol,
        "status": "blocked",
        "returncode": None,
        "reason": "; ".join(problems),
        "requirements": {name: reasons[name] for name in run.requires},
        "checks": [],
    }


A24 = "fem/24_anisotropic_plasticity"
RMT = "fem/demo_RMT"
# The roller path demos solve with linear_solver: direct (sparse LU on a CPU, cuDSS on CUDA).
# Their arc-length paths change contact sets and cut back where round-off decides, so the
# pre-cracked run is judged on each host by its checks (157 accepted states on arm64, 160
# on a GPU with cuDSS; plateau 136.97 N against 137.04 N).
_DIRECT = ("cuda_direct_solver",)
_PRECRACK_PATH = (
    "the pre-cracked arc-length path takes a different number of states on each host "
    "(contact switches and cut-backs follow round-off); both are held to the plateau band"
)
LANES: dict[str, list[VVRun]] = {
    # S class (< 5 min CPU each): JIT-dominated on CUDA.
    "vv_s": [
        VVRun("damage_seeding/01_gaussian_blobs", "atomic_f32", est_cuda_min=2, est_arm64_min=1),
        VVRun("damage_seeding/02_pf_czm_penny_crack", "numpy", est_cuda_min=1, est_arm64_min=1),
        VVRun("damage_seeding/03_pf_czm_curved_band", "numpy", est_cuda_min=1, est_arm64_min=1),
        VVRun("pf/01a_three_phase_liquid_layer_gb_2d", "pf", est_cuda_min=2, est_arm64_min=1),
        VVRun(
            "pf/01a_three_phase_liquid_layer_gb_2d_binary_ac",
            "pf",
            est_cuda_min=2,
            est_arm64_min=1,
        ),
        VVRun("pf/01b_three_phase_liquid_layer_gb_3d", "pf", est_cuda_min=3, est_arm64_min=2),
        VVRun("pf/02a_three_phase_grooving_dihedral_2d", "pf", est_cuda_min=3, est_arm64_min=4),
        VVRun("pf/05_binary_allen_cahn_mixed_bc_3d", "pf", est_cuda_min=2, est_arm64_min=2),
        VVRun(
            "pf/03_three_phase_three_species_solidification_3d",
            "pf",
            est_cuda_min=1,
            est_arm64_min=1,
        ),
        VVRun("pf/04_grain_structure_to_fft_elasticity", "linear", est_cuda_min=5, est_arm64_min=3),
        VVRun("fem/00_elastic_smoke", "linear", est_cuda_min=3, est_arm64_min=1),
        VVRun("fem/21_expanding_shell_coupled", "explicit", est_cuda_min=4, est_arm64_min=2),
        VVRun("fem/22_layered_ply_orientation", "linear", est_cuda_min=3, est_arm64_min=1),
        VVRun("fem/23_oriented_fibre_hgo", "implicit", est_cuda_min=3, est_arm64_min=2),
        VVRun("fem/24_cohesive_interface", "linear", est_cuda_min=3, est_arm64_min=1),
        VVRun(A24, "linear", est_cuda_min=2, est_arm64_min=1),  # default case legacy_control
        VVRun("fem/26_zhang2023_expanding_shell", "explicit", est_cuda_min=4, est_arm64_min=4),
        VVRun("fem/27_composite_boxel_perfect_bond", "linear", est_cuda_min=2, est_arm64_min=1),
        VVRun("fem/28_composite_boxel_chen_interface", "implicit", est_cuda_min=3, est_arm64_min=2),
        VVRun("fem/31_chaboche_cyclic_cube", "explicit", est_cuda_min=2, est_arm64_min=1),
        VVRun("fft/03_linear_elasticity_homogenization", "linear", est_cuda_min=3, est_arm64_min=2),
        VVRun("fft/04_linear_elasticity_spheres", "linear", est_cuda_min=3, est_arm64_min=2),
        VVRun("fft/05_hyperelasticity_homogenization", "implicit", est_cuda_min=3, est_arm64_min=2),
        VVRun("fft/06_woven_fibre_orientation", "implicit", est_cuda_min=3, est_arm64_min=2),
        VVRun("fft/07_seeded_damage_npz", "explicit", est_cuda_min=2, est_arm64_min=1),
    ],
    # The roller path demos on the direct solver; on CUDA they need the engine's cuDSS solve.
    "vv_direct": [
        VVRun(
            "fem/29_ilss_short_beam",
            "implicit",
            requires=_DIRECT,
            est_cuda_min=10,
            est_arm64_min=2,
        ),
        VVRun(
            "fem/30_curved_beam_four_point",
            "implicit",
            requires=_DIRECT,
            est_cuda_min=10,
            est_arm64_min=4,
            cpu_threads=1,
        ),
        VVRun(
            "fem/30_curved_beam_four_point",
            "implicit",
            tag="[precrack]",
            args=("config_precrack.yaml",),
            requires=_DIRECT,
            checks_only=_PRECRACK_PATH,
            est_cuda_min=20,
            est_arm64_min=26,
            cpu_threads=2,
        ),
    ],
    # M class and the compile-bound probes.
    "vv_m": [
        VVRun("pf/02b_three_phase_grooving_dihedral_3d", "pf", est_cuda_min=10, est_arm64_min=30),
        VVRun("fft/01_elastic_pff_random_spheres", "explicit", est_cuda_min=8, est_arm64_min=5),
        VVRun("fft/02_constrained_damage", "explicit", est_cuda_min=8, est_arm64_min=5),
        VVRun("fft/07_anisotropic_plasticity", "implicit", est_cuda_min=15, est_arm64_min=8),
        VVRun(
            A24,
            "implicit",
            tag="[finite_strain]",
            args=("--case", "finite_strain"),
            est_cuda_min=6,
            est_arm64_min=10,
        ),
        VVRun(
            A24,
            "implicit",
            tag="[generalized_gtn]",
            args=("--case", "generalized_gtn"),
            est_cuda_min=5,
            est_arm64_min=10,
        ),
        VVRun("fem/20_spall_plate_impact_explicit", "explicit", est_cuda_min=10, est_arm64_min=10),
        VVRun("fem/25_zhang2023_plate_impact_spall", "explicit", est_cuda_min=10, est_arm64_min=15),
    ],
    # M-class FEM: full runs on both hosts where the Mac can afford it, windows otherwise.
    "vv_fem_a": [
        _w(
            "fem/10_qs_tl_powerlaw_plastic",
            "implicit",
            "config.yaml",
            {"n_steps": 20},
            est_cuda_min=15,
            est_arm64_min=25,
        ),
        _full(
            "fem/10_qs_tl_powerlaw_plastic",
            "implicit",
            timeout_s=2.5 * 3600,
            est_cuda_min=60,
            est_arm64_min=0,
        ),
        _w(
            "fem/12_expdyn_tl_jc_coupled_pff",
            "explicit",
            "config.yaml",
            {"total": 2.0e-5},
            est_cuda_min=10,
            est_arm64_min=20,
        ),
        _full(
            "fem/12_expdyn_tl_jc_coupled_pff",
            "explicit",
            timeout_s=2.5 * 3600,
            est_cuda_min=45,
            est_arm64_min=0,
        ),
        # 250 implicit steps, about 150 s on a loaded 24-core Mac (CPU f64): full runs on both
        # hosts, the smooth start (config.yaml) and the initial-velocity start, each with
        # average acceleration and with dissipative Newmark.
        VVRun("fem/11_impdyn_tl_evp_thermorad", "implicit", est_cuda_min=10, est_arm64_min=5),
        *(
            VVRun(
                "fem/11_impdyn_tl_evp_thermorad",
                "implicit",
                tag=f"[{variant}]",
                args=(f"config_{variant}.yaml",),
                est_cuda_min=10,
                est_arm64_min=5,
            )
            for variant in ("initial_velocity", "dissipative", "initial_velocity_dissipative")
        ),
        VVRun(RMT, "explicit", timeout_s=2 * 3600, est_cuda_min=30, est_arm64_min=25),
        # 4000 implicit steps to t = 10 s: 61 min on an A100, about 4 s per step
        # on the M2 Ultra (CPU f64), so the Mac runs the first second only.
        _w(
            "fem/05_quench_block",
            "implicit",
            "config.yaml",
            {"total": 1.0},
            est_cuda_min=10,
            est_arm64_min=30,
        ),
        _full(
            "fem/05_quench_block",
            "implicit",
            timeout_s=2.5 * 3600,
            est_cuda_min=65,
            est_arm64_min=0,
        ),
        # The shipped config stops at 30 us (D38): 5,214 steps, 12 min on the M2 Ultra
        # (2026-11-08), so the full run goes on both hosts and needs no window.
        VVRun(
            "fem/01_taylor_impact",
            "explicit",
            timeout_s=1.5 * 3600,
            est_cuda_min=15,
            est_arm64_min=15,
        ),
    ],
    # L-class FEM, one per arm so each gets its own 12 h cap.
    "vv_fem_02": [
        _w(
            "fem/02_plate_with_hole",
            "implicit_newton",
            "config.yaml",
            {"n_steps": 2},
            est_cuda_min=30,
            est_arm64_min=60,
        ),
        _full(
            "fem/02_plate_with_hole",
            "implicit_newton",
            timeout_s=10 * 3600,
            est_cuda_min=180,
            est_arm64_min=0,
        ),
    ],
    "vv_fem_04": [
        _w(
            "fem/04_gtn_round_bar",
            "explicit",
            "config.yaml",
            {"total": 2.0e-5},
            output={"frequency": 500},
            est_cuda_min=10,
            est_arm64_min=40,
        ),
        # About 276k steps: every 2,000 steps keeps ~140 frames (~1.9 GB).
        _full(
            "fem/04_gtn_round_bar",
            "explicit",
            "config.yaml",
            output={"frequency": 2000},
            timeout_s=10 * 3600,
            est_cuda_min=240,
            est_arm64_min=0,
        ),
    ],
    "vv_fem_04b": [
        _w(
            "fem/04b_gtn_round_bar_quasistatic",
            "implicit",
            "config.yaml",
            {"n_steps": 5},
            output={"frequency": 1},
            est_cuda_min=30,
            est_arm64_min=45,
        ),
        _full(
            "fem/04b_gtn_round_bar_quasistatic",
            "implicit",
            timeout_s=10 * 3600,
            est_cuda_min=180,
            est_arm64_min=0,
        ),
    ],
    "vv_fem_19": [
        _w(
            "fem/19_tube_with_crack",
            "explicit",
            "sim_taylorA1_orient_axial.yaml",
            {"total": 4.0e-6},
            est_cuda_min=20,
            est_arm64_min=90,
        ),
        # 1 us dumps over 200 us = 200 frames of ~16 MB x 8 GP; every 10 us keeps 20.
        _full(
            "fem/19_tube_with_crack",
            "explicit",
            "sim_taylorA1_orient_axial.yaml",
            output={"time_interval": 1.0e-5},
            timeout_s=10 * 3600,
            est_cuda_min=420,
            est_arm64_min=0,
        ),
    ],
    # demo_RMT with heat conduction (the adiabatic default config runs in vv_fem_a). Every
    # thermal config caps dt at 3.687 ns and steps at the CFL limit of the seeded mesh (3.6 ns,
    # down to 1.5 ns once the band forms), so 80 us is about 24,500 staggered steps, each with
    # an implicit thermal solve. The 80 us and 60 us configs run in full on CUDA only and as a
    # 10 us window on both hosts; the 12 us config runs in full on both. Wall estimates are
    # scaled from the adiabatic run, not measured.
    "vv_rmt_a": [
        VVRun(
            RMT,
            "explicit",
            tag="[thermal_short]",
            args=("config_thermal_short.yaml",),
            timeout_s=5 * 3600,
            est_cuda_min=20,
            est_arm64_min=30,
        ),
        _w(
            RMT,
            "explicit",
            "config_thermal.yaml",
            {"total": 1.0e-5},
            tag="[thermal]@win",
            est_cuda_min=20,
            est_arm64_min=25,
        ),
        _full(
            RMT,
            "explicit",
            tag="[thermal]",
            args=("config_thermal.yaml",),
            timeout_s=5 * 3600,
            est_cuda_min=90,
            est_arm64_min=0,
        ),
    ],
    "vv_rmt_b": [
        _w(
            RMT,
            "explicit",
            "config_thermal_mcv.yaml",
            {"total": 1.0e-5},
            tag="[thermal_mcv]@win",
            est_cuda_min=20,
            est_arm64_min=30,
        ),
        _w(
            RMT,
            "explicit",
            "config_thermal_60us.yaml",
            {"total": 1.0e-5},
            tag="[thermal_60us]@win",
            est_cuda_min=20,
            est_arm64_min=25,
        ),
        _full(
            RMT,
            "explicit",
            tag="[thermal_mcv]",
            args=("config_thermal_mcv.yaml",),
            timeout_s=5 * 3600,
            est_cuda_min=100,
            est_arm64_min=0,
        ),
        _full(
            RMT,
            "explicit",
            tag="[thermal_60us]",
            args=("config_thermal_60us.yaml",),
            timeout_s=5 * 3600,
            est_cuda_min=70,
            est_arm64_min=0,
        ),
    ],
}

# The strongest pytest evidence attached to a demo (arm vv_checks), one pytest per member.
DEMO_CHECK_TESTS: dict[str, tuple[str, ...]] = {
    "libs/tiprpo": (
        "libs/tiprpo/tests/e2e/test_damage_seeding_demos.py",
        "libs/tiprpo/tests/regression/test_damage_seeding_demo02_golden_hash.py",
    ),
    "apps/tipf": (
        "apps/tipf/tests/e2e/test_3d_demo_smokes.py",
        "apps/tipf/tests/integration/examples/test_boundary_demos.py",
    ),
    "apps/tifft": (
        "apps/tifft/tests/regression/goose/test_goose_linear_elasticity.py",
        "apps/tifft/tests/regression/goose/test_goose_linear_elasticity_spheres.py",
        "apps/tifft/tests/regression/goose/test_goose_hyperelasticity.py",
        "apps/tifft/tests/integration/wiring/test_demo_smoke.py",
        "apps/tifft/tests/integration/aniso/test_woven_fibre_demo.py",
        "apps/tifft/tests/integration/demos/test_anisotropic_plasticity_fft_demo.py",
    ),
    "apps/tifem": (
        "apps/tifem/tests/regression/test_demo20_spall_explicit.py",
        "apps/tifem/tests/regression/test_demo21_coupled_explicit.py",
        "apps/tifem/tests/regression/test_demo_cohesive_interface.py",
        "apps/tifem/tests/regression/test_demo12_coupled.py",
        "apps/tifem/tests/regression/gtn/test_gtn_demo.py",
        "apps/tifem/tests/integration/orientation/test_tifem_layered_ply_demos.py",
    ),
    "tests": ("tests/cross_package/test_grain_structure_to_fft_demo.py",),
    "examples": ("examples/fem/tests/test_anisotropic_plasticity_demo.py",),
}


def all_runs() -> list[tuple[str, VVRun]]:
    return [(lane, run) for lane, runs in LANES.items() for run in runs]


def lane_runs(lane: str, host: str) -> list[VVRun]:
    names = list(LANES) if lane == "all" else [lane]
    unknown = [n for n in names if n not in LANES]
    if unknown:
        raise SystemExit(f"unknown lane(s) {unknown}; lanes: {', '.join(LANES)}")
    return [r for n in names for r in LANES[n] if host in r.hosts]


def active_demos() -> dict[str, run_all_demos.Demo]:
    retired = run_all_demos.retired_demos()
    return {
        d.demo_id: d
        for d in run_all_demos.discover_demos(include_variants=False)
        if d.demo_id not in retired
    }


# --------------------------------------------------------------------------- native paths
def native_adapters() -> list[str]:
    """Module names (``<package>._nw_engine``) of the NW_Engine path adapters installed.

    Finds every top-level package on this interpreter's path whose ``_nw_engine.py`` defines
    ``set_path_override``, without importing it.
    """
    import pkgutil

    found = set()
    for mod in pkgutil.iter_modules():
        root = getattr(mod.module_finder, "path", None)
        if not mod.ispkg or root is None:
            continue
        src = Path(root) / mod.name / "_nw_engine.py"
        if src.is_file() and "def set_path_override(" in src.read_text(errors="replace"):
            found.add(f"{mod.name}._nw_engine")
    return sorted(found)


def native_engine_problem(adapters: list[str]) -> str | None:
    """Why ``--native`` cannot run here, or None when it can."""
    import importlib

    if not adapters:
        return "no NW_Engine path adapter (<package>._nw_engine) is installed"
    try:
        nw = importlib.import_module(adapters[0]).engine()
    except ImportError as exc:
        return f"cannot import {adapters[0]}: {exc}"
    if nw is None:
        return "this Taichi is not NW_Engine (no usable taichi.nw), so it has no native path"
    return None


def with_native(runs: list[VVRun], adapters: list[str]) -> list[VVRun]:
    """Each run followed by its ``@native`` twin, which forces ``adapters`` to native."""
    result = []
    for run in runs:
        result.append(run)
        if adapters:
            result.append(replace(run, tag=run.tag + "@native", native=tuple(adapters)))
    return result


# Run as ``python -c NATIVE_BOOTSTRAP <adapter>... -- run.py <args>`` in the demo directory:
# force every named adapter to native, then run ``run.py`` as ``__main__`` with its usual argv.
NATIVE_BOOTSTRAP = """\
import importlib, runpy, sys
sep = sys.argv.index("--")
for name in sys.argv[1:sep]:
    importlib.import_module(name).set_path_override("native")
sys.argv = sys.argv[sep + 1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


# --------------------------------------------------------------------------- derived configs
def derive_config(run: VVRun, demo_dir: Path) -> Path:
    """Write the window / output-override config of a tifem demo next to its original."""
    import yaml

    assert run.config is not None, run
    src = demo_dir / run.config
    raw = yaml.safe_load(src.read_text(encoding="utf-8"))
    cfg = copy.deepcopy(raw)
    tag = "win" if run.window is not None else "full"
    tm = cfg["solver"]["time"]
    if run.window is not None:
        if "n_steps" in run.window:
            n = int(run.window["n_steps"])
            if "n_steps" not in tm:
                raise ValueError(f"{run.run_id}: n_steps window on a config without n_steps")
            tm["total"] = float(tm["dt"]) * n
            tm["n_steps"] = n
        else:
            total = float(run.window["total"])
            if total >= float(tm["total"]):
                raise ValueError(f"{run.run_id}: window {total} >= full {tm['total']}")
            tm["total"] = total
    out = cfg.setdefault("output", {})
    out.update(run.output or {})
    if "directory" in out:
        base = str(out["directory"]).rstrip("/")
        out["directory"] = f"{base}_vv{tag}"
        # The debug CSVs (step_diagnostics_csv, solver_iteration_csv) name their own paths,
        # usually inside the output directory: move them with it, or the window and the full
        # run write the same CSV (fem/12 did).
        for key, value in (cfg.get("debug") or {}).items():
            if key.endswith("_csv") and isinstance(value, str):
                p = Path(value)
                if p.parent.as_posix() == base:
                    cfg["debug"][key] = f"{out['directory']}/{p.name}"
                else:
                    cfg["debug"][key] = f"{p.parent.as_posix()}_vv{tag}/{p.name}"
    dst = demo_dir / f"_vv_{tag}_{src.name}"
    dst.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return dst


# --------------------------------------------------------------------------- digest
def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def array_stats(arr: np.ndarray, name: str = "") -> dict[str, Any]:
    """Order-independent statistics of one array, plus its byte hash."""
    arr = np.asarray(arr)
    out: dict[str, Any] = {
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "sha256": _sha(np.ascontiguousarray(arr).tobytes()),
    }
    if arr.dtype.kind not in "biuf" or arr.size == 0:
        return out
    a = arr.astype(np.float64, copy=False)
    finite = np.isfinite(a)
    out["nonfinite"] = int(a.size - int(finite.sum()))
    f = a[finite]
    if f.size == 0:
        return out
    out.update(
        min=float(f.min()),
        max=float(f.max()),
        mean=float(f.mean()),
        absmax=float(np.abs(f).max()),
        l2=float(math.sqrt(float(np.dot(f, f)))),
    )
    if arr.dtype.kind == "f":
        out["frac_gt"] = {str(t): float((f > t).mean()) for t in (0.1, 0.5, 0.9)}
    # Per-component means over the finite entries: (..., 3, 3) tensors give 9 (row-major),
    # (..., k<=9) give k. An all-non-finite component reports nan.
    ncomp = 0
    if arr.ndim >= 3 and arr.shape[-2:] == (3, 3):
        ncomp = 9
    elif arr.ndim >= 2 and arr.shape[-1] <= 9:
        ncomp = arr.shape[-1]
    if ncomp:
        masked = np.where(finite, a, np.nan).reshape(-1, ncomp)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out["comp_mean"] = [float(x) for x in np.nanmean(masked, axis=0)]
    if arr.dtype.kind in "biu" and arr.size:
        values, counts = np.unique(arr, return_counts=True)
        if values.size <= 16:
            out["counts"] = {str(int(v)): int(c) for v, c in zip(values, counts)}
            if 1 < arr.size <= LABEL_CELLS_MAX and -(2**15) <= values[0] <= values[-1] < 2**15:
                out["cells"] = encode_cells(arr)
    if name.split("/")[-1] == "phis" and arr.ndim >= 2 and 2 <= arr.shape[-1] <= 8:
        out["simplex_err"] = float(np.nanmax(np.abs(a.sum(axis=-1) - 1.0)))
    return out


def encode_cells(arr: np.ndarray) -> str:
    """A small label array, per cell: zlib of its C-order int16 bytes, base64 (ASCII)."""
    raw = np.ascontiguousarray(arr, dtype="<i2").tobytes()
    return base64.b64encode(zlib.compress(raw, 9)).decode("ascii")


def decode_cells(text: str, shape: list[int]) -> np.ndarray:
    return np.frombuffer(zlib.decompress(base64.b64decode(text)), dtype="<i2").reshape(shape)


def _flatten_json(obj: Any, prefix: str, out: dict[str, float]) -> None:
    if isinstance(obj, (bool, int, float)):  # bool is an int: True -> 1.0
        out[prefix] = float(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _flatten_json(v, f"{prefix}.{k}" if prefix else str(k), out)
    elif isinstance(obj, list):
        if obj and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in obj):
            if len(obj) <= 16:
                for i, x in enumerate(obj):
                    out[f"{prefix}[{i}]"] = float(x)
            else:
                v = np.asarray(obj, dtype=float)
                out[f"{prefix}.len"] = float(v.size)
                out[f"{prefix}.min"] = float(np.nanmin(v))
                out[f"{prefix}.max"] = float(np.nanmax(v))
                out[f"{prefix}.sum"] = float(np.nansum(v))
        elif len(obj) <= 64:
            for i, x in enumerate(obj):
                _flatten_json(x, f"{prefix}[{i}]", out)


def _csv_scalars(path: Path, rel: str, out: dict[str, float]) -> None:
    import csv

    with path.open(newline="") as fh:
        rows = list(csv.reader(fh))
    if len(rows) < 2:
        return
    header = rows[0]
    for j, col in enumerate(header):
        vals = []
        for row in rows[1:]:
            if j < len(row):
                try:
                    vals.append(float(row[j]))
                except ValueError:
                    vals = []
                    break
        if not vals:
            continue
        v = np.asarray(vals)
        key = f"{rel}:{col.strip()}"
        out[f"{key}.final"] = float(v[-1])
        out[f"{key}.min"] = float(np.nanmin(v))
        out[f"{key}.max"] = float(np.nanmax(v))
        out[f"{key}.n"] = float(v.size)


#: Fractions of the peak load at which ``load_drop_scalars`` reads a softening path.
LOAD_DROP_FRACTIONS = (0.9, 0.8)
LOAD_DROP_COLUMNS = ("lam", "work_total", "dissipation_total")


def load_drop_scalars(path: Path, rel: str, out: dict[str, float]) -> None:
    """Path quantities of a roller history where the load has dropped to a fraction of its peak.

    ``<rel>:lam.at_0.90_peak`` and the like: each column as a function of the load ``P``, by
    the cubic through the four accepted states after the peak that lie around the first
    crossing. Two runs that step the same path differently then agree although no accepted
    state coincides; a straight line between two states is off by 4e-4 on demo 30. A fraction
    that the run does not reach, or a load that does not fall over the four states, gives no
    value.
    """
    import csv

    with path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    try:
        load, *columns = (
            np.array([float(row[name]) for row in rows]) for name in ("P", *LOAD_DROP_COLUMNS)
        )
    except (KeyError, TypeError, ValueError):
        return
    if load.size == 0 or not np.all(np.isfinite(load)):
        return
    top = int(np.argmax(load))
    after = load[top + 1 :]
    for fraction in LOAD_DROP_FRACTIONS:
        target = fraction * load[top]
        below = np.flatnonzero(after < target)
        if after.size < 4 or below.size == 0 or below[0] == 0:
            continue
        first = min(max(int(below[0]) - 2, 0), after.size - 4)
        x = after[first : first + 4]
        if not np.all(np.diff(x) < 0.0):
            continue
        weights = [np.prod([(target - b) / (a - b) for b in x if b != a]) for a in x]
        for name, values in zip(LOAD_DROP_COLUMNS, columns, strict=True):
            y = values[top + 1 + first : top + 5 + first]
            out[f"{rel}:{name}.at_{fraction:.2f}_peak"] = float(np.dot(weights, y))


def _vti_arrays(path: Path) -> dict[str, np.ndarray]:
    import vtk  # tiprpo's writer uses the same bindings
    from vtk.util import numpy_support as vtk_np

    reader = vtk.vtkXMLImageDataReader()
    reader.SetFileName(str(path))
    reader.Update()
    image = reader.GetOutput()
    arrays: dict[str, np.ndarray] = {}
    for kind, data in (("cell", image.GetCellData()), ("point", image.GetPointData())):
        for i in range(data.GetNumberOfArrays()):
            arrays[f"{kind}:{data.GetArrayName(i)}"] = vtk_np.vtk_to_numpy(data.GetArray(i))
    return arrays


def frame_root(key: str) -> tuple[str, int, str] | None:
    """(root, step, rest) of a key in a numbered step series, ``None`` outside one.

    The last 6-8 digit token is the step: ``res/sim/step_000350/stress`` gives
    ``("res/sim/step_#", 350, "/stress")``. Every frame of one dump (its fields, its
    ``meta.json``) shares the root; ``frames`` tables are keyed by it.
    """
    m = list(STEP_TOKEN.finditer(key))
    if not m:
        return None
    last = m[-1]
    return key[: last.start()] + "#", int(last.group(1)), key[last.end() :]


def frame_times(base: Path, files: list[Path]) -> dict[str, list[list[float]]]:
    """Simulated time of every frame of every step series: ``{root: [[step, time], ...]}``.

    Read from each frame's ``meta.json`` (FastDump and tifft chunks carry ``time``), or
    from a ``manifest.json`` in the series directory or above it that lists
    ``steps: [{step, time}, ...]`` (tifft npz/vti) or parallel ``steps`` / ``times``.
    Frames whose time is not recorded (tipf npz, tifem element dumps) are left out; those
    series are matched by step index. All frames are listed, not the subsampled ones, so
    compare knows each host's dump interval and the time it reached.
    """
    dir_times: dict[str, dict[int, float]] = {}
    for p in files:
        if p.name != "manifest.json":
            continue
        with contextlib.suppress(OSError, ValueError, TypeError, KeyError):
            man = json.loads(p.read_text())
            steps, times = man.get("steps"), man.get("times")
            table: dict[int, float] = {}
            if isinstance(steps, list) and all(isinstance(x, dict) for x in steps):
                table = {int(x["step"]): float(x["time"]) for x in steps if "time" in x}
            elif isinstance(steps, list) and isinstance(times, list) and len(steps) == len(times):
                table = {int(s): float(t) for s, t in zip(steps, times)}
            if table:
                rel_dir = p.parent.relative_to(base).as_posix()
                dir_times["" if rel_dir == "." else rel_dir] = table
    out: dict[str, dict[int, float]] = {}
    for p in files:
        rel = p.relative_to(base).as_posix()
        fr = frame_root(rel)
        if fr is None or p.suffix == ".bin":
            continue
        root, step, _ = fr
        t = None
        if p.name == "meta.json":
            with contextlib.suppress(OSError, ValueError, TypeError):
                meta = json.loads(p.read_text())
                if isinstance(meta, dict) and isinstance(meta.get("time"), (int, float)):
                    t = float(meta["time"])
        if t is None:
            parts = rel.split("/")[:-1]
            for i in range(len(parts), -1, -1):
                table = dir_times.get("/".join(parts[:i]))
                if table and step in table:
                    t = table[step]
                    break
        if t is not None:
            out.setdefault(root, {})[step] = t
    return {r: [[s, t[s]] for s in sorted(t)] for r, t in sorted(out.items())}


def subsample_series(
    paths: list[Path], root: Path, times: dict[str, list[list[float]]] | None = None
) -> list[Path]:
    """Keep first, last and up to two middle members of every numbered step series.

    The middle members are the frames nearest to 1/3 and 2/3 of the simulated time span
    when the series' frame times are known (``frame_times``), else the frames at 1/3 and
    2/3 of the count. Picking by time makes both hosts digest the frames at the same
    physical time although an adaptive dt makes them dump different step indices.
    """
    groups: dict[tuple[str, str], list[tuple[int, Path]]] = {}
    singles: list[Path] = []
    for p in paths:
        fr = frame_root(p.relative_to(root).as_posix())
        if fr is None:
            singles.append(p)
            continue
        groups.setdefault((fr[0], fr[2]), []).append((fr[1], p))
    kept = list(singles)
    for (series_root, _), members in groups.items():
        members.sort()
        n = len(members)
        if n <= MAX_SERIES:
            kept.extend(p for _, p in members)
            continue
        idx = {0, n - 1, n // 3, (2 * n) // 3}
        table = {int(s): t for s, t in (times or {}).get(series_root, [])}
        if all(s in table for s, _ in members):
            t = np.array([table[s] for s, _ in members])
            targets = t[0] + (t[-1] - t[0]) * np.array([1 / 3, 2 / 3])
            idx = {0, n - 1} | {int(np.argmin(np.abs(t - x))) for x in targets}
        kept.extend(members[i][1] for i in sorted(idx))
    return sorted(kept)


def new_files(demo_dir: Path, since: float) -> list[Path]:
    out = []
    for p in demo_dir.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(demo_dir)
        if rel.parts[0] in {"meshes", "__pycache__"} or p.name.startswith("_vv_"):
            continue
        if p.suffix in {".py", ".pyc"}:
            continue
        if p.stat().st_mtime >= since - 1.0:
            out.append(p)
    return sorted(out)


def digest_outputs(demo_dir: Path, files: list[Path]) -> dict[str, Any]:
    """Digest the given output files of one run (paths relative to the demo dir)."""
    arrays: dict[str, Any] = {}
    scalars: dict[str, float] = {}
    others: dict[str, Any] = {}
    # A meta.json with a fields table owns the .bin files beside it.
    owned: set[Path] = set()
    times = frame_times(demo_dir, files)
    metas = [p for p in files if p.name == "meta.json"]
    for meta_path in subsample_series(metas, demo_dir, times):
        try:
            meta = json.loads(meta_path.read_text())
        except (OSError, ValueError):
            continue
        fields = meta.get("fields") if isinstance(meta, dict) else None
        if not isinstance(fields, dict):
            continue
        rel_dir = meta_path.parent.relative_to(demo_dir).as_posix()
        for name, spec in fields.items():
            binf = meta_path.parent / f"{name}.bin"
            try:
                arr = np.fromfile(binf, dtype=np.dtype(spec["dtype"])).reshape(spec["shape"])
            except (OSError, ValueError, KeyError, TypeError) as exc:
                arrays[f"{rel_dir}/{name}"] = {"error": repr(exc)}
                continue
            arrays[f"{rel_dir}/{name}"] = array_stats(arr, name)
    for meta_path in metas:
        owned.update(p for p in meta_path.parent.glob("*.bin"))
        owned.add(meta_path)
    data_files = [p for p in files if p not in owned and p.suffix in {".npz", ".npy", ".vti"}]
    for p in subsample_series(data_files, demo_dir, times):
        rel = p.relative_to(demo_dir).as_posix()
        try:
            if p.suffix == ".npz":
                with np.load(p, allow_pickle=False) as z:
                    for k in z.files:
                        arrays[f"{rel}::{k}"] = array_stats(z[k], k)
            elif p.suffix == ".npy":
                arrays[rel] = array_stats(np.load(p, allow_pickle=False), p.stem)
            else:
                for k, a in _vti_arrays(p).items():
                    arrays[f"{rel}::{k}"] = array_stats(a, k.split(":", 1)[1])
        except Exception as exc:  # unreadable output is evidence, not a crash
            arrays[rel] = {"error": repr(exc), "sha256": _sha(p.read_bytes())}
    for p in files:
        if p in owned and p.name != "meta.json":
            continue
        rel = p.relative_to(demo_dir).as_posix()
        try:
            if p.suffix == ".csv":
                _csv_scalars(p, rel, scalars)
                if p.name == "roller_history.csv":
                    load_drop_scalars(p, rel, scalars)
            elif p.suffix == ".json" and p.name != "meta.json":
                _flatten_json(json.loads(p.read_text()), rel, scalars)
        except (OSError, ValueError):
            pass
        if p.suffix not in {".npz", ".npy", ".vti", ".csv", ".json"}:
            size = p.stat().st_size
            others[rel] = {"size": size}
    return {"arrays": arrays, "scalars": scalars, "files": others, "frames": times}


# --------------------------------------------------------------------------- checks
DAMAGE_NAMES = re.compile(r"(^|[/:_])(phase_field|phi_spall|phi_shear|damage|history_d)$")


# A solver that reports non-convergence and carries on. tifem logs "Step %d did not
# converge" (strategies/base.py) and "Newton did not converge at step %d" (quasi_static.py)
# as warnings and keeps stepping from the unconverged state; tifft warns "Mechanical ...
# solve did not converge" and its strategies raise "step ... did not converge"; tipf
# raises "... did not converge"; tisolvers NewtonKrylov prints "Diverged at iteration" and
# the damage diagnostics "Solver appears to be diverging". Such a run can exit 0 with a
# state that is not a solution, so it fails. Deliberately not matched: per-iteration
# "NOT converged" stagger debug lines (normal inside a converging stagger) and inner
# "Max iterations reached" prints (FISTA in the hybrid solver hands over to PDAS by design).
NONCONVERGENCE = re.compile(
    r"did not converge|diverged at iteration|appears to be diverging", re.IGNORECASE
)
# The explicit-dynamics phase-field stagger under ``on_stagger_failure: accept_best``
# (tifem ``strategies/explicit_dynamic_pff.py``) logs a step whose stagger missed
# ``stagger_tol`` as "... PF stagger did not converge ...; accept_best: accepting iterate k",
# keeps the iterate with the smallest residual and reports the step converged
# (``StepResult``: an exhausted stagger under accept_best keeps the step). Its mechanical
# solve is explicit and cannot fail to converge, so such a line is the policy working, not
# a solver failure. At ``finalize`` the strategy prints how many steps that happened on.
STAGGER_ACCEPTED = re.compile(r"PF stagger did not converge .*accept_best: accepting iterate")
STAGGER_SUMMARY = re.compile(
    r"PF stagger: (\d+) of (\d+) steps hit max_stagger=\d+ \(accept_best\)"
)
# Largest share of steps whose stagger may end on an accepted best iterate. fem/12, the
# demo that opts in, accepted it on 98 of 2002 steps (4.9 %, 2026-11-06, arm64 CPU), 60 of
# 2836 (2.1 %) on CUDA, and 53 of 12256 (0.4 %, 2026-12-25, arm64 CPU); 10 % is twice the
# worst of those. A larger share means the stagger, not the physics, is deciding the damage.
STAGGER_ACCEPT_SHARE_MAX = 0.10


def log_convergence_check(text: str) -> dict[str, Any]:
    """FAIL a run whose log reports a solver non-convergence (``NONCONVERGENCE``).

    Phase-field staggers that ``accept_best`` closed (``STAGGER_ACCEPTED``) are not solver
    failures; they pass while the run's own summary (``STAGGER_SUMMARY``) shows they
    stayed within ``STAGGER_ACCEPT_SHARE_MAX`` of its steps, and the detail reports the
    share either way. Without that summary the share is unknown and the check fails.
    """
    lines = [ln.strip() for ln in text.splitlines()]
    hits = [ln for ln in lines if NONCONVERGENCE.search(ln) and not STAGGER_ACCEPTED.search(ln)]
    accepted = sum(1 for ln in lines if STAGGER_ACCEPTED.search(ln))
    if hits:
        detail = f"{len(hits)} non-convergence report(s), first: {hits[0][:160]}"
        return _check("solver_converged", False, detail)
    if not accepted:
        return _check("solver_converged", True, "none")
    summary = [m for m in map(STAGGER_SUMMARY.search, lines) if m]
    if not summary:
        detail = f"PF stagger accepted its best iterate on {accepted} step(s); no step total"
        return _check("solver_converged", False, detail)
    n_accepted, n_steps = (int(g) for g in summary[-1].groups())
    share = n_accepted / max(n_steps, 1)
    ok = share <= STAGGER_ACCEPT_SHARE_MAX
    detail = (
        f"no solver non-convergence; PF stagger accepted its best iterate (accept_best) on "
        f"{n_accepted} of {n_steps} steps ({share:.1%}, limit {STAGGER_ACCEPT_SHARE_MAX:.0%})"
    )
    return _check("solver_converged", ok, detail)


def _final(arrays: dict[str, Any], pattern: str) -> dict[str, Any] | None:
    keys = sorted(k for k in arrays if re.search(pattern, k) and "error" not in arrays[k])
    return arrays[keys[-1]] if keys else None


def _check(name: str, ok: bool, detail: str) -> dict[str, Any]:
    return {"name": name, "passed": bool(ok), "detail": detail}


def _goose(entry: dict, field_pat: str, golden: str, key: str, rtol=1e-5, atol=1e-7):
    stats = _final(entry["arrays"], field_pat)
    path = REPO_ROOT / "apps/tifft/tests/regression/data" / golden
    if stats is None or "comp_mean" not in stats:
        return _check(f"goose:{golden}", False, f"no final {field_pat} array")
    gold = np.load(path)[key].ravel()
    got = np.asarray(stats["comp_mean"])
    ok = got.shape == gold.shape and bool(np.allclose(got, gold, rtol=rtol, atol=atol))
    worst = float(np.max(np.abs(got - gold))) if got.shape == gold.shape else float("nan")
    return _check(f"goose:{golden}", ok, f"max|<{key}>-golden|={worst:.3e} (rtol {rtol})")


def _scalar(entry: dict, suffix: str) -> float | None:
    hits = [v for k, v in entry["scalars"].items() if k.endswith(suffix)]
    return hits[-1] if hits else None


#: The reference of a path whose accepted states repeat (its config.yaml, the shipped
#: solver.arc_length.line_search off), from runs made for this table on an M2 Ultra (arm64,
#: CPU f64) on 2026-12-20 at tisolvers ae1e50c3f; a repeat with line_search
#: armijo_on_cycle gave the same values. Same-host repeats differ by ~1e-13 relative in the
#: load factor (parallel reductions), so the values are held to PATH_DEMO_RTOL and the
#: accepted-step count exactly. A Linux arm64 host gave the same values.
PATH_DEMO_REFERENCES: dict[str, dict[str, float]] = {
    "fem/29_ilss_short_beam": {
        "steps": 52,
        "P.max": 3027.116576,
        "work_total.final": 0.3006778532,
        "dissipation_total.final": 0.06089929983,
    },
}
#: Demo 30 intact follows one path with 52 or 53 accepted states. Its energy steps converge to
#: ``tol_constraint = 1e-12`` of the dissipated energy, and the rounding of that sum is of the
#: same size: at step 49 the fourth iterate passes with 0.94 of the tolerance in one run and a
#: fifth is needed in another. Fewer than ``target_iters = 5`` iterations grow the next energy
#: step by 1.5, so the later states and the totals at the last one differ by up to 4 %.
#: The states before step 49 agree to 1e-10.
#:
#: The path is therefore held at fixed loads, not at fixed states: (value, relative tolerance)
#: per scalar of ``roller_history.csv``. Between the recorded 52- and 53-state runs the
#: values at 0.80 of the peak differ by 1e-8 (lam), 4e-6 (work) and 1.1e-5 (dissipation), at
#: 0.90 by 1e-11; leaving out every second state after the peak moves none by more than 1e-5.
PATH_DROP_REFERENCES: dict[str, dict[str, tuple[float, float]]] = {
    "fem/30_curved_beam_four_point": {
        "P.max": (295.6988293, 1.0e-6),
        "lam.at_0.90_peak": (0.1800738481, 1.0e-6),
        "work_total.at_0.90_peak": (0.1076590389, 5.0e-5),
        "dissipation_total.at_0.90_peak": (0.001390714298, 5.0e-5),
        "lam.at_0.80_peak": (0.1612889443, 1.0e-6),
        "work_total.at_0.80_peak": (0.08403744886, 5.0e-5),
        "dissipation_total.at_0.80_peak": (0.002537182818, 5.0e-5),
    },
}
#: ``stop_load_drop`` of those decks, and the accepted-state counts (52 and 53 recorded) that a
#: few steps grown one step earlier or later can give.
PATH_DROP_STOP = 0.8
PATH_DROP_STEPS = (48, 56)
PRECRACK_DEMO = "fem/30_curved_beam_four_point[precrack]"
# Route regression at 0.25 mm support pitch and eta_E = 10.67 microjoules.
PRECRACK_PLATEAU_N = 136.993
PRECRACK_LIMITS = {
    "front_failed_by_stop": (0.0, 0.0),
    "max_energy_travel_mm": (0.0, 0.01),
    "plateau_N": (0.97 * PRECRACK_PLATEAU_N, 1.03 * PRECRACK_PLATEAU_N),
    "max_relative_error": (0.0, 0.005),
    "support_pitch_mm": (0.249999, 0.250001),
    "track_ok": (1.0, 1.0),
}
PATH_DEMO_RTOL = 1.0e-6


def _postprocess_check(entry: dict) -> dict[str, Any]:
    scalars = entry["scalars"]
    verdicts = {k: v for k, v in scalars.items() if "checks.json[" in k and k.endswith(".passed")}
    failed = sorted(k for k, v in verdicts.items() if v == 0.0)
    return _check(
        "postprocess_checks",
        bool(verdicts) and not failed,
        f"{len(verdicts)} asserted, failed {failed[:5]}" if verdicts else "no checks.json",
    )


def path_drop_checks(entry: dict, ref: dict[str, tuple[float, float]]) -> list[dict[str, Any]]:
    """Check completion, the stop at the load drop, and the path at the loads of ``ref``."""
    done, steps = _scalar(entry, "run_info.json.completed"), _scalar(entry, "run_info.json.steps")
    peak = _scalar(entry, "roller_history.csv:P.max")
    last = _scalar(entry, "roller_history.csv:P.final")
    low, high = PATH_DROP_STEPS
    dropped = peak is not None and last is not None and last < PATH_DROP_STOP * peak
    out = [
        _postprocess_check(entry),
        _check(
            "path_completed",
            done == 1.0 and dropped and steps is not None and low <= steps <= high,
            f"completed={done} last load {last} of peak {peak} (stop below {PATH_DROP_STOP:g}), "
            f"steps={steps} in [{low}, {high}]",
        ),
    ]
    for key, (value, rtol) in ref.items():
        got = _scalar(entry, f"roller_history.csv:{key}")
        ok = got is not None and math.isclose(got, value, rel_tol=rtol)
        out.append(_check(f"reference:{key}", ok, f"{got} vs {value:.10g} (rtol {rtol:g})"))
    return out


def path_demo_checks(entry: dict, ref: dict[str, float] | None) -> list[dict[str, Any]]:
    """Check completion and postprocessing, then the intact path or pre-crack plateau."""
    out = [_postprocess_check(entry)]
    done, steps = _scalar(entry, "run_info.json.completed"), _scalar(entry, "run_info.json.steps")
    if ref is None:
        lam = _scalar(entry, "roller_history.csv:lam.final")
        out.append(
            _check(
                "path_completed",
                done == 1.0 and bool(steps) and lam is not None and lam >= 0.13,
                f"steps={steps}, final lambda={lam}, target 0.13",
            )
        )
        for key, (low, high) in PRECRACK_LIMITS.items():
            got = _scalar(entry, f"precrack.json.{key}")
            out.append(
                _check(
                    f"reference:{key}",
                    got is not None and low <= got <= high,
                    f"{got} in [{low:g}, {high:g}]",
                )
            )
        return out
    out.append(
        _check(
            "path_completed",
            done == 1.0 and steps == ref["steps"],
            f"completed={done} steps={steps} (reference {ref['steps']:g})",
        )
    )
    for key in ("P.max", "work_total.final", "dissipation_total.final"):
        got = _scalar(entry, f"roller_history.csv:{key}")
        ok = got is not None and math.isclose(got, ref[key], rel_tol=PATH_DEMO_RTOL)
        out.append(
            _check(
                f"reference:{key}",
                ok,
                f"{got} vs {ref[key]:.10g} (rtol {PATH_DEMO_RTOL:g}, arm64 reference)",
            )
        )
    return out


def demo_checks(run_id: str, entry: dict) -> list[dict[str, Any]]:
    """Generic sanity on every run, plus the strongest output check the demo allows."""
    arrays = entry["arrays"]
    out = []
    bad = sorted(k for k, s in arrays.items() if s.get("nonfinite", 0))
    out.append(_check("finite", not bad, f"non-finite in {bad[:5]}" if bad else "all finite"))
    errs = sorted(k for k, s in arrays.items() if "error" in s)
    out.append(_check("readable", not errs, f"unreadable {errs[:5]}" if errs else "ok"))
    dmg = [(k, s) for k, s in arrays.items() if DAMAGE_NAMES.search(k) and "min" in s]
    viol = [k for k, s in dmg if s["min"] < -1e-6 or s["max"] > 1 + 1e-6]
    if dmg:
        out.append(_check("damage_in_[0,1]", not viol, f"out of bounds: {viol[:5]}"))
    peeq = [k for k, s in arrays.items() if k.endswith("peeq") and "min" in s and s["min"] < -1e-12]
    if any(k.endswith("peeq") for k in arrays):
        out.append(_check("peeq_nonnegative", not peeq, f"negative: {peeq[:5]}"))
    simplex = [(k, s["simplex_err"]) for k, s in arrays.items() if "simplex_err" in s]
    if simplex:
        worst = max(e for _, e in simplex)
        out.append(_check("phis_sum_to_1", worst <= 1e-10, f"max|sum phi-1|={worst:.2e}"))
    demo = run_id.partition("[")[0]
    demo = demo.split("@")[0]
    if demo == "fft/03_linear_elasticity_homogenization":
        out.append(_goose(entry, r"/stress$", "goose_linear_elasticity_summary.npz", "sig_hom"))
    elif demo == "fft/04_linear_elasticity_spheres":
        out.append(_goose(entry, r"/stress$", "goose_le_spheres_even_summary.npz", "sig_hom"))
    elif demo == "fft/05_hyperelasticity_homogenization":
        out.append(_goose(entry, r"/P$", "goose_hyperelasticity_summary.npz", "P_hom"))
    elif demo == "fem/24_anisotropic_plasticity":
        se, fe = (
            _scalar(entry, "summary.json.stress_error_inf"),
            _scalar(entry, "summary.json.force_error_inf"),
        )
        ok = se is not None and fe is not None and se <= 1e-9 and fe <= 1e-9
        out.append(_check("oracle_stress_force", ok, f"stress {se}, force {fe} (<= 1e-9)"))
    elif demo == "fem/31_chaboche_cyclic_cube":
        errors = [
            _scalar(entry, f"summary.json.{key}")
            for key in (
                "stress_error_inf",
                "p_error_inf",
                "backstress_error_inf",
                "strain_error_inf",
            )
        ]
        ok = all(e is not None and e <= 1e-9 for e in errors)
        out.append(
            _check("oracle_material_point", ok, f"stress, p, backstress, strain {errors} (<= 1e-9)")
        )
    elif demo == "fft/07_anisotropic_plasticity":
        acc, fin = _scalar(entry, "summary.json.accepted"), _scalar(entry, "summary.json.finite")
        out.append(
            _check("oracle_accepted", acc == 1.0 and fin == 1.0, f"accepted={acc} finite={fin}")
        )
    elif demo == "pf/04_grain_structure_to_fft_elasticity":
        g = _scalar(entry, "effective_stiffness.json.effective_shear_xy")
        ph = _final(arrays, r"microstructure_from_tipf\.npz::phase$")
        if g is None or ph is None or "counts" not in ph:
            out.append(_check("reuss_voigt", False, "missing G_eff or phase counts"))
        else:
            moduli = {0: 8.0, 1: 11.0, 2: 14.0}
            n = sum(ph["counts"].values())
            f = {int(k): c / n for k, c in ph["counts"].items()}
            voigt = sum(f[i] * moduli[i] for i in f)
            reuss = 1.0 / sum(f[i] / moduli[i] for i in f)
            ok = reuss * (1 - 1e-6) <= g <= voigt * (1 + 1e-6)
            out.append(_check("reuss_voigt", ok, f"{reuss:.6g} <= G_eff={g:.6g} <= {voigt:.6g}"))
    elif run_id == PRECRACK_DEMO:
        out.extend(path_demo_checks(entry, None))
    elif demo in PATH_DEMO_REFERENCES:
        out.extend(path_demo_checks(entry, PATH_DEMO_REFERENCES[demo]))
    elif demo in PATH_DROP_REFERENCES:
        out.extend(path_drop_checks(entry, PATH_DROP_REFERENCES[demo]))
    elif demo.startswith("damage_seeding/"):
        d = _final(arrays, r"\.vti::cell:damage$")
        if d is None:
            out.append(_check("seed_peak", False, "no damage.vti"))
        elif demo.endswith("01_gaussian_blobs"):
            fr = d.get("frac_gt", {})
            ok = abs(d["max"] - 1.0) <= 1e-6 and math.isclose(
                fr.get("0.1", -1), 0.04928, rel_tol=1e-3
            )
            ok = ok and math.isclose(fr.get("0.5", -1), 0.02229, rel_tol=1e-3)
            out.append(
                _check(
                    "documented_stats",
                    ok,
                    f"max={d['max']} frac>0.1={fr.get('0.1')} frac>0.5={fr.get('0.5')}",
                )
            )
        else:
            out.append(seed_cap_check(seed_cap_stats(demo, entry.get("args", [])), d))
    return out


def seed_cap_stats(demo: str, args: list[str]) -> dict[str, Any]:
    """The analytic seed cap of a PF-CZM seeding demo (02 penny, 03 curved band) on its grid.

    Step 1 of those demos writes nothing: it evaluates the closed-form seed
    ``d_seed = d0 * profile(dist(x), ell0)`` at the cell centres ``(i + 1/2) h``,
    ``h = ell0 / spacing_divisor``
    (``examples/damage_seeding/_demo_common.py::make_point_grid``). The profile is the
    unit-peak shape of tiprpo ``pre/damage_seeding/patterns.py`` (``damage_profile`` with
    ``penny_shaped_crack`` / ``curved_band_ring``) and ``d0`` is the demo's ``run.d0``,
    which ``PFCZMSeederFFT.gen_dspread`` (``pre/damage_seeding/pf_czm.py``, the callable
    path every pattern seeder takes) multiplies in, so the seed peaks at ``d0`` times the
    profile's sampled peak. Step 2 relaxes it and
    the demo writes only the relaxed field, as float32. The seed is rebuilt here from the
    demo's config so the check holds the written field to it.
    """
    import yaml

    from tiprpo.pre.damage_seeding.patterns import DamagePatterns3D
    from tiprpo.pre.damage_seeding.relaxation import RelaxOptions

    demo_dir = EXAMPLES_ROOT / demo
    name = next((a for a in args if a.endswith((".yaml", ".yml"))), "config.yaml")
    raw = yaml.safe_load((demo_dir / name).read_text(encoding="utf-8"))
    pattern = dict(raw["seeding"]["pattern"])
    make = {
        "penny": DamagePatterns3D.penny_shaped_crack,
        "curved_band": DamagePatterns3D.curved_band_ring,
    }[pattern.pop("type")]
    run = raw["run"]
    h = float(pattern["ell0"]) / float(run["spacing_divisor"])
    axes = [(np.arange(int(n)) + 0.5) * h for n in run["grid_size"]]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    seed = (float(run["d0"]) * make(**pattern).eval(points)).astype(np.float32)
    eq = raw["seeding"].get("equilibrium", {})
    defaults = RelaxOptions()
    opts = eq.get("explicit_fft", {}) if eq.get("method", "explicit_fft") == "explicit_fft" else {}
    mode = opts.get("constraint_mode", defaults.constraint_mode)
    keep_core = bool(opts.get("keep_core", defaults.keep_core))
    core_threshold = float(opts.get("core_threshold", defaults.core_threshold))
    peak = float(seed.max())
    core = seed >= core_threshold * peak
    return {
        "peak": peak,
        "frac_gt_0.5": float((seed > 0.5).mean()),
        "core_frac": float(core.mean()),
        "core_min": float(seed[core].min()),
        "seed_limited": mode == "seed_limited",
        "keep_core": keep_core,
    }


def seed_cap_check(seed: dict[str, Any], d: dict[str, Any]) -> dict[str, Any]:
    """Hold the relaxed damage of a seeding demo to the contract of its seed cap.

    With ``constraint_mode='seed_limited'`` the relaxation clips ``d <= d_seed`` after every
    pass, and ``keep_core`` resets ``d = d_seed`` on the core ``d_seed >= core_threshold *
    max(d_seed)`` (tiprpo ``relaxation.py::_solve_fixed_history``). So the peak is the
    seed's peak, and ``{d > 0.5}`` lies between the core (when the core sits above 0.5) and
    ``{d_seed > 0.5}``. Both are exact on float32 (the cast is monotone), so the peak is
    held to two float32 ulps. The relaxed fraction itself is not analytic: it depends on
    how far the iteration budget lets the non-core cells relax.
    """
    fr = d.get("frac_gt", {}).get("0.5", -1.0)
    tol = 2 * float(np.finfo(np.float32).eps)
    if not seed["seed_limited"]:
        ok = d["max"] <= seed["peak"] + tol
        return _check("analytic_peak", ok, f"max={d['max']:.7f} <= seed {seed['peak']:.7f}")
    lo = seed["core_frac"] if seed["keep_core"] and seed["core_min"] > 0.5 else 0.0
    peak_ok = abs(d["max"] - seed["peak"]) <= tol if seed["keep_core"] else True
    ok = peak_ok and d["max"] <= seed["peak"] + tol and lo <= fr <= seed["frac_gt_0.5"]
    return _check(
        "analytic_peak",
        ok,
        f"max={d['max']:.7f} vs seed {seed['peak']:.7f}, "
        f"frac>0.5={fr:.7f} in [{lo:.7f}, {seed['frac_gt_0.5']:.7f}]",
    )


# --------------------------------------------------------------------------- run
def tree_fingerprint() -> str:
    """sha256 over the sources the demos run (no .git on the cluster)."""
    h = hashlib.sha256()
    roots = sorted(glob.glob(str(REPO_ROOT / "libs/*/src"))) + sorted(
        glob.glob(str(REPO_ROOT / "apps/*/src"))
    )
    roots.append(str(EXAMPLES_ROOT))
    skip = {"results", "meshes", "_run_logs", "__pycache__", "figures"}
    for root in roots:
        for p in sorted(Path(root).rglob("*")):
            if not p.is_file() or p.suffix not in {".py", ".yaml", ".yml", ".toml"}:
                continue
            rel = p.relative_to(REPO_ROOT)
            if skip & set(rel.parts) or p.name.startswith("_vv_"):
                continue
            h.update(rel.as_posix().encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


def host_info(host: str) -> dict[str, Any]:
    info = {
        "label": host,
        "hostname": socket.gethostname(),
        "machine": platform.machine(),
        "system": platform.system(),
        "python": sys.version.split()[0],
        "env": {k: v for k, v in os.environ.items() if k.startswith("TI_")},
    }
    with contextlib.suppress(Exception):
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if smi.returncode == 0:
            info["gpu"] = smi.stdout.strip()
    return info


def _slug(run_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "__", run_id).strip("_")


def _write_json(path: Path, data: Any) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    tmp.replace(path)


def execute(run: VVRun, demo: run_all_demos.Demo, host: str, out: Path, prune_gb: float):
    demo_dir = demo.run_py.parent
    slug = _slug(run.run_id)
    log_path = out / "logs" / f"{slug}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    derived = derive_config(run, demo_dir) if run.derived else None
    args = list(demo.args) + list(run.args)
    if derived is not None:
        args = [derived.name, *args]
    shown = [sys.executable, "run.py", *args]
    cmd = shown
    if run.native:
        cmd = [sys.executable, "-c", NATIVE_BOOTSTRAP, *run.native, "--", "run.py", *args]
    env = None
    if run.cpu_threads is not None:
        # Parallel reductions can change the cut-back sequence near a contact switch.
        env = dict(os.environ, TI_CPU_MAX_NUM_THREADS=str(run.cpu_threads))
    start = time.time()
    status, rc = "ok", None
    try:
        with log_path.open("w") as fh:
            native = f" native={','.join(run.native)}" if run.native else ""
            fh.write(f"# {run.run_id} cmd={' '.join(shown)}{native} cwd={demo_dir}\n")
            fh.flush()
            started = datetime.now(timezone.utc)
            tick = time.monotonic()
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=demo_dir,
                    stdout=fh,
                    stderr=subprocess.STDOUT,
                    timeout=run.timeout_s,
                    env=env,
                )
                rc = proc.returncode
            except subprocess.TimeoutExpired:
                status = "timeout"
            wall = time.monotonic() - tick
            ended = datetime.now(timezone.utc)
    finally:
        if derived is not None:
            derived.unlink(missing_ok=True)
    text = log_path.read_text(errors="replace")
    if status == "ok":
        ok_code = rc in demo.expected_returncodes
        ok_text = demo.expected_output is None or demo.expected_output in text
        status = "ok" if ok_code and ok_text else "fail"
    arch = re.findall(r"Starting on arch=(\w+)", text)
    files = new_files(demo_dir, start)
    entry: dict[str, Any] = {
        "demo_id": run.demo_id,
        "args": args,
        "tol": run.tol,
        "status": status,
        "returncode": rc,
        "expected_returncodes": list(demo.expected_returncodes),
        "wall_s": round(wall, 3),
        "started": started.isoformat(),
        "ended": ended.isoformat(),
        "native_paths": list(run.native),
        "taichi_arch": sorted(set(arch)),
        "cpu_threads": run.cpu_threads,
        "log": log_path.relative_to(out).as_posix(),
        "window": run.window,
        "output_overrides": run.output,
    }
    entry.update(digest_outputs(demo_dir, files))
    checks = demo_checks(run.run_id, entry)
    if arch:
        want = EXPECTED_ARCH.get(host)
        checks.append(
            _check(
                "taichi_arch",
                want is None or set(arch) == {want},
                f"started on {sorted(set(arch))}",
            )
        )
    checks.append(log_convergence_check(text))
    entry["checks"] = checks
    art = out / "artifacts" / slug
    for p in files:
        if p.suffix in ARTIFACT_SUFFIXES and p.stat().st_size <= SMALL_ARTIFACT_BYTES:
            dst = art / p.relative_to(demo_dir)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
    total = sum(p.stat().st_size for p in files if p.exists())
    entry["output_bytes"] = total
    if prune_gb > 0 and total > prune_gb * 1e9:
        for p in files:
            if p.exists() and p.stat().st_size > SMALL_ARTIFACT_BYTES:
                p.unlink()
        entry["pruned"] = True
    return entry


def cmd_run(ns: argparse.Namespace) -> int:
    out = Path(ns.out).resolve()
    demos = active_demos()
    runs = lane_runs(ns.lane, ns.host)
    if ns.native:
        adapters = native_adapters()
        problem = None if ns.dry else native_engine_problem(adapters)
        if problem is not None:
            print(f"--native: {problem}", file=sys.stderr)
            return 2
        runs = with_native(runs, adapters)
    if ns.only:
        runs = [r for r in runs if any(s in r.run_id for s in ns.only)]
    needed = sorted({n for r in runs for n in r.requires if ns.host in REQUIREMENTS[n][0]})
    digest_path = out / "digest.json"
    digest = {
        "schema": SCHEMA,
        "lane": ns.lane,
        "host": host_info(ns.host),
        "tree_fingerprint": tree_fingerprint(),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "runs": {},
    }
    if ns.dry:
        for r in runs:
            req = [n for n in r.requires if n in needed]
            print(
                f"{r.run_id}  tol={r.tol}  derived={r.derived}  timeout={r.timeout_s / 3600:.1f}h"
                + (f"  requires={','.join(req)}" if req else "")
            )
        return 0
    found = {name: REQUIREMENTS[name][1]() for name in needed}
    if found:
        digest["requirements"] = found
    for name, info in found.items():
        print(f"requirement {name}: {info['problem'] or 'met'}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    _write_json(digest_path, digest)
    rc = 0
    for r in runs:
        unmet = [n for n in r.requires if n in found and found[n]["problem"]]
        if r.demo_id not in demos:
            digest["runs"][r.run_id] = {"demo_id": r.demo_id, "status": "missing"}
            rc = 1
        elif unmet:
            entry = blocked_entry(replace(r, requires=tuple(unmet)), found)
            digest["runs"][r.run_id] = entry
            print(f"== {r.run_id}\n   blocked: {entry['reason']}", flush=True)
            rc = 1
        else:
            print(f"== {r.run_id}", flush=True)
            entry = execute(r, demos[r.demo_id], ns.host, out, ns.prune_over_gb)
            digest["runs"][r.run_id] = entry
            failed = [c["name"] for c in entry["checks"] if not c["passed"]]
            print(
                f"   {entry['status']} rc={entry['returncode']} {entry['wall_s']}s "
                f"arch={entry['taichi_arch']} arrays={len(entry['arrays'])} "
                f"checks_failed={failed}",
                flush=True,
            )
            if entry["status"] != "ok" or failed:
                rc = 1
        _write_json(digest_path, digest)
    digest["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    _write_json(digest_path, digest)
    return rc


# --------------------------------------------------------------------------- compare
def _ulp_floor(dtype: str) -> float:
    with contextlib.suppress(TypeError):
        dt = np.dtype(dtype)
        if dt.kind == "f":
            return 8 * float(np.finfo(dt).eps)
    return 0.0


def compare_arrays(a: dict, b: dict, rtol: float) -> tuple[bool, float, str]:
    """(ok, worst relative deviation / tolerance, what) for one array's statistics."""
    if "error" in a or "error" in b:
        return False, math.inf, "unreadable"
    if a.get("shape") != b.get("shape"):
        return False, math.inf, f"shape {a.get('shape')} vs {b.get('shape')}"
    if a.get("sha256") == b.get("sha256"):
        return True, 0.0, "bitwise"
    if a.get("nonfinite", 0) != b.get("nonfinite", 0):
        return False, math.inf, "nonfinite count"
    tol = max(rtol, _ulp_floor(a.get("dtype", "")), _ulp_floor(b.get("dtype", "")))
    scale = max(abs(a.get("absmax", 0.0)), abs(b.get("absmax", 0.0)))
    if scale == 0.0:
        return True, 0.0, "zero"
    worst, what = 0.0, ""
    for key in ("min", "max", "mean"):
        if key in a and key in b:
            r = abs(a[key] - b[key]) / scale / tol
            if r > worst:
                worst, what = r, key
    if "l2" in a and "l2" in b:
        r = abs(a["l2"] - b["l2"]) / max(a["l2"], b["l2"], 1e-300) / tol
        if r > worst:
            worst, what = r, "l2"
    for i, (x, y) in enumerate(zip(a.get("comp_mean", []), b.get("comp_mean", []))):
        r = abs(x - y) / scale / tol
        if r > worst:
            worst, what = r, f"comp_mean[{i}]"
    return worst <= 1.0, worst, what


def is_label_array(stats: dict) -> bool:
    """An integer / bool array: categorical, compared by changed cells (``compare_labels``)."""
    with contextlib.suppress(TypeError):
        return np.dtype(stats.get("dtype", "")).kind in "biu"
    return False


def compare_labels(a: dict, b: dict, budget: float) -> tuple[bool, float, str] | None:
    """(ok, mismatch fraction / budget, what) for two label arrays; ``None`` if not judgeable.

    Exact when both digests store the cells (``cells``): the share of cells whose label
    differs. Otherwise from the label counts, ``1/2 sum_v |n_a(v) - n_b(v)| / N``, which
    is exact when every flip goes one way (a tie resolved the other way) and a lower bound
    when flips cancel, so a zero from counts alone passes only a non-zero budget. ``None``
    (no cells, no counts: more than 16 distinct values) leaves the array to
    ``compare_arrays``.
    """
    if "error" in a or "error" in b:
        return False, math.inf, "unreadable"
    if a.get("shape") != b.get("shape"):
        return False, math.inf, f"shape {a.get('shape')} vs {b.get('shape')}"
    if a.get("sha256") == b.get("sha256"):
        return True, 0.0, "bitwise"
    n = math.prod(a.get("shape") or [1])
    if "cells" in a and "cells" in b:
        ca, cb = decode_cells(a["cells"], a["shape"]), decode_cells(b["cells"], b["shape"])
        changed, how = int(np.count_nonzero(ca != cb)), "cells"
    elif "counts" in a and "counts" in b:
        ka, kb = a["counts"], b["counts"]
        diff = sum(abs(ka.get(v, 0) - kb.get(v, 0)) for v in set(ka) | set(kb))
        changed, how = diff // 2, "counts, lower bound"
    else:
        return None
    frac = changed / max(n, 1)
    what = f"label mismatch {frac:.3g} of cells ({changed}/{n}, {how}; budget {budget:g})"
    if budget == 0.0:  # bitwise class: a differing hash is a change even if counts agree
        return False, math.inf, what
    return frac <= budget, frac / budget, what


def scalar_leaf(key: str) -> str:
    """The part of a scalar key after its file path (``rel.csv:col.final`` -> ``col.final``)."""
    for sep in (".csv:", ".json."):
        if sep in key:
            return key.split(sep, 1)[1]
    return key


def scalar_quantity(key: str) -> str:
    """The quantity a scalar key reports, stat stripped (``f.csv:vz_min.min`` -> ``vz_min``)."""
    return STAT_SUFFIX.sub("", scalar_leaf(key))


def is_solver_diagnostic(name: str) -> bool:
    """Residual / iteration / exit-flag / line-search names (see ``DIAG_TOKENS``)."""
    tokens = set(re.split(r"[^a-z0-9]+", name.lower()))
    return bool(tokens & DIAG_TOKENS) or (
        bool(tokens & {"norm", "norms"}) and bool(tokens & SOLVER_TOKENS)
    )


def _array_name(key: str) -> str:
    """The field name of an array key (``d/x.npz::phis`` -> ``phis``, ``d/step/stress``)."""
    return re.split(r"::|/", key)[-1].split(":")[-1]


def scalar_scales(*sides: dict[str, float]) -> dict[str, float]:
    """Magnitude of each scalar quantity: the largest |stat| over its sibling statistics.

    A statistic is held to a tolerance relative to the field it summarises, not to its own
    value, the same rule ``compare_arrays`` applies with the array's ``absmax``. Without it
    a statistic whose value is ~0 (the minimum of a non-negative field, the mean of a
    symmetric one) gets a relative tolerance against zero: ``von_mises_min.min`` = 0.0 on
    one host and 5e-9 Pa on the other fails at 1e3 x tol although the von Mises field is
    O(1e8) Pa. Siblings share the file and the quantity name with its ``_min``/``_max``/
    ``_mean`` affix and its ``.final``/``.min``/``.max``/``[i]`` stat removed, so
    ``von_mises_min.*`` and ``von_mises_max.*`` share one scale. Counts and sums (``.n``,
    ``.len``, ``.sum``) do not set a scale.
    """
    scales: dict[str, float] = {}
    for side in sides:
        for k, v in side.items():
            if k.endswith(COUNT_STATS) or not math.isfinite(v):
                continue
            g = _scale_group(k)
            scales[g] = max(scales.get(g, 0.0), abs(v))
    return scales


def _csv_head(key: str) -> str:
    """The ``dir/file.csv:`` prefix of a CSV scalar key, or '' for any other key."""
    if ".csv:" not in key:
        return ""
    return key[: len(key) - len(scalar_leaf(key))]


def energy_log_scales(*sides: dict[str, float]) -> dict[str, float]:
    """Energy scale of each energy-ledger CSV: the largest |stat| of its energy terms.

    Only a CSV that has a ``balance`` column counts as a ledger. Both sides are scanned, so
    the floor is the same for the two hosts. ``balance_rel`` is not an energy term.
    """
    heads = {_csv_head(k) for side in sides for k in side if scalar_quantity(k) == "balance"} - {""}
    scales: dict[str, float] = {}
    for side in sides:
        for k, v in side.items():
            head = _csv_head(k)
            is_term = head in heads and ENERGY_TERM.match(scalar_quantity(k))
            if is_term and not k.endswith(COUNT_STATS) and math.isfinite(v):
                scales[head] = max(scales.get(head, 0.0), abs(v))
    return scales


def energy_log_floor(key: str, scales: dict[str, float]) -> float:
    """Absolute difference below which an energy-ledger scalar counts as equal (else 0)."""
    head = _csv_head(key)
    if head not in scales:
        return 0.0
    quantity = scalar_quantity(key)
    if quantity == "balance_rel":
        return ENERGY_LOG_EPS
    return ENERGY_LOG_EPS * scales[head] if ENERGY_TERM.match(quantity) else 0.0


def is_diagnostic_scalar(key: str) -> bool:
    """A solver-diagnostic scalar: by its quantity name, or by the file it comes from.

    A per-iteration log (a file whose name is a diagnostic, e.g.
    ``solver_iteration_diagnostics.csv``) has one row per Newton / stagger iteration, so its
    row count is an iteration count and its ``.min``/``.max`` run over unconverged iterates.
    Only the ``.final`` row of a state column there (``peeq_max``, ``vm_max``) is the state.
    """
    leaf = scalar_leaf(key)
    if is_solver_diagnostic(STAT_SUFFIX.sub("", leaf)):
        return True
    source = Path(key[: len(key) - len(leaf)].rstrip(".:")).stem
    return is_solver_diagnostic(source) and not leaf.endswith(".final")


def _scale_group(key: str) -> str:
    leaf = scalar_leaf(key)
    head = key[: len(key) - len(leaf)]
    return head + STAT_AFFIX.sub("", STAT_SUFFIX.sub("", leaf))


def _last_name(quantity: str) -> str:
    """The last name component of a quantity (``steps[3].time`` -> ``time``)."""
    names = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", quantity)
    return names[-1] if names else quantity


def is_run_length_scalar(key: str) -> bool:
    """A row / step / frame count or a time-axis value (see ``TIME_AXIS``)."""
    return scalar_leaf(key).endswith(RUN_LENGTH_STATS) or (
        _last_name(scalar_quantity(key)).lower() in TIME_AXIS
    )


def is_field_statistic(key: str) -> bool:
    """A scalar that summarises a field (``vz_max``, ``von_mises_min``, ``max_damage``).

    Judged at the class's ``field_rtol``, the tolerance the same statistic gets when it is
    read from the dumped array: the CSV ``von_mises_max`` of a step is the ``max`` that
    ``compare_arrays`` holds to ``field_rtol`` on that step's stress dump.
    """
    return bool(STAT_AFFIX.search(_last_name(scalar_quantity(key))))


def _frame_table(entry: dict) -> dict[str, dict[int, float]]:
    frames = entry.get("frames") or {}
    return {r: {int(s): float(t) for s, t in pairs} for r, pairs in frames.items()}


def _dump_interval(times: list[float]) -> float:
    """The dump interval of a frame series: its median and last spacing, the larger."""
    t = np.sort(np.asarray(times, dtype=float))
    d = np.diff(t)
    d = d[d > 0]
    return float(max(np.median(d), d[-1])) if d.size else 0.0


def align_frames(
    steps_a: list[int], steps_b: list[int], ta: dict[int, float], tb: dict[int, float]
) -> tuple[list[tuple[int, int]], list[str]]:
    """Pair the digested frames of one series by simulated time, not by step index.

    With both hosts' frame times known, each frame pairs with the other host's nearest
    frame within half a dump interval (one to one, closest first), over the time window
    both runs cover. Without them (a series whose time is not recorded) frames pair by
    equal step index, as fixed-dt runs dump them. Returns the pairs and a note per
    frame left unpaired (a subsampling artefact, reported, not judged).
    """
    notes: list[str] = []
    if not (all(s in ta for s in steps_a) and all(s in tb for s in steps_b)):
        common = sorted(set(steps_a) & set(steps_b))
        for side, mine, other in (("a", steps_a, steps_b), ("b", steps_b, steps_a)):
            notes += [
                f"{side} step {s}: no frame at that step on the other host"
                for s in mine
                if s not in other
            ]
        return [(s, s) for s in common], notes
    half = 0.5 * max(_dump_interval(list(ta.values())), _dump_interval(list(tb.values())))
    lo = max(min(ta.values()), min(tb.values()))
    hi = min(max(ta.values()), max(tb.values()))
    cand = sorted((abs(ta[x] - tb[y]), x, y) for x in steps_a for y in steps_b)
    used_a: set[int] = set()
    used_b: set[int] = set()
    pairs = []
    for d, x, y in cand:
        if x in used_a or y in used_b:
            continue
        if d <= half + 1e-9 * max(abs(ta[x]), abs(tb[y])):
            pairs.append((x, y))
            used_a.add(x)
            used_b.add(y)
    for side, mine, used, t in (("a", steps_a, used_a, ta), ("b", steps_b, used_b, tb)):
        for s in mine:
            if s in used:
                continue
            where = "outside the common window" if not lo - half <= t[s] <= hi + half else ""
            notes.append(
                f"{side} step {s} (t={t[s]:.6g}): no frame within half a dump interval {where}".rstrip()
            )
    return sorted(pairs), notes


def run_length_problems(a: dict, b: dict) -> tuple[list[str], list[str]]:
    """Judge the run length by the final time reached; report the frame and row counts.

    A host that took more, smaller steps over the same horizon is a different dt; a host
    whose last frame (or last row of a per-step log with a ``time`` column) falls short of
    the other's by more than one dump interval (one mean step for a per-step log) stopped
    early, which fails: a run that stops short is a real failure even when it exits 0.
    """
    problems: list[str] = []
    notes: list[str] = []
    ends: list[tuple[str, list[float], list[float], float, float]] = []
    fa, fb = _frame_table(a), _frame_table(b)
    for root in sorted(set(fa) & set(fb)):
        ta, tb = sorted(fa[root].values()), sorted(fb[root].values())
        ends.append((root, ta, tb, _dump_interval(ta), _dump_interval(tb)))
    sa, sb = a.get("scalars", {}), b.get("scalars", {})
    for k in sorted(set(sa) & set(sb)):
        if not k.endswith(":time.max"):
            continue
        base = k[: -len(".max")]
        spans = []
        for side in (sa, sb):
            n, t0 = side.get(base + ".n", 1.0), side.get(base + ".min", 0.0)
            spans.append((side[k] - t0) / (n - 1) if n > 1 else 0.0)
        ends.append((k.split(":", 1)[0], [sa[k]], [sb[k]], *spans))
    for what, ta, tb, da, db in ends:
        ea, eb = ta[-1], tb[-1]
        slack = max(da, db) + 1e-9 * max(abs(ea), abs(eb))
        if abs(ea - eb) > slack:
            early = "b" if eb < ea else "a"
            problems.append(
                f"run length {what}: a reaches t={ea:.6g}, b t={eb:.6g} "
                f"(> one dump interval {max(da, db):.3g}): {early} ends early"
            )
        elif len(ta) != len(tb):
            notes.append(f"frames {what}: a {len(ta)}, b {len(tb)} to t={ea:.6g} / {eb:.6g}")
    return problems, notes


def _split_series(arrays: dict) -> tuple[set[str], dict[tuple[str, str], dict[int, str]]]:
    singles: set[str] = set()
    series: dict[tuple[str, str], dict[int, str]] = {}
    for k in arrays:
        fr = frame_root(k)
        if fr is None:
            singles.add(k)
        else:
            series.setdefault((fr[0], fr[2]), {})[fr[1]] = k
    return singles, series


def pair_arrays(a: dict, b: dict) -> tuple[list[tuple[str, str]], list[str], list[str]]:
    """(pairs of array keys to compare, keys on one side only, frame-alignment notes)."""
    aa, ba = a.get("arrays", {}), b.get("arrays", {})
    s_a, ser_a = _split_series(aa)
    s_b, ser_b = _split_series(ba)
    pairs = [(k, k) for k in sorted(s_a & s_b)]
    only = sorted(s_a ^ s_b)
    notes: list[str] = []
    fa, fb = _frame_table(a), _frame_table(b)
    for sid in sorted(set(ser_a) | set(ser_b)):
        if sid not in ser_a or sid not in ser_b:
            only += sorted((ser_a.get(sid) or ser_b.get(sid) or {}).values())
            continue
        ma, mb = ser_a[sid], ser_b[sid]
        got, why = align_frames(sorted(ma), sorted(mb), fa.get(sid[0], {}), fb.get(sid[0], {}))
        pairs += [(ma[x], mb[y]) for x, y in got]
        notes += [f"frame {sid[0]}{sid[1]}: {w}" for w in why]
    return pairs, sorted(only), notes


def tol_class(run_id: str | None, entry: dict) -> str:
    """The run's tolerance class: this tool's LANES entry, else the class the digest stored.

    Like the checks (``recheck``), a corrected class applies to digests written before it.
    """
    current = {r.run_id: r.tol for _, r in all_runs()}
    return current.get(run_id or "", entry.get("tol", "implicit"))


def checks_only_reason(run_id: str | None) -> str:
    """Why the run's hosts are not compared (each judged by its checks), or ``""``."""
    return next((r.checks_only for _, r in all_runs() if r.run_id == run_id), "")


def compare_runs(a: dict, b: dict, run_id: str | None = None) -> dict[str, Any]:
    name = tol_class(run_id, a)
    tol = TOLERANCES[name]
    res: dict[str, Any] = {"tol": name, "problems": []}
    for side, e in (("a", a), ("b", b)):
        if e.get("status") != "ok":
            res["problems"].append(f"{side}: status {e.get('status')} rc={e.get('returncode')}")
            if e.get("reason"):
                res["problems"].append(f"{side}: {e['reason']}")
        failed = [c["name"] for c in e.get("checks", []) if not c["passed"]]
        if failed:
            res["problems"].append(f"{side}: checks failed {failed}")
            for c in e.get("checks", []):
                if not c["passed"] and c["name"] == "solver_converged":
                    res["problems"].append(f"{side}: {c['detail']}")
    own_problems = len(res["problems"])
    aa, ba = a.get("arrays", {}), b.get("arrays", {})
    pairs, only, frame_notes = pair_arrays(a, b)
    if only:
        res["problems"].append(
            f"arrays on one side only: {only[:6]}{'...' if len(only) > 6 else ''}"
        )
    length_problems, length_notes = run_length_problems(a, b)
    res["problems"] += length_problems
    worst, worst_key, n_bitwise = 0.0, "", 0
    # solver diagnostics and run-length bookkeeping beyond tolerance: reported, not judged
    diagnostics: list[str] = length_notes + frame_notes
    for ka, kb in pairs:
        name = ka if ka == kb else f"{ka} ~ {kb}"
        got = None
        if is_label_array(aa[ka]) and is_label_array(ba[kb]):
            got = compare_labels(aa[ka], ba[kb], tol["label_frac"])
        ok, r, what = got or compare_arrays(aa[ka], ba[kb], tol["field_rtol"])
        n_bitwise += what == "bitwise"
        field = _array_name(ka)
        if is_solver_diagnostic(field) or field.lower() in TIME_AXIS:
            if not ok:
                diagnostics.append(f"array {name}: {what} ({r:.3g} x tol)")
            continue
        if r > worst:
            worst, worst_key = r, f"{name}:{what}"
        if not ok:
            res["problems"].append(f"array {name}: {what} ({r:.3g} x tol)")
    sa, sb = a.get("scalars", {}), b.get("scalars", {})
    scales = scalar_scales(sa, sb)
    energy_scales = energy_log_scales(sa, sb)
    for k in sorted(set(sa) & set(sb)):
        quantity = scalar_quantity(k)
        if SCALAR_SKIP.search(quantity):
            continue
        # a sum over a list is a run-length quantity when the lists differ in length
        uneven = k.endswith(".sum") and sa.get(k[:-4] + ".len") != sb.get(k[:-4] + ".len")
        diag = is_diagnostic_scalar(k) or is_run_length_scalar(k) or uneven
        sink = diagnostics if diag else res["problems"]
        x, y = sa[k], sb[k]
        if not (math.isfinite(x) and math.isfinite(y)):
            if not (x == y or (math.isnan(x) and math.isnan(y))):
                sink.append(f"scalar {k}: {x} vs {y}")
            continue
        # A state statistic is held to its quantity's scale; a diagnostic is reported
        # against its own value (a residual is meaningful only relative to itself).
        own = sink is diagnostics or k.endswith(COUNT_STATS)
        scale = max(abs(x), abs(y), 0.0 if own else scales.get(_scale_group(k), 0.0))
        rtol = tol["field_rtol"] if is_field_statistic(k) else tol["scalar_rtol"]
        r = abs(x - y) / max(scale, 1e-300) / rtol
        floor = max(1e-14 * max(1.0, abs(x), abs(y)), energy_log_floor(k, energy_scales))
        if abs(x - y) <= floor:
            r = 0.0
        if sink is diagnostics:
            if r > 1.0:
                diagnostics.append(f"scalar {k}: {x} vs {y} ({r:.3g} x tol)")
            continue
        if r > worst:
            worst, worst_key = r, f"{k}"
        if r > 1.0:
            res["problems"].append(f"scalar {k}: {x} vs {y} ({r:.3g} x tol)")
    res["diagnostics"] = diagnostics
    reason = checks_only_reason(run_id)
    if reason:
        # Judged by each host's status and checks; the differences are reported only.
        res["checks_only"] = reason
        res["diagnostics"] = res["problems"][own_problems:] + diagnostics
        res["problems"] = res["problems"][:own_problems]
    res.update(
        verdict="PASS" if not res["problems"] else "FAIL",
        worst=round(worst, 4),
        worst_key=worst_key,
        n_arrays=len(pairs),
        n_bitwise=n_bitwise,
    )
    return res


def recheck(run_id: str, entry: dict, log_text: str | None = None) -> list[dict[str, Any]]:
    """Re-evaluate the output checks of a stored run with this tool's ``demo_checks``.

    The checks read only the digest (and the demo configs), so a corrected check applies
    to digests written before the correction. The log check is re-run on ``log_text``
    when the run's log is at hand (the digest keeps its path), else kept as stored.
    Checks only the run could make (the Taichi arch from its log) are kept as stored; a
    run without arrays keeps its stored checks.
    """
    stored = entry.get("checks", [])
    log = [log_convergence_check(log_text)] if log_text is not None else []
    if not log:
        log = [c for c in stored if c["name"] == "solver_converged"]
    if "arrays" not in entry:
        return [c for c in stored if c["name"] != "solver_converged"] + log
    try:
        fresh = demo_checks(run_id, entry)
    except Exception as exc:  # a check that cannot re-run here keeps the run's own verdict
        return [*stored, _check("recheck", True, f"stored checks kept: {exc!r}")]
    return fresh + [c for c in stored if c["name"] == "taichi_arch"] + log


def backfill_frames(entry: dict, artifacts: Path) -> None:
    """Frame times for a digest written before ``frames`` existed, from its artifacts.

    ``run`` copies every small output (``meta.json``, ``manifest.json``) to
    ``<out>/artifacts/<run slug>/``, so the times of the frames an old digest lists can be
    read back there; without the artifacts the run's series align by step index.
    """
    if "frames" in entry or "arrays" not in entry or not artifacts.is_dir():
        return
    files = {p for p in artifacts.rglob("*") if p.is_file() and p.suffix == ".json"}
    # the digested npz / vti frames are not among the artifacts; their paths are enough
    files |= {artifacts / k.split("::", 1)[0] for k in entry["arrays"] if "::" in k}
    entry["frames"] = frame_times(artifacts, sorted(files))


def _load_runs(patterns: list[str]) -> tuple[dict[str, dict], list[dict]]:
    runs: dict[str, dict] = {}
    heads = []
    for pat in patterns:
        for path in sorted(glob.glob(pat)) or [pat]:
            d = json.loads(Path(path).read_text())
            if d.get("schema") != SCHEMA:
                raise SystemExit(f"{path}: not a {SCHEMA} digest")
            heads.append(
                {
                    "path": path,
                    "lane": d.get("lane"),
                    "host": d.get("host", {}).get("label"),
                    "tree_fingerprint": d.get("tree_fingerprint"),
                }
            )
            out = Path(path).parent
            for rid, e in d["runs"].items():
                e = dict(e)
                backfill_frames(e, out / "artifacts" / _slug(rid))
                log = out / e["log"] if e.get("log") else None
                text = log.read_text(errors="replace") if log and log.is_file() else None
                e["checks"] = recheck(rid, e, text)
                runs[rid] = e
    return runs, heads


def cmd_compare(ns: argparse.Namespace) -> int:
    a, ha = _load_runs(ns.a)
    b, hb = _load_runs(ns.b)
    fps = {h["tree_fingerprint"] for h in ha + hb}
    report: dict[str, Any] = {"a": ha, "b": hb, "same_tree": len(fps) == 1, "runs": {}}
    for rid in sorted(set(a) | set(b)):
        if rid in a and rid in b:
            report["runs"][rid] = compare_runs(a[rid], b[rid], rid)
        else:
            side, e = ("a", a[rid]) if rid in a else ("b", b[rid])
            failed = [
                f"{c['name']}: {c['detail']}" if c["name"] == "solver_converged" else c["name"]
                for c in e.get("checks", [])
                if not c["passed"]
            ]
            ok = e.get("status") == "ok" and not failed
            status = f"status {e.get('status')}" + (f": {e['reason']}" if e.get("reason") else "")
            report["runs"][rid] = {
                "verdict": f"{side.upper()}_ONLY_{'OK' if ok else 'FAIL'}",
                "problems": [] if ok else [status, *failed],
            }
    n_fail = sum(
        1
        for r in report["runs"].values()
        if r["verdict"] in ("FAIL",) or r["verdict"].endswith("_FAIL")
    )
    report["summary"] = {
        "runs": len(report["runs"]),
        "pass": sum(r["verdict"] == "PASS" for r in report["runs"].values()),
        "fail": n_fail,
        "one_side": sum("_ONLY_" in r["verdict"] for r in report["runs"].values()),
    }
    if not report["same_tree"]:
        print(f"WARNING: digests come from different trees: {sorted(f for f in fps if f)}")
    width = max((len(r) for r in report["runs"]), default=10)
    for rid, r in report["runs"].items():
        extra = f" worst={r.get('worst')}x tol @ {r.get('worst_key')}" if "worst" in r else ""
        print(f"{r['verdict']:<12} {rid:<{width}}{extra}")
        for p in r["problems"][:8]:
            print(f"{'':14}{p}")
        diag = r.get("diagnostics", [])
        for p in diag[:3]:
            print(f"{'':14}diagnostic, not judged: {p}")
        if len(diag) > 3:
            print(f"{'':14}... {len(diag) - 3} more diagnostics")
    print(json.dumps(report["summary"]))
    if ns.out:
        _write_json(Path(ns.out), report)
    return 1 if n_fail or not report["same_tree"] else 0


# --------------------------------------------------------------------------- list / stage
def cmd_summary(ns: argparse.Namespace) -> int:
    print("run_id\thost\tstatus\twall_s\tnative/shipped")
    for path in ns.digests:
        digest = json.loads(Path(path).read_text())
        runs = digest["runs"]
        for run_id, entry in runs.items():
            wall = entry.get("wall_s")
            ratio = "-"
            if run_id.endswith("@native"):
                base = runs.get(run_id.removesuffix("@native"), {})
                if (
                    entry["status"] == base.get("status") == "ok"
                    and wall is not None
                    and (base.get("wall_s") or 0) > 0
                ):
                    ratio = f"{wall / base['wall_s']:.3f}"
            print(
                run_id,
                digest["host"]["label"],
                entry["status"],
                wall if wall is not None else "-",
                ratio,
                sep="\t",
            )
    return 0


def cmd_list(ns: argparse.Namespace) -> int:
    demos = active_demos()
    covered = {r.demo_id for _, r in all_runs()}
    adapters = native_adapters() if ns.native else []
    if ns.native:
        print(f"native twins force: {', '.join(adapters) or 'none (no adapter installed)'}")
    for lane, runs in LANES.items():
        runs = with_native(runs, adapters)
        for host in HOSTS:
            sel = [r for r in runs if host in r.hosts]
            est = sum(r.est_cuda_min if host == "cuda" else r.est_arm64_min for r in sel)
            print(f"{lane:<10} {host:<6} runs={len(sel):<3} est={est / 60:5.1f} h")
        if ns.verbose:
            for r in runs:
                extra = f" requires={','.join(r.requires)}" if r.requires else ""
                extra += " checks-only" if r.checks_only else ""
                print(f"    {r.run_id:<58} {','.join(r.hosts):<11} tol={r.tol}{extra}")
    missing = sorted(set(demos) - covered)
    extra = sorted(covered - set(demos))
    print(
        f"active demos {len(demos)}, covered {len(covered & set(demos))}, "
        f"uncovered {missing}, not active {extra}"
    )
    for demo_id, entry in sorted(HOST_SUPPORT.items()):
        print(f"  {demo_id}: hosts {','.join(entry.hosts)} only: {entry.reason}")
    problems = host_support_problems(demos=sorted(covered & set(demos)))
    for problem in problems:
        print(f"  host support: {problem}")
    return 1 if missing or extra or problems else 0


# run.py builds these meshes itself (gitignored; 492cda249), byte-identical on any host.
MESH_BUILT_BY_RUN_PY = {
    "fem/19_tube_with_crack",
    "fem/20_spall_plate_impact_explicit",
    "fem/25_zhang2023_plate_impact_spall",
    "fem/26_zhang2023_expanding_shell",
    "fem/27_composite_boxel_perfect_bond",
    "fem/28_composite_boxel_chen_interface",
    "fem/29_ilss_short_beam",  # gen_mesh.py, no gmsh
    "fem/30_curved_beam_four_point",
}


def _gen_all_meshes():
    """tools/gen_all_meshes.py, loaded by path (tools/ is not a package)."""
    module = sys.modules.get("gen_all_meshes")
    if module is None:
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "gen_all_meshes", TOOLS_DIR / "gen_all_meshes.py"
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules["gen_all_meshes"] = module
        spec.loader.exec_module(module)
    return module


def manifest_mesh_files(flagged_only: bool = False) -> set[Path]:
    """The demo meshes examples/meshes.json can build, present on disk or not; only the
    entries flagged ``generate: true`` (the default set) with ``flagged_only``."""
    gen = _gen_all_meshes()
    return {
        Path(os.path.normpath(e.target(REPO_ROOT)))
        for e in gen.load_manifest()
        if e.generate or not flagged_only
    }


def mesh_files() -> list[Path]:
    """The mesh files the lanes' tifem configs reference: committed, or listed in
    examples/meshes.json (generated; ``stage-meshes`` builds the missing ones)."""
    import yaml

    listed = {p.resolve() for p in manifest_mesh_files()}
    out: set[Path] = set()
    demos = active_demos()
    for _, run in all_runs():
        if not run.demo_id.startswith("fem/") or run.demo_id not in demos:
            continue
        if run.demo_id in MESH_BUILT_BY_RUN_PY:
            continue
        demo_dir = demos[run.demo_id].run_py.parent
        names = [run.config] if run.config else [a for a in run.args if a.endswith(".yaml")]
        names = names or ["config.yaml", "config_adiabatic.yaml"]
        for name in names:
            path = demo_dir / name
            if not path.is_file():
                continue
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
            mesh = (raw or {}).get("mesh", {}) if isinstance(raw, dict) else {}
            rel = mesh.get("file") if isinstance(mesh, dict) else None
            if not rel or "meshes" not in Path(rel).parts:
                continue
            path = demo_dir / rel
            if path.is_file() or path.resolve() in listed:
                out.add(Path(os.path.normpath(path)))
    return sorted(out)


def all_demo_mesh_files() -> list[Path]:
    """Every file under examples/fem/demos/*/meshes, plus the default-set manifest meshes
    there that are not built yet: the pytest suites read meshes of demos that no lane runs
    (fem/05's coarse block_eighth.inp, for one).

    Paths are not resolved: a demo whose ``meshes`` is a symlink to another demo's (16 -> 13,
    17 -> 14, 18 -> 15) lists its files under its own name too, so the archive can recreate
    the link.
    """
    root = EXAMPLES_ROOT / "fem" / "demos"
    out = {
        Path(os.path.normpath(p))
        for p in root.glob("*/meshes/**/*")
        if p.is_file() and not p.name.startswith((".", "_vv_"))
    }
    listed = {
        p
        for p in manifest_mesh_files(flagged_only=True)
        if p.parent.name == "meshes" and p.parent.parent.parent == root
    }
    out |= listed
    # iterdir, not glob: before Python 3.13 glob drops a link whose target is not built yet
    for link in (demo / "meshes" for demo in root.iterdir()):
        if not link.is_symlink():
            continue
        target = Path(os.path.normpath(link.parent / os.readlink(link)))
        out |= {link / p.name for p in listed if p.parent == target}
    return sorted(out)


def _links_along(path: Path, repo_root: Path, links: dict[str, str]) -> None:
    """Record every symlink on ``path`` (and on each link's own target) below ``repo_root``.

    ``links`` maps the repo-relative link path to its link text. Links found on a link's
    target are followed too, so a chain of links unpacks whole.
    """
    try:
        rel = Path(os.path.normpath(path)).relative_to(repo_root)
    except ValueError:
        return
    current = repo_root
    for part in rel.parts:
        current = current / part
        if current.is_symlink():
            key = current.relative_to(repo_root).as_posix()
            if key in links:
                continue
            links[key] = os.readlink(current)
            target = Path(os.path.normpath(current.parent / links[key]))
            _links_along(target, repo_root, links)


def write_mesh_archive(
    files: list[Path], archive: Path, repo_root: Path = REPO_ROOT
) -> tuple[list[str], int, int]:
    """Pack ``files`` into ``archive`` and return (sha256 manifest lines, files, links).

    Each mesh is stored once, at its resolved location. A symlink on the way to a mesh is
    stored as a symlink member with its own link text, provided it resolves inside
    ``repo_root``; ``tar -x`` recreates it, so the mesh is readable under both names. A link
    that leaves the repository cannot be recreated on the cluster, so the file is stored
    under the linked name instead. The manifest lists every requested path, the linked
    names included, so ``stage_meshes.sh`` checks the links as well as the files.
    """
    root = Path(os.path.normpath(repo_root))
    real_root = root.resolve()
    real: dict[str, Path] = {}
    links: dict[str, str] = {}
    manifest: dict[str, str] = {}
    for p in files:
        logical = Path(os.path.normpath(p))
        rel = logical.relative_to(root).as_posix()
        target = logical.resolve()
        manifest[rel] = _sha(target.read_bytes())
        try:
            real_rel = target.relative_to(real_root).as_posix()
        except ValueError:
            real[rel] = target
            continue
        real.setdefault(real_rel, target)
        manifest.setdefault(real_rel, manifest[rel])
        if real_rel != rel:
            _links_along(logical, root, links)
    with tarfile.open(archive, "w:gz") as tar:
        for rel, target in sorted(real.items()):
            tar.add(target, arcname=rel)
        for rel, text in sorted(links.items()):
            info = tarfile.TarInfo(rel)
            info.type = tarfile.SYMTYPE
            info.linkname = text
            info.mode = 0o777
            tar.addfile(info)
    lines = [f"{digest}  {rel}" for rel, digest in sorted(manifest.items())]
    return lines, len(real), len(links)


def cmd_stage_meshes(ns: argparse.Namespace) -> int:
    archive = Path(ns.out) if ns.out else MESH_ARCHIVE
    archive.parent.mkdir(parents=True, exist_ok=True)
    ignore = archive.parent / ".gitignore"
    if not ignore.exists():
        ignore.write_text("# staged upload payloads (tools/demo_vv.py stage-meshes)\n*\n")
    files = mesh_files()
    if ns.all_demo_meshes:
        files = sorted(set(files) | set(all_demo_mesh_files()))
    missing = [f for f in files if not f.exists()]
    if missing:
        gen = _gen_all_meshes()
        names = [e.name for e in gen.entries_for_paths(gen.load_manifest(), missing)]
        print(f"building {len(names)} missing demo mesh(es): {' '.join(names)}")
        try:
            gen.ensure(names, log=print)
        except gen.GmshMissing as exc:
            print(f"stage-meshes: {exc}", file=sys.stderr)
            return 2
    manifest, n_files, n_links = write_mesh_archive(files, archive)
    (archive.parent / "fem_meshes.sha256").write_text("\n".join(manifest) + "\n")
    raw = sum(p.stat().st_size for p in {f.resolve() for f in files})
    print(
        f"{archive}: {n_files} meshes and {n_links} symlinks ({len(manifest)} checked paths), "
        f"{raw / 1e6:.1f} MB raw, {archive.stat().st_size / 1e6:.1f} MB packed"
    )
    for line in manifest:
        print("  " + line.split("  ", 1)[1])
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run one lane (or all) and digest the outputs")
    r.add_argument("--lane", required=True)
    r.add_argument("--host", required=True, choices=HOSTS)
    r.add_argument("--out", required=True)
    r.add_argument("--only", action="append", default=[], metavar="SUBSTR")
    r.add_argument(
        "--prune-over-gb",
        type=float,
        default=0.0,
        help="delete a run's bulk outputs (> 2 MB files) after digesting when "
        "they total more than this many GB (0 = keep everything)",
    )
    r.add_argument("--dry", action="store_true", help="list the runs, run nothing")
    r.add_argument(
        "--native",
        action="store_true",
        help="follow every run by its @native twin, every NW_Engine path adapter forced native",
    )
    summary = sub.add_parser("summary", help="wall times and native/shipped ratios per digest")
    summary.add_argument("digests", nargs="+")
    c = sub.add_parser("compare", help="compare two digest sets")
    c.add_argument("--a", nargs="+", required=True, help="digest.json files / globs (CUDA)")
    c.add_argument("--b", nargs="+", required=True, help="digest.json files / globs (arm64)")
    c.add_argument("--out")
    ls = sub.add_parser("list", help="lanes, hosts, estimates, demo coverage")
    ls.add_argument("--native", action="store_true", help="count the @native twins as well")
    ls.add_argument("-v", "--verbose", action="store_true")
    s = sub.add_parser("stage-meshes", help="pack the FEM meshes for the cluster upload")
    s.add_argument("--out")
    s.add_argument(
        "--all-demo-meshes",
        action="store_true",
        help="pack every file under examples/fem/demos/*/meshes, not only the lanes' meshes "
        "(the cluster suite arms need them)",
    )
    ns = p.parse_args(argv)
    return {
        "run": cmd_run,
        "compare": cmd_compare,
        "summary": cmd_summary,
        "list": cmd_list,
        "stage-meshes": cmd_stage_meshes,
    }[ns.cmd](ns)


if __name__ == "__main__":
    raise SystemExit(main())
