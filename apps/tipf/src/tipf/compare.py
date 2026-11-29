"""``python -m tipf.compare``: run several ``solver.kind`` strategies on one SimConfig.

Reports steps, dt/CFL, wall time, linear/nonlinear iterations per step, energy
monotonicity and ``‖Δφ‖∞`` against a reference strategy as a console table, a CSV with
columns :data:`CSV_COLUMNS`, and an optional plot. CPU only; ``imex_fd`` needs a scalar
model exposing ``imex_split()`` and raises ``NotImplementedError`` otherwise.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from tipf.Sim_managers.config.schema import SimConfig

CSV_COLUMNS: tuple[str, ...] = (
    "strategy",
    "steps",
    "dt",
    "dt_over_cfl",
    "wall_s",
    "lin_iters_per_step",
    "nonlin_iters_per_step",
    "dphi_inf_vs_ref",
    "energy_monotone",
)


@dataclass(frozen=True)
class StrategyRun:
    """Raw per-strategy trajectory collected by :func:`run_strategy`.

    ``cfl`` is ``dx² / (2·ndim·D)`` with ``D = L·κ`` (``None`` without a stiff diffusivity);
    ``lin_iters`` / ``nonlin_iters`` are ``None`` when the strategy has no such solve;
    ``energy_trace`` has ``n_steps + 1`` entries (initial state first).
    """

    kind: str
    n_steps: int
    dt: float
    cfl: float | None
    wall_s: float
    lin_iters: list[int] | None
    nonlin_iters: list[int] | None
    energy_trace: list[float] = field(default_factory=list)
    phi_final: np.ndarray | None = None


@dataclass(frozen=True)
class ReportRow:
    """One row of the comparison table; maps 1:1 to a CSV row."""

    strategy: str
    steps: int
    dt: float
    dt_over_cfl: float | None
    wall_s: float
    lin_iters_per_step: float | None
    nonlin_iters_per_step: float | None
    dphi_inf_vs_ref: float
    energy_monotone: bool

    def as_csv_dict(self) -> dict[str, Any]:
        """Render this row as ``{column: str}`` in :data:`CSV_COLUMNS` order."""

        def _num(x: float | None, fmt: str) -> str:
            return "" if x is None else format(x, fmt)

        return {
            "strategy": self.strategy,
            "steps": str(self.steps),
            "dt": format(self.dt, ".6e"),
            "dt_over_cfl": _num(self.dt_over_cfl, ".4f"),
            "wall_s": format(self.wall_s, ".4f"),
            "lin_iters_per_step": _num(self.lin_iters_per_step, ".2f"),
            "nonlin_iters_per_step": _num(self.nonlin_iters_per_step, ".2f"),
            "dphi_inf_vs_ref": format(self.dphi_inf_vs_ref, ".3e"),
            "energy_monotone": "true" if self.energy_monotone else "false",
        }


def energy_is_monotone(
    trace: list[float], *, rel_tol: float = 1e-6, abs_tol: float = 1e-12
) -> bool:
    """Return ``True`` when ``trace`` is non-increasing within tolerance.

    A NaN/Inf entry is never monotone; fewer than two entries is trivially monotone.
    """
    if any(not np.isfinite(e) for e in trace):
        return False
    return all(b <= a * (1.0 + rel_tol) + abs_tol for a, b in pairwise(trace))


def _mean_or_none(values: list[int] | None) -> float | None:
    """Mean of a per-step count list, or ``None`` when absent or empty."""
    if not values:
        return None
    return float(np.mean(values))


def assemble_rows(runs: list[StrategyRun], reference: str) -> list[ReportRow]:
    """Assemble report rows; ``‖Δφ‖∞`` is taken against ``reference``'s final φ.

    Raises:
        ValueError: ``reference`` is not among the runs, or a φ shape differs from it.
    """
    kinds = [r.kind for r in runs]
    if reference not in kinds:
        raise ValueError(
            f"reference strategy {reference!r} is not among the compared strategies "
            f"{kinds}. Pass --reference as one of the --strategies."
        )
    ref_run = next(r for r in runs if r.kind == reference)
    ref_phi = ref_run.phi_final

    rows: list[ReportRow] = []
    for r in runs:
        if r.phi_final is None or ref_phi is None:
            dphi = float("nan")
        elif r.kind == reference:
            dphi = 0.0
        elif r.phi_final.shape != ref_phi.shape:
            raise ValueError(
                f"strategy {r.kind!r} produced φ of shape {r.phi_final.shape}, but the "
                f"reference {reference!r} φ has shape {ref_phi.shape}; a field delta "
                "requires matched grids (same config, same matched end step)."
            )
        else:
            dphi = float(np.max(np.abs(r.phi_final - ref_phi)))

        dt_over_cfl = None if r.cfl in (None, 0.0) else r.dt / r.cfl
        rows.append(
            ReportRow(
                strategy=r.kind,
                steps=r.n_steps,
                dt=r.dt,
                dt_over_cfl=dt_over_cfl,
                wall_s=r.wall_s,
                lin_iters_per_step=_mean_or_none(r.lin_iters),
                nonlin_iters_per_step=_mean_or_none(r.nonlin_iters),
                dphi_inf_vs_ref=dphi,
                energy_monotone=energy_is_monotone(r.energy_trace),
            )
        )
    return rows


def format_table(rows: list[ReportRow], *, reference: str) -> str:
    """Render the fixed-width console table, one row per strategy."""
    header = (
        f"{'strategy':<13} {'steps':>6} {'dt':>12} {'dt/CFL':>8} {'wall[s]':>9} "
        f"{'lin-it/step':>12} {'nl-it/step':>11} {'||dphi||inf':>12} {'E-monotone':>11}"
    )
    lines = [header, "-" * len(header)]
    for r in rows:
        d = r.as_csv_dict()
        dphi = "ref" if r.strategy == reference else d["dphi_inf_vs_ref"]
        lines.append(
            f"{r.strategy:<13} {r.steps:>6} {d['dt']:>12} {d['dt_over_cfl'] or '-':>8} "
            f"{d['wall_s']:>9} {d['lin_iters_per_step'] or '-':>12} "
            f"{d['nonlin_iters_per_step'] or '-':>11} {dphi:>12} "
            f"{d['energy_monotone']:>11}"
        )
    return "\n".join(lines)


def write_csv(rows: list[ReportRow], path: str | Path) -> None:
    """Write ``rows`` to ``path`` with the :data:`CSV_COLUMNS` header."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(CSV_COLUMNS))
        writer.writeheader()
        for r in rows:
            writer.writerow(r.as_csv_dict())


def _config_for_strategy(base: SimConfig, kind: str, out_dir: Path, dt: float | None) -> SimConfig:
    """Re-validated copy of ``base`` selecting ``kind`` and ``dt``, output under ``out_dir``."""
    from tipf.Sim_managers.config.schema import SimConfig as _SimConfig

    data = base.model_dump()
    solver = {"kind": kind}
    if kind == "imex_fd":
        solver["imex"] = {"linear": "minres", "tol": 1.0e-8}
    elif kind == "implicit_fd":
        solver["implicit"] = {"newton_max_iter": 20, "krylov": "gmres", "newton_tol": 1.0e-8}
    data["solver"] = solver
    if dt is not None:
        data["time"] = {**data["time"], "dt": float(dt)}
    data["output"] = {**data["output"], "directory": str(out_dir), "format": "npz"}
    return _SimConfig.model_validate(data)


def _phi_snapshot(manager: Any) -> np.ndarray:
    """Return φ from ``model.phis`` as ``float64`` (component 0 of a vector φ).

    ``imex_fd`` syncs its solve state back into ``model.phis`` every step, so all strategies
    are read from the same field.
    """
    model = manager._legacy_model
    grid_rank = len(tuple(model.phis.shape))
    phis = np.asarray(model.phis.to_numpy(), dtype=np.float64)
    return phis[..., 0] if phis.ndim == grid_rank + 1 else phis


def _phis_axis_wraps(model: Any, ndim: int) -> list[bool]:
    """Per axis, whether the ``phis`` policy adds a periodic wrap edge.

    Face order of the compiled plan is ``(x_min, x_max, y_min, y_max[, z_min, z_max])``; an
    axis wraps only when both faces are periodic. Falls back to the uniform ``model.bc``.
    """
    plan = getattr(model, "compiled_boundary_plan", None)
    if plan is None:
        plan = getattr(getattr(model, "boundary", None), "plan", None)
    if plan is not None:
        codes = plan.face_codes("phis")
        return [
            codes[2 * axis] == "periodic" and codes[2 * axis + 1] == "periodic"
            for axis in range(ndim)
        ]
    bc = str(getattr(model, "bc", "")).strip().lower()
    if bc not in ("periodic", "neumann", "dirichlet"):
        raise ValueError(
            "comparison free energy requires a resolved boundary plan or a "
            "uniform model BC 'periodic'/'neumann'/'dirichlet'; got "
            f"{getattr(model, 'bc', None)!r}."
        )
    return [bc == "periodic"] * ndim


def _free_energy(model: Any, phi: np.ndarray) -> float:
    """Free energy ``Σ[W·g(φ) + (κ/2)|∇φ|² + Δf·p(φ)]·dV`` of a φ snapshot.

    Uses forward-difference edges with a wrap edge only on periodic axes, so every strategy
    gets the same expression; falls back to summing ``model.energy_density``.
    """
    dx = float(getattr(model, "dx", 1.0))
    if hasattr(model, "W") and hasattr(model, "kappa"):
        W = float(model.W)
        kappa = float(model.kappa)
        df = float(getattr(model, "delta_f", 0.0))
        grad_sq = np.zeros_like(phi)
        for axis, wraps in enumerate(_phis_axis_wraps(model, phi.ndim)):
            diff = (np.roll(phi, -1, axis) - phi) / dx
            if not wraps:
                # Neumann/Dirichlet axis: drop the roll's wrap slot (no exterior edge).
                exterior = [slice(None)] * phi.ndim
                exterior[axis] = -1
                diff[tuple(exterior)] = 0.0
            grad_sq += diff**2
        g = phi**2 * (1.0 - phi) ** 2
        p = phi**2 * (3.0 - 2.0 * phi)
        density = W * g + 0.5 * kappa * grad_sq + df * p
        return float(np.sum(density) * dx**phi.ndim)
    ed = getattr(model, "energy_density", None)
    if ed is not None:
        ed_arr = ed.to_numpy()
        return float(np.sum(ed_arr) * dx**ed_arr.ndim)
    return float("nan")


def _cfl_reference(model: Any) -> float | None:
    """Explicit diffusion CFL ``dx² / (2·ndim·D)`` with ``D = L·κ``, if derivable."""
    if not (hasattr(model, "L") and hasattr(model, "kappa")):
        return None
    dx = float(getattr(model, "dx", 1.0))
    ndim = int(getattr(model, "dims", 2))
    D = float(model.L) * float(model.kappa)
    if D <= 0.0:
        return None
    return dx**2 / (2.0 * ndim * D)


def run_strategy(
    base: SimConfig, kind: str, out_dir: Path, *, dt: float | None = None
) -> StrategyRun:
    """Build the manager for ``kind``, drive its step loop and collect diagnostics."""
    from tipf.Sim_managers.unified_manager import UnifiedSimManager

    cfg = _config_for_strategy(base, kind, out_dir, dt)
    manager = UnifiedSimManager(cfg)
    model = manager._legacy_model
    strat = manager._strategy
    n_steps = int(cfg.time.n_steps)
    dt_used = float(model.dt[None])
    cfl = _cfl_reference(model)

    lin_iters: list[int] = []
    nonlin_iters: list[int] = []
    energy_trace: list[float] = [_free_energy(model, _phi_snapshot(manager))]

    t0 = time.perf_counter()
    for i in range(n_steps):
        result = strat.step(i)
        if result.linear_iters is not None:
            lin_iters.append(int(result.linear_iters))
        last = getattr(strat, "last_result", None)
        if isinstance(last, dict) and "iters" in last:
            nonlin_iters.append(int(last["iters"]))
        energy_trace.append(_free_energy(model, _phi_snapshot(manager)))
    wall_s = time.perf_counter() - t0

    return StrategyRun(
        kind=kind,
        n_steps=n_steps,
        dt=dt_used,
        cfl=cfl,
        wall_s=wall_s,
        lin_iters=lin_iters or None,
        nonlin_iters=nonlin_iters or None,
        energy_trace=energy_trace,
        phi_final=_phi_snapshot(manager),
    )


def preflight_compatibility(base: SimConfig, strategies: list[str]) -> None:
    """Raise ``NotImplementedError`` before any run if ``imex_fd`` meets a model without
    ``imex_split()``.
    """
    if "imex_fd" not in strategies:
        return
    from tipf.Models import registry as model_registry

    model_cls = model_registry.resolve(base.physics.model)
    if not callable(getattr(model_cls, "imex_split", None)):
        raise NotImplementedError(
            f"solver.kind='imex_fd' requires model {base.physics.model!r} "
            f"({model_cls.__name__}) to expose a scalar IMEX split "
            "(model.imex_split()); it does not. The IMEX operator advances a "
            "single scalar phase field, so vector-φ models (e.g. multiphase_kks) "
            "remain out of scope because their monolithic KKS IMEX split is not "
            "implemented. Use solver.kind='implicit_fd' or 'explicit_fd', or a "
            "scalar single-order-parameter model such as 'binary_allen_cahn'."
        )


def compare(
    base: SimConfig,
    strategies: list[str],
    *,
    reference: str | None = None,
    dt: float | None = None,
    out_dir: Path | None = None,
) -> tuple[list[ReportRow], list[StrategyRun]]:
    """Run every strategy on a fresh model from ``base`` and assemble the report rows.

    ``reference`` defaults to the first strategy.
    """
    import tempfile

    if not strategies:
        raise ValueError("compare() requires at least one strategy.")
    ref = reference or strategies[0]
    preflight_compatibility(base, strategies)

    if out_dir is None:
        tmp = tempfile.TemporaryDirectory(prefix="tipf_compare_")
        out_path = Path(tmp.name)
    else:
        tmp = None
        out_path = Path(out_dir)

    try:
        runs = [run_strategy(base, kind, out_path, dt=dt) for kind in strategies]
    finally:
        if tmp is not None:
            tmp.cleanup()
    return assemble_rows(runs, ref), runs


def save_plot(runs: list[StrategyRun], path: str | Path) -> list[Path]:
    """Save each final φ via :func:`~tipf.debug.slice_plotter.plot_slice` and the energy
    traces to ``path``; return the written paths.

    Raises:
        ImportError: matplotlib is not installed.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from tipf.debug.slice_plotter import plot_slice

    path = Path(path)
    written: list[Path] = []

    for r in runs:
        if r.phi_final is None:
            continue
        fig = plot_slice(r.phi_final[..., None], axis=2, index=0, cmap="viridis", origin="lower")
        fig.suptitle(f"{r.kind}  φ_final")
        field_path = path.with_name(f"{path.stem}_{r.kind}_field{path.suffix}")
        fig.savefig(str(field_path), dpi=110)
        plt.close(fig)
        written.append(field_path)

    fig, ax = plt.subplots(figsize=(6, 4))
    for r in runs:
        ax.plot(r.energy_trace, marker=".", label=r.kind)
    ax.set_xlabel("step")
    ax.set_ylabel("free energy")
    ax.set_title("energy traces")
    ax.legend()
    fig.tight_layout()
    fig.savefig(str(path), dpi=110)
    plt.close(fig)
    written.append(path)
    return written


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m tipf.compare",
        description="Compare tipf time-integration strategies on one SimConfig (CPU-only).",
    )
    parser.add_argument("config", type=Path, help="Path to the SimConfig YAML/JSON.")
    parser.add_argument(
        "--strategies",
        default="explicit_fd,imex_fd,implicit_fd",
        help="Comma-separated solver.kind values to compare.",
    )
    parser.add_argument(
        "--reference",
        default=None,
        help="Strategy whose φ is the ‖Δφ‖∞ reference (default: first --strategies entry).",
    )
    parser.add_argument(
        "--dt-sweep",
        default=None,
        help="Optional comma-separated dt values; runs the whole comparison once per dt.",
    )
    parser.add_argument("--csv", type=Path, default=None, help="Write the report CSV to this path.")
    parser.add_argument("--plot", type=Path, default=None, help="Save a comparison plot (PNG).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; returns the process exit code."""
    args = _parse_args(argv)
    strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]
    reference = args.reference or strategies[0]
    dt_sweep = (
        [float(x) for x in args.dt_sweep.split(",") if x.strip()] if args.dt_sweep else [None]
    )

    import taichi as ti

    from tipf.Sim_managers.config.loader import load_sim_config

    ti.init(arch=ti.cpu, default_fp=ti.f64)
    base = load_sim_config(args.config)

    all_rows: list[ReportRow] = []
    for dt_idx, dt in enumerate(dt_sweep):
        try:
            rows, runs = compare(base, strategies, reference=reference, dt=dt)
        except NotImplementedError as exc:
            print(
                f"ERROR: a requested strategy is incompatible with model "
                f"{base.physics.model!r}:\n  {exc}",
                file=sys.stderr,
            )
            return 2
        banner = f"\n=== strategy comparison (dt={dt!r}, reference={reference}) ==="
        print(banner)
        print(format_table(rows, reference=reference))
        all_rows.extend(rows)
        if args.plot is not None and dt_idx == len(dt_sweep) - 1:
            try:
                written = save_plot(runs, args.plot)
                print("\nplots written: " + ", ".join(str(p) for p in written))
            except ImportError:
                print("\n(matplotlib unavailable — skipping --plot)", file=sys.stderr)

    if args.csv is not None:
        write_csv(all_rows, args.csv)
        print(f"CSV written to {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
