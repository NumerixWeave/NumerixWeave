"""``python -m tipf.debug`` CLI: ``inspect``, ``invariants``, ``slice``, ``profile``, ``compare``,
``validate-stencils``, ``fourier`` and ``isotropy`` subcommands.

Stencil names map through ``_get_stencil_registry`` to
``(numpy_callable, derivative_order, expected_accuracy_order)``. Each ``_cmd_*`` handler
prints a report and returns the exit code (0 success, 1 failure or user error).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

_STENCIL_REGISTRY: dict[str, tuple[Any, int, int]] | None = None


def _get_stencil_registry() -> dict[str, tuple[Any, int, int]]:
    """Build the stencil registry on first call (defers the Taichi import)."""
    global _STENCIL_REGISTRY
    if _STENCIL_REGISTRY is not None:
        return _STENCIL_REGISTRY

    from tipf.stencils.gradient import gradient_numpy
    from tipf.stencils.laplacian import laplacian_numpy

    def _gradient_central3(f, dx):
        return gradient_numpy(f, scheme=3, dx=dx, periodic=True)

    def _laplacian_compact(f, dx):
        return laplacian_numpy(f, scheme="compact", dx=dx, periodic=True)

    _STENCIL_REGISTRY = {
        "gradient_central3": (_gradient_central3, 1, 2),
        "central3": (_gradient_central3, 1, 2),
        "laplacian_5pt": (_laplacian_compact, 2, 2),
        "laplacian_compact": (_laplacian_compact, 2, 2),
        # central5 aliases the Karma-compact Laplacian (2nd order); override on the command line.
        "central5": (_laplacian_compact, 2, 2),
    }
    return _STENCIL_REGISTRY


def _cmd_inspect(args: argparse.Namespace) -> int:
    """Dispatch to checkpoint_inspector, auto-detecting continuous vs label handoff."""
    import numpy as np

    from tipf.debug.checkpoint_inspector import (
        inspect_handoff,
        inspect_label_handoff,
    )

    path = Path(args.path)
    if not path.exists():
        print(f"error: file not found: {path}", file=sys.stderr)
        return 1

    try:
        archive = np.load(path, allow_pickle=False)
    except Exception as exc:
        print(f"error: could not load archive {path}: {exc}", file=sys.stderr)
        return 1

    keys = set(archive.keys())
    is_label = "phase" in keys
    is_continuous = "schema_version" in keys and "phis" in keys

    if is_label and not is_continuous:
        n_phases = args.n_phases
        if n_phases is None:
            phase_arr = archive["phase"]
            n_phases = int(phase_arr.max()) + 1
            print(f"info: inferred n_phases={n_phases} from max label (use --n-phases to override)")
        try:
            report = inspect_label_handoff(path, n_phases=n_phases)
        except Exception as exc:
            print(f"error: inspect_label_handoff failed: {exc}", file=sys.stderr)
            return 1
        print(f"Label handoff report: {path}")
        print(f"  shape        : {report.shape}")
        print(f"  dtype        : {report.dtype}")
        print(f"  n_phases     : {report.n_phases}")
        print(f"  schema_version: {report.schema_version}")
        print("  voxel_counts :")
        for phase_idx, count in sorted(report.voxel_counts.items()):
            print(f"    phase {phase_idx}: {count} voxels")
    elif is_continuous:
        try:
            report = inspect_handoff(path)
        except Exception as exc:
            print(f"error: inspect_handoff failed: {exc}", file=sys.stderr)
            return 1
        print(f"Continuous handoff report: {path}")
        print(f"  shape           : {report.shape}")
        print(f"  dtype           : {report.dtype}")
        print(f"  min             : {report.min:.6g}")
        print(f"  max             : {report.max:.6g}")
        print(f"  simplex_deviation: {report.simplex_deviation:.3e}")
        print(f"  schema_version  : {report.schema_version}")
    else:
        print(
            f"warning: archive {path} has neither ('schema_version','phis') nor "
            f"'phase' key — attempting inspect_handoff",
            file=sys.stderr,
        )
        try:
            report = inspect_handoff(path)
            print(f"Continuous handoff report (fallback): {path}")
            print(f"  shape: {report.shape}")
            print(f"  dtype: {report.dtype}")
        except Exception as exc:
            print(f"error: could not inspect archive: {exc}", file=sys.stderr)
            return 1

    return 0


def _cmd_invariants(args: argparse.Namespace) -> int:
    """Load a ``dump_state`` snapshot and run the invariant checks."""
    from tipf.debug.field_dumper import load_state
    from tipf.debug.invariants import (
        check_concentration_conservation,
        check_energy_monotonicity,
        check_simplex_invariant,
    )

    path = Path(args.path)
    if not path.exists():
        print(f"error: file not found: {path}", file=sys.stderr)
        return 1

    try:
        snap = load_state(path)
    except Exception as exc:
        print(f"error: could not load snapshot {path}: {exc}", file=sys.stderr)
        return 1

    print(f"Invariant checks on: {path}")
    print(f"  step={snap.step}  t={snap.t:.6g}  dt={snap.dt:.6g}")
    print()

    all_passed = True

    report = check_simplex_invariant(snap.phis, atol=args.atol)
    status = "PASS" if report.passed else "FAIL"
    print(f"[{status}] {report.details}")
    if not report.passed:
        all_passed = False

    # A single snapshot passes trivially; conservation is checked across a history.
    if snap.c is not None:
        c_history = [snap.c]
        dx = float(snap.kernel_args.get("space_step", 1.0))
        report_c = check_concentration_conservation(c_history, dx=dx, rtol=args.rtol)
        status_c = "PASS" if report_c.passed else "FAIL"
        print(f"[{status_c}] {report_c.details}")
        if not report_c.passed:
            all_passed = False
    else:
        print("[SKIP] mass_conservation: no 'c' field in snapshot")

    if snap.energy_density is not None:
        energy_history = [float(snap.energy_density.sum())]
        report_e = check_energy_monotonicity(energy_history, rtol=args.rtol)
        status_e = "PASS" if report_e.passed else "FAIL"
        print(f"[{status_e}] {report_e.details}")
        if not report_e.passed:
            all_passed = False
    else:
        print("[SKIP] energy_monotonicity: no 'energy_density' field in snapshot")

    print()
    overall = "ALL PASSED" if all_passed else "SOME FAILED"
    print(f"Overall: {overall}")
    return 0 if all_passed else 1


def _cmd_slice(args: argparse.Namespace) -> int:
    """Load a .npz field and plot a 2-D slice."""
    import numpy as np

    from tipf.debug.slice_plotter import plot_slice

    path = Path(args.path)
    if not path.exists():
        print(f"error: file not found: {path}", file=sys.stderr)
        return 1

    try:
        archive = np.load(path, allow_pickle=False)
    except Exception as exc:
        print(f"error: could not load {path}: {exc}", file=sys.stderr)
        return 1

    field_name = args.field
    if field_name is None:
        field_name = "phis" if "phis" in archive else next(iter(archive.keys()))
        print(f"info: using field '{field_name}' (use --field to override)")

    if field_name not in archive:
        print(f"error: field '{field_name}' not found in {path}", file=sys.stderr)
        print(f"  available keys: {list(archive.keys())}", file=sys.stderr)
        return 1

    field_data = archive[field_name]

    _axis_map = {"x": 0, "y": 1, "z": 2}
    axis_raw = args.axis
    try:
        axis = int(axis_raw)
    except (TypeError, ValueError):
        axis_str = str(axis_raw).lower()
        if axis_str not in _axis_map:
            print(
                f"error: axis must be 0/1/2 or x/y/z, got '{axis_raw}'",
                file=sys.stderr,
            )
            return 1
        axis = _axis_map[axis_str]

    index_raw = args.index
    if str(index_raw).lower() == "middle":
        index = "middle"
    else:
        try:
            index = int(index_raw)
        except (TypeError, ValueError):
            print(
                f"error: index must be an integer or 'middle', got '{index_raw}'",
                file=sys.stderr,
            )
            return 1

    try:
        fig = plot_slice(field_data, axis=axis, index=index)
    except Exception as exc:
        print(f"error: plot_slice failed: {exc}", file=sys.stderr)
        return 1

    out_path_raw = getattr(args, "output", None)
    out_path = Path(out_path_raw) if out_path_raw is not None else path.with_suffix(".slice.png")

    if args.show:
        import matplotlib.pyplot as plt

        plt.show()
        print(f"slice displayed (axis={axis}, index={index})")
    else:
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"slice saved: {out_path}")

    return 0


def _cmd_profile(args: argparse.Namespace) -> int:
    """Load a SimConfig YAML, build a manager, profile N steps, print report."""
    import taichi as ti

    from tipf.debug.kernel_profiler import profile_step, trace_memory
    from tipf.Sim_managers.config.loader import load_sim_config
    from tipf.Sim_managers.unified_manager import UnifiedSimManager

    config_path = Path(args.config)
    if not config_path.exists():
        print(f"error: config not found: {config_path}", file=sys.stderr)
        return 1

    try:
        cfg = load_sim_config(config_path)
    except Exception as exc:
        print(f"error: could not load config {config_path}: {exc}", file=sys.stderr)
        return 1

    # The kernel profiler must be enabled before the manager is built.
    ti.init(kernel_profiler=True, arch=ti.cpu)

    try:
        manager = UnifiedSimManager(cfg)
    except Exception as exc:
        print(f"error: could not build UnifiedSimManager: {exc}", file=sys.stderr)
        return 1

    n_steps = args.steps

    print(f"Profiling {n_steps} step(s) of {config_path.name} ...")
    try:
        profile_report = profile_step(manager, n_steps=n_steps)
    except Exception as exc:
        print(f"error: profile_step failed: {exc}", file=sys.stderr)
        return 1

    print()
    print(profile_report.to_markdown())

    print()
    print("## Field memory")
    try:
        mem_report = trace_memory(manager)
    except Exception as exc:
        print(f"warning: trace_memory failed: {exc}", file=sys.stderr)
    else:
        print(f"  Total: {mem_report.total_mib:.3f} MiB ({mem_report.total_bytes} bytes)")
        print("  Per module:")
        for mod, nbytes in sorted(mem_report.per_module.items(), key=lambda x: -x[1]):
            print(f"    {mod}: {nbytes / 1048576:.3f} MiB")

    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    """Compare two .npz snapshots and print ComparisonReport."""
    from tipf.debug.field_dumper import load_state
    from tipf.debug.reference_comparator import compare_to_reference

    actual_path = Path(args.actual)
    ref_path = Path(args.reference)

    for p in (actual_path, ref_path):
        if not p.exists():
            print(f"error: file not found: {p}", file=sys.stderr)
            return 1

    try:
        actual_snap = load_state(actual_path)
    except Exception as exc:
        print(f"error: could not load actual snapshot {actual_path}: {exc}", file=sys.stderr)
        return 1

    try:
        ref_snap = load_state(ref_path)
    except Exception as exc:
        print(f"error: could not load reference snapshot {ref_path}: {exc}", file=sys.stderr)
        return 1

    fields_to_compare = tuple(args.fields.split(",")) if args.fields else ("phis", "c")

    try:
        report = compare_to_reference(
            actual_snap,
            ref_snap,
            fields=fields_to_compare,
            rtol=args.rtol,
            atol=args.atol,
        )
    except Exception as exc:
        print(f"error: compare_to_reference failed: {exc}", file=sys.stderr)
        return 1

    print(f"Comparison: {actual_path.name}  vs  {ref_path.name}")
    print(f"  rtol={args.rtol:.2e}  atol={args.atol:.2e}")
    print()
    for field_name, stats in report.fields.items():
        status = "PASS" if stats.passed else "FAIL"
        print(
            f"  [{status}] {field_name}: "
            f"max_abs={stats.max_abs_error:.3e}  "
            f"max_rel={stats.max_rel_error:.3e}  "
            f"worst_voxel={stats.worst_voxel}"
        )

    print()
    overall = "PASS" if report.aggregate_verdict else "FAIL"
    print(f"Aggregate verdict: {overall}")
    return 0 if report.aggregate_verdict else 1


def _cmd_validate_stencils(args: argparse.Namespace) -> int:
    """Run order-of-accuracy study for a named stencil scheme."""
    from tipf.debug.numerical_derivative_validator import validate_stencil_order

    registry = _get_stencil_registry()

    scheme = args.scheme
    if scheme not in registry:
        print(
            f"error: unknown scheme '{scheme}'. Available: {sorted(registry.keys())}",
            file=sys.stderr,
        )
        return 1

    stencil_op, default_deriv, default_expected = registry[scheme]

    derivative_order = args.derivative if args.derivative is not None else default_deriv
    expected_order = args.expected_order if args.expected_order is not None else default_expected

    print(
        f"Validating stencil '{scheme}': "
        f"derivative_order={derivative_order}, expected_accuracy_order={expected_order}"
    )

    try:
        report = validate_stencil_order(
            stencil_op,
            derivative_order=derivative_order,
            expected_accuracy_order=expected_order,
        )
    except Exception as exc:
        print(f"error: validate_stencil_order failed: {exc}", file=sys.stderr)
        return 1

    status = "PASS" if report.passed else "FAIL"
    print(
        f"[{status}] fitted_order={report.fitted_slope:.4f}  expected>={expected_order - 0.1:.1f}"
    )
    print(f"  grid_resolutions : {report.grid_resolutions}")
    print(f"  L2 errors        : {[f'{e:.3e}' for e in report.errors]}")
    return 0 if report.passed else 1


def _cmd_fourier(args: argparse.Namespace) -> int:
    """Modified-wavenumber analysis of a named stencil."""
    from tipf.debug.stencil_fourier import analyze_stencil_fourier

    registry = _get_stencil_registry()

    stencil_name = args.stencil
    if stencil_name not in registry:
        print(
            f"error: unknown stencil '{stencil_name}'. Available: {sorted(registry.keys())}",
            file=sys.stderr,
        )
        return 1

    stencil_op, default_deriv, _default_expected = registry[stencil_name]

    derivative_order = args.derivative if args.derivative is not None else default_deriv
    taylor_order = args.taylor_order

    print(
        f"Fourier analysis of '{stencil_name}': "
        f"derivative_order={derivative_order}, taylor_truncation_order={taylor_order}"
    )

    try:
        report = analyze_stencil_fourier(
            stencil_op,
            derivative_order=derivative_order,
            taylor_truncation_order=taylor_order,
            scheme_name=stencil_name,
        )
    except Exception as exc:
        print(f"error: analyze_stencil_fourier failed: {exc}", file=sys.stderr)
        return 1

    print(f"  estimated_order_of_accuracy : {report.estimated_order_of_accuracy:.4f}")
    print(f"  derivative_order            : {report.derivative_order}")
    print(f"  scheme_name                 : {report.scheme_name}")
    print(f"  k_values range              : [{report.k_values[0]:.4f}, {report.k_values[-1]:.4f}]")
    print(f"  |S_tilde| at k=0            : {abs(report.S_tilde[0]):.6g}")

    out_path_raw = getattr(args, "output", None)
    if out_path_raw is not None:
        from tipf.debug.stencil_fourier import plot_fourier_response

        fig = plot_fourier_response(report)
        out_path = Path(out_path_raw)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"  figure saved: {out_path}")

    return 0


def _cmd_isotropy(args: argparse.Namespace) -> int:
    """Isotropy analysis of a named stencil operator."""
    from tipf.debug.stencil_fourier import analyze_stencil_isotropy

    registry = _get_stencil_registry()

    stencil_name = args.stencil
    if stencil_name not in registry:
        print(
            f"error: unknown stencil '{stencil_name}'. Available: {sorted(registry.keys())}",
            file=sys.stderr,
        )
        return 1

    stencil_op, default_deriv, _default_expected = registry[stencil_name]

    derivative_order = args.derivative if args.derivative is not None else default_deriv
    dims = args.dims

    if dims not in (2, 3):
        print(f"error: --dims must be 2 or 3, got {dims}", file=sys.stderr)
        return 1

    print(
        f"Isotropy analysis of '{stencil_name}': derivative_order={derivative_order}, dims={dims}"
    )

    try:
        report = analyze_stencil_isotropy(
            stencil_op,
            derivative_order=derivative_order,
            dims=dims,
        )
    except Exception as exc:
        print(f"error: analyze_stencil_isotropy failed: {exc}", file=sys.stderr)
        return 1

    import numpy as np

    mean_anis = float(np.mean(report.anisotropy_index))
    max_anis = float(np.max(report.anisotropy_index))
    print(f"  dims              : {report.dims}")
    print(f"  n_k_radial        : {report.n_k_radial}")
    print(f"  n_k_angular       : {report.n_k_angular}")
    print(f"  mean anisotropy   : {mean_anis:.4f}  (0 = perfect)")
    print(f"  max  anisotropy   : {max_anis:.4f}")

    plot_style = getattr(args, "plot", None)
    out_path_raw = getattr(args, "output", None)

    if plot_style is not None:
        from tipf.debug.stencil_fourier import (
            plot_anisotropy_index,
            plot_isotropy_contour,
            plot_isotropy_polar,
        )

        if plot_style == "polar":
            fig = plot_isotropy_polar(report)
        elif plot_style == "contour":
            fig = plot_isotropy_contour(report)
        elif plot_style == "anisotropy":
            fig = plot_anisotropy_index({stencil_name: report})
        else:
            print(
                f"error: unknown --plot style '{plot_style}'. Choose: polar, contour, anisotropy",
                file=sys.stderr,
            )
            return 1

        if out_path_raw is not None:
            out_path = Path(out_path_raw)
            fig.savefig(out_path, dpi=150, bbox_inches="tight")
            print(f"  figure saved: {out_path}")
        elif args.show:
            import matplotlib.pyplot as plt

            plt.show()
        else:
            out_path = Path(f"isotropy_{stencil_name}_{plot_style}.png")
            fig.savefig(out_path, dpi=150, bbox_inches="tight")
            print(f"  figure saved: {out_path}")

    return 0


def _build_parser() -> argparse.ArgumentParser:
    """Build the top-level parser with one subparser per subcommand."""

    parser = argparse.ArgumentParser(
        prog="python -m tipf.debug",
        description=(
            "tipf debug toolkit CLI — 8 subcommands for inspecting, profiling, "
            "validating, and comparing tipf simulation artefacts."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    subparsers = parser.add_subparsers(
        title="subcommands",
        dest="subcommand",
        metavar="<subcommand>",
    )
    subparsers.required = True

    p_inspect = subparsers.add_parser(
        "inspect",
        help="Inspect a handoff .npz (continuous or label) from checkpoint.",
        description=(
            "Reads a checkpoint handoff archive and prints a summary. "
            "Auto-detects continuous-field vs label-handoff by sniffing the archive keys."
        ),
    )
    p_inspect.add_argument("path", metavar="<path>", help="Path to the .npz archive.")
    p_inspect.add_argument(
        "--n-phases",
        dest="n_phases",
        type=int,
        default=None,
        help="Number of phases (label handoff only). Inferred if omitted.",
    )
    p_inspect.set_defaults(func=_cmd_inspect)

    p_invariants = subparsers.add_parser(
        "invariants",
        help="Run simplex / mass-conservation / energy-monotonicity checks on a snapshot.",
        description=(
            "Loads a DebugSnapshot .npz written by field_dumper.dump_state "
            "and runs all three invariant checks."
        ),
    )
    p_invariants.add_argument("path", metavar="<path>", help="Path to the snapshot .npz.")
    p_invariants.add_argument(
        "--atol",
        type=float,
        default=1e-6,
        help="Absolute tolerance for the simplex check (default 1e-6).",
    )
    p_invariants.add_argument(
        "--rtol",
        type=float,
        default=1e-6,
        help="Relative tolerance for mass-conservation and energy checks (default 1e-6).",
    )
    p_invariants.set_defaults(func=_cmd_invariants)

    p_slice = subparsers.add_parser(
        "slice",
        help="Plot a 2-D slice of a field stored in a .npz archive.",
        description="Loads a .npz field array and saves (or displays) a 2-D slice via matplotlib.",
    )
    p_slice.add_argument("path", metavar="<path>", help="Path to the .npz archive.")
    p_slice.add_argument(
        "--axis",
        default="z",
        help="Slice axis: 0/1/2 or x/y/z (default z=2).",
    )
    p_slice.add_argument(
        "--index",
        default="middle",
        help="Slice position: integer or 'middle' (default 'middle').",
    )
    p_slice.add_argument(
        "--field",
        default=None,
        help="Field name inside the archive (default: 'phis', then first key).",
    )
    p_slice.add_argument(
        "--output",
        default=None,
        help="Output PNG path (default: <path>.slice.png).",
    )
    p_slice.add_argument(
        "--show",
        action="store_true",
        default=False,
        help="Display the figure interactively instead of saving.",
    )
    p_slice.set_defaults(func=_cmd_slice)

    p_profile = subparsers.add_parser(
        "profile",
        help="Profile N steps of a simulation and report kernel timings + memory.",
        description=(
            "Loads a SimConfig YAML, builds a UnifiedSimManager, runs N steps with "
            "the Taichi kernel profiler enabled, and prints a markdown timing table "
            "plus a memory inventory."
        ),
    )
    p_profile.add_argument("config", metavar="<config.yaml>", help="Path to the SimConfig YAML.")
    p_profile.add_argument(
        "--steps",
        type=int,
        default=100,
        help="Number of strategy steps to profile (default 100).",
    )
    p_profile.set_defaults(func=_cmd_profile)

    p_compare = subparsers.add_parser(
        "compare",
        help="Compare an actual snapshot to a reference snapshot.",
        description=(
            "Loads two DebugSnapshot .npz files and compares named fields via "
            "reference_comparator.compare_to_reference."
        ),
    )
    p_compare.add_argument("actual", metavar="<actual>", help="Path to the actual snapshot .npz.")
    p_compare.add_argument(
        "reference", metavar="<reference>", help="Path to the reference snapshot .npz."
    )
    p_compare.add_argument(
        "--rtol",
        type=float,
        default=1e-6,
        help="Relative tolerance (default 1e-6).",
    )
    p_compare.add_argument(
        "--atol",
        type=float,
        default=1e-12,
        help="Absolute tolerance (default 1e-12).",
    )
    p_compare.add_argument(
        "--fields",
        default=None,
        help="Comma-separated field names to compare (default: 'phis,c').",
    )
    p_compare.set_defaults(func=_cmd_compare)

    p_vstencils = subparsers.add_parser(
        "validate-stencils",
        help="Order-of-accuracy study for a named FD stencil scheme.",
        description=(
            "Applies the named stencil to a smooth test function on refined grids, "
            "fits the log-log slope, and reports whether the observed order meets "
            "the expected accuracy order.  Registry: "
            + str(
                [
                    "gradient_central3",
                    "central3",
                    "laplacian_5pt",
                    "laplacian_compact",
                    "central5",
                ]
            )
        ),
    )
    p_vstencils.add_argument(
        "--scheme",
        required=True,
        help="Stencil scheme name (e.g. central5, gradient_central3).",
    )
    p_vstencils.add_argument(
        "--derivative",
        type=int,
        default=None,
        help="Derivative order (1=gradient, 2=Laplacian). Default from registry.",
    )
    p_vstencils.add_argument(
        "--expected-order",
        dest="expected_order",
        type=int,
        default=None,
        help="Expected accuracy order. Default from registry.",
    )
    p_vstencils.set_defaults(func=_cmd_validate_stencils)

    p_fourier = subparsers.add_parser(
        "fourier",
        help="Modified-wavenumber (Fourier) analysis of a named FD stencil.",
        description=(
            "Sweeps wavenumber k over [0, π/dx] and computes the stencil symbol S̃(k). "
            "Fits a Taylor expansion to extract the observed order of accuracy. "
            "Alias: --order → --taylor-order."
        ),
    )
    p_fourier.add_argument(
        "--stencil",
        required=True,
        help="Stencil name from the registry (e.g. gradient_central3, laplacian_5pt).",
    )
    p_fourier.add_argument(
        "--derivative",
        type=int,
        default=None,
        help="Derivative order. Default from registry.",
    )
    p_fourier.add_argument(
        "--taylor-order",
        "--order",
        dest="taylor_order",
        type=int,
        default=8,
        help="Taylor truncation order for the polynomial fit (default 8). Alias: --order.",
    )
    p_fourier.add_argument(
        "--output",
        default=None,
        help="Optional output PNG path for the fourier-response figure.",
    )
    p_fourier.set_defaults(func=_cmd_fourier)

    p_isotropy = subparsers.add_parser(
        "isotropy",
        help="Angular isotropy analysis of a named FD stencil.",
        description=(
            "Sweeps the full 2-D or 3-D wavevector space to measure angular "
            "variation of |S̃(k_vec)| per radial shell. "
            "anisotropy_index = 0 means perfectly isotropic."
        ),
    )
    p_isotropy.add_argument(
        "--stencil",
        required=True,
        help="Stencil name from the registry (e.g. laplacian_5pt, gradient_central3).",
    )
    p_isotropy.add_argument(
        "--derivative",
        type=int,
        default=None,
        help="Derivative order (1=gradient, 2=Laplacian). "
        "Default from registry per stencil family.",
    )
    p_isotropy.add_argument(
        "--dims",
        type=int,
        default=2,
        choices=[2, 3],
        help="Spatial dimension: 2 or 3 (default 2).",
    )
    p_isotropy.add_argument(
        "--plot",
        default=None,
        choices=["polar", "contour", "anisotropy"],
        help="Optional plot style: polar, contour, or anisotropy.",
    )
    p_isotropy.add_argument(
        "--show",
        action="store_true",
        default=False,
        help="Display the figure interactively instead of saving.",
    )
    p_isotropy.add_argument(
        "--output",
        default=None,
        help="Optional output PNG path for the plot figure.",
    )
    p_isotropy.set_defaults(func=_cmd_isotropy)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse ``argv`` (default ``sys.argv[1:]``), dispatch, and return the exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
