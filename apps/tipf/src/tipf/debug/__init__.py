"""Debug instrumentation for tipf; ``python -m tipf.debug --help`` lists the CLI
subcommands built on the functions re-exported here.

The names below load on first access (PEP 562), so importing ``tipf.debug`` or running
its CLI help does not import Taichi or matplotlib.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tipf.debug.checkpoint_inspector import inspect_handoff, inspect_label_handoff
    from tipf.debug.field_dumper import dump_state, load_state
    from tipf.debug.invariants import (
        check_concentration_conservation,
        check_energy_monotonicity,
        check_simplex_invariant,
    )
    from tipf.debug.kernel_profiler import CompilationCounter, profile_step, trace_memory
    from tipf.debug.numerical_derivative_validator import (
        validate_iso_divergence,
        validate_stencil_order,
    )
    from tipf.debug.reference_comparator import compare_to_reference
    from tipf.debug.slice_plotter import plot_phase_indicator, plot_slice
    from tipf.debug.stencil_fourier import (
        analyze_stencil_fourier,
        analyze_stencil_isotropy,
        compare_stencils_fourier,
        plot_anisotropy_index,
        plot_fourier_response,
        plot_isotropy_contour,
        plot_isotropy_polar,
    )
    from tipf.debug.step_walker import StepWalker

__all__ = [
    "CompilationCounter",
    "StepWalker",
    "analyze_stencil_fourier",
    "analyze_stencil_isotropy",
    "check_concentration_conservation",
    "check_energy_monotonicity",
    "check_simplex_invariant",
    "compare_stencils_fourier",
    "compare_to_reference",
    "dump_state",
    "inspect_handoff",
    "inspect_label_handoff",
    "load_state",
    "plot_anisotropy_index",
    "plot_fourier_response",
    "plot_isotropy_contour",
    "plot_isotropy_polar",
    "plot_phase_indicator",
    "plot_slice",
    "profile_step",
    "trace_memory",
    "validate_iso_divergence",
    "validate_stencil_order",
]

_SUBMODULE_OF = {
    "inspect_handoff": "checkpoint_inspector",
    "inspect_label_handoff": "checkpoint_inspector",
    "dump_state": "field_dumper",
    "load_state": "field_dumper",
    "check_concentration_conservation": "invariants",
    "check_energy_monotonicity": "invariants",
    "check_simplex_invariant": "invariants",
    "CompilationCounter": "kernel_profiler",
    "profile_step": "kernel_profiler",
    "trace_memory": "kernel_profiler",
    "validate_iso_divergence": "numerical_derivative_validator",
    "validate_stencil_order": "numerical_derivative_validator",
    "compare_to_reference": "reference_comparator",
    "plot_phase_indicator": "slice_plotter",
    "plot_slice": "slice_plotter",
    "analyze_stencil_fourier": "stencil_fourier",
    "analyze_stencil_isotropy": "stencil_fourier",
    "compare_stencils_fourier": "stencil_fourier",
    "plot_anisotropy_index": "stencil_fourier",
    "plot_fourier_response": "stencil_fourier",
    "plot_isotropy_contour": "stencil_fourier",
    "plot_isotropy_polar": "stencil_fourier",
    "StepWalker": "step_walker",
}


def __getattr__(name: str) -> Any:
    submodule = _SUBMODULE_OF.get(name)
    if submodule is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(f"{__name__}.{submodule}"), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
