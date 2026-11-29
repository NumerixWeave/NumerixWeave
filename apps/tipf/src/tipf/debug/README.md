# tipf.debug — Debug Toolkit

Quick-reference for every module in `apps/tipf/src/tipf/debug/`.
Each entry shows what the module does and the simplest way to invoke it.

| Module | Purpose | Invocation example |
|---|---|---|
| `__init__.py` | Public surface re-exporter; safe to `import tipf.debug` without Taichi | `import tipf.debug` |
| `__main__.py` | CLI dispatch — 8 subcommands for all debug tools | `python -m tipf.debug --help` |
| `invariants.py` | Simplex, concentration-conservation, and energy-monotonicity runtime checks | `from tipf.debug import check_simplex_invariant; r = check_simplex_invariant(phis_np)` |
| `field_dumper.py` | Non-invasive live-state dump/load to/from `.npz`; superset of the continuous handoff schema | `from tipf.debug import dump_state; dump_state(manager, "snap.npz")` |
| `slice_plotter.py` | matplotlib 2-D slice and phase-indicator plots from 3-D/4-D fields (requires `debug` extra) | `from tipf.debug import plot_slice; fig = plot_slice(field, axis=2)` |
| `kernel_profiler.py` | Per-kernel timing (`ProfileReport`), field-memory inventory (`MemoryReport`), and JIT-recompilation counter (`CompilationCounter`) | `from tipf.debug import trace_memory; r = trace_memory(manager)` |
| `step_walker.py` | REPL/Jupyter single-step driver — `step_once`, `snapshot`, `step_until`, `assert_invariants` | `from tipf.debug import StepWalker; w = StepWalker(manager); w.step_once()` |
| `checkpoint_inspector.py` | Read and validate checkpoint handoff `.npz` archives without a live manager | `from tipf.debug import inspect_handoff; r = inspect_handoff("handoff.npz")` |
| `reference_comparator.py` | Field-trajectory comparator and dihedral-angle measurer for triple-junction grooving demos | `from tipf.debug import compare_to_reference; r = compare_to_reference(snap, ref, fields=["phis"])` |
| `numerical_derivative_validator.py` | Log-log order-of-accuracy fit for any numpy-callable stencil; specialisation for Karma iso-divergence | `from tipf.debug import validate_stencil_order; r = validate_stencil_order(op, 2, 2)` |
| `stencil_fourier.py` | Modified-wavenumber symbol and angular isotropy analysis (Fibonacci-lattice sampling, no Taichi) | `from tipf.debug import analyze_stencil_isotropy; r = analyze_stencil_isotropy(op, dims=2)` |
