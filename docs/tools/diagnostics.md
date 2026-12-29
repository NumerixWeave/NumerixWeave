# Diagnostics

Diagnostics in NumerixWeave exist at three levels. Keeping these levels
separate prevents a one-off defect probe from quietly becoming a forever API.

## Package-owned diagnostics

### tipf debug CLI

`tipf` already has a cohesive, package-owned command surface:

```bash
uv run python -m tipf.debug --help
```

Current subcommands include:

- `inspect`
- `invariants`
- `slice`
- `profile`
- `compare`
- `validate-stencils`
- `fourier`
- `isotropy`

These operations understand tipf artifact schemas and model conventions, so
they should remain in `tipf.debug`. A workspace CLI may provide a convenience
alias, but it should not move ownership away from the package.

## Supported workspace diagnostics

The following scripts are sufficiently general to document and eventually
wrap:

| Script | Recommended status |
|---|---|
| `tools/profile_taichi_demo.py` | Supported workspace command |
| `tools/aggregate_taichi_profile.py` | Supported importable parser/report library |
| `tools/attribute_dot_calls.py` | Supported tisolvers/tifem profiling command |
| `tools/analyze_conv.py` | Candidate after input schema and machine output are formalized |
| `tools/diagnostics/fast_math_guard_check.py` | Supported check: tisolvers fast-math guards survive LLVM optimization (see `tools/diagnostics/README.md`) |
| `tools/diagnostics/transfer_guard_plugin.py`, `transfer_guard_summary.py` | Supported measurement: host crossings per solver iteration under pytest, summarized per solver |
| `tools/bench/cufft_bench.py` | Supported bench: TiFFT step time and device memory per FFT route (see `tools/bench/README.md`) |
| `tools/member_tests.sh` | Supported workspace command: runs a list of test files from another checkout, one pytest process per member or file |
| `tools/ti_diagnostics` (`python -m tools.ti_diagnostics`) | Supported workspace command: captures a Taichi `print_ir` dump of a script or test and scans it for stores of mismatched shape and for misaligned offloaded temporaries (see `tools/ti_diagnostics/README.md`) |

## Internal evidence probes

The evidence probes, which the maintainers keep outside this repository,
typically include:

- tangent symmetry acceptance;
- phase-field operator checks;
- explicit-route comparisons;
- demo-specific compile and first-step probes;
- mechanics-only baselines;
- phase-field driver balance;
- total-Lagrangian force-chain inspection;
- single-mode verification;
- checked-in profiler baselines.

These scripts often:

- target one demo or issue;
- monkey-patch private methods;
- cap iterations in non-production ways;
- emit ad hoc JSON or CSV;
- assume a specific internal field layout.

They should remain un-packaged unless at least two independent workflows use
the same mechanism and the mechanism can be expressed without importing
demo-private state.

## Probe metadata

Add a small metadata header or sidecar to every retained probe:

```yaml
id: probe-demo13-first-step
status: evidence
owner: tifem
issue: 123
entrypoint: probes/probe_demo13_first_step.py
mutates_repo: false
requires:
  - tifem
  - taichi
expected_runtime: bounded
output:
  format: json-lines
```

A future `nw diagnose list` command can index this metadata without promising
that each probe has a stable Python API.

## Promotion test

Promote an evidence probe into `tools/` or a package only when all conditions hold:

1. It solves a recurring problem, not one closed defect.
2. Inputs and outputs have a documented schema.
3. It does not rely on a demo-specific private field layout.
4. It has deterministic unit tests for its parser or analysis core.
5. Heavy or platform-specific dependencies are optional.
6. Its failure exit code has a stable meaning.
7. It has an owner and deprecation path.
