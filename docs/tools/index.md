# Developer tools

NumerixWeave contains maintained workspace commands, privileged maintenance
scripts, package-owned diagnostics, and one-off scientific probes. They do
not all have the same stability contract.

## Stability tiers

| Tier | Location | Contract |
|---|---|---|
| Supported workspace command | `tools/` | Documented behavior, stable invocation, tests where practical, suitable for contributor workflows |
| Package-owned user diagnostic | package module, such as `tipf.debug` | Versioned with the owning package and documented in that package |
| Maintainer/admin command | repository settings (branch protection, tags) | Explicit credentials or destructive behavior; not a general user API |
| Evidence probe | kept by the maintainers, outside this repository | Internal investigation artifact; may depend on private implementation details |

## Recommended entry points

| Goal | Current command |
|---|---|
| List or run maintained demos | `uv run python tools/run_all_demos.py` |
| Run the demos by lane, digest their outputs and compare two hosts | `uv run python tools/demo_vv.py list` |
| Build the FEM demo meshes (`examples/meshes.json`) | `uv run python tools/gen_all_meshes.py` |
| Generate canonical FEM meshes | `uv run python tools/gen_fem_meshes.py` |
| Uniformly refine an Abaqus HEX mesh | `uv run python tools/refine_hex_inp.py` |
| Migrate a legacy tipf case | `uv run python tools/migrate_tipf_case.py` |
| Build the documentation site | `bash tools/build_docs.sh` |
| Build the unified documentation PDF | `uv run python tools/build_docs_pdf.py` |
| Enforce the workspace dependency DAG | `uv run python tools/check_dependency_graph.py` |
| Inventory branches in Taichi functions and kernels | `uv run python tools/audit_taichi_branches.py` |
| Regenerate ticonstit thermodynamics code | `uv run python tools/regenerate_thermodynamics.py` |
| Check generated thermodynamics drift | `uv run python tools/check_thermodynamics_generated.py` |
| Profile a tifem demo | `uv run python tools/profile_taichi_demo.py` |
| Aggregate Taichi profiler traces | `uv run python tools/aggregate_taichi_profile.py` |
| Attribute tisolvers dot hot paths | `uv run python tools/attribute_dot_calls.py` |
| Analyze solver diagnostic CSV output | `uv run python tools/analyze_conv.py` |
| Capture and scan Taichi IR for two known compiler defects | `uv run python -m tools.ti_diagnostics --help` |
| Inspect tipf artifacts and stencils | `uv run python -m tipf.debug --help` |

## Rules for adding a tool

A new maintained command should:

1. Have an importable `main(argv=None) -> int` entry point.
2. Return consistent exit codes.
3. Avoid importing heavy optional dependencies until its subcommand runs.
4. Resolve the repository root through one shared helper.
5. Declare whether it mutates source, outputs, repositories, or services.
6. Support machine-readable output when used in CI.
7. Have tests for parsing, discovery, and destructive-operation guards.
8. Live in `tools/` or a package once it becomes reusable, not with the evidence probes.

The proposed consolidated command package is described in
[Packaging Proposal](packaging-proposal.md).
