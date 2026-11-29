# NumerixWeave repository tools

`tools/` contains maintained repository commands. It is not a dumping ground
for every script that once helped debug a simulation.

Full documentation:

- [`docs/tools/index.md`](../docs/tools/index.md)
- [`docs/tools/command-reference.md`](../docs/tools/command-reference.md)
- [`docs/tools/diagnostics.md`](../docs/tools/diagnostics.md)
- [`docs/tools/packaging-proposal.md`](../docs/tools/packaging-proposal.md)

## Quick reference

```bash
# examples
uv run python tools/run_all_demos.py --list

# FEM meshes (generated, not committed; examples/meshes.json)
uv run python tools/gen_all_meshes.py
uv run python tools/gen_fem_meshes.py --list

# docs
bash tools/build_docs.sh
uv run python tools/build_docs_pdf.py

# repository invariants
uv run python tools/check_dependency_graph.py
python tools/smoke_test_wheels.py <dist> <new-venv> --pinned <pinned.txt>  # built wheels, offline, plus the README quickstart demos
uv run python tools/check_thermodynamics_generated.py --verbose
uv run python tools/build_capability_corpus.py --check   # capability test corpus vs the demos
uv run python tools/audit_taichi_branches.py --summary-only
uv run python tools/audit_taichi_branches.py --html /tmp/taichi-branches.html
uv run python tools/audit_taichi_branches.py --include-tests --summary-only

# profiling
uv run python tools/profile_taichi_demo.py --help
uv run python tools/aggregate_taichi_profile.py --help
uv run python tools/attribute_dot_calls.py --help

# explicit time-step constants: element eigen-scan of the damage CFL C and P-wave factor
uv run python tools/element_cfl_scan.py --worst 3

# Taichi IR diagnostics (#909 store shapes, #934 offload layout); see tools/ti_diagnostics/README.md
uv run python -m tools.ti_diagnostics --help
uv run python -m tools.ti_diagnostics witness all
```

## What belongs here

A command belongs in `tools/` when it is reusable across pull requests,
documented, and has a stable input/output contract.

One-off defect probes are kept outside this repository. Package-specific user
diagnostics belong in the owning package, such as `python -m tipf.debug`.

Branch and release administration (branch protection, tagging) is a
maintainer operation done in the repository settings, not a tool here.
