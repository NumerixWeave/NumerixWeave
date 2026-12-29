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

# a list of test files, one pytest process per member (see "Running test lists" below)
bash tools/member_tests.sh <checkout> <python> files.txt [log dir]

# benches and diagnostics; see tools/bench/README.md and tools/diagnostics/README.md
python tools/bench/cufft_bench.py cuda --grids 32,64,128 --steps 5
python tools/diagnostics/fast_math_guard_check.py <dump dir>
python tools/diagnostics/transfer_guard_summary.py normal.jsonl split.jsonl

# Taichi IR diagnostics (#909 store shapes, #934 offload layout); see tools/ti_diagnostics/README.md
uv run python -m tools.ti_diagnostics --help
uv run python -m tools.ti_diagnostics witness all
```

## Running test lists

`member_tests.sh <checkout> <python> <file list> [<log dir>]` runs the test files of
a list (one path per line, relative to the workspace root) from another checkout or
worktree, with the given interpreter and that checkout's member sources first on
`PYTHONPATH`, one pytest process per member. It needs no venv in the checkout: use the
venv of the main checkout. Each run prints and writes to `<log dir>/summary.txt` one
line `rc=<status> <seconds>s <member or file> :: <pytest summary>`, and the file ends
with `== done`. `MEMBER_TESTS_PER_FILE=1` runs one pytest process per file (one line
per file); `MEMBER_TESTS_TIMEOUT=<seconds>` stops each process after that time
(`rc=142`, "timed out").

Several worktrees or branches: run one pytest process at a time, so the runs do not
compete for CPU and their wall times stay comparable. Call `member_tests.sh` once per
worktree, one after the other, from a bash script (under zsh an unquoted list of test
paths stays one argument):

```bash
#!/usr/bin/env bash
py=.venv/bin/python   # one venv for every worktree; PYTHONPATH picks each worktree's sources
for wt in ../NumerixWeave-a ../NumerixWeave-b; do
    git -C "$wt" diff --name-only origin/main...HEAD | grep -E 'tests/.*test_[^/]*\.py$' > "$wt.files"
    MEMBER_TESTS_PER_FILE=1 MEMBER_TESTS_TIMEOUT=5400 bash tools/member_tests.sh "$wt" "$py" "$wt.files" "$wt.logs"
done
```

To queue a run behind one that is already running, wait for the `== done` line in the
first run's `summary.txt`, then start the next.

## What belongs here

A command belongs in `tools/` when it is reusable across pull requests,
documented, and has a stable input/output contract.

One-off defect probes are kept outside this repository. Package-specific user
diagnostics belong in the owning package, such as `python -m tipf.debug`.

Branch and release administration (branch protection, tagging) is a
maintainer operation done in the repository settings, not a tool here.
