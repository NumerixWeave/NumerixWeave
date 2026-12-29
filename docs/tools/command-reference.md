# Command reference

## Documentation

### Build the site and tiFEM theory output

```bash
bash tools/build_docs.sh
bash tools/build_docs.sh --serve
```

`build_docs.sh`:

- builds the available tiFEM Quarto HTML;
- attempts the tiFEM Quarto PDF when TeX is installed;
- builds the unified MkDocs site;
- embeds the Quarto HTML under `site/tifem-theory/`;
- optionally serves the complete `site/` directory.

A publication gate should also run the strict MkDocs command directly:

```bash
uv run --group docs mkdocs build -f mkdocs.yml --strict
```

### Build one documentation PDF

```bash
uv run python tools/build_docs_pdf.py                       # site/NumerixWeave-Documentation.pdf
uv run python tools/build_docs_pdf.py --out /tmp/nw-docs.pdf  # another location
```

Requirements: `pandoc` and `xelatex`.

## Examples

### Discover and run demos

```bash
uv run python tools/run_all_demos.py --list
uv run python tools/run_all_demos.py --filter fem/
uv run python tools/run_all_demos.py --filter fft/ --backend cuda
uv run python tools/run_all_demos.py --filter pf/ --stop-on-error
```

Important options:

| Option | Meaning |
|---|---|
| `--filter SUBSTR` | Repeatable OR filter over source-derived demo IDs |
| `--backend` | `cpu`, `cuda`, `metal`, or `vulkan`; `metal` runs only the pf demos (f32), fem/fft refuse it (see `docs/backend_support.md`) |
| `--timeout SEC` | Per-demo wall-clock limit |
| `--include-variants` | Include nested reproduction and variant drivers |
| `--element-size H_MM` | Regenerate covered FEM meshes before running |
| `--log-dir PATH` | Store one combined stdout/stderr log per demo |

### Generate FEM meshes

The FEM demo meshes are generated, not committed. `examples/meshes.json` lists each
one with the generator that builds it and a `generate` flag (true for the small meshes
the quick demos and the tests read, false for the large ones). Build the flagged set,
or pick your own:

```bash
uv run python tools/gen_all_meshes.py            # entries flagged true
uv run python tools/gen_all_meshes.py --list     # names, flags, sizes
uv run python tools/gen_all_meshes.py --only fem12_impact_bar
uv run python tools/gen_all_meshes.py --all      # every mesh (several GB)
```

To change the default set, flip an entry's `"generate"` from `false` to `true` in
`examples/meshes.json`. A demo's `run.py` also builds its own missing mesh on first
use. The gmsh meshes need gmsh, which the workspace `dev` group installs
(`uv sync --all-packages`); outside the workspace, install the `mesh` extra of tifem.
Tests that need a gmsh mesh skip without gmsh, or fail with `NW_REQUIRE_GMSH=1`
(see `docs/testing_strategy.md`).

The meshes of demos 02 and 04 (also read by 04b) depend on the processor
(`"processor_dependent": true` in the manifest). The results in the READMEs come from the
mesh built on arm64; on another processor the tool prints a note, and small differences
are expected.

Rebuild a canonical geometry at another element size:

```bash
uv run python tools/gen_fem_meshes.py --list
uv run python tools/gen_fem_meshes.py       --demo 00 --element-size 3.0
uv run python tools/gen_fem_meshes.py       --demo all --element-size 2.0
```

This tool covers the shared canonical geometries behind FEM demos 00–18.
Bespoke generators remain beside demos 19, 20, 21, and `demo_RMT`.

### Refine an existing HEX mesh

```bash
uv run python tools/refine_hex_inp.py input.inp output.inp
```

The refiner performs C3D8-family 1→8 subdivision, propagates NSETs and
ELSETs, and refines supported surface quads.

## Configuration migration

```bash
uv run python tools/migrate_tipf_case.py       examples/pf/legacy_analysis/cases/Case_1.yaml       /tmp/case_1_new.yaml
```

The tipf migrator is a human-supervised conversion aid. It writes a nested
`SimConfig` shape and reports intentionally dropped or unmapped legacy keys.
It is not a CI gate.

## Repository validation

### Dependency graph

```bash
uv run python tools/check_dependency_graph.py
uv run python tools/check_dependency_graph.py --json
```

The checker evaluates core and optional dependencies for every library,
application, and bundle. It also requires bounded requirements between members
(`nw-ticonstit>=0.20.0,<0.21`, `INV-DG-4`), code-free bundles (`INV-DG-5`) and
nw-engine in the base dependencies of the sole bundle. It checks the bundle by directory
even though it is outside the development workspace (`INV-DG-6`).

### Wheel smoke test

```bash
# Set NW_ENGINE_WHEEL to the local path of the CPython 3.12 NW_Engine release wheel.
uv build --all-packages --out-dir /tmp/nw-dist
uv build bundles/numerixweave-engine --no-sources --out-dir /tmp/nw-dist
for p in nw-tifem nw-tifft nw-tipf; do
    extra=; [ $p = nw-tifem ] && extra="--extra mesh"
    uv export --frozen --package $p $extra --no-dev --no-hashes \
        --no-emit-workspace --no-header --no-annotate
done | grep -v '^#' | sort -u > /tmp/nw-pinned.txt
python tools/smoke_test_wheels.py /tmp/nw-dist /tmp/nw-venv --pinned /tmp/nw-pinned.txt
python tools/smoke_test_wheels.py /tmp/nw-dist /tmp/nw-venv --check-only
```

Checks every built wheel and sdist (no tests, caches, private folders, meshes
or result data; license file present; `Requires-Python`, license, project
URLs and `Requires-Dist` as published), then installs them offline into a new
venv and, from outside the checkout, imports every package and runs one small
solve per application. It then runs the two README quickstart demos (FEM
`00_elastic_smoke`, FFT `03_linear_elasticity_homogenization`) with
`TI_BACKEND=cpu python run.py` in a temporary copy of each demo folder, with the
venv's interpreter and no `PYTHONPATH`, and checks that `tifem`/`tifft` import
from the venv and that the output files the README names exist
(`--skip-quickstart` leaves this step out). The FEM demo builds its mesh with
gmsh, so the pinned list includes the tifem `mesh` extra. Exit codes: 0 pass, 1
a check or the run failed, 2 usage
or environment error (including an offline install the uv cache cannot serve).
`NW_WHEEL_SMOKE=1` runs the same sequence as the opt-in `e2e`/`slow` test
`tools/tests/test_smoke_test_wheels.py::test_build_install_and_run_from_wheels`.

### Taichi branch audit

```bash
uv run python tools/audit_taichi_branches.py --summary-only
uv run python tools/audit_taichi_branches.py libs apps
uv run python tools/audit_taichi_branches.py --include-tests --summary-only
uv run python tools/audit_taichi_branches.py --json > /tmp/taichi-branches.json
uv run python tools/audit_taichi_branches.py --html /tmp/taichi-branches.html
```

The audit inventories every production `@ti.func` and `@ti.kernel`, then reports each
ordinary `if` whose condition is not directly wrapped by `ti.static(...)`.
Directory scans exclude `tests/`, `test_*.py`, `*_test.py`, and `conftest.py`
by default; `--include-tests` restores the complete test inventory, while an
explicitly named Python file is always audited.
Runtime branches are valid Taichi, so findings are informational by default;
`--fail-on-findings` enables exit code 1 only after they have been triaged.
The zero-dependency AST pass resolves conventional Taichi import aliases and
uses ripgrep for repository-aware discovery when it is installed. Hidden
agent/tooling directories are excluded unless `--hidden` is requested.
The self-contained HTML report provides searchable, collapsible source panels
for every callable with a non-static branch. It highlights non-static and
already-static branch lines separately, links each repo-relative source path to
its VS Code location, and adds a focused removal/profile suggestion with a
conservative large-batch assessment for more than 5e5 work items.
Suggestions prefer structural removal when recognizable: index exclusions such
as `i != j` route to custom compact index spaces, precomputed pair lists, or an
exact dense pass plus a short correction pass. `ti.select` is presented only as
a conditional predication candidate, not as the default branch replacement.
Fixed-lane sentinel gathers such as `node >= 0` inside `ti.static(range(k))`
receive separate vector-mask advice: select a safe node ID before gathering,
then mask and reduce the gathered values. Guarded scatters instead recommend
compact connectivity because redirecting invalid writes to index 0 creates
unnecessary atomics and contention.

### Generated thermodynamics

```bash
# Regenerate committed source and manifest
uv run python tools/regenerate_thermodynamics.py

# Preview without writing
uv run python tools/regenerate_thermodynamics.py --dry-run

# Drift check (the same command the Thermodynamics workflow runs)
uv run python tools/check_thermodynamics_generated.py --verbose
```

Treat the regenerator and checker as a paired command surface. Do not
hand-edit generated thermodynamics source.

### Capability configuration corpus

```bash
# Rewrite tests/_fixtures/capability_corpus from the demo configurations
uv run python tools/build_capability_corpus.py

# Exit 1 when the committed corpus no longer matches the demos
uv run python tools/build_capability_corpus.py --check
```

Walks `examples/{fem,fft,pf}/demos/**` for YAML files (git-ignored files are
skipped), validates each one through its app's current loader and writes the
manifest, golden subset, recognition oracle and resource-path inventory that
the capability tests read. Every path written is repository-relative. Run it
after adding, removing or editing a demo configuration, then update the
per-app entry counts pinned in `apps/tifem/tests/capabilities/test_documents.py`,
`apps/tifft/tests/capabilities/test_documents.py` and
`libs/nw-capabilities/tests/conformance/test_three_app_x4_1.py`. Do not
hand-edit the corpus.

### Explicit time-step constants

```bash
uv run python tools/element_cfl_scan.py --worst 3 --json /tmp/cfl_scan.json
```

Eigen-scans tifem's HEX8 (1-point and 2x2x2), HEX20, TET4 and TET10 elements
over distorted shapes and aspect ratios and checks the constants of
`tifem.Sim_managers.strategies.explicit_dynamic`: the damage CFL constant `C`
of `dt_damage = cfl · η h² / (2 C b²)` (`_DAMAGE_CFL_C_BY_NVERTS`) and the HEX20
P-wave length factor, and reports the damage reaction factor `ρ_reac = λ_max(M⁻¹ M_reac)`
that scales the reaction tangent in the forward-Euler step limit
(`_DAMAGE_REACTION_RHO_BY_NVERTS`, held above the scan's worst value by a unit test). It exits 1 when a constant does not cover its scan; run it
after changing an element's shape functions, quadrature, lumping or the length
`h` the strategy measures.

### Demo verification across two hosts

`tools/demo_vv.py` runs the demos of a lane, writes a digest of every output
file (`digest.json`, schema `nw-demo-vv-digest/1`), and compares the digests of
two hosts (a CUDA x64 run and a macOS arm64 CPU run) with per-demo tolerance
classes.

```bash
uv run python tools/demo_vv.py list
uv run python tools/demo_vv.py run --lane vv_s --host arm64 --out results/demo_vv_arm64/vv_s
uv run python tools/demo_vv.py compare --a <cuda digest.json ...> --b <arm64 digest.json ...> --out results/demo_vv_compare.json
```

| Subcommand | Meaning |
|---|---|
| `list` | Lanes, runs per host and estimated wall time |
| `run --lane L --host H --out DIR` | Run one lane (or `all`) and digest the outputs; `--only SUBSTR` selects runs, `--dry` lists them |
| `compare --a ... --b ...` | Compare two digest sets and re-evaluate the per-demo checks; exit 1 on any failure |
| `stage-meshes` | Pack the FEM meshes the lanes need into one archive |

## Profiling

### Capture a Taichi kernel trace

```bash
uv run python tools/profile_taichi_demo.py       --demo 13       --steps 2       --backend cpu       --out /tmp/demo13.stdout
```

### Aggregate traces

```bash
uv run python tools/aggregate_taichi_profile.py       /tmp/demo13.stdout       --csv /tmp/demo13.csv       --md /tmp/demo13.md
```

### Attribute dot-product hot paths

```bash
TISOLVERS_DOT_TRACE=1     uv run python tools/attribute_dot_calls.py       --demo 13       --steps 2       --out /tmp/demo13-dot-attribution.md
```

### Analyze solver diagnostics

```bash
uv run python tools/analyze_conv.py       results/solver_iteration_diagnostics.csv
```

`analyze_conv.py` currently emits a human-readable report only. Before it is
treated as a stable command, define and document the input CSV schema and add
JSON/CSV summary output.

### Taichi IR diagnostics

`tools/ti_diagnostics` captures a Taichi `print_ir` dump and scans it for two
Taichi 1.7.4 compiler defects: stores whose value shape differs from the slot,
and offloaded temporaries that are not aligned to their element size.

```bash
uv run python -m tools.ti_diagnostics capture DUMP -- CMD [ARG ...]
uv run python -m tools.ti_diagnostics stores DUMP
uv run python -m tools.ti_diagnostics offload DUMP
uv run python -m tools.ti_diagnostics witness all
```

The options of each subcommand are in `tools/ti_diagnostics/README.md`.

## Administration

Branch protection and tagging are maintainer operations done in the repository
settings; this repository ships no script for them.
