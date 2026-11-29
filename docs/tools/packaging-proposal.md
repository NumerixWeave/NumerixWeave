# Packaging proposal for workspace tools

## Recommendation

Create one **internal, non-published** tools distribution:

```text
tools/numerixweave-devtools/
├── pyproject.toml
├── src/nw_devtools/
│   ├── cli.py
│   ├── commands/
│   │   ├── docs.py
│   │   ├── demos.py
│   │   ├── mesh.py
│   │   ├── config.py
│   │   ├── profile.py
│   │   ├── repo.py
│   │   └── codegen.py
│   └── profiling/
│       ├── taichi_trace.py
│       ├── aggregate.py
│       └── compile_monitor.py
└── tests/
```

Distribution name: `numerixweave-devtools`  
Import name: `nw_devtools`  
Console command: `nw`

Do **not** place this package under `libs/`. Tools are allowed to inspect and
invoke applications, while `libs/` are pure dependency leaves. The tools
package is a fourth repository tier with no runtime edge into scientific
packages.

## Proposed command tree

```text
nw
├── docs
│   ├── build
│   ├── serve
│   └── pdf
├── demos
│   ├── list
│   └── run
├── mesh
│   ├── generate-fem
│   └── refine-hex
├── config
│   └── migrate-tipf
├── profile
│   ├── demo
│   ├── aggregate
│   ├── dot-attribution
│   ├── convergence
│   └── compile
├── repo
│   └── check-dependencies
└── codegen
    └── thermodynamics
        ├── regenerate
        └── check
```

Package-owned diagnostics stay package-owned:

```text
python -m tipf.debug ...
```

Privileged operations stay outside the normal command tree:

- branch-protection mutation;
- remote publication.

## Migration matrix

| Current path | Proposed command | Package? |
|---|---|---:|
| `tools/build_docs.sh` | `nw docs build` | yes, thin wrapper first |
| `tools/build_docs_pdf.py` | `nw docs pdf` | yes |
| `tools/run_all_demos.py` | `nw demos list/run` | yes |
| `tools/gen_fem_meshes.py` | `nw mesh generate-fem` | yes |
| `tools/refine_hex_inp.py` | `nw mesh refine-hex` | yes |
| `tools/migrate_tipf_case.py` | `nw config migrate-tipf` | yes |
| `tools/profile_taichi_demo.py` | `nw profile demo` | yes |
| `tools/aggregate_taichi_profile.py` | `nw profile aggregate` | yes |
| `tools/attribute_dot_calls.py` | `nw profile dot-attribution` | yes |
| `tools/analyze_conv.py` | `nw profile convergence` | after schema cleanup |
| `tools/check_dependency_graph.py` | `nw repo check-dependencies` | yes |
| `tools/regenerate_thermodynamics.py` | `nw codegen thermodynamics regenerate` | yes |
| `tools/check_thermodynamics_generated.py` | `nw codegen thermodynamics check` | yes |
| `tools/ti_sample.sh` | no alias | platform-specific probe |
| evidence probes (`probe_*.py`) | `nw diagnose list/run` metadata launcher only | do not package implementations |

## Dependency policy

The CLI core should use the standard library. Subcommands import optional
stacks lazily and report a concrete install command when unavailable.

Example:

```text
nw mesh generate-fem
  -> requires gmsh + meshio
  -> error: install the tifem mesh environment before retrying
```

Avoid a tools package whose core installation pulls Taichi, Torch, VTK,
Quarto, gmsh, and Pandoc into every checkout. Humans already
invented dependency resolution; there is no need to turn it into performance
art.

## Command metadata

Register each command with machine-readable properties:

```python
CommandSpec(
    name="mesh.generate-fem",
    mutates_repo=True,
    ci_safe=False,
    dependencies=("gmsh", "meshio", "yaml"),
    output_formats=("text", "json"),
    owner="tifem",
)
```

This enables:

- `nw commands --json`;
- automatic documentation generation;
- explicit mutation warnings;
- smoke tests for every registered command;
- shell completion;
- future GUI integration without scraping help text.

## Exit codes

Standardize:

| Code | Meaning |
|---:|---|
| `0` | command completed and requested check passed |
| `1` | domain check failed or simulation/tool result is unsuccessful |
| `2` | invalid arguments or malformed input |
| `3` | missing optional infrastructure or dependency |
| `4` | refused destructive/privileged operation |

Existing script paths should remain as thin wrappers for at least one minor
release. They can emit a deprecation notice once the `nw` command is stable.

## Implementation phases

### Phase 1 — catalog and wrappers

- Add `tools/README.md` and the docs in this suite.
- Add the `nw` dispatcher.
- Call existing script `main()` functions.
- Preserve all current paths.
- Add command metadata and smoke tests.

### Phase 2 — extract reusable cores

- Move profiler parsing and compile monitoring into importable modules.
- Replace `importlib.util.spec_from_file_location` imports between loose
  scripts with normal package imports.
- Introduce shared repository-root and process-running helpers.

### Phase 3 — schemas and machine output

- Define diagnostics CSV/JSON schemas.
- Add `--json` consistently.
- Add dry-run and mutation summaries.
- Generate command-reference tables from `CommandSpec`.

### Phase 4 — retire wrappers selectively

Retire only scripts whose command compatibility is covered and whose users
have a documented migration path.
