# Command line

## Minimal static trace

```bash
uv run --package nw-flowtrace python -m nw_flowtrace       --repo .       --config examples/fem/demos/10_qs_tl_powerlaw_plastic/config.yaml       --mode static       --static-backend ast
```

Default outputs are `flow_trace.html` and `flow_trace.json`.

## Runtime inspection

```bash
uv run --package nw-flowtrace python -m nw_flowtrace       --repo .       --config path/to/config.yaml       --mode inspect       --backend cpu
```

Runtime inspection imports and constructs the target stack. Use
`--no-initialize` to construct the manager without calling strategy
initialization.

## Hybrid mode

```bash
uv run --package nw-flowtrace python -m nw_flowtrace       --repo .       --config path/to/config.yaml       --mode hybrid       --static-backend ast
```

If runtime inspection fails, hybrid mode prints a warning, records the
exception in metadata, and preserves the static result.

## External JSON graph

```bash
uv run --package nw-flowtrace python -m nw_flowtrace       --repo .       --config path/to/config.yaml       --mode static       --static-backend external-json       --external-graph graph.json
```

## Jarvis

```bash
bash libs/nw-flowtrace/scripts/install_jarvis.sh

uv run --package nw-flowtrace python -m nw_flowtrace       --repo .       --config path/to/config.yaml       --entry path/to/run.py       --mode static       --static-backend jarvis
```

Useful Jarvis options:

| Option | Meaning |
|---|---|
| `--jarvis-command` | Explicit command template |
| `--jarvis-output` | Raw graph path |
| `--jarvis-entry-symbol` | Symbol passed to the command template |
| `--jarvis-package-root` | Import/package root |
| `--jarvis-workdir` | Raw output and log directory |
| `--jarvis-timeout` | Command timeout, default 600 seconds |
| `--jarvis-no-run` | Load an existing raw graph |
| `--jarvis-decy` | Use the dependency-tracing command template |
| `--jarvis-no-ast-enrich` | Preserve the graph without AST source enrichment |

## Output switches

- `--no-html`
- `--no-json`
- `--output-html PATH`
- `--output-json PATH`

## Runtime filtering

Repeat `--trace-prefix` to select runtime package prefixes. Repeat
`--extra-sys-path` to provide additional import roots.

## Programs without a tifem config

The CLI's flow template is tifem's `UnifiedSimManager` walk and its config
facts read tifem keys, so it cannot trace a program routed by environment
variables on a cluster deck. For those, a program-specific template reuses
the library's AST graph, node resolution, evidence model and renderer. Such
templates are not part of this repository or of the supported CLI. The
shipped CLI still uses the tifem-specific template in
`nw_flowtrace.specializer` and runtime initialization in
`nw_flowtrace.runtime_inspector`.
