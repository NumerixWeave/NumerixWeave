# Python API

## Package exports

```python
from nw_flowtrace import FlowTracePipeline, RunOptions, TraceMode
```

These are the supported package-level exports.

## TraceMode

```python
TraceMode.STATIC
TraceMode.INSPECT
TraceMode.HYBRID
```

Hybrid mode catches runtime-inspection failures, records the error in trace
metadata, and continues with static evidence.

## RunOptions

Required fields:

| Field | Type | Meaning |
|---|---|---|
| `repo` | `Path` | NumerixWeave repository root |
| `config` | `Path` | Configuration file to specialize |

Common options:

| Field | Default | Meaning |
|---|---|---|
| `mode` | `TraceMode.HYBRID` | Pipeline mode |
| `static_backend` | `"ast"` | `ast`, `external-json`, or `jarvis` |
| `entry` | `None` | Optional entrypoint used by external/Jarvis analysis |
| `output_html` | `None` | HTML destination |
| `output_json` | `None` | JSON destination |
| `backend` | `"cpu"` | Taichi backend for runtime inspection |
| `run_initialize` | `True` | Initialize the runtime strategy during inspection |
| `source_extractors` | `True` | Extract source routing maps |
| `trace_prefixes` | tifem/ticonstit/tiprpo/tisolvers | Runtime modules retained by the profiler |

Jarvis options include a command template, raw output path, package root,
entry symbol, work directory, timeout, run/no-run switch, and AST enrichment.

## FlowTracePipeline

```python
flow = FlowTracePipeline(options).run()
```

`run()`:

1. loads configuration facts;
2. extracts source routing facts;
3. builds the requested static graph;
4. optionally performs runtime inspection;
5. specializes the graph for the configuration;
6. writes requested HTML/JSON outputs;
7. returns the `FlowTrace`.

## Result model

The returned `FlowTrace` exposes:

```python
flow.nodes
flow.edges
flow.decisions
flow.runtime
flow.static_graph
flow.metadata
```

The detailed dataclasses in `nw_flowtrace.models` are intentionally
inspectable, but only the three package-level exports are currently promised
as the compact public import surface.
