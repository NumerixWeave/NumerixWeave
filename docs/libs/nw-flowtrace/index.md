# nw-flowtrace

<img src="assets/logo.webp" alt="nw-flowtrace logo" class="nw-pkg-logo">

`nw-flowtrace` builds an execution-flow model from repository source,
configuration facts, and optional runtime evidence.

## Modes

| Mode | Inputs | Behavior |
|---|---|---|
| `static` | source plus configuration | Builds a static graph and specializes the configured workflow |
| `inspect` | runtime object graph plus minimal AST metadata | Imports and inspects the target workflow |
| `hybrid` | static graph, configuration, and runtime inspection | Merges all available evidence; runtime failure degrades to static results |

## Static backends

| Backend | Setup | Notes |
|---|---|---|
| `ast` | none beyond the package | Default, deterministic source analysis |
| `external-json` | caller-supplied graph | Imports a precomputed graph |
| `jarvis` | package-local Jarvis installer | Runs or loads a Jarvis graph and optionally enriches it with AST source locations |

## Outputs

The pipeline returns a `FlowTrace` containing:

- trace nodes and directed edges;
- configuration decisions;
- evidence tags;
- optional runtime events and object information;
- the normalized static graph;
- run metadata.

It can also write:

- a self-contained HTML trace;
- JSON suitable for later rendering or review.

## Evidence model

Edges and nodes record where they came from, including AST analysis, Jarvis
or external graphs, runtime calls/objects, configuration selection,
source-derived routing, and unresolved/manual hints.

## Boundary

`nw-flowtrace` observes and explains simulation orchestration. It does not
own simulation configuration schemas, scientific kernels, solvers, or GUI
state. Its consumer in this repository is the capability preview of `nw-tifem`
(`apps/tifem/src/tifem/capabilities/support/flowtrace.py`).
