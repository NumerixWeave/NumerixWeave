# tifem integration

`nw-flowtrace` is a workspace member that is not published, and no `nw-tifem`
extra installs it. The capability preview in `nw-tifem` imports it when it is
present in a source checkout; core FEM simulation never does.

## Supported path

The consumer is `tifem.capabilities.support.flowtrace`, which backs the
`analysis.flowtrace.preview` capability operation. It uses the package-level
API:

```python
from nw_flowtrace import FlowTracePipeline, RunOptions, TraceMode
```

The adapter runs static mode only (`TraceMode.STATIC` with the `ast` backend),
which does not execute the simulation and does not import Taichi. Runtime and
hybrid modes are available from the `nw_flowtrace` command line and Python API.

## Integration rules

1. A consumer must not import implementation modules from `nw_flowtrace`.
2. The adapter supplies repository and configuration paths explicitly.
3. Trace generation must write outside package source directories.
4. Runtime errors must be surfaced without discarding available static
   evidence.
5. Jarvis remains optional. The AST backend must continue to work without it.
6. A client should display evidence/confidence rather than presenting every
   inferred edge as equally certain.

## External graph providers

Jarvis is one static backend, not the trace data model. Additional providers
should normalize into `CallGraph`/`CallEdge` evidence rather than leaking
provider-specific objects into the consumer.
