# nw-flowtrace

`nw-flowtrace` provides evidence-aware execution-flow tracing for
NumerixWeave configuration-driven workflows.

It combines:

- static Python AST analysis;
- optional external call-graph JSON;
- optional Jarvis static call graphs;
- optional runtime inspection;
- configuration-aware specialization;
- HTML and JSON rendering with evidence metadata.

The member was imported from a private predecessor repository. Provenance is
recorded in
[`FROZEN_UPSTREAM.md`](https://github.com/NumerixWeave/NumerixWeave/blob/main/libs/nw-flowtrace/FROZEN_UPSTREAM.md). It is now maintained in this
monorepo.

## Python API

```python
from pathlib import Path

from nw_flowtrace import FlowTracePipeline, RunOptions, TraceMode

options = RunOptions(
    repo=Path("."),
    config=Path("examples/fem/demos/10_qs_tl_powerlaw_plastic/config.yaml"),
    mode=TraceMode.STATIC,
    static_backend="ast",
    output_html=Path("flow_trace.html"),
    output_json=Path("flow_trace.json"),
)

flow = FlowTracePipeline(options).run()
print(len(flow.nodes), len(flow.edges))
```

The supported package-level exports are:

- `FlowTracePipeline`
- `RunOptions`
- `TraceMode`

## CLI

```bash
uv run --package nw-flowtrace python -m nw_flowtrace       --repo .       --config examples/fem/demos/10_qs_tl_powerlaw_plastic/config.yaml       --mode static       --static-backend ast       --output-html flow_trace.html       --output-json flow_trace.json
```

`--repo` and `--config` are required.

## Jarvis backend

Install the package-local Jarvis integration:

```bash
bash libs/nw-flowtrace/scripts/install_jarvis.sh
```

Then run:

```bash
uv run --package nw-flowtrace python -m nw_flowtrace       --repo .       --config examples/fem/demos/10_qs_tl_powerlaw_plastic/config.yaml       --entry examples/fem/demos/10_qs_tl_powerlaw_plastic/run.py       --mode static       --static-backend jarvis
```

The installer writes command templates under
`$XDG_DATA_HOME/nw_flowtrace/jarvis/`, which the CLI discovers
automatically. Pass `--jarvis-command` to override the template.

## tifem integration

`nw-flowtrace` is a workspace member and is not published to PyPI; no `nw-tifem`
extra installs it. The capability preview in `nw-tifem` imports it when it is
present in a source checkout and uses static mode only. Runtime and hybrid inspection remain explicit
operations because they import and instantiate the target simulation stack.

## Documentation

See [`docs/libs/nw-flowtrace/`](https://github.com/NumerixWeave/NumerixWeave/tree/main/docs/libs/nw-flowtrace/).
