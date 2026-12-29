# Demo 12 variant: elastic front probe

This nested variant strips demo 12 down to the minimum ingredients needed to
check one question:

> Does the impacted-face stopping condition launch a physically reasonable
> elastic wave into the bar, or does the response stall at the first interior
> layer?

## What changed relative to the parent demo

- material is **pure Elastic** (`type: Elastic`)
- **no plasticity**, **no thermal coupling**, **no phase field**
- same `impact_bar.inp` mesh and same launch speed (`-200 m/s`)
- much shorter wall-stop window (`2.0e-7 s`) to create a sharp elastic pulse
- short total simulation window (`1.2e-6 s`) focused on the front-launch regime
- much finer output cadence (`1.0e-7 s`) so the front is actually observable
- f64 backend for cleaner diagnostics

## Run it

From the repo root:

```bash
uv run python examples/fem/demos/12_expdyn_tl_jc_coupled_pff/variants/elastic_front_probe/run.py
```

Or from inside this folder:

```bash
uv run python run.py
```

Full-integration comparison run (diagnostic alias `hex8_full`):

```bash
uv run python examples/fem/demos/12_expdyn_tl_jc_coupled_pff/variants/elastic_front_probe/run.py \
  examples/fem/demos/12_expdyn_tl_jc_coupled_pff/variants/elastic_front_probe/config_full_integration.yaml
```

Low-CFL reruns (diagnostic step-sensitivity check):

```bash
uv run python examples/fem/demos/12_expdyn_tl_jc_coupled_pff/variants/elastic_front_probe/run.py \
  examples/fem/demos/12_expdyn_tl_jc_coupled_pff/variants/elastic_front_probe/config_low_cfl.yaml

uv run python examples/fem/demos/12_expdyn_tl_jc_coupled_pff/variants/elastic_front_probe/run.py \
  examples/fem/demos/12_expdyn_tl_jc_coupled_pff/variants/elastic_front_probe/config_full_integration_low_cfl.yaml
```

Outputs are written under the parent demo's results tree:

- `examples/fem/demos/12_expdyn_tl_jc_coupled_pff/results/elastic_front_probe/`
- `examples/fem/demos/12_expdyn_tl_jc_coupled_pff/results/elastic_front_probe_hex8_full/`
- `examples/fem/demos/12_expdyn_tl_jc_coupled_pff/results/elastic_front_probe_low_cfl/`
- `examples/fem/demos/12_expdyn_tl_jc_coupled_pff/results/elastic_front_probe_hex8_full_low_cfl/`

## Inspect the first few layers

After the run, inspect the first layers from the impact face:

```bash
uv run python examples/fem/demos/12_expdyn_tl_jc_coupled_pff/variants/elastic_front_probe/inspect_layer_response.py
```

This reports, for the first few z-layers:

- first-arrival time inferred from the mean nodal velocity on that layer
- expected arrival time based on the theoretical elastic longitudinal speed
- the ratio between observed and expected arrival
- early-step layer-mean velocity traces

If the first interior layers still respond absurdly slowly in this pure-elastic
variant, the problem is almost certainly in the boundary-condition / explicit
propagation path rather than in Johnson-Cook plasticity or the coupled
phase-field model.
