# tipf API Stability

| Surface | Status |
|---|---|
| `SimConfig` canonical YAML shape | Stable for the current graduation cycle. New keys should be typed and documented here. |
| `ConfigLoader.load` and `load_sim_config` | Stable entry points for YAML/JSON loading. |
| `UnifiedSimManager` | Public runtime entry point, but constructor-only coupling seams may still grow. |
| `tipf.Models.registry` | Stable model-registration seam. |
| `tipf.debug` CLI | User-facing diagnostic surface; subcommand names should stay stable once documented. |
| PF-to-FFT handoff consumer config | Example-level consumer config, not `tipf.SimConfig`. |

Breaking changes to config keys should include migration notes and updated
examples under `examples/pf/`.

## Experimental

Experimental options are reachable from a config and covered by
config-to-manager tests, but have no admission-rule reference test and sit
outside the release gate; they may change or be removed in any minor release
without a deprecation period (`INV-EXP-*` in `INVARIANTS.md`). `SimConfig` accepts
the top-level `allow_experimental: true` opt-in that they require; a run that
uses one warns once and writes `run_metadata.json` to the run's output folder.

| Config path | Experimental part |
|---|---|
| — | tipf has no experimental config option today. |

Not under the opt-in, because the config does not choose it:

- **Metal back end** (`TI_BACKEND=metal`): f32 only, `solver.kind` in
  `explicit_fd` / `imex_fd`. The back end comes from the environment, not from
  the config, so a Metal run needs no `allow_experimental`; see
  [`docs/backend_support.md`](../../backend_support.md).
