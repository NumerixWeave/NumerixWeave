# tipf Architecture Overview

`tipf` follows the same manager/config/factory direction as the other app
members while keeping the phase-field math in phase-field-owned modules.

```mermaid
flowchart TD
  YAML["YAML or JSON config"] --> Loader["ConfigLoader.load"]
  Loader --> SimConfig["SimConfig validation"]
  SimConfig --> Manager["UnifiedSimManager"]
  Manager --> Registry["tipf.Models.registry"]
  Registry --> Model["Phase-field model"]
  Manager --> StrategyFactory["StrategyFactory"]
  StrategyFactory --> Strategy["explicit_fd / imex_fd / implicit_fd"]
  Manager --> Output["tiprpo output and handoff channels"]
  Strategy --> Output
```

## Assembly Ownership

| Layer | Ownership |
|---|---|
| `Sim_managers/config` | Strict Pydantic schema, loader, version gate. |
| `Sim_managers/factories` | Strategy and component assembly decisions. |
| `Sim_managers/strategies` | Time-step orchestration. |
| `Models` | Phase-field model contracts, registry, and concrete model classes. |
| `grid`, `stencils`, `bcs`, `initialization` | App-local phase-field discretization support. |
| `tiprpo` | Shared pre/post-processing and handoff readers/writers. |

## Import Boundary

The app may use libraries such as `tiprpo`, `ticonstit`, and `tisolvers`, but it
does not import from sibling apps. Cross-workflow handoff uses files and shared
library contracts, not production app-to-app imports.
