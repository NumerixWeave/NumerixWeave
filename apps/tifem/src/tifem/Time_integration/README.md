# Time_integration Module

Time integration schemes for dynamic and transient simulations.

## Overview

This module provides time stepping algorithms:
- **Explicit_Newmark.py** - Explicit Newmark-beta scheme (central difference)
- **integrators.py** - Generalized time integrators (Newmark, HHT-α, Generalized-α)
- **adaptive.py** - Adaptive time stepping with PI controller
- **subcycling.py** - Multi-rate time integration for coupled physics

## Time Integration Schemes

### Explicit Methods (CFL-limited)
- **Central Difference** - β=0, γ=0.5
- **Explicit Newmark** - β=0, configurable γ for damping

### Implicit Methods (Unconditionally stable)
- **Newmark Average Acceleration** - β=1/4, γ=1/2
- **Newmark Linear Acceleration** - β=1/6, γ=1/2
- **HHT-α** - Numerical damping via α parameter
- **Generalized-α** - Spectral radius control via ρ∞

## Usage

```python
from tifem.Time_integration import ExplicitNewmark
from tifem.Time_integration.adaptive import AdaptiveTimeController

# Explicit dynamics
integrator = ExplicitNewmark(dt=1e-7, gamma=0.5)

# Adaptive time stepping
controller = AdaptiveTimeController(
    dt_min=1e-12,
    dt_max=1e-6,
    tolerance=1e-4
)
```

## Adaptive Time Stepping

The PI controller-based adaptive scheme supports:
- **Error-based** - Local truncation error control
- **Iteration-based** - Newton iteration count targeting
- **Physics-based** - Damage/plastic strain increment limits
- **Hybrid** - Combination of multiple indicators

Key parameters:
- `safety_factor` - Conservative scaling (default 0.9)
- `growth_factor` - Maximum dt increase per step
- `shrink_factor` - Minimum dt decrease per step

## Subcycling

Multi-rate integration for coupled physics:
- Mechanical field: every step (frequency=1)
- Thermal field: every N steps (e.g., frequency=10)
- Phase-field: every M steps (e.g., frequency=100)

```python
from tifem.Time_integration.subcycling import SubcyclingManager

subcycling = SubcyclingManager(
    displacement_frequency=1,
    temperature_frequency=10,
    phase_field_frequency=100
)
```

## Stability Criteria

| Scheme | Stability | Order | Damping |
|--------|-----------|-------|---------|
| Central Difference | Conditional (CFL) | 2 | None |
| Newmark Average | Unconditional | 2 | None |
| HHT-α | Unconditional | 2 | Controllable |
| Generalized-α | Unconditional | 2 | Spectral |

## See Also

- `tifem.Sim_managers` - Simulation orchestration
