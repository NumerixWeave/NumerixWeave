# FE_integrators Module

Finite element assembly and integration routines.

## Overview

This module provides element-level integration and assembly:
- **_pf_base.py** - Shared phase-field base class (`PFIntegratorBase`)
- **FE_integrator_Disp_PF.py** - `MechanicalPFIntegrator`: small-strain mechanics + phase-field
- **FE_integrator_Thermal.py** - `ThermalIntegrator`: heat transfer
- **FE_integrator_Vpf.py** - `ViscoplasticPFIntegrator`: viscoplastic phase-field (explicit dynamic)

## Architecture

```
PFIntegratorBase (_pf_base.py)
├── PF_R, PF_K, Mat_Vec_KPhi, Precon_KPhi  (shared PF kernels)
├── KPF_op, Get_stress, Get_strain          (shared PF functions)
│
├── MechanicalPFIntegrator (FE_integrator_Disp_PF.py)
│   └── Calc_Element_Stiffness, Calc_Inner_Force, Mat_Vec_Ku, Precon_Ku
│
└── ViscoplasticPFIntegrator (FE_integrator_Vpf.py)
    └── (PF-only, mechanical handled externally)

ThermalIntegrator (FE_integrator_Thermal.py)  [standalone]
```

## Status

**Note:** This module provides the GPU kernels. The `fe_operators` module wraps them in `FEOperatorBase` adapters (`MechanicalOperatorPartial`, `PhaseFieldOperatorPartial`, `ThermalOperatorPartial`) for use by nonlinear solvers.

## Usage

```python
from tifem.FE_integrators import MechanicalPFIntegrator

# Create integrator
integrator = MechanicalPFIntegrator(sim)

# Or use via fe_operators adapter (recommended)
from tifem.fe_operators import MechanicalOperatorPartial
op = MechanicalOperatorPartial(sim, integrator)
```

## See Also

- `tifem.fe_operators` - Unified FE operator pattern (adapters for these integrators)
- `tifem.Elements` - Element formulations
- `thirdparty/ticonstit` - Constitutive laws
