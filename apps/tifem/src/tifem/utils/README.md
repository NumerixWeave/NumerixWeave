# utils Module

Utility functions for TiFEM simulations.

## Overview

This module provides various utilities:
- **math_utils.py** - Mathematical helper functions
- **io_utils.py** - File I/O utilities
- **sympy_utils.py** - Symbolic computation helpers
- **common.py** - Common utilities and constants
- **misc.py** - Miscellaneous utilities
- **visualization.py** - Visualization helpers (placeholder)
- **sync_audit.py** - Synchronization auditing utilities
- **test_Gm.py** - Shear modulus testing utilities

Damage pre-seeding (Gaussian blobs and PF-CZM analytic crack patterns) now
lives in :mod:`tiprpo.pre.damage_seeding` so it can be shared with tifft.

## Categories

### Mathematical Utilities
```python
from tifem.utils.math_utils import norm, dot, cross
```

### I/O Utilities
```python
from tifem.utils.io_utils import load_yaml, save_results
```

### Symbolic Computation
```python
from tifem.utils.sympy_utils import derive_shape_functions
```
Used for verification and derivation of element formulations.

### Phase-Field Damage Pre-Seeding

Pre-seeding the phase-field damage variable (Gaussian blobs, analytic
crack patterns + FFT PF-CZM equilibrium solver) lives in
:mod:`tiprpo.pre.damage_seeding`:

```python
from tiprpo.pre.damage_seeding import (
    DamageSeeder,                  # Taichi Gaussian-blob seeder
    seed_damage_with_gaussians,    # one-shot Gaussian-blob wrapper
    PF_PatternSeeder,              # FFT PF-CZM pattern seeder
    DamagePatterns3D,              # penny / cylinder / curved-band shapes
)
```

## Usage

```python
from tifem.utils import math_utils

# Vector operations
v1 = ti.Vector([1.0, 0.0, 0.0])
v2 = ti.Vector([0.0, 1.0, 0.0])
result = math_utils.cross(v1, v2)
```

## See Also

- `tifem.IOPost` - Higher-level output management
