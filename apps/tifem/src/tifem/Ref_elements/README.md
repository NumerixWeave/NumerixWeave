# Ref_elements Module

Reference element definitions with shape functions and Gauss quadrature.

## Overview

This module provides isoparametric reference elements:
- **HEX8.py** - 8-node hexahedron (trilinear)
- **HEX20.py** - 20-node hexahedron (triquadratic serendipity)
- **Tet4.py** - 4-node tetrahedron (linear)
- **Tet10.py** - 10-node tetrahedron (quadratic)

## Key Features

### Shape Functions
- Nodal shape functions N(ξ, η, ζ)
- Shape function derivatives ∂N/∂ξ, ∂N/∂η, ∂N/∂ζ
- Evaluated at Gauss points

### Gauss Quadrature
- Integration points in reference coordinates
- Quadrature weights
- Full and reduced integration options

## Element Properties

| Element | Nodes | Gauss Points | Order |
|---------|-------|--------------|-------|
| HEX8 | 8 | 8 (2×2×2) | Linear |
| HEX20 | 20 | 27 (3×3×3) | Quadratic |
| Tet4 | 4 | 1 or 4 | Linear |
| Tet10 | 10 | 4 or 5 | Quadratic |

## Usage

```python
from tifem.Ref_elements import HEX8

# Get reference element
ref_elem = HEX8()

# Access shape functions at Gauss points
for gp in range(ref_elem.n_gauss):
    N = ref_elem.shape_functions[gp]      # Shape functions
    dN = ref_elem.shape_derivatives[gp]   # Derivatives
    w = ref_elem.weights[gp]              # Quadrature weight
```

## Coordinate Systems

Reference element coordinates:
- **Hexahedra**: ξ, η, ζ ∈ [-1, 1]
- **Tetrahedra**: ξ, η, ζ ∈ [0, 1], ξ + η + ζ ≤ 1

## Mathematical Background

The Jacobian matrix maps reference to physical coordinates:

```
J = ∂x/∂ξ = Σ (∂N_k/∂ξ) * X_k
```

Shape function derivatives in physical space:

```
∂N/∂x = (∂N/∂ξ) * J^(-1)
```

## See Also

- `tifem.Elements` - Element formulations using these references
