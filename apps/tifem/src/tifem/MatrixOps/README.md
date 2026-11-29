# MatrixOps Module

Tensor and matrix operations for finite element computations.

## Overview

This module provides optimized tensor operations:
- **small_ops.py** - Small tensor operations (Taichi `@ti.func`)
- **large_ops.py** - Large tensor operations (Taichi `@ti.kernel`)
- **utils.py** - Utility functions for tensor manipulation

## Operations

### Small Tensor Operations (`@ti.func`)
Inlined operations for element-level computations:
- Matrix multiplication (3×3, 6×6)
- Matrix inverse
- Determinant
- Voigt notation conversions
- Tensor contractions

### Large Tensor Operations (`@ti.kernel`)
Parallelized operations over fields:
- Field-wide matrix operations
- Reduction operations
- Scatter/gather

## Voigt Notation

Symmetric tensors stored in Voigt form:

```
[σ11, σ22, σ33, σ12, σ23, σ13]  (6 components)
```

Conversion functions:
- `tensor_to_voigt()` - 3×3 tensor → 6-vector
- `voigt_to_tensor()` - 6-vector → 3×3 tensor

## Usage

```python
from tifem.MatrixOps import small_ops

@ti.kernel
def compute_stress():
    for i in range(n_elements):
        # Small tensor ops are inlined
        F = compute_deformation_gradient(i)
        J = small_ops.det_3x3(F)
        F_inv = small_ops.inv_3x3(F)
```

## Performance Notes

- Small ops are `@ti.func` for inlining into kernels
- Large ops are `@ti.kernel` for parallel execution
- Avoid Python-level loops in hot paths

## See Also

- `tifem.Elements` - Uses these operations for kinematics
- `thirdparty/ticonstit` - Constitutive law tensor operations
