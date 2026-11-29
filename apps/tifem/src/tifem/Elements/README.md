# Elements Module

Finite element formulations and kinematic operations for solid mechanics.

## Overview

This module provides element-level computations including:
- **Element_class_TL.py** - Total Lagrangian element formulation (class `Element`)
- **CohesiveElements.py** - Cohesive zone elements for fracture modeling
- **Kinematics.py** - Kinematic quantities (deformation gradient, strain tensors)
- **protocols.py** - Structural typing interface for element classes

## Key Concepts

### Formulations
- **Total Lagrangian (TL)**: All quantities computed with respect to reference configuration. Suitable for large deformation analysis.

### Computed Quantities
- Deformation gradient **F**
- Green-Lagrange strain **E** = 0.5(F^T F - I)
- B-matrix (strain-displacement matrix)
- Internal force vectors
- Tangent stiffness contributions

## Usage

```python
from tifem.Elements.Element_class_TL import Element

element = Element(ref_element)
```

## Mathematical Notes

### Scalar Field Gradient Calculation

**Nomenclature**:

$\xi = [\xi,\etz,\zeta]^T$ : The coordinate vector in the reference (master) element space.

$x = [x,y,z]^T$ : The coordinate vector in the physical (global) space.

$X$: The nodal coordinate matrix of shape [nverts,3], where $X$[k,i] is the i-th coordinate of node k. (*Nodes_xyz*)

$N(\xi)$​ : The vector of shape functions evaluated at the reference coordinates $\xi$, shape [nverts × 1]. (*SF*)

$D_{\xi}$ : The matrix of shape function derivatives (*SF_diff*) with respect to reference coordinates, shape [nverts,3]. 

$D_{\xi}[k,j]=\frac{\partial N_k}{\partial \xi_j}$

J: The Jacobian matrix of the coordinate transformation, shape [3×3].

    $J=\frac{\partial x_i}{\partial \xi_j}=\frac{\partial}{\partial \xi_j}\left(\sum_k N_k(\xi)X_{ki}\right)=\sum_{k=1}^{nverts}\frac{\partial N_k}{\partial \xi_j}X_{ki}$

$D_x$ : The matrix of shape function derivatives with respect to physical coordinates, shape [nverts × 3].(*dN_dxyz*)

    $D_x[k,i]=\frac{\partial N_k}{\partial x_i}$

$\phi$ : A A column vector of the scalar field defined on the nodes, shape [nverts × 1]. (*nodal_value*)

$\nabla \phi$: The  gradient vector of the scalar field in physical space, shape [3×1].

**Derivation**:

- Since $J$ is defined by:

$$
\sum_{k=1}^{nverts}\frac{\partial N_k}{\partial \xi_j}X_{ki}
$$

- we can write it in matrix form as:

$$
J=X^TD_{\xi}    
$$

```python
J = Nodes_xyz.transpose() @ SF_diff
```

where $X$ is the nodal coordinate matrix and $D_{\xi}$ is the matrix of shape function derivatives with respect to reference coordinates.
that means that each column of $X$ is multiplied by the corresponding column of $D_{\xi}$. so we sum over nodes(k) for each coordinate.

- To get the transformation of the shape function derivatives from reference to physical coordinates, we use the chain rule:

$$
\left [\frac{\partial N_k}{\partial x} \quad \frac{\partial N_k}{\partial y} \quad \frac{\partial N_k}{\partial z} \right ] = \left [\frac{\partial N_k}{\partial \xi} \quad \frac{\partial N_k}{\partial \eta} \quad \frac{\partial N_k}{\partial \zeta} \right ]J^{-1}
$$
which can be written in matrix form as:
$$
D_x = D_{\xi}J^{-1}
$$

```python
dn_dxyz = SF_diff @ J.inv()
```

- the nodal values $\phi$ are interpolated to the gauss point using:

$$
\phi(x)=\sum_{k=1}^{nverts}N_k(x)\phi_k
$$

```python
SFs@Nodal_values
```

- The gradient of the scalar field in physical space is then given by:

$$
\frac{\partial \phi}{\partial x_i} = \frac{\partial}{\partial x_i}\left(\sum_{k=1}^{nverts}N_k(x)\phi_k\right) = \sum_{k=1}^{nverts}\frac{\partial N_k}{\partial x_i}\phi_k
$$

or:

$$
\nabla \phi = \begin{bmatrix}
\partial \phi / \partial x \\
\partial \phi / \partial y \\
\partial \phi / \partial z \\
\end{bmatrix}=
\begin{bmatrix}
\sum_{k=1}^{nverts} (\partial N_k / \partial x) \phi_k \\
\sum_{k=1}^{nverts} (\partial N_k / \partial y) \phi_k \\
\sum_{k=1}^{nverts} (\partial N_k / \partial z) \phi_k
\end{bmatrix}
$$

Which amounts to the matrix multiplication:

$$
\nabla \phi = D_x^T \phi
$$
```python
grad = dn_dxyz.transpose() @ nodal_value
```

- **To verify**

$\phi$ is :
$$
\boldsymbol{\phi}_{nodal} = \begin{bmatrix} \phi_1 \\ \phi_2 \\ \vdots \\ \phi_{nverts} \end{bmatrix}
$$

and $D_x$ is:
$$
\mathbf{D}x =
\begin{bmatrix}
\frac{\partial N_1}{\partial x} & \frac{\partial N_1}{\partial y} & \frac{\partial N_1}{\partial z} \\
\frac{\partial N_2}{\partial x} & \frac{\partial N_2}{\partial y} & \frac{\partial N_2}{\partial z} \\
\vdots & \vdots & \vdots \\
\frac{\partial N{n_{verts}}}{\partial x} & \frac{\partial N_{n_{verts}}}{\partial y} & \frac{\partial N_{n_{verts}}}{\partial z}
\end{bmatrix}
$$

To calculate $\frac{\partial \phi}{\partial x}$ we need to sum all components of $\frac{\partial N_k}{\partial x}$ multiplied by the nodal values $\phi_k$. For that to happen $D_x$ should have all the $\frac{\partial N_k}{\partial x}$ in the first row, all the $\frac{\partial N_k}{\partial y}$ in the second row and all the $\frac{\partial N_k}{\partial z}$ in the third row.

This is exactly what we get by taking the transpose of $D_x$:


$$
\mathbf{D_x}^T = \begin{bmatrix}
\frac{\partial N_1}{\partial x} & \frac{\partial N_2}{\partial x} & \dots & \frac{\partial N_{n_{verts}}}{\partial x} \\
\frac{\partial N_1}{\partial y} & \frac{\partial N_2}{\partial y} & \dots & \frac{\partial N_{n_{verts}}}{\partial y} \\
\frac{\partial N_1}{\partial z} & \frac{\partial N_2}{\partial z} & \dots & \frac{\partial N_{n_{verts}}}{\partial z}
\end{bmatrix}
$$