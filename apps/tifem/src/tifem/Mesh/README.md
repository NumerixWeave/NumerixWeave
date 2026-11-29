# Mesh Module

Mesh generation, loading, and domain management for finite element simulations.

## Overview

This module provides mesh handling capabilities:
- **Mesh_base.py** - Base mesh class with I/O for Gmsh, VTK, Abaqus formats
- **DomainManager.py** - Multi-domain mesh management for composite simulations
- **Mesh_scripts/** - Mesh generators:
  - `Mesh_class_RVE.py` - Representative Volume Element (RVE) mesh generator
  - `Mesh_class_cylinder.py` - Cylindrical geometry mesh generator

## Key Features

### Mesh Base Class
- Load meshes from `.msh` (Gmsh), `.vtk`, `.inp` (Abaqus) formats
- Extract physical groups for boundary condition application
- Node and element connectivity management
- Coordinate transformations

### Domain Manager
- Multi-domain simulations (e.g., matrix + fibers)
- Per-element-type connectivity (supports mixed meshes: hex8+hex20, tet4+tet10)
- Domain-specific material assignment
- Branch-free GPU kernel dispatch via domain partitioning
- Compact DOF maps for partial nodal fields
- See `DomainManager_Guide.md` for detailed usage

## Usage

```python
from tifem.Mesh import MeshClass_base
from tifem.Mesh.DomainManager import DomainManager

# Load mesh from file
mesh = MeshClass_base(mesh_file="geometry.msh")

# Access mesh data
nodes = mesh.XYZnp
conn_per_type = mesh.get_connectivity_per_type()  # {etype_id: (n_elems, nverts)}
centroids = mesh.compute_centroids()

# Build DomainManager for heterogeneous physics
mat_id = np.zeros(mesh.NELM, dtype=np.int32)
phys_id = np.full(mesh.NELM, DomainManager.PHYS_ELASTIC, dtype=np.int32)
dm = mesh.build_domain_manager(mat_id, phys_id)

# Kernel scheduling over domains
for domain in dm.domains:
    conn = dm.get_domain_conn(domain.did)  # (nelem, nverts_for_this_type)
    # dispatch kernel for domain.start..domain.end
```

## Supported Element Types

- **HEX8** - 8-node hexahedron
- **HEX20** - 20-node hexahedron (quadratic)
- **Tet4** - 4-node tetrahedron
- **Tet10** - 10-node tetrahedron (quadratic)

## See Also

- `DomainManager_README.md` - Multi-domain mesh management
- `DomainManager_Guide.md` - Step-by-step guide for domain setup
