# IOPost Module

Input/Output and post-processing for TiFEM simulations.

## Overview

This module provides I/O and post-processing capabilities:
- **AssembleVTU.py** - VTU file generation for ParaView visualization
- **Output.py** - Output management and scheduling
- **Output_New.py** - Enhanced output system
- **DamagePatterns.py** - Damage pattern analysis and extraction
- **DamageSeeder.py** - Initial damage seeding utilities
- **PFCZMSeeder.py** - Phase-field cohesive zone model seeding

## Key Features

### VTU Output
Generate VTK Unstructured Grid files for ParaView:
- Node-based fields (displacement, velocity)
- Cell-based fields (stress, strain, damage)
- Time series for animations

### Output Management
- Configurable output frequency
- Field selection
- Automatic file naming

### Damage Analysis
- Crack path extraction
- Damage pattern characterization
- Energy release rate computation

## Usage

```python
from tifem.IOPost import AssembleVTU, OutputManager

# Create output manager
output = OutputManager(
    output_dir="results/",
    fields=["displacement", "stress", "damage"],
    frequency=10  # Every 10 steps
)

# Write VTU file
AssembleVTU(
    mesh=mesh,
    node_fields={"displacement": u_field},
    cell_fields={"stress": stress_field, "damage": d_field},
    filename="result_001.vtu"
)
```

## Output Fields

| Field | Type | Description |
|-------|------|-------------|
| `displacement` | Node | Displacement vector |
| `velocity` | Node | Velocity vector |
| `stress` | Cell | Cauchy stress tensor |
| `strain` | Cell | Strain tensor |
| `damage` | Cell | Phase-field damage (0-1) |
| `plastic_strain` | Cell | Equivalent plastic strain |

## VTU File Structure

```xml
<VTKFile type="UnstructuredGrid">
  <UnstructuredGrid>
    <Piece>
      <Points>...</Points>
      <Cells>...</Cells>
      <PointData>
        <DataArray Name="displacement"/>
      </PointData>
      <CellData>
        <DataArray Name="stress"/>
        <DataArray Name="damage"/>
      </CellData>
    </Piece>
  </UnstructuredGrid>
</VTKFile>
```

## ParaView Integration

Output files can be opened directly in ParaView:
1. Load `.vtu` file or `.pvd` time series
2. Apply filters (Warp, Contour, Slice)
3. Create animations

## See Also

- `tifem.Sim_managers` - Simulation output integration
- `tifem-to-vtu` - supported FastDump-to-ParaView conversion command
