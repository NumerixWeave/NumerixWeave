# tipf Units and Frames

`tipf` examples keep physical values in the same units as the migrated phase
field cases. The schema validates shape and positivity, not dimensional
consistency.

| Quantity | Config key | Convention |
|---|---|---|
| Domain length | `grid.physical_domain` | Physical extent per active axis. |
| Voxel spacing | `grid.space_step` | Uniform spacing in every active axis. |
| Time step | `time.dt` | Simulation time increment. |
| Interface energy | `materials.interactions.<pair>.interface_energy` | Pair interface energy in the model's nondimensionalization. |
| Mobility | `materials.interactions.<pair>.mobility` | Pair phase-field mobility. |
| Diffusion | `materials.phase_species.<phase_species>.diffusion` | Species diffusion coefficient in a phase. |
| Slope | `materials.phase_species.<phase_species>.slope` | Linearized liquidus/solidus slope, sign follows legacy convention. |

PF-to-FFT handoff files are array-indexed in voxel coordinates. Downstream
consumer configs provide their own physical spacing, material labels, and
loading frames.
