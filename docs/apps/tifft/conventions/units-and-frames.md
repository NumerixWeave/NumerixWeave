# tifft Units, Frames, and Structured-Grid Conventions

`tifft` is unit-agnostic at the solver package level. Users must keep material,
grid, loading, and time units consistent in YAML.

## Grid

- `GridConfig` describes structured-grid dimensions and spacing.
- FFT and Green-operator paths expect grid-aligned phase/material fields.
- Output VTI is structured-grid output, not unstructured VTU.

## Loading

Macro strain loading uses `_VOIGT_INDICES`:

- `eps_xx`, `eps_yy`, `eps_zz`
- `eps_xy`, `eps_yz`, `eps_zx`

Shear entries are mirrored into symmetric tensor positions by the default
loading function.

## Precision

`optimization.ti_type` controls Taichi dtype. The manager asserts consistency
between optimization dtype, SimData default precision, and FFT backend through
`assert_precision_invariant`.
