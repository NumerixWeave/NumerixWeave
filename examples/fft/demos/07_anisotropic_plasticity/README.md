# Two-phase anisotropic plasticity

Run from the repository root with the installed workspace environment:

```bash
uv run python examples/fft/demos/07_anisotropic_plasticity/run.py --output results/aniso_fft_demo
```

The driver generates eight voxels, configures two PowerLawSimp/Hill48 materials,
and runs the existing FFT manager on CPU/f64. Material 1 uses a fixed 0.37-radian
rotation about Z. Each domain has its own parameter data and history; orientation
is selected separately. The application rotates the material-frame law once.
The compact case follows the certified mixed-manager workflow in
`apps/tifft/tests/integration/aniso/test_anisotropic_manager_workflows.py`.

`config.yaml` uses consistent stress units and dimensionless tensor strain.
Raw constitutive Voigt order is `(xx, yy, zz, xy, xz, yz)`; `eps_xy: 0.007` is
**tensor** shear, not engineering shear. Omitting Behaviour lets the library
choose the registered associative anisotropic behaviour from the Hill criterion.
This example uses one orientation palette entry per material. It does not
exercise arbitrary per-voxel palette-row assignment.

The output contains `phases.npz`, manager field files, `committed.npz` and
`summary.json`. The script exits unsuccessfully unless the manager converges,
all fields are finite, plastic strain is nonzero, both material domains exist,
and mean strain agrees with the prescribed tensor within `1e-10`.
The reported mechanical residual must be below `1e-8`. These checks establish
workflow execution and kinematics. The accompanying regression also checks every
committed voxel against the existing independent full-tensor Hill reference and
rejects results that ignore Hill coefficients or the material rotation. It saves
`reference_checks.json` with measured errors and wrong-model separation. No
constitutive law or FFT solver is reimplemented in the example driver.

The example fixes CPU/f64 intentionally. It makes no claim for f32, arbitrary
GPU backends, generalized-GTN FFT integration, evolving texture, or all
phase-field combinations.
