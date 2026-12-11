# Anisotropic FEM assembly probes

This demo builds one unit-cube HEX8 through the real `UnifiedSimManager`
component factories, imposes an affine nodal displacement and executes the
production mechanical assembly/history path. It is **an assembly probe**, not a
completed quasi-static equilibrium solve or explicit dynamics trajectory. No
return map, criterion, local solver or algorithmic tangent is implemented here.

`config.yaml` is a manifest of three probe cards. `run.py` turns the selected card
into a real `SimConfig` and generates its mesh in the requested output directory.
Run each case in a separate process; fields are created before assembly kernels.
`--output` defaults to `results/<case>/` next to `run.py`:

```bash
uv run python examples/fem/demos/24_anisotropic_plasticity/run.py --case legacy_control --output /tmp/fem_legacy_control
uv run python examples/fem/demos/24_anisotropic_plasticity/run.py --case finite_strain --output /tmp/fem_finite_strain
uv run python examples/fem/demos/24_anisotropic_plasticity/run.py --case generalized_gtn --output /tmp/fem_generalized_gtn
```

Use a repository checkout with the FEM mesh extra and test/reference dependencies
installed. All cases explicitly select CPU/f64, fast_math=False and disabled
CFG/advanced optimization, matching the bounded finite-strain/generalized-GTN
source-tested recipe. Compiler work can be substantial; no subprocess timeout is
imposed. The synthetic material constants use MPa consistently; the probes are
verification data, not calibrated engineering recommendations.

| Case | Executed path | Independent checks and limits |
|---|---|---|
| `legacy_control` | Existing small-strain `EVP_Uni`, below yield | Closed Hooke stress and nodal force, zero plastic history. It does not demonstrate anisotropic small-strain FEM integration. |
| `finite_strain` | `HyperElastic.model: log_strain_associative`, registered `HenckyAssociativePlasticity`, material-frame Hill48 and external orientation | Existing independent full-tensor `HillReferenceHencky`, stress/force/plastic history. No UL or grouped explicit dynamics claim. |
| `generalized_gtn` | Registered `GeneralizedAnisotropicGTN`, explicit FEM integrator, Hill48 with a perfectly plastic Voce row (`Q_inf: 0`, `sigma_y = sigma0`) and fixed committed old damage | Existing independent GTN reference step checks Cauchy stress, pre-output-split persistent history and nodal force; no implicit-global geometry tangent or completed dynamics claim. |

The raw tensorial Voigt order is `[xx, yy, zz, xy, xz, yz]`; shear entries are tensor
components. Material-frame criteria own no orientation: the FEM application
consumes the palette once. The generalized-GTN application's objective frame
transport is kinematic history, not evolving texture. Damage values 0.15 (shear)
and 0.25 (tension) are held fixed throughout the GTN update; no damage evolution
solver runs here. Pre-output-split history must differ from the degraded assembly
stress and match the independent reference.

The ordinary FEM EVP and classical GTN returns are isotropic J2, so `SimConfig`
refuses a non-J2 material-level `Criterion` on an ordinary `Plastic` or classical
`GTN` card at validation (issue #1082). The legacy control therefore runs J2 and
does not demonstrate anisotropic small-strain FEM integration.
The registered finite-strain and generalized-GTN paths are selected through their
existing family entries, not a new family or an example-owned integrator.

The independent references are existing repository test support:
`libs/ticonstit/tests/_helpers/aniso_sym_ref.py` and
`apps/tifem/tests/integration/gtn/test_generalized_gtn_explicit.py`. They are not
wheel-installed public APIs. Each execution writes `summary.json`,
`assembled.npz` and a generated `hex.inp`; regressions preserve stdout/stderr and
record per-case numerical errors. Nonconvergence or disagreement fails loudly.

This is a CPU probe. The CUDA qualification of the anisotropic block rests on the
library test files that run in the release gate, not on this demo.
