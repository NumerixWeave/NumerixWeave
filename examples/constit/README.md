# `examples/constit` — constitutive material-point demos

Short, self-contained scripts that exercise the **constitutive-codegen**
additions to `ticonstit` directly at a single material point — no FEM/FFT mesh,
no solver, one Gauss point. Each highlights one part of the brick, registry and
generated-law surface or a registered anisotropic behaviour. The codegen reference is
[`docs/libs/ticonstit/constitutive_codegen.md`](../../docs/libs/ticonstit/constitutive_codegen.md).

| Demo | Highlights | Parts used |
|---|---|---|
| [`01_mechdsl_law_catalog.py`](01_mechdsl_law_catalog.py) | The MechDSL → `ticonstit.generated` → registry consumption seam: `import ticonstit` auto-registers the committed generated laws; discover them by name and evaluate two isotropic flow curves R(p). | registry, generated-law catalog |
| [`02_j2_uniaxial_generated_law.py`](02_j2_uniaxial_generated_law.py) | The composable J2 return-map **bricks** (`elastic_predictor` → `j2_newton_return` → `j2_consistent_tangent`) and the **substepping** wrapper, driven by the generated Swift–Voce carrier over a uniaxial-strain ramp. | J2 bricks, generated-law catalog |
| [`03_single_crystal_orientation.py`](03_single_crystal_orientation.py) | The FCC **crystal-plasticity point model** (12 slip systems, implicit slip-increment Newton solve): the same strain path on three crystal orientations gives a large flow-stress contrast — pure crystallographic anisotropy. | crystal-plasticity point model |
| [`04_anisotropic_material_point.py`](04_anisotropic_material_point.py) | Registered Hill48 behaviour through constitutive_harness; identity and rotated material frames versus an independent full-tensor reference. | anisotropic plasticity block |
| [`05_law_package/`](05_law_package/) | A law package to copy: a hardening law of your own, checked, installed with `pip` and used by name in a tifem `type: Law` card (experimental). It has its own [README](05_law_package/README.md). | installed laws |

## Running

```bash
uv run python examples/constit/01_mechdsl_law_catalog.py
uv run python examples/constit/02_j2_uniaxial_generated_law.py
uv run python examples/constit/03_single_crystal_orientation.py
uv run python examples/constit/04_anisotropic_material_point.py
# Add --json for a machine-readable receipt from demo 4.
```

Each script prints a small table and asserts a physical sanity check
(monotone hardening / plastic flow / non-trivial orientation contrast), so a
non-zero exit means something regressed. Demos 1–2 use Taichi (`ti.init(cpu)`);
demo 3 is pure host NumPy. Demo 4 explicitly selects CPU/f64 with fast_math=False.

## Not covered here yet

The RK material-point integrator, the
`MultiSurfJ2IsoFlow` multi-flow assembler, and the config-gated local
solvers are described in the codegen reference above.

## Hill48 material-point reference (demo 4)

Run from a repository checkout with the workspace dependencies installed. The
`constitutive_harness` adapter/driver and `HillReference` are test support under
`libs/ticonstit/tests`, loaded from this checkout; this is not a wheel-only demo.
It constructs `AssociativeAnisotropicPlasticity` through the brick registry and
uses the shipping `PowerLawSimp` with exponent one to reproduce linear hardening.
No return map, criterion or constitutive solver is copied into the example.

The single mixed strain increment, Hill coefficients and elastic constants match
the existing direct-behaviour/parity certification. Stresses may be interpreted
as MPa consistently; the deliberately large synthetic strain increment (xx = 0.9) is a constitutive
verification diagnostic, not an engineering-valid small-strain loading
recommendation or calibrated engineering case. Raw tensorial Voigt is
`[xx, yy, zz, xy, xz, yz]`. For each fresh state, the external wrapper pulls the
spatial increment once, drives the material-frame criterion, and pushes stress
and tangent once. The independent full-tensor oracle instead rotates the Hill
metric, checking a different orientation implementation. Both cases check stress,
plastic history and consistent tangent; nonconvergence or wrong finite results
fail loudly. One adapter allocates fields before either case executes.

This CPU/f64 demonstrator covers Hill48 only. It does not certify every criterion,
backend, hardening model, finite-strain or generalized-GTN composition. The CUDA
qualification of the anisotropic block is a property of the library test files,
not of this demo. The
[anisotropic-plasticity guide](../../docs/libs/ticonstit/anisotropic-plasticity.md)
records the wider API and evidence boundaries.
