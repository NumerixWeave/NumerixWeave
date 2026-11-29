# Four-phase composite boxels (linear)

Current `tifft` path for a four-phase small-strain linear-elastic RVE
with pairwise composite boxels. Condensation lives in `ticonstit`
([composite_boxel.md](https://github.com/NumerixWeave/NumerixWeave/blob/main/docs/libs/ticonstit/composite_boxel.md)).
Geometry aggregation lives in `tiprpo`. This page is the FFT workflow.
The finite-strain counterpart is
[four_phase_composite_boxels_finite_strain.md](four_phase_composite_boxels_finite_strain.md).

## What the deck is

Four physical phases (`0–3`) produce six unordered pair families plus a
Voigt fallback for three- and four-phase coarse boxels. Pair HDF5s are
**external ComBoNormal outputs**. `combo_normal_torch.py` is frozen
(sha256 `42efdb317d242e5005b0c3830e2e0c6767ef1ce64cc0af0e013b7cca81d4bd67`)
and is not invoked by this workflow.

`UnifiedSimManager` with `microstructure.type: composite_boxel_bundle`:

1. Assembles the L2 bundle (`assemble_composite_boxel_bundle`).
2. Emits the seven runtime pair / mixture materials (IDs `4–10`).
3. Attaches compact `C_eff_p2` once (Route A). No full-lattice `6×6`.
4. FFT residual and tangent apply the stored `6×6` only.

Physical reports use IDs `0–3` only. Runtime IDs `4–10` are never
phases.

## YAML example

```text
examples/fft/composite_boxel_4phase/
```

`config.yaml` points at the committed `four_phase_slabs` pair files and
fine labels. `run.py` loads the YAML, constructs `UnifiedSimManager`
with `config_dir` set to the YAML directory, and calls
`run_six_load_cases`.

```bash
TI_BACKEND=cpu uv run python examples/fft/composite_boxel_4phase/run.py --help
TI_BACKEND=cpu uv run python examples/fft/composite_boxel_4phase/run.py
```

`grid.dims` must equal the assembled coarse shape. Relative pair and
label paths resolve against `config_dir`.

## End-to-end numbers (CPU)

Every ratio below names its **geometry class**. Do not promote an
unlabeled `planar_x` number to the headline.

### Headline — `planar_oblique` / `oblique_in_plane`

Fine ordinary (`8×8×4`) vs majority-vote coarse (`4×4×2`, block `2×2×2`,
ties take the lowest phase id) vs coarse ComBo, six-load Mandel `C_eff`,
relative Frobenius vs the fine reference. CPU, `ti.f64`.

| Model | geometry class | ‖C − C_fine‖_F / ‖C_fine‖_F |
|---|---|---|
| Majority-vote coarse | `oblique_in_plane` | `3.64e-2` |
| Coarse ComBo | `oblique_in_plane` | `1.12e-2` |

ComBo is closer to the fine ordinary solution than staircased majority
on this class (about `3.2×`). Last-load phase-average stress errors vs
fine: phase `0` `1.39e-2`, phase `1` `2.45e-2`. Fallback voxels: `0`
(`pure=24`, `pair=8` of `32`).

A further ordinary coarsening (`4×4×4` majority → `2×2×1`) increases
the majority error, so the ordinary path moves away from the fine
solution under extra coarsening.

Axis-aligned voxelization already nearly matches a face-normal
interface. That is why `planar_oblique` is the headline, not `planar_x`.

### Control — `planar_x` / `axis_aligned`

Labeled control only. This fixture cuts the `0|1` interface **mid-block**
(`c⁺=½` in the interface boxels), so majority vote ties and assigns
those boxels to phase `0`. The ratio is therefore not the
"face-aligned voxelization is already good" class.

| Model | geometry class | ‖C − C_fine‖_F / ‖C_fine‖_F |
|---|---|---|
| Majority-vote coarse | `axis_aligned` | `1.23e-1` |
| Coarse ComBo | `axis_aligned` | `3.3e-15` |

ComBo recovers the exact laminate to the f64 house bar (see L7.1). Do
not cite this ratio without the `axis_aligned` label.

### Analytic laminate — `planar_x` / `axis_aligned`

A planar two-phase laminate with `c⁺=½`, `n=e_x` reproduces the
closed-form `ticonstit.linear_composite_boxel` stiffness at
`rtol=1e-10`. n-aligned shears (`xy`, `xz`) are Reuss; in-plane shear
(`yz`) is Voigt. Pattern-2 is storage, not the SPD/symmetry oracle —
Mandel eigenvalues come from the Mandel lift of Pattern-1.

### Fallback counts — `multiphase_junction`

| geometry class | pure | pair | fallback | fallback fraction |
|---|---|---|---|---|
| `multiphase_junction` | 13 | 3 | 2 | `0.111` |

The fallback is a declared Voigt mixture, not a multiphase laminate.

### CPU performance (this host; not a CI gate)

| geometry class | assemble s | Route A attach s | FFT six-load s | compact B | dense `6×6` B |
|---|---|---|---|---|---|
| `oblique_in_plane` | 0.20 | 0.037 | 0.68 | 2560 | 9216 |
| `four_phase_slabs` | 0.003 | 0.57 | 4.37 | 1920 | 6912 |
| `multiphase_junction` | 0.003 | 0.39 | 3.56 | 1600 | 5184 |

No field of shape `(nx, ny, nz, 6, 6)` is allocated. Compact bytes are
the pair/fallback `C_eff_p2`, `c_plus`, `normal`, and fallback
fractions only.

## Phase field on composite boxels

A composite boxel carries one damage dof like a pure voxel; the family it
runs is chosen on `composite_boxel.pf.model`, independently of the pure
voxels' `PF_model`:

| `model` | mechanics | nucleation |
|---|---|---|
| `canonical` (xi=1) | `g(phi) C_eff` | energetic, `Y0 = Gc/(c_alpha ell)` |
| `wu_pfczm` (xi=2) | `g(phi) C_eff` | `psi = ft^2/(2E)`; needs `ft`, `E` |
| `smeared_cohesive` (xi=2) | closed-form series condensation `C_box(phi, contact)` on pair boxels | interface traction `\|t_Gamma\| = f_t(B)`; needs `sigma_n`, `E`; `sigma_s`, `G_IIc`, `bk_eta`, `beta` optional |

`at2_miehe` is rejected on composite boxels. The smeared family requires the
heterogeneous PF assembly and is fenced from anisotropic `ell`; multiphase
junctions under it run `wu_pfczm` at `ft = sigma_n`. Design and derivations:
`apps/tifft/docs/DOMAIN_MANAGER.md` (§ phase-field parameter upload) and
`tifft.domains.composite_boxel_pf`.

The same cohesive family is also available INSIDE a pure (yarn) material as
a fixed fiber-parallel crack plane — `PF_model.params.model='smeared_cohesive'`
with the `yarn_cohesive` block (ADR §7, `tifft.domains.yarn_cohesive_fields`).
That is the `c_plus → 1` limit of the condensation above: the material keeps
its exact anisotropic stiffness and fails only across the plane. It is chosen
per material, independently of the composite population's family.

## Invariants the workflow relies on

- Apps do not reimplement the laminate or the Krylov loop (`INV-IMP-4`).
- `C_eff` is condensed once at attach (closed-form, not FD).
- Six-load `C_eff` is Pattern-1; Mandel eigs are from the Mandel form.
- `requires()` is opt-in. L7.1 calls it on `planar_x` /
  `analytic_laminate_modes`. L7.2 calls it on `planar_oblique` /
  `compact_k`. `planar_oblique` is not tagged `normal_3d` (`n_z≡0`).

## Tests

- `apps/tifft/tests/unit/domains/test_composite_boxel_compact_tangents.py`
- `apps/tifft/tests/integration/domains/test_composite_boxel_fine_coarse.py`
