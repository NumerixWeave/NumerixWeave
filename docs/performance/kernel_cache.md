# First Run and the Kernel Cache

NumerixWeave runs on Taichi, which compiles each kernel the first time it is launched.
Taichi keeps the compiled kernels in its offline cache on disk, so a later run that
launches the same kernel loads it instead of compiling it again. This page says what the
first run compiles, what makes a later run compile again, and how to keep the cache from
dropping large kernels.

## What the first run compiles

Every kernel a run launches is compiled once: assembly, solver, output and the
constitutive update. The constitutive update of the anisotropic routes is by far the
largest. Measured on one machine (an arm64 Mac CPU, Taichi 1.7.4, f64, other compile jobs
running at the same time, so the times carry tens of percent of noise), for the explicit
generalized GTN material-point update alone, 100k points:

| Kernel | Cold compile and first launch |
|---|---|
| Generalized GTN, Hill48 criterion, Voce hardening, heating on | about 177 s |
| Generalized GTN, Yld2004-18p criterion, same card | about 531 s |

A run that loads these kernels from the offline cache skips the compile.

A full deck compiles more kernels than this one, so its first run takes longer than the
table. On a GPU the compile runs on the host CPU as well.

## What compiles again

Taichi keys each cached kernel on its code and on the compile settings. A later run
compiles a kernel again when one of these changes:

- **Mesh or grid size.** Field shapes are part of the kernel, so a new mesh, a new number
  of elements or a new FFT grid compiles new kernels.
- **Number of material cards.** In tifem cards with different values are separate
  material groups, each with its own update kernel: two cards of the same class compile
  two kernels, and adding a card compiles one more. In tifft each material domain has its
  own kernel.
- **Structural switches.** Criterion class (Hill48, Yld2004, Yld2011, J2), hardening law
  class, heating on or off (`Thermal.QT_factor` zero or positive), orientation present or
  absent, stress measure, dtype (`f32` or `f64`), `Behaviour.options` (iteration limits and
  tolerances), and the Taichi settings (`arch`, `fast_math`, `cfg_optimization`,
  `advanced_optimization`, the Taichi version).
- **Structure of a generalized GTN card.** The generalized GTN update compiles in which
  entries of the elastic matrix are zero (an isotropic, cubic or orthotropic matrix in the
  material frame has one zero pattern, so a change of `E` or `nu` does not compile again),
  and whether the card has strain nucleation (`GTN.f_N` zero or positive), stress
  nucleation (`GTN.stress_nucleation`) and Nahshon-Hutchinson shear (`k_w` zero or
  positive). Switching one of these on or off compiles a new kernel; changing its value
  while it stays on does not. Leaving the zeros and absent terms out of the kernel keeps
  the update as fast as with every value compiled in.
- **Values that are still compiled in** (next section).

## What does not compile again

On these routes the material values are read from fields at run time, so a run with
changed values reuses the compiled kernels:

- generalized GTN in ticonstit and on both tifem generalized GTN routes: GTN coefficients,
  the Hill48 or Yld coefficients and the Yld exponent, the hardening values, the elastic
  moduli and the heating factor;
- classical GTN built from a card (`GTN_Uni` with its parameter palette): GTN coefficients,
  isotropic elastic constants, `QT`, `Cp`, `rho` and the hardening values;
- the anisotropic plasticity blocks (small-strain and finite-strain Hencky) and
  `LogStrainHill`, in ticonstit and on the tifem and tifft routes that use them: criterion
  coefficients, elastic constants, hardening values and, in tifft, the orientation
  matrices.

The hardening values are read at run time for `JohnsonCook`, `PowerLawModel`,
`PowerLawSimp`, `VoceHardening` and, among the generated laws, `JohnsonCookGenerated`
only: these carry the parameter-row interface (`PARAM_NAMES`, `make_params`,
`default_param_row`, `eval_components_params`) that the routes above read.

Tests that pin the reuse (a second set of values compiles no new kernel):
`libs/ticonstit/tests/integration/compile_cache/`,
`libs/ticonstit/tests/integration/gtn/test_runtime_parameter_cache.py`,
`apps/tifem/tests/integration/gtn/test_generalized_gtn_deck_cache.py` and
`apps/tifft/tests/integration/aniso/test_anisotropic_parameter_cache.py`. The
tifem routes of the anisotropic plasticity blocks read their values from the
same fields but have no reuse test of their own.

## Values that are still compiled in

A change of one of these compiles new kernels:

- the hardening values of every other law: the generated laws without a parameter row
  (`ArmstrongFrederick`, `Chaboche`, `SwiftVoce`, `ZerilliArmstrong`,
  `TabulatedIsotropic`), `JohnsonCookGenerated` on a route that builds one object per
  card instead of reading a row, and `NixonRateHardening`, and the Nixon criterion; a
  tifem GTN card admits only the four typed laws above;
- the tifft small-strain J2 route (`J2RadialReturn`): elastic constants and hardening
  values;
- the J2 elastic-viscoplastic law (`EVP_Uni`) behind the tifem J2 `Plastic` cards, and
  anisotropic or field elasticity on classical GTN;
- tifem's GTN element-deletion settings (`gp_failure_fraction`, `ramp_window`) and the
  classical GTN local tolerances (`local_tol_res`, `local_tol_inc`) and, on the implicit
  routes, `coalescence_drop_strain`.

## The cache and its size cap

Taichi turns the offline cache on by default and keeps it in `~/.cache/taichi/ticache`
(`TI_OFFLINE_CACHE_FILE_PATH` moves it). By default the cache holds at most 100 MB and
drops the least recently used kernels beyond that. Large constitutive kernels can be
dropped before the next run reads them. Raise the cap with an environment variable, in
bytes:

```bash
export TI_OFFLINE_CACHE_MAX_SIZE_OF_FILES=2000000000   # 2 GB
```

or with `ti.init(..., offline_cache_max_size_of_files=2_000_000_000)`. An argument given
to `ti.init` takes precedence over the environment variable.

Two more things to know:

- A script that calls `ti.init(..., offline_cache=False)` compiles every kernel on every
  run. The anisotropic plasticity demos (`examples/fem/demos/24_anisotropic_plasticity`,
  `examples/fft/demos/07_anisotropic_plasticity`) do this.
- Processes that write the same cache directory at the same time can corrupt it. Give
  runs that compile at the same time separate directories through
  `TI_OFFLINE_CACHE_FILE_PATH`. The capability service does this by itself.

### Runs of the capability service and the case tools

A run that the [capability service](../capabilities/studio-setup.md) or
`numerixweave-capabilities run` starts has a home folder of its own, but its compiled kernels are
kept for later runs, with a cap of 2 GB for each cache directory:

| System | Folder |
|---|---|
| macOS | `~/Library/Caches/numerixweave/kernels/<build>/slot-<n>` |
| Linux | `$XDG_CACHE_HOME/numerixweave/kernels/<build>/slot-<n>`, by default below `~/.cache` |
| Windows | `%LOCALAPPDATA%\numerixweave\kernels\<build>\slot-<n>` |

`<build>` is the installed Taichi build. Every run has a slot to itself while it runs, so runs at
the same time do not damage each other's kernels, and it gets the slot that was used last for the
same application, backend and precision when that one is free. Each process of a run on several
processes has its own directory `rank<k>` in the slot. When eight runs use all slots, or the folder
cannot be written or does not answer within 5 seconds, a run compiles in its own folder. The log of
the run says whether its kernels are kept, and in which slot.

NW_Engine writes its cache files atomically and checks them when it reads them, so a stopped run
does not spoil its slot. If the service and the guard process of a run are both killed, ranks of
that run can outlive the lock of the slot for a moment.

Slots of other Taichi builds are deleted when no run has used them for 30 days. You can delete the
`kernels` folder yourself while no run is active.

If `TI_OFFLINE_CACHE_FILE_PATH`, `TI_OFFLINE_CACHE_MAX_SIZE_OF_FILES` or `TI_OFFLINE_CACHE` is set
for the service, the runs use that value. With a path of your own, runs at the same time share that
directory. `NW_KEEP_KERNELS=0` in the environment of the service switches all of this off: every run
then starts with an empty cache.
