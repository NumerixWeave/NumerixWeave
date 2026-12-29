"""Pydantic v2 configuration schema; :class:`SimConfig` is the root of a tipf config.

Every block forbids extra keys, so an unknown key is a ``ValidationError``. Model-specific
checks (arity, initial conditions, temperature, boundary fields) read the Taichi-free
:mod:`tipf.Models.registry`, so validating a config never imports Taichi.
"""

import math
from pathlib import Path
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)

from nw_capabilities.experimental import (
    experimental_field,
    experimental_values,
    require_experimental_opt_in,
)

# Re-exported so the SimConfig surface is self-contained (same-member import, INV-IMP-3).
from tipf.bcs.schema import (
    BCConfig,
    BCKind,
    FaceBCConfig,
    FaceName,
    FieldBCConfig,
)
from tipf.Models.registry import ModelCapabilities
from tipf.parallel.admission import SHARD_DIR, refusal_message, x_slab_refusals

_FALLBACK_INITIAL_CONDITION: str = "CASE_2"
"""Legacy ``Initialization_case`` for models that declare no default (test doubles)."""

DEFAULT_TEMPERATURE_K: float = 900.0
"""Isothermal KKS temperature [K] when ``physics.temperature`` is omitted."""


class GridConfig(BaseModel):
    """Spatial grid: dimensionality, physical extent, voxel spacing, stencil width and interface resolution."""

    model_config = ConfigDict(extra="forbid")

    dims: Literal[2, 3] = Field(description="Physical dimensionality of the simulation (2 or 3).")
    physical_domain: tuple[float, ...] = Field(
        description=(
            "Physical extent of the domain. Length matches ``dims``: "
            "``(Lx, Ly)`` for 2D, ``(Lx, Ly, Lz)`` for 3D."
        ),
    )
    space_step: float = Field(
        gt=0,
        description="Uniform voxel spacing dx (same in all axes).",
    )
    stencil_scheme: Literal[3] = Field(
        default=3,
        description=(
            "Finite-difference neighbor-map width. Only the 3-point centred "
            "family is wired into the registered models."
        ),
    )
    n_cells_interface: int = Field(
        gt=0,
        description=(
            "Number of voxels resolving the diffuse interface (controls "
            "the eps = n_cells_interface * dx interface width)."
        ),
    )

    @model_validator(mode="after")
    def _validate_domain_length(self) -> "GridConfig":
        """Ensure ``len(physical_domain) == dims``."""
        if len(self.physical_domain) != self.dims:
            raise ValueError(
                f"physical_domain has length {len(self.physical_domain)} but "
                f"dims={self.dims}; expected {self.dims} entries."
            )
        for i, extent in enumerate(self.physical_domain):
            if extent <= 0:
                raise ValueError(f"physical_domain[{i}]={extent} must be > 0.")
        return self


class PhaseInteractionParams(BaseModel):
    """Interaction parameters for one unordered phase pair (interface energy, mobility, corrections)."""

    model_config = ConfigDict(extra="forbid")

    interface_energy: float = Field(
        gt=0,
        description="Pair interface energy gamma_ij.",
    )
    mobility: float = Field(
        gt=0,
        description="Pair phase-field mobility M_ij.",
    )
    antitrapping_correction: bool = Field(
        default=False,
        description="Enable the anti-trapping current for this phase pair.",
    )
    mobility_correction: bool = Field(
        default=False,
        description="Enable the mobility correction term for this phase pair.",
    )


class PhaseSpeciesParams(BaseModel):
    """Transport and thermodynamic parameters for one (phase, species) combination."""

    model_config = ConfigDict(extra="forbid")

    diffusion: float = Field(
        gt=0,
        description="Species diffusion coefficient in this phase.",
    )
    slope: float = Field(
        description=(
            "Linearised solidus / liquidus slope (sign convention follows "
            "the legacy ``slope_phase_X_specie_Y`` keys; may be negative)."
        ),
    )


class MaterialsConfig(BaseModel):
    """Phase and species counts, thermodynamic constants and per-pair / per-phase-species parameters."""

    model_config = ConfigDict(extra="forbid")

    n_phases: int = Field(
        ge=1,
        description="Number of distinct phases (legacy ``number_of_phases``).",
    )
    n_species: int = Field(
        ge=0,
        description="Number of independent species (legacy ``number_of_species``).",
    )
    gas_constant: float = Field(
        default=8.31446,
        gt=0,
        description="Universal gas constant R [J / (mol K)].",
    )
    molar_volume: float = Field(
        gt=0,
        description="Molar volume V_m [m^3 / mol].",
    )
    solvent_melting_temp: float = Field(
        gt=0,
        description="Solvent (matrix) melting temperature [K].",
    )
    interactions: dict[str, PhaseInteractionParams] = Field(
        default_factory=dict,
        description=(
            "Phase-pair interaction parameters keyed by unordered pair tag "
            '(e.g. ``"12"``, ``"13"``).'
        ),
    )
    phase_species: dict[str, PhaseSpeciesParams] = Field(
        default_factory=dict,
        description=(
            'Per-phase-species parameters keyed by ``"<phase>_<species>"`` '
            '(e.g. ``"1_1"`` for phase 1, species 1).'
        ),
    )

    @field_validator("interactions", "phase_species")
    @classmethod
    def _one_key_per_entry(cls, value: dict, info: ValidationInfo) -> dict:
        """Refuse two spellings of one entry, such as ``12`` and ``21`` or ``1_1`` and ``1_01``:
        the model would read one of them only."""
        seen: dict[tuple[str, ...], str] = {}
        for key in value:
            pair = info.field_name == "interactions"
            entry = tuple(sorted(key) if pair else (p.lstrip("0") for p in key.split("_")))
            if entry in seen:
                raise ValueError(f"keys {seen[entry]!r} and {key!r} are the same entry; keep one.")
            seen[entry] = key
        return value


class TimeConfig(BaseModel):
    """Time step (an upper bound the models may CFL-clamp) and step count shared by every strategy."""

    model_config = ConfigDict(extra="forbid")

    dt: float = Field(gt=0, description="Requested time step (upper bound; models may clamp).")
    n_steps: int = Field(gt=0, description="Total number of time steps.")


class ImexOptions(BaseModel):
    """Linear solver and tolerance for the implicit stiff substep of the ``imex_fd`` strategy."""

    model_config = ConfigDict(extra="forbid")

    linear: Literal["minres", "gmres", "fgmres"] = Field(
        default="minres",
        description=(
            "tisolvers linear solver for the implicit stiff substep. MINRES is "
            "the natural choice for the symmetric Helmholtz operator; GMRES is "
            "offered for parity."
        ),
    )
    tol: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Relative residual tolerance (rtol) for the implicit stiff linear solve. "
            "Unset: 1e-8 for f64, 1e-5 for f32 (an f32 MINRES stalls near 1e-6, so "
            "1e-8 is unreachable in single precision)."
        ),
    )


class SubcycleOptions(BaseModel):
    """Sub-cycle controls for ``solver.implicit.concentration_update: subcycled``."""

    model_config = ConfigDict(extra="forbid")

    substeps: int | Literal["auto"] = Field(
        default="auto",
        description=(
            "Concentration sub-steps per phi step. 'auto' takes ceil(dt / (safety * dt_c)); an "
            "integer >= 1 is used as is and must keep dt / substeps <= dt_c."
        ),
    )
    safety: float = Field(
        default=1.0, gt=0, description="Fraction of dt_c each 'auto' sub-step may take."
    )
    max_substeps: int = Field(
        default=1024,
        ge=1,
        description="Ceiling of the retry ladder: a sub-cycle that leaves a non-finite state is retried with cut_factor times more sub-steps up to this count, then raises.",
    )
    cut_factor: int = Field(default=2, ge=2, description="Growth of the sub-step count on retry.")
    retry_on_partition_nonconvergence: bool = Field(
        default=False,
        description=(
            "Also retry a sub-cycle in which the per-cell partition Newton reported "
            "non-convergence. Off by default: the bounded Newton flags a small fraction of calls "
            "at tight tolerances on a finite state; the count is reported per step either way."
        ),
    )

    @model_validator(mode="after")
    def _validate_substeps(self) -> "SubcycleOptions":
        if isinstance(self.substeps, int) and self.substeps < 1:
            raise ValueError("solver.implicit.subcycle.substeps must be 'auto' or an integer >= 1.")
        return self


class ConcentrationLinearOptions(BaseModel):
    """CG controls for ``solver.implicit.concentration_update: linearly_implicit``."""

    model_config = ConfigDict(extra="forbid")

    solver: Literal["cg"] = Field(
        default="cg",
        description="tisolvers linear solver for the SPD concentration Helmholtz solve (CG only).",
    )
    tol: float | None = Field(
        default=None,
        gt=0,
        description="Relative residual tolerance; unset: 1e-10 for f64, 1e-5 for f32.",
    )
    maxiter: int = Field(default=500, ge=1, description="CG iteration cap per step.")


class BlockFallbackConfig(BaseModel):
    """What follows a coupled solve that failed: ``tisolvers.nonlinear.BlockFallback``.

    ``tisolvers`` owns the defaults and the checks. The defaults are repeated here, and
    ``tisolvers`` is imported only for a block that sets something: importing it loads Taichi,
    which the schema and the capability provider must not need.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["none", "staggered"] = Field(
        default="none",
        description=(
            "'staggered' solves for one field at a time from the state before the failed solve, "
            "then goes on with the coupled solve, whose tolerances accept the step."
        ),
    )
    max_passes: int = Field(default=500, description="Largest number of staggered passes.")
    tol: float = Field(
        default=1e-6,
        description=(
            "The passes have settled when one pass changes no value of a field by more than "
            "this times the largest value of the field."
        ),
    )
    order: list[str] | None = Field(
        default=None,
        description="Every field once, in the order of a pass (absent = the solver's order).",
    )
    resume: float = Field(
        default=1e-2,
        description=(
            "Try the coupled solve once the scaled residual is at most this times its largest "
            "value over the passes; 0 waits for 'tol'."
        ),
    )

    @model_validator(mode="after")
    def _check(self) -> "BlockFallbackConfig":
        if self.model_fields_set:
            self.settings()
        return self

    def settings(self):
        """The ``BlockFallback`` of ``tisolvers`` with these values, which it checks."""
        from tisolvers.block_fallback import BlockFallback

        return BlockFallback(**self.model_dump())


class ImplicitOptions(BaseModel):
    """Outer backward-Euler Newton-Krylov settings for the ``implicit_fd`` strategy."""

    model_config = ConfigDict(extra="forbid")

    newton_max_iter: int = Field(
        default=20,
        gt=0,
        description="Maximum outer backward-Euler Newton iterations per time step.",
    )
    krylov: Literal["gmres", "fgmres", "cg", "bicgstab"] = Field(
        default="gmres",
        description=(
            "Inner Krylov method for the Jacobian-free Newton step. GMRES is the "
            "robust default for the non-symmetric backward-Euler Jacobian."
        ),
    )
    newton_tol: float = Field(
        default=1.0e-8,
        gt=0,
        description="Outer Newton residual-norm tolerance (||F|| <= newton_tol).",
    )
    phi_gate: Literal["frozen", "live"] = Field(
        default="frozen",
        description=(
            "Activity gate of the KKS phi-rate inside the backward-Euler residual. 'frozen' "
            "evaluates it once per step on phi^n (continuous residual); 'live' re-evaluates it "
            "on every Newton trial, the legacy behaviour, which stalls the outer Newton once "
            "exactly-pure bulk cells exist (issue #977 item 6). Ignored by models without a "
            "gated phi rate."
        ),
    )
    lagged_prefactor: bool = Field(
        default=True,
        description=(
            "Read the KKS pair prefactor sqrt(phi_a phi_b) from phi^n inside the backward-Euler "
            "residual. Its derivative is unbounded where a phase vanishes, which makes the "
            "Jacobian singular inside a large step; lagging it is first-order consistent. "
            "False restores the legacy residual. Ignored by models without a gated phi rate."
        ),
    )
    concentration_update: Literal["explicit", "subcycled", "linearly_implicit"] = Field(
        default="explicit",
        description=(
            "Treatment of the KKS concentration update under implicit_fd. 'explicit': the "
            "model's forward-Euler compute_c at dt, limited to dt <= dt_c (the model clamps dt "
            "to it at init). 'subcycled': compute_c sub-cycled at dt / n_sub with the partition "
            "re-solved per sub-step; the model's dt clamps are lifted and dt / n_sub <= dt_c is "
            "enforced instead. 'linearly_implicit' (experimental): one SPD Helmholtz solve per "
            "step through tisolvers, with no dt_c check; the explicit remainder of the scheme "
            "limits the step (about 20 dt_c on the 2-D test case, above which c leaves [0, 1] "
            "and the run stops). Requires a model with a concentration field."
        ),
        json_schema_extra=experimental_values("linearly_implicit"),
    )
    subcycle: SubcycleOptions | None = Field(
        default=None,
        description="Options for concentration_update: subcycled; rejected under another value.",
    )
    concentration_linear: ConcentrationLinearOptions | None = Field(
        default=None,
        description="Options for concentration_update: linearly_implicit; rejected under another value.",
    )
    fallback: BlockFallbackConfig = Field(
        default_factory=BlockFallbackConfig,
        description="What follows a failed coupled solve; only 'none' runs here.",
        json_schema_extra=experimental_field(),
    )

    @field_validator("fallback")
    @classmethod
    def _no_fallback(cls, value: BlockFallbackConfig) -> BlockFallbackConfig:
        if value.kind != "none":
            raise ValueError(
                "solver.implicit.fallback.kind='staggered' is not available: Newton solves for "
                "the phase fields alone and the concentration follows after it, so the step is "
                "staggered already and there is no coupled solve to take over from."
            )
        return value

    @model_validator(mode="after")
    def _validate_concentration_blocks(self) -> "ImplicitOptions":
        if self.subcycle is not None and self.concentration_update != "subcycled":
            raise ValueError(
                "solver.implicit.subcycle was provided but concentration_update="
                f"{self.concentration_update!r}; the block applies only to 'subcycled'."
            )
        if (
            self.concentration_linear is not None
            and self.concentration_update != "linearly_implicit"
        ):
            raise ValueError(
                "solver.implicit.concentration_linear was provided but concentration_update="
                f"{self.concentration_update!r}; the block applies only to 'linearly_implicit'."
            )
        return self


class SolverConfig(BaseModel):
    """Time-integration strategy, its option block and the per-cell KKS partition-Newton knobs."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["explicit_fd", "imex_fd", "implicit_fd"] = Field(
        default="explicit_fd",
        description="Time-integration strategy: 'explicit_fd' | 'imex_fd' | 'implicit_fd'.",
    )
    imex: ImexOptions | None = Field(
        default=None,
        description=(
            "Options for kind='imex_fd'. Rejected (not silently ignored) when "
            "set under a different kind."
        ),
    )
    implicit: ImplicitOptions | None = Field(
        default=None,
        description=(
            "Options for kind='implicit_fd'. Rejected (not silently ignored) "
            "when set under a different kind."
        ),
    )
    # Per-cell KKS partition-Newton knobs (legacy Newton_*), used by every kind; distinct
    # from the outer backward-Euler Newton in ``implicit``.
    newton_max_iter: int | None = Field(
        default=None,
        gt=0,
        description="Per-cell KKS partition-Newton iteration cap (legacy Newton_solve_iterations).",
    )
    newton_norm_tol: float | None = Field(
        default=None,
        gt=0,
        description="Per-cell KKS partition-Newton norm tolerance (maps the legacy per-cell Newton norm-tolerance key).",
    )
    newton_res_tol: float | None = Field(
        default=None,
        gt=0,
        description="Per-cell KKS partition-Newton residual tolerance (maps the legacy per-cell Newton residual-tolerance key).",
    )

    @model_validator(mode="after")
    def _validate_kind_options(self) -> "SolverConfig":
        """Reject an ``imex``/``implicit`` option block that does not match ``kind``."""
        if self.imex is not None and self.kind != "imex_fd":
            raise ValueError(
                f"solver.imex options were provided but solver.kind={self.kind!r} "
                "(not 'imex_fd'). The 'imex' option block only applies to "
                "kind='imex_fd'. Remove the 'imex:' block or set kind='imex_fd'."
            )
        if self.implicit is not None and self.kind != "implicit_fd":
            raise ValueError(
                f"solver.implicit options were provided but solver.kind={self.kind!r} "
                "(not 'implicit_fd'). The 'implicit' option block only applies to "
                "kind='implicit_fd'. Remove the 'implicit:' block or set "
                "kind='implicit_fd'."
            )
        return self


_MAX_CUBIC_ZETA: float = 1.0 / 15.0
"""The interface stiffness ``1 + 15 zeta cos(4 theta)`` is positive below this strength."""


_MAX_CUBIC_INTERFACE_WIDTH: float = 1.0e-6
"""Widest interface [m] of a cubic run.

The law cuts off its orientation-dependent driving term where the phase gradients differ by less
than ``4.6e-4`` per nm. Across an equilibrium profile of width ``w``, whose steepest difference is
``pi / w``, that removes 0.7 % of the term at 1 um, 6 % at 3 um and 47 % at 7 um.
"""


def cubic_interface_too_wide(n_cells_interface: float, space_step: float) -> bool:
    """Whether the interface [m] is too wide for ``cubic``; the limit itself passes."""
    return n_cells_interface * space_step > _MAX_CUBIC_INTERFACE_WIDTH * (1.0 + 1.0e-9)


class AnisotropyConfig(BaseModel):
    """Interface-energy anisotropy: ``isotropic``, or ``cubic`` (experimental, 2-D ``explicit_fd``).

    ``cubic`` scales the energy of every interface by ``a = 1 - zeta cos(4 (theta + angle_deg))``
    and its mobility by ``2 - a``, where ``theta`` is the angle of the interface normal from x.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["isotropic", "cubic"] = Field(
        default="isotropic",
        description=(
            "Interface-energy anisotropy: 'isotropic' or 'cubic' (fourfold in the plane; "
            "multiphase_kks on a 2-D grid with solver.kind 'explicit_fd'; needs zeta and "
            "angle_deg)."
        ),
        json_schema_extra=experimental_values("cubic"),
    )
    zeta: float | None = Field(
        default=None,
        ge=0,
        lt=_MAX_CUBIC_ZETA,
        allow_inf_nan=False,
        description=(
            "Strength of the cubic anisotropy, the same for every phase. Below 1/15, where the "
            "interface stiffness turns negative and the flow becomes ill-posed. Required by "
            "kind 'cubic' and refused with 'isotropic'."
        ),
    )
    angle_deg: float | None = Field(
        default=None,
        allow_inf_nan=False,
        description=(
            "Crystal angle [degrees], the same for every phase; the normals of lowest interface "
            "energy are at -angle_deg from the grid axes. Required by kind 'cubic' and refused "
            "with 'isotropic'."
        ),
    )

    @model_validator(mode="after")
    def _validate_cubic_parameters(self) -> "AnisotropyConfig":
        """Require both parameters for ``cubic`` and refuse them, not ignore them, otherwise."""
        given = {"zeta": self.zeta, "angle_deg": self.angle_deg}
        if self.kind == "cubic":
            missing = [name for name, value in given.items() if value is None]
            if missing:
                raise ValueError(
                    "physics.anisotropy.kind='cubic' needs "
                    + " and ".join(f"physics.anisotropy.{name}" for name in missing)
                    + "."
                )
        else:
            unused = [name for name, value in given.items() if value is not None]
            if unused:
                raise ValueError(
                    " and ".join(f"physics.anisotropy.{name}" for name in unused)
                    + f" would be ignored with physics.anisotropy.kind={self.kind!r}; remove "
                    "them or set kind: cubic."
                )
        return self


class MechanicalCouplingConfig(BaseModel):
    """Switch and provider label for an injected mechanical driving force."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(
        default=False,
        description="Enable additive mechanical driving-force coupling in phi-rate kernels.",
    )
    provider: str | None = Field(
        default=None,
        description=(
            "Provider family/name for traceability. The provider object itself "
            "is passed to UnifiedSimManager(mechanical_driving_force=...)."
        ),
    )


class PhysicsConfig(BaseModel):
    """Phase-field model, its initial condition, temperature, anisotropy and mechanical coupling."""

    model_config = ConfigDict(extra="forbid")

    model: str = Field(
        default="multiphase_kks",
        description=(
            "Registered phase-field model name (tipf.Models.registry). "
            'Default "multiphase_kks" resolves to KKSModel.'
        ),
    )
    initial_condition: str | None = Field(
        default=None,
        description=(
            "Named initial state of the selected model (KKS: CASE_1..CASE_9; "
            "Binary Allen-Cahn: tanh_front). None selects the model default "
            "(CASE_2 / tanh_front)."
        ),
    )
    temperature: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Uniform isothermal temperature [K] seeded into the KKS temperature "
            "field. None selects the model default (900 K). Rejected for models "
            "without a temperature field."
        ),
    )
    anisotropy: AnisotropyConfig = Field(default_factory=AnisotropyConfig)
    mechanical_coupling: MechanicalCouplingConfig = Field(default_factory=MechanicalCouplingConfig)


def resolve_initial_condition(physics: PhysicsConfig) -> str:
    """Return the explicit ``initial_condition``, else the model default, else ``CASE_2``."""
    if physics.initial_condition is not None:
        return physics.initial_condition
    from tipf.Models import registry as model_registry

    default = model_registry.capabilities_of(physics.model).default_initial_condition
    return default if default is not None else _FALLBACK_INITIAL_CONDITION


def resolve_temperature(physics: PhysicsConfig) -> float:
    """Return ``physics.temperature`` [K], else :data:`DEFAULT_TEMPERATURE_K`."""
    if physics.temperature is not None:
        return physics.temperature
    return DEFAULT_TEMPERATURE_K


# Duplicated from tifft's OutputConfig (no app-to-app imports, INV-IMP-3), plus ``handoff``.
class OutputConfig(BaseModel):
    """Per-step output schedule, format and fields, and the final-state handoff files to write."""

    model_config = ConfigDict(extra="forbid")

    directory: Path = Path("results/")
    mode: Literal["step_count", "time_interval"] = "step_count"
    frequency: int = Field(default=1, gt=0)
    time_interval: float | None = Field(default=None, gt=0)
    format: Literal["vti", "npz"] = "vti"
    fields: list[str] = Field(
        default_factory=lambda: ["phis", "c", "T"],
        description="Field names to emit at each output frame.",
    )
    handoff: Literal["label", "continuous", "both"] = Field(
        default="both",
        description="Final-state checkpoint files to write: label, continuous, or both.",
    )

    @model_validator(mode="after")
    def _validate_schedule(self) -> "OutputConfig":
        """Ensure the selected output schedule has the required parameter."""
        if self.mode == "time_interval" and self.time_interval is None:
            raise ValueError(
                "output.time_interval must be provided when output.mode='time_interval'"
            )
        return self


# Duplicated from tifft's OptimizationConfig (no app-to-app imports, INV-IMP-3).
class OptimizationConfig(BaseModel):
    """Working scalar dtype for every allocated Taichi field."""

    model_config = ConfigDict(extra="forbid")

    ti_type: Literal["f32", "f64"] = Field(
        default="f64",
        description=(
            'Taichi scalar dtype. ``"f64"`` is the default; the precision '
            "invariant rejects mixed-precision allocation."
        ),
    )


class ParallelConfig(BaseModel):
    """Domain decomposition of a distributed run; the rank count comes from the launcher.

    ``decomposition: x_slab`` cuts the grid along x into one slab per rank. It is
    experimental (``allow_experimental: true``); ``transport`` and ``check_halos`` are valid
    only with it. ``transport: nccl`` (device-resident halo exchange) is marked experimental
    on its own as well, so it keeps that status until it has its own CUDA reference run.
    Device binding and rendezvous are launcher properties, not config.
    """

    model_config = ConfigDict(extra="forbid")

    decomposition: Literal["none", "x_slab"] = Field(
        default="none",
        description=(
            "Domain decomposition: 'none' (one process) or 'x_slab' (the grid cut along x, "
            "one slab per rank). x_slab runs binary_allen_cahn and multiphase_kks with explicit_fd "
            "(multiphase_kks also with cubic anisotropy on a 2-D grid) and with implicit_fd (f64, "
            "krylov gmres or fgmres; multiphase_kks isotropic, with phi_gate frozen and "
            "lagged_prefactor true, any concentration_update), and binary_allen_cahn with imex_fd "
            "(minres, gmres or fgmres)."
        ),
        json_schema_extra=experimental_field(),
    )
    transport: Literal["auto", "host", "nccl", "nccl_native", "cuda_mpi"] = Field(
        default="auto",
        description=(
            "Transport for x_slab, read by python -m tipf.parallel: 'auto' (serial on one "
            "rank, the launcher's loopback connection under tidist.loopback, host "
            "otherwise), 'host' (mpi4py or gloo, ghost planes staged through host memory), "
            "'nccl' (ghost planes stay on the GPU and move over NCCL; needs TI_BACKEND=cuda, "
            "one GPU per rank and nw-tidist[torch]), 'nccl_native' (Taichi CUDA buffers and direct NCCL, with "
            "mpi4py for launch and control). 'cuda_mpi' is reserved and refused."
        ),
        json_schema_extra=experimental_values("nccl", "nccl_native"),
    )
    check_halos: bool = Field(
        default=False,
        description=(
            "Debug mode for x_slab: ghost planes are poisoned with NaN before every "
            "exchange, messages carry a sequence word, and every step checks the owned "
            "state for non-finite values and dt for agreement across ranks."
        ),
    )

    @model_validator(mode="after")
    def _knobs_need_a_decomposition(self) -> "ParallelConfig":
        """Reject ``transport``/``check_halos`` without a decomposition, and ``cuda_mpi``."""
        if self.transport == "cuda_mpi":
            raise ValueError(
                "parallel.transport='cuda_mpi' is reserved and not implemented yet: no "
                "CUDA-aware MPI has been qualified. Use 'auto', 'host', 'nccl' or 'nccl_native'."
            )
        if self.decomposition == "none":
            set_knobs = [
                name
                for name, default in (("transport", "auto"), ("check_halos", False))
                if getattr(self, name) != default
            ]
            if set_knobs:
                raise ValueError(
                    f"parallel.{', parallel.'.join(set_knobs)} apply only with "
                    "parallel.decomposition='x_slab'."
                )
        return self


class RestartConfig(BaseModel):
    """Checkpoints of a run and the restart from one, serial or on x slabs.

    A restarted run gives the bits of the uninterrupted one on the same number of ranks.
    Another number of ranks, or other grid, materials, physics, boundary, solver, precision or
    ``time.dt`` settings, are refused; ``time.n_steps``, output and transport may change.
    Experimental (``allow_experimental: true``).
    """

    model_config = ConfigDict(extra="forbid")

    checkpoint_frequency: int = Field(
        default=0,
        ge=0,
        description="Write a checkpoint every N completed steps (0 = none).",
        json_schema_extra=experimental_field(),
    )
    checkpoint_directory: Path | None = Field(
        default=None,
        description=(
            "Folder of the checkpoint files, reachable by every rank. None: 'checkpoints' in "
            "the output folder of the run."
        ),
    )
    restart_from: Path | None = Field(
        default=None,
        description="Checkpoint folder to continue from. None starts from the initial state.",
        json_schema_extra=experimental_field(),
    )
    restart_step: int | None = Field(
        default=None,
        ge=1,
        description="Completed steps of the checkpoint to continue from (None = the latest).",
    )
    keep_last: int = Field(
        default=3,
        ge=1,
        description="Number of recent checkpoints to keep; older ones are deleted.",
    )

    @model_validator(mode="after")
    def _step_needs_a_folder(self) -> "RestartConfig":
        if self.restart_step is not None and self.restart_from is None:
            raise ValueError("restart.restart_step needs restart.restart_from.")
        return self


# Absolute BC value tolerance: eight f32 ulps around one, or 1e-8 for f64.
_BC_VALIDATION_TOLERANCE = {
    "f32": 8.0 * 2.0**-23,
    "f64": 1.0e-8,
}

_FACE_PAIRS: tuple[tuple[FaceName, FaceName], ...] = (
    ("x_min", "x_max"),
    ("y_min", "y_max"),
    ("z_min", "z_max"),
)


def _active_face_names(dims: Literal[2, 3]) -> tuple[FaceName, ...]:
    """Return the complete face set for a resolved grid dimension."""
    return tuple(name for pair in _FACE_PAIRS[:dims] for name in pair)


def _boundary_component_count(
    component_source: int | Literal["n_phases", "n_species"],
    materials: MaterialsConfig,
) -> int:
    """Resolve a boundary field's component metadata against materials."""
    if isinstance(component_source, int):
        return component_source
    return int(getattr(materials, component_source))


def _validate_boundary_field(
    *,
    field_name: str,
    field_config: FieldBCConfig,
    components: int,
    simplex: bool,
    unit_interval: bool,
    grid: GridConfig,
    value_tolerance: float,
) -> None:
    """Validate one field policy after model arity and dimension resolution."""
    active_faces = _active_face_names(grid.dims)
    inactive_faces = tuple(name for pair in _FACE_PAIRS[grid.dims :] for name in pair)

    for face_name in inactive_faces:
        if getattr(field_config, face_name) is not None:
            raise ValueError(
                f"bc.fields[{field_name!r}].{face_name} is invalid for a {grid.dims}D grid."
            )

    missing_faces = [name for name in active_faces if getattr(field_config, name) is None]
    if missing_faces:
        raise ValueError(
            f"bc.fields[{field_name!r}] must define every active {grid.dims}D face; "
            f"missing {missing_faces}."
        )

    dirichlet_by_axis: list[list[tuple[FaceName, list[float]]]] = []
    for axis, pair in enumerate(_FACE_PAIRS[: grid.dims]):
        axis_dirichlet: list[tuple[FaceName, list[float]]] = []
        for face_name in pair:
            face = getattr(field_config, face_name)
            if face.kind != "dirichlet":
                continue

            # FaceBCConfig already guarantees a finite, non-empty vector.
            value = face.value
            if value is None or len(value) != components:
                actual = 0 if value is None else len(value)
                raise ValueError(
                    f"bc.fields[{field_name!r}].{face_name}.value has {actual} "
                    f"component(s); model metadata requires {components}."
                )
            if unit_interval and any(component < 0.0 or component > 1.0 for component in value):
                raise ValueError(
                    f"bc.fields[{field_name!r}].{face_name}.value components must lie in [0, 1]."
                )
            if simplex and not math.isclose(
                math.fsum(value),
                1.0,
                rel_tol=0.0,
                abs_tol=value_tolerance,
            ):
                raise ValueError(
                    f"bc.fields[{field_name!r}].{face_name}.value must sum to one "
                    f"within {value_tolerance:g}."
                )
            axis_dirichlet.append((face_name, value))

        if axis_dirichlet:
            point_count = round(grid.physical_domain[axis] / grid.space_step + 1)
            if point_count < 3:
                raise ValueError(
                    f"grid axis {axis} has {point_count} point(s), but Dirichlet data "
                    f"on bc.fields[{field_name!r}] requires at least 3."
                )
        dirichlet_by_axis.append(axis_dirichlet)

    # Dirichlet faces on distinct axes meet at an edge or corner; their values must agree.
    for lower_axis in range(grid.dims):
        for upper_axis in range(lower_axis + 1, grid.dims):
            for lower_face, lower_value in dirichlet_by_axis[lower_axis]:
                for upper_face, upper_value in dirichlet_by_axis[upper_axis]:
                    if any(
                        not math.isclose(
                            left,
                            right,
                            rel_tol=0.0,
                            abs_tol=value_tolerance,
                        )
                        for left, right in zip(lower_value, upper_value, strict=True)
                    ):
                        raise ValueError(
                            f"Conflicting Dirichlet values for bc.fields[{field_name!r}] "
                            f"on intersecting faces {lower_face} and {upper_face}."
                        )


def _validate_boundary_conditions(
    *,
    bc: BCConfig,
    grid: GridConfig,
    materials: MaterialsConfig,
    capabilities: ModelCapabilities,
    value_tolerance: float,
) -> BCConfig:
    """Validate the field-keyed BC policy against the model's boundary fields.

    An empty policy becomes all-periodic for every declared field.
    """
    specs = {spec.name: spec for spec in capabilities.boundary_fields}
    declared_fields = set(specs)

    if not bc.fields:
        bc = BCConfig(
            fields={
                name: FieldBCConfig.uniform("periodic", grid.dims)
                for name in sorted(declared_fields)
            }
        )
    else:
        configured_fields = set(bc.fields)
        if configured_fields != declared_fields:
            missing = sorted(declared_fields - configured_fields)
            extra = sorted(configured_fields - declared_fields)
            raise ValueError(
                "bc.fields must exactly match the resolved model's boundary fields; "
                f"missing={missing}, extra={extra}."
            )

    for field_name, spec in specs.items():
        _validate_boundary_field(
            field_name=field_name,
            field_config=bc.fields[field_name],
            components=_boundary_component_count(spec.components, materials),
            simplex=spec.simplex,
            unit_interval=spec.unit_interval,
            grid=grid,
            value_tolerance=value_tolerance,
        )
    return bc


class SimConfig(BaseModel):
    """Root configuration of a tipf simulation; unknown keys are rejected in every block."""

    model_config = ConfigDict(extra="forbid")

    version: Literal["2.0"] = "2.0"
    name: str

    grid: GridConfig
    bc: BCConfig = Field(default_factory=BCConfig)
    materials: MaterialsConfig
    time: TimeConfig
    physics: PhysicsConfig = Field(default_factory=PhysicsConfig)
    solver: SolverConfig = Field(default_factory=SolverConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    optimization: OptimizationConfig = Field(default_factory=OptimizationConfig)
    parallel: ParallelConfig = Field(default_factory=ParallelConfig)
    restart: RestartConfig = Field(default_factory=RestartConfig)
    allow_experimental: bool = Field(
        default=False,
        description=(
            "Run-level opt-in for options the schema marks experimental; required when any "
            "of them is set to a non-default value."
        ),
    )

    @model_validator(mode="after")
    def _validate_physics_model_capabilities(self) -> "SimConfig":
        """Cross-check ``physics`` and ``bc`` against the model's declared capabilities.

        An unknown model name surfaces the registry error listing every registered model.
        """
        from tipf.Models import registry as model_registry

        capabilities = model_registry.capabilities_of(self.physics.model)
        model_name = self.physics.model

        requested_ic = self.physics.initial_condition
        if requested_ic is not None:
            available = capabilities.initial_conditions
            if requested_ic not in available:
                if available:
                    choices = ", ".join(available)
                    hint = f"physics.model={model_name!r} accepts: {choices}."
                else:
                    hint = (
                        f"physics.model={model_name!r} declares no selectable initial "
                        "conditions; omit physics.initial_condition."
                    )
                raise ValueError(
                    f"physics.initial_condition={requested_ic!r} is not available for "
                    f"physics.model={model_name!r}. {hint}"
                )

        if self.physics.temperature is not None and not capabilities.isothermal:
            isothermal = ", ".join(model_registry.isothermal_names())
            raise ValueError(
                f"physics.temperature={self.physics.temperature!r} was set but "
                f"physics.model={model_name!r} carries no temperature field, so the "
                "value would be silently ignored. Remove physics.temperature; it is "
                f"consumed only by: {isothermal}."
            )

        if capabilities.n_phases is not None and capabilities.n_phases != self.materials.n_phases:
            raise ValueError(
                f"physics.model={self.physics.model!r} requires exactly "
                f"{capabilities.n_phases} phase(s); materials.n_phases="
                f"{self.materials.n_phases} does not match."
            )
        if (
            capabilities.n_species is not None
            and capabilities.n_species != self.materials.n_species
        ):
            raise ValueError(
                f"physics.model={self.physics.model!r} requires exactly "
                f"{capabilities.n_species} species; materials.n_species="
                f"{self.materials.n_species} does not match."
            )
        implicit = self.solver.implicit
        if (
            implicit is not None
            and implicit.concentration_update != "explicit"
            and self.materials.n_species == 0
        ):
            raise ValueError(
                f"solver.implicit.concentration_update={implicit.concentration_update!r} "
                "needs a model with a concentration field; "
                f"physics.model={self.physics.model!r} has no species. Use 'explicit' (the "
                "default)."
            )
        if self.physics.anisotropy.kind != "isotropic":
            if not capabilities.supports_anisotropy:
                raise ValueError(
                    f"physics.model={self.physics.model!r} does not support "
                    f"anisotropy (physics.anisotropy.kind="
                    f"{self.physics.anisotropy.kind!r} requested), but its "
                    "declared capabilities.supports_anisotropy=False. Set "
                    "physics.anisotropy.kind='isotropic'."
                )
            if self.grid.dims != 2:
                raise ValueError(
                    f"physics.anisotropy.kind={self.physics.anisotropy.kind!r} needs "
                    f"grid.dims=2, got {self.grid.dims}: the law rotates the interface normal "
                    "in the plane only."
                )
            if self.solver.kind != "explicit_fd":
                raise ValueError(
                    f"physics.anisotropy.kind={self.physics.anisotropy.kind!r} runs with "
                    f"solver.kind='explicit_fd' only, got {self.solver.kind!r}: the interface "
                    "normal jumps where the phase gradient vanishes, which an implicit residual "
                    "cannot resolve."
                )
            if cubic_interface_too_wide(self.grid.n_cells_interface, self.grid.space_step):
                width = self.grid.n_cells_interface * self.grid.space_step
                raise ValueError(
                    f"physics.anisotropy.kind={self.physics.anisotropy.kind!r} needs an interface "
                    f"no wider than {_MAX_CUBIC_INTERFACE_WIDTH:g} m; grid.n_cells_interface * "
                    f"grid.space_step is {width:g} m. In a wider one the law drops part of its "
                    "orientation-dependent driving term, because the phase gradients fall below "
                    "its fixed cut-off."
                )
            if self.physics.mechanical_coupling.enabled:
                raise ValueError(
                    f"physics.anisotropy.kind={self.physics.anisotropy.kind!r} together with "
                    "physics.mechanical_coupling.enabled=true is not supported."
                )
        self.bc = _validate_boundary_conditions(
            bc=self.bc,
            grid=self.grid,
            materials=self.materials,
            capabilities=capabilities,
            value_tolerance=_BC_VALIDATION_TOLERANCE[self.optimization.ti_type],
        )
        return self

    @model_validator(mode="after")
    def _admit_decomposition(self) -> "SimConfig":
        """Refuse a decomposition for combinations that have no distributed implementation."""
        reasons = x_slab_refusals(self)
        if reasons:
            raise ValueError(refusal_message(reasons))
        return self

    @model_validator(mode="after")
    def _admit_restart(self) -> "SimConfig":
        """Refuse checkpoints of a run whose driving force comes from outside TiPF, and a
        checkpoint folder in the shard folder of the output, which an x-slab run clears."""
        restart = self.restart
        shards = (self.output.directory / self.name / SHARD_DIR).resolve()
        for key in ("checkpoint_directory", "restart_from"):
            folder = getattr(restart, key)
            if folder is not None and folder.resolve().is_relative_to(shards):
                raise ValueError(
                    f"restart.{key}={str(folder)!r} is inside {str(shards)!r}, the folder of the "
                    "output shards, whose files a run deletes. Set another folder."
                )
        if self.physics.mechanical_coupling.enabled and (
            restart.checkpoint_frequency > 0 or restart.restart_from is not None
        ):
            raise ValueError(
                "restart does not support physics.mechanical_coupling.enabled=true: the state of "
                "the mechanical driving-force provider is not part of a TiPF checkpoint."
            )
        return self

    @model_validator(mode="after")
    def _require_experimental_opt_in(self) -> "SimConfig":
        """Refuse experimental options set without ``allow_experimental: true``, naming each path."""
        require_experimental_opt_in(self, allowed=self.allow_experimental)
        return self


__all__ = [
    "DEFAULT_TEMPERATURE_K",
    "AnisotropyConfig",
    "BCConfig",
    "BCKind",
    "BlockFallbackConfig",
    "ConcentrationLinearOptions",
    "FaceBCConfig",
    "FaceName",
    "FieldBCConfig",
    "GridConfig",
    "ImexOptions",
    "ImplicitOptions",
    "MaterialsConfig",
    "MechanicalCouplingConfig",
    "OptimizationConfig",
    "OutputConfig",
    "ParallelConfig",
    "PhaseInteractionParams",
    "PhaseSpeciesParams",
    "PhysicsConfig",
    "RestartConfig",
    "SimConfig",
    "SolverConfig",
    "SubcycleOptions",
    "TimeConfig",
    "resolve_initial_condition",
    "resolve_temperature",
]
