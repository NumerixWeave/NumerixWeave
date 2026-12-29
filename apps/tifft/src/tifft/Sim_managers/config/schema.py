"""Pydantic v2 configuration models for the tifft unified simulation manager.

``SimConfig`` is the root (grid, materials, microstructure, loading, physics, solver, output,
optimization, debug). Physics-agnostic types mirror tifem's (no app-to-app imports, INV-DG-2);
``MicrostructureConfig`` is tiprpo's class itself (identity, not a copy).
"""

from __future__ import annotations

import itertools
import math
import re
import warnings
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    PositiveInt,
    SerializerFunctionWrapHandler,
    ValidationError,
    field_validator,
    model_serializer,
    model_validator,
)
from pydantic_core import PydanticCustomError

from nw_capabilities.experimental import (
    experimental_field,
    experimental_values,
    require_experimental_opt_in,
)
from tifft.parallel.admission import refusal_message, x_slab_refusals
from tifft.Sim_managers.config.restart import restart_refusals
from tifft.Sim_managers.config.variational_energy import VariationalEqualGcInterfaceConfig
from tifft.Sim_managers.precision import MPS_F64_ERROR
from tiprpo.pre import (
    MicrostructureConfig as TiprpoMicrostructureConfig,
)

# Same class object as tiprpo's (identity, not a copy).
from tiprpo.pre.loading import evaluate_time_varying
from tisolvers.block_fallback import BlockFallback

MicrostructureConfig = TiprpoMicrostructureConfig
"""Re-export of ``tiprpo.pre.microstructure.schema.MicrostructureConfig``.

This is the *same class object* — not a copy or subclass. Callers can do::

    from tifft.Sim_managers.config.schema import MicrostructureConfig

and ``MicrostructureConfig is tiprpo.pre.microstructure.schema.MicrostructureConfig``
will be ``True``.
"""


def _error_at(message: str, value: Any, *location: str | int) -> ValidationError:
    """An error at ``location``, relative to the model whose validator raises it.

    A plain ``ValueError`` from a model validator points at the whole model.
    """
    return ValidationError.from_exception_data(
        "SimConfig",
        [{"type": PydanticCustomError("value_error", message), "loc": location, "input": value}],
    )


def resolve_torch_device(torch_device: str, *, allow_mps: bool = True) -> str:
    """Resolve ``optimization.torch_device`` to ``'cuda'``, ``'mps'`` or ``'cpu'``.

    ``'auto'`` tries cuda -> mps (only if ``allow_mps``; callers pass False for f64) -> cpu.
    Explicit values are availability-checked.

    Raises:
        ValueError: an explicit cuda/mps device is unavailable.
    """
    import torch

    if torch_device == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if allow_mps and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    if torch_device == "cpu":
        return "cpu"

    if torch_device == "cuda":
        if not torch.cuda.is_available():
            raise ValueError(
                "torch_device='cuda' requested but torch.cuda.is_available() is False. "
                "Use torch_device='auto' to fall back to MPS or CPU automatically, "
                "or set torch_device='cpu' to run on CPU."
            )
        return "cuda"

    if torch_device == "mps":
        if not torch.backends.mps.is_available():
            raise ValueError(
                "torch_device='mps' requested but torch.backends.mps.is_available() "
                "is False. Use torch_device='auto' to fall back to CPU automatically, "
                "or set torch_device='cpu' to run on CPU."
            )
        return "mps"

    raise ValueError(f"torch_device={torch_device!r} is not one of 'auto', 'cuda', 'mps', 'cpu'.")


class TimeVaryingValue(BaseModel):
    """Time-dependent loading value ``v(t)``, evaluated at the end time of each step.

    * ``ramp``: linear from ``start`` to ``end`` over ``[t_start, t_end]``, held outside it.
    * ``cosine_ramp``: the same end points with half-cosine easing,
      ``start + (end - start) * (1 - cos(pi * s)) / 2`` with ``s`` the ramp fraction.
    * ``cyclic``: ``amplitude * sin(2 * pi * frequency * t)``; both keys are required.
    * ``tabular``: piecewise-linear through ``table = [[t0, v0], [t1, v1], ...]`` (strictly
      increasing times), held at the first/last value outside the table.

    The evaluator is shared with tifem (:func:`tiprpo.pre.loading.evaluate_time_varying`). Keys
    that the chosen ``type`` would ignore are rejected rather than silently dropped.
    """

    model_config = ConfigDict(extra="forbid")

    type: Literal["ramp", "cosine_ramp", "cyclic", "tabular"]
    start: float = 0.0
    end: float = 0.0
    t_start: float = 0.0
    t_end: float = 0.0
    frequency: float | None = Field(default=None, gt=0)
    amplitude: float | None = None
    table: list[list[float]] | None = None

    @model_validator(mode="after")
    def _validate_keys_for_type(self) -> TimeVaryingValue:
        """Require the keys each type reads and reject the ones it would ignore."""
        ramp_keys = {"start", "end", "t_start", "t_end"}
        used = {
            "ramp": ramp_keys,
            "cosine_ramp": ramp_keys,
            "cyclic": {"frequency", "amplitude"},
            "tabular": {"table"},
        }[self.type]
        # A dumped value carries every key at its default; only a non-default unused key is
        # an authoring mistake.
        ignored = sorted(
            key
            for key in (self.model_fields_set - {"type"}) - used
            if getattr(self, key) != type(self).model_fields[key].default
        )
        if ignored:
            raise ValueError(
                f"loading value type={self.type!r} does not read {ignored}; it uses {sorted(used)}."
            )
        if self.type == "cyclic" and (self.frequency is None or self.amplitude is None):
            raise ValueError("loading value type='cyclic' requires both frequency and amplitude.")
        if self.type == "tabular":
            table = self.table or []
            if not table:
                raise ValueError("loading value type='tabular' requires a non-empty table.")
            if any(len(row) != 2 for row in table):
                raise ValueError("loading value table rows must be [time, value] pairs.")
            times = [row[0] for row in table]
            if any(t1 <= t0 for t0, t1 in itertools.pairwise(times)):
                raise ValueError(
                    f"loading value table times must be strictly increasing; got {times}."
                )
        return self

    def evaluate(self, t: float) -> float:
        """Value at time ``t`` (the shared evaluator in :mod:`tiprpo.pre.loading`)."""
        return evaluate_time_varying(
            self.type,
            t,
            start=self.start,
            end=self.end,
            t_start=self.t_start,
            t_end=self.t_end,
            frequency=self.frequency or 0.0,
            amplitude=self.amplitude or 0.0,
            table=self.table,
        )


class ElasticParams(BaseModel):
    """Elastic material parameters (E, nu, rho)."""

    model_config = ConfigDict(extra="forbid")

    E: float = Field(gt=0, description="Young's modulus")
    nu: float = Field(ge=0, lt=0.5, description="Poisson's ratio")
    rho: float = Field(gt=0, description="Density")


class BulkShearElasticParams(BaseModel):
    """Elastic material parameters as bulk and shear moduli (K, G, optional rho)."""

    model_config = ConfigDict(extra="forbid")

    K: float = Field(gt=0, description="Bulk modulus")
    G: float = Field(gt=0, description="Shear modulus")
    rho: float | None = Field(default=None, gt=0, description="Density (optional)")


class J2PlasticParams(BaseModel):
    """Finite-strain J2 (log-strain / Hencky) plasticity parameters with linear isotropic hardening.

    ``K``, ``mu`` bulk/shear moduli; ``tauy0`` initial Kirchhoff Mises yield stress; ``H >= 0`` hardening,
    ``tau_y = tauy0 + H ep`` (``H = 0`` perfectly plastic). Names follow GooseFFT / ``LogStrainJ2``.
    """

    model_config = ConfigDict(extra="forbid")

    K: float = Field(gt=0, description="Bulk modulus (Pa)")
    mu: float = Field(gt=0, description="Shear modulus (Pa)")
    H: float = Field(
        ge=0,
        description="Linear isotropic hardening modulus (Pa); H>=0 (H=0 = perfect plasticity)",
    )
    tauy0: float = Field(gt=0, description="Initial yield stress in Kirchhoff Mises measure (Pa)")


class FiberRupturePlaneParams(BaseModel):
    """Tensile fiber-rupture plane inside a pure yarn: a second, independent damage channel.

    Normal = fiber axis ``a`` (lattice frame, orthogonal to the transverse ``normal``); initiated by
    normal traction only (``f_t = X_t / sqrt(1 - B)``), then degrades under the full drive with
    ``G_c = G_Ic``. Regularized by a compact no-flux FD gradient on the yarn's voxels.
    Defaults: ``ell``/``kappa`` from the yarn PF block, ``crack_density='single_surface'``, ``beta = 100``.
    """

    model_config = ConfigDict(extra="forbid")

    formulation: Literal["cohesive_plane", "wu_nguyen_axial"] = Field(
        default="cohesive_plane",
        description=(
            "Fiber rupture formulation. 'cohesive_plane' preserves the existing "
            "penalty/opening model. 'wu_nguyen_axial' is the opt-in penalty-free "
            "Wu--Nguyen PF-CZM acting only on the tensile axial energy split."
        ),
    )
    softening: Literal["linear"] = Field(
        default="linear",
        description=(
            "Axial PF-CZM traction-separation shape. The qualified Wu--Nguyen route "
            "currently implements the paper's optimal linear law only."
        ),
    )

    fiber_axis: tuple[float, float, float] = Field(
        description="Fiber axis a (lattice frame, unitized downstream); the rupture-plane normal."
    )
    X_t: float = Field(gt=0, description="Fiber-direction tensile strength of the tow (MPa).")
    G_Ic: float = Field(
        gt=0, description="Fiber-rupture toughness per unit rupture surface (N/mm)."
    )
    ell: float | None = Field(
        default=None, gt=0, description="Regularization length of phi_F; default the yarn's ell."
    )
    kappa: float | None = Field(
        default=None,
        gt=0,
        description="Bulk residual of the fiber plane (kappa_Gamma,F = kappa/beta); default the yarn's kappa.",
    )
    beta: float = Field(
        default=100.0, gt=0, description="Dimensionless penalty of the fiber plane."
    )
    crack_density: Literal["voxel_band", "single_surface"] = Field(
        default="single_surface",
        description=(
            "eta_F when crack_spacing is not given: 'single_surface' (default, "
            "eta_F = 1/(c_alpha ell_F), mesh-objective) or 'voxel_band' (eta_F = 1/h_a)."
        ),
    )
    crack_spacing: float | None = Field(
        default=None, gt=0, description="Explicit fragmentation spacing s_F along a: eta_F = 1/s_F."
    )
    isolated_voxels: Literal["reject", "local_only"] = Field(
        default="reject",
        description=(
            "Policy for active voxels with no active compact stencil: "
            "'reject' (default) refuses the deck; 'local_only' runs the unregularized "
            "local law there and reports them in the coverage diagnostic."
        ),
    )
    drive_envelope: Literal["live", "step"] = Field(
        default="live",
        description=(
            "Drive H_F the bounded phi_F solve sees. 'live' (default): the current "
            "eta_F psi_F^0 of every stagger (irreversibility carried by the bounds alone). "
            "'step': the running maximum over the staggers of the CURRENT load step, reset "
            "at load-step start, so a voxel that ruptured earlier in the step keeps its "
            "drive when the rupture sheds its load; nothing is retained across steps. "
            "Diagnostic setting for the rupture/heal stagger cycle."
        ),
    )

    @field_validator("fiber_axis")
    @classmethod
    def _validate_axis(cls, value: tuple[float, float, float]) -> tuple[float, float, float]:
        arr = [float(v) for v in value]
        if len(arr) != 3 or not all(math.isfinite(v) for v in arr):
            raise ValueError("fiber_rupture.fiber_axis must be three finite components")
        if math.sqrt(sum(v * v for v in arr)) <= 0.0:
            raise ValueError("fiber_rupture.fiber_axis must be a non-zero vector")
        return (arr[0], arr[1], arr[2])

    @model_serializer(mode="wrap")
    def _omit_penalty_free_beta(self, handler: SerializerFunctionWrapHandler):
        """Keep wu_nguyen_axial dumps re-parseable: beta is rejected when set there.

        see lesson L509
        """
        data = handler(self)
        if self.formulation == "wu_nguyen_axial" and isinstance(data, dict):
            data.pop("beta", None)
        return data

    @model_validator(mode="after")
    def _validate_density_mode(self) -> FiberRupturePlaneParams:
        if self.crack_spacing is not None and self.crack_density == "single_surface":
            raise ValueError(
                "fiber_rupture: crack_spacing and crack_density='single_surface' are "
                "mutually exclusive (the fragmentation energy would be counted twice)."
            )
        if self.formulation == "wu_nguyen_axial":
            if self.crack_spacing is not None or self.crack_density != "single_surface":
                raise ValueError(
                    "fiber_rupture formulation='wu_nguyen_axial' represents one diffuse "
                    "rupture surface and requires crack_density='single_surface' with no "
                    "crack_spacing"
                )
            if "beta" in self.model_fields_set:
                raise ValueError(
                    "fiber_rupture formulation='wu_nguyen_axial' is penalty-free; remove beta"
                )
        return self


class YarnCohesiveParams(BaseModel):
    """Transverse fixed-crack cohesive plane inside a pure (yarn) material.

    The yarn keeps its exact anisotropic stiffness and fails across one fiber-parallel plane with
    ``normal`` (lattice frame). Mixed-mode law as on composite boxels (``sigma_n``, ``sigma_s``, ``G_IIc``,
    BK ``bk_eta``, penalty ``beta``); ``crack_spacing`` sets ``eta = 1/s_c`` (None: one plane per voxel).
    """

    model_config = ConfigDict(extra="forbid")

    normal: tuple[float, float, float] = Field(
        description="Crack-plane normal in the lattice frame (unitized downstream)."
    )
    crack_density: Literal["voxel_band", "single_surface"] = Field(
        default="voxel_band",
        description=(
            "How the smeared crack density eta_Gamma is set when crack_spacing is "
            "not given. 'voxel_band' (default): one plane per voxel across the "
            "voxel extent along the normal, eta = 1/h_n -- MESH-DEPENDENT, the "
            "dissipated energy per volume scales with the voxel size. "
            "'single_surface': eta = 1/(c_alpha*ell), one macroscopic rupture surface "
            "regularized over the band, so Gc_pf = Gc per unit crack area by "
            "construction (mesh-objective). Mutually exclusive with crack_spacing, "
            "which is the distributed-fragmentation interpretation (a physical spacing)."
        ),
    )
    crack_spacing: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Distributed-fragmentation crack spacing s_c along the normal (length): "
            "eta_Gamma = 1/s_c. A PHYSICAL spacing, never the voxel size. None = use "
            "crack_density."
        ),
    )
    sigma_n: float = Field(gt=0, description="Transverse tensile strength of the yarn plane (MPa).")

    @model_validator(mode="after")
    def _validate_density_mode(self) -> YarnCohesiveParams:
        if self.crack_spacing is not None and self.crack_density == "single_surface":
            raise ValueError(
                "yarn_cohesive: crack_spacing (distributed fragmentation) and "
                "crack_density='single_surface' are mutually exclusive; the two "
                "interpretations cannot be summed into one field without counting the "
                "fragmentation energy twice inside the band."
            )
        return self

    sigma_s: float | None = Field(
        default=None, gt=0, description="Shear strength of the plane (MPa); default sigma_n."
    )
    G_IIc: float | None = Field(
        default=None, gt=0, description="Shear toughness (absolute); default Gc (= G_Ic)."
    )
    bk_eta: float = Field(default=1.0, gt=0, description="Benzeggagh-Kenane exponent.")
    beta: float = Field(default=100.0, gt=0, description="Dimensionless penalty.")
    fiber_rupture: FiberRupturePlaneParams | None = Field(
        default=None,
        description=(
            "Optional tensile fiber-rupture plane: a second, "
            "independent damage channel on this yarn's voxels with normal = fiber axis. "
            "None = the transverse plane alone."
        ),
        json_schema_extra=experimental_field(),
    )

    @field_validator("normal")
    @classmethod
    def _validate_normal(cls, value: tuple[float, float, float]) -> tuple[float, float, float]:
        arr = [float(v) for v in value]
        if len(arr) != 3 or not all(math.isfinite(v) for v in arr):
            raise ValueError("yarn_cohesive.normal must be three finite components")
        if math.sqrt(sum(v * v for v in arr)) <= 0.0:
            raise ValueError("yarn_cohesive.normal must be a non-zero vector")
        return (arr[0], arr[1], arr[2])

    @model_validator(mode="after")
    def _validate_fiber_axis_orthogonal(self) -> YarnCohesiveParams:
        fib = self.fiber_rupture
        if fib is None:
            return self
        n = self.normal
        a = fib.fiber_axis
        nn = math.sqrt(sum(v * v for v in n))
        aa = math.sqrt(sum(v * v for v in a))
        cos = abs(sum(x * y for x, y in zip(n, a, strict=True))) / (nn * aa)
        if cos > 1e-6:
            raise ValueError(
                "yarn_cohesive.fiber_rupture.fiber_axis must be orthogonal to the transverse "
                f"normal (the transverse plane is fiber-parallel); |cos| = {cos:.3e}."
            )
        return self


_PF_DERIVED_COEFFICIENTS = frozenset({"m", "a1", "a2", "a3", "c_alpha"})


def _canonical_missing_coefficients(params: BaseModel) -> list[str]:
    """``xi``, ``a1``, ``a2`` a canonical card leaves unset (``xi`` has a field default, so it
    counts as set only when given)."""
    missing = [] if "xi" in params.model_fields_set else ["xi"]
    return missing + [name for name in ("a1", "a2") if getattr(params, name) is None]


class PFParams(BaseModel):
    """Phase-field fracture parameters for a single damage mechanism.

    ``model``: ``canonical`` (raw coefficients), ``at2_miehe`` (xi = 0), ``wu_pfczm`` (Wu coefficients
    from Gc, ell, E, ft and the softening law). Only ``xi`` in {0, 1, 2} validates. ``canonical``
    selects no law, so it requires ``xi``, ``a1`` and ``a2``; ``m``, ``a3`` and ``c_alpha`` default
    to the ``UniPF_Frac.fill_params`` values (2, 0, and 0 = computed from ``xi``).
    """

    model_config = ConfigDict(extra="forbid")

    model: Literal["canonical", "at2_miehe", "wu_pfczm", "smeared_cohesive"] = Field(
        default="canonical", json_schema_extra=experimental_values("smeared_cohesive")
    )
    yarn_cohesive: YarnCohesiveParams | None = Field(
        default=None,
        description=(
            "Transverse fixed-crack cohesive plane inside this (pure) material; "
            "requires model='smeared_cohesive'."
        ),
    )
    Gc: float = Field(gt=0, allow_inf_nan=False, description="Critical energy release rate")
    ell: float = Field(gt=0, allow_inf_nan=False, description="Length scale parameter")
    ell_axes: tuple[float, float, float] | None = Field(
        default=None,
        json_schema_extra=experimental_field(),
        description=(
            "OPT-IN anisotropic regularization lengths (ell_x, ell_y, ell_z) "
            "in x, y, z order. None (the default) keeps the scalar 'ell' path "
            "untouched, and an all-equal triplet routes back to it. Intended "
            "for grids whose voxel spacing is anisotropic enough that 'ell' "
            "spans fewer than ~2 cells on the coarse axis; the effective Gc "
            "stays orientation independent by construction. Requires "
            "model='canonical' and xi=1.0 (AT1). The per-axis ratio "
            "ell_axes / ell is one grid-wide setting, so every phase-field "
            "material must give the same ratio, and the PFF materials need "
            "distinct (Gc, ell) so they use the heterogeneous assembly."
        ),
    )
    kappa: float = Field(ge=0, default=1e-8, description="Residual stiffness")
    xi: float = Field(
        ge=0,
        le=2,
        default=1.0,
        description=(
            "Geometric crack-function selector: xi=0 for AT2/Miehe, xi=1 "
            "for AT1, and xi=2 for PF-CZM/Wu. Intermediate values are not "
            "supported. Required with model='canonical'; the presets set it."
        ),
    )
    ft: float | None = Field(
        default=None,
        gt=0,
        description="Tensile strength required by model='wu_pfczm'",
    )
    softening: Literal["linear", "exponential", "cornelissen"] = "linear"
    m: float = Field(ge=0, default=2.0, description="PF degradation exponent")
    a1: float | None = Field(
        default=None, description="Degradation coefficient a1 (required with model='canonical')"
    )
    a2: float | None = Field(
        default=None, description="Degradation coefficient a2 (required with model='canonical')"
    )
    a3: float | None = Field(default=None, description="Degradation coefficient a3 (absent = 0)")
    eta_d: float = Field(
        ge=0,
        default=1e-6,
        description=(
            "Stored with the phase-field coefficients; no tifft solver reads it, so it has no "
            "effect on a run. It is not a viscous regularization: use solver.damage.viscosity."
        ),
    )
    c_alpha: float = Field(
        ge=0,
        default=0.0,
        description="Normalization constant (0 = auto-computed by UniPF_Frac)",
    )
    dev_degradation_beta: float = Field(
        gt=0,
        allow_inf_nan=False,
        default=1.0,
        description=(
            "OPT-IN rate scaling of a SECOND degradation function applied to "
            "the traceless (deviatoric) modes of the modal-Amor split, from the "
            "SAME single damage variable: omega_dev(phi) = omega(phi)**beta, so "
            "g_dev(phi) = kappa + (1-kappa)*omega(phi)**beta. beta > 1 degrades "
            "the deviatoric branch FASTER than the traceful one, beta < 1 "
            "SLOWER, and beta = 1.0 (the default) switches the second function "
            "off entirely -- a bit-identical single-g run. Requires "
            "mechanical_degradation='modal_amor'; no other split reads it."
        ),
    )

    @field_validator("dev_degradation_beta")
    @classmethod
    def _warn_extreme_dev_degradation_beta(cls, value: float) -> float:
        """Accept any positive beta, but warn outside [0.25, 4.0] (almost inert or almost a step)."""
        if not 0.25 <= value <= 4.0:
            warnings.warn(
                "PFParams.dev_degradation_beta="
                f"{value!r} is far outside the studied band [0.25, 4.0]; "
                "omega(phi)**beta is then nearly inert or nearly a step "
                "function. Accepted, but check that this is intended.",
                UserWarning,
                stacklevel=2,
            )
        return value

    @field_validator("xi")
    @classmethod
    def _validate_supported_xi(cls, value: float) -> float:
        """Accept only the explicitly supported geometric families."""
        if not any(abs(value - allowed) <= 1e-12 for allowed in (0.0, 1.0, 2.0)):
            raise ValueError(f"PFParams.xi must be one of {{0.0, 1.0, 2.0}}; got {value!r}")
        return value

    @model_validator(mode="after")
    def _validate_ell_axes(self) -> PFParams:
        """Anisotropic ``ell_axes`` require AT1 (canonical, xi = 1); the mass term is unvalidated otherwise."""
        if self.ell_axes is None:
            return self
        if type(self) is not PFParams:
            raise _error_at(
                "composite_boxel.pf.ell_axes is not supported; per-axis lengths are wired "
                "for materials[].PF_model.params only.",
                self.ell_axes,
                "ell_axes",
            )
        for axis, value in zip("xyz", self.ell_axes, strict=True):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(
                    f"PFParams.ell_axes[{axis}] must be finite and strictly positive; got {value!r}"
                )
        if self.model != "canonical":
            raise ValueError(
                f"PFParams.ell_axes requires model='canonical'; got model={self.model!r}"
            )
        if abs(self.xi - 1.0) > 1e-12:
            raise ValueError(f"PFParams.ell_axes requires xi=1.0 (AT1); got xi={self.xi!r}")
        return self

    @model_serializer(mode="wrap")
    def _omit_derived_coefficients(self, handler: SerializerFunctionWrapHandler):
        """Keep non-canonical dumps re-parseable: the coefficients are rejected when set there.

        see lesson L509
        """
        data = handler(self)
        if self.model != "canonical" and isinstance(data, dict):
            for name in _PF_DERIVED_COEFFICIENTS:
                data.pop(name, None)
        return data

    @model_validator(mode="after")
    def _validate_parameterization(self) -> PFParams:
        if self.yarn_cohesive is not None:
            if type(self) is not PFParams:
                raise _error_at(
                    "yarn_cohesive is a material PF_model block (a pure yarn phase); "
                    "composite_boxel.pf carries the interface family directly.",
                    self.yarn_cohesive.model_dump(mode="json"),
                    "yarn_cohesive",
                )
            if self.model != "smeared_cohesive":
                raise ValueError("PFParams.yarn_cohesive requires model='smeared_cohesive'")
        if self.model == "smeared_cohesive":
            if type(self) is PFParams:
                # pure-material carrier: yarn transverse cohesive plane (xi=2, linear softening)
                if self.yarn_cohesive is None:
                    raise ValueError(
                        "model='smeared_cohesive' on a material PF_model requires the "
                        "'yarn_cohesive' block (crack-plane normal and sigma_n); the "
                        "composite-boxel interface family is configured under "
                        "composite_boxel.pf instead."
                    )
                if self.ft is not None:
                    raise ValueError(
                        "model='smeared_cohesive' takes the strength as "
                        "yarn_cohesive.sigma_n, not ft"
                    )
                if "xi" not in self.model_fields_set:
                    self.xi = 2.0
                elif abs(self.xi - 2.0) > 1e-12:
                    raise ValueError("model='smeared_cohesive' requires xi=2.0")
                if self.ell_axes is not None:
                    raise ValueError(
                        "model='smeared_cohesive' is the xi=2 family; ell_axes requires xi=1"
                    )
                conflicts = self.model_fields_set.intersection(_PF_DERIVED_COEFFICIENTS)
                if conflicts:
                    raise ValueError(
                        "model='smeared_cohesive' derives its low-level coefficients; remove: "
                        + ", ".join(sorted(conflicts))
                    )
                return self
            # CompositeBoxelPFParams validates its own family
            return self
        if self.model == "canonical":
            if self.ft is not None:
                raise ValueError("PFParams.ft requires model='wu_pfczm'")
            missing = _canonical_missing_coefficients(self)
            if missing:
                from ticonstit.PFF.normalize_pf_params import canonical_coefficients_message

                presets = ("at2_miehe", "wu_pfczm", "smeared_cohesive")
                raise ValueError(canonical_coefficients_message(missing, presets=presets))
            return self

        if self.model == "at2_miehe":
            if "xi" not in self.model_fields_set:
                self.xi = 0.0
            elif abs(self.xi) > 1e-12:
                raise ValueError("model='at2_miehe' requires xi=0.0")
            if self.ft is not None:
                raise ValueError("PFParams.ft requires model='wu_pfczm'")
            conflicts = self.model_fields_set.intersection(_PF_DERIVED_COEFFICIENTS)
            if conflicts:
                raise ValueError(
                    "model='at2_miehe' derives its low-level coefficients; remove: "
                    + ", ".join(sorted(conflicts))
                )
            return self

        if "xi" not in self.model_fields_set:
            self.xi = 2.0
        elif abs(self.xi - 2.0) > 1e-12:
            raise ValueError("model='wu_pfczm' requires xi=2.0")
        if self.ft is None:
            raise ValueError("model='wu_pfczm' requires ft")
        conflicts = self.model_fields_set.intersection(_PF_DERIVED_COEFFICIENTS)
        if conflicts:
            raise ValueError(
                "model='wu_pfczm' derives its low-level coefficients; remove: "
                + ", ".join(sorted(conflicts))
            )
        return self


def pf_params_for_builder(params: PFParams) -> dict[str, Any]:
    """``params.model_dump`` as ticonstit's ``normalize_pf_params`` argpack.

    Identity except for ``yarn_cohesive``, folded into the ``smeared_cohesive`` argpack (geometry is
    dropped). Shared by ``MaterialFactory`` and ``MaterialDomainManager`` so they never disagree.
    """
    raw = params.model_dump(exclude_none=True)
    yarn = params.yarn_cohesive
    if yarn is None:
        return raw
    raw.pop("yarn_cohesive", None)
    raw["model"] = "smeared_cohesive"
    for key in ("sigma_n", "sigma_s", "G_IIc", "bk_eta", "beta"):
        value = getattr(yarn, key)
        if value is not None:
            raw[key] = float(value)
    return raw


def yarn_reference_modulus(elastic: Any, normal_xyz) -> float | None:
    """Calibration-only reference modulus ``E_n = n.C.n.n.n`` of an anisotropic yarn carrier, else None."""
    if not isinstance(elastic, ElasticAnisotropicParams):
        return None
    from ticonstit.utils.elastic_tensor import voigt_pattern1_to_tensor4

    C4 = voigt_pattern1_to_tensor4(np.asarray(elastic.C_voigt, dtype=np.float64))
    n = np.asarray(normal_xyz, dtype=np.float64)
    n = n / np.linalg.norm(n)
    return float(np.einsum("p,q,pqrs,r,s->", n, n, C4, n, n))


class CoupledPFParams(BaseModel):
    """Phase-field parameters for coupled ASB + SPALL dual damage."""

    model_config = ConfigDict(extra="forbid")

    asb: PFParams
    spall: PFParams


class PFModelParams(BaseModel):
    """Phase-field fracture model parameters.

    ``params`` is a ``PFParams`` (``coupled``: ``CoupledPFParams`` with ``asb``/``spall``). ``modal_amor``
    (experimental stiffness-eigenmode split, Amor limit) must be a matched pair: ``pf_type`` and
    ``mechanical_degradation`` both ``modal_amor``, unless ``allow_split_mismatch`` (recorded in the
    manifest). ``combo_scalar_fallback`` lets a modal-Amor phase feed ComBo boxels via ``g(phi) C_eff``.
    On ComBo decks ``spectral`` applies to pure voxels only; composite boxels use ``g(phi) C_eff``.
    """

    model_config = ConfigDict(extra="forbid")

    pf_type: Literal["asb", "spall", "spectral", "modal_amor", "coupled"] = Field(
        default="asb", json_schema_extra=experimental_values("modal_amor")
    )
    mechanical_degradation: Literal["isotropic", "spectral", "modal_amor"] = Field(
        default="isotropic",
        description=(
            "'spectral' selects the full Miehe tension/compression split for "
            "this material's stress and tangent. 'modal_amor' selects the "
            "experimental stiffness-eigenmode split (Amor isotropic limit), "
            "which also accepts an anisotropic stiffness and must be paired "
            "with pf_type='modal_amor'. On a composite-boxel deck either "
            "applies to this phase's PURE voxels only; composite boxels that "
            "consume the phase stay on the homogenized isotropic g(phi)*C_eff "
            "path by design (see the class docstring)."
        ),
        json_schema_extra=experimental_values("modal_amor"),
    )
    allow_split_mismatch: bool = Field(
        default=False,
        json_schema_extra=experimental_field(),
        description=(
            "EXPERIMENTAL escape hatch: allow modal_amor on one of pf_type / "
            "mechanical_degradation without the other. It gates exactly the "
            "matched-pair check and nothing else; a mismatched run gets two "
            "independent decompositions and knowingly breaks "
            "sigma = d psi / d eps. The run manifest records it."
        ),
    )
    # ``params.dev_degradation_beta`` is modal-Amor-only, like ``combo_scalar_fallback``
    combo_scalar_fallback: bool = Field(
        default=False,
        description=(
            "Disclosed opt-in: when this phase carries "
            "mechanical_degradation='modal_amor' AND is also referenced by a "
            "composite-boxel (ComBo) pair/mixture descriptor, the default is "
            "fail-closed (material_factory._combo_phase_rejection_reasons "
            "rejects it) because the composite C_eff modal split is not "
            "implemented. Setting this true explicitly discloses that "
            "the composite boxels this phase feeds fall back to the "
            "homogenized scalar g(phi)*C_eff path (the same one the Miehe/ "
            "spectral split already uses on ComBo media); this phase's own "
            "PURE voxels are unaffected and still take the full modal-Amor "
            "split. Settable ONLY when mechanical_degradation='modal_amor' -- "
            "every other split reaches its own composite treatment through a "
            "different, already-supported mechanism and does not need this "
            "flag."
        ),
    )
    params: PFParams | CoupledPFParams | None = None

    @model_validator(mode="after")
    def _check_coupled_params(self) -> PFModelParams:
        """Coupled PFF requires CoupledPFParams with asb + spall."""
        if self.mechanical_degradation == "spectral" and self.pf_type == "coupled":
            raise ValueError(
                "mechanical_degradation='spectral' requires one phase-field damage "
                "variable; pf_type='coupled' carries distinct ASB and spall damage."
            )
        if self.mechanical_degradation == "modal_amor" and self.pf_type == "coupled":
            # not overridable: two damage variables cannot feed one split
            raise ValueError(
                "mechanical_degradation='modal_amor' requires one phase-field damage "
                "variable; pf_type='coupled' carries distinct ASB and spall damage. "
                "allow_split_mismatch does not lift this."
            )
        if self.pf_type == "coupled" and self.params is not None:
            if not isinstance(self.params, CoupledPFParams):
                raise ValueError(
                    "pf_type='coupled' requires params with 'asb' and 'spall' sub-sections"
                )
        elif self.pf_type in ("asb", "spall", "spectral", "modal_amor") and self.params is not None:
            if isinstance(self.params, CoupledPFParams):
                raise ValueError(
                    f"pf_type='{self.pf_type}' requires flat PFParams (Gc, ell, ...), "
                    "not coupled params"
                )
        return self

    @model_validator(mode="after")
    def _check_yarn_cohesive_carrier(self) -> PFModelParams:
        """The yarn cohesive plane uses the spall slot with scalar (isotropic) mechanics only."""
        params = self.params
        if not isinstance(params, PFParams) or params.yarn_cohesive is None:
            return self
        if self.pf_type != "spall":
            raise ValueError(
                "PF_model.params.yarn_cohesive requires pf_type='spall' (the cohesive "
                f"History kernel replaces the drive); got pf_type={self.pf_type!r}."
            )
        if self.mechanical_degradation != "isotropic":
            raise ValueError(
                "PF_model.params.yarn_cohesive requires mechanical_degradation="
                "'isotropic': the yarn stiffness is degraded only through the crack "
                f"plane; got {self.mechanical_degradation!r}."
            )
        return self

    @model_validator(mode="after")
    def _check_dev_degradation_beta_requires_modal_amor(self) -> PFModelParams:
        """``dev_degradation_beta != 1`` requires the full modal-Amor matched pair (no mismatch override)."""
        params = self.params
        blocks = []
        if isinstance(params, CoupledPFParams):
            blocks = [("asb", params.asb), ("spall", params.spall)]
        elif params is not None:
            blocks = [("", params)]
        for label, block in blocks:
            beta = getattr(block, "dev_degradation_beta", 1.0)
            if beta == 1.0:
                continue
            where = f"params.{label}." if label else "params."
            missing = [
                field
                for field, value in (
                    ("mechanical_degradation", self.mechanical_degradation),
                    ("pf_type", self.pf_type),
                )
                if value != "modal_amor"
            ]
            if missing:
                raise ValueError(
                    f"{where}dev_degradation_beta={beta!r} requires the matched "
                    f"modal_amor pair; {' and '.join(missing)} must also be "
                    "'modal_amor'. The second degradation function acts on the "
                    "modal-Amor split's traceless modes -- no other mechanical "
                    "split has that mode set, and no other drive adapter can "
                    "separate the traceful and traceless halves of psi+. "
                    f"Got pf_type={self.pf_type!r}, "
                    f"mechanical_degradation={self.mechanical_degradation!r}. "
                    "allow_split_mismatch does not lift this."
                )
        return self

    @model_validator(mode="after")
    def _check_modal_amor_matched_pair(self) -> PFModelParams:
        """Reject a half-selected modal-Amor split unless ``allow_split_mismatch``."""
        drive = self.pf_type == "modal_amor"
        mechanics = self.mechanical_degradation == "modal_amor"
        if drive == mechanics:
            return self
        if self.allow_split_mismatch:
            return self
        selected = "pf_type='modal_amor'" if drive else "mechanical_degradation='modal_amor'"
        missing = "mechanical_degradation" if drive else "pf_type"
        raise ValueError(
            f"{selected} requires the matched pair: set {missing}='modal_amor' too. "
            "The modal-Amor drive and mechanics must read ONE stiffness "
            "decomposition or sigma = d psi / d eps is silently violated "
            f"(currently pf_type={self.pf_type!r}, "
            f"mechanical_degradation={self.mechanical_degradation!r}). Set "
            "allow_split_mismatch=true to break that identity on purpose; the "
            "manifest will record it."
        )

    @model_validator(mode="after")
    def _check_combo_scalar_fallback(self) -> PFModelParams:
        """``combo_scalar_fallback`` is valid only with ``mechanical_degradation='modal_amor'``."""
        if self.combo_scalar_fallback and self.mechanical_degradation != "modal_amor":
            raise ValueError(
                "combo_scalar_fallback=True requires "
                "mechanical_degradation='modal_amor'; got "
                f"mechanical_degradation={self.mechanical_degradation!r}. Every "
                "other split reaches its own composite treatment through a "
                "different, already-supported mechanism (e.g. the Miehe "
                "hybrid preset's named guard-(b) exemption) and does not need "
                "this opt-in."
            )
        return self


IrreversibilityMode = Literal["auto", "bounds", "history", "hybrid_history"]
ResolvedIrreversibilityMode = Literal["bounds", "history", "hybrid_history"]

# Single classification authority for bound-constrained phase solvers.
BOX_CONSTRAINED_DAMAGE_SOLVERS: frozenset[str] = frozenset(
    {"fista", "pdas_cg", "pdas_vi", "hybrid", "lbfgs_b"}
)

#: Phase solvers that minimise the channel energy directly (one bounded minimisation per stagger).
ENERGY_MINIMISING_DAMAGE_SOLVERS: frozenset[str] = frozenset({"lbfgs_b"})


def resolve_damage_irreversibility(
    requested: IrreversibilityMode,
    solver_type: str,
) -> ResolvedIrreversibilityMode:
    """Resolve ``auto`` and reject solver/irreversibility combinations that double count.

    Bounded solvers carry irreversibility on ``phi``; ``history``/``hybrid_history`` need unconstrained CG.
    """
    bounded = str(solver_type) in BOX_CONSTRAINED_DAMAGE_SOLVERS
    if requested == "auto":
        return "bounds" if bounded else "history"
    if requested == "bounds":
        if not bounded:
            raise ValueError("irreversibility='bounds' requires a box-constrained phase solver.")
        return "bounds"
    if requested in ("history", "hybrid_history"):
        if solver_type != "cg":
            raise ValueError(
                f"irreversibility={requested!r} requires the unconstrained "
                "phi_solver.type='cg'; combining retained history with a "
                "box-constrained solver imposes irreversibility twice."
            )
        return requested
    raise ValueError(f"Unknown irreversibility mode {requested!r}.")


_LIPSCHITZ_POLICY_FIELDS = frozenset({"lipschitz_mode", "lipschitz_value", "lipschitz_safety"})


class PhiSolverConfig(BaseModel):
    """Phase-field sub-solver configuration."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["cg", "fista", "pdas_cg", "pdas_vi", "hybrid", "lbfgs_b"] = Field(
        default="pdas_cg",
        description=(
            "Inner phase-field solver. 'cg' solves the linearised phase equation once per "
            "stagger without bounds, with irreversibility from the retained history; it is "
            "valid only when every phase-field family has a quadratic convex local energy "
            "(AT2 with omega = (1-d)^2, model='at2_miehe'), and SimConfig refuses it otherwise. "
            "The others solve on [phi_prev, 1] and accept every family; 'pdas_cg' (default) is "
            "the active-set CG route."
        ),
    )
    rtol: float = Field(default=1e-8, gt=0)
    maxiter: int = Field(default=500, gt=0)
    active_frac_cap: float | None = Field(
        default=None,
        gt=0,
        le=1,
        description=(
            "FISTA relief valve: exit UNCONVERGED (stop_reason=active_frac_cap) "
            "once the residual-active set exceeds this fraction of the lattice "
            "(broad nucleation); the staggered loop spreads the damage work. "
            "None = off."
        ),
    )
    atol_state: float | None = Field(
        default=None,
        gt=0,
        description=(
            "State-aware absolute stopping tolerance for the damage solve: "
            "converge once min(||r||_inf, ||r||_2/sqrt(N_active)) < atol_state, "
            "with N_active the number of phi dofs the box constraint is not "
            "pinning. Guards the localisation failure mode where ||r||_2 picks "
            "up a sqrt(N_active) factor and a fixed 'rtol' becomes "
            "unreachable, burning the whole iteration budget on a flat "
            "residual plateau. None (default) = off, legacy 'rtol' only. "
            "Accepted by the 'fista' and 'pdas_vi' solvers. When FISTA's "
            "natural-map certificate is active, this is only an early "
            "uncertified work-limit exit; it cannot report convergence."
        ),
    )
    dtol: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Iterate-change ('stopped moving') stopping tolerance for the "
            "damage solve: converge once max|delta phi| < dtol. An ABSOLUTE "
            "displacement test — pick it against the scale of phi in [0, 1] "
            "(1e-6..1e-8 is meaningful) and keep 'rtol' set so a genuinely "
            "converged solve reports the stronger reason. When FISTA's "
            "natural-map certificate is active, this is only an early "
            "uncertified work-limit exit. None (default) = off. Accepted by "
            "the 'fista' solver only."
        ),
    )
    stop_units: Literal["step", "gradient"] = Field(
        default="step",
        description=(
            "Units of the projected residual the bounded solvers' stopping tests "
            "(rtol / atol_state) are evaluated in. 'step' (default, legacy): the "
            "residual of one FISTA step, i.e. the gradient divided by the Lipschitz "
            "constant — a tolerance in these units is a gradient tolerance of L*tol, "
            "which on a stiff channel (L ~ 3e4) makes 1e-6 fire at a gradient of 0.03 "
            "and returns iterates 5e-2 off in phi. 'gradient': the KKT residual in the "
            "operator's own units, identical for fista / hybrid / pdas_cg / pdas_vi, so "
            "one atol_state means the same thing for every solver. For pdas_cg and "
            "hybrid 'gradient' requires atol_state (it replaces the absolute free-set "
            "CG residual test that a ||b||-relative CG stop could never satisfy)."
        ),
    )
    atol_state_units: Literal["absolute", "a0"] = Field(
        default="absolute",
        description=(
            "Units of atol_state (and inner_atol). 'absolute' (default, legacy): the "
            "number is used as given. 'a0': the number is a fraction of the local "
            "phase-field residual scale a0 = max over PFF domains of "
            "gc_scale * Gc / (c_alpha * ell) — the coefficient of the crack-surface "
            "residual — so the knob is dimensionless and the same value means the same "
            "convergence on every deck and every channel (channel 0 uses the bridge's "
            "scale, each fiber channel its family's). Meaningful with stop_units='gradient'; "
            "the operator owner must expose a residual-scale provider (the production "
            "bridge does; override mode must use 'absolute'). For a certificate-enabled "
            "FISTA solve the natural map already divides by a0, so atol_state remains "
            "dimensionless and is not multiplied by a0 again."
        ),
    )
    inner_maxiter: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Krylov iterations per active-set step (pdas_cg max_cg_iter, hybrid "
            "cg_max_iter, pdas_vi inner_maxiter). None (default, legacy) = maxiter."
        ),
    )
    inner_rtol: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Relative tolerance of the inner Krylov solve (pdas_cg tol_cg, hybrid "
            "cg_tol, pdas_vi inner_rtol). None (default, legacy) = rtol."
        ),
    )
    inner_atol: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Absolute residual floor of the inner Krylov solve (pdas_cg / hybrid "
            "masked CG, pdas_vi inner solver): stop at max(inner_atol, inner_rtol*r0) "
            "instead of relative to ||b||. Pair with atol_state (e.g. 0.1*atol_state)."
        ),
    )
    warmup_iters: int | None = Field(
        default=None,
        gt=0,
        description=(
            "hybrid only: FISTA warm-up iterations before the PDAS stage. None "
            "(default, legacy) = maxiter, which makes the warm-up the whole budget."
        ),
    )
    # 'none' and 'diagonal' both run unpreconditioned CG today; 'history_spectral' installs the
    # frozen homogeneous spectral inverse for the AT2 history operator (type='cg' only).
    preconditioner: Literal["none", "diagonal", "history_spectral"] = Field(
        default="diagonal", json_schema_extra=experimental_values("history_spectral")
    )
    inner_method: Literal["cg", "minres", "gmres"] = Field(
        default="cg",
        description="Inner Krylov method for PDAS-VI solves.",
    )
    reduction_mode: Literal["pairwise", "kahan"] = Field(
        default="kahan",
        description=(
            "Dot-product reduction mode forwarded to the damage-solver "
            "constructors (FISTA / PDAS-CG / PDAS-VI / hybrid). 'kahan' is "
            "the two-phase partitioned reduction — both faster and more "
            "accurate than the legacy single-scalar atomic 'pairwise' "
            "accumulation on CPU."
        ),
    )
    diagonal_preconditioner: bool = Field(
        default=False,
        description="Opt-in FISTA mass-plus-gradient majorizer for constant-null gradient operators.",
    )
    lipschitz_mode: Literal["analytic", "power", "fixed"] = Field(
        default="power",
        description=(
            "FISTA Lipschitz-estimation policy: 'power' estimates the bound, "
            "'analytic' obtains the operator-derived bound, and 'fixed' uses "
            "lipschitz_value."
        ),
    )
    lipschitz_value: float | None = Field(
        default=None,
        gt=0,
        description="Required positive Lipschitz bound when lipschitz_mode='fixed'.",
    )
    lipschitz_safety: float = Field(
        default=1.05,
        ge=1.0,
        description="Safety factor applied to the analytic FISTA Lipschitz bound.",
    )

    @model_serializer(mode="wrap")
    def _omit_non_fista_lipschitz_policy(self, handler: SerializerFunctionWrapHandler):
        """Keep non-FISTA dumps re-parseable: the policy fields are rejected when set there.

        see lesson L508
        """
        data = handler(self)
        if self.type != "fista" and isinstance(data, dict):
            for name in _LIPSCHITZ_POLICY_FIELDS:
                data.pop(name, None)
        return data

    @model_validator(mode="after")
    def _validate_lipschitz_policy(self) -> PhiSolverConfig:
        """Fail closed when a FISTA-only Lipschitz policy cannot be honoured."""
        if self.diagonal_preconditioner and (
            self.type != "fista"
            or self.lipschitz_mode != "analytic"
            or self.stop_units != "gradient"
        ):
            raise ValueError(
                "diagonal_preconditioner requires FISTA, analytic bound, gradient stopping"
            )
        explicit_policy_fields = self.model_fields_set.intersection(_LIPSCHITZ_POLICY_FIELDS)
        if self.type != "fista" and explicit_policy_fields:
            raise ValueError("Lipschitz policy fields are supported only by type='fista'.")
        if self.lipschitz_mode == "fixed" and self.lipschitz_value is None:
            raise ValueError("lipschitz_mode='fixed' requires lipschitz_value.")
        if self.lipschitz_mode != "fixed" and self.lipschitz_value is not None:
            raise ValueError("lipschitz_value is only valid when lipschitz_mode='fixed'.")
        return self

    @model_validator(mode="after")
    def _validate_stop_knobs(self) -> PhiSolverConfig:
        """Stop-unit / inner-solve knobs are valid only on the solvers that read them."""
        bounded = self.type in ("fista", "pdas_cg", "pdas_vi", "hybrid", "lbfgs_b")
        if self.stop_units == "gradient" and not bounded:
            raise ValueError("stop_units='gradient' applies to the box-constrained solvers only.")
        if self.atol_state_units == "a0" and not bounded:
            raise ValueError("atol_state_units='a0' applies to the box-constrained solvers only.")
        if self.stop_units == "gradient" and self.type in ("pdas_cg", "hybrid"):
            if self.atol_state is None:
                raise ValueError(
                    f"stop_units='gradient' on type={self.type!r} requires atol_state: it is the "
                    "gradient-unit outer test that replaces the absolute free-set residual."
                )
        # value-based: rendered documents carry every key (``inner_maxiter: null``)
        inner_set = [
            name
            for name in ("inner_maxiter", "inner_rtol", "inner_atol")
            if getattr(self, name) is not None
        ]
        if inner_set and self.type not in ("pdas_cg", "pdas_vi", "hybrid"):
            raise ValueError(
                f"{inner_set} configure the inner Krylov solve of pdas_cg / pdas_vi / "
                f"hybrid; type={self.type!r} has none."
            )
        if self.warmup_iters is not None and self.type != "hybrid":
            raise ValueError("warmup_iters is the hybrid solver's FISTA warm-up count only.")
        return self


class ViscosityConfig(BaseModel):
    """Duvaut-Lions viscous regularisation of every damage channel.

    Adds ``mu_c (d - d_n)`` to each channel's incremental problem; Picard mass ``max(K_raw + mu_c, 1e-10)``.
    ``mu_c = tau * a0_c * dt_ref / dt`` with ``dt_ref`` the step's nominal increment unless
    ``reference_increment`` is set (see lesson L238). Absent block: no viscosity.
    """

    model_config = ConfigDict(extra="forbid")

    tau: Annotated[float, Field(gt=0)] | Literal["auto"] = Field(
        description=(
            "Dimensionless viscosity in units of the channel's PF residual scale "
            "a0 (= max gc_scale * Gc / (c_alpha * ell)): tau = mu / a0 AT THE "
            "REFERENCE STEP. The per-(sub)step proximal coefficient is "
            "mu = tau * a0 * dt_ref / dt, with dt the (sub)step's pseudo-time and "
            "dt_ref the reference step's: without substepping and without "
            "reference_increment, mu = tau * a0 on every load step, whatever the "
            "path's increment sizes. tau >= tau_conv "
            "(= max(-K_raw)/a0; 2 from the geometric term on the xi=2 family) makes "
            "the floor never fire and the Picard step a descent step of the "
            "regularised incremental energy. 'auto': every channel sets "
            "its own tau each stagger to the minimal convexifying value, "
            "max(2 (xi - 1), -min K_raw / a0) + tau_auto_margin, with min K_raw the "
            "reduction of the PREVIOUS stagger's coefficient build (one stagger of "
            "lag on the state-dependent omega'' H part; the geometric part is exact)."
        ),
    )
    tau_auto_margin: float = Field(
        default=0.5,
        ge=0,
        description=(
            "tau = 'auto' only: margin added on top of the measured convexification "
            "threshold, in a0 units. Covers the one-stagger lag of the omega'' H part "
            "of the tangent."
        ),
    )
    anchor: Literal["step_start", "previous_iterate"] = Field(
        default="step_start",
        description=(
            "State the proximal term is anchored on. 'step_start': mu (d - d_n) with "
            "d_n the accepted load-step-start state — the Duvaut–Lions incremental "
            "form (rate-biased; remove with relax_to_stationary or tau -> 0). "
            "'previous_iterate': mu (d - d^k) with d^k the iterate at the "
            "start of the stagger's phase solve — the proximal (Levenberg–Marquardt) "
            "Picard step whose fixed point is the rate-independent stationary point: "
            "no bias, no relaxation cycles, the same convexified inner solve. The "
            "box lower bound stays d_n either way (irreversibility)."
        ),
    )
    time_scale: Literal["path_arclength", "unit_step"] = Field(
        default="path_arclength",
        description=(
            "Pseudo-time of a load (sub)step, entering mu only through the RATIO "
            "dt_ref / dt. 'path_arclength': dt = |dE|_F / L_path with "
            "L_path the Frobenius arc length of the whole load path (a substep at "
            "fraction h has h times the nominal dt); dt_ref = |dE_ref|_F / L_path "
            "with dE_ref the load step's own nominal increment, or "
            "reference_increment when set — the latter fixes eta = tau a0 dt_ref "
            "across paths, so a 10-step path and its 30/100-step refinements "
            "integrate the same viscous evolution. 'unit_step': "
            "dt = h, dt_ref = 1 (Miehe's per-step penalty; mu = tau a0 / h is the "
            "invariant under refinement)."
        ),
    )
    reference_increment: Annotated[float, Field(gt=0)] | None = Field(
        default=None,
        description=(
            "path_arclength only: Frobenius norm |dE_ref|_F of the macro-strain "
            "increment at which tau = mu / a0 holds, so mu = tau * a0 * |dE_ref| / "
            "|dE| on every (sub)step. None (default): each load step's own nominal "
            "increment (tau = mu / a0 at every unsubstepped step). Set it to the "
            "coarse path's increment on every arm of a refinement study to keep "
            "the viscosity eta fixed instead of mu."
        ),
    )
    relax_to_stationary: bool = Field(
        default=False,
        description=(
            "Pseudo-transient relaxation at fixed load: after the "
            "viscous stagger converges, re-anchor d_n to the converged state and "
            "solve again at the same load until the cycle increment passes the "
            "stagger phase test (stagger_phi_tol / stagger_norm). Removes the "
            "O(mu |d - d_n|) rate bias; its limit is a stationary point of the "
            "rate-independent problem reached along the viscous path."
        ),
    )
    relax_kkt_tol: Annotated[float, Field(gt=0)] | None = Field(
        default=None,
        description=(
            "relax_to_stationary only: tolerance on the stationarity certificate "
            "of the RATE-INDEPENDENT problem, mu * max|d - d_n| / a0 at a converged "
            "viscous stagger (= the unregularised KKT residual on the free dofs, in "
            "a0 units — the same units the inner atol_state certifies the "
            "regularised problem in). None: stagger_phi_tol. The increment test "
            "|d - d_n| < tol alone certifies only that the damped map stopped "
            "moving, a residual of mu * tol that scales with tau and 1/dt."
        ),
    )
    max_relax_cycles: int = Field(
        default=5,
        gt=0,
        description=(
            "Cap on the relaxation cycles per load step; exhaustion is reported "
            "like stagger exhaustion (pff payload 'relax_exhausted')."
        ),
    )

    @property
    def tau_is_auto(self) -> bool:
        return isinstance(self.tau, str)

    @model_validator(mode="after")
    def _relaxation_needs_a_step_anchor(self) -> ViscosityConfig:
        """``relax_to_stationary`` with the previous-iterate anchor would be a no-op; refuse it."""
        if self.relax_to_stationary and self.anchor == "previous_iterate":
            raise ValueError(
                "viscosity.relax_to_stationary requires anchor='step_start': with "
                "anchor='previous_iterate' the proximal fixed point is already the "
                "rate-independent stationary point (no rate bias to relax away)."
            )
        return self

    @model_validator(mode="after")
    def _reference_increment_needs_the_arclength_time_scale(self) -> ViscosityConfig:
        """``reference_increment`` is an arc-length quantity: requires ``time_scale='path_arclength'``."""
        if self.reference_increment is not None and self.time_scale != "path_arclength":
            raise ValueError(
                "viscosity.reference_increment requires time_scale='path_arclength': "
                "under 'unit_step' the reference step is the nominal load step "
                "(dt_ref = 1) and a strain-increment reference has no meaning."
            )
        return self


class AndersonAccelerationConfig(BaseModel):
    """Opt-in safeguarded Type-II Anderson acceleration on the concatenated damage vector.

    Disabled (or absent) is plain Picard; depth 0 is undamped Picard. Channel weights ``1/n_c``.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    depth: int = Field(default=3, ge=0, description="Window depth m; 0 => Picard even if enabled.")
    beta: float = Field(default=1.0, gt=0, le=1, description="Damping on the Type-II proposal.")
    warmup: int = Field(
        default=1,
        ge=0,
        description="Completed ordinary Picard passes before mixing.",
    )
    rank_tol: Annotated[float, Field(gt=0)] | None = Field(
        default=None,
        description="Relative rank threshold; None => mixer dtype-aware default.",
    )
    regularizer: float = Field(default=0.0, ge=0, description="Gram-system regularizer lambda.")
    max_evaluations: Annotated[int, Field(gt=0)] | None = Field(
        default=None,
        description=(
            "Cap on total evaluations (ordinary + AA trials). None = no extra "
            "cap; the ordinary outer-pass limit remains max_stagger."
        ),
    )


def anderson_acceleration_enabled(anderson: AndersonAccelerationConfig | None) -> bool:
    """True only on the enabled route; ``None`` and ``enabled=False`` are off."""
    return anderson is not None and bool(anderson.enabled)


class ReducedCohesiveCorrectionConfig(BaseModel):
    """Fixed-strain Newton-Krylov correction of cohesive primary damage (analytic JVP).

    Moves only the primary damage of the selected cohesive voxels: yarn-transverse planes of
    ``yarn_material_ids`` and, with ``include_composites``, composite pair boxels. Each attempt is
    a candidate checkpoint, kept only if the joint KKT/mechanics merit drops.
    """

    model_config = ConfigDict(extra="forbid")

    every: int = Field(default=1, ge=1, description="Attempt on every n-th unconverged pass.")
    max_evaluations: int = Field(default=30, ge=3)
    krylov: Literal["gmres_fused_v2", "bicgstab"] = "gmres_fused_v2"
    yarn_material_ids: list[int] = Field(default_factory=list)
    include_composites: bool = False
    support_enter: Annotated[float, Field(gt=0)] | None = None
    support_exit: Annotated[float, Field(gt=0)] | None = None
    mechanics_only: bool = Field(
        default=False, description="Skip the damage update; re-equilibrate mechanics only."
    )
    collect_history: bool = False

    @model_validator(mode="after")
    def _needs_a_population(self) -> ReducedCohesiveCorrectionConfig:
        if not self.yarn_material_ids and not self.include_composites:
            raise ValueError(
                "coupled_correction.reduced_cohesive needs yarn_material_ids or "
                "include_composites=true; otherwise no voxel would move."
            )
        if (self.support_enter is None) != (self.support_exit is None):
            raise ValueError("support_enter and support_exit are set together.")
        return self


class ReducedFiberCorrectionConfig(BaseModel):
    """Fixed-strain Newton-Krylov correction of each fiber-rupture channel (finite-difference JVP)."""

    model_config = ConfigDict(extra="forbid")

    every: int = Field(default=1, ge=1, description="Attempt on every n-th unconverged pass.")
    channels: list[str] | None = Field(
        default=None, description="Fiber channel names to correct; None: every channel."
    )
    max_evaluations: int = Field(default=90, ge=3)
    fd_epsilon: float = Field(default=1e-5, gt=0)
    rms_tolerance: Annotated[float, Field(gt=0)] | None = None
    collect_history: bool = False


class CoupledCorrectionConfig(BaseModel):
    """Corrections tried after an unconverged outer stagger pass, inside the load-step transaction.

    Cohesive runs before fiber. Each attempt is a candidate checkpoint: accepted only when the
    joint KKT/mechanics merit drops, otherwise restored exactly. The outer stagger still has to
    certify the corrected state.
    """

    model_config = ConfigDict(extra="forbid")

    reduced_cohesive: ReducedCohesiveCorrectionConfig | None = None
    reduced_fiber: ReducedFiberCorrectionConfig | None = None

    @model_validator(mode="after")
    def _needs_one_correction(self) -> CoupledCorrectionConfig:
        if self.reduced_cohesive is None and self.reduced_fiber is None:
            raise ValueError(
                "solver.damage.coupled_correction needs reduced_cohesive and/or reduced_fiber."
            )
        return self


class DamageSolverConfig(BaseModel):
    """Damage solver configuration (staggered mechanics/phase-field iteration).

    Only ``staggered_iteration`` has a runtime implementation (see lesson L024).
    """

    model_config = ConfigDict(extra="forbid")

    type: Literal["staggered_iteration"] = "staggered_iteration"
    stagger_tol: float | None = Field(
        default=None,
        gt=0,
        deprecated=(
            "stagger_tol is a compatibility alias; use stagger_phi_tol and "
            "stagger_strain_tol instead."
        ),
    )
    stagger_phi_tol: float = Field(
        default=1e-4,
        gt=0,
        description="Outer stagger phase-field convergence tolerance.",
    )
    stagger_strain_tol: float = Field(
        default=1e-5,
        gt=0,
        description="Outer stagger relative-strain convergence tolerance.",
    )
    stagger_norm: Literal["max_abs", "relative_l2", "both"] = "both"
    require_inner_convergence: bool = True
    max_stagger: int = Field(default=10, gt=0)
    on_stagger_failure: Literal["raise", "accept_last"] = Field(
        default="raise",
        description=(
            "What a load step does when a stagger pass fails, i.e. when a phase-field solve "
            "(primary field or fiber channel) stops without meeting its own tolerance: at its "
            "iteration cap, on a breakdown, an infeasible or non-finite state, or (with "
            "pff_lhs_mode='newton') after newton_inner_maxiter re-linearisations. A solve that "
            "meets its tolerance on its last allowed iteration has converged. The relief exits "
            "a deck opts into (active_frac_cap; dtol / atol_state under kkt_tol) do not fail a "
            "pass. 'raise': stop the run with the step, the macro strain, the solver, its "
            "iterations and its residual against its tolerance; the step is rolled back and "
            "nothing of it is committed or written. 'accept_last': keep the unconverged iterate, "
            "continue the stagger, warn once per failed pass and list the failures in the "
            "step's pff diagnostics (phase_solve_failures). Reaching max_stagger without "
            "meeting the stagger tolerances is not a failed pass: that step is kept and "
            "reported with max_stagger_exhausted, as before."
        ),
    )
    relinearise_coefficients: bool = Field(
        default=False,
        description=(
            "Refresh the coupled COEFFICIENT state inside the phase solve's "
            "re-linearisation loop, not only at the stagger boundary (#L300). "
            "The operator builder is already rebuilt at the current phi every "
            "pass; the smeared-cohesive a1 it reads is not, so the bounded "
            "solver gets a subproblem linearised about the previous OUTER "
            "iterate. Measured on the interface fixture: the mechanics half of "
            "the seam leaves the coupled certificate at 1e-8 and the "
            "coefficient half regenerates it to 0.09..0.32, which IS the outer "
            "contraction rate (rho 0.98645 -> 0.99863 as damage grows). "
            "Default False keeps the shipped behaviour bit-for-bit: runs "
            "without a cohesive family have no a1 and are unaffected either "
            "way (D_poc_bounded_seeded_d150 and friends close in <= 20 "
            "staggers today)."
        ),
    )
    cohesive_phase_mass: Literal["frozen", "reduced"] = Field(
        default="reduced",
        description=(
            "Local cohesive phase curvature. 'reduced' (default) adds omega'(phi) "
            "dH/dphi to the primary and fiber channel masses while keeping the residual "
            "unchanged at the build point; 'frozen' restores the lagged Picard mass."
        ),
    )
    snapback_fence: Literal["reject", "warn", "off"] = Field(
        default="reject",
        description=(
            "Attach-time strain-control fence for smeared-cohesive pair, yarn, "
            "and fiber-rupture planes. 'reject' (default) refuses any boxel "
            "whose laminate-series mode-I or mode-II softening margin is below "
            "one; 'warn' is the explicit nonadmissible-card override; 'off' "
            "skips the diagnostic. Changing the penalty beta cannot repair a "
            "violation because beta cancels from the fence."
        ),
    )
    phi_solver: PhiSolverConfig = Field(default_factory=PhiSolverConfig)
    irreversibility: IrreversibilityMode = "auto"
    history_threshold: float = Field(default=0.95, ge=0.0, le=1.0)
    pff_lhs_mode: Literal["picard", "newton"] = Field(
        default="picard",
        description=(
            "Phase-field LHS linearisation mode. 'picard' runs one FISTA solve "
            "per outer stagger (re-linearises at the updated phi each stagger). "
            "'newton' adds an inner Newton loop that re-linearises within each "
            "outer stagger until inner convergence (newton_inner_tol) is reached."
        ),
    )
    newton_inner_maxiter: int = Field(
        default=5,
        gt=0,
        description="Max FISTA calls per Newton inner loop (pff_lhs_mode='newton' only).",
    )
    newton_inner_tol: float = Field(
        default=1e-8,
        gt=0,
        description="Inner-loop convergence criterion max|Δφ| (pff_lhs_mode='newton' only).",
    )
    kkt_tol: Annotated[float, Field(gt=0)] | None = Field(
        default=None,
        description=(
            "Tolerance on the FRESH nonlinear damage KKT residual of every channel, "
            "in a0 units: the natural map N(d) = d - proj_[d_n, 1](d - R(d)/a0) with "
            "R(d) = A(d) d - b(d) the residual of the freshly built operator/RHS at the "
            "current iterate (the rate-independent residual under viscosity anchor "
            "'previous_iterate' or without viscosity; the viscous one under "
            "'step_start', with the unregularised value reported alongside). Evaluated "
            "before every bounded solve: an iterate already below it is NOT solved "
            "(stop_reason 'kkt_converged', zero iterations), so the certified state is "
            "the committed one; with pff_lhs_mode='newton' it is the inner "
            "re-linearisation stop, and the outer stagger of MacroStrainStrategy "
            "converges when the residual evaluated AFTER re-equilibrating mechanics "
            "(the start of the next pass) passes it — a stationarity certificate of "
            "the coupled problem that no increment test provides. None (default): the "
            "increment-based tests only. Needs the residual "
            "scale provider (production bridge / fiber channels). Not with "
            "phi_solver.type='cg' (unconstrained linear path)."
        ),
    )
    kkt_rms_tol: Annotated[float, Field(gt=0)] | None = Field(
        default=None,
        json_schema_extra=experimental_field(),
        description=(
            "Optional second KKT gate on the RMS of the natural map "
            "(||N||_2 / sqrt(n_dof), a0 units). With it a channel certifies only when the "
            "max is below kkt_tol AND the RMS is below kkt_rms_tol. Requires kkt_tol."
        ),
    )
    phi_inner_gate_ratio: Annotated[float, Field(gt=0, lt=1)] = Field(
        default=0.025,
        description=(
            "FISTA natural-map certificate tolerance as a strict fraction of "
            "kkt_tol. The default 0.025 supplies the margin required by an outer "
            "fixed-point map contracting near rho=0.975: inner_tol = ratio*kkt_tol. "
            "The outer entry/acceptance gate remains kkt_tol."
        ),
    )
    line_search: Literal["none", "armijo"] = Field(
        default="none",
        description=(
            "Globalisation of the bounded damage update at frozen mechanics and history. "
            "'armijo': the solved QP iterate is a TRIAL direction s = d_trial - d_k; the "
            "step theta s (theta = 1, 1/2, ...) is accepted on the channel energy "
            "E(d) = sum_v [gc Gc/(c_alpha ell) alpha(d) + H omega(d; a1)] + 1/2 <d, K_grad d> "
            "(plus 1/2 mu |d - d_n|^2 under viscosity anchor 'step_start') once "
            "E(d_k + theta s) <= E(d_k) + c1 theta <R(d_k), s>; a direction on which no "
            "theta passes is reverted (reported, never committed). A positive-curvature "
            "quadratic model alone does not make the full step energy-decreasing; this "
            "does. 'none' (default): accept the QP iterate as before. Needs the local "
            "energy provider (production bridge / fiber channels)."
        ),
    )
    line_search_c1: float = Field(
        default=1e-4,
        gt=0,
        lt=1,
        description="Armijo sufficient-decrease constant of the damage line search.",
    )
    line_search_max_halvings: int = Field(
        default=8,
        ge=0,
        description=(
            "Backtracking budget of the damage line search (theta down to 2^-n); "
            "exhaustion reverts to d_k and is reported as a line-search failure."
        ),
    )
    tangent_floor_over_a0: Annotated[float, Field(gt=0)] | None = Field(
        default=None,
        description=(
            "Positive floor of every damage channel's Picard/Newton tangent mass "
            "K_mass = max(K_raw [+ mu], floor), in units of the channel's residual "
            "scale a0 (floor = value * a0_c per channel, set on each channel's "
            "UniPF_Frac before its first kernel launch). None (default): a fixed "
            "1e-10 floor. On the softening range the raw tangent is negative "
            "(alpha'' = -2 on the xi=2 family; omega'' H can reach -O(1e3) a0) and "
            "the 1e-10-floored dofs carry a curvature 1e-10 against an operator norm "
            "of O(1e4 a0): a bounded QP no first-order solver resolves within any "
            "budget. A floor of O(a0) is the modified-Newton remedy: "
            "the same fixed points (the mass cancels between operator and RHS), a "
            "well-conditioned model on the negative-curvature dofs, steps of "
            "O(R/floor) there, globalised by line_search. Unlike viscosity it damps "
            "only the negative-curvature dofs."
        ),
    )
    enable_energy_diagnostics: bool = Field(
        default=False,
        description=(
            "Opt-in host-side homogeneous elastic/fracture energy diagnostics, "
            "evaluated once per accepted load step. Copies the full damage and "
            "strain fields to NumPy plus several full-grid temporaries — leave "
            "off on large production grids unless you need this observational "
            "output (Gc/ell-scale energy bookkeeping, not an acceptance gate)."
        ),
    )
    viscosity: ViscosityConfig | None = Field(
        default=None,
        description=(
            "Duvaut–Lions viscous regularisation of every damage channel. None = unregularised."
        ),
    )
    anderson: AndersonAccelerationConfig | None = Field(
        default=None,
        description=(
            "Opt-in safeguarded Type-II Anderson on the concatenated damage vector. "
            "None or enabled=False: exact existing Picard "
            "stagger; no extra evaluations, allocations, or altered stopping. "
            "enabled=True: mixer + candidate checkpoints; acceptance tolerances unchanged."
        ),
    )
    coupled_correction: CoupledCorrectionConfig | None = Field(
        default=None,
        json_schema_extra=experimental_field(),
        description=(
            "Fixed-strain damage corrections after an unconverged stagger pass (reduced "
            "cohesive and/or reduced fiber). Needs kkt_tol, phi_solver.type='fista', bounds "
            "irreversibility, no viscosity, and excludes anderson."
        ),
    )

    @model_validator(mode="after")
    def _kkt_rms_needs_kkt_tol(self) -> DamageSolverConfig:
        """The RMS gate is a second condition on the KKT certificate; it needs the first."""
        if self.kkt_rms_tol is not None and self.kkt_tol is None:
            raise ValueError("solver.damage.kkt_rms_tol requires solver.damage.kkt_tol.")
        return self

    @model_validator(mode="after")
    def _history_spectral_needs_linear_history_cg(self) -> DamageSolverConfig:
        """The spectral inverse preconditions the unconstrained AT2 history CG solve only."""
        ps = self.phi_solver
        if ps.preconditioner != "history_spectral":
            return self
        if ps.type != "cg" or self.resolved_irreversibility != "history":
            raise ValueError(
                "phi_solver.preconditioner='history_spectral' needs phi_solver.type='cg' with "
                f"history irreversibility; got type={ps.type!r}, irreversibility="
                f"{self.resolved_irreversibility!r}."
            )
        if ps.reduction_mode == "pairwise":
            raise ValueError(
                "phi_solver.preconditioner='history_spectral' needs reduction_mode='kahan' "
                "(the pairwise PCG path needs a fused apply the preconditioner lacks)."
            )
        return self

    @model_validator(mode="after")
    def _coupled_correction_route(self) -> DamageSolverConfig:
        """The corrections are qualified on the bounded FISTA, KKT-certified, inviscid route."""
        cc = self.coupled_correction
        if cc is None:
            return self
        problems = []
        if anderson_acceleration_enabled(self.anderson):
            problems.append("anderson is enabled (both need the single candidate checkpoint)")
        if self.kkt_tol is None:
            problems.append("kkt_tol is not set (the acceptance merit is the KKT certificate)")
        if self.phi_solver.type != "fista":
            problems.append(f"phi_solver.type is {self.phi_solver.type!r}, not 'fista'")
        if self.resolved_irreversibility != "bounds":
            problems.append("irreversibility does not resolve to 'bounds'")
        if self.viscosity is not None:
            problems.append("viscosity is set")
        if cc.reduced_cohesive is not None and self.cohesive_phase_mass == "reduced":
            problems.append(
                "cohesive_phase_mass is 'reduced' (it already carries the opening curvature "
                "the cohesive correction adds); set 'frozen'"
            )
        if problems:
            raise ValueError("solver.damage.coupled_correction: " + "; ".join(problems) + ".")
        return self

    @model_validator(mode="after")
    def _anderson_needs_kkt_and_bounded_solver(self) -> DamageSolverConfig:
        """Enabled Anderson requires ``kkt_tol`` and a bounded damage solver."""
        if not anderson_acceleration_enabled(self.anderson):
            return self
        if self.kkt_tol is None:
            raise ValueError(
                "anderson.enabled=True requires kkt_tol: "
                "the trial gate uses the fresh natural-map K_inf."
            )
        if self.phi_solver.type == "cg":
            raise ValueError(
                "anderson.enabled=True requires a bounded damage solver (phi_solver.type != 'cg')."
            )
        return self

    @model_validator(mode="after")
    def _kkt_and_line_search_need_a_bounded_solver(self) -> DamageSolverConfig:
        """The natural-map residual and energy line search need a bounded solver, not CG."""
        if self.phi_solver.type == "cg" and (
            self.kkt_tol is not None or self.line_search != "none"
        ):
            raise ValueError(
                "kkt_tol / line_search require a bounded damage solver (phi_solver.type != 'cg')."
            )
        if self.phi_solver.type in ENERGY_MINIMISING_DAMAGE_SOLVERS:
            # energy minimiser: the certificate is its only success test; QP-path knobs are refused
            if self.kkt_tol is None:
                raise ValueError(
                    "phi_solver.type='lbfgs_b' requires kkt_tol (its only success test)."
                )
            inert = {
                "line_search": self.line_search != "none",
                "pff_lhs_mode": self.pff_lhs_mode != "picard",
                "tangent_floor_over_a0": self.tangent_floor_over_a0 is not None,
                "viscosity": self.viscosity is not None,
            }
            bad = [k for k, v in inert.items() if v]
            if bad:
                raise ValueError(
                    f"phi_solver.type='lbfgs_b' minimises the channel energy directly; "
                    f"{', '.join(bad)} belong to the linearised QP path and are refused."
                )
        # a certificate tighter than the solve's own stop is unreachable (both in a0 units)
        atol = self.phi_solver.atol_state
        if (
            self.kkt_tol is not None
            and atol is not None
            and self.phi_solver.atol_state_units == "a0"
            and float(self.kkt_tol) < float(atol)
        ):
            raise ValueError(
                f"kkt_tol={self.kkt_tol!r} is below phi_solver.atol_state={atol!r} (both in a0 "
                "units): the certificate cannot be tighter than the inner bounded solve "
                "that produces the iterate it certifies."
            )
        return self

    @model_validator(mode="after")
    def _validate_irreversibility(self) -> DamageSolverConfig:
        """Resolve the model explicitly and fail closed on double counting."""
        resolve_damage_irreversibility(self.irreversibility, self.phi_solver.type)
        return self

    @model_validator(mode="after")
    def _resolve_deprecated_stagger_tol(self) -> DamageSolverConfig:
        """Map legacy ``stagger_tol`` to both outer tolerances; conflicting explicit values fail."""
        supplied = self.model_fields_set
        # read the alias without Pydantic's access-time deprecation warning
        legacy = self.__dict__.get("stagger_tol")
        if "stagger_tol" not in supplied or legacy is None:
            return self
        if "stagger_phi_tol" in supplied and self.stagger_phi_tol != legacy:
            raise ValueError(
                "stagger_tol conflicts with stagger_phi_tol; use only the new "
                "per-field tolerances or give the same value to both."
            )
        if "stagger_strain_tol" in supplied and self.stagger_strain_tol != legacy:
            raise ValueError(
                "stagger_tol conflicts with stagger_strain_tol; use only the new "
                "per-field tolerances or give the same value to both."
            )
        self.stagger_phi_tol = legacy
        self.stagger_strain_tol = legacy
        return self

    @property
    def resolved_irreversibility(self) -> ResolvedIrreversibilityMode:
        """Irreversibility mode after solver-aware ``auto`` resolution."""
        return resolve_damage_irreversibility(self.irreversibility, self.phi_solver.type)


#: Fields that every small-strain case can write; at finite strain all but the first two.
_COMMON_OUTPUT_FIELDS = (
    "stress",
    "strain",
    "damage",
    "damage_full",
    "damage_prev_full",
    "History",
    "peeq",
    "El_Temp",
    "phase_indicator",
)
_FINITE_STRAIN_OUTPUT_FIELDS = ("P", "F")
_SMALL_STRAIN_OUTPUT_FIELDS = ("stress", "strain")
_COMPOSITE_BOXEL_OUTPUT_FIELDS = (
    "combo_kind",
    "combo_pair_code",
    "combo_c_plus",
    "combo_normal",
    "physical_phase_fractions",
    "interface_z",
    "interface_s",
    "interface_traction",
    "interface_sheet_id",
    "combo_local_iterations",
    "combo_backprojection_count",
    "combo_local_converged",
    "combo_failure_reason",
    "combo_a",
    "combo_J_plus",
    "combo_J_minus",
)
#: The damage of one named channel, such as fiber rupture.
_CHANNEL_OUTPUT_FIELD = re.compile(r"damage_\w+_full")


class OutputConfig(BaseModel):
    """Simulation output configuration.

    ``format``: ``vtu``, ``npz``, ``vti`` (structured VTK image, post-converted) or ``fastdump`` (one raw
    binary file per field per step from an async writer; native dtypes, no post-convert).
    """

    model_config = ConfigDict(extra="forbid")

    directory: Path = Path("results/")
    mode: Literal["step_count", "time_interval"] = "step_count"
    frequency: int = Field(default=1, gt=0)
    time_interval: float | None = Field(default=None, gt=0)
    format: Literal["vtu", "npz", "vti", "fastdump"] = "vti"
    fields: list[str] = Field(
        default_factory=lambda: ["stress", "strain"],
        description=(
            "Names looked up by SimDataBridge.field_provider at output cadence. "
            "Every case has damage, History, peeq, El_Temp and phase_indicator; "
            "formulation='small_strain' adds stress and strain (its default), "
            "formulation='finite_strain' P and F (its default). "
            "Unknown names are refused. Optional composite-boxel diagnostics "
            "(require microstructure.type='composite_boxel_bundle'; KeyError on "
            "non-ComBo decks): combo_kind, combo_pair_code, combo_c_plus, "
            "combo_normal, physical_phase_fractions. The finite-strain "
            "local-solve diagnostics (additionally require "
            "formulation='finite_strain' and a live finite composite domain) "
            "are combo_local_iterations, combo_backprojection_count, "
            "combo_local_converged, combo_failure_reason, combo_a, "
            "combo_J_plus, combo_J_minus — all pair-boxel quantities, "
            "sentinel-filled on pure and Taylor-fallback voxels. "
            "phase_indicator is the runtime material id (0–10), not a "
            "physical-phase report."
        ),
    )

    @field_validator("fields")
    @classmethod
    def _known_fields(cls, names: list[str]) -> list[str]:
        """Refuse a name that no case has, before the solve rather than at its first output."""
        known = (
            *_COMMON_OUTPUT_FIELDS,
            *_FINITE_STRAIN_OUTPUT_FIELDS,
            *_COMPOSITE_BOXEL_OUTPUT_FIELDS,
        )
        unknown = [
            name
            for name in names
            if name not in known and not _CHANNEL_OUTPUT_FIELD.fullmatch(name)
        ]
        if unknown:
            raise ValueError(
                f"output.fields {unknown} do not exist. A case can write "
                f"{', '.join(_COMMON_OUTPUT_FIELDS)}; a finite-strain case writes P and F in "
                "place of stress and strain."
            )
        return names

    @model_validator(mode="after")
    def _validate_schedule(self) -> OutputConfig:
        """Ensure the selected output schedule has the required parameter."""
        if self.mode == "time_interval" and self.time_interval is None:
            raise ValueError(
                "output.time_interval must be provided when output.mode='time_interval'"
            )
        return self


class OptimizationConfig(BaseModel):
    """Performance / precision settings.

    ``torch_device``: ``auto`` (cuda -> mps -> cpu) or an explicit ``cuda``/``mps``/``cpu``, validated at
    manager construction. MPS has complex64 only, so ``mps`` with ``ti_type='f64'`` is rejected.
    """

    model_config = ConfigDict(extra="forbid")

    ti_type: Literal["f32", "f64"] = "f64"
    stub_dead_staging_fields: bool = Field(
        default=False,
        description=(
            "Shrink the staggered-scheme staging fields the FFT strategies never read "
            "(Dstrain, Ddamage, Stag_strain) to one-element stubs, saving three full-grid "
            "allocations."
        ),
    )
    cache_cohesive_jump_inverses: bool = Field(
        default=False,
        description=(
            "Store the jump-solve inverses of smeared-cohesive voxels (composite pair and "
            "yarn planes) once per residual evaluation and reuse them in every Krylov "
            "application, instead of inverting per application. 48 bytes per cohesive voxel "
            "in f64, 96 with a fiber plane. Measured slower than recomputation on a GB10 in "
            "f64 (1.0 to 2.2 times the time at ten or fewer applications per build); kept "
            "for cases with a costlier inverse."
        ),
        json_schema_extra=experimental_field(),
    )
    torch_device: Literal["auto", "cuda", "mps", "cpu"] = Field(
        default="auto",
        description=(
            "Target device for the PyTorch FFT backend. "
            "'auto' resolves cuda → mps → cpu at construction time. "
            "Explicit 'cuda' or 'mps' raises at UnifiedSimManager construction "
            "(via resolve_torch_device) when the requested accelerator is unavailable. "
            "'cpu' is always valid. "
            "Note: 'mps' requires ti_type='f32' (MPS supports complex64 only)."
        ),
    )

    @model_validator(mode="after")
    def _reject_mps_f64(self) -> OptimizationConfig:
        """Reject MPS + f64 at validation time (MPS has no complex128); the fix is ``ti_type: f32``."""
        if self.torch_device == "mps" and self.ti_type == "f64":
            raise ValueError(f"optimization.{MPS_F64_ERROR}")
        return self


class DebugConfig(BaseModel):
    """Debug and diagnostic settings, applied by ``UnifiedSimManager.run``.

    Relative CSV paths resolve against the working directory (like ``output.directory``).
    """

    model_config = ConfigDict(extra="forbid")

    check_nan_inf: bool = Field(
        default=False,
        description=(
            "Count NaN/Inf entries of the strain, stress and damage fields at the end of every "
            "step (device-side reduction, one host read per step)"
        ),
    )
    nan_inf_raise: bool = Field(
        default=True,
        description="Raise FloatingPointError on detection (False = emit a RuntimeWarning only)",
    )
    print_solver_diagnostics: bool = Field(
        default=False,
        description=(
            "Print one line per mechanical solve (per stagger pass on damage runs) and per step "
            "to stdout"
        ),
    )
    solver_iteration_csv: Path | None = Field(
        default=None,
        description=(
            "CSV with one row per mechanical solve (per stagger pass on damage runs): Newton and "
            "Krylov counts, residuals, phase-field iterations and increments"
        ),
    )
    step_diagnostics_csv: Path | None = Field(
        default=None,
        description="CSV with one row per accepted step: time, convergence, iteration counts",
    )


# Local material orientation. The palette stores material->global rotations R; laws are built in the
# material frame and the FFT kernel rotates per voxel via R_palette[orient_id[I]].
class OrientationEntryAxisAngle(BaseModel):
    """Rotation specified as axis + angle (radians)."""

    model_config = ConfigDict(extra="forbid")

    input_form: Literal["axis_angle"] = "axis_angle"
    axis: list[float] = Field(min_length=3, max_length=3)
    angle: float

    def to_R(self) -> np.ndarray:
        """Return a validated (3,3) proper rotation matrix."""
        from ticonstit.orientation import R_from_axis_angle

        return R_from_axis_angle(self.axis, self.angle)


class OrientationEntryQuaternion(BaseModel):
    """Rotation as a Hamilton quaternion (w, x, y, z); zero norm is rejected at load time."""

    model_config = ConfigDict(extra="forbid")

    input_form: Literal["quaternion"] = "quaternion"
    q: list[float] = Field(min_length=4, max_length=4)

    def to_R(self) -> np.ndarray:
        from ticonstit.orientation import R_from_quaternion

        return R_from_quaternion(self.q)


class OrientationEntryEulerXYZ(BaseModel):
    """Rotation specified as extrinsic x-y-z Euler angles (radians)."""

    model_config = ConfigDict(extra="forbid")

    input_form: Literal["euler_xyz"] = "euler_xyz"
    ax: float
    ay: float
    az: float

    def to_R(self) -> np.ndarray:
        from ticonstit.orientation import R_from_euler_xyz

        return R_from_euler_xyz(self.ax, self.ay, self.az)


class OrientationEntryTwoVectors(BaseModel):
    """Rotation from primary direction e1 and in-plane direction e2 (Gram-Schmidt)."""

    model_config = ConfigDict(extra="forbid")

    input_form: Literal["two_vectors"] = "two_vectors"
    e1: list[float] = Field(min_length=3, max_length=3)
    e2: list[float] = Field(min_length=3, max_length=3)

    def to_R(self) -> np.ndarray:
        from ticonstit.orientation import R_from_two_vectors

        return R_from_two_vectors(self.e1, self.e2)


class OrientationEntryExplicitR(BaseModel):
    """Rotation specified as an explicit 3×3 matrix (row-major, list of 3 rows)."""

    model_config = ConfigDict(extra="forbid")

    input_form: Literal["explicit_R"] = "explicit_R"
    R: list[list[float]] = Field(min_length=3, max_length=3)

    def to_R(self) -> np.ndarray:
        from ticonstit.orientation import R_from_explicit

        return R_from_explicit(self.R)


OrientationEntry = Annotated[
    OrientationEntryAxisAngle
    | OrientationEntryQuaternion
    | OrientationEntryEulerXYZ
    | OrientationEntryTwoVectors
    | OrientationEntryExplicitR,
    Field(discriminator="input_form"),
]


class OrientationPhaseAssignment(BaseModel):
    """Assign one palette index to a set of material (phase) ids; unassigned phases get ``orient_id=0``."""

    model_config = ConfigDict(extra="forbid")

    orient_id: int = Field(
        ge=0,
        description="0-based index into the palette (OrientationConfig.palette).",
    )
    mat_ids: list[int] = Field(
        min_length=1,
        description="Material (phase) ids that receive this orientation.",
    )


class OrientationConfig(BaseModel):
    """Local orientation palette plus per-phase assignment for anisotropic materials.

    Each ``palette`` entry becomes a validated proper rotation at load time (degenerate input raises);
    ``assignments`` map phase ids to entries. Absent: ``orient_id=0`` (identity) everywhere.
    """

    model_config = ConfigDict(extra="forbid")

    palette: list[OrientationEntry] = Field(
        min_length=1,
        description=(
            "Ordered list of orientation entries.  Each entry is validated and "
            "converted to a proper (3,3) rotation matrix at parse time."
        ),
    )
    assignments: list[OrientationPhaseAssignment] = Field(
        default_factory=list,
        description=(
            "Per-phase orient_id assignments (mat_id -> palette index).  "
            "Material ids not covered by any entry default to orient_id=0."
        ),
    )

    # cached R matrices (not a Pydantic field), filled by the validator below
    _R_matrices: list[np.ndarray] = []

    @model_validator(mode="after")
    def _build_and_validate_palette(self) -> OrientationConfig:
        """Convert every palette entry to a validated R matrix; degenerate inputs raise."""
        R_matrices: list[np.ndarray] = []
        n = len(self.palette)
        for i, entry in enumerate(self.palette):
            try:
                R = entry.to_R()
            except ValueError as exc:
                raise ValueError(
                    f"orientation.palette[{i}] ({entry.input_form!r}) "
                    f"produced a degenerate or invalid rotation: {exc}"
                ) from exc
            R_matrices.append(R)

        for a in self.assignments:
            if a.orient_id >= n:
                raise ValueError(
                    f"orientation.assignments: orient_id={a.orient_id} is out of "
                    f"range [0, {n}) for a palette of {n} entries."
                )

        object.__setattr__(self, "_R_matrices", R_matrices)
        return self

    def get_R_matrices(self) -> list[np.ndarray]:
        """Return the list of validated (3,3) numpy rotation matrices."""
        return list(self._R_matrices)


# Anisotropic / fibre / Hill finite-strain parameters (material frame; the kernel orients).
class ElasticAnisotropicParams(BaseModel):
    """Anisotropic elastic parameters: 6x6 SPD Voigt stiffness ``C_voigt``.

    Material frame, tensorial (Pattern-1) Voigt order (no shear doubling); rotated per voxel at runtime.
    """

    model_config = ConfigDict(extra="forbid")

    model: Literal["anisotropic"]
    C_voigt: list[list[float]] = Field(
        min_length=6,
        max_length=6,
        description=(
            "6×6 Voigt stiffness tensor in the material frame (tensorial "
            "convention, Pa), in the order 11 22 33 12 13 23, so row 4 holds G12 and row 6 "
            "G23.  Must be symmetric positive-definite."
        ),
    )
    rho: float | None = Field(default=None, gt=0, description="Density (optional)")
    # PF-CZM calibration only: Wu's a1 = 4 E Gc / (pi ell ft^2) needs a scalar E; elasticity stays C_voigt
    E: float | None = Field(
        default=None,
        gt=0,
        description="Scalar Young's modulus for PF-CZM strength calibration only",
    )
    nu: float | None = Field(
        default=None,
        gt=-1.0,
        lt=0.5,
        description="Poisson ratio companion to E (PF-CZM calibration only)",
    )

    @field_validator("C_voigt")
    @classmethod
    def _validate_spd(cls, v: list[list[float]]) -> list[list[float]]:
        """Check that C_voigt is 6×6, symmetric, and positive-definite."""
        if len(v) != 6 or any(len(row) != 6 for row in v):
            raise ValueError("C_voigt must be a 6×6 matrix")
        C = np.array(v, dtype=float)
        if not np.allclose(C, C.T, rtol=1e-10, atol=1e-12):
            max_asym = float(np.max(np.abs(C - C.T)))
            raise ValueError(
                f"C_voigt is not symmetric (max |C - Cᵀ| = {max_asym:.3e}); "
                "the Voigt stiffness tensor must satisfy C[I,J] = C[J,I]"
            )
        try:
            np.linalg.cholesky(C)
        except np.linalg.LinAlgError:
            eigvals = np.linalg.eigvalsh(C)
            raise ValueError(
                f"C_voigt is not positive-definite "
                f"(smallest eigenvalue = {eigvals.min():.3e}); "
                "all eigenvalues of the Voigt stiffness tensor must be positive"
            ) from None
        return v


class HGOFiberParams(BaseModel):
    """Single fibre family for the HGO model."""

    model_config = ConfigDict(extra="forbid")

    a0: list[float] = Field(
        min_length=3, max_length=3, description="Fibre direction (need not be unit)"
    )
    k1: float = Field(gt=0, description="Fibre stress-scale parameter (Pa)")
    k2: float = Field(gt=0, description="Fibre exponential-stiffening parameter")


class HyperElasticHGOParams(BaseModel):
    """Holzapfel-Gasser-Ogden fibre-reinforced hyperelastic parameters.

    ``W = W_NH(C) + sum_i (k1_i / 2 k2_i)(exp(k2_i <I4_i - 1>_+^2) - 1)``; fibres ``a0`` in the material frame.
    """

    model_config = ConfigDict(extra="forbid")

    model: Literal["hgo"]
    mu: float = Field(gt=0, description="Neo-Hookean shear modulus (Pa)")
    kappa: float = Field(gt=0, description="Neo-Hookean bulk modulus (Pa)")
    fibers: list[HGOFiberParams] = Field(
        min_length=1,
        description="One or more fibre families (a0 direction + k1, k2 parameters).",
    )


class NeoHookeanLogJParams(BaseModel):
    """Log-J Neo-Hookean parameters, the finite-strain composite-boxel reference law.

    ``W = (lam/2)(ln J)^2 - mu ln J + (mu/2)(F:F - 3)`` (not StVK, not ``HyperElasticNeoHookean``).
    Exactly one complete set: Lame ``{lam, mu}`` or ``{E, nu}`` (converted inside ticonstit).
    """

    model_config = ConfigDict(extra="forbid")

    model: Literal["neo_hookean_logj"]
    E: float | None = Field(default=None, gt=0, description="Young's modulus (Pa)")
    nu: float | None = Field(
        default=None, gt=-1.0, lt=0.5, description="Poisson's ratio (−1 < ν < 0.5)"
    )
    lam: float | None = Field(default=None, description="First Lamé parameter λ (Pa)")
    mu: float | None = Field(default=None, gt=0, description="Shear modulus μ (Pa)")

    @model_validator(mode="after")
    def _exactly_one_parameterization(self) -> NeoHookeanLogJParams:
        """Accept ``(lam, mu)`` or ``(E, nu)``, complete and never mixed."""
        lame_given = {k for k in ("lam", "mu") if getattr(self, k) is not None}
        e_nu_given = {k for k in ("E", "nu") if getattr(self, k) is not None}
        if lame_given and e_nu_given:
            raise ValueError(
                "NeoHookeanLogJParams: give either the Lamé pair (lam, mu) or "
                "the engineering pair (E, nu), never a mixture; got "
                f"{sorted(lame_given | e_nu_given)}."
            )
        if not lame_given and not e_nu_given:
            raise ValueError(
                "NeoHookeanLogJParams: one of the Lamé pair (lam, mu) or the "
                "engineering pair (E, nu) is required."
            )
        if lame_given and lame_given != {"lam", "mu"}:
            raise ValueError(
                "NeoHookeanLogJParams: the Lamé parameterization needs BOTH "
                f"'lam' and 'mu'; got {sorted(lame_given)}."
            )
        if e_nu_given and e_nu_given != {"E", "nu"}:
            raise ValueError(
                "NeoHookeanLogJParams: the engineering parameterization needs "
                f"BOTH 'E' and 'nu'; got {sorted(e_nu_given)}."
            )
        if self.lam is not None and self.mu is not None:
            # lam + 2 mu is the P-wave modulus and the local-solver stress scale: must be positive
            if self.lam + 2.0 * self.mu <= 0.0:
                raise ValueError(
                    "NeoHookeanLogJParams: lam + 2*mu (the P-wave modulus / "
                    f"local-solver σ₀) must be positive; got {self.lam + 2.0 * self.mu}."
                )
        return self

    @property
    def parameterization(self) -> str:
        """``"lame"`` or ``"E_nu"`` — which pair the deck supplied."""
        return "lame" if self.lam is not None else "E_nu"


class LogStrainHillParams(BaseModel):
    """Finite-strain Hill (1948) plasticity on the Hencky substrate, material frame.

    Six coefficients (F, G, Hc, L, M, N); J2 limit ``(0.5, 0.5, 0.5, 1.5, 1.5, 1.5)``; ``Hc`` is Hill's H.
    """

    model_config = ConfigDict(extra="forbid")

    model: Literal["log_strain_hill"]
    K: float = Field(gt=0, description="Bulk modulus (Pa)")
    mu: float = Field(gt=0, description="Shear modulus (Pa)")
    H: float = Field(ge=0, description="Linear isotropic-hardening modulus (Pa)")
    tauy0: float = Field(gt=0, description="Initial yield stress (Kirchhoff, Pa)")
    F: float = Field(gt=0, description="Hill coefficient F")
    G: float = Field(gt=0, description="Hill coefficient G")
    Hc: float = Field(gt=0, description="Hill coefficient H (renamed to avoid clash)")
    L: float = Field(gt=0, description="Hill coefficient L")
    M: float = Field(gt=0, description="Hill coefficient M")
    N: float = Field(gt=0, description="Hill coefficient N")


# Optional constitutive resolution overrides; ticonstit's behaviour factory resolves them.
class CriterionConfig(BaseModel):
    """Optional yield-criterion selector for an EVP material.

    ``model`` is a lowercase ticonstit criterion key; ``params`` is passed through uninterpreted.
    Omitted: the J2 default. Never affects material-family routing.
    """

    model_config = ConfigDict(extra="forbid")

    model: Literal["j2", "hill48", "yld2004_18p", "yld2011_27p", "nixon_j2j3"]
    params: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Opaque criterion parameter mapping. Interpreted by the criterion "
            "palette, not by this schema."
        ),
    )


class BehaviourConfig(BaseModel):
    """Optional EVP behaviour-brick selector (registered ``EVPBehaviour_v1`` name, e.g. ``J2RadialReturn``).

    ``options`` are validated by ticonstit at build time. Omitted: the criterion-compatible default.
    """

    model_config = ConfigDict(extra="forbid")

    model: str = Field(
        min_length=1,
        description=(
            "Registered EVPBehaviour_v1 brick name (e.g. 'J2RadialReturn', "
            "'AssociativeAnisotropicPlasticity'). Resolved and compatibility-"
            "checked by ticonstit.bricks.behaviour_factory."
        ),
    )
    options: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Opaque behaviour solver options; validated against the brick's "
            "allowed set by the ticonstit behaviour factory at build time."
        ),
    )


class MaterialConfig(BaseModel):
    """Single material definition, indexed by phase ``id``.

    ``Elastic`` accepts ``{E, nu, rho}``, ``{K, G}`` or an anisotropic block; ``type='J2FiniteStrain'``
    requires ``Plastic`` instead of ``Elastic``.
    """

    model_config = ConfigDict(extra="forbid")

    id: int = Field(ge=0)
    type: str = Field(description="Material model name (e.g., Elastic, J2FiniteStrain).")
    phase: str | None = Field(
        default=None,
        description="Optional human-readable phase label (e.g., 'matrix').",
    )
    # An anisotropic ``Elastic:`` block works at small and at finite strain. At finite strain
    # ``type: ElasticAnisotropic`` with the ``Anisotropic:`` block below is the same law.
    Elastic: ElasticParams | BulkShearElasticParams | ElasticAnisotropicParams | None = None
    Plastic: J2PlasticParams | dict[str, Any] | None = Field(
        default=None,
        description=(
            "Plastic parameters. J2FiniteStrain uses the typed {K, mu, H, "
            "tauy0} block; small-strain registered hardening laws use their "
            "native parameter mapping."
        ),
    )
    PF_model: PFModelParams | None = None

    Anisotropic: ElasticAnisotropicParams | None = Field(
        default=None,
        description=(
            "Orthotropic / anisotropic elastic parameters (6×6 material-frame "
            "Voigt stiffness). Used by type='ElasticAnisotropic' at finite strain, where "
            "type='Elastic' with the same block under 'Elastic' gives the same result."
        ),
    )
    HGO: HyperElasticHGOParams | None = Field(
        default=None,
        description=(
            "Holzapfel-Gasser-Ogden fibre-reinforced hyperelastic parameters. "
            "Used by type='HyperElasticHGO'."
        ),
    )
    Hill: LogStrainHillParams | None = Field(
        default=None,
        description=(
            "Finite-strain Hill anisotropic-plastic parameters (history law). "
            "Used by type='LogStrainHill'."
        ),
    )
    NeoHookeanLogJ: NeoHookeanLogJParams | None = Field(
        default=None,
        description=(
            "Paper-exact log-J Neo-Hookean parameters, given "
            "as either (lam, mu) or (E, nu). Used by "
            "type='HyperElasticNeoHookeanLogJ'."
        ),
    )

    # orientation palette; None: identity rotation for every voxel of this phase
    orientation: OrientationConfig | None = Field(
        default=None,
        description=(
            "Optional local material orientation: a palette of rotation matrices "
            "(one per distinct orientation) plus a per-phase orient_id assignment. "
            "When absent the identity rotation is used (isotropic no-op path)."
        ),
    )

    # Behaviour / Criterion overrides; omitted: J2 default, resolved by ticonstit at build time
    Behaviour: BehaviourConfig | None = None
    Criterion: CriterionConfig | None = None

    @model_validator(mode="after")
    def _require_plastic_for_j2(self) -> MaterialConfig:
        """Plastic-parameter ownership per material type.

        ``J2FiniteStrain`` requires ``Plastic`` and forbids ``Elastic``; other finite-strain types reject
        ``Plastic``; a small-strain hardening law needs a separate ``Elastic`` block.
        """
        if self.type in ("composite_boxel_linear", "composite_boxel_linear_voigt"):
            raise ValueError(
                "MaterialConfig: composite boxel pair/mixture materials are "
                "runtime-generated by UnifiedSimManager; do not author them in YAML. "
                f"Got type={self.type!r}."
            )
        if self.type == "J2FiniteStrain":
            if not isinstance(self.Plastic, J2PlasticParams):
                raise ValueError(
                    "MaterialConfig: type='J2FiniteStrain' requires a 'Plastic' block "
                    "with fields K, mu, H, tauy0. Got Plastic=None."
                )
            if self.Elastic is not None:
                raise ValueError(
                    "MaterialConfig: type='J2FiniteStrain' must not set 'Elastic' — "
                    "elastic moduli K and mu are carried inside 'Plastic' for this type."
                )
        elif self.Plastic is not None:
            finite_or_elastic = {
                "Elastic",
                "ElasticAnisotropic",
                "HyperElasticHGO",
                "HyperElasticNeoHookeanLogJ",
                "LogStrainHill",
            }
            if self.type in finite_or_elastic:
                raise ValueError(
                    f"MaterialConfig: type={self.type!r} does not accept the "
                    "small-strain 'Plastic' hardening block."
                )
            if self.Elastic is None:
                raise ValueError(
                    f"MaterialConfig: small-strain plastic type={self.type!r} "
                    "requires an 'Elastic' block."
                )
        return self

    @model_validator(mode="after")
    def _check_generated_plasticity_card(self) -> MaterialConfig:
        """Check a ``Plastic`` mapping whose ``type`` names a generated (MechDSL) law.

        The parameters must be the names the law declares (finite real scalars), the law must
        be isotropic and not rate coupled outside ``dR``
        (``ticonstit.plasticity_cards.check_generated_isotropic_card``). A law whose ``R`` is
        not separable into ``R(p) Q(T)`` (``IsotropicHardeningCoupled_v1``, ZerilliArmstrong)
        runs only on the small-strain J2 return map, which reads ``eval_components``; the
        anisotropic Criterion/Behaviour bricks need the separable factors. The finite-strain
        refusal is in ``MaterialFactory`` because the formulation is not on the card.
        Hand-written laws and unknown names keep their previous behaviour.
        """
        if not isinstance(self.Plastic, dict):
            return self
        from ticonstit import registry
        from ticonstit.plasticity_cards import (
            SEPARABLE_GENERATED_CONTRACTS,
            check_generated_isotropic_card,
        )

        try:
            spec = registry.get("plasticity", self.type)
        except KeyError:
            return self
        if not spec.generated:
            return self
        params = dict(self.Plastic)
        named = params.pop("type", self.type)
        if named != self.type:
            raise ValueError(
                f"Material id={self.id}: Plastic.type={named!r} conflicts with material "
                f"type={self.type!r}."
            )
        try:
            check_generated_isotropic_card(self.type, params)
        except ValueError as exc:
            raise ValueError(f"Material id={self.id}: Plastic: {exc}") from None
        yield_model = None if self.Criterion is None else self.Criterion.model
        anisotropic_route = yield_model not in (None, "j2") or self.Behaviour is not None
        if anisotropic_route and spec.contract not in SEPARABLE_GENERATED_CONTRACTS:
            raise ValueError(
                f"Material id={self.id}: type={self.type!r} evaluates R(p, edot, T) as one "
                "non-separable function, and the Criterion/Behaviour bricks need separate "
                "get_R(p, yield_scale) and get_Q(T) factors; it runs on the small-strain J2 "
                "return map only (no Criterion other than 'j2', no Behaviour)."
            )
        return self

    @model_validator(mode="after")
    def _refuse_an_anisotropic_elastic_block_that_the_law_ignores(self) -> MaterialConfig:
        """Refuse ``Elastic.C_voigt`` where the law has other moduli; it would be lost silently."""
        if not isinstance(self.Elastic, ElasticAnisotropicParams):
            return self
        kind = self.type.strip().lower()
        if kind == "logstrainhill":
            source = "K and mu of the 'Hill' block"
        elif kind == "j2finitestrain":
            source = "K and mu of the 'Plastic' block"
        elif self.Plastic is not None:
            source = "E and nu, or K and G, of an isotropic 'Elastic' block"
        elif kind == "elasticanisotropic":
            raise ValueError(
                f"Material id={self.id}: type={self.type!r} takes C_voigt from the 'Anisotropic' "
                "block, but an anisotropic 'Elastic' block gives another one. Remove the "
                "'Elastic' block."
            )
        elif kind in ("hyperelastichgo", "hgo"):
            source = "the constants of the 'HGO' block"
        elif kind == "hyperelasticneohookeanlogj":
            source = "the constants of the 'NeoHookeanLogJ' block"
        else:
            return self
        raise ValueError(
            f"Material id={self.id}: type={self.type!r} does not support anisotropic elasticity "
            f"(Elastic.model='anisotropic'): the law takes only {source} and cannot use C_voigt. "
            "C_voigt of this block works only with type='Elastic' without plasticity."
        )

    @model_validator(mode="after")
    def _validate_yarn_cohesive_carrier(self) -> MaterialConfig:
        """A yarn cohesive plane needs a plain small-strain elastic carrier without an orientation palette."""
        pf = self.PF_model
        params = getattr(pf, "params", None) if pf is not None else None
        if not isinstance(params, PFParams) or params.yarn_cohesive is None:
            return self
        if str(self.type) != "Elastic" or self.Elastic is None or self.Plastic is not None:
            raise ValueError(
                f"Material id={self.id}: PF_model.params.yarn_cohesive requires "
                "type='Elastic' with an Elastic block and no Plastic block."
            )
        if self.orientation is not None:
            raise ValueError(
                f"Material id={self.id}: PF_model.params.yarn_cohesive does not support a "
                "runtime orientation palette; supply C_voigt in the lattice frame and "
                "the crack normal in the same frame."
            )
        return self

    @model_validator(mode="after")
    def _reject_modal_amor_on_oriented_material(self) -> MaterialConfig:
        """Reject modal-Amor with an orientation palette (the mode basis is one global-frame precompute)."""
        pf = self.PF_model
        if pf is None or self.orientation is None:
            return self
        if "modal_amor" not in (pf.pf_type, pf.mechanical_degradation):
            return self
        raise ValueError(
            f"MaterialConfig id={self.id}: modal_amor is a static per-material "
            "precompute and does not support a runtime orientation palette. "
            "Supply the stiffness already in the global frame (no 'orientation' "
            "block), or keep this material on mechanical_degradation='isotropic'."
        )

    @model_validator(mode="after")
    def _require_param_block_for_aniso_type(self) -> MaterialConfig:
        """Tie each anisotropic finite-strain type to its required parameter block, and only to it."""
        required = {
            "ElasticAnisotropic": "Anisotropic",
            "HyperElasticHGO": "HGO",
            "LogStrainHill": "Hill",
            "HyperElasticNeoHookeanLogJ": "NeoHookeanLogJ",
        }
        present = {
            "Anisotropic": self.Anisotropic,
            "HGO": self.HGO,
            "Hill": self.Hill,
            "NeoHookeanLogJ": self.NeoHookeanLogJ,
        }
        if self.type in required:
            block = required[self.type]
            if present[block] is None:
                raise ValueError(
                    f"MaterialConfig: type={self.type!r} requires a {block!r} "
                    "parameter block; none was provided."
                )
        for block, value in present.items():
            owner = next(t for t, b in required.items() if b == block)
            if value is not None and self.type != owner:
                raise ValueError(
                    f"MaterialConfig: {block!r} block is only valid for "
                    f"type={owner!r}; got type={self.type!r}. Remove the "
                    f"{block!r} block or change type to {owner!r}."
                )
        return self


# Runtime-only composite-boxel materials (IDs 4-9 pairs, 10 Voigt), generated, never user YAML.
class CompositeBoxelLocalSolverConfig(BaseModel):
    """The ``composite_boxel.local_solver`` block (fields and defaults frozen in ticonstit).

    ``selective_backprojection: false`` is a diagnostic-only setting and warns.
    """

    model_config = ConfigDict(extra="forbid")

    rel_tol: float = Field(
        default=1.0e-10, ge=0, description="Relative factor of the local Newton convergence test."
    )
    abs_tol: float = Field(default=0.0, ge=0, description="Absolute floor; zero by default.")
    max_iter: int = Field(default=20, ge=1, description="Local Newton iteration cap.")
    warm_start: bool = Field(default=True, description="Seed the jump amplitude from a_cache[k].")
    selective_backprojection: bool = Field(
        default=True,
        description="Selective midpoint back-projection of inadmissible iterates (production: true).",
    )

    @model_validator(mode="after")
    def _validate_diagnostic_settings(self) -> CompositeBoxelLocalSolverConfig:
        if self.rel_tol == 0.0 and self.abs_tol == 0.0:
            raise ValueError(
                "CompositeBoxelLocalSolverConfig: rel_tol and abs_tol cannot both be zero."
            )
        if not self.selective_backprojection:
            warnings.warn(
                "composite_boxel.local_solver.selective_backprojection=false is "
                "a diagnostic/test setting; production finite-strain ComBo "
                "requires the selective midpoint back-projection.",
                UserWarning,
                stacklevel=2,
            )
        return self


class CompositeBoxelPFParams(PFParams):
    """``PFParams`` plus the scalar ``E`` the composite Wu calibration needs.

    ``C_eff`` defines no Young's modulus but ``a1 = 4 E Gc / (pi ell ft^2)`` needs one; ``E`` is used for
    that calibration only.
    """

    model: Literal["canonical", "at2_miehe", "wu_pfczm", "smeared_cohesive"] = Field(  # type: ignore[assignment]
        default="canonical", json_schema_extra=experimental_values("smeared_cohesive")
    )
    E: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Scalar Young's modulus for the composite Wu PF-CZM strength "
            "calibration ONLY (a1 = 4*E*Gc/(pi*ell*ft^2), nucleation at "
            "psi = ft^2/(2E)). Required for model='wu_pfczm' and, as the "
            "a1_ref reference modulus, for model='smeared_cohesive'; rejected "
            "otherwise. Never enters the elastic response."
        ),
    )
    # model='smeared_cohesive': mixed-mode interface law per pair boxel; Gc is G_Ic.
    # Defaults: sigma_s = sigma_n, G_IIc = Gc, bk_eta = 1, beta = 100.
    sigma_n: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Interface mode-I strength (MPa) for model='smeared_cohesive': the "
            "boxel's phase field nucleates when the interface traction reaches "
            "f_t(B) = [(1-B)/sigma_n^2 + B/sigma_s^2]^-1/2. Required."
        ),
    )
    sigma_s: float | None = Field(
        default=None,
        gt=0,
        description="Interface mode-II strength (MPa); default sigma_n (isotropic initiation).",
    )
    G_IIc: float | None = Field(
        default=None,
        gt=0,
        description="Interface mode-II fracture energy (N/mm); default Gc (BK blend inert).",
    )
    bk_eta: float | None = Field(
        default=None,
        gt=0,
        description="Benzeggagh-Kenane exponent of G_c(B); default 1.",
    )
    beta: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Dimensionless interface penalty: K_n = beta*eta_Gamma*E_n,eff, "
            "K_s = beta*eta_Gamma*G_s,eff per boxel (beta^-1 added compliance). "
            "Default 100; certified as a non-parameter by the beta-insensitivity gate."
        ),
    )

    @model_validator(mode="after")
    def _validate_smeared_cohesive(self) -> CompositeBoxelPFParams:
        smeared_only = ("sigma_n", "sigma_s", "G_IIc", "bk_eta", "beta")
        if self.model != "smeared_cohesive":
            offenders = [key for key in smeared_only if getattr(self, key) is not None]
            if offenders:
                raise ValueError(
                    "composite_boxel.pf: "
                    + ", ".join(offenders)
                    + " are the smeared-cohesive interface knobs and require "
                    f"model='smeared_cohesive'; got model={self.model!r}."
                )
            return self
        if "xi" not in self.model_fields_set:
            self.xi = 2.0
        elif abs(self.xi - 2.0) > 1e-12:
            raise ValueError("model='smeared_cohesive' requires xi=2.0")
        if self.ft is not None:
            raise ValueError(
                "model='smeared_cohesive' takes the interface strength as sigma_n, not ft"
            )
        if self.softening != "linear":
            raise ValueError(
                "model='smeared_cohesive' is the bilinear cohesive envelope "
                f"(softening='linear'); got {self.softening!r}"
            )
        conflicts = self.model_fields_set.intersection(_PF_DERIVED_COEFFICIENTS)
        if conflicts:
            raise ValueError(
                "model='smeared_cohesive' derives its low-level coefficients; remove: "
                + ", ".join(sorted(conflicts))
            )
        if self.sigma_n is None:
            raise ValueError("model='smeared_cohesive' requires sigma_n")
        return self


class CompositeBoxelInterfaceConfig(BaseModel):
    """Local cohesive interface on pair boxels (Chen 2021), not a PFF family; works without bulk PF.

    ``residual``: ``nonlinear`` (default) solves the surface-jump problem at the live strain (forces
    Newton); ``condensed_linear`` uses ``C_alg : eps``, exact only on the intact elastic prefix.
    ``bulk_coupling``: ``none`` refuses bulk damage (it would be inert on pair boxels);
    ``constituent_degradation`` degrades each constituent inside the local solve (needs ``nonlinear``).
    """

    model_config = ConfigDict(extra="forbid")

    model: Literal["chen2021"] = "chen2021"
    t0n: float = Field(gt=0.0)
    t0t: float = Field(gt=0.0)
    GIc: float = Field(gt=0.0)
    GIIc: float = Field(gt=0.0)
    eta_shape: float = Field(gt=0.0, lt=1.0, default=0.99)
    mu_interface: float = Field(default=0.0)
    residual: Literal["nonlinear", "condensed_linear"] = "nonlinear"
    bulk_coupling: Literal["none", "constituent_degradation"] = "none"

    @model_validator(mode="after")
    def _frictionless(self) -> CompositeBoxelInterfaceConfig:
        if self.model != "chen2021":
            raise ValueError(
                f"composite_boxel.interface.model must be 'chen2021'; got {self.model!r}"
            )
        if self.mu_interface != 0.0:
            raise ValueError(
                "composite_boxel.interface frictionless specialization requires "
                f"mu_interface=0; got {self.mu_interface}"
            )
        if self.bulk_coupling == "constituent_degradation" and self.residual != "nonlinear":
            raise ValueError(
                "composite_boxel.interface.bulk_coupling='constituent_degradation' "
                "requires residual='nonlinear': the condensed_linear route serves "
                "sigma_bar = C_alg : eps through the identity degradation, so bulk "
                f"damage would not reach a pair boxel. Got residual={self.residual!r}."
            )
        return self


#: Largest phase id a pair card can name: tiprpo's ``MAX_PHASES - 1`` (phase ids fit int16).
#: Which pairs a run has is checked against the bundle when the run is built.
COMPOSITE_MAX_PHASE_ID = 2**15 - 2


class CompositeBoxelPairInterfaceConfig(CompositeBoxelInterfaceConfig):
    """One entry of a per-pair ``composite_boxel.interface`` list: a Chen card plus its key.

    The key is exactly one of ``pair`` and ``bodies``, as in tifem's ``composite_boxel.interface``
    (the same keys, types and defaults). ``pair`` is an unordered pair of phase ids (``[0, 2]``
    and ``[2, 0]`` are the same pair; ``[p, p]`` the interfaces between touching bodies of phase
    ``p``), or ``"default"`` for every pair the list does not name; ``bodies`` an unordered pair
    of body ids. tifft's bundle holds phases 0-3 and no body labels yet: ``CompositeBoxelConfig``
    refuses a ``bodies`` card, and a ``[p, p]`` card and a pair the bundle lacks are refused when
    the run is built, by name.
    """

    pair: tuple[int, int] | Literal["default"] | None = Field(
        default=None,
        json_schema_extra=experimental_field(),
        description=(
            "Unordered pair of phase ids ([p, p] for touching bodies of phase p) this card "
            "governs, or 'default' for every interface not covered. Exclusive with 'bodies'."
        ),
    )
    bodies: tuple[int, int] | None = Field(
        default=None,
        json_schema_extra=experimental_field(),
        description=(
            "Unordered pair of body ids (body-labelled geometry, tiprpo format version 2): the "
            "card of the interface between these two bodies. Exclusive with 'pair'. The "
            "pairwise bundle has no body labels yet, so tifft refuses this key."
        ),
    )

    @model_validator(mode="after")
    def _known_pair(self) -> CompositeBoxelPairInterfaceConfig:
        if (self.pair is None) == (self.bodies is None):
            raise ValueError(
                "a composite_boxel.interface list card needs exactly one of 'pair' (phase ids "
                "or 'default') and 'bodies' (body ids)"
            )
        if self.bodies is not None:
            a, b = self.bodies
            if a == b or a < 0 or b < 0:
                raise ValueError(
                    f"composite_boxel.interface bodies {list(self.bodies)} must name two "
                    "different body ids (>= 0)"
                )
            return self
        if self.pair == "default":
            return self
        i, j = self.pair
        if not (0 <= i <= COMPOSITE_MAX_PHASE_ID and 0 <= j <= COMPOSITE_MAX_PHASE_ID):
            raise ValueError(
                f"composite_boxel.interface pair {list(self.pair)} must join phase ids in "
                f"0..{COMPOSITE_MAX_PHASE_ID} (tiprpo MAX_PHASES)"
            )
        return self

    @property
    def pair_key(self) -> tuple[int, int] | None:
        """The sorted phase pair; ``None`` for the default card and for a body card."""
        if self.pair is None or self.pair == "default":
            return None
        return tuple(sorted(self.pair))

    @property
    def body_key(self) -> tuple[int, int] | None:
        """The sorted body pair; ``None`` unless this is a body card."""
        return None if self.bodies is None else tuple(sorted(self.bodies))

    @property
    def card_key(self) -> tuple[str, int, int] | None:
        """``("bodies", a, b)``, ``("pair", i, j)`` (sorted) or ``None`` for the default."""
        if self.bodies is not None:
            return ("bodies", *self.body_key)
        key = self.pair_key
        return None if key is None else ("pair", *key)


def _check_pair_interface_cards(
    cards: list[CompositeBoxelPairInterfaceConfig],
) -> list[CompositeBoxelPairInterfaceConfig]:
    """Unique pairs; one ``residual`` and one ``bulk_coupling`` for the whole list."""
    if not cards:
        raise ValueError("composite_boxel.interface list needs at least one card")
    seen: set[tuple[str, int, int] | None] = set()
    for card in cards:
        key = card.card_key
        if key in seen:
            name = "pair 'default'" if key is None else f"{key[0]} {list(key[1:])}"
            raise ValueError(
                f"composite_boxel.interface lists {name} more than once; give each phase "
                "pair, each body pair (in either order) and the default at most one card"
            )
        seen.add(key)
    for name in ("residual", "bulk_coupling"):
        values = sorted({getattr(card, name) for card in cards})
        if len(values) > 1:
            raise ValueError(
                f"composite_boxel.interface cards set {name} to {values}; every card of the list "
                f"must use the same {name} (the run couples the bulk and the pairs one way)"
            )
    return cards


class CompositeBoxelCapConfig(BaseModel):
    """Temporary simultaneous-failure cap on composite voxels (Chen 2021, p. 440).

    ``P_k(d, z) = k`` if ``d > k`` and ``z > k``, else ``d``; ``z`` is never capped. A numerical
    approximation meant as a bulk upper bound the bulk problem is re-solved against (not a clip).

    Acts on bulk damage where the interface damage has failed, so it needs both in one deck: an
    enabled cap requires ``composite_boxel.bulk_pf``. On pair boxels with ``z > k_cap`` the bulk
    upper bound is ``k_cap`` and the lower bound ``min(d_n, k_cap)``; a coupled pass certifies
    only if those bounds are unchanged by its mechanics
    (``tifft.Sim_managers.wiring.pf_czm_coupling.build_cap_bounds``).
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    k_cap: float = Field(gt=0.0, lt=1.0, default=0.999)
    scope: Literal["composite"] = "composite"


class BulkAndersonConfig(BaseModel):
    """Safeguarded Anderson trials on the bulk route's outer passes (Chen21 safeguard).

    After a pass that does not certify, the mixer proposes ``d_AA`` from the window of
    ``(d_k, d_P)`` pairs; the trial is installed and re-equilibrated from the pre-pass state
    and kept only if it passes the physical gate or improves both merits strictly
    (``E_b = max(N_max / natural_map_max, N_rms / natural_map_rms)`` and
    ``Psi = sqrt((N_rms / natural_map_rms)^2 + (r_mech / rtol)^2)``); otherwise the ordinary
    candidate is restored exactly. A change of contact/loading branch or of the cap active set
    resets the window.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    depth: int = Field(default=3, ge=1)
    beta: float = Field(default=1.0, gt=0, le=1)
    warmup: int = Field(default=1, ge=0)
    regularizer: float = Field(default=0.0, ge=0)
    reduce_rank_window: bool = True


class BlockFallbackConfig(BaseModel):
    """What follows a coupled solve that failed: ``tisolvers.nonlinear.BlockFallback``.

    ``tisolvers`` owns the defaults and the checks.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["none", "staggered"] = Field(
        default=BlockFallback.kind,
        description=(
            "'staggered' solves for one field at a time from the state before the failed solve, "
            "then goes on with the coupled solve, whose tolerances accept the step."
        ),
    )
    max_passes: int = Field(
        default=BlockFallback.max_passes, description="Largest number of staggered passes."
    )
    tol: float = Field(
        default=BlockFallback.tol,
        description=(
            "The passes have settled when one pass changes no value of a field by more than "
            "this times the largest value of the field."
        ),
    )
    order: list[str] | None = Field(
        default=BlockFallback.order,
        description="Every field once, in the order of a pass (absent = the solver's order).",
    )
    resume: float = Field(
        default=BlockFallback.resume,
        description=(
            "Try the coupled solve once the scaled residual is at most this times its largest "
            "value over the passes; 0 waits for 'tol'."
        ),
    )

    @model_validator(mode="after")
    def _check(self) -> BlockFallbackConfig:
        self.settings()
        return self

    def settings(self) -> BlockFallback:
        """The settings for ``tisolvers``, which checks them."""
        return BlockFallback(**self.model_dump())


class BulkNewtonConfig(BaseModel):
    """Globalized Newton passes of ``bulk_pf.coupling: schur | monolithic`` (unpreconditioned).

    ``schur``: GMRES/FGMRES on ``S = D - C A^-1 B`` with an inner mechanical solve to
    ``inner_atol``; ``monolithic``: GMRES on the packed (mechanics, damage) pair. The step is
    capped at ``|dd|_inf <= trust_radius`` and backtracked by halves down to ``alpha_min``
    (``alpha_min_unconverged`` when the Krylov solve missed ``krylov_rtol``). ``fallback``
    takes ``kind: none`` only: these passes are not solves of a ``tisolvers`` block system.
    """

    model_config = ConfigDict(extra="forbid")

    linear_solver: Literal["gmres", "fgmres"] = "gmres"
    krylov_rtol: float = Field(default=1.0e-6, gt=0)
    krylov_maxiter: int = Field(default=240, ge=1)
    krylov_restart: int = Field(default=30, ge=2)
    inner_atol: float = Field(default=1.0e-10, gt=0)
    trust_radius: float = Field(default=0.05, gt=0)
    alpha_min: float = Field(default=1.0 / 64.0, gt=0, le=1)
    alpha_min_unconverged: float | None = Field(default=0.25, gt=0, le=1)
    fallback: BlockFallbackConfig = Field(
        default_factory=BlockFallbackConfig,
        description="What follows a failed coupled solve; only 'none' runs here.",
    )

    @model_validator(mode="after")
    def _no_fallback(self) -> BulkNewtonConfig:
        if self.fallback.settings().active:
            raise _error_at(
                "composite_boxel.bulk_pf.newton.fallback.kind='staggered' is not available: the "
                "schur and monolithic passes equilibrate the mechanics again after every trial "
                "damage, from a stored state with the history of the interface. They are not "
                "solves of a tisolvers block system, which the fallback needs. "
                "coupling='picard' is the staggered solve of the same pair.",
                self.fallback.kind,
                "fallback",
                "kind",
            )
        return self


class BulkFiberFamilyConfig(BaseModel):
    """One tow family of ``bulk_pf.fiber_modal``: material, lattice fiber axis, strength."""

    model_config = ConfigDict(extra="forbid")

    material_id: int = Field(ge=0, le=3)
    axis: Literal["x", "y", "z"]
    X_t: float = Field(gt=0, description="Axial tensile strength.")
    G_F: float = Field(gt=0, description="Fiber fracture energy.")
    isolated_voxels: Literal["reject", "local_only"] = "reject"


class BulkFiberModalConfig(BaseModel):
    """Fiber-modal rupture fields on pure tow voxels, solved by ``coupling: monolithic``.

    Each family's pure voxels degrade the fiber mode of the C-orthogonal axial split by a
    quadratic-AT1 field ``phi_F`` (``ell_F = 3 G_F E_axial / (8 (1 - kappa) X_t^2)``, bounds
    ``[phi_n, k_cap]``); the bulk ``d`` there is driven by the open complement energy.
    """

    model_config = ConfigDict(extra="forbid")

    families: list[BulkFiberFamilyConfig] = Field(min_length=1)
    kappa: float = Field(default=1.0e-4, gt=0, lt=1)
    k_cap: float = Field(default=0.999, gt=0, lt=1)

    @model_validator(mode="after")
    def _distinct(self) -> BulkFiberModalConfig:
        ids = [f.material_id for f in self.families]
        if len(set(ids)) != len(ids):
            raise ValueError("bulk_pf.fiber_modal: one family per material")
        return self


class CompositeBulkPFConfig(BaseModel):
    """Bulk phase field on composite boxels beside the local interface CZM (Picard coupling).

    One damage per voxel follows the constituent-mixture closure of the physical materials'
    AT1 ``PF_model.params``; pair boxels feel it as ``g_a(d)`` on each constituent inside the
    local surface-jump solve. ``drive: amor`` (the only accepted value) is classical Amor on
    isotropic constituents and the modal-Amor split on anisotropic ones, matched with
    ``mechanical_degradation: modal_amor``. ``vol_plus`` is refused: no tifft mechanics
    degrades only ``1/2 K <tr eps>_+^2``, so that drive and the mechanics would not be a pair.
    A step certifies when the bulk natural map passes ``natural_map_max`` (max) and
    ``natural_map_rms`` (RMS), the fresh mechanical certificate passes and no local interface
    solve failed.
    """

    model_config = ConfigDict(extra="forbid")

    drive: Literal["amor", "vol_plus"] = "amor"
    natural_map_max: float = Field(default=1.0e-5, gt=0)
    natural_map_rms: float = Field(default=1.0e-6, gt=0)
    max_outer: int = Field(default=40, ge=1, description="Coupled passes per load step.")
    max_relinearizations: int = Field(
        default=40, ge=1, description="Frozen-drive relinearizations per phase solve."
    )
    fista_maxiter: int = Field(default=4000, ge=1)
    anderson: BulkAndersonConfig | None = None
    coupling: Literal["picard", "schur", "monolithic"] = "picard"
    newton: BulkNewtonConfig = Field(default_factory=BulkNewtonConfig)
    fiber_modal: BulkFiberModalConfig | None = None

    @model_validator(mode="after")
    def _coupling_options(self) -> CompositeBulkPFConfig:
        if self.drive == "vol_plus":
            raise ValueError(
                "composite_boxel.bulk_pf.drive='vol_plus' is refused: the drive 1/2 K <tr eps>_+^2 "
                "is not the energy the mechanics degrades (pure voxels degrade the whole "
                "energy, g(d) C : eps, including compressive volumetric and deviatoric parts). "
                "Use drive='amor' with mechanical_degradation='modal_amor', the matched pair."
            )
        if self.coupling != "picard" and self.anderson is not None and self.anderson.enabled:
            raise ValueError(
                "composite_boxel.bulk_pf.anderson accelerates the Picard passes only; it "
                f"cannot run with coupling={self.coupling!r}."
            )
        if self.coupling == "monolithic" and self.newton.linear_solver != "gmres":
            raise ValueError("coupling='monolithic' runs GMRES on the packed pair only.")
        if self.fiber_modal is not None and (self.coupling != "monolithic" or self.drive != "amor"):
            raise ValueError(
                "composite_boxel.bulk_pf.fiber_modal needs coupling='monolithic' (the only "
                "route with extra damage blocks) and drive='amor' (the tow's modal split)."
            )
        # A normalized document writes the default block, so compare values, not presence.
        if self.coupling == "picard" and self.newton != BulkNewtonConfig():
            raise ValueError("composite_boxel.bulk_pf.newton applies to schur/monolithic.")
        return self


class CompositeBoxelConfig(BaseModel):
    """Deck-level composite-boxel options (only on a ``composite_boxel_bundle`` microstructure).

    ``local_solver`` is finite-strain only; ``pf`` (one damage dof per composite boxel with its own
    ``Gc, ell``) and ``interface`` (local Chen-2021 cohesive jump) are small-strain only.
    """

    model_config = ConfigDict(extra="forbid")

    local_solver: CompositeBoxelLocalSolverConfig = Field(
        default_factory=CompositeBoxelLocalSolverConfig
    )
    interface: CompositeBoxelInterfaceConfig | list[CompositeBoxelPairInterfaceConfig] | None = (
        Field(
            default=None,
            description=(
                "Local Chen-2021 cohesive interface on pair boxels: one card for every pair, or "
                "a list of cards each keyed by 'pair' (an unordered pair of phase ids, or "
                "'default' for the pairs not listed). Not a PFF family; bulk PF / "
                "composite_boxel.pf is not required."
            ),
        )
    )
    pf: CompositeBoxelPFParams | None = Field(
        default=None,
        description=(
            "Homogenized-boxel phase-field parameters for composite boxels "
            "(interface Gc / ell, and for model='wu_pfczm' the interface ft "
            "plus the calibration modulus E). Small-strain composite decks "
            "only. This is the COMPOSITE population's family; pure voxels "
            "keep their own MaterialConfig.PF_model independently."
        ),
    )
    bulk_pf: CompositeBulkPFConfig | None = Field(
        default=None,
        json_schema_extra=experimental_field(),
        description=(
            "Bulk phase field on pure and pair boxels next to composite_boxel.interface "
            "(bulk_coupling='constituent_degradation'); multiphase boxels are refused."
        ),
    )
    cap: CompositeBoxelCapConfig | None = Field(
        default=None,
        description=(
            "Adopted temporary simultaneous-failure threshold k_cap on BULK "
            "damage in composite voxels whose interface has failed. Absent -> "
            "no cap, byte-for-byte the uncapped path. It is a numerical "
            "approximation, never a physical fracture parameter."
        ),
    )

    @model_validator(mode="after")
    def _check_interface_list(self) -> CompositeBoxelConfig:
        """Refuse body cards (the pairwise bundle has no body labels), then check the keys."""
        if isinstance(self.interface, list):
            for index, card in enumerate(self.interface):
                if card.bodies is not None:
                    raise _error_at(
                        "tifft cannot run a composite_boxel.interface card keyed by 'bodies': its "
                        "pairwise bundle has no body labels yet. Key the card with 'pair' (phase "
                        "ids or 'default').",
                        list(card.bodies),
                        "interface",
                        index,
                        "bodies",
                    )
            _check_pair_interface_cards(self.interface)
        return self

    def interface_setting(self, name: str) -> Any:
        """``residual`` or ``bulk_coupling`` of the interface (one value for a whole list)."""
        if isinstance(self.interface, list):
            return getattr(self.interface[0], name)
        return getattr(self.interface, name)

    @model_validator(mode="after")
    def _validate_cap(self) -> CompositeBoxelConfig:
        """An enabled cap needs the bulk route, the only deck with both variables it couples."""
        if self.cap is None or not self.cap.enabled or self.bulk_pf is not None:
            return self
        raise ValueError(
            "composite_boxel.cap restricts BULK damage only where the INTERFACE damage z has "
            "crossed k_cap, so it needs composite_boxel.bulk_pf (bulk damage beside "
            "composite_boxel.interface). Add bulk_pf, or remove the cap block (or set "
            "enabled: false)."
        )

    @model_validator(mode="after")
    def _validate_pf_family(self) -> CompositeBoxelConfig:
        """Validate composite PF families (see lesson L222).

        ``canonical`` needs xi = 1 (AT1); ``wu_pfczm`` and ``smeared_cohesive`` also need the calibration
        modulus ``E``; ``at2_miehe`` is threshold-free and needs none.
        """
        if self.pf is None:
            return self
        if self.pf.model == "at2_miehe":
            if self.pf.E is not None or self.pf.ft is not None:
                raise ValueError("AT2 has no strength calibration; E and ft must be absent.")
            return self
        if self.pf.model == "canonical":
            if abs(self.pf.xi - 1.0) > 1.0e-12:
                raise ValueError(
                    "composite_boxel.pf model='canonical' is the xi=1 family; "
                    f"got xi={self.pf.xi!r}. Use model='wu_pfczm' (xi=2, with "
                    "ft and E) for the strength-gated cohesive family."
                )
            if self.pf.E is not None:
                raise ValueError(
                    "composite_boxel.pf.E is the Wu PF-CZM strength-calibration "
                    "modulus and requires model='wu_pfczm'; got "
                    f"model={self.pf.model!r}."
                )
            return self
        if self.pf.model == "wu_pfczm":
            # xi=2 and ft are already pinned; only the composite modulus is left
            if self.pf.E is None:
                raise ValueError(
                    "composite_boxel.pf model='wu_pfczm' requires E, the scalar "
                    "Young's modulus for the strength calibration "
                    "a1 = 4*E*Gc/(pi*ell*ft^2). A homogenized anisotropic "
                    "C_eff defines no scalar E, so the deck must supply one; "
                    "it is used for the PF-CZM calibration ONLY and never "
                    "enters the elastic response."
                )
            return self
        if self.pf.model == "smeared_cohesive":
            # the reference modulus sets a1_ref, the carrier default for multiphase boxels
            if self.pf.E is None:
                raise ValueError(
                    "composite_boxel.pf model='smeared_cohesive' requires E, the "
                    "scalar reference modulus for a1_ref = 4*E*Gc/(pi*ell*sigma_n^2) "
                    "(the per-boxel a1 of the pair boxels comes from their own "
                    "interface stiffness). Calibration ONLY; it never enters the "
                    "elastic response."
                )
            return self
        raise ValueError(
            "composite_boxel.pf supports model in ('canonical', 'wu_pfczm', "
            f"'smeared_cohesive', 'at2_miehe'); got model={self.pf.model!r}."
        )


class CompositeBoxelPairConfig(BaseModel):
    """Runtime pair material: plus/minus physical phases and a ticonstit laminate family tag (verbatim)."""

    model_config = ConfigDict(extra="forbid")

    id: int = Field(ge=4, le=9, description="Runtime pair ID (4-9, sorted unordered pairs).")
    plus_phase: int = Field(ge=0, le=3, description="Physical phase encoded as binary 1.")
    minus_phase: int = Field(ge=0, le=3, description="Physical phase encoded as binary 0.")
    family: Literal["composite_boxel_linear", "composite_boxel_finite_laminate"] = (
        "composite_boxel_linear"
    )
    local_solver: CompositeBoxelLocalSolverConfig | None = None

    @model_validator(mode="after")
    def _plus_minus_distinct(self) -> CompositeBoxelPairConfig:
        if self.plus_phase == self.minus_phase:
            raise ValueError(
                f"CompositeBoxelPairConfig id={self.id}: plus_phase and "
                f"minus_phase must differ; got {self.plus_phase}"
            )
        if self.local_solver is not None and self.family != "composite_boxel_finite_laminate":
            raise ValueError(
                f"CompositeBoxelPairConfig id={self.id}: local_solver is only "
                "meaningful for family='composite_boxel_finite_laminate' "
                f"(got family={self.family!r}); the linear condensation has "
                "no local Newton."
            )
        return self


class CompositeBoxelMixtureConfig(BaseModel):
    """Runtime multiphase-fallback material for three-/four-phase boxels (Voigt or finite Taylor mixture)."""

    model_config = ConfigDict(extra="forbid")

    id: int = Field(default=10, ge=10, le=10, description="Runtime Voigt ID (always 10).")
    phase_ids: tuple[int, int, int, int] = Field(
        default=(0, 1, 2, 3),
        description="Physical phases mixed by the Voigt fallback.",
    )
    family: Literal["composite_boxel_linear_voigt", "composite_boxel_finite_taylor"] = (
        "composite_boxel_linear_voigt"
    )

    @model_validator(mode="after")
    def _first_release_phase_ids(self) -> CompositeBoxelMixtureConfig:
        if self.phase_ids != (0, 1, 2, 3):
            raise ValueError(
                f"CompositeBoxelMixtureConfig requires phase_ids (0, 1, 2, 3); got {self.phase_ids}"
            )
        return self


class GridConfig(BaseModel):
    """Periodic voxel grid for FFT-Galerkin simulations.

    ``spacing`` is a scalar or ``(dx, dy, dz)`` (anisotropic voxels).
    """

    model_config = ConfigDict(extra="forbid")

    dims: tuple[PositiveInt, PositiveInt, PositiveInt] = Field(
        description="Grid dimensions (Nx, Ny, Nz)."
    )
    spacing: float | tuple[float, float, float] = Field(
        description="Voxel spacing, positive: a scalar for uniform grids or a (dx, dy, dz) tuple."
    )
    periodic: bool = True
    dim: Literal[3] | None = Field(
        default=None,
        description="Spatial dimension; the grid is always 3-D, so only 3 (or omitting it) is valid.",
    )

    @field_validator("spacing", mode="before")
    @classmethod
    def normalize_spacing(cls, v: Any) -> float | tuple[float, float, float]:
        """Validate and normalise spacing to float or (dx, dy, dz) float-tuple."""
        if isinstance(v, (int, float)):
            spacing: float | tuple[float, ...] = float(v)
        elif isinstance(v, (tuple, list)) and len(v) == 3:
            spacing = tuple(float(x) for x in v)
        else:
            raise ValueError(f"spacing must be a scalar or a (dx, dy, dz) 3-tuple; got {v!r}")
        # Checked here and not by the field type, whose union would report the error at
        # /grid/spacing/float instead of the key the user wrote.
        edges = spacing if isinstance(spacing, tuple) else (spacing,)
        if not all(math.isfinite(edge) and edge > 0.0 for edge in edges):
            raise ValueError(f"spacing must be positive and finite; got {v!r}")
        return spacing  # type: ignore[return-value]


class LoadingComponentEntry(BaseModel):
    """A single loading component; ``value`` is a ``TimeVaryingValue`` or a plain float."""

    model_config = ConfigDict(extra="forbid")

    field: str = Field(description="Voigt component name (e.g. 'eps_xx').")
    value: TimeVaryingValue | float = Field(
        description="Loading value — TimeVaryingValue dict or constant float."
    )


class LoadingConfig(BaseModel):
    """Macro loading: ``control`` mode plus its component list.

    ``strain``: the six ``eps_*`` components; ``deformation_gradient``: all nine ``F_ij`` (finite strain).
    ``stress``, ``mixed`` and ``displacement`` parse but raise ``NotImplementedError`` downstream.
    """

    model_config = ConfigDict(extra="forbid")

    # 'stress', 'mixed', 'displacement' parse here and fail in the strategy factory
    control: Literal["strain", "stress", "mixed", "displacement", "deformation_gradient"]
    components: list[LoadingComponentEntry] = Field(default_factory=list)
    # F-control schedule: 'component' ramps each F_ij independently; 'multiplicative_pure_shear'
    # builds barF = diag(1+l, 1/(1+l), 1) from the F_xx ramp (deformation_gradient only).
    schedule: Literal["component", "multiplicative_pure_shear"] = "component"

    @model_validator(mode="after")
    def _validate_components(self) -> LoadingConfig:
        """Require exactly the six strain or nine F components for the implemented control modes."""
        if self.control == "strain":
            self._check_component_set(
                frozenset({"eps_xx", "eps_yy", "eps_zz", "eps_xy", "eps_yz", "eps_zx"}),
                mode_label="control='strain'",
                canonical_desc="the 6 canonical Voigt fields",
            )
        elif self.control == "deformation_gradient":
            self._check_component_set(
                frozenset(
                    {
                        "F_xx",
                        "F_xy",
                        "F_xz",
                        "F_yx",
                        "F_yy",
                        "F_yz",
                        "F_zx",
                        "F_zy",
                        "F_zz",
                    }
                ),
                mode_label="control='deformation_gradient'",
                canonical_desc="the 9 deformation-gradient components",
            )
        # multiplicative_pure_shear is finite-strain (F-control) only
        if self.schedule == "multiplicative_pure_shear" and self.control != "deformation_gradient":
            raise ValueError(
                "loading.schedule='multiplicative_pure_shear' requires "
                "loading.control='deformation_gradient' (it builds a macro "
                f"deformation gradient); got control={self.control!r}."
            )
        return self

    def _check_component_set(
        self,
        expected: frozenset[str],
        *,
        mode_label: str,
        canonical_desc: str,
    ) -> None:
        """Raise ValueError if ``components`` doesn't match ``expected`` exactly."""
        field_names = [entry.field for entry in self.components]
        field_set = set(field_names)

        if len(field_names) != len(field_set):
            duplicates = [f for f in field_names if field_names.count(f) > 1]
            raise ValueError(
                f"LoadingConfig: duplicate field names in components: {sorted(set(duplicates))}"
            )

        missing = expected - field_set
        if missing:
            raise ValueError(
                f"LoadingConfig: {mode_label} requires all {len(expected)} "
                f"fields ({canonical_desc}); missing: {sorted(missing)}"
            )

        extra = field_set - expected
        if extra:
            raise ValueError(
                f"LoadingConfig: {mode_label} only accepts {canonical_desc}; "
                f"unknown: {sorted(extra)}"
            )


class FFTSolverConfig(BaseModel):
    """FFT-Galerkin solver configuration.

    ``backend`` defaults to automatic selection. Explicit backends are ``pytorch``,
    ``cufft``, and the ``taichi_f64`` reference. ``mechanical_scheme``:
    ``standard``, ``rotated``, ``fd``, ``central``; ``phase_field_scheme`` is ``standard`` only.
    ``nyquist`` (even grids): ``component`` (default), ``plane`` (GooseFFT goldens) or ``native``
    (``rotated``/``fd`` only: keeps the Nyquist bin a one-voxel compliant layer needs).
    """

    model_config = ConfigDict(extra="forbid")

    backend: Literal["auto", "pytorch", "taichi_f64", "cufft"] = Field(
        default="auto",
        description="Use cuFFT on eligible FP64 CUDA field routes or PyTorch otherwise. FP32 cuFFT requires experimental opt-in.",
    )
    mechanical_backend: Literal["auto", "legacy", "cufft_fields"] = Field(
        default="auto",
        description="Select field storage automatically with the FP64 CUDA backend. FP32 field storage requires experimental opt-in.",
    )
    phase_backend: Literal["auto", "legacy", "cufft_fields"] = Field(
        default="auto",
        description="Select field storage automatically with the FP64 CUDA backend. FP32 field storage requires experimental opt-in.",
    )
    mechanical_scheme: Literal["standard", "rotated", "fd", "central"] = Field(
        default="standard",
        validation_alias=AliasChoices("mechanical_scheme", "scheme"),
    )
    phase_field_scheme: Literal["standard"] = Field(
        default="standard",
        validation_alias=AliasChoices("phase_field_scheme", "laplacian_scheme"),
    )
    nyquist: Literal["component", "plane", "native"] = "component"
    # The FFT transform is direct; these two have no consumer and only accept their defaults so
    # older decks that restate them still load. The working budgets live on solver.mechanical.
    rtol: float = Field(default=1e-6, gt=0)
    maxiter: int = Field(default=200, gt=0)

    @model_validator(mode="after")
    def _reject_inert_iteration_budgets(self) -> FFTSolverConfig:
        """Refuse a non-default ``rtol``/``maxiter``: nothing iterates on the FFT block."""
        if self.rtol != 1e-6:
            raise ValueError(
                "solver.fft.rtol has no effect (the FFT is a direct transform); set the "
                "mechanical tolerance with solver.mechanical.rtol."
            )
        if self.maxiter != 200:
            raise ValueError(
                "solver.fft.maxiter has no effect (the FFT is a direct transform); set the "
                "iteration budgets with solver.mechanical.krylov_maxiter / newton_maxiter."
            )
        return self

    @model_validator(mode="before")
    @classmethod
    def reject_conflicting_frequency_aliases(cls, data: Any) -> Any:
        """Reject ambiguous documents that provide disagreeing old/new keys."""
        if not isinstance(data, dict):
            return data
        pairs = (
            ("mechanical_scheme", "scheme"),
            ("phase_field_scheme", "laplacian_scheme"),
        )
        for canonical, legacy in pairs:
            if canonical in data and legacy in data and data[canonical] != data[legacy]:
                raise ValueError(
                    f"Conflicting FFT fields {canonical!r}={data[canonical]!r} and "
                    f"legacy {legacy!r}={data[legacy]!r}."
                )
        return data

    @model_validator(mode="after")
    def reject_native_nyquist_without_difference_symbol(self) -> FFTSolverConfig:
        """``native`` is only meaningful for the Rotated/FD forward-difference symbols."""
        if self.nyquist == "native" and self.mechanical_scheme not in ("rotated", "fd"):
            raise ValueError(
                "solver.fft.nyquist='native' requires mechanical_scheme 'rotated' or "
                f"'fd'; got {self.mechanical_scheme!r}. The standard/central symbols "
                "have no Hermitian-consistent value at the self-paired Nyquist bin."
            )
        return self

    @property
    def scheme(self) -> Literal["standard", "rotated", "fd", "central"]:
        """Deprecated read-only alias for :attr:`mechanical_scheme`."""
        return self.mechanical_scheme

    @property
    def laplacian_scheme(self) -> Literal["standard"]:
        """Deprecated read-only alias for :attr:`phase_field_scheme`."""
        return self.phase_field_scheme


class _FP32FFTSolverConfig(FFTSolverConfig):
    """Direct cuFFT and field transforms still require opt-in at single precision."""

    backend: Literal["auto", "pytorch", "taichi_f64", "cufft"] = Field(
        default="auto",
        json_schema_extra=experimental_values("cufft"),
    )
    mechanical_backend: Literal["auto", "legacy", "cufft_fields"] = Field(
        default="auto",
        json_schema_extra=experimental_values("cufft_fields"),
        description="Opt-in cuFFT projection with Taichi-owned mechanics buffers.",
    )
    phase_backend: Literal["auto", "legacy", "cufft_fields"] = Field(
        default="auto",
        json_schema_extra=experimental_values("cufft_fields"),
        description="Opt-in phase operator and preconditioner transforms on Taichi-owned fields.",
    )


class AndersonFixedPointConfig(BaseModel):
    """Safeguarded Anderson knobs, forwarded to tisolvers ``SafeguardedAndersonConfig``."""

    model_config = ConfigDict(extra="forbid")

    depth: int = Field(default=5, ge=1)
    omega: float = Field(default=1.0, gt=0)
    beta: float = Field(default=1.0, gt=0, le=1)
    max_iterations: int = Field(default=200, ge=1)
    max_evaluations: int = Field(default=600, ge=3)
    max_damping_reductions: int = Field(default=6, ge=0)
    safeguard_ratio: float = Field(default=1.0, gt=0)
    safeguard_window: int = Field(default=5, ge=1)
    rank_tol: float | None = Field(default=None, gt=0)
    regularizer: float = Field(default=0.0, ge=0)


class MechanicalFixedPointConfig(BaseModel):
    """Reference-medium fixed point ``x <- x - omega Gamma0 G:sigma(x)`` with Anderson mixing.

    Converged iff ``||G:sigma|| <= tolerance * max(||sigma||, scale_floor)`` (lattice L2 norms).
    ``reference_poisson`` pins the isotropic reference's Poisson ratio; ``None`` derives it from
    the volume-mean tangent at the start of each solve.
    """

    model_config = ConfigDict(extra="forbid")

    tolerance: float = Field(default=1e-6, gt=0)
    scale_floor: float = Field(default=0.0, ge=0)
    reference_poisson: float | None = Field(default=None, gt=-1, lt=0.5)
    anderson: AndersonFixedPointConfig = Field(default_factory=AndersonFixedPointConfig)


class MechanicalSolverConfig(BaseModel):
    """FFT mechanical sub-solver configuration (outer iteration and inner Krylov method).

    ``composite_jacobian_policy`` changes only the Krylov operator on ComBo scalar-g decks: ``exact``
    (default); ``floor``/``undamaged`` remove composite damage contrast and force Newton.
    """

    model_config = ConfigDict(extra="forbid")

    # ``newton_krylov`` forces the Newton outer loop (nonlinear_mode 'auto' resolves to 'newton'
    # and 'linear' is refused); ``implicit_stag`` leaves the choice to ``nonlinear_mode``.
    type: Literal["implicit_stag", "newton_krylov"] = "implicit_stag"
    formulation: Literal["strain_galerkin", "displacement_jfft"] = "strain_galerkin"
    # 'anderson_fixed_point' replaces the Krylov solve by safeguarded Anderson on the
    # reference-medium fixed point (small strain, no bulk plasticity); tuned by ``fixed_point``.
    nonlinear_mode: Literal["auto", "linear", "newton", "anderson_fixed_point"] = Field(
        default="auto", json_schema_extra=experimental_values("anderson_fixed_point")
    )
    fixed_point: MechanicalFixedPointConfig | None = Field(
        default=None, json_schema_extra=experimental_field()
    )
    linear_solver: Literal["cg", "gmres", "fgmres", "bicgstab", "minres"] = "cg"
    preconditioner: Literal["none", "diagonal", "green", "green_jacobi", "reference_green"] = "none"
    rtol: float = Field(default=1e-6, gt=0)
    atol: float | None = Field(default=None, gt=0)
    krylov_maxiter: int = Field(default=2000, gt=0)
    newton_maxiter: int = Field(default=8, gt=0)
    maxiter: int | None = Field(default=None, gt=0, exclude=True, repr=False)
    composite_jacobian_policy: Literal["exact", "floor", "undamaged"] = "exact"
    composite_jacobian_floor: float | None = Field(default=None, gt=0, le=1)
    nk_line_search: bool = True
    nk_armijo_c1: float = Field(default=1e-4, gt=0, lt=1)
    nk_armijo_rho: float = Field(default=0.5, gt=0, lt=1)
    nk_armijo_c1_adapt: bool = False
    # 'constant' (not the tisolvers default): loose forcing stalls the plastic operator
    nk_eta_choice: Literal["constant", "eisenstat_walker"] = "constant"
    nk_eta_constant: float = Field(default=1e-8, gt=0)
    nk_krylov_maxiter: int | None = Field(default=None, gt=0)
    krylov_restart: int = Field(
        default=20,
        ge=2,
        le=100,
        description="Arnoldi cycle (restart length) of the gmres and fgmres mechanical solvers.",
    )
    krylov_max_restart: int | None = Field(
        default=None,
        ge=2,
        le=100,
        description=(
            "Krylov basis allocation ceiling for gmres/fgmres; Newton-Krylov may widen a "
            "stalled cycle up to it. Unset: min(2 * krylov_restart, 100)."
        ),
    )

    @model_validator(mode="after")
    def _validate_formulation_and_iteration_budgets(self) -> MechanicalSolverConfig:
        """Validate the JFFT solver matrix and migrate the legacy iteration cap."""
        if self.maxiter is not None:
            explicit_budgets = {"krylov_maxiter", "newton_maxiter"}.intersection(
                self.model_fields_set
            )
            if explicit_budgets:
                raise ValueError(
                    "solver.mechanical.maxiter is the legacy shared iteration cap and "
                    "cannot be combined with krylov_maxiter/newton_maxiter; use the "
                    "two explicit budgets instead."
                )
            self.krylov_maxiter = self.maxiter
            self.newton_maxiter = self.maxiter

        if self.krylov_max_restart is not None and self.krylov_max_restart < self.krylov_restart:
            raise ValueError(
                "solver.mechanical.krylov_max_restart must be >= krylov_restart; got "
                f"{self.krylov_max_restart} < {self.krylov_restart}."
            )
        for knob, default in (("krylov_restart", 20), ("krylov_max_restart", None)):
            if getattr(self, knob) != default and self.linear_solver not in ("gmres", "fgmres"):
                raise ValueError(
                    f"solver.mechanical.{knob} applies to linear_solver 'gmres' or 'fgmres' "
                    f"only; got {self.linear_solver!r}."
                )

        if self.type == "newton_krylov":
            if self.nonlinear_mode == "linear":
                raise ValueError(
                    "solver.mechanical.type='newton_krylov' contradicts "
                    "nonlinear_mode='linear'; use type='implicit_stag' for the single "
                    "linear solve, or nonlinear_mode 'auto'/'newton'."
                )
            if self.preconditioner == "diagonal":
                raise ValueError(
                    "solver.mechanical.preconditioner='diagonal' needs the linear "
                    "strain-Galerkin CG path, which type='newton_krylov' never takes; use "
                    "type='implicit_stag' or another preconditioner."
                )

        if self.composite_jacobian_policy == "floor":
            if self.composite_jacobian_floor is None:
                raise ValueError(
                    "solver.mechanical.composite_jacobian_policy='floor' requires "
                    "composite_jacobian_floor in (0, 1]."
                )
        elif self.composite_jacobian_floor is not None:
            raise ValueError(
                "solver.mechanical.composite_jacobian_floor is only valid with "
                "composite_jacobian_policy='floor'."
            )

        if self.formulation == "displacement_jfft":
            if self.composite_jacobian_policy in ("floor", "undamaged"):
                raise ValueError(
                    "displacement_jfft is a linear-only formulation; "
                    f"composite_jacobian_policy={self.composite_jacobian_policy!r} "
                    "forces Newton (use 'exact', or strain_galerkin)."
                )
            if self.type != "implicit_stag":
                raise ValueError(
                    "displacement_jfft is a stateless linear-elastic formulation and "
                    "requires solver.mechanical.type='implicit_stag'."
                )
            if self.linear_solver != "cg":
                raise ValueError(
                    "displacement_jfft supports only the symmetric CG/PCG solver; "
                    "set solver.mechanical.linear_solver='cg'."
                )
            if self.preconditioner in {"diagonal", "reference_green"}:
                raise ValueError(
                    "the diagonal and reference_green preconditioners belong to "
                    "strain_galerkin; use 'none', 'green', or 'green_jacobi' with "
                    "displacement_jfft."
                )
        elif self.preconditioner in {"green", "green_jacobi"}:
            raise ValueError(
                "green and green_jacobi are displacement_jfft preconditioners; "
                "use 'none' or 'diagonal' with strain_galerkin."
            )

        if self.nonlinear_mode == "anderson_fixed_point":
            if self.type != "implicit_stag" or self.formulation != "strain_galerkin":
                raise ValueError(
                    "nonlinear_mode='anderson_fixed_point' needs type='implicit_stag' and "
                    "formulation='strain_galerkin'."
                )
            if self.preconditioner != "none" or self.composite_jacobian_policy != "exact":
                raise ValueError(
                    "nonlinear_mode='anderson_fixed_point' runs no Krylov solve: leave "
                    "preconditioner='none' and composite_jacobian_policy='exact'."
                )
        elif self.fixed_point is not None:
            raise ValueError(
                "solver.mechanical.fixed_point applies only to "
                "nonlinear_mode='anderson_fixed_point'."
            )
        return self


class TimeConfig(BaseModel):
    """Time integration parameters."""

    model_config = ConfigDict(extra="forbid")

    total: float = Field(gt=0, description="Total simulation time.")
    n_steps: int = Field(gt=0, description="Number of time steps.")
    dt: float = Field(gt=0, description="Time step size.")


class VariationalEnergyRouteConfig(BaseModel):
    """``solver.variational_energy``: the incremental-energy route on a composite boxel lattice.

    Each load step minimizes one reduced incremental energy over the compatible strain
    fluctuation and the bulk damage (local laminate unknowns condensed per boxel) with a
    tisolvers bound-constrained optimizer, then commits the state only after a fresh common
    certificate passes and no negative curvature is detected. ``V0_bulk_variational`` bonds
    the pair constituents perfectly; ``V1_equal_gc_interface`` adds the variational
    equal-toughness cohesive interface on pair boxels (``interface`` required).
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    profile: Literal["V0_bulk_variational", "V1_equal_gc_interface"]
    method: Literal["plbfgs", "trust_region"] = "plbfgs"
    interface: VariationalEqualGcInterfaceConfig | None = None
    strain_scale: float = Field(default=0.03, gt=0)
    energy_density_scale: float = Field(default=0.5, gt=0)
    max_iterations: int = Field(default=120, ge=1)
    max_objective_evaluations: int = Field(default=400, ge=1)
    mechanical_tolerance: float = Field(default=1.0e-9, gt=0)
    damage_tolerance: float = Field(default=1.0e-10, gt=0)
    rms_tolerance: float = Field(default=1.0e-9, gt=0)

    @model_validator(mode="after")
    def _profile_contract(self) -> VariationalEnergyRouteConfig:
        if self.profile == "V0_bulk_variational" and self.interface is not None:
            raise ValueError(
                "solver.variational_energy: V0_bulk_variational has no interface model"
            )
        if self.profile == "V1_equal_gc_interface" and self.interface is None:
            raise ValueError(
                "solver.variational_energy: V1_equal_gc_interface needs an explicit interface block"
            )
        return self


class SolverConfig(BaseModel):
    """Top-level solver block: time, FFT, mechanical and damage sub-solvers.

    ``route`` selects the solve: ``residual`` (the default staggered / coupled residual
    routes) or ``variational_energy`` (the incremental-energy route, configured by
    ``variational_energy``).
    """

    model_config = ConfigDict(extra="forbid")

    time: TimeConfig
    fft: FFTSolverConfig = Field(default_factory=FFTSolverConfig)
    mechanical: MechanicalSolverConfig = Field(default_factory=MechanicalSolverConfig)
    damage: DamageSolverConfig | None = None
    route: Literal["residual", "variational_energy"] = Field(
        default="residual", json_schema_extra=experimental_values("variational_energy")
    )
    variational_energy: VariationalEnergyRouteConfig | None = Field(
        default=None, json_schema_extra=experimental_field()
    )

    @model_validator(mode="after")
    def _route_block(self) -> SolverConfig:
        if (self.route == "variational_energy") != (self.variational_energy is not None):
            raise ValueError(
                "solver.route='variational_energy' and the solver.variational_energy block go "
                "together: set both or neither."
            )
        return self


class MechanicsPhysicsConfig(BaseModel):
    """Mechanics physics block."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    formulation: Literal["small_strain", "finite_strain"] = "small_strain"
    # 'dynamic' parses so the error can say why it is refused.
    analysis_type: Literal["quasi_static", "dynamic"] = "quasi_static"

    @model_validator(mode="after")
    def _reject_dynamic(self) -> MechanicsPhysicsConfig:
        """tifft solves periodic cell equilibrium only; there is no inertia term to integrate."""
        if self.analysis_type == "dynamic":
            raise ValueError(
                "physics.mechanics.analysis_type='dynamic' is not supported: tifft is a "
                "quasi-static FFT-Galerkin solver with no inertia. Use 'quasi_static' "
                "(or tifem for dynamics)."
            )
        return self


class InitialDamageVoxelConfig(BaseModel):
    """Initial PFF damage from a voxel NPZ (``(nx, ny, nz)``; trilinearly resampled if dims differ)."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["voxel"]
    path: Path
    field: str = Field(
        default="damage", description="Key into the NPZ archive for the damage array."
    )
    clip: bool = Field(default=True, description="Clamp values into [0, 1).")


class InitialDamagePatternConfig(BaseModel):
    """Initial PFF damage and History from an analytic tiprpo pattern evaluated on the grid."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["pattern"]
    pattern: Literal[
        "penny",
        "cylinder_conic",
        "curved_band",
        "sphere",
        "ellipsoid",
        "superellipsoid",
    ]
    family: Literal["pfczm", "at1", "at2"] = "pfczm"

    Gf: float = Field(gt=0)
    ft: float = Field(gt=0)
    E0: float = Field(gt=0)
    ell0: float = Field(gt=0)

    center: list[float] = Field(min_length=3, max_length=3)
    radius: float | None = Field(default=None, gt=0)
    d0: float = Field(default=0.999, gt=0, lt=1.0)
    profile: Literal["gaussian", "exp", "tanh"] = "gaussian"

    normal: list[float] | None = Field(default=None, min_length=3, max_length=3)
    axis: list[float] | None = Field(default=None, min_length=3, max_length=3)
    length: float | None = Field(default=None, gt=0)
    cone_length: float | None = Field(default=None, ge=0)
    tx: float | None = None
    ty: float | None = None
    tz: float | None = None
    theta0: float = 0.0
    use_anisotropic_metric: bool = True

    semi_axes: list[float] | None = Field(default=None, min_length=3, max_length=3)
    exponent: float | None = Field(default=None, ge=2.0, le=20.0)
    surface_eps: float | None = Field(
        default=None,
        ge=0.0,
        description=(
            "Pore patterns only (sphere / ellipsoid / superellipsoid). "
            "Ignored on crack patterns. None uses tiprpo's 0.2*ell0 sentinel."
        ),
    )
    fd_grad: bool = False

    grid_size: list[int] = Field(default=[64, 64, 64], min_length=3, max_length=3)
    spacing: float | None = Field(default=None, gt=0)
    residual_tol: float = Field(default=1e-6, gt=0)
    use_laplacian_history: bool = True

    @model_validator(mode="after")
    def _check_pattern_geometry(self) -> InitialDamagePatternConfig:
        if self.pattern == "penny" and self.normal is None:
            raise ValueError("pattern='penny' requires 'normal'.")
        if self.pattern == "cylinder_conic":
            if self.axis is None or self.length is None or self.cone_length is None:
                raise ValueError(
                    "pattern='cylinder_conic' requires 'axis', 'length', 'cone_length'."
                )
        if self.pattern == "curved_band":
            if self.normal is None or self.tx is None or self.ty is None or self.tz is None:
                raise ValueError("pattern='curved_band' requires 'normal', 'tx', 'ty', 'tz'.")
        if (
            self.pattern
            in (
                "penny",
                "cylinder_conic",
                "curved_band",
                "sphere",
            )
            and self.radius is None
        ):
            raise ValueError(f"pattern='{self.pattern}' requires 'radius'.")

        if self.pattern in ("ellipsoid", "superellipsoid") and self.semi_axes is None:
            raise ValueError(f"pattern='{self.pattern}' requires 'semi_axes'.")
        if self.semi_axes is not None and any(v <= 0.0 for v in self.semi_axes):
            raise ValueError(f"semi_axes entries must be > 0; got {self.semi_axes}.")

        # AT2 guidance: warn, never reject
        if self.family == "at2" and self.pattern in (
            "sphere",
            "ellipsoid",
            "superellipsoid",
        ):
            if self.profile != "exp":
                warnings.warn(
                    "pattern="
                    f"'{self.pattern}' with family='at2' and profile='{self.profile}': "
                    "tiprpo AT2 H-inversion is admissible in the far tail for "
                    "profile='exp' (the AT2 1-D optimum). gaussian/tanh far tails "
                    "can drive H_raw below the floor. Prefer profile: exp.",
                    UserWarning,
                    stacklevel=2,
                )
            if self.pattern == "ellipsoid" and self.exponent is not None:
                warnings.warn(
                    "pattern='ellipsoid' ignores 'exponent' (the seed is n=2); "
                    "use pattern='superellipsoid' to set n.",
                    UserWarning,
                    stacklevel=2,
                )
            if (
                self.pattern == "superellipsoid"
                and self.exponent is not None
                and self.exponent > 3.0
            ):
                warnings.warn(
                    f"pattern='superellipsoid' with family='at2' and exponent="
                    f"{self.exponent}: AT2 far-tail admissibility depends on "
                    "material (Y0 = ft^2/(2 E0)), local-grid clearance "
                    "(~14*ell0 for profile='exp'), and exponent. Raising n "
                    "is one input to frac_need_clamp, not the governing one. "
                    "Inspect seeder quality metrics, enlarge the local grid, "
                    "or lower exponent. "
                    "see docs/libs/tiprpo/damage_seeding/DOCS.md §2.6 Pore distance fields",
                    UserWarning,
                    stacklevel=2,
                )
        return self


class DamagePhysicsConfig(BaseModel):
    """Damage physics block; unsupported modes fail closed (see lesson L020)."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    model: Literal["phase_field", "GTN", "none"] = "none"
    coupling: Literal["staggered", "monolithic"] = "staggered"
    # Deprecated and never consulted: the phase-field model is materials[].PF_model.pf_type.
    pf_type: Literal["asb", "spall", "coupled"] | None = Field(default=None, deprecated=True)
    # Only 0 is accepted; the phase-field viscosity is configured by solver.damage.viscosity.
    pf_viscosity: float = 0.0
    frozen: bool = Field(
        default=False,
        json_schema_extra=experimental_field(),
        description=(
            "Install initial_damage and never solve the phase field: each load step is one "
            "mechanical solve on the fixed damage. Requires initial_damage; solver.damage is "
            "refused (nothing would read it)."
        ),
    )
    a1_latch: Literal["live", "monotone"] = Field(
        default="live",
        json_schema_extra=experimental_values("monotone"),
        description=(
            "Un-initiated branch of the smeared-cohesive Wu coefficient a1: 'live' follows the "
            "current state; 'monotone' latches it so it never decreases. 'monotone' is a "
            "different constitutive response and is recorded in the run manifest. Needs a "
            "smeared-cohesive carrier (composite_boxel.pf.model='smeared_cohesive' or a "
            "material yarn_cohesive block)."
        ),
    )
    initial_damage: (
        list[
            Annotated[
                InitialDamageVoxelConfig | InitialDamagePatternConfig,
                Field(discriminator="type"),
            ]
        ]
        | None
    ) = Field(
        default=None,
        description=(
            "Optional pre-existing damage seeding: a list of seed configs "
            "(voxel NPZ and/or analytic PF pattern). Each entry is applied "
            "once in the SimDataBridge step 3 after SimData allocation and "
            "merged element-wise (max of damage, max of History)."
        ),
    )

    @model_validator(mode="after")
    def _frozen_needs_initial_damage(self) -> DamagePhysicsConfig:
        """Frozen damage is the seeded field held fixed; without a seed there is nothing to hold."""
        if self.frozen:
            if not (self.enabled and self.model == "phase_field"):
                raise ValueError(
                    "physics.damage.frozen=true requires enabled=true and model='phase_field'."
                )
            if not self.initial_damage:
                raise ValueError(
                    "physics.damage.frozen=true requires physics.damage.initial_damage."
                )
        return self

    @model_validator(mode="after")
    def _reject_inert_viscosity(self) -> DamagePhysicsConfig:
        """``pf_viscosity`` has no consumer; refuse a value that would be silently ignored."""
        if self.pf_viscosity != 0.0:
            raise ValueError(
                "physics.damage.pf_viscosity has no effect; configure phase-field viscosity "
                "with solver.damage.viscosity (Duvaut-Lions, e.g. viscosity: {tau: ...})."
            )
        return self

    @model_validator(mode="after")
    def _reject_unsupported_modes(self) -> DamagePhysicsConfig:
        """Raise ``NotImplementedError`` for legal-but-unimplemented damage modes."""
        if self.model == "GTN":
            raise NotImplementedError(
                "damage.model='GTN' is reserved for a future phase; no "
                "runtime support today. Use 'phase_field' or 'none'. The "
                "supported combinations are listed in "
                "docs/apps/tifft/api/config-reference.md."
            )
        if self.coupling == "monolithic":
            raise NotImplementedError(
                "damage.coupling='monolithic' is reserved for a future "
                "phase; no runtime support today. Use 'staggered'. The "
                "supported combinations are listed in "
                "docs/apps/tifft/api/config-reference.md."
            )
        return self


class PhysicsConfig(BaseModel):
    """Physics selection block (mechanics + damage)."""

    model_config = ConfigDict(extra="forbid")

    mechanics: MechanicsPhysicsConfig = Field(default_factory=MechanicsPhysicsConfig)
    damage: DamagePhysicsConfig = Field(default_factory=DamagePhysicsConfig)


def validate_displacement_jfft_compatibility(
    *,
    formulation: str,
    physics_formulation: str,
    loading_control: str,
    grid_periodic: bool,
    grid_dims: tuple[int, int, int] | None,
    fft_backend: str,
    nonlinear_mode: str,
    preconditioner: str,
    unsupported_material_ids: tuple[int, ...] = (),
    oriented_material_ids: tuple[int, ...] = (),
    spectral_material_ids: tuple[int, ...] = (),
    composite_jacobian_policy: str = "exact",
    composite_pf_model: str | None = None,
    yarn_cohesive_material_ids: tuple[int, ...] = (),
) -> None:
    """Validate the cross-field contract shared by every J-FFT entry point.

    ``grid_dims=None`` is allowed only before the grid is loaded; runtime callers re-check with real dims.
    The ``smeared_cohesive`` composite family is refused (see lesson L223).
    """
    if formulation != "displacement_jfft":
        return
    if composite_pf_model == "smeared_cohesive":
        raise ValueError(
            "displacement_jfft does not implement the smeared_cohesive composite "
            "family (its mechanics is the per-boxel series condensation "
            "C_box(phi, contact), not g(phi) C_eff); use the Green-operator "
            "formulation with composite_boxel.pf.model='smeared_cohesive'."
        )
    if yarn_cohesive_material_ids:
        raise ValueError(
            "displacement_jfft does not implement the yarn transverse cohesive family "
            "(PF_model.params.yarn_cohesive on material ids "
            f"{tuple(int(i) for i in yarn_cohesive_material_ids)}); use the Green-operator "
            "formulation."
        )
    if physics_formulation != "small_strain":
        raise ValueError("displacement_jfft requires physics.mechanics.formulation='small_strain'.")
    if loading_control != "strain":
        raise ValueError("displacement_jfft currently supports only macroscopic strain control.")
    if not grid_periodic:
        raise ValueError("displacement_jfft requires grid.periodic=true.")
    if fft_backend not in ("auto", "pytorch", "cufft"):
        raise ValueError(
            "displacement_jfft requires solver.fft.backend='pytorch', 'cufft', or 'auto'."
        )
    if (
        grid_dims is not None
        and preconditioner == "green_jacobi"
        and any(dim % 2 for dim in grid_dims)
    ):
        raise ValueError(
            "displacement_jfft with green_jacobi requires even grid dimensions; "
            f"got grid.dims={grid_dims!r}."
        )
    if nonlinear_mode == "newton":
        raise ValueError(
            "displacement_jfft is a linear-only formulation; "
            "nonlinear_mode='newton' is not supported (use 'auto' or 'linear')."
        )
    if composite_jacobian_policy in ("floor", "undamaged"):
        raise ValueError(
            "displacement_jfft is a linear-only formulation; "
            f"composite_jacobian_policy={composite_jacobian_policy!r} "
            "forces Newton (use 'exact', or strain_galerkin)."
        )
    if unsupported_material_ids:
        raise ValueError(
            "displacement_jfft accepts only stateless type='Elastic' materials; "
            f"unsupported material ids={list(unsupported_material_ids)!r}."
        )
    if oriented_material_ids:
        raise ValueError(
            "displacement_jfft does not yet materialize per-voxel orientation "
            f"into C(x); oriented material ids={list(oriented_material_ids)!r}."
        )
    if spectral_material_ids:
        # any full mechanical split is strain dependent, so not a constant coefficient here
        raise ValueError(
            "displacement_jfft does not support mechanical_degradation='spectral' "
            "or 'modal_amor' (strain-dependent full mechanical splits); material ids="
            f"{list(spectral_material_ids)!r}."
        )


# (xi, m, a1, a2, a3) of AT2 with omega = (1-d)^2: (1-d)^2 + 2d(1 - d/2) == 1.
_QUADRATIC_AT2_PROFILE: dict[str, float] = {"xi": 0.0, "m": 2.0, "a1": 2.0, "a2": -0.5, "a3": 0.0}


def _is_quadratic_at2(params: PFParams) -> bool:
    """True when the resolved coefficients give ``alpha = d^2`` and ``omega = (1-d)^2``."""
    if params.model == "at2_miehe":
        return True
    if params.model != "canonical":
        return False
    from ticonstit.PFF.normalize_pf_params import normalize_pf_params

    resolved = normalize_pf_params(pf_params_for_builder(params))
    return all(
        abs(float(resolved[key]) - value) <= 1e-12 for key, value in _QUADRATIC_AT2_PROFILE.items()
    )


def _phase_field_parameter_sets(config: SimConfig) -> list[tuple[str, PFParams]]:
    """Every phase-field parameter set of a deck, labelled for error messages."""
    sets: list[tuple[str, PFParams]] = []
    for material in config.materials:
        pf_model = material.PF_model
        if pf_model is None or pf_model.params is None:
            continue
        params = pf_model.params
        if isinstance(params, CoupledPFParams):
            for branch in ("asb", "spall"):
                branch_params = getattr(params, branch)
                sets.append((f"material {material.id} {branch}", branch_params))
        else:
            sets.append((f"material {material.id}", params))
    if config.composite_boxel is not None and config.composite_boxel.pf is not None:
        sets.append(("composite_boxel.pf", config.composite_boxel.pf))
    return [(f"{label} ({_pf_family_name(p)})", p) for label, p in sets]


def _pf_family_name(params: PFParams) -> str:
    if params.model != "canonical":
        return f"model={params.model!r}"
    return f"model='canonical', xi={params.xi:g}"


PFCZM_OVERRIDE_FIELD = "allow_pfczm_nonconvex_onset"


def _material_calibration_E(material: MaterialConfig) -> float | None:
    """The modulus a material's build calibrates PF-CZM with: ``E``, ``9KG/(3K+G)``, or the
    calibration ``E`` of an anisotropic block (absent: no calibration, so no check)."""
    elastic = material.Elastic
    if isinstance(elastic, ElasticParams):
        return float(elastic.E)
    if isinstance(elastic, BulkShearElasticParams):
        return 9.0 * elastic.K * elastic.G / (3.0 * elastic.K + elastic.G)
    if isinstance(elastic, ElasticAnisotropicParams) and elastic.E is not None:
        return float(elastic.E)
    return None


def _pf_block_groups(config: SimConfig) -> list[list[tuple[str, PFParams, float | None]]]:
    """Phase-field blocks as ``(subject, params, E)``, one group per material (both drivers of a
    coupled card) and one for ``composite_boxel.pf``; each group gets at most one warning."""
    groups = []
    for material in config.materials:
        params = getattr(material.PF_model, "params", None)
        if params is None:
            continue
        prefix = f"material id={material.id} PF_model.params"
        blocks = (
            [(f"{prefix}.asb", params.asb), (f"{prefix}.spall", params.spall)]
            if isinstance(params, CoupledPFParams)
            else [(prefix, params)]
        )
        elastic_E = _material_calibration_E(material)
        groups.append([(s, p, elastic_E) for s, p in blocks])
    boxel = config.composite_boxel
    if boxel is not None and boxel.pf is not None:
        groups.append([("composite_boxel.pf", boxel.pf, boxel.pf.E)])
    return groups


def check_pf_onset_convexity(config: SimConfig) -> None:
    """Apply the onset-convexity floor and the PF-CZM rules to every phase-field block.

    A block whose ``a1`` is below the floor of its crack function (``m + a2`` for ``xi = 1``,
    ``m + a2 + 1/2`` for ``xi = 2``; none for ``xi = 0``) raises unless
    ``allow_pfczm_nonconvex_onset``, which turns the error into a warning. ``canonical`` blocks
    are checked on their explicit or default coefficients. A ``wu_pfczm`` block above
    ``ell = l_ch/4`` or with a voxel spacing above ``ell/5`` warns, and so does an ``xi = 0``
    law whose homogeneous path jumps. At most one :class:`PFCZMLengthScaleWarning` per material.
    """
    from ticonstit.PFF.normalize_pf_params import (
        PFCZMLengthScaleWarning,
        pf_onset_convexity,
        pfczm_resolution_message,
    )

    spacing = config.grid.spacing
    h = max(spacing) if isinstance(spacing, tuple) else float(spacing)
    allow = config.allow_pfczm_nonconvex_onset
    errors = []
    for group in _pf_block_groups(config):
        messages = []
        for subject, params, elastic_E in group:
            raw = params.model_dump(exclude_none=True)
            check = pf_onset_convexity(raw, elastic_E=elastic_E)
            if check is not None and not check.floor_satisfied:
                text = check.floor_message(subject)
                if allow:
                    messages.append(f"{text} Allowed by {PFCZM_OVERRIDE_FIELD}: true.")
                else:
                    errors.append(text)
            elif check is not None:
                advisory = check.advisory_message(subject)
                if advisory:
                    messages.append(advisory)
            if params.model == "wu_pfczm":
                resolution = pfczm_resolution_message(
                    subject,
                    b_key="ell",
                    b=float(params.ell),
                    h=h,
                    h_text="the largest voxel spacing",
                )
                if resolution:
                    messages.append(resolution)
        if messages:
            warnings.warn(" ".join(messages), PFCZMLengthScaleWarning, stacklevel=2)
    if errors:
        raise ValueError(
            " ".join(errors)
            + f" Set {PFCZM_OVERRIDE_FIELD}: true at the top level of the config to run it "
            "anyway, with a warning."
        )


class ParallelConfig(BaseModel):
    """Domain decomposition of a distributed run; the rank count comes from the launcher.

    ``decomposition: x_slab`` cuts the grid along x into one slab per rank. It is experimental
    (``allow_experimental: true``) and runs through ``python -m tifft.parallel``. The other keys
    are valid only with it. Devices and rendezvous are launcher properties, not config.
    """

    model_config = ConfigDict(extra="forbid")

    decomposition: Literal["none", "x_slab"] = Field(
        default="none",
        description=(
            "Domain decomposition: 'none' (one process) or 'x_slab' (the grid cut along x, one "
            "slab per rank). x_slab runs, in f64, small strain under prescribed macroscopic "
            "strain with isotropic elastic materials (without damage or with staggered AT1, AT2 "
            "or Wu fracture and every phi_solver.type), yarns with crack planes (yarn_cohesive, "
            "fiber_rupture) and a bounded phi_solver, or PowerLawSimp plasticity (J2 or Hill48), "
            "and finite strain under a prescribed deformation gradient with 'Elastic' and "
            "'J2FiniteStrain' materials."
        ),
        json_schema_extra=experimental_field(),
    )
    transport: Literal["auto", "host", "nccl", "nccl_native"] = Field(
        default="auto",
        description=(
            "Transport for x_slab, read by python -m tifft.parallel: 'auto' (the launcher's "
            "loopback connection under tidist.loopback, host otherwise), 'host' (mpi4py or gloo, "
            "blocks staged through host memory), 'nccl' (blocks stay on the GPUs, Torch over "
            "NCCL) or 'nccl_native' (the same without Torch, started by mpiexec). Both NCCL "
            "transports need TI_BACKEND=cuda and one GPU per rank."
        ),
    )
    check_exchanges: bool = Field(
        default=False,
        description=(
            "Debug mode for x_slab: every message carries a sequence word, and the storages of "
            "the transform are filled with NaN when their contents become undefined."
        ),
    )

    @model_validator(mode="after")
    def _check_knobs(self) -> ParallelConfig:
        """Refuse knobs without a decomposition."""
        if self.decomposition == "none":
            knobs = [
                name
                for name, default in (("transport", "auto"), ("check_exchanges", False))
                if getattr(self, name) != default
            ]
            if knobs:
                raise ValueError(
                    f"parallel.{', parallel.'.join(knobs)} apply only with "
                    "parallel.decomposition='x_slab'."
                )
        return self


class RestartConfig(BaseModel):
    """Checkpoints of a run and the restart from one, serial or on x slabs.

    A restarted run gives the bits of the uninterrupted one on the same number of ranks. Another
    number of ranks, or other grid, materials, microstructure, physics, loading, solver or
    precision settings, are refused; ``solver.time.n_steps`` and ``total``, output, diagnostics and
    transport may change. Experimental (``allow_experimental: true``).
    """

    model_config = ConfigDict(extra="forbid")

    checkpoint_frequency: int = Field(
        default=0,
        ge=0,
        description="Write a checkpoint every N completed load steps (0 = none).",
        json_schema_extra=experimental_field(),
    )
    checkpoint_directory: Path | None = Field(
        default=None,
        description=(
            "Folder of the checkpoint files, reachable by every rank and outside "
            "output.directory. None: a folder beside it, named after it with '_checkpoints'."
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
        description="Completed load steps of the checkpoint to continue from (None = the latest).",
    )
    keep_last: int = Field(
        default=3,
        ge=1,
        description="Number of recent checkpoints to keep; older ones are deleted.",
    )

    @model_validator(mode="after")
    def _step_needs_a_folder(self) -> RestartConfig:
        if self.restart_step is not None and self.restart_from is None:
            raise ValueError("restart.restart_step needs restart.restart_from.")
        return self


class SimConfig(BaseModel):
    """Root configuration model for the tifft unified simulation manager.

    Unknown keys are rejected (``extra="forbid"``); ``grid.dims`` is injected into
    ``microstructure.params.dims`` when omitted.
    """

    model_config = ConfigDict(extra="forbid")

    version: str = "1.0"
    name: str

    grid: GridConfig

    physics: PhysicsConfig = Field(default_factory=PhysicsConfig)

    materials: list[MaterialConfig] = Field(min_length=1)

    microstructure: MicrostructureConfig  # type: ignore[valid-type]

    loading: LoadingConfig

    solver: SolverConfig

    output: OutputConfig = Field(default_factory=OutputConfig)
    optimization: OptimizationConfig = Field(default_factory=OptimizationConfig)
    debug: DebugConfig = Field(default_factory=DebugConfig)

    composite_boxel: CompositeBoxelConfig | None = None

    parallel: ParallelConfig = Field(default_factory=ParallelConfig)
    restart: RestartConfig = Field(default_factory=RestartConfig)

    allow_experimental: bool = Field(
        default=False,
        description=(
            "Run-level opt-in for options the schema marks experimental; required when any "
            "of them is set to a non-default value."
        ),
    )
    allow_pfczm_nonconvex_onset: bool = Field(
        default=False,
        description=(
            "Run phase-field blocks whose local energy is non-convex at damage onset: a1 below "
            "the floor of the crack function (m + a2 for xi = 1, m + a2 + 1/2 for xi = 2; none "
            "for xi = 0). Covers every law of the unified family, canonical cards and "
            "composite_boxel.pf included, not only wu_pfczm (whose floor is a largest ell). "
            "Their damage jumps from 0 at onset; the run warns instead of failing validation "
            "and records the override in manifest.json."
        ),
    )

    @model_serializer(mode="wrap")
    def _omit_small_strain_local_solver(self, handler: SerializerFunctionWrapHandler):
        """Keep small-strain composite dumps re-parseable: local_solver is rejected when set there.

        see lesson L509
        """
        data = handler(self)
        block = data.get("composite_boxel") if isinstance(data, dict) else None
        if isinstance(block, dict) and self.physics.mechanics.formulation != "finite_strain":
            block.pop("local_solver", None)
        return data

    @model_validator(mode="before")
    @classmethod
    def _reject_legacy_damage_solver(cls, data: Any) -> Any:
        """The top-level ``damage_solver`` block was never read by the manager; name the real key."""
        if isinstance(data, dict) and "damage_solver" in data:
            raise ValueError(
                "the top-level 'damage_solver' block is no longer accepted (the manager never "
                "read it); move its contents to solver.damage."
            )
        return data

    @model_validator(mode="after")
    def _output_fields_fit_the_formulation(self) -> SimConfig:
        """A small-strain solve has no ``P`` and ``F``. A finite-strain solve never updates
        ``stress``, and its ``strain`` field holds ``F``.
        """
        if self.physics.mechanics.formulation == "finite_strain":
            if "fields" not in self.output.model_fields_set:
                self.output.fields = list(_FINITE_STRAIN_OUTPUT_FIELDS)
            wrong = [name for name in self.output.fields if name in _SMALL_STRAIN_OUTPUT_FIELDS]
            if wrong:
                raise ValueError(
                    f"output.fields {wrong} belong to formulation='small_strain'; a finite-strain "
                    "case writes P (first Piola-Kirchhoff stress) and F (deformation gradient). "
                    "Change output.fields together with physics.mechanics.formulation."
                )
        else:
            missing = [name for name in self.output.fields if name in _FINITE_STRAIN_OUTPUT_FIELDS]
            if missing:
                raise ValueError(
                    f"output.fields {missing} need physics.mechanics.formulation="
                    "'finite_strain'; a small-strain case writes stress and strain."
                )
        return self

    @model_validator(mode="after")
    def _require_damage_solver_settings(self) -> SimConfig:
        """Enabled phase-field damage needs ``solver.damage``; without it no phase field is solved."""
        damage = self.physics.damage
        if damage.frozen:
            if self.solver.damage is not None:
                raise ValueError(
                    "physics.damage.frozen=true never solves the phase field, so solver.damage "
                    "would be ignored; remove it."
                )
            return self
        if damage.enabled and damage.model == "phase_field" and self.solver.damage is None:
            raise ValueError(
                "physics.damage.enabled=true with model='phase_field' requires a "
                "solver.damage block (at least phi_solver: {type: ...}); without it the "
                "phase field would never be solved."
            )
        return self

    @model_validator(mode="after")
    def _validate_unconstrained_phase_solver(self) -> SimConfig:
        """Refuse ``phi_solver.type='cg'`` unless every phase-field family is quadratic AT2.

        The ``cg`` route solves the linearised phase equation ``K_mass d - k0 lap d = b`` once per
        stagger with no bounds. That linear solve is the exact minimiser only when the local energy
        ``Gc/(c_alpha ell) alpha(d) + H omega(d)`` is quadratic and convex in ``d``: ``xi = 0``
        (``alpha = d^2``) and ``omega = (1-d)^2`` (``m, a1, a2, a3 = 2, 2, -1/2, 0``). For AT1 and
        Wu (``alpha'(0) > 0``) the elastic stage needs the lower bound: where ``2H`` is below
        ``Gc/(c_alpha ell)`` the unbounded solution is negative and grows like ``1/H`` as the tangent
        mass reaches its floor. A rational ``omega`` has negative curvature, so the floored tangent
        is no longer the Hessian and one unbounded step overshoots past 1.
        """
        block = self.solver.damage
        damage = self.physics.damage
        if block is None or block.phi_solver.type != "cg":
            return self
        if not (damage.enabled and damage.model == "phase_field"):
            return self
        offenders = [
            label
            for label, params in _phase_field_parameter_sets(self)
            if not _is_quadratic_at2(params)
        ]
        if offenders:
            raise ValueError(
                "solver.damage.phi_solver.type='cg' is the unbounded linear phase solve and is "
                "valid only for the quadratic AT2 family (model='at2_miehe': xi=0, "
                "omega=(1-d)^2); it diverges for "
                + ", ".join(offenders)
                + ". Use a bound-constrained solver ('pdas_cg', the default, or 'fista'), "
                "which keeps the damage in [phi_prev, 1] for every family."
            )
        return self

    @model_validator(mode="after")
    def _validate_ell_axes_ratio(self) -> SimConfig:
        """``ell_axes`` sets one grid-wide ratio ``ell_axes / ell``; every PFF material must agree."""
        params = [
            (int(m.id), m.PF_model.params)
            for m in self.materials
            if m.PF_model is not None and isinstance(m.PF_model.params, PFParams)
        ]
        with_axes = [(mid, p) for mid, p in params if p.ell_axes is not None]
        if not with_axes:
            return self
        if len(with_axes) != len(params):
            missing = sorted(mid for mid, p in params if p.ell_axes is None)
            raise ValueError(
                "ell_axes is a grid-wide ratio: every phase-field material must set it; "
                f"materials {missing} do not."
            )
        ratios = {mid: tuple(a / p.ell for a in p.ell_axes) for mid, p in with_axes}
        first = next(iter(ratios.values()))
        if any(
            max(abs(x - y) for x, y in zip(r, first, strict=True)) > 1e-12 for r in ratios.values()
        ):
            raise ValueError(
                "ell_axes / ell must be the same for every phase-field material (one grid-wide "
                f"ratio); got {ratios}."
            )
        return self

    @model_validator(mode="after")
    def _validate_variational_energy_deck(self) -> SimConfig:
        """The energy route reads the materials' AT1 parameters and owns the whole step."""
        if self.solver.route != "variational_energy":
            return self
        problems = []
        if self.physics.mechanics.formulation != "small_strain":
            problems.append("physics.mechanics.formulation is not 'small_strain'")
        dmg = self.physics.damage
        if not dmg.enabled or dmg.model != "phase_field":
            problems.append("phase-field damage is not enabled")
        if dmg.frozen:
            problems.append("physics.damage.frozen")
        if self.optimization.ti_type != "f64":
            problems.append("ti_type is not f64")
        if self.loading.control != "strain":
            problems.append("loading.control is not 'strain'")
        degradation = set()
        for m in self.materials:
            pf = m.PF_model
            if m.type != "Elastic":
                problems.append(f"material {m.id} is not 'Elastic'")
            if pf is None or not isinstance(pf.params, PFParams):
                problems.append(f"material {m.id} has no PF_model.params")
                continue
            p = pf.params
            if p.model != "canonical" or abs(float(p.xi) - 1.0) > 1e-12:
                problems.append(f"material {m.id} is not canonical AT1 (model, xi=1)")
            if p.ell_axes is not None or p.yarn_cohesive is not None:
                problems.append(f"material {m.id} sets ell_axes or yarn_cohesive")
            degradation.add((float(p.kappa), float(p.m)))
        if len(degradation) > 1:
            problems.append("the materials' kappa / m differ (the route uses one degradation law)")
        if self.composite_boxel is not None:
            problems.append("composite_boxel (the energy route owns the pair mechanics)")
        damage = self.solver.damage
        if damage is not None and (
            damage.coupled_correction is not None
            or damage.viscosity is not None
            or (damage.anderson is not None and damage.anderson.enabled)
        ):
            problems.append("solver.damage coupled_correction / viscosity / anderson")
        if self.solver.mechanical.nonlinear_mode == "anderson_fixed_point":
            problems.append("nonlinear_mode='anderson_fixed_point'")
        if problems:
            raise ValueError("solver.route='variational_energy': " + "; ".join(problems) + ".")
        return self

    @model_validator(mode="after")
    def _validate_composite_bulk_pf_deck(self) -> SimConfig:
        """The bulk route reads the materials' AT1 parameters and owns its phase solve."""
        block = self.composite_boxel
        if block is None or block.bulk_pf is None:
            return self
        problems = []
        drive = block.bulk_pf.drive
        for m in self.materials:
            pf = m.PF_model
            if m.type != "Elastic":
                problems.append(f"material {m.id} is not 'Elastic'")
            if pf is None or not isinstance(pf.params, PFParams):
                problems.append(f"material {m.id} has no PF_model.params")
                continue
            p = pf.params
            if p.model != "canonical" or abs(float(p.xi) - 1.0) > 1e-12:
                problems.append(f"material {m.id} is not canonical AT1 (model, xi=1)")
            if p.ell_axes is not None or p.yarn_cohesive is not None:
                problems.append(f"material {m.id} sets ell_axes or yarn_cohesive")
            wanted = "modal_amor"
            if pf.mechanical_degradation != wanted:
                problems.append(
                    f"material {m.id} mechanical_degradation={pf.mechanical_degradation!r}; "
                    f"drive {drive!r} is matched with {wanted!r}"
                )
        if self.optimization.ti_type != "f64":
            problems.append("ti_type is not f64")
        damage = self.solver.damage
        if damage is not None:
            if damage.phi_solver.type != "fista":
                problems.append("phi_solver.type is not 'fista'")
            if damage.kkt_tol is not None or damage.line_search != "none":
                problems.append("kkt_tol / line_search belong to the standard phase solve")
            if damage.viscosity is not None or damage.coupled_correction is not None:
                problems.append("viscosity / coupled_correction are not wired on this route")
            if damage.anderson is not None and damage.anderson.enabled:
                problems.append("anderson is not wired on this route")
        if self.physics.damage.frozen:
            problems.append("physics.damage.frozen")
        if self.solver.mechanical.nonlinear_mode == "anderson_fixed_point":
            problems.append("nonlinear_mode='anderson_fixed_point'")
        if problems:
            raise ValueError("composite_boxel.bulk_pf: " + "; ".join(problems) + ".")
        return self

    @model_validator(mode="after")
    def _validate_mechanical_fixed_point_deck(self) -> SimConfig:
        """The Anderson fixed point is a small-strain route the reduced corrections do not drive.

        Bulk plasticity is refused when the map is built: its return map commits history on a
        converged step, which the fixed point never performs.
        """
        mech = self.solver.mechanical
        if mech is None or mech.nonlinear_mode != "anderson_fixed_point":
            return self
        if self.physics.mechanics.formulation != "small_strain":
            raise ValueError(
                "solver.mechanical.nonlinear_mode='anderson_fixed_point' supports "
                "physics.mechanics.formulation='small_strain' only."
            )
        damage = self.solver.damage
        if damage is not None and damage.coupled_correction is not None:
            raise ValueError(
                "solver.damage.coupled_correction linearizes the Krylov mechanics; it cannot "
                "run with nonlinear_mode='anderson_fixed_point'."
            )
        return self

    @model_validator(mode="after")
    def _validate_coupled_correction_deck(self) -> SimConfig:
        """Corrections need small-strain f64 elastic mechanics and the populations they move."""
        damage = self.solver.damage
        cc = damage.coupled_correction if damage is not None else None
        if cc is None:
            return self
        problems = []
        if self.physics.mechanics.formulation != "small_strain":
            problems.append("formulation is not small_strain")
        if self.optimization.ti_type != "f64":
            problems.append("ti_type is not f64")
        if any(m.type != "Elastic" for m in self.materials):
            problems.append("a material is not 'Elastic' (mechanics must be linear)")
        yarn_ids = {
            int(m.id)
            for m in self.materials
            if m.PF_model is not None
            and isinstance(m.PF_model.params, PFParams)
            and m.PF_model.params.yarn_cohesive is not None
        }
        fiber = any(
            m.PF_model is not None
            and isinstance(m.PF_model.params, PFParams)
            and m.PF_model.params.yarn_cohesive is not None
            and m.PF_model.params.yarn_cohesive.fiber_rupture is not None
            for m in self.materials
        )
        rc = cc.reduced_cohesive
        if rc is not None:
            missing = sorted(set(rc.yarn_material_ids) - yarn_ids)
            if missing:
                problems.append(f"yarn_material_ids {missing} carry no yarn_cohesive block")
            if rc.include_composites and not (
                self.composite_boxel is not None
                and self.composite_boxel.pf is not None
                and self.composite_boxel.pf.model == "smeared_cohesive"
            ):
                problems.append(
                    "include_composites needs composite_boxel.pf.model='smeared_cohesive'"
                )
        if cc.reduced_fiber is not None and not fiber:
            problems.append("reduced_fiber needs a material with yarn_cohesive.fiber_rupture")
        if problems:
            raise ValueError("solver.damage.coupled_correction: " + "; ".join(problems) + ".")
        return self

    @model_validator(mode="after")
    def _validate_a1_latch_carrier(self) -> SimConfig:
        """'monotone' changes only the smeared-cohesive coefficient; refuse it without a carrier."""
        if self.physics.damage.a1_latch == "live":
            return self
        combo = (
            self.composite_boxel is not None
            and self.composite_boxel.pf is not None
            and self.composite_boxel.pf.model == "smeared_cohesive"
        )
        yarn = any(
            m.PF_model is not None
            and isinstance(m.PF_model.params, PFParams)
            and m.PF_model.params.yarn_cohesive is not None
            for m in self.materials
        )
        if not (combo or yarn):
            raise ValueError(
                "physics.damage.a1_latch='monotone' needs a smeared-cohesive carrier "
                "(composite_boxel.pf.model='smeared_cohesive' or a material yarn_cohesive "
                "block); without one it changes nothing."
            )
        return self

    @model_validator(mode="after")
    def _deprecate_physics_pf_type(self) -> SimConfig:
        """``physics.damage.pf_type`` is accepted with a deprecation warning and never read."""
        # By value: a canonical case spells out ``pf_type: null``, which nobody chose. Read from
        # ``__dict__``, because the attribute itself warns.
        if self.physics.damage.__dict__.get("pf_type") is not None:
            warnings.warn(
                "physics.damage.pf_type is deprecated and ignored; the phase-field model is set "
                "per material by materials[].PF_model.pf_type. The key will be removed in the "
                "next minor release of tifft.",
                DeprecationWarning,
                stacklevel=2,
            )
        return self

    @model_validator(mode="after")
    def _validate_displacement_jfft(self) -> SimConfig:
        """Fail closed unless the deck is in the supported J-FFT subset."""
        mechanical = self.solver.mechanical
        validate_displacement_jfft_compatibility(
            formulation=mechanical.formulation,
            physics_formulation=self.physics.mechanics.formulation,
            loading_control=self.loading.control,
            grid_periodic=self.grid.periodic,
            grid_dims=self.grid.dims,
            fft_backend=self.solver.fft.backend,
            nonlinear_mode=mechanical.nonlinear_mode,
            preconditioner=mechanical.preconditioner,
            composite_jacobian_policy=mechanical.composite_jacobian_policy,
            composite_pf_model=(
                self.composite_boxel.pf.model
                if self.composite_boxel is not None and self.composite_boxel.pf is not None
                else None
            ),
            unsupported_material_ids=tuple(
                material.id for material in self.materials if material.type != "Elastic"
            ),
            oriented_material_ids=tuple(
                material.id for material in self.materials if material.orientation is not None
            ),
            spectral_material_ids=tuple(
                material.id
                for material in self.materials
                if material.PF_model is not None
                and material.PF_model.mechanical_degradation in ("spectral", "modal_amor")
            ),
            yarn_cohesive_material_ids=tuple(
                material.id
                for material in self.materials
                if material.PF_model is not None
                and isinstance(material.PF_model.params, PFParams)
                and material.PF_model.params.yarn_cohesive is not None
            ),
        )
        return self

    @model_validator(mode="after")
    def _validate_anderson_acceleration(self) -> SimConfig:
        """Enabled Anderson is limited to the small-strain elastic strain-Galerkin route."""
        block = self.solver.damage
        enabled = block is not None and anderson_acceleration_enabled(block.anderson)
        if not enabled:
            return self
        if self.physics.mechanics.formulation != "small_strain":
            raise ValueError(
                "anderson.enabled=True requires physics.mechanics.formulation="
                "'small_strain'; got "
                f"{self.physics.mechanics.formulation!r}."
            )
        if self.solver.mechanical.formulation == "displacement_jfft":
            raise ValueError(
                "anderson.enabled=True requires the production strain-Galerkin "
                "mechanical FFT path (solver.mechanical.formulation="
                "'strain_galerkin'); displacement_jfft is unsupported."
            )
        unsupported = tuple(
            material.id for material in self.materials if material.type != "Elastic"
        )
        if unsupported:
            raise ValueError(
                "anderson.enabled=True requires type='Elastic' materials; "
                "unsupported material ids="
                f"{list(unsupported)!r}."
            )
        return self

    @model_validator(mode="after")
    def _validate_composite_boxel_finite(self) -> SimConfig:
        """Composite-boxel deck gates.

        ``composite_boxel`` needs a ``composite_boxel_bundle`` microstructure; ``local_solver`` (explicitly
        set) needs finite strain; ``pf`` needs small strain and active phase-field damage; finite composite
        decks are f64-only.
        """
        is_combo = self.microstructure.type == "composite_boxel_bundle"
        is_finite = self.physics.mechanics.formulation == "finite_strain"
        if self.composite_boxel is not None and not is_combo:
            raise ValueError(
                "SimConfig: 'composite_boxel' options require "
                "microstructure.type='composite_boxel_bundle'; got "
                f"type={self.microstructure.type!r}. Remove the block or "
                "switch the deck to a composite-boxel microstructure."
            )
        if self.composite_boxel is not None:
            block = self.composite_boxel
            has_pf = block.pf is not None
            has_interface = block.interface is not None
            has_bulk = block.bulk_pf is not None
            if has_bulk:
                if (
                    not has_interface
                    or block.interface_setting("bulk_coupling") != "constituent_degradation"
                ):
                    raise ValueError(
                        "SimConfig: composite_boxel.bulk_pf needs composite_boxel.interface "
                        "with bulk_coupling='constituent_degradation' (the bulk damage "
                        "reaches pair boxels through the constituents of the local solve)."
                    )
                if has_pf:
                    raise ValueError(
                        "SimConfig: composite_boxel.bulk_pf cannot be combined with "
                        "composite_boxel.pf: the homogenized carrier only serves multiphase "
                        "boxels, which the bulk route does not support."
                    )
            if has_pf and has_interface:
                raise ValueError(
                    "SimConfig: composite_boxel.interface (local CZM) and "
                    "composite_boxel.pf (bulk/interface PFF) cannot be combined; "
                    "interface-only runs omit pf, and coupled "
                    "bulk PF is not supported."
                )
            if is_finite:
                if has_pf:
                    raise ValueError(
                        "SimConfig: 'composite_boxel.pf' (homogenized-boxel "
                        "phase-field fracture) is small-strain only; got "
                        "physics.mechanics.formulation="
                        f"{self.physics.mechanics.formulation!r}. A finite "
                        "composite boxel serves a cached PK1/K4 laminate "
                        "solve, which this model does not degrade."
                    )
                if has_interface:
                    raise ValueError(
                        "SimConfig: 'composite_boxel.interface' (local Chen-2021 "
                        "CZM) is small-strain only; got "
                        "physics.mechanics.formulation="
                        f"{self.physics.mechanics.formulation!r}."
                    )
            else:
                if "local_solver" in block.model_fields_set:
                    raise ValueError(
                        "SimConfig: 'composite_boxel.local_solver' configures "
                        "the finite laminate local Newton and requires "
                        "physics.mechanics.formulation='finite_strain'; got "
                        f"{self.physics.mechanics.formulation!r}. The "
                        "small-strain composite path is a closed-form "
                        "condensation with no local solve."
                    )
                if not has_pf and not has_interface:
                    raise ValueError(
                        "SimConfig: on a small-strain composite deck the "
                        "meaningful 'composite_boxel' sub-blocks are 'pf' "
                        "(homogenized-boxel phase-field fracture) and "
                        "'interface' (local Chen-2021 CZM); both are absent "
                        "— the block would be inert. Add composite_boxel.pf "
                        "or composite_boxel.interface, remove the block, or "
                        "switch the deck to formulation='finite_strain'."
                    )
                damage = self.physics.damage
                damage_on = (
                    damage.model == "phase_field"
                    and damage.coupling == "staggered"
                    and bool(damage.enabled)
                )
                if has_pf and not damage_on:
                    raise ValueError(
                        "SimConfig: 'composite_boxel.pf' requires an enabled "
                        "staggered phase-field damage model; got "
                        f"physics.damage.model={damage.model!r}, "
                        f"coupling={damage.coupling!r}, "
                        f"enabled={damage.enabled!r}. Without it no damage dof "
                        "is ever solved and the interface Gc/ell would be "
                        "silently inert."
                    )
                if has_bulk and not damage_on:
                    raise ValueError(
                        "SimConfig: composite_boxel.bulk_pf requires an enabled staggered "
                        "phase-field damage model."
                    )
                if has_interface and damage_on and not has_bulk:
                    raise ValueError(
                        "SimConfig: 'composite_boxel.interface' is the "
                        "interface-only local CZM and must not enable bulk "
                        "phase-field damage; got physics.damage.enabled="
                        f"{damage.enabled!r}. Coupled bulk PF is not supported."
                    )
        if is_combo and is_finite and self.optimization.ti_type != "f64":
            raise ValueError(
                "SimConfig: the finite-strain composite-boxel path is f64-only "
                "(an f32 K4_cache loses the determinant margin the admissible-J "
                f"interval is measured in); got optimization.ti_type={self.optimization.ti_type!r}."
            )
        return self

    @model_validator(mode="before")
    @classmethod
    def _inject_microstructure_dims(cls, data: Any) -> Any:
        """Inject ``grid.dims`` into ``microstructure.params.dims`` when omitted (before union resolution)."""
        if not isinstance(data, dict):
            return data

        grid = data.get("grid")
        micro = data.get("microstructure")
        if not isinstance(grid, dict) or not isinstance(micro, dict):
            return data

        grid_dims = grid.get("dims")
        params = micro.get("params")
        micro_type = micro.get("type")

        if (
            grid_dims is not None
            and isinstance(params, dict)
            and micro_type == "random_spheres"
            and "dims" not in params
        ):
            micro = {**micro, "params": {**params, "dims": grid_dims}}
            data = {**data, "microstructure": micro}

        return data

    @model_validator(mode="after")
    def _split_laws_need_small_strain(self) -> SimConfig:
        """Refuse a tension/compression split of the stiffness under finite strain."""
        if self.physics.mechanics.formulation == "small_strain":
            return self
        for index, material in enumerate(self.materials):
            split = material.PF_model.mechanical_degradation if material.PF_model else "isotropic"
            if split != "isotropic":
                raise _error_at(
                    f"Material id={material.id}: mechanical_degradation={split!r} requires "
                    "physics.mechanics.formulation='small_strain'.",
                    split,
                    "materials",
                    index,
                    "PF_model",
                    "mechanical_degradation",
                )
        return self

    @model_validator(mode="after")
    def _cufft_tensors_need_cuda(self) -> SimConfig:
        """Refuse ``backend: cufft`` on a tensor device the document sets to another one.

        ``auto`` and ``cuda`` depend on the machine, and the Taichi backend is chosen per run, so
        both are checked later. The ``cufft_fields`` backends do not use the tensor device.
        """
        device = self.optimization.torch_device
        if self.solver.fft.backend == "cufft" and device in ("cpu", "mps"):
            raise _error_at(
                "solver.fft.backend='cufft' runs on CUDA tensors, but "
                f"optimization.torch_device is {device!r}. Set torch_device to 'cuda' or 'auto', "
                "or use backend 'auto' or 'pytorch'.",
                "cufft",
                "solver",
                "fft",
                "backend",
            )
        return self

    @model_validator(mode="after")
    def _require_experimental_opt_in(self) -> SimConfig:
        """Refuse experimental options set without ``allow_experimental: true``, naming each path."""
        fft_type = _FP32FFTSolverConfig if self.optimization.ti_type == "f32" else FFTSolverConfig
        if type(self.solver.fft) is not fft_type:
            fft = fft_type.model_validate(self.solver.fft.model_dump(exclude_unset=True))
            self.solver = self.solver.model_copy(update={"fft": fft})
        require_experimental_opt_in(self, allowed=self.allow_experimental)
        return self

    @model_validator(mode="after")
    def _refuse_what_x_slab_cannot_run(self) -> SimConfig:
        """Refuse a decomposition of a configuration without a distributed implementation."""
        reasons = x_slab_refusals(self)
        if reasons:
            raise ValueError(refusal_message(reasons))
        return self

    @model_validator(mode="after")
    def _admit_restart(self) -> SimConfig:
        """Refuse checkpoints of a route whose state they do not hold, and a checkpoint folder in
        the output folder, which a serial run empties at its start."""
        output = self.output.directory.resolve()
        for key in ("checkpoint_directory", "restart_from"):
            folder = getattr(self.restart, key)
            if folder is not None and folder.resolve().is_relative_to(output):
                raise _error_at(
                    f"restart.{key}={str(folder)!r} is inside output.directory={str(output)!r}, "
                    "which a run empties when it starts. Set a folder outside.",
                    str(folder),
                    "restart",
                    key,
                )
        reasons = restart_refusals(self)
        if reasons:
            raise ValueError(
                "restart cannot be used with this configuration: " + "; ".join(reasons)
            )
        return self

    @model_validator(mode="after")
    def _check_pf_onset_convexity(self) -> SimConfig:
        """Onset-convexity floor (error unless overridden), advisory and resolution warnings."""
        check_pf_onset_convexity(self)
        return self
