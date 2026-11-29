"""Pydantic schema for declarative damage-seeding configuration.

:class:`DamageSeedingConfig` selects a ``pattern`` (crack surface, pore body or
Gaussian blobs), a ``law`` (named or canonical) and an ``equilibrium`` driver
(``explicit_fft`` or ``implicit``). Validation is config-internal only; the
``SeederFactory`` enforces that ``implicit`` has an injected solver.
"""

from __future__ import annotations

import warnings
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .contracts import PFCanonicalParams

Vec3 = tuple[float, float, float]
Vec2 = tuple[float, float]


class PennyParams(BaseModel):
    """Geometry for ``DamagePatterns3D.penny_shaped_crack``."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["penny"] = "penny"
    center: Vec3 = Field(..., description="Disc center (x, y, z).")
    normal: Vec3 = Field(..., description="Disc plane normal (need not be unit length).")
    radius: float = Field(..., gt=0.0, description="Disc radius.")
    ell0: float = Field(..., gt=0.0, description="Regularization length used by the profile.")
    profile: Literal["gaussian", "exp", "tanh"] = "gaussian"
    fd_grad: bool = Field(
        default=False, description="Enable finite-difference gradient evaluation."
    )


class CylinderConicParams(BaseModel):
    """Geometry for ``DamagePatterns3D.cylindrical_crack_with_conic_faces``."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["cylinder_conic"] = "cylinder_conic"
    center: Vec3 = Field(..., description="Cylinder axis midpoint (x, y, z).")
    axis: Vec3 = Field(..., description="Cylinder axis direction (need not be unit length).")
    radius: float = Field(..., gt=0.0, description="Mid-cylinder radius.")
    length: float = Field(..., gt=0.0, description="Total axial length.")
    cone_length: float = Field(
        ..., ge=0.0, description="Taper length at each end; must be <= length / 2."
    )
    ell0: float = Field(..., gt=0.0, description="Regularization length used by the profile.")
    profile: Literal["gaussian", "exp", "tanh"] = "gaussian"
    fd_grad: bool = Field(
        default=False, description="Enable finite-difference gradient evaluation."
    )

    @model_validator(mode="after")
    def _check_cone_length(self) -> CylinderConicParams:
        if self.cone_length > self.length / 2.0:
            raise ValueError(
                f"cone_length ({self.cone_length}) must be <= length/2 ({self.length / 2.0})."
            )
        return self


class CurvedBandParams(BaseModel):
    """Geometry for ``DamagePatterns3D.curved_band_ring``."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["curved_band"] = "curved_band"
    center: Vec3 = Field(..., description="Ring center (x, y, z).")
    normal: Vec3 = Field(..., description="Ring plane normal (need not be unit length).")
    radius: float = Field(..., gt=0.0, description="Ring (major) radius.")
    tx: float = Field(..., gt=0.0, description="Radial (in-plane) thickness.")
    ty: float = Field(..., gt=0.0, description="Tangential (arc-length) thickness.")
    tz: float = Field(..., gt=0.0, description="Out-of-plane thickness.")
    ell0: float = Field(..., gt=0.0, description="Regularization length used by the profile.")
    theta0: float = Field(default=0.0, description="Arc-band center angle (radians).")
    profile: Literal["gaussian", "exp", "tanh"] = "gaussian"
    use_anisotropic_metric: bool = Field(
        default=True,
        description="If False, tz/ty are ignored and the band is a full isotropic ring.",
    )
    fd_grad: bool = Field(
        default=False, description="Enable finite-difference gradient evaluation."
    )


def _validate_semi_axes(semi_axes: Vec3) -> None:
    """Reject non-positive semi-axes."""
    for axis_label, value in zip("abc", semi_axes, strict=True):
        if value <= 0.0:
            raise ValueError(f"semi_axes[{axis_label}] must be > 0; got {value} in {semi_axes}.")


class SphereParams(BaseModel):
    """Geometry for ``DamagePatterns3D.sphere_shaped_pore``."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["sphere"] = "sphere"
    center: Vec3 = Field(..., description="Pore centre (x, y, z).")
    radius: float = Field(..., gt=0.0, description="Pore radius.")
    ell0: float = Field(..., gt=0.0, description="Regularization length used by the profile.")
    profile: Literal["gaussian", "exp", "tanh"] = "gaussian"
    surface_eps: float | None = Field(
        default=None,
        ge=0.0,
        description=(
            "Softening width of the positive-part clamp at the pore surface; "
            "defaults to 0.2 * ell0 (the penny pattern's convention). 0 gives "
            "the hard max(sdf, 0)."
        ),
    )
    fd_grad: bool = Field(
        default=False, description="Use the finite-difference gradient instead of the analytic one."
    )


class EllipsoidParams(BaseModel):
    """Geometry for ``DamagePatterns3D.ellipsoid_pore`` (axis-aligned)."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["ellipsoid"] = "ellipsoid"
    center: Vec3 = Field(..., description="Pore centre (x, y, z).")
    semi_axes: Vec3 = Field(..., description="Axis-aligned semi-axes (a, b, c); all > 0.")
    ell0: float = Field(..., gt=0.0, description="Regularization length used by the profile.")
    profile: Literal["gaussian", "exp", "tanh"] = "gaussian"
    surface_eps: float | None = Field(
        default=None,
        ge=0.0,
        description="Surface softening width; defaults to 0.2 * ell0. 0 gives max(sdf, 0).",
    )
    fd_grad: bool = Field(
        default=False, description="Use the finite-difference gradient instead of the analytic one."
    )

    @model_validator(mode="after")
    def _check_semi_axes(self) -> EllipsoidParams:
        _validate_semi_axes(self.semi_axes)
        return self


class SuperellipsoidParams(BaseModel):
    """Geometry for ``DamagePatterns3D.superellipsoid_pore`` (axis-aligned)."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["superellipsoid"] = "superellipsoid"
    center: Vec3 = Field(..., description="Pore centre (x, y, z).")
    semi_axes: Vec3 = Field(..., description="Axis-aligned semi-axes (a, b, c); all > 0.")
    exponent: float = Field(
        default=2.0,
        ge=2.0,
        le=20.0,
        description=(
            "Superellipsoid power n. n < 2 gives cusped, non-pore-like shapes "
            "with a singular implicit gradient on the axes; n > 20 is "
            "numerically pointless."
        ),
    )
    ell0: float = Field(..., gt=0.0, description="Regularization length used by the profile.")
    profile: Literal["gaussian", "exp", "tanh"] = "gaussian"
    surface_eps: float | None = Field(
        default=None,
        ge=0.0,
        description="Surface softening width; defaults to 0.2 * ell0. 0 gives max(sdf, 0).",
    )
    fd_grad: bool = Field(
        default=False, description="Use the finite-difference gradient instead of the analytic one."
    )

    @model_validator(mode="after")
    def _check_semi_axes(self) -> SuperellipsoidParams:
        _validate_semi_axes(self.semi_axes)
        return self


class GaussianBlobsParams(BaseModel):
    """Parameters for ``gaussian.draw_gaussians_with_poisson`` / ``seed_damage_with_gaussians``.

    ``cutoff_range``/``decay_range`` apply to all three axes; set
    ``cutoff_range_xyz``/``decay_range_xyz`` for per-axis ranges.
    """

    model_config = ConfigDict(extra="forbid")

    type: Literal["gaussian_blobs"] = "gaussian_blobs"
    count: int = Field(..., gt=0, description="Target number of Gaussian defect sources.")
    min_corner: Vec3 = Field(..., description="Sampling bounding-box lower corner.")
    max_corner: Vec3 = Field(..., description="Sampling bounding-box upper corner.")
    min_distance: float = Field(
        ..., gt=0.0, description="Minimal Poisson-disk center-to-center spacing."
    )
    cutoff_range: tuple[float, float] = Field(
        ...,
        description=(
            "(min, max) uniform range for the flat-top cutoff distance, "
            "applied identically to all three axes (axis-isotropic default). "
            "Overridden per-axis by cutoff_range_xyz when set."
        ),
    )
    decay_range: tuple[float, float] = Field(
        ...,
        description=(
            "(min, max) uniform range for the Gaussian decay length, applied "
            "identically to all three axes (axis-isotropic default). "
            "Overridden per-axis by decay_range_xyz when set."
        ),
    )
    steepness_range: tuple[float, float] = Field(
        default=(10.0, 20.0),
        description="(min, max) uniform range for the per-source sigmoid steepness.",
    )
    grid_cell_size: float = Field(
        ..., gt=0.0, description="Spatial-binning cell size for the accumulation grid."
    )
    default_steepness: float = Field(
        default=15.0, gt=0.0, description="Fallback steepness for sources with steepness <= 0."
    )
    gaussian_threshold: float = Field(
        default=1e-4, gt=0.0, lt=1.0, description="Flat-top window threshold for the AABB cutoff."
    )
    seed: int = Field(..., description="Required RNG seed for reproducibility.")
    cutoff_range_xyz: tuple[Vec2, Vec2, Vec2] | None = Field(
        default=None,
        description=(
            "Optional per-axis override of cutoff_range: independent "
            "(min, max) pairs for (cx, cy, cz), matching "
            "draw_gaussians_with_poisson's anisotropic ranges dict. "
            "Defaults to None (axis-isotropic: cutoff_range applied to all "
            "three axes)."
        ),
    )
    decay_range_xyz: tuple[Vec2, Vec2, Vec2] | None = Field(
        default=None,
        description=(
            "Optional per-axis override of decay_range: independent "
            "(min, max) pairs for (dx, dy, dz), matching "
            "draw_gaussians_with_poisson's anisotropic ranges dict. "
            "Defaults to None (axis-isotropic: decay_range applied to all "
            "three axes)."
        ),
    )

    @model_validator(mode="after")
    def _check_ranges(self) -> GaussianBlobsParams:
        # Non-positive ranges make draw_gaussians_with_poisson silently emit degenerate sources.
        for name in ("cutoff_range", "decay_range", "steepness_range"):
            lo, hi = getattr(self, name)
            if lo > hi:
                raise ValueError(f"{name} must satisfy min <= max; got ({lo}, {hi}).")
            if lo <= 0.0:
                raise ValueError(f"{name} must be strictly positive; got ({lo}, {hi}).")
        for name in ("cutoff_range_xyz", "decay_range_xyz"):
            per_axis = getattr(self, name)
            if per_axis is None:
                continue
            for axis_label, (lo, hi) in zip("xyz", per_axis, strict=True):
                if lo > hi:
                    raise ValueError(
                        f"{name}[{axis_label}] must satisfy min <= max; got ({lo}, {hi})."
                    )
                if lo <= 0.0:
                    raise ValueError(
                        f"{name}[{axis_label}] must be strictly positive; got ({lo}, {hi})."
                    )
        return self


_PatternConfig = Annotated[
    PennyParams
    | CylinderConicParams
    | CurvedBandParams
    | SphereParams
    | EllipsoidParams
    | SuperellipsoidParams
    | GaussianBlobsParams,
    Field(discriminator="type"),
]


class NamedLawConfig(BaseModel):
    """A named built-in phase-field law (``czm_linear`` | ``at1`` | ``at2``).

    All coefficients are schema-optional, but the ``SeederFactory`` requires
    ``Gf``, ``ell0``, ``ft`` and ``E0``: ``ft``/``E0`` set the ``Y0`` nucleation
    floor and, for ``czm_linear``, the CZM coefficient ``a1``.
    """

    model_config = ConfigDict(extra="forbid")

    name: Literal["czm_linear", "at1", "at2"]
    Gf: float | None = Field(default=None, gt=0.0, description="Fracture energy.")
    ell0: float | None = Field(default=None, gt=0.0, description="Regularization length.")
    ft: float | None = Field(
        default=None, gt=0.0, description="Tensile strength (Y0 floor; required for czm_linear)."
    )
    E0: float | None = Field(
        default=None, gt=0.0, description="Young's modulus (Y0 floor; required for czm_linear)."
    )
    c_alpha: float | None = Field(
        default=None,
        gt=0.0,
        description="Optional override of the named law's canonical c_alpha.",
    )


class CanonicalLawConfig(BaseModel):
    """Canonical ``UniPF_Frac`` coefficients, mirroring :class:`PFCanonicalParams`.

    ``ft``/``E0`` are not canonical coefficients but are required by the
    ``SeederFactory`` for the ``Y0`` nucleation floor.
    """

    model_config = ConfigDict(extra="forbid")

    Gc: float = Field(..., gt=0.0)
    ell: float = Field(..., gt=0.0)
    kappa: float = 1e-6
    xi: float = 1.0
    m: float = Field(default=2.0, gt=0.0)
    a1: float = 1.0
    a2: float = 0.0
    a3: float = 0.0
    eta_d: float = 0.0
    c_alpha: float = Field(default=0.0, ge=0.0)
    ft: float | None = Field(default=None, gt=0.0, description="Tensile strength (Y0 floor).")
    E0: float | None = Field(default=None, gt=0.0, description="Young's modulus (Y0 floor).")

    def to_canonical_params(self) -> PFCanonicalParams:
        """Build the dependency-free :class:`PFCanonicalParams` this config specifies."""
        return PFCanonicalParams(
            Gc=self.Gc,
            ell=self.ell,
            kappa=self.kappa,
            xi=self.xi,
            m=self.m,
            a1=self.a1,
            a2=self.a2,
            a3=self.a3,
            eta_d=self.eta_d,
            c_alpha=self.c_alpha,
        )


# No shared discriminator: smart-union works because each member's required fields reject the other.
_LawConfig = NamedLawConfig | CanonicalLawConfig


class ExplicitFFTOptions(BaseModel):
    """Commonly tuned :class:`~tiprpo.pre.damage_seeding.relaxation.RelaxOptions` fields."""

    model_config = ConfigDict(extra="forbid")

    max_iterations: int = Field(default=40, gt=0)
    tolerance: float = Field(default=1e-4, ge=0.0)
    step: float = Field(default=0.15, gt=0.0)
    d_active: float = Field(default=1e-3, ge=0.0)
    edge_taper_factor: float = Field(default=5.0, gt=0.0)
    constraint_mode: Literal["seed_limited", "windowed"] = "seed_limited"
    keep_core: bool = True
    core_threshold: float = Field(default=0.9, ge=0.0, le=1.0)


class ImplicitOptions(BaseModel):
    """Pass-through solve options for the solver the ``SeederFactory`` injects."""

    model_config = ConfigDict(extra="forbid")

    max_iter: int = Field(default=200, gt=0)
    tol: float = Field(default=1.0e-6, gt=0.0)


class EquilibriumConfig(BaseModel):
    """Selects the equilibrium driver; both option blocks are always present.

    Customizing the inactive block only warns: a dumped config always carries
    both blocks, so an error would reject every round-tripped config.
    """

    model_config = ConfigDict(extra="forbid")

    method: Literal["explicit_fft", "implicit"] = "explicit_fft"
    explicit_fft: ExplicitFFTOptions = Field(default_factory=ExplicitFFTOptions)
    implicit: ImplicitOptions = Field(default_factory=ImplicitOptions)

    @model_validator(mode="after")
    def _warn_method_options_mismatch(self) -> EquilibriumConfig:
        if self.method == "explicit_fft" and self.implicit != ImplicitOptions():
            warnings.warn(
                "equilibrium.implicit is customized but equilibrium.method="
                "'explicit_fft'; it has no effect unless method='implicit'.",
                UserWarning,
                stacklevel=2,
            )
        if self.method == "implicit" and self.explicit_fft != ExplicitFFTOptions():
            warnings.warn(
                "equilibrium.explicit_fft is customized but equilibrium.method="
                "'implicit'; it has no effect unless method='explicit_fft'.",
                UserWarning,
                stacklevel=2,
            )
        return self


class DamageSeedingConfig(BaseModel):
    """Declarative configuration for one damage-seeding run."""

    model_config = ConfigDict(extra="forbid")

    pattern: _PatternConfig
    law: _LawConfig
    equilibrium: EquilibriumConfig = Field(default_factory=EquilibriumConfig)


__all__ = [
    "CanonicalLawConfig",
    "CurvedBandParams",
    "CylinderConicParams",
    "DamageSeedingConfig",
    "EllipsoidParams",
    "EquilibriumConfig",
    "ExplicitFFTOptions",
    "GaussianBlobsParams",
    "ImplicitOptions",
    "NamedLawConfig",
    "PennyParams",
    "SphereParams",
    "SuperellipsoidParams",
]
