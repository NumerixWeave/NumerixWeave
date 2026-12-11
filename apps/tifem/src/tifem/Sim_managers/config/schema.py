"""Pydantic v2 configuration schema for ``UnifiedSimManager``; ``SimConfig`` is the root model."""

from __future__ import annotations

import math
import warnings
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializationInfo,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)

from nw_capabilities.experimental import (
    experimental_field,
    experimental_values,
    require_experimental_opt_in,
)
from tifem.Sim_managers.config.composite_boxel import CompositeBoxelConfig
from tifem.Sim_managers.config.load_regions import WHOLE_BODY_REGIONS, whole_body_load_message
from tifem.Sim_managers.config.predicates import ROOM_TEMPERATURE_K, uses_partial_explicit_spall


class MeshConfig(BaseModel):
    """Mesh file and element type."""

    model_config = ConfigDict(extra="forbid")

    file: Path
    element_type: Literal["hex8", "hex20", "tet4", "tet10", "mesh"] = Field(
        description=(
            "'mesh' selects element types from disconnected HEX8/TET4 or HEX20/TET10 blocks."
        ),
        json_schema_extra={"enum": ["hex8", "hex20", "tet4", "tet10", "hex8_full", "mesh"]},
    )
    dim: Literal[2, 3] = Field(default=3, description="Spatial dimension (2 or 3)")
    scale_factor: float = Field(
        default=1.0,
        gt=0,
        description="Mesh coordinate scale factor (e.g. 1e-3 for mm->m)",
    )
    integration: Literal["reduced", "full"] = Field(
        default="full",
        description=(
            "Gauss-quadrature order of the HEX8 element. 'full' (default) uses the "
            "2x2x2 Gauss rule: a rank-sufficient tangent on every route, but "
            "volumetric locking for near-incompressible response (nu -> 0.5, "
            "isochoric plastic flow). 'reduced' uses one Gauss point; on its own "
            "(hourglass_control='none') it is UNSTABILISED: its tangent carries 12 "
            "spurious zero-energy modes per element (issue #533). Setting "
            "hourglass_control without integration selects 'reduced'. The mesh-selected "
            "route requires 'full', using 27 points for HEX20 stiffness. Homogeneous "
            "HEX20 uses eight points for stiffness. Tetrahedra use their standard "
            "rules. On homogeneous HEX20 and tetrahedra, an omitted key resolves "
            "to 'reduced'."
        ),
    )
    hourglass_control: Literal["none", "deviatoric_fluctuation"] = Field(
        default="none",
        description=(
            "Stabilisation of the one-point HEX8. 'none' (default) adds none, so an "
            "explicit integration='reduced' is unstabilised. 'deviatoric_fluctuation' "
            "uses the mean-gradient one-point HEX8 plus the deviatoric strain-fluctuation "
            "stiffness (exactly six rigid zero-energy modes per element, no volumetric "
            "locking; objective rotated-amplitude form under total Lagrangian). Requires "
            "element_type='hex8' with integration='reduced' (the default when "
            "integration is omitted) and f64; the supported formulations, analyses and "
            "materials are listed in docs/apps/tifem/workflows/hourglass-control.md and "
            "enforced by SimConfig."
        ),
    )
    hourglass_tangent: Literal["assembled", "factored"] = Field(
        default="assembled",
        json_schema_extra=experimental_values("factored"),
        description=(
            "How the tangent of the hourglass stabilisation is applied. 'assembled' (default) "
            "folds K_h into the stored element tangent. 'factored' is experimental (needs "
            "allow_experimental: true): K_h stays out of "
            "the element tangent and is applied matrix-free as H (A (H^T u)); the scalar and "
            "block Jacobi diagonals and the hp_multigrid matrix receive their K_h part from "
            "the factors, and the operator equals the assembled one to round-off, not bit for "
            "bit. Requires hourglass_control, formulation='small_strain', a type='Elastic' "
            "material and an implicit analysis (enforced by SimConfig). Status: not qualified "
            "as a default. On a GB10 in f64, for one tangent assembly followed by K "
            "applications at 4,096 and 262,144 elements, its time over the assembled form "
            "was 0.25 and 0.54 (K = 1), 0.41 and 0.78 (K = 10), 0.77 and 1.04 (K = 50) on "
            "CUDA, and 0.23 and 0.23, 0.72 and 0.68, 1.26 and 1.17 on the CPU: faster when a "
            "tangent is applied a few times, slower when it is applied many times. The first "
            "launch is slower (1.87 s against 1.51 s on CUDA). The small-strain operator "
            "assembles its tangent once and reuses it, so applications per assembly are large "
            "and the factored form is expected to be slower on this route. Still needed: the "
            "measured "
            "number of Krylov applications per tangent assembly on real decks, and the "
            "total-Lagrangian route (its tangent stays assembled)."
        ),
    )
    cohesive_block: str | None = Field(
        default=None,
        description=(
            "Optional name of the cohesive element block in the mesh "
            "(e.g. 'cohesive_quad8'). When set, the component factory builds "
            "a CohesiveInterface element from this block alongside the bulk "
            "element_type. Both coexist; they are not mutually exclusive."
        ),
    )
    cohesive_quadrature: Literal["newton_cotes", "gauss"] = Field(
        default="newton_cotes",
        description=(
            "Quadrature rule for the cohesive interface element. "
            "'newton_cotes' (default) places integration points on the "
            "serendipity nodes, curing traction oscillation but producing "
            "negative corner-weight tangent diagonals (worse implicit "
            "conditioning). 'gauss' is positive-weighted (better-conditioned "
            "for implicit/mode-I DCB) but can oscillate. Only consulted when "
            "cohesive_block is set."
        ),
    )
    cohesive_tangent: Literal["assembled", "matrix_free"] = Field(
        default="assembled",
        json_schema_extra=experimental_values("matrix_free"),
        description=(
            "How the cohesive interface tangent is kept for the implicit solve. "
            "'assembled' (default) stores the dense element matrix, (6*nface)^2 "
            "values per element. 'matrix_free' stores one 3x3 modulus per "
            "integration point (9*nGP values per element), refreshed at every "
            "operator update, and applies it to a vector directly; the tangent "
            "diagonal of the preconditioner is formed from the same moduli. Only "
            "consulted when cohesive_block is set."
        ),
    )
    volumetric: Literal["standard", "fbar"] = Field(
        default="standard",
        description=(
            "Volumetric kinematics of the fully integrated HEX8. 'standard' (default) uses "
            "each Gauss point's own det F, which locks under near-incompressible response "
            "(isochoric plastic flow) and checkerboards the per-GP pressure. 'fbar' uses "
            "F_bar = (J_bar / J)^(1/3) F with one element dilatation J_bar (see fbar_jbar) "
            "and the variationally consistent internal force. Requires element_type='hex8' "
            "with integration='full'; the supported routes (explicit_dynamic total "
            "Lagrangian with phase-field damage, f64) are enforced by SimConfig. With a phase "
            "field that degrades the deviatoric stiffness (ASB driver), the Gauss-point "
            "dilatation modes at constant element dilatation lose their resistance as the "
            "damage approaches 1 and single points can invert; a live inverted point stops "
            "the run unless damage.erosion.min_jacobian is set. The one-point HEX8 with "
            "hourglass_control is the tested choice there. "
            "docs/apps/tifem/workflows/fbar-hex8.md."
        ),
    )
    fbar_jbar: Literal["centroid", "volume_average"] | None = Field(
        default=None,
        description=(
            "Element dilatation J_bar of volumetric='fbar': 'centroid' (the default it "
            "resolves to) is det F at the element centre (de Souza Neto et al. 1996); "
            "'volume_average' is the current over the reference element volume, v / V0. "
            "Set only with volumetric='fbar'; stays None with 'standard'."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _alias_hex8_full(cls, data: Any) -> Any:
        """Rewrite ``element_type: hex8_full`` to ``hex8`` + ``integration: full``."""
        if not isinstance(data, dict):
            return data
        if data.get("element_type") != "hex8_full":
            return data
        integration = data.get("integration", "full")
        if integration == "reduced":
            raise ValueError(
                "element_type 'hex8_full' is the diagnostic alias for "
                "element_type='hex8' with integration='full'; it cannot "
                "be combined with integration='reduced'"
            )
        return {**data, "element_type": "hex8", "integration": "full"}

    @model_validator(mode="after")
    def _resolve_default_integration(self) -> MeshConfig:
        """Resolve an omitted ``integration`` (issue #533).

        HEX8 defaults to the rank-sufficient 2x2x2 rule; with ``hourglass_control`` set the
        omitted key means the one-point element that control stabilises. The other element
        types ignore the knob and record their legacy ``'reduced'``.
        """
        if "integration" in self.model_fields_set:
            return self
        if self.element_type not in {"hex8", "mesh"} or self.hourglass_control != "none":
            self.integration = "reduced"
        return self

    @model_validator(mode="after")
    def _check_hourglass_control_element(self) -> MeshConfig:
        """Hourglass control applies to the one-point HEX8 only (never on top of full integration)."""
        if self.hourglass_control == "none":
            return self
        if self.element_type != "hex8" or self.integration != "reduced":
            raise ValueError(
                f"hourglass_control='{self.hourglass_control}' requires element_type='hex8' "
                f"with integration='reduced' (got element_type='{self.element_type}', "
                f"integration='{self.integration}'); full integration already has no "
                "spurious modes, and adding the stabilisation would double-count the "
                "deviatoric stiffness."
            )
        if self.cohesive_block is not None:
            raise ValueError(
                f"hourglass_control='{self.hourglass_control}' does not support a cohesive_block."
            )
        return self

    @model_validator(mode="after")
    def _check_hourglass_tangent_needs_control(self) -> MeshConfig:
        """``hourglass_tangent='factored'`` has nothing to apply without the stabilisation."""
        if self.hourglass_tangent == "factored" and self.hourglass_control == "none":
            raise ValueError(
                "hourglass_tangent='factored' requires hourglass_control (got "
                "hourglass_control='none'): without the stabilisation there is no K_h to apply."
            )
        return self

    @model_validator(mode="after")
    def _check_fbar_element(self) -> MeshConfig:
        """F-bar is the fully integrated HEX8's volumetric remedy; ``fbar_jbar`` needs it (default centroid)."""
        if self.volumetric == "standard":
            if self.fbar_jbar is not None:
                raise ValueError(
                    "mesh.fbar_jbar is the element dilatation of volumetric='fbar'; it has no "
                    "effect with volumetric='standard'. Set volumetric='fbar' or drop it."
                )
            return self
        if self.element_type != "hex8" or self.integration != "full":
            raise ValueError(
                "mesh.volumetric='fbar' requires element_type='hex8' with integration='full' "
                f"(got element_type='{self.element_type}', integration='{self.integration}'): "
                "the one-point HEX8 already has one dilatation per element, and HEX20 / the "
                "tetrahedra have no F-bar implementation."
            )
        if self.cohesive_block is not None:
            raise ValueError("mesh.volumetric='fbar' does not support a cohesive_block.")
        if self.fbar_jbar is None:
            # Written back so a dumped config reloads to the same J_bar.
            self.fbar_jbar = "centroid"
        return self


class MechanicsConfig(BaseModel):
    """Mechanical physics configuration."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    formulation: Literal["total_lagrangian", "updated_lagrangian", "small_strain"] = (
        "total_lagrangian"
    )
    analysis_type: Literal["quasi_static", "explicit_dynamic", "implicit_dynamic"] = "quasi_static"
    geometric_stiffness: bool = Field(
        default=True,
        description=(
            "Assemble K_geo (initial-stress / geometric tangent). On the corotational plastic "
            "and phase-field plastic routes, also include the PK2 stress pull-back modulus. "
            "Meaningful only under formulation='total_lagrangian'. "
            "Has no effect when analysis_type='explicit_dynamic' (no assembled Newton tangent)."
        ),
    )
    tl_tangent: Literal["symmetric", "exact", "consistent"] = Field(
        default="symmetric",
        description=(
            "Variant of the assembled TL tangent. Corotational plastic route: "
            "'symmetric' keeps the major-symmetric part of the pull-back stress modulus "
            "without guaranteeing positive definiteness; 'exact' retains the unsymmetric stretch "
            "pull-back term. Both omit the full Hughes-Winget rotation and midpoint-kinematic "
            "derivatives, so neither is the full discrete residual Jacobian; 'consistent' "
            "assembles that Jacobian (midpoint kinematics, both half-step rotations and the "
            "algorithmic return-map moduli, as grad(N)^T (dP/dF) grad(N)) for the closest-point "
            "J2 law without equation of state, alone or with a phase-field degradation on the "
            "implicit phase-field plastic route (the Jacobian of the mechanical residual at "
            "fixed phase field, which is what the staggered mechanical solve needs), and for "
            "classical GTN porous plasticity with the implicit return map on the implicit GTN "
            "route (at fixed start-of-step porosity and matrix state), and is refused on "
            "every other route. "
            "Oriented finite-strain history route (LogStrainHill / LogStrainJ2): "
            "'symmetric' assembles the PK2 tangent (B + BNL)^T C (B + BNL) + K_geo, 'exact' the "
            "PK1 tangent grad(N)^T (dP/dF) grad(N), which is the only consistent one once the "
            "Hill-Hencky law is plastic (its dS/dE is not minor-symmetric). 'exact' and "
            "'consistent' are unsymmetric and need solver.mechanical.linear_solver in "
            "{gmres, gmres_fused, fgmres, bicgstab}. 'exact' takes effect only with "
            "formulation='total_lagrangian', geometric_stiffness=True and an implicit analysis, "
            "on those two routes; 'consistent' requires those three settings."
        ),
    )

    eigenstrains: list[Literal["thermal"]] = Field(
        default_factory=list,
        description=(
            "Stress-free strains removed from the kinematics before every constitutive law "
            "(ticonstit.eig_strain). 'thermal': thermal expansion from the material card's "
            "Thermal.thermal_expansion (isotropic) or Thermal.thermal_expansion_principal "
            "(orthotropic, material frame) and Thermal.stress_free_temperature, driven by the "
            "nodal temperature when physics.thermal is enabled, otherwise (rate-form plastic "
            "cards only; quasi-static, implicit-dynamic or explicit-dynamic) by the adiabatic "
            "Gauss-point temperature accepted at the end of the previous step. Empty (the "
            "default): no eigenstrain, whatever the card says."
        ),
    )

    @field_validator("eigenstrains")
    @classmethod
    def _unique_eigenstrains(cls, value: list[str]) -> list[str]:
        """Each eigenstrain may be listed once (a second entry would count it twice)."""
        if len(set(value)) != len(value):
            raise ValueError(f"physics.mechanics.eigenstrains lists an entry twice: {value}")
        return value

    @model_serializer(mode="wrap")
    def _serialize_mechanics(self, handler: SerializerFunctionWrapHandler):
        """Omit an empty ``eigenstrains`` list, so configs without it dump as before."""
        payload = handler(self)
        if isinstance(payload, dict) and not self.eigenstrains:
            payload.pop("eigenstrains", None)
        return payload

    @model_validator(mode="after")
    def _warn_tl_tangent_misuse(self) -> MechanicsConfig:
        """Warn when ``tl_tangent='exact'`` cannot take effect; refuse ``'consistent'`` there.

        ``'consistent'`` never falls back to another tangent, so the settings under which no
        TL stress terms are assembled are an error for it.
        """
        if self.tl_tangent == "symmetric":
            return self
        reason = None
        if self.analysis_type == "explicit_dynamic":
            reason = "analysis_type='explicit_dynamic' assembles no Newton tangent"
        elif self.formulation != "total_lagrangian":
            reason = f"formulation='{self.formulation}' assembles no TL tangent variant"
        elif not self.geometric_stiffness:
            reason = (
                "geometric_stiffness=False compiles the pull-back stress modulus out "
                "together with K_geo, and keeps the history route on its PK2 tangent "
                "(dP/dF carries the initial-stress part)"
            )
        if reason is not None and self.tl_tangent == "consistent":
            raise ValueError(f"tl_tangent='consistent' is not available: {reason}.")
        if reason is not None:
            warnings.warn(
                f"tl_tangent='exact' has no effect: {reason}.",
                UserWarning,
                stacklevel=2,
            )
        return self

    def tl_tangent_effective(self) -> bool:
        """True when ``tl_tangent='exact'`` reaches an assembled tangent (see ``_warn_tl_tangent_misuse``)."""
        return (
            self.tl_tangent == "exact"
            and self.analysis_type != "explicit_dynamic"
            and self.formulation == "total_lagrangian"
            and self.geometric_stiffness
        )

    @model_validator(mode="after")
    def _warn_geometric_stiffness_misuse(self) -> MechanicsConfig:
        """Warn when ``geometric_stiffness`` has no effect (explicit dynamics, or False outside TL)."""
        if self.analysis_type == "explicit_dynamic":
            if self.geometric_stiffness:
                warnings.warn(
                    "geometric_stiffness=True has no effect when "
                    "analysis_type='explicit_dynamic': explicit time integration "
                    "never assembles a Newton tangent, so K_geo is never used.",
                    UserWarning,
                    stacklevel=2,
                )
        elif not self.geometric_stiffness and self.formulation != "total_lagrangian":
            warnings.warn(
                f"geometric_stiffness=False has no effect when "
                f"formulation='{self.formulation}'. "
                "The K_geo (initial-stress) term is only assembled under "
                "formulation='total_lagrangian'.",
                UserWarning,
                stacklevel=2,
            )
        return self


class ThermalConfig(BaseModel):
    """Thermal physics configuration."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    coupling: Literal["sequential", "staggered", "monolithic"] = "sequential"
    # imported, not re-typed: must equal the finite-strain route default exactly
    initial_temperature: float = ROOM_TEMPERATURE_K


class InitialDamageGaussianConfig(BaseModel):
    """Initial damage as a sum of anisotropic Gaussian blobs (tiprpo Taichi seeder)."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["gaussian"]
    centers: list[list[float]] | None = Field(
        default=None,
        description="Explicit (N,3) source centers. Mutually exclusive with 'poisson'.",
    )
    decay_rates: list[list[float]] | list[float] = Field(
        description="Anisotropic Gaussian decay (sigma) per source, (N,3) or (3,)",
    )
    cutoff_distances: list[list[float]] | list[float] = Field(
        description="Cutoff distance per source, (N,3) or (3,)",
    )
    steepness: float = Field(default=15.0, gt=0)
    gaussian_threshold: float = Field(default=1e-4, ge=0)
    grid_cell_size: float | None = Field(
        default=None,
        gt=0,
        description="Spatial bin size; default = max(cutoff_distances).",
    )
    poisson: dict | None = Field(
        default=None,
        description="If set: stochastic centers via poisson_disk_3d (K, min_distance, ranges, seed).",
    )

    @model_validator(mode="after")
    def _check_one_source_strategy(self) -> InitialDamageGaussianConfig:
        if self.centers is None and self.poisson is None:
            raise ValueError("InitialDamageGaussianConfig: provide either 'centers' or 'poisson'.")
        if self.centers is not None and self.poisson is not None:
            raise ValueError(
                "InitialDamageGaussianConfig: 'centers' and 'poisson' are mutually exclusive."
            )
        return self


class InitialDamagePatternConfig(BaseModel):
    """Initial damage as an analytic PF pattern via the tiprpo FFT seeder."""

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
    allow_family_mismatch: bool = Field(
        default=False,
        description=(
            "Seed with a family other than the material's phase-field family (canonical xi "
            "0/1/2 = at2/at1/pfczm; zhang_spall_pfczm = pfczm). Refused at seeding unless true."
        ),
    )

    Gf: float = Field(gt=0, description="Critical fracture energy density (PF Gc)")
    ft: float = Field(gt=0, description="Tensile strength (PFCZM only; ignored for AT1/AT2)")
    E0: float = Field(gt=0, description="Young's modulus (PFCZM only; ignored for AT1/AT2)")
    ell0: float = Field(gt=0, description="Phase-field length scale")

    center: list[float] = Field(min_length=3, max_length=3)
    radius: float | None = Field(default=None, gt=0)
    d0: float = Field(default=0.999, gt=0, lt=1.0, description="Seed damage at the centre")
    profile: Literal["gaussian", "exp", "tanh"] = "gaussian"

    # penny / curved_band
    normal: list[float] | None = Field(default=None, min_length=3, max_length=3)
    # cylinder
    axis: list[float] | None = Field(default=None, min_length=3, max_length=3)
    length: float | None = Field(default=None, gt=0)
    cone_length: float | None = Field(default=None, ge=0)
    # curved_band
    tx: float | None = None
    ty: float | None = None
    tz: float | None = None
    theta0: float = 0.0
    use_anisotropic_metric: bool = True

    # pore geometry (sphere / ellipsoid / superellipsoid)
    semi_axes: list[float] | None = Field(
        default=None,
        min_length=3,
        max_length=3,
        description="Axis-aligned semi-axes (a, b, c) along x, y, z.",
    )
    exponent: float | None = Field(
        default=None,
        ge=2.0,
        le=20.0,
        description="Superellipsoid exponent n (2 = ellipsoid). Hard range [2, 20].",
    )
    surface_eps: float | None = Field(
        default=None,
        ge=0.0,
        description=(
            "Pore patterns only (sphere / ellipsoid / superellipsoid). "
            "Ignored on crack patterns. Interior saturation length; "
            "None uses tiprpo's 0.2*ell0 sentinel."
        ),
    )
    fd_grad: bool = Field(
        default=False,
        description="Finite-difference gradient for the seeder distance field.",
    )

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


class InitialDamageVoxelConfig(BaseModel):
    """Initial damage from a precomputed regular-grid voxel field (NPZ)."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["voxel"]
    path: Path = Field(description="NPZ file containing the damage voxel array.")
    field: str = Field(
        default="damage", description="Key into the NPZ archive for the damage array."
    )
    origin: list[float] = Field(
        default=[0.0, 0.0, 0.0],
        min_length=3,
        max_length=3,
        description="Physical coordinate of voxel index (0,0,0).",
    )
    spacing: float = Field(gt=0, description="Uniform voxel spacing.")
    clip: bool = Field(default=True, description="Clamp interpolated values into [0, 1).")


class ErosionConfig(BaseModel):
    """Phase-field element erosion (explicit TL VPF route, ``damage.erosion``).

    An element is eroded once its damage reaches ``phi_threshold`` (``field``: the spall
    field, the shear field, the larger of the two, or the combined
    ``1 - (1 - d_t)(1 - d_s)``; ``require``: at every Gauss point or as the element mean), or
    once ``min_jacobian`` is set and some Gauss point's ``det F`` falls below it, or once
    ``min_cfl_ratio`` is set and its CFL length has collapsed below that fraction of its
    reference length (deleted under either mode). It drops out
    of the phase-field operators. ``mode: delete``: it carries no stress or force from then on,
    its mass leaves the nodes, and its internal and kinetic energy are booked.
    ``mode: compression_only``: it keeps its mass and carries only its compressive pressure
    (EOS or bulk law, no deviator, no tension) until a Gauss point's ``det F`` falls below
    ``delete_jacobian``, when it is deleted (docs/apps/tifem/workflows/element-erosion.md).

    ``phi_threshold: null`` turns the damage trigger off: no element is eroded for its damage,
    a fully damaged element stays in the mesh and in the phase-field operators, and ``field``
    and ``require`` have no effect. An enabled block then needs ``min_jacobian`` or
    ``min_cfl_ratio``. ``compression_only`` also needs ``min_jacobian`` then, since a collapsed
    element is deleted under either mode and the mode would change nothing.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    phi_threshold: float | None = Field(
        default=0.99,
        gt=0.0,
        le=1.0,
        description=(
            "Damage at which an element erodes (e.g. 0.95-0.99); null: no element is eroded for "
            "its damage (min_jacobian / min_cfl_ratio only)."
        ),
    )
    field: Literal["combined", "spall", "shear", "either"] = Field(
        default="combined",
        description=(
            "Damage tested against phi_threshold: 'combined' d = 1 - (1 - d_t)(1 - d_s), "
            "'spall' d_t, 'shear' d_s (pf_type='coupled' only), 'either' max(d_t, d_s). With a "
            "single phase field every choice but 'shear' tests that field."
        ),
    )
    require: Literal["all_gp", "element_mean"] = Field(
        default="all_gp",
        description=(
            "'all_gp': every Gauss point reaches phi_threshold; 'element_mean': the mean over "
            "the element's Gauss points does."
        ),
    )
    min_jacobian: float | None = Field(
        default=None,
        gt=0.0,
        lt=1.0,
        description=(
            "Distortion safety trigger: erode when the smallest Gauss-point det F of the "
            "element falls below this value (None: off)."
        ),
    )
    min_cfl_ratio: float | None = Field(
        default=None,
        gt=0.0,
        lt=1.0,
        description=(
            "Collapse trigger: erode (delete) a live element once its CFL length V / A_max on the "
            "current mesh falls below this fraction of its reference length (None: off). The "
            "explicit dt follows that length, so an element squeezed flat at a finite speed (e.g. "
            "a fully sheared element against a wall, det F ~ 1) would otherwise drive dt to zero."
        ),
    )
    log_interval: int = Field(
        default=100,
        ge=1,
        description=(
            "Steps between rows of the erosion log (<output>/erosion_log.csv); a step that "
            "erodes elements always writes a row."
        ),
    )
    mode: Literal["delete", "compression_only"] = Field(
        default="delete",
        description=(
            "'delete': an eroded element loses its force and its mass. 'compression_only': it "
            "keeps its mass and carries only the pressure of its volumetric law in compression "
            "(-p I, p >= 0; no deviator, no tension), so a closing crack transmits load."
        ),
    )
    delete_jacobian: float = Field(
        default=0.1,
        gt=0.0,
        lt=1.0,
        description=(
            "compression_only: inversion guard; a pressure-only element whose smallest "
            "Gauss-point det F falls below this value is deleted ('delete' treatment), and the "
            "pressure is evaluated at J >= delete_jacobian. Only valid with that mode."
        ),
    )

    @model_validator(mode="after")
    def _delete_jacobian_needs_compression_only(self) -> ErosionConfig:
        # Compared with the default, not model_fields_set, so a dumped config round-trips.
        default = type(self).model_fields["delete_jacobian"].default
        if self.mode == "delete" and self.delete_jacobian != default:
            raise ValueError(
                "damage.erosion.delete_jacobian applies to mode 'compression_only' only"
            )
        return self

    @model_validator(mode="after")
    def _damage_trigger_off_needs_another(self) -> ErosionConfig:
        if self.phi_threshold is not None or self.min_jacobian is not None:
            return self
        if self.enabled and self.min_cfl_ratio is None:
            raise ValueError(
                "damage.erosion is enabled with no trigger: phi_threshold is null and neither "
                "min_jacobian nor min_cfl_ratio is set, so no element would ever erode. Set "
                "phi_threshold, min_jacobian or min_cfl_ratio, or disable erosion."
            )
        if self.mode == "compression_only":
            raise ValueError(
                "damage.erosion.mode 'compression_only' with phi_threshold null needs "
                "min_jacobian: an element collapsed below min_cfl_ratio is deleted under either "
                "mode, so no element would become pressure-only. Use mode 'delete'."
            )
        return self


# Phase-field split values marked experimental on pf_type / mechanical_degradation.
_EXPERIMENTAL_SPLIT_VALUES = ("spectral", "modal_amor")


class DamageConfig(BaseModel):
    """Damage model configuration (phase-field fracture or GTN void growth)."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    model: Literal["phase_field", "gtn", "none", "auto"] = "none"
    coupling: Literal["staggered", "monolithic"] = "staggered"
    solver_approach: Literal["history", "damage_solver", "explicit"] = "history"
    pf_type: Literal["asb", "spall", "coupled", "spectral", "modal_amor"] | None = Field(
        default=None, json_schema_extra=experimental_values(*_EXPERIMENTAL_SPLIT_VALUES)
    )
    pf_viscosity: float = Field(
        default=0.0,
        ge=0,
        description=(
            "PFF viscosity eta_t (SPALL driver). UNITS CONTRACT (load-bearing): "
            "this is the TIME-dimensioned PF viscosity — the c_alpha*b/G-scaled "
            "eta_bar — NOT a Pa*s stress-viscosity. It is consumed verbatim by "
            "the explicit lumped damage-mass (m^d = int eta_t Gc/(c_alpha b) N dOmega, "
            "the factor matching the energy-scaled residual PF_R) and the "
            "viscous-damage CFL (dt_damage ~ eta_t*h^2/(C*2*b^2)); because "
            "eta_t carries time units, [eta_t*h^2/b^2]=time and the "
            "forward-Euler update phi<-phi0-dt*R/Mass_phi is dimensionless. "
            "0 = quasi-static (damage limit/lump disabled); "
            ">0 = explicit/dynamic (required by ExplicitForwardEulerPFFStrategy)."
        ),
    )
    pf_viscosity_asb: float = Field(
        default=0.0,
        ge=0,
        description=(
            "PFF viscosity eta_s (ASB driver). Mirror of pf_viscosity for the "
            "second damage driver in coupled pf_type='coupled' simulations. "
            "UNITS CONTRACT: same TIME-dimensioned convention as pf_viscosity — "
            "c_alpha*b/G-scaled eta_bar, NOT a Pa*s stress-viscosity. "
            "Used by the explicit lumped damage-mass for the shear/ASB field: "
            "Mass_phi_shear = int eta_s Gc_s/(c_alpha b_s) N dOmega, and the CFL bound "
            "dt_damage <= eta_s*h^2/(C*2*b_s^2). "
            "NAMING BRIDGE: the config axis uses 'asb' (matching the "
            "CoupledPFParams.asb / .spall split) but the runtime FieldTriplet tag for "
            "this driver is SHEAR (-> Phi_shear, Force_phi_shear, Mass_phi_shear). "
            "This asb<->SHEAR mapping is a pre-existing codebase convention. "
            "0 = ASB driver disabled or quasi-static; "
            ">0 = required when pf_type='coupled' and solver_approach='explicit'."
        ),
    )
    pf_coupling: Literal["decoupled", "coupled"] = Field(
        default="decoupled",
        description=(
            "Dual-damage cross-coupling mode. Selects which form of the PF "
            "residual PF_R uses when pf_type='coupled': "
            "'decoupled' (default): each driver uses only its own field's "
            "phase coefficients — the 2023 Eq.14 form. "
            "'coupled': the (1-d_other) cross-factor multiplies the omega'(d)*H "
            "source, and omega'/omega are evaluated at the combined damage "
            "d = 1-(1-d_t)(1-d_s) per 2023 Eq.11. Mechanical stress degradation "
            "also uses omega(d_combined). "
            "This field is honoured by PF_R for BOTH solver_approach families "
            "(implicit history/damage_solver AND explicit). Has no effect when "
            "pf_type is single-field ('spall' or 'asb') — the mode is a no-op "
            "and the config validates without error."
        ),
    )
    gp_failure_fraction: float = Field(
        default=0.45,
        gt=0,
        le=1,
        description=(
            "GTN element-deletion cascade fraction (#537): an element "
            "vanishes ALL its Gauss points once ``nfrct >= gp_failure_fraction * "
            "nGP`` of them reach the f* deletion trigger. The default 0.45 "
            "reproduces the oracle ``NFRCT > 3`` on the 8-GP C3D20 hex "
            "(0.45*8 = 3.6 => >=4) and generalises to other element types; for "
            "nGP=1 it degenerates to 'the single GP failed'."
        ),
    )
    ramp_window: int = Field(
        default=50,
        ge=1,
        description=(
            "GTN vanished-element nodal-force ramp length in steps (#537; "
            "oracle ``XVAN``=50): the snapshotted internal force of a vanished GP "
            "is ramped linearly to zero over this many explicit steps, then the "
            "element is removed — a smooth unloading, no force discontinuity."
        ),
    )
    initial_damage: (
        list[
            Annotated[
                InitialDamageGaussianConfig | InitialDamagePatternConfig | InitialDamageVoxelConfig,
                Field(discriminator="type"),
            ]
        ]
        | None
    ) = Field(
        default=None,
        description=(
            "Optional pre-existing damage seeding: a list of seed configs "
            "(Gaussian blobs / analytic PF pattern / voxel NPZ). Each entry "
            "is applied once at sim init via tiprpo.pre.damage_seeding and "
            "merged element-wise (max of Phi, max of History)."
        ),
    )

    erosion: ErosionConfig = Field(
        default_factory=ErosionConfig,
        description=(
            "Phase-field element erosion on the explicit TL VPF route (off by default; "
            "see ErosionConfig)."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _reject_gp_failure_threshold(cls, data: Any) -> Any:
        """Refuse the retired ``gp_failure_threshold`` key with the knobs that replace it.

        It was inert: GTN deletion reads ``gp_failure_fraction`` (#537) and the phase-field
        routes deleted nothing. see lesson L509
        """
        if isinstance(data, dict) and "gp_failure_threshold" in data:
            raise ValueError(
                "damage.gp_failure_threshold was removed: it drove nothing. GTN element "
                "deletion is set by 'gp_failure_fraction' (fraction of nGP, default 0.45 = "
                "the legacy >3-of-8); phase-field element erosion by 'damage.erosion' "
                "(enabled, phi_threshold, field, require, min_jacobian). Delete the key."
            )
        return data


class PhysicsConfig(BaseModel):
    """Top-level physics module selection."""

    model_config = ConfigDict(extra="forbid")

    mechanics: MechanicsConfig = Field(default_factory=MechanicsConfig)
    thermal: ThermalConfig | None = None
    damage: DamageConfig | None = None
    coupling_mode: Literal["single_physics", "staggered", "monolithic"] = "single_physics"

    @model_validator(mode="after")
    def _auto_correct_coupling_mode(self) -> PhysicsConfig:
        """Auto-correct coupling_mode based on active physics count."""
        active = 0
        if self.mechanics.enabled:
            active += 1
        if self.thermal is not None and self.thermal.enabled:
            active += 1
        if self.damage is not None and self.damage.enabled:
            active += 1

        if active <= 1:
            self.coupling_mode = "single_physics"
        elif active > 1 and self.coupling_mode == "single_physics":
            self.coupling_mode = "staggered"
        return self


class ElasticParams(BaseModel):
    """Isotropic elastic material parameters."""

    model_config = ConfigDict(extra="forbid")

    model: Literal["isotropic"] = "isotropic"
    E: float = Field(gt=0, description="Young's modulus")
    nu: float = Field(ge=0, lt=0.5, description="Poisson's ratio")
    rho: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Density [kg/m3]. WRITE-ONLY MIRROR of ``Physical.rho`` — see "
            "``MaterialConfig._reconcile_physical_properties``. Optional here "
            "because the density may be declared on the material's ``Physical`` "
            "block instead; ``MaterialConfig`` guarantees one of the two is set."
        ),
    )


class ElasticAnisotropicParams(BaseModel):
    """Anisotropic elasticity: 6×6 SPD ``C_voigt`` in the MATERIAL frame, Pattern-1 Voigt (no shear doubling).

    The per-element ``orientation`` palette rotates it at runtime; it is never baked in.
    """

    model_config = ConfigDict(extra="forbid")

    model: Literal["anisotropic"]
    C_voigt: list[list[float]] = Field(
        min_length=6,
        max_length=6,
        description=(
            "6×6 Voigt stiffness tensor in the material frame (tensorial "
            "convention, Pa).  Must be symmetric positive-definite."
        ),
    )
    rho: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Density [kg/m³]. WRITE-ONLY MIRROR of ``Physical.rho`` — see "
            "``MaterialConfig._reconcile_physical_properties``."
        ),
    )

    @field_validator("C_voigt")
    @classmethod
    def _validate_spd(cls, v: list[list[float]]) -> list[list[float]]:
        """Check that C_voigt is 6×6, symmetric, and positive-definite."""
        return _validate_c_voigt_spd(v)


def _validate_c_voigt_spd(v: list[list[float]]) -> list[list[float]]:
    """Shared ``C_voigt`` check: 6×6, symmetric, positive-definite."""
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


class ElasticFieldParams(BaseModel):
    """Per-(element, GP) elastic stiffness field (``model: field``, ``ticonstit.ElasticField``).

    ``C_voigt`` (Pa, material frame, Pattern-1 order 11 22 33 12 13 23) is the initial uniform
    fill of the ``(NELM, nGP)`` field; refill it via ``elastic_field_law(manager)`` and re-solve
    without a rebuild. Used by TL (St.-Venant–Kirchhoff, orientation allowed) and small strain
    (no orientation). Must be the only material, ``type: Elastic``, without damage.
    """

    model_config = ConfigDict(extra="forbid")

    model: Literal["field"]
    C_voigt: list[list[float]] = Field(
        min_length=6,
        max_length=6,
        description=(
            "Initial uniform 6×6 Voigt stiffness of the field (material frame, "
            "tensorial Pattern-1 convention, Pa). Symmetric positive-definite."
        ),
    )
    rho: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Density [kg/m³]. WRITE-ONLY MIRROR of ``Physical.rho`` — see "
            "``MaterialConfig._reconcile_physical_properties``."
        ),
    )

    @field_validator("C_voigt")
    @classmethod
    def _validate_spd(cls, v: list[list[float]]) -> list[list[float]]:
        """Check that C_voigt is 6×6, symmetric, and positive-definite."""
        return _validate_c_voigt_spd(v)


ElasticConfig = Annotated[
    ElasticParams | ElasticAnisotropicParams | ElasticFieldParams,
    Field(discriminator="model"),
]


class JohnsonCookParams(BaseModel):
    """Johnson-Cook material parameters.

    sigma_y = (A + B * eps_p^n)(1 + C * ln(1 + edot/edot0))(1 - T*^m)
    """

    model_config = ConfigDict(extra="forbid")

    A: float = Field(gt=0, description="Initial yield stress")
    B: float = Field(ge=0, description="Hardening modulus")
    n: float = Field(ge=0, description="Hardening exponent")
    C: float = Field(ge=0, default=0.0, description="Strain rate sensitivity")
    m: float = Field(default=1.0, description="Thermal softening exponent (> 0)")
    edot0: float = Field(gt=0, default=1.0, description="Reference strain rate")
    T_ref: float | None = Field(default=None, description="Reference temperature [K]")
    T_melt: float | None = Field(default=None, description="Melting temperature [K]")

    @field_validator("m")
    @classmethod
    def _check_thermal_exponent(cls, v: float) -> float:
        # The thermal factor 1 - T*^m is 0 for m = 0, which leaves the material without strength.
        if not v > 0:
            raise ValueError(
                f"Johnson-Cook m must be > 0 (got {v!r}): the thermal factor 1 - T*^m "
                "is zero for m = 0 and the material would have no strength"
            )
        return v

    @model_validator(mode="after")
    def _check_thermal_consistency(self) -> JohnsonCookParams:
        if self.T_melt is not None and self.T_ref is not None and self.T_melt <= self.T_ref:
            raise ValueError("T_melt must be greater than T_ref")
        return self


class PowerLawRateParams(BaseModel):
    """Power-law material parameters with rate sensitivity and thermal softening.

    sigma_y = sigma0 * (1 + eps_p / eps0)^n * (1 + edot/edot0)^m * (1 - (T/T_melt)^k)
    """

    model_config = ConfigDict(extra="forbid")

    sigma0: float = Field(gt=0, description="Initial yield stress")
    eps0: float = Field(gt=0, description="Initial yield strain")
    n: float = Field(ge=0, description="Hardening exponent")
    edot0: float = Field(gt=0, default=1.0, description="Reference strain rate")
    m: float = Field(ge=0, default=1.0, description="Rate sensitivity exponent")
    k: float = Field(ge=0, description="Thermal softening coefficient")
    T_ref: float | None = Field(default=None, description="Reference temperature [K]")
    T_melt: float | None = Field(default=None, description="Melting temperature [K]")

    @model_validator(mode="after")
    def _check_thermal_consistency(self) -> PowerLawRateParams:
        if self.T_melt is not None and self.T_ref is not None and self.T_melt <= self.T_ref:
            raise ValueError("T_melt must be greater than T_ref")
        return self


class PowerLawSimpleParams(BaseModel):
    """Simple power-law hardening: sigma_y = sigma0 + K * eps_p^n."""

    model_config = ConfigDict(extra="forbid")

    sigma0: float = Field(gt=0, description="Initial yield stress")
    K: float = Field(gt=0, description="Hardening coefficient")
    n: float = Field(ge=0, description="Hardening exponent")


class VoceHardeningParams(BaseModel):
    """Voce hardening material parameters.

    sigma_y = sigma0 + Q_inf * (1 - exp(-b * eps_p))
    With optional rate sensitivity: sigma_y *= (1 + edot/edot0)^m
    """

    model_config = ConfigDict(extra="forbid")

    sigma0: float = Field(gt=0, description="Initial yield stress")
    Q_inf: float = Field(
        ge=0,
        description=(
            "Saturation hardening [stress]. 0 is perfect plasticity (sigma_y = sigma0), "
            "as ticonstit's Voce and generalized-GTN palette rows accept"
        ),
    )
    b: float = Field(ge=0, description="Hardening exponent")
    m: float = Field(ge=0, description="Rate sensitivity")
    edot0: float = Field(gt=0, default=1.0, description="Reference strain rate")
    alpha: float = Field(ge=0, default=0.0, description="Thermal softening exponent")
    T_ref: float | None = Field(default=None, description="Reference temperature [K]")


PlasticParams = JohnsonCookParams | PowerLawRateParams | PowerLawSimpleParams | VoceHardeningParams

#: Material ``type`` values whose ``Plastic`` block is one of the typed classes above.
TYPED_PLASTIC_TYPES = frozenset({"JohnsonCook", "PowerLawModel", "PowerLawSimp", "VoceHardening"})


def _generated_law_parameters(law: str, params: dict[str, Any]) -> dict[str, float]:
    """Check ``params`` against the generated law ``law``; return them as floats.

    The law must be a registered generated plasticity law that an isotropic J2 card can run
    (``ticonstit.plasticity_cards.check_generated_isotropic_card``: isotropic contract,
    declared scalar parameters, no rate coupling outside ``dR``). Raises ``ValueError``.
    """
    from ticonstit import registry
    from ticonstit.plasticity_cards import (
        check_generated_isotropic_card,
        isotropic_generated_laws,
    )

    typed = sorted(TYPED_PLASTIC_TYPES)
    try:
        spec = registry.get("plasticity", law)
    except KeyError:
        raise ValueError(
            f"Plastic: unknown plasticity law type={law!r}. Generated isotropic laws: "
            f"{isotropic_generated_laws()}; typed laws: {typed}."
        ) from None
    if not spec.generated:
        raise ValueError(
            f"Plastic: type={law!r} is a hand-written ticonstit law without a tifem card "
            f"schema. Generated isotropic laws: {isotropic_generated_laws()}; typed laws: "
            f"{typed}."
        )
    try:
        return check_generated_isotropic_card(law, params)
    except ValueError as exc:
        raise ValueError(f"Plastic: {exc}") from None


class GeneratedPlasticParams(BaseModel):
    """``Plastic`` block of a card whose ``type`` names a generated (MechDSL) plasticity law.

    The parameters are written flat under the law's own names, like the typed blocks, and are
    checked against the names the law declares in ``ticonstit.generated``'s manifest. ``law``
    repeats the card's ``type``; a card never writes it, ``MaterialConfig`` fills it in.
    Value ranges are not checked here (the manifest declares none).
    """

    model_config = ConfigDict(extra="allow")

    law: str = Field(description="Generated plasticity law name; equals the card's type.")

    @model_validator(mode="after")
    def _check_parameters(self) -> GeneratedPlasticParams:
        checked = _generated_law_parameters(self.law, dict(self.model_extra or {}))
        for name, value in checked.items():
            setattr(self, name, value)
        return self

    def parameters(self) -> dict[str, float]:
        """The law parameters, without ``law``."""
        return dict(self.model_extra or {})


class NeoHookeanParams(BaseModel):
    """Neo-Hookean finite-strain parameters (compressible, isochoric+volumetric split).

    Lamé-type moduli (mu, kappa), not (E, nu).
    """

    model_config = ConfigDict(extra="forbid")

    model: Literal["neo_hookean"] = "neo_hookean"
    mu: float = Field(gt=0, description="Shear modulus (Pa)")
    kappa: float = Field(gt=0, description="Bulk modulus (Pa)")


class StVenantKirchhoffParams(BaseModel):
    """St.-Venant–Kirchhoff finite-strain parameters (constant material stiffness)."""

    model_config = ConfigDict(extra="forbid")

    model: Literal["stvenant_kirchhoff"]
    K: float = Field(gt=0, description="Bulk modulus (Pa)")
    mu: float = Field(gt=0, description="Shear modulus (Pa)")


class LogStrainJ2Params(BaseModel):
    """Log-strain (Hencky) J2 finite-strain plasticity parameters."""

    model_config = ConfigDict(extra="forbid")

    model: Literal["log_strain_j2"]
    K: float = Field(gt=0, description="Bulk modulus (Pa)")
    mu: float = Field(gt=0, description="Shear modulus (Pa)")
    H: float = Field(ge=0, description="Linear hardening modulus (Pa)")
    tauy0: float = Field(gt=0, description="Initial yield stress (Pa)")


class HGOFiberParams(BaseModel):
    """Single fibre family for the HGO model."""

    model_config = ConfigDict(extra="forbid")

    a0: list[float] = Field(
        min_length=3, max_length=3, description="Fibre direction (need not be unit)"
    )
    k1: float = Field(gt=0, description="Fibre stress-scale parameter (Pa)")
    k2: float = Field(gt=0, description="Fibre exponential-stiffening parameter")


class HyperElasticHGOParams(BaseModel):
    """Holzapfel-Gasser-Ogden (HGO) fibre-reinforced hyperelastic parameters.

    The model is W = W_NH(C) + Σ_i (k1_i/2k2_i)·(exp(k2_i·⟨I4_i−1⟩₊²)−1)
    where W_NH is the Neo-Hookean matrix term (mu, kappa) and each fibre
    family i is given by (a0_i, k1_i, k2_i).
    """

    model_config = ConfigDict(extra="forbid")

    model: Literal["hgo"]
    mu: float = Field(gt=0, description="Neo-Hookean shear modulus (Pa)")
    kappa: float = Field(gt=0, description="Neo-Hookean bulk modulus (Pa)")
    fibers: list[HGOFiberParams] = Field(
        min_length=1,
        description="One or more fibre families (a0 direction + k1, k2 parameters).",
    )


class LogStrainHillParams(BaseModel):
    """Finite-strain Hill (1948) anisotropic plasticity on the Hencky substrate.

    The Hill metric is specified by six coefficients (F, G, H, L, M, N) in the
    material frame (orientation R rotates it). J2 limit: coeffs = (0.5, 0.5, 0.5, 1.5, 1.5, 1.5).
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


class LogStrainCriterionParams(BaseModel):
    """Material-frame yield criterion of ``log_strain_associative``, nested in ``HyperElastic``.

    Coefficients are criterion-specific and forwarded verbatim to ticonstit (``extra="allow"``).
    """

    model_config = ConfigDict(extra="allow")

    model: str = Field(
        default="j2",
        description="Registered material-frame criterion name (default 'j2').",
    )


class LogStrainHardeningParams(BaseModel):
    """Hardening sub-block of ``log_strain_associative`` (registered plasticity law, nested in ``HyperElastic``).

    ``type`` names the law; its parameters are forwarded verbatim (``extra="allow"``). Being
    nested, it does not trip the material-level ``HyperElastic`` XOR ``Plastic`` check.
    """

    model_config = ConfigDict(extra="allow")

    type: str = Field(
        description="Registered 'plasticity' hardening law name (e.g. 'JohnsonCook')."
    )


class LogStrainAssociativeParams(BaseModel):
    """Generic finite-strain associative plasticity (``HenckyAssociativePlasticity`` brick).

    The criterion is chosen by the nested ``Criterion`` block, never by a per-criterion model name.
    """

    model_config = ConfigDict(extra="forbid")

    model: Literal["log_strain_associative"]
    K: float = Field(gt=0, description="Bulk modulus (Pa)")
    mu: float = Field(gt=0, description="Shear modulus (Pa)")
    Plastic: LogStrainHardeningParams = Field(
        description="Hardening carrier (registered 'plasticity' law + parameters)."
    )
    Criterion: LogStrainCriterionParams | None = Field(
        default=None,
        description="Material-frame yield criterion; omitted ⇒ J2 (von Mises).",
    )
    stress_measure: Literal["pk1", "pk2"] = Field(
        default="pk1",
        description="Measure the behaviour's generic ``eval`` returns (the tifem "
        "TL route calls the explicit PK1-state entry, so this is inert there).",
    )
    max_iter: int | None = Field(
        default=None, ge=0, description="Local-Newton iteration cap (brick default)."
    )
    line_search_steps: int | None = Field(
        default=None, ge=0, description="Local line-search backtracks (brick default)."
    )
    rel_tol: float | None = Field(
        default=None, gt=0, description="Local-Newton relative tolerance."
    )
    abs_tol: float | None = Field(
        default=None, gt=0, description="Local-Newton absolute tolerance."
    )


# Finite-strain (HyperElastic) union keyed by ``model``, mirroring ticonstit's
# FINITE_STRAIN_MODEL_TABLE; a block without ``model`` defaults to ``neo_hookean``.
HyperElasticParams = Annotated[
    NeoHookeanParams
    | StVenantKirchhoffParams
    | LogStrainJ2Params
    | HyperElasticHGOParams
    | LogStrainHillParams
    | LogStrainAssociativeParams,
    Field(discriminator="model"),
]


class EOSParams(BaseModel):
    """Mie-Grüneisen equation of state; Us-Up Hugoniot ``Us = C0 + S1 * Up``."""

    model_config = ConfigDict(extra="forbid")

    eos_type: Literal["Gruneisen"] = "Gruneisen"
    rho0: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Reference density (kg/m³). WRITE-ONLY MIRROR of ``Physical.rho``, "
            "strictly derived from it: a pre-compressed initial state "
            "(rho != rho0) is not modelled. ``MaterialConfig`` raises when no "
            "reference density resolves, so ticonstit's 1000.0 kg/m³ (water) "
            "fallback in EOS_functions is unreachable from tifem."
        ),
    )
    C0: float = Field(gt=0, description="Bulk sound speed (m/s)")
    S1: float = Field(description="Us-Up Hugoniot slope coefficient")
    gamma0: float = Field(description="Grüneisen parameter")
    a: float = Field(default=0.0, description="First-order volume correction to gamma0")
    energy: Literal["plastic_work", "full"] = Field(
        default="plastic_work",
        description=(
            "Internal energy E of the EOS pressure (explicit VPF route): 'plastic_work' "
            "E += chi J ws sigma_y,eff d eps_p (the dissipated plastic work the degraded "
            "deviator does); 'full' also adds the volumetric work -p dJ per reference volume "
            "of the carried pressure (tension degraded by the spall factor), trapezoidal "
            "with p_n+1 at E_n+1, solved in closed form per pressure branch. A "
            "different knob from the spall drive's PF_model...drive.eos_energy (cold | full), "
            "which picks the tensile energy the PF drive reads; see "
            "docs/apps/tifem/workflows/eos-energy.md."
        ),
    )


# ------------------------ Cohesive zone models ------------------------
class CohesiveParams(BaseModel):
    """Cohesive traction-separation law (``ticonstit.Cohesive.CohesiveLaw``).

    ``law``: ``"bilinear"`` single-mode or ``"bk"`` Benzeggagh-Kenane mixed mode (exponent
    ``bk_eta``). ``eta_visc`` > 0 enables Duvaut-Lions viscous regularization.
    """

    model_config = ConfigDict(extra="forbid")

    sigma_n: float = Field(gt=0, description="Mode-I interface strength (normal)")
    sigma_s: float = Field(gt=0, description="Mode-II interface strength (shear)")
    G_Ic: float = Field(gt=0, description="Mode-I fracture energy")
    G_IIc: float = Field(gt=0, description="Mode-II fracture energy")
    K_n: float = Field(gt=0, description="Normal penalty stiffness")
    K_s: float = Field(gt=0, description="Shear penalty stiffness")
    law: Literal["bilinear", "bk"] = Field(
        default="bk",
        description=(
            "Traction-separation law variant. 'bilinear' uses fixed single-mode "
            "energies; 'bk' enables the Benzeggagh-Kenane mixed-mode blend."
        ),
    )
    bk_eta: float = Field(
        default=1.0,
        gt=0,
        description=(
            "Benzeggagh-Kenane exponent (used only when law='bk'). "
            "Controls the mixity-weighted blending of G_Ic and G_IIc."
        ),
    )
    eta_visc: float = Field(
        default=0.0,
        ge=0,
        description=(
            "Duvaut-Lions viscous regularization coefficient. "
            "Default 0.0 = rate-independent (inert viscous branch)."
        ),
    )


class GTNStressNucleationConfig(BaseModel):
    """Chu-Needleman stress-controlled void nucleation (off unless present and ``enabled``).

    Adds ``B(σ̄ + p)·max(σ̄ + p − χ, 0)`` per step, ``χ`` the running maximum of ``σ̄ + p``,
    with a Gaussian ``B`` in ``σ̄ + p`` of mean ``sig_N``, deviation ``s_N`` and volume
    fraction ``f_N``. An enabled block must give all three: there is no sensible default
    width or mean in stress units. A disabled block is inert.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(
        default=True,
        description=(
            "Activate the stress-controlled nucleation mechanism.  When False "
            "the block is parsed but inert (equivalent to omitting it)."
        ),
    )
    f_N: float | None = Field(
        ge=0,
        default=None,
        description=(
            "Stress-nucleation volume fraction (total nucleable porosity, dimensionless). "
            "Required when enabled."
        ),
    )
    s_N: float | None = Field(
        gt=0,
        default=None,
        description=(
            "Standard deviation of σ̄ + p, in the material's stress unit (Pa for SI "
            "input). Required when enabled."
        ),
    )
    sig_N: float | None = Field(
        gt=0,
        default=None,
        description=(
            "Mean nucleation stress: the value of σ̄ + p at which the rate peaks, in the "
            "material's stress unit (Pa for SI input). Required when enabled."
        ),
    )

    @model_validator(mode="after")
    def _check_enabled_values(self) -> GTNStressNucleationConfig:
        if self.enabled:
            missing = [k for k in ("f_N", "s_N", "sig_N") if getattr(self, k) is None]
            if missing:
                raise ValueError(
                    f"stress_nucleation is enabled but {missing} are not set; give f_N, "
                    "and s_N and sig_N in stress units."
                )
        return self


class GTNGroupParams(BaseModel):
    """One GTN palette entry: per-group scalars for a single compiled GTN law.

    ``q1, q2, fc, ff`` are required; ``q3`` defaults to ``q1**2`` and unset Chu-Needleman keys
    to the lib defaults. ``f_N_stress`` is the stress-nucleation counterpart of ``f_N``.
    """

    model_config = ConfigDict(extra="forbid")

    q1: float = Field(gt=0, description="GTN q1 parameter")
    q2: float = Field(gt=0, description="GTN q2 parameter")
    q3: float | None = Field(
        default=None, gt=0, description="GTN q3 (defaults to q1**2 when omitted)"
    )
    fc: float = Field(ge=0, description="Critical void fraction")
    ff: float = Field(gt=0, description="Failure void fraction")
    f_N: float | None = Field(
        default=None,
        ge=0,
        description="Strain-nucleation volume fraction for this group (None=default).",
    )
    s_N: float | None = Field(
        default=None,
        gt=0,
        description="Strain-nucleation Gaussian std dev (None=default).",
    )
    eps_N: float | None = Field(
        default=None,
        ge=0,
        description="Mean (strain) nucleation strain (None=default).",
    )
    f_N_stress: float | None = Field(
        default=None,
        ge=0,
        description=(
            "Stress-nucleation volume fraction for this group (None=default / "
            "stress mechanism off).  Surfaced separately from strain f_N so the "
            "per-GP mutual-exclusion validator can attribute it to a mechanism."
        ),
    )
    sig_N: float | None = Field(
        default=None,
        gt=0,
        description="Mean (stress) nucleation stress (None=default).",
    )

    @model_validator(mode="after")
    def _check_fc_lt_ff(self) -> GTNGroupParams:
        if self.fc >= self.ff:
            raise ValueError("palette group: fc must be less than ff")
        return self


class GTNGroupAssignment(BaseModel):
    """Map mesh region IDs to a palette ``group_id``; uncovered elements get group 0."""

    model_config = ConfigDict(extra="forbid")

    group_id: int = Field(ge=0, description="Palette entry index for these regions.")
    regions: list[int] = Field(
        min_length=1, description="Mesh region IDs receiving this parameter group."
    )


class GTNParamPaletteConfig(BaseModel):
    """Per-group GTN parameter palette and region assignments.

    Absent: single group from the flat ``GTNParams``. A group is active when an assignment
    names it; group 0 is always active.
    """

    model_config = ConfigDict(extra="forbid")

    groups: list[GTNGroupParams] = Field(
        min_length=1,
        description="Ordered per-group GTN parameter entries (index = group_id).",
    )
    assignments: list[GTNGroupAssignment] = Field(
        default_factory=list,
        description=(
            "Per-region group_id assignments.  Elements not covered default to group_id=0."
        ),
    )

    @model_validator(mode="after")
    def _check_assignment_ids_in_range(self) -> GTNParamPaletteConfig:
        n = len(self.groups)
        for a in self.assignments:
            if a.group_id >= n:
                raise ValueError(
                    f"GTN palette: assignment group_id={a.group_id} is out of "
                    f"range [0, {n}) for a palette of {n} group(s)."
                )
        return self

    def active_group_ids(self) -> set[int]:
        """Palette indices some element receives (group 0 always)."""
        active = {0}
        active.update(a.group_id for a in self.assignments)
        return active


class GTNParams(BaseModel):
    """GTN damage parameters.

    ``update_flag``: ``implicit`` (Aravas return map) or ``rate_tangent`` (Peirce-Needleman).
    ``per_gp_f_N_strain`` / ``per_gp_f_N_stress`` exclude the same mechanism's ``f_N`` in an
    active palette entry. ``shear``, ``gld`` and ``eos`` are inert reserved keys.
    """

    model_config = ConfigDict(extra="forbid")

    q1: float = Field(default=1.5, description="GTN q1 parameter")
    q2: float = Field(default=1.0, description="GTN q2 parameter")
    fc: float = Field(ge=0, description="Critical void fraction")
    ff: float = Field(gt=0, description="Failure void fraction")
    f_N: float = Field(ge=0, default=0.04, description="Nucleation volume fraction")
    nucleation_strain: float = Field(ge=0, default=0.3, description="Mean nucleation strain")
    gaussian_width: float = Field(gt=0, default=0.1, description="Nucleation strain std dev")
    initial_void_fraction: float = Field(ge=0, default=0.0, description="Initial void fraction")

    update_flag: Literal["implicit", "rate_tangent"] = Field(
        default="implicit",
        description=(
            "GTN stress-update integrator.  'implicit' = Aravas backward-Euler "
            "return map (GTN_Update_Flag='Implicit'); 'rate_tangent' = "
            "Peirce-Needleman θ-method rate tangent (GTN_Update_Flag="
            "'Rate_Tangent'), the explicit-dynamic path.  Case-sensitive, "
            "lowercase.  Default 'implicit' matches the builder default and "
            "keeps the legacy demo config valid."
        ),
    )
    corrector: Literal["picard", "newton_sbar"] = Field(
        default="picard",
        description=(
            "Rate-tangent inner Φ-corrector (issue #531; ONLY effective when "
            "update_flag='rate_tangent' — the implicit return map ignores it).  "
            "'picard' = the default blended-θ Δλ-Picard.  'newton_sbar' = the "
            "opt-in faithful adaptation of the reference Fortran PHICHK σ̄-Newton "
            "drift corrector (exact Newton on the matrix flow stress σ̄, θ-free), "
            "which converges single large explicit-dynamic steps the Picard cannot "
            "close without substepping.  Case-sensitive, lowercase."
        ),
    )

    local_tol_res: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description=(
            "Residual tolerance of the local GTN return (both update_flag values): the "
            "return stops when |R1| and the yield function |Phi| (dimensionless) are below "
            "it, and plastic flow starts at Phi_trial > local_tol_res.  Omitted => the "
            "law's precision default (1e-6 in f64, 1e-4 in f32).  With "
            "physics.mechanics.tl_tangent='consistent' the assembled tangent is exact only "
            "to about this tolerance; tighten it (with local_tol_inc) for a sharper tangent "
            "at the cost of local iterations."
        ),
    )
    local_tol_inc: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description=(
            "Increment tolerance of the local GTN return: the implicit return also stops "
            "when the norm of its Newton increment (dEp, dEq; strain) is below it, and a "
            "porosity within it below 0 is taken as 0.  Omitted => the law's precision "
            "default (1e-10 in f64, 1e-7 in f32)."
        ),
    )

    stress_nucleation: GTNStressNucleationConfig | None = Field(
        default=None,
        description=(
            "Chu-Needleman stress-controlled nucleation sub-block.  Absent or "
            "disabled => strain nucleation only.  Enabled => f_N, s_N and sig_N "
            "are required (s_N, sig_N in stress units)."
        ),
    )

    palette: GTNParamPaletteConfig | None = Field(
        default=None,
        description=(
            "Optional per-group GTN parameter palette + region→group "
            "assignments.  Absent => single-group from the flat scalars above."
        ),
    )

    per_gp_f_N_strain: bool = Field(
        default=False,
        description=(
            "Opt in to per-Gauss-point STRAIN-nucleation f_N fields.  "
            "Mutually exclusive with a strain f_N set in an active palette entry."
        ),
    )
    per_gp_f_N_stress: bool = Field(
        default=False,
        description=(
            "Opt in to per-Gauss-point STRESS-nucleation f_N fields.  "
            "Mutually exclusive with a stress f_N set in an active palette entry."
        ),
    )

    # reserved extension seams (inert)
    shear: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Reserved: Nahshon-Hutchinson shear-modified GTN extension.  "
            "Inert placeholder; no runtime effect yet."
        ),
    )
    gld: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Reserved: Gologanu-Leblond-Devaux (GLD) ellipsoidal-void "
            "extension.  Inert placeholder; no runtime effect."
        ),
    )
    eos: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Reserved: porous-matrix equation-of-state coupling.  Inert "
            "placeholder; no runtime effect yet."
        ),
    )

    @model_validator(mode="after")
    def _check_fc_lt_ff(self) -> GTNParams:
        if self.fc >= self.ff:
            raise ValueError("fc must be less than ff")
        return self

    @model_validator(mode="after")
    def _check_per_gp_palette_mutual_exclusion(self) -> GTNParams:
        """Reject a per-GP ``f_N`` opt-in whose mechanism also sets ``f_N`` in an active palette entry."""
        if self.palette is None:
            return self
        active = self.palette.active_group_ids()

        def _set_in_active(field_name: str) -> bool:
            # gid < len(groups) always holds today; kept so this stays IndexError-safe
            return any(
                getattr(self.palette.groups[gid], field_name) is not None
                for gid in active
                if gid < len(self.palette.groups)
            )

        if self.per_gp_f_N_strain and _set_in_active("f_N"):
            raise ValueError(
                "per_gp_f_N_strain=True conflicts with a strain-nucleation f_N "
                "set in an active palette entry: the per-GP field and the "
                "palette f_N both control the SAME strain-nucleation intensity "
                "(double control). Set f_N in the palette OR opt in per-GP, not both."
            )
        if self.per_gp_f_N_stress and _set_in_active("f_N_stress"):
            raise ValueError(
                "per_gp_f_N_stress=True conflicts with a stress-nucleation "
                "f_N (f_N_stress) set in an active palette entry: the per-GP "
                "field and the palette f_N_stress both control the SAME "
                "stress-nucleation intensity (double control). Set f_N_stress "
                "in the palette OR opt in per-GP, not both."
            )
        return self


class PhysicalParams(BaseModel):
    """Material physical properties: density, specific heat, Taylor-Quinney factor.

    The single source of truth; ``Elastic.rho``, ``EOS.rho0``, ``Thermal.specific_heat`` and
    ``Thermal.QT_factor`` are mirrors reconciled by ``MaterialConfig``. All fields are optional
    here; ``SimConfig`` decides requiredness from the analysis. ``cp`` and ``taylor_quinney``
    need no ``Thermal`` block (adiabatic heating).
    """

    model_config = ConfigDict(extra="forbid")

    rho: float | None = Field(default=None, gt=0, description="Density [kg/m³]")
    cp: float | None = Field(default=None, gt=0, description="Specific heat capacity [J/(kg·K)]")
    taylor_quinney: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description=(
            "Taylor-Quinney factor: fraction of plastic work converted to heat "
            "(dimensionless, 0..1)."
        ),
    )

    @field_validator("rho")
    @classmethod
    def _rho_must_be_finite(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("rho must be finite")
        return value


class ConductivityTable(BaseModel):
    """Positive conductivity values at increasing Kelvin breakpoints."""

    model_config = ConfigDict(extra="forbid")

    T: list[Annotated[float, Field(gt=0.0, allow_inf_nan=False)]] = Field(
        min_length=2, max_length=32
    )
    values: list[Annotated[float, Field(gt=0.0, allow_inf_nan=False)]] = Field(
        min_length=2, max_length=32
    )

    @model_validator(mode="after")
    def _validate_pairs(self) -> ConductivityTable:
        if len(self.T) != len(self.values):
            raise ValueError("Conductivity table temperatures and values must have the same length")
        if any(right <= left for left, right in zip(self.T[:-1], self.T[1:], strict=True)):
            raise ValueError("Conductivity table temperatures must be strictly increasing")
        return self


#: A float that must be finite (no NaN or infinity).
_FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]


class ThermalMaterialParams(BaseModel):
    """Thermal material parameters."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(
        default=True,
        description="Participate in the globally enabled thermal PDE on this material's domains.",
    )
    initial_temperature: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description=(
            "Initial temperature [K] on domains owned by this material. Active Fourier "
            "domains contribute to a heat-capacity weighted continuous nodal field. "
            "Inactive domains retain this value at their Gauss points."
        ),
    )
    thermal_expansion: float = Field(
        default=0.0,
        allow_inf_nan=False,
        description=(
            "Isotropic thermal expansion coefficient alpha [1/K]; negative values (thermal "
            "contraction on heating) are allowed. The mechanics reads it only with "
            "physics.mechanics.eigenstrains: [thermal]; without that switch it has no "
            "mechanical effect (tifem passes no temperature increment to a return map or an "
            "EOS), and the build warns when it is nonzero with the thermal PDE enabled."
        ),
    )
    thermal_expansion_principal: tuple[_FiniteFloat, _FiniteFloat, _FiniteFloat] | None = Field(
        default=None,
        description=(
            "Orthotropic thermal expansion: principal coefficients (alpha_1, alpha_2, alpha_3) "
            "[1/K] along the material axes of the card's orientation; each may be negative. "
            "Exclusive with a nonzero thermal_expansion; needs "
            "physics.mechanics.eigenstrains: [thermal]."
        ),
    )
    stress_free_temperature: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description=(
            "Temperature [K] at which the thermal eigenstrain vanishes. No default: required "
            "on every card with nonzero expansion when physics.mechanics.eigenstrains lists "
            "'thermal'. Not the Johnson-Cook / Voce T_ref (the thermal-softening reference)."
        ),
    )
    specific_heat: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Specific heat capacity [J/(kg·K)]. WRITE-ONLY MIRROR of "
            "``Physical.cp``. There is deliberately **no** default: a silent "
            "460.0 here was one of four disagreeing defaults for the same "
            "quantity (ticonstit uses 0.0 and 500.0 elsewhere)."
        ),
    )
    QT_factor: float = Field(ge=0, le=1, default=0.9)
    conductivity: Annotated[float, Field(gt=0)] | ConductivityTable | None = None
    tau_relaxation: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Maxwell-Cattaneo-Vernotte thermal relaxation time [s]. None means "
            "classical Fourier conduction (infinite signal speed). Required on "
            "every material with a Thermal block when "
            "solver.thermal.type='implicit_mcv'."
        ),
    )

    @model_serializer(mode="wrap")
    def _serialize_thermal_inputs(
        self, handler: SerializerFunctionWrapHandler, info: SerializationInfo
    ):
        """Omit unset initialization inputs and undeclared defaults. See lesson L20261111-xny4."""
        payload = handler(self)
        for name in (
            "initial_temperature",
            "thermal_expansion_principal",
            "stress_free_temperature",
        ):
            if getattr(self, name) is None:
                payload.pop(name, None)
        if (
            info.mode == "json"
            and "QT_factor" not in self.model_fields_set
            and self.QT_factor == type(self).model_fields["QT_factor"].default
        ):
            payload.pop("QT_factor", None)
        return payload


class PFDriveParams(BaseModel):
    """Driving force of one PF driver: ``H = max(H_old, e psi_e + p f W_p)`` (Zhang 2023 §3.2).

    ``None`` fields resolve per driver in ``ticonstit.PFF.pf_drive.resolve_pf_drive_spec``:
    with plasticity, shear (asb) defaults to ``elastic=False, plastic=True`` and spall to
    ``elastic=True, plastic=False``; without plasticity both are elastic-only. The spall plastic
    term needs pressure-dependent plasticity (GTN). ``eos_energy`` is spall-only and needs an EOS;
    it defaults to ``full`` with plasticity (every tifem EOS material has a Plastic block), else
    ``cold``.
    """

    model_config = ConfigDict(extra="forbid")

    elastic: bool | None = Field(
        default=None,
        description=(
            "Include the elastic energy (shear: s':s'/(4 mu) of the effective stress; spall: "
            "tensile volumetric). Default: shear false, spall true (true without plasticity)."
        ),
    )
    plastic: bool | None = Field(
        default=None,
        description=(
            "Include the accumulated plastic work (shear: deviatoric int s_eff:d eps_p; spall: "
            "tensile volumetric, pressure-dependent plasticity only). Default: shear true, "
            "spall false (false without plasticity)."
        ),
    )
    plastic_work: Literal["stored", "full"] = Field(
        default="stored",
        description=(
            "Plastic-work fraction fed to the drive: 'stored' = (1 - taylor_quinney) W_p "
            "(= W_p without a Taylor-Quinney factor), 'full' = W_p."
        ),
    )
    eos_energy: Literal["cold", "full"] | None = Field(
        default=None,
        description=(
            "Spall elastic term with an EOS: 'full' (default with plasticity) = Zhang 2023 "
            "eq. 19 path integral -int H(-p) p d ln J of the full Mie-Grueneisen pressure; "
            "'cold' (default without plasticity) = K_vol (ln J + 1/J - 1) with the "
            "calibration's K_vol, which reads the thermal dilatation of plastic heating as "
            "tension."
        ),
    )


_PF_DERIVED_COEFFICIENTS = frozenset({"m", "a1", "a2", "a3", "c_alpha"})
_PF_ZHANG_ONLY_FIELDS = ("Gf", "b", "volumetric_tangent")
# Geometric crack function alpha(d) = xi d + (1 - xi) d^2 fixed by each preset.
_PF_PRESET_XI = {"at2_miehe": 0.0, "wu_pfczm": 2.0, "zhang_spall_pfczm": 2.0}


def _canonical_missing_coefficients(params: BaseModel) -> list[str]:
    """``xi``, ``a1``, ``a2`` a canonical card leaves unset (``xi`` has a field default, so it
    counts as set only when given)."""
    missing = [] if "xi" in params.model_fields_set else ["xi"]
    return missing + [name for name in ("a1", "a2") if getattr(params, name) is None]


class PFParams(BaseModel):
    """Phase-field fracture parameters for one damage mechanism.

    ``model`` selects how ``ticonstit.PFF.normalize_pf_params`` builds the ``UniPF_Frac``
    coefficients: ``canonical`` passes ``Gc``, ``ell`` and the raw ``xi``, ``m``, ``a1``-``a3``,
    ``c_alpha`` through and selects no law, so ``xi``, ``a1`` and ``a2`` must be given (``m = 2``,
    ``a3 = 0`` are defaulted); ``at2_miehe`` (``Gc``, ``ell``) is AT2 with ``(1 - d)^2``;
    ``wu_pfczm`` (``Gc``, ``ell``, ``ft``, ``softening``) is Wu's PF-CZM calibrated with the
    material's Young's modulus; ``zhang_spall_pfczm`` (``Gf``, ``ft``, ``b``) is the Zhang 2023
    spall PF-CZM calibrated with the volumetric modulus. A preset fixes ``xi`` and derives
    ``m``, ``a1``-``a3`` and ``c_alpha``, so setting any of them with a preset is an error
    (the normaliser would overwrite them silently). ``xi`` is one of {0, 1, 2}.
    """

    model_config = ConfigDict(extra="forbid")

    model: Literal["canonical", "at2_miehe", "wu_pfczm", "zhang_spall_pfczm"] = Field(
        default="canonical",
        description=(
            "Parameter normalization preset. 'canonical' passes the low-level UniPF_Frac "
            "coefficients through and selects no law: xi, a1 and a2 are required (m=2, a3=0 "
            "defaulted; (m, a1, a2, a3) = (2, 2, -0.5, 0) is omega=(1-d)^2); 'at2_miehe' is AT2 (xi=0, omega=(1-d)^2, c_alpha=2) from {Gc, ell}; "
            "'wu_pfczm' is Wu's PF-CZM (xi=2, a1=4 E Gc/(pi ell ft^2), c_alpha=pi) from "
            "{Gc, ell, ft, softening} and the isotropic Elastic E; 'zhang_spall_pfczm' expects "
            "the spall parameters {Gf, ft, b}."
        ),
    )

    Gc: float | None = Field(default=None, gt=0, description="Critical energy release rate")
    ell: float | None = Field(default=None, gt=0, description="Length scale parameter")
    kappa: float = Field(ge=0, default=1e-8, description="Residual stiffness")
    xi: float = Field(
        ge=0,
        le=2,
        default=1.0,
        description=(
            "Geometric crack function alpha = xi d + (1 - xi) d^2: 0 = AT2, 1 = AT1, "
            "2 = PF-CZM. Only {0, 1, 2}; required with model='canonical', fixed by the presets."
        ),
    )
    softening: Literal["linear", "exponential", "cornelissen"] | None = Field(
        default=None,
        description=("Softening law of model='wu_pfczm' (absent = 'linear'); sets (m, a2, a3)."),
    )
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
            "Stored with the phase-field coefficients; no solver applies it as a viscous "
            "regularization. Its only effect is route admission: a canonical AT2 spall card "
            "counts as plain AT2 only with eta_d = 0, which the grouped and partial spall "
            "history routes require (results are not changed). For damage viscosity use "
            "physics.damage.pf_viscosity."
        ),
    )
    c_alpha: float = Field(
        ge=0,
        default=0.0,
        description="Normalization constant (0 = auto-computed by UniPF_Frac)",
    )

    # model="zhang_spall_pfczm" (ft is shared with model="wu_pfczm")
    Gf: float | None = Field(default=None, gt=0, description="Fracture energy for spall")
    ft: float | None = Field(
        default=None,
        gt=0,
        description="Tensile strength (model='wu_pfczm' or 'zhang_spall_pfczm')",
    )
    b: float | None = Field(default=None, gt=0, description="Phase-field length scale (Zhang)")
    volumetric_tangent: Literal["elastic_bulk", "eos"] | None = Field(
        default=None,
        description="Source of volumetric tangent for Zhang spall model",
    )
    drive: PFDriveParams | None = Field(
        default=None,
        description="Driving-force composition of this driver (absent = per-driver defaults).",
    )
    dev_degradation_beta: float | None = Field(
        default=None,
        gt=0,
        json_schema_extra=experimental_field(),
        description=(
            "EXPERIMENTAL, modal_amor only: the traceless modes are degraded by "
            "g_dev = kappa + (1 - kappa) omega^beta from the same phase field (absent = 1, one "
            "degradation function). Requires pf_type and mechanical_degradation 'modal_amor'."
        ),
    )

    @field_validator("dev_degradation_beta")
    @classmethod
    def _warn_extreme_dev_degradation_beta(cls, value: float | None) -> float | None:
        """Accept any positive beta, but warn outside [0.25, 4] (nearly inert or nearly a step)."""
        if value is not None and not 0.25 <= value <= 4.0:
            warnings.warn(
                f"PFParams.dev_degradation_beta={value!r} is far outside [0.25, 4.0]; "
                "omega(phi)**beta is then nearly inert or nearly a step function.",
                UserWarning,
                stacklevel=2,
            )
        return value

    @field_validator("xi")
    @classmethod
    def _validate_supported_xi(cls, value: float) -> float:
        """Accept only the three crack-function families the kernels are verified for."""
        if value not in (0.0, 1.0, 2.0):
            raise ValueError(f"PFParams.xi must be one of {{0, 1, 2}}; got {value!r}")
        return value

    @model_serializer(mode="wrap")
    def _omit_derived_coefficients(self, handler: SerializerFunctionWrapHandler):
        """Drop the coefficients a preset derives, so a dumped preset card parses again."""
        data = handler(self)
        if self.model != "canonical" and isinstance(data, dict):
            for name in _PF_DERIVED_COEFFICIENTS:
                data.pop(name, None)
        return data

    @model_validator(mode="after")
    def _validate_model_fields(self) -> PFParams:
        """Enforce the fields each model requires, accepts and derives."""
        if self.model == "canonical":
            missing = _canonical_missing_coefficients(self)
            if missing:
                from ticonstit.PFF.normalize_pf_params import canonical_coefficients_message

                raise ValueError(
                    canonical_coefficients_message(missing, presets=tuple(_PF_PRESET_XI))
                )
        if self.model != "canonical":
            conflicts = self.model_fields_set.intersection(_PF_DERIVED_COEFFICIENTS)
            if conflicts:
                raise ValueError(
                    f"model='{self.model}' derives its low-level coefficients; remove: "
                    + ", ".join(sorted(conflicts))
                )
            xi = _PF_PRESET_XI[self.model]
            if "xi" not in self.model_fields_set:
                self.xi = xi
            elif self.xi != xi:
                raise ValueError(f"model='{self.model}' requires xi={xi:g}; got xi={self.xi!r}")
        if self.softening is not None and self.model != "wu_pfczm":
            raise ValueError("PFParams.softening requires model='wu_pfczm'")
        if self.model in ("canonical", "at2_miehe", "wu_pfczm"):
            missing = [name for name in ("Gc", "ell") if getattr(self, name) is None]
            if self.model == "wu_pfczm" and self.ft is None:
                missing.append("ft")
            if missing:
                raise ValueError(f"model='{self.model}' requires: {', '.join(missing)}")
            if self.ft is not None and self.model != "wu_pfczm":
                raise ValueError(
                    f"PFParams.ft requires model='wu_pfczm' or 'zhang_spall_pfczm'; got "
                    f"model='{self.model}'"
                )
            if self.model != "canonical":
                zhang = [name for name in _PF_ZHANG_ONLY_FIELDS if getattr(self, name) is not None]
                if zhang:
                    raise ValueError(
                        f"model='{self.model}' does not read {', '.join(zhang)} "
                        "(model='zhang_spall_pfczm' only)"
                    )
        elif self.model == "zhang_spall_pfczm":
            missing = []
            if self.Gf is None:
                missing.append("Gf")
            if self.ft is None:
                missing.append("ft")
            if self.b is None:
                missing.append("b")
            if missing:
                raise ValueError(f"model='zhang_spall_pfczm' requires: {', '.join(missing)}")
        return self


class CoupledPFParams(BaseModel):
    """Phase-field parameters for coupled ASB + SPALL dual damage."""

    model_config = ConfigDict(extra="forbid")

    asb: PFParams
    spall: PFParams


class PFModelParams(BaseModel):
    """Phase-field model: ``params`` is ``PFParams``, or ``CoupledPFParams`` (asb + spall) for ``pf_type="coupled"``.

    ``pf_type`` selects the drive: ``asb`` deviatoric, ``spall`` tensile volumetric, ``spectral``
    Miehe ``psi+``, ``modal_amor`` the stiffness-eigenmode split (Amor on an isotropic
    stiffness), ``coupled`` two damage fields. ``mechanical_degradation`` selects what the
    damage degrades: ``isotropic`` (``g C``), ``spectral`` (Miehe ``g sigma+ + sigma-``) or
    ``modal_amor``. ``modal_amor`` is a matched pair (both or neither), so the drive and the
    stress come from one decomposition and ``sigma = d psi / d eps`` holds; tifft's
    ``allow_split_mismatch`` escape is not offered. The split values are experimental and
    implemented on the quasi-static small-strain degraded-elastic route only.
    """

    model_config = ConfigDict(extra="forbid")

    pf_type: Literal["asb", "spall", "coupled", "spectral", "modal_amor"] = Field(
        default="asb", json_schema_extra=experimental_values(*_EXPERIMENTAL_SPLIT_VALUES)
    )
    mechanical_degradation: Literal["isotropic", "spectral", "modal_amor"] = Field(
        default="isotropic",
        json_schema_extra=experimental_values(*_EXPERIMENTAL_SPLIT_VALUES),
        description=(
            "EXPERIMENTAL for 'spectral' / 'modal_amor': the tension/compression split of this "
            "material's small-strain stress and tangent. 'modal_amor' must be paired with "
            "pf_type='modal_amor'."
        ),
    )
    params: PFParams | CoupledPFParams | None = None
    explicit_time_viscosity: float | None = Field(
        default=None,
        gt=0.0,
        allow_inf_nan=False,
        strict=True,
        description=(
            "Owner time viscosity [s] for grouped non-EOS explicit spall. "
            "Omit or use null to inherit physics.damage.pf_viscosity."
        ),
    )
    # How spall damage reaches the deviatoric stress and yield (ticonstit DEVIATORIC_SPALL_CLOSURES):
    # "mean_stress_unilateral" degrades them by the spall factor while the trial mean stress is
    # tensile and restores them fully under a compressive one (not the Amor split; the former name
    # "amor_tension" is a deprecated alias); "none" leaves them to the ASB factor only. Both act in
    # the plastic / GTN return maps only; the schema refuses them on the degraded-elastic route.
    # "crack_normal" is EXPERIMENTAL (opt-in, not calibrated): the volumetric split is replaced by
    # a fixed smeared crack whose open faces lose (1 - wt) of their normal traction only
    # (ticonstit degrade_stress_crack_normal). Explicit-dynamics phase field
    # (MechanicalVPFIntegrator) only, without hourglass control or an EOS; the operator factory
    # refuses the other routes.
    deviatoric_spall_closure: Literal["mean_stress_unilateral", "none", "crack_normal"] = Field(
        default="none", json_schema_extra=experimental_values("crack_normal")
    )

    @field_validator("deviatoric_spall_closure", mode="before")
    @classmethod
    def _rename_deprecated_closure(cls, value: Any) -> Any:
        """Accept the deprecated ``amor_tension`` and store ``mean_stress_unilateral``."""
        if value == "amor_tension":
            warnings.warn(
                "PF_model.deviatoric_spall_closure='amor_tension' is deprecated; use "
                "'mean_stress_unilateral' (same behaviour; it is not the Amor split).",
                DeprecationWarning,
                stacklevel=2,
            )
            return "mean_stress_unilateral"
        return value

    @model_serializer(mode="wrap")
    def _serialize_phase_inputs(self, handler: SerializerFunctionWrapHandler):
        payload = handler(self)
        if self.explicit_time_viscosity is None:
            payload.pop("explicit_time_viscosity", None)
        return payload

    @model_validator(mode="after")
    def _check_coupled_params(self) -> PFModelParams:
        """Coupled PFF requires CoupledPFParams with asb + spall."""
        if self.explicit_time_viscosity is not None and self.pf_type != "spall":
            raise ValueError("explicit_time_viscosity requires pf_type='spall'")
        if self.mechanical_degradation != "isotropic" and self.pf_type == "coupled":
            raise ValueError(
                f"mechanical_degradation='{self.mechanical_degradation}' requires one "
                "phase-field damage variable; pf_type='coupled' carries distinct ASB and spall "
                "damage."
            )
        if self.pf_type == "coupled" and self.params is not None:
            if not isinstance(self.params, CoupledPFParams):
                raise ValueError(
                    "pf_type='coupled' requires params with 'asb' and 'spall' sub-sections"
                )
        elif self.params is not None:
            if isinstance(self.params, CoupledPFParams):
                raise ValueError(
                    f"pf_type='{self.pf_type}' requires flat PFParams (Gc, ell, ...), "
                    "not coupled params"
                )
        return self

    @model_validator(mode="after")
    def _check_split_pairing(self) -> PFModelParams:
        """``modal_amor`` is a matched pair; ``dev_degradation_beta`` needs it; splits take no drive."""
        drive = self.pf_type == "modal_amor"
        mechanics = self.mechanical_degradation == "modal_amor"
        if drive != mechanics:
            selected = "pf_type='modal_amor'" if drive else "mechanical_degradation='modal_amor'"
            missing = "mechanical_degradation" if drive else "pf_type"
            raise ValueError(
                f"{selected} requires the matched pair: set {missing}='modal_amor' too. The "
                "modal-Amor drive and stress must read one stiffness decomposition, or "
                "sigma = d psi / d eps is violated "
                f"(pf_type={self.pf_type!r}, mechanical_degradation="
                f"{self.mechanical_degradation!r})."
            )
        params = self.params
        if isinstance(params, PFParams):
            if params.dev_degradation_beta not in (None, 1.0) and not drive:
                raise ValueError(
                    f"params.dev_degradation_beta={params.dev_degradation_beta!r} requires "
                    "pf_type and mechanical_degradation 'modal_amor': only the modal-Amor split "
                    "separates the traceful and traceless modes."
                )
            if self.pf_type in _EXPERIMENTAL_SPLIT_VALUES and params.drive is not None:
                raise ValueError(
                    f"pf_type='{self.pf_type}' takes no drive block (asb / spall / coupled only)"
                )
        elif isinstance(params, CoupledPFParams):
            for name in ("asb", "spall"):
                if getattr(params, name).dev_degradation_beta not in (None, 1.0):
                    raise ValueError(
                        f"params.{name}.dev_degradation_beta requires pf_type='modal_amor'"
                    )
        return self


class OrientationEntryAxisAngle(BaseModel):
    """Rotation specified as axis + angle (radians)."""

    model_config = ConfigDict(extra="forbid")

    input_form: Literal["axis_angle"] = "axis_angle"
    axis: list[float] = Field(min_length=3, max_length=3)
    angle: float

    def to_R(self) -> np.ndarray:
        """Return a validated (3,3) rotation matrix."""
        from ticonstit.orientation import R_from_axis_angle

        return R_from_axis_angle(self.axis, self.angle)


class OrientationEntryQuaternion(BaseModel):
    """Rotation specified as a Hamilton quaternion (w, x, y, z)."""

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


class OrientationRegionAssignment(BaseModel):
    """Assigns an orientation palette index to a set of mesh regions."""

    model_config = ConfigDict(extra="forbid")

    orient_id: int = Field(
        ge=0,
        description="0-based index into the palette (OrientationConfig.palette).",
    )
    regions: list[int] = Field(
        min_length=1,
        description="Mesh region IDs that receive this orientation.",
    )


class OrientationConfig(BaseModel):
    """Orientation palette plus region assignments for anisotropic materials.

    Palette entries become validated 3×3 rotations at load time (degenerate input raises).
    Unassigned elements get orient_id 0, so entry 0 should be the identity when mixing
    oriented and isotropic regions. Absent: a single identity rotation.
    """

    model_config = ConfigDict(extra="forbid")

    palette: list[OrientationEntry] = Field(
        min_length=1,
        description=(
            "Ordered list of orientation entries.  Each entry is validated and "
            "converted to a proper (3,3) rotation matrix at parse time."
        ),
    )
    assignments: list[OrientationRegionAssignment] = Field(
        default_factory=list,
        description=(
            "Per-region orient_id assignments.  Elements not covered by any "
            "entry default to orient_id=0."
        ),
    )

    # validated rotations, filled by the validator below (not a pydantic field)
    _R_matrices: list[np.ndarray] = []

    @model_validator(mode="after")
    def _build_and_validate_palette(self) -> OrientationConfig:
        """Convert each palette entry to a validated rotation and range-check the assignments."""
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


class CriterionConfig(BaseModel):
    """Optional yield-criterion selector for an EVP material.

    ``model`` is a lowercase ticonstit criterion name; ``params`` is passed through opaque.
    Absent: the J2 default. Never affects material-family routing.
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
    """Optional EVP behaviour-brick selector.

    ``model`` is a registered ``EVPBehaviour_v1`` name (PascalCase, e.g. ``J2RadialReturn``);
    ``options`` are validated by ticonstit's behaviour factory at build time. Absent: the
    criterion-compatible default. Never affects material-family routing.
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


def _declared_on(block: BaseModel, attr: str) -> bool:
    """True iff ``attr`` was declared on ``block`` rather than defaulted (a default is not a statement)."""
    return attr in block.model_fields_set and getattr(block, attr) is not None


#: Extra sentence appended to a reconciliation error for a mirror whose strict equality
#: forecloses a modelling case (``EOS.rho0``: no pre-compressed initial state).
_MIRROR_NOTES: dict[str, str] = {
    "EOS.rho0": (
        " EOS.rho0 is strictly derived from the material density: a pre-compressed "
        "initial state (rho != rho0) is not modelled."
    ),
}


def _mirror_note(*labels: str) -> str:
    """Return the note for the first of ``labels`` that has one, else ``""``."""
    for label in labels:
        note = _MIRROR_NOTES.get(label)
        if note is not None:
            return note
    return ""


class MaterialConfig(BaseModel):
    """Single material definition."""

    model_config = ConfigDict(extra="forbid")

    id: int = Field(ge=0)
    regions: list[int] = Field(min_length=1)
    type: str = Field(description="Material model name (e.g., JohnsonCook, Elastic)")
    # declared first: the GUI renders fields in declaration order
    Physical: PhysicalParams | None = None
    Elastic: ElasticConfig | None = None
    Plastic: PlasticParams | GeneratedPlasticParams | None = None
    HyperElastic: HyperElasticParams | None = None
    Thermal: ThermalMaterialParams | None = None
    PF_model: PFModelParams | None = None
    GTN: GTNParams | None = None
    EOS: EOSParams | None = None
    Cohesive: CohesiveParams | None = None

    # Optional Behaviour / Criterion overrides, resolved and checked by ticonstit at build time;
    # absent = J2 default. Never part of material-family routing.
    Behaviour: BehaviourConfig | None = None
    Criterion: CriterionConfig | None = None

    # Local orientation palette; None = identity.
    orientation: OrientationConfig | None = Field(
        default=None,
        description=(
            "Optional local material orientation: a palette of rotation matrices "
            "(one per distinct orientation) plus a per-region orient_id assignment. "
            "When absent the identity rotation is used (isotropic no-op path)."
        ),
    )

    # Per-element yield scatter: R(peeq) and its tangent scaled by clip(1 + std * z_e, lo, hi),
    # z_e ~ N(0, 1) from a seeded RNG. std = 0 allocates nothing. Plastic materials only.
    yield_scatter_std: float = Field(
        default=0.0,
        ge=0.0,
        description=(
            "Std-dev of the per-element relative yield-strength scatter "
            "(dimensionless fraction of the base yield). 0.0 = no scatter "
            "(default, byte-identical to the unscattered path). The per-element "
            "multiplier is clip(1 + std*z, 0.05, 3.0) with z~N(0,1)."
        ),
    )
    yield_scatter_halfwidth: float = Field(
        default=0.0,
        ge=0.0,
        lt=1.0,
        description=(
            "Half-width w of a UNIFORM per-element yield multiplier U[1 - w, 1 + w] "
            "(Zhang et al. 2023 sec. 4.1: w = 0.2). 0.0 = off; exclusive with "
            "yield_scatter_std."
        ),
    )
    yield_scatter_seed: int | None = Field(
        default=None,
        description=(
            "Seed for the numpy RNG that draws the per-element yield scatter. "
            "A fixed seed makes the scatter field bit-reproducible across runs "
            "(same seed -> identical field). Ignored when no scatter is set."
        ),
    )

    @model_validator(mode="after")
    def _check_yield_scatter_requires_plastic(self) -> MaterialConfig:
        """Yield scatter only makes sense for a plastic material; normal and uniform are exclusive."""
        if self.yield_scatter_std > 0.0 and self.yield_scatter_halfwidth > 0.0:
            raise ValueError("set yield_scatter_std (normal) or yield_scatter_halfwidth, not both")
        if (self.yield_scatter_std > 0.0 or self.yield_scatter_halfwidth > 0.0) and (
            self.Plastic is None
        ):
            raise ValueError(
                "yield_scatter_std > 0 requires a Plastic model "
                "(yield scatter scales the plastic yield surface)."
            )
        return self

    @model_validator(mode="before")
    @classmethod
    def _default_hyperelastic_model(cls, data: Any) -> Any:
        """Default a missing ``model``: ``Elastic`` -> ``"isotropic"``, ``HyperElastic`` -> ``"neo_hookean"``."""
        if isinstance(data, dict):
            el = data.get("Elastic")
            if isinstance(el, dict) and "model" not in el:
                data = {**data, "Elastic": {**el, "model": "isotropic"}}
            he = data.get("HyperElastic")
            if isinstance(he, dict) and "model" not in he:
                data = {**data, "HyperElastic": {**he, "model": "neo_hookean"}}
        return data

    @model_validator(mode="before")
    @classmethod
    def _route_generated_plastic(cls, data: Any) -> Any:
        """Read a ``Plastic`` mapping as the parameters of the generated law named by ``type``.

        Applies when ``type`` is neither a typed plasticity law nor ``Elastic`` and the card
        has no ``HyperElastic``/``Cohesive`` block (those keep their own exclusivity errors).
        The parameters are checked here, so a bad card reports the law's own error rather
        than one error per ``Plastic`` class; ``law`` is then filled in from ``type``.
        """
        if not isinstance(data, dict):
            return data
        law = data.get("type")
        plastic = data.get("Plastic")
        if (
            not isinstance(law, str)
            or law in TYPED_PLASTIC_TYPES
            or law == "Elastic"
            or not isinstance(plastic, dict)
            or data.get("HyperElastic") is not None
            or data.get("Cohesive") is not None
        ):
            return data
        params = dict(plastic)
        named = params.pop("law", law)
        if named != law:
            raise ValueError(f"Plastic.law={named!r} must equal the material type={law!r}.")
        _generated_law_parameters(law, params)
        return {**data, "Plastic": {"law": law, **params}}

    @model_validator(mode="after")
    def _check_hyperelastic_exclusive(self) -> MaterialConfig:
        """HyperElastic and Plastic are mutually exclusive."""
        if self.HyperElastic is not None and self.Plastic is not None:
            raise ValueError(
                "HyperElastic and Plastic cannot both be set on the same material. "
                "HyperElastic defines a purely elastic (nonlinear) material."
            )
        return self

    @model_validator(mode="after")
    def _check_eos_requires_plastic(self) -> MaterialConfig:
        """EOS only makes sense with a plasticity model."""
        if self.EOS is not None and self.Plastic is None:
            raise ValueError("EOS requires a Plastic model (e.g., JohnsonCook).")
        return self

    @model_validator(mode="after")
    def _check_pf_drive(self) -> MaterialConfig:
        """Resolve the PF ``drive`` blocks; the rules raise on an inconsistent combination."""
        if self.PF_model is None or self.PF_model.params is None:
            return self
        from tifem.Sim_managers.config.predicates import material_pf_drive_specs

        try:
            material_pf_drive_specs(self)
        except ValueError as exc:
            raise ValueError(f"material id={self.id}: PF_model {exc}") from None
        return self

    @model_validator(mode="after")
    def _check_wu_pfczm_modulus(self) -> MaterialConfig:
        """``model='wu_pfczm'`` calibrates ``a1 = 4 E Gc/(pi ell ft^2)`` with a scalar E.

        Only an isotropic ``Elastic`` block carries one; an anisotropic or field stiffness has
        no single E, so the calibration would be undefined.
        """
        if self.PF_model is None or self.PF_model.params is None:
            return self
        params = self.PF_model.params
        blocks = [params.asb, params.spall] if isinstance(params, CoupledPFParams) else [params]
        if not any(block.model == "wu_pfczm" for block in blocks):
            return self
        if not isinstance(self.Elastic, ElasticParams):
            kind = getattr(self.Elastic, "model", None) if self.Elastic is not None else None
            raise ValueError(
                f"material id={self.id}: PF_model model='wu_pfczm' needs the scalar Young's "
                "modulus of an isotropic Elastic block for a1 = 4 E Gc/(pi ell ft^2); got "
                + (f"Elastic.model='{kind}'" if kind else "no Elastic block")
                + ". Use model='canonical' with a hand-calibrated a1 instead."
            )
        return self

    @model_validator(mode="after")
    def _check_cohesive_exclusive(self) -> MaterialConfig:
        """Cohesive is mutually exclusive with Elastic, Plastic, and EOS."""
        if self.Cohesive is not None:
            conflicts = []
            if self.Elastic is not None:
                conflicts.append("Elastic")
            if self.Plastic is not None:
                conflicts.append("Plastic")
            if self.EOS is not None:
                conflicts.append("EOS")
            if conflicts:
                raise ValueError(
                    f"Cohesive cannot be combined with {', '.join(conflicts)} on the "
                    "same material. A cohesive material is a standalone traction-"
                    "separation law with no bulk constitutive model."
                )
        return self

    # Declared last so a structurally invalid material reports its structural error first.

    #: Mirrors of PhysicalParams as (physical field, owning block, mirror attr). A mirror
    #: participates only when its block exists; a block is never created to hold one.
    _PHYSICAL_MIRRORS: ClassVar[tuple[tuple[str, str, str], ...]] = (
        ("rho", "Elastic", "rho"),
        ("rho", "EOS", "rho0"),
        ("cp", "Thermal", "specific_heat"),
        ("taylor_quinney", "Thermal", "QT_factor"),
    )

    @model_validator(mode="after")
    def _reconcile_physical_properties(self) -> MaterialConfig:
        """Reconcile ``Physical`` with its mirrors, with no precedence rule.

        Mirrors only: they must agree and seed ``Physical``. ``Physical`` only: copied into
        absent mirrors of existing blocks. Both: must agree, else raise. Neither: no-op.
        Only declared (not defaulted) mirrors count. Runs ``after`` so model-instance
        construction is reconciled too; equality is ``isclose(rel_tol=1e-12)``.
        """
        live = [
            (field, block_name, mirror_attr, block)
            for field, block_name, mirror_attr in self._PHYSICAL_MIRRORS
            if (block := getattr(self, block_name)) is not None
        ]

        resolved: dict[str, float] = {}
        for field in ("rho", "cp", "taylor_quinney"):
            present = [
                (f"{block_name}.{mirror_attr}", getattr(block, mirror_attr))
                for _f, block_name, mirror_attr, block in live
                if _f == field and _declared_on(block, mirror_attr)
            ]
            for label, value in present[1:]:
                ref_label, ref_value = present[0]
                if not math.isclose(value, ref_value, rel_tol=1e-12, abs_tol=0.0):
                    raise ValueError(
                        f"material id={self.id}: {ref_label}={ref_value!r} and "
                        f"{label}={value!r} disagree. They are both mirrors of the "
                        f"same physical quantity ({field}) and must be equal; set "
                        f"Physical.{field} once instead of repeating the value."
                        + _mirror_note(ref_label, label)
                    )

            declared = None if self.Physical is None else getattr(self.Physical, field)
            if declared is None:
                if present:
                    resolved[field] = present[0][1]
                continue

            for label, value in present:
                if not math.isclose(value, declared, rel_tol=1e-12, abs_tol=0.0):
                    raise ValueError(
                        f"material id={self.id}: Physical.{field}={declared!r} "
                        f"disagrees with {label}={value!r}. Physical is the single "
                        f"source of truth and {label} is a write-only mirror of it; "
                        f"there is no precedence, so this must be corrected in the "
                        f"config — delete {label} or make the two agree." + _mirror_note(label)
                    )
            resolved[field] = declared

        # seed Physical from the mirrors
        if resolved:
            if self.Physical is None:
                self.Physical = PhysicalParams(**resolved)
            else:
                for field, value in resolved.items():
                    if getattr(self.Physical, field) is None:
                        setattr(self.Physical, field, value)

            # fill absent mirrors only inside existing blocks
            for field, _block_name, mirror_attr, block in live:
                if field in resolved and not _declared_on(block, mirror_attr):
                    setattr(block, mirror_attr, resolved[field])

        if self.Elastic is not None and self.Elastic.rho is None:
            raise ValueError(
                f"material id={self.id}: Elastic block present but no density from "
                f"any source (Physical.rho and Elastic.rho are both unset). Every "
                f"material with a bulk elastic model needs a density."
            )
        if self.EOS is not None and self.EOS.rho0 is None:
            raise ValueError(
                f"material id={self.id}: EOS block present but no reference density "
                f"from any source (Physical.rho and EOS.rho0 are both unset). "
                f"Leaving it unset is not neutral: the value is dropped from the "
                f"material dump and the equation of state silently falls back to "
                f"1000.0 kg/m³ — water."
            )
        return self

    @model_validator(mode="after")
    def _check_generated_plastic_card(self) -> MaterialConfig:
        """Keep a generated-law card to the blocks its tests cover.

        A generated law runs on the J2 return map with an isotropic ``Elastic`` block,
        Taylor-Quinney heating included. Damage, EOS, overrides, orientation and yield scatter
        are refused rather than run untested; the config-level limits are in
        ``SimConfig._validate_generated_plasticity_scope``.
        """
        plastic = self.Plastic
        if not isinstance(plastic, GeneratedPlasticParams):
            return self
        prefix = f"material id={self.id} (generated plasticity law {self.type!r})"
        if plastic.law != self.type:
            raise ValueError(
                f"material id={self.id}: Plastic.law={plastic.law!r} must equal type={self.type!r}."
            )
        if self.Elastic is None or self.Elastic.model != "isotropic":
            raise ValueError(
                f"{prefix} needs an isotropic Elastic block: the J2 return map that runs "
                "generated laws reads the isotropic shear and bulk moduli."
            )
        blocks = [
            name
            for name in ("GTN", "EOS", "PF_model", "Behaviour", "Criterion", "orientation")
            if getattr(self, name) is not None
        ]
        if blocks:
            raise ValueError(
                f"{prefix} cannot carry {blocks}: generated laws are admitted on the J2 "
                "return map without damage, an EOS, Behaviour/Criterion overrides or an "
                "orientation palette."
            )
        if self.yield_scatter_std > 0.0 or self.yield_scatter_halfwidth > 0.0:
            raise ValueError(f"{prefix} does not support per-element yield scatter.")
        return self


class TimeVaryingValue(BaseModel):
    """Time-dependent boundary condition value."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["ramp", "cosine_ramp", "cyclic", "tabular"]
    start: float = 0.0
    end: float = 0.0
    t_start: float = 0.0
    t_end: float = 0.0
    # cyclic
    frequency: float | None = None
    amplitude: float | None = None
    # tabular
    table: list[list[float]] | None = None


class DirichletBC(BaseModel):
    """Dirichlet (prescribed value) boundary condition."""

    model_config = ConfigDict(extra="forbid")

    # ``phase_field`` prescribes the phase field (the spall field ``phi_spall`` under
    # ``pf_type: coupled``); ``phase_field_shear`` the shear field ``phi_shear`` of a coupled run.
    field: Literal["displacement", "velocity", "temperature", "phase_field", "phase_field_shear"]
    region: str
    components: list[Literal["x", "y", "z"]] | None = None
    value: float | TimeVaryingValue
    # What the constraint becomes once its ramp has ended: ``hold`` keeps the end value
    # forever; ``release`` frees the DOFs (traction-free); ``contact`` (velocity, one
    # component, explicit dynamics) replaces it by a unilateral rigid wall standing where
    # each node is at the ramp end, normal opposite to the ramp's start velocity.
    after_ramp: Literal["hold", "release", "contact"] = "hold"

    @model_validator(mode="after")
    def _validate_after_ramp(self) -> DirichletBC:
        if self.after_ramp == "hold":
            return self
        value = self.value
        if not isinstance(value, TimeVaryingValue) or value.type not in {
            "ramp",
            "cosine_ramp",
            "tabular",
        }:
            raise ValueError(
                f"after_ramp='{self.after_ramp}' needs a ramp value (ramp, cosine_ramp or "
                f"tabular) whose end time it acts at; region '{self.region}' has "
                f"{value!r}."
            )
        if value.type == "tabular" and len(value.table or []) < 2:
            raise ValueError(f"after_ramp='{self.after_ramp}' needs a tabular ramp of >= 2 rows")
        if self.after_ramp == "contact":
            if self.field != "velocity":
                raise ValueError(
                    f"after_ramp='contact' applies to velocity BCs only; got field '{self.field}'"
                )
            if self.components is None or len(self.components) != 1:
                raise ValueError(
                    "after_ramp='contact' needs exactly one constrained component (the wall "
                    f"normal); got components={self.components!r}"
                )
            start = value.table[0][1] if value.type == "tabular" else value.start
            if start == 0.0:
                raise ValueError(
                    "after_ramp='contact' takes the wall normal from the ramp's start "
                    "velocity, which is zero here"
                )
        return self


class InitialVelocityConfig(BaseModel):
    """Initial nodal velocity [m/s] on a node set, for explicit and implicit dynamics.

    Each listed component (all three when ``components`` is omitted) starts at
    ``value + gradient . X``, with ``X`` the reference nodal coordinates in metres (after
    ``mesh.scale_factor``). Without ``gradient`` the velocity is uniform. A linear field lets a
    body start with the homogeneous stretching rate that matches a moving boundary, e.g.
    ``value: 0, gradient: [0, 0, v/L]`` for a block held at ``z = 0`` whose face at ``z = L``
    moves at ``v``. Later entries overwrite earlier ones on shared nodes. Every explicit and
    implicit dynamic route seeds it; a quasi-static or thermal-only config with an initial
    velocity is refused (``SimConfig._validate_initial_velocity_dynamic``).
    """

    model_config = ConfigDict(extra="forbid")

    region: str = Field(
        default="all",
        description="Node set name, or 'all' / 'all_nodes' / '*' for the full domain",
    )
    components: list[Literal["x", "y", "z"]] | None = None
    value: float = Field(allow_inf_nan=False)
    gradient: list[float] | None = Field(
        default=None,
        min_length=3,
        max_length=3,
        description="d(velocity)/dX [1/s] along x, y, z; omitted = uniform velocity",
    )

    @field_validator("gradient")
    @classmethod
    def _finite_gradient(cls, value: list[float] | None) -> list[float] | None:
        if value is not None and not all(math.isfinite(g) for g in value):
            raise ValueError("initial_velocity gradient must be finite")
        return value


class RadiationLoadValue(BaseModel):
    """Constant surface emissivity, view factor and ambient temperature in kelvin."""

    model_config = ConfigDict(extra="forbid")

    emissivity: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    ambient_temperature: float = Field(gt=0.0, allow_inf_nan=False)
    view_factor: float = Field(default=1.0, ge=0.0, le=1.0, allow_inf_nan=False)


class LoadBC(BaseModel):
    """Applied load boundary condition.

    ``pressure`` [Pa, positive = compressive] acts on the boundary HEX8 faces whose nodes all lie
    in the node set ``region``, as a follower load in the current configuration; its value is a
    scalar or a ``TimeVaryingValue`` (e.g. tabular). Explicit dynamics only.
    ``heat_flux`` [W/m², positive inward] is constant on exterior HEX8 faces of a node set.
    ``traction`` and ``body_force`` apply their vector once per listed node of the node set.
    Every load needs a named node set: whole-body loads are not supported yet.
    """

    model_config = ConfigDict(extra="forbid")

    type: Literal["traction", "pressure", "body_force", "heat_flux", "radiation"]
    region: str = Field(
        description=(
            "Named node set of the mesh. The whole-body aliases 'all', 'all_nodes' and '*' "
            "are refused on loads (they are accepted by Dirichlet conditions)."
        )
    )
    value: list[float] | float | TimeVaryingValue | RadiationLoadValue

    @model_validator(mode="after")
    def _refuse_whole_body_region(self) -> LoadBC:
        if self.region in WHOLE_BODY_REGIONS:
            raise ValueError(whole_body_load_message(self.type, self.region))
        return self

    @model_validator(mode="after")
    def _validate_load_value(self) -> LoadBC:
        if self.type == "radiation":
            if not isinstance(self.value, RadiationLoadValue):
                raise ValueError(
                    f"radiation on '{self.region}' requires emissivity and ambient temperature"
                )
        elif isinstance(self.value, RadiationLoadValue):
            raise ValueError(f"Radiation properties require a radiation load on '{self.region}'")
        elif self.type == "pressure":
            if isinstance(self.value, list):
                raise ValueError(
                    f"pressure load on '{self.region}' takes a scalar or time-varying value, "
                    f"not a vector"
                )
        elif self.type == "heat_flux":
            if not isinstance(self.value, (float, int)) or not math.isfinite(self.value):
                raise ValueError(f"heat_flux on '{self.region}' requires a finite scalar value")
        elif isinstance(self.value, TimeVaryingValue):
            raise ValueError(
                f"{self.type} load on '{self.region}': time-varying values are supported for "
                f"pressure loads only"
            )
        return self


class BCConfig(BaseModel):
    """Boundary conditions configuration."""

    model_config = ConfigDict(extra="forbid")

    initial_velocity: list[InitialVelocityConfig] = Field(default_factory=list)
    dirichlet: list[DirichletBC] = Field(default_factory=list)
    loads: list[LoadBC] = Field(default_factory=list)


class TimeIntegratorConfig(BaseModel):
    """Generalized-alpha family member and its parameters (dynamic analyses only)."""

    model_config = ConfigDict(extra="forbid")

    type: Literal[
        "central_difference",
        "explicit_newmark",
        "newmark_average_accel",
        "newmark_linear_accel",
        "hht_alpha",
        "generalized_alpha",
    ] = "central_difference"

    # required when type == "hht_alpha"
    hht_alpha: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0 / 3.0,
        description="HHT alpha in [0, 1/3]; higher = more damping",
    )

    # required when type == "generalized_alpha"
    spectral_radius: float | None = Field(
        default=None,
        gt=0.0,
        le=1.0,
        description="Spectral radius rho_inf in (0, 1]; lower = more damping",
    )

    # type == "explicit_newmark" only
    explicit_gamma: float = Field(
        default=0.5,
        ge=0.5,
        le=1.0,
        description="Newmark gamma for explicit: 0.5 = no damping, >0.5 = damped",
    )

    # Rayleigh damping alpha_M * M + alpha_K * K
    rayleigh_alpha_M: float = Field(
        default=0.0,
        ge=0.0,
        description="Mass-proportional Rayleigh damping coefficient",
    )
    rayleigh_alpha_K: float = Field(
        default=0.0,
        ge=0.0,
        description="Stiffness-proportional Rayleigh damping coefficient",
    )

    @model_validator(mode="after")
    def _check_required_params(self) -> TimeIntegratorConfig:
        """Validate that scheme-specific parameters are provided."""
        if self.type == "hht_alpha" and self.hht_alpha is None:
            raise ValueError("hht_alpha parameter is required when integrator type is 'hht_alpha'")
        if self.type == "generalized_alpha" and self.spectral_radius is None:
            raise ValueError(
                "spectral_radius parameter is required when integrator type is 'generalized_alpha'"
            )
        return self


class AdaptiveTimeConfig(BaseModel):
    """Adaptive time stepping: a PI controller keeps dt within ``[dt_min, dt_max]``."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    strategy: Literal["error_based", "iteration_based", "physics_based", "hybrid"] = "error_based"
    dt_min: float = Field(default=1e-12, gt=0, description="Minimum time step")
    dt_max: float = Field(default=1.0, gt=0, description="Maximum time step")
    safety_factor: float = Field(default=0.9, gt=0, lt=1)
    growth_factor: float = Field(default=2.0, ge=1.0)
    shrink_factor: float = Field(default=0.5, gt=0, le=1.0)

    @model_validator(mode="after")
    def _check_dt_bounds(self) -> AdaptiveTimeConfig:
        """Ensure dt_min < dt_max when adaptive is enabled."""
        if self.enabled and self.dt_min >= self.dt_max:
            raise ValueError(
                f"adaptive.dt_min ({self.dt_min}) must be less than adaptive.dt_max ({self.dt_max})"
            )
        return self


class CutbackConfig(BaseModel):
    """Rollback and retry policy for implicit mechanics and grouped explicit rate-form mechanics.

    An implicit step whose mechanical Newton solve does not converge is rolled back to the last accepted
    state and retried with ``dt * factor``; after ``grow_after`` accepted steps the dt grows by
    ``growth`` back towards the configured dt. Cut steps subdivide the configured step and end on
    its end time exactly, so the output and BC time grid is that of the uncut run. A failure that
    would need more than ``max_cuts`` cuts below the configured dt (or a dt below ``dt_min``)
    stops the run with ``CutbackBudgetExhausted``. With ``enabled: false`` a failed Newton
    solve stops the run with a ``RuntimeError`` naming the step, its time and the Newton status;
    the step is not committed. A 'stagnated' solve is kept and committed either way.

    A grouped explicit trial with a failed return map or nonfinite state is always rolled back.
    When enabled, retry reduces its dt by `factor` up to `max_cuts` and respects `dt_min`.
    An accepted retry advances by its actual dt, then the next step resolves the usual CFL cap.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    factor: float = Field(default=0.5, gt=0.0, lt=1.0, description="dt multiplier per cut")
    max_cuts: int = Field(
        default=6, ge=1, description="Deepest cut level below the configured dt (0.5**6 = 1/64)"
    )
    dt_min: float | None = Field(
        default=None, gt=0.0, description="Absolute dt floor [s]; None = only max_cuts bounds"
    )
    growth: float = Field(
        default=2.0, gt=1.0, description="dt multiplier on growing back (capped at the dt)"
    )
    grow_after: int = Field(default=2, ge=1, description="Accepted cut steps before each growth")


class DamageSubcyclingConfig(BaseModel):
    """Forward-Euler damage sub-sweeps inside each explicit mechanical step (off by default).

    Applies to the forward-Euler phase-field route (``damage.solver_approach: explicit``). With
    ``enabled`` the step is sized by the mechanical limits only (P-wave CFL, hourglass and
    deformed-mesh limits, ``solver.time.dt``), capped by ``max_substeps`` times the stable
    damage step and by the damage-increment controller; both damage fields are then advanced in
    ``N = ceil(dt / dt_damage)`` sub-sweeps of ``dt / N`` with the displacement, the stress and
    the damage drives frozen at their values for the step. ``dt_damage`` is the forward-Euler
    bound of each driver (diffusion plus reaction tangent) that caps the whole step when this
    block is off. Off, the route runs exactly as without the block.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    max_substeps: int = Field(
        default=32,
        ge=1,
        description=(
            "Cap on the sub-sweeps per mechanical step: dt <= max_substeps * dt_damage, with "
            "dt_damage the stable forward-Euler damage step of the last step's reaction tangent. "
            "A step whose tangent grows past that estimate takes more sub-sweeps than this."
        ),
    )
    max_damage_increment: float = Field(
        default=0.05,
        gt=0.0,
        le=1.0,
        description=(
            "Cap on the largest nodal damage increase of either field over one mechanical step. "
            "A step that exceeds it shortens the next step in proportion (no rollback); the "
            "cap then relaxes by at most a factor of 2 per step while the increment stays below "
            "it. The drives and the degraded stress are frozen over the step, so this bounds "
            "how far the damage runs ahead of the mechanics."
        ),
    )


class TimeConfig(BaseModel):
    """Time stepping configuration."""

    model_config = ConfigDict(extra="forbid")

    total: float = Field(gt=0, description="Total simulation time or pseudo-time")
    dt: float | Literal["auto"] = Field(description="Time step size or 'auto' for CFL-based")
    cfl_factor: float = Field(
        default=0.8,
        gt=0,
        le=1,
        description=(
            "Explicit routes: the Courant number dt * c / h the step is set to at the start and "
            "after each deformed-mesh rescale (h the smallest live element length V / A_max, c "
            "the largest P-wave speed); it also scales the hourglass and damage limits. On the "
            "total-Lagrangian route h is measured on the current mesh every 10 steps and dt is "
            "cut back to cfl_factor only once the Courant number would exceed 0.9, so between "
            "rescales it may rise from cfl_factor up to 0.9. With damage subcycling the "
            "mechanical limit sets the step, so this drift shows in the progress line."
        ),
    )
    min_dt_ratio: float = Field(
        default=5.0e-4,
        gt=0,
        lt=1,
        description=(
            "Explicit routes: a stability bound (the deformed-mesh P-wave CFL, the forward-Euler "
            "damage reaction limit of Phi or Phi_shear) below this fraction of the initial dt "
            "stops the run with ExplicitDtCollapse, naming the governing bound and the element "
            "or reaction tangent K2 that set it, instead of stepping on at a vanishing dt. With "
            "damage_subcycling a damage bound is compared as max_substeps times the bound. The "
            "default sits an order of magnitude below the smallest ratio sound explicit "
            "phase-field runs reach (5e-3 in the test suites, 3e-2 in the 3-D expanding-shell "
            "demo); lower it for a run known to need a smaller step."
        ),
    )
    n_steps: int | None = Field(default=None, description="Number of steps (overrides dt if set)")
    integrator: TimeIntegratorConfig = Field(default_factory=TimeIntegratorConfig)
    adaptive: AdaptiveTimeConfig = Field(default_factory=AdaptiveTimeConfig)
    cutback: CutbackConfig = Field(default_factory=CutbackConfig)
    damage_subcycling: DamageSubcyclingConfig = Field(
        default_factory=DamageSubcyclingConfig,
        description=(
            "Forward-Euler phase-field route only: advance the damage in sub-sweeps inside "
            "each mechanical step (see DamageSubcyclingConfig). Off by default."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _coerce_adaptive_bool(cls, data: Any) -> Any:
        """Accept ``adaptive: true/false`` as shorthand for enabled flag."""
        if isinstance(data, dict) and isinstance(data.get("adaptive"), bool):
            data["adaptive"] = {"enabled": data["adaptive"]}
        return data


class AdditiveSchwarzOptions(BaseModel):
    """Configuration for additive-Schwarz preconditioners."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["weighted", "restricted"] = "weighted"
    local_solver: Literal[
        "identity",
        "diagonal",
        "jacobi",
        "block_diagonal",
        "symmetric_jacobi",
    ] = "diagonal"
    overlap: int = Field(default=1, ge=0)
    target_nodes_per_subdomain: int = Field(default=512, gt=0)
    deterministic_scatter: bool = False
    fallback_preconditioner: Literal["none", "diagonal", "block_jacobi"] | None = None


class HpMultigridOptions(BaseModel):
    """``hp_multigrid`` options for ``tisolvers.SmoothedAggregationAMGPreconditioner``.

    One SPD AMG V-cycle per application, so it needs a symmetric Krylov solver (CG / MINRES) or flexible
    GMRES. Under Newton, MINRES is refused: it needs a preconditioner with a metric action.
    """

    model_config = ConfigDict(extra="forbid")

    theta: float = Field(
        default=0.08,
        gt=0,
        lt=1,
        description=(
            "Strength-of-connection threshold for smoothed aggregation "
            "(Vanek default 0.08). Larger -> coarser aggregates."
        ),
    )
    smoother_steps: int = Field(
        default=3,
        ge=1,
        description=(
            "Symmetric pre = post smoothing sweeps per V-cycle level. The "
            "library enforces num_pre == num_post for an SPD M^{-1}, so a "
            "single knob is exposed (separate pre/post would be a foot-gun)."
        ),
    )
    max_coarse: int = Field(
        default=32,
        gt=0,
        description=(
            "Coarsest-level DOF target — coarsening stops at/below this and the "
            "tiny coarsest operator is factored once (direct solve)."
        ),
    )
    num_levels: int = Field(
        default=25,
        gt=0,
        description=(
            "Hard cap on the number of multigrid levels; the hierarchy may stop "
            "earlier once the coarsest is small enough / coarsening stalls."
        ),
    )
    near_nullspace: bool = Field(
        default=True,
        description=(
            "When True, pass the nodal coordinates so the rigid-body "
            "near-nullspace (6 modes in 3-D) seeds the tentative prolongator "
            "(elasticity coarse space). When False, the V-cycle falls back to "
            "the translation modes only and logs the degraded near-nullspace."
        ),
    )
    refresh: Literal["on_change", "frozen"] = Field(
        default="on_change",
        description=(
            "'on_change' (default): rebuild the hierarchy when the assembled "
            "tangent changed since the last build (an unchanged tangent is never "
            "re-pulled or re-coarsened). 'frozen': build it on the first solve "
            "and keep it, a reference-operator preconditioner (e.g. built on "
            "the intact K0 and reused for refilled Elastic.model: field "
            "stiffnesses K with a K0 <= K <= b K0); "
            "components.solvers.preconditioner.invalidate() re-anchors it."
        ),
    )


#: Krylov solvers that assume a symmetric operator; ``tl_tangent='exact'`` refuses them.
_SYMMETRIC_KRYLOV_SOLVERS = frozenset({"cg", "minres"})
#: Krylov solvers that accept the unsymmetric ``tl_tangent='exact'`` operator.
_NONSYMMETRIC_KRYLOV_SOLVERS = frozenset({"gmres", "gmres_fused", "fgmres", "bicgstab"})


def _validate_minres_newton_preconditioner(linear_solver: str, preconditioner: str) -> None:
    """Reject MINRES with a preconditioner lacking a metric action (Newton inner solve)."""
    if linear_solver == "minres" and preconditioner in {"block_jacobi", "additive_schwarz"}:
        raise ValueError(
            f"linear_solver='minres' under Newton needs a preconditioner with a metric "
            f"action ('none' or 'diagonal'); got preconditioner='{preconditioner}'."
        )


def _validate_hp_multigrid_compat(
    linear_solver: str,
    preconditioner: str,
    opts: HpMultigridOptions | None,
    *,
    newton: bool = False,
) -> None:
    """Reject ``hp_multigrid`` with GMRES/BiCGSTAB, and with MINRES under Newton.

    The AMG V-cycle has no metric action, which preconditioned MINRES needs inside Newton.
    """
    if preconditioner != "hp_multigrid":
        return
    if opts is None:
        raise ValueError(
            "preconditioner='hp_multigrid' requires an 'hp_multigrid' options "
            "block (theta / smoother_steps / max_coarse / num_levels / "
            "near_nullspace); add 'hp_multigrid: {}' to accept defaults."
        )
    supported_solvers = {"cg", "fgmres"} if newton else {"cg", "minres", "fgmres"}
    if linear_solver not in supported_solvers:
        raise ValueError(
            f"preconditioner='hp_multigrid' requires "
            f"{'CG or' if newton else 'CG/MINRES or'} flexible "
            f"FGMRES{' (MINRES needs a metric-action preconditioner)' if newton else ''}; got linear_solver='{linear_solver}'. The AMG V-cycle "
            "M^-1 is SPD and is not the intended pairing for "
            "gmres/gmres_fused/bicgstab."
        )


def _validate_as_krylov_compat(
    linear_solver: str,
    preconditioner: str,
    opts: AdditiveSchwarzOptions | None,
) -> None:
    """Reject additive-Schwarz modes that are unsafe for symmetric Krylov solvers."""
    if preconditioner != "additive_schwarz":
        return
    if opts is None:
        raise ValueError("additive_schwarz options are required")
    if linear_solver in {"cg", "minres"}:
        symmetric_local_solvers = {
            "identity",
            "diagonal",
            "jacobi",
            "block_diagonal",
            "symmetric_jacobi",
        }
        if opts.mode != "weighted" or opts.local_solver not in symmetric_local_solvers:
            raise ValueError(f"{linear_solver.upper()} requires a symmetric weighted AS mode")


class MechanicalSolverConfig(BaseModel):
    """Mechanical solver configuration."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["newton_krylov", "lbfgs", "explicit_central_diff", "newton_raphson", "fr_ncg"] = (
        "newton_krylov"
    )
    linear_solver: Literal["cg", "gmres", "gmres_fused", "fgmres", "bicgstab", "minres"] = "cg"
    preconditioner: Literal[
        "none", "diagonal", "block_jacobi", "additive_schwarz", "hp_multigrid"
    ] = Field(
        default="diagonal",
        description=(
            "Linear-solver preconditioner used in Newton-Krylov inner solves. "
            "'none' is identity, 'diagonal' is the existing point-Jacobi path "
            "(GlobalDiag-based, integrator-internal), 'block_jacobi' selects the "
            "tisolvers BlockJacobiPreconditioner (B=3 for 3-D mechanics) wired "
            "via the integrator's assemble_block_jacobi(D) callback, "
            "'hp_multigrid' selects the tisolvers smoothed-aggregation AMG "
            "V-cycle (CG or FGMRES, plus MINRES outside Newton; configured via the "
            "'hp_multigrid' block). Under Newton, MINRES accepts only 'none' or 'diagonal'."
        ),
    )
    tangent_update_freq: str = Field(
        default="per_newton",
        description=(
            "How often the tangent (Jacobian) is rebuilt in NewtonKrylov. "
            "Valid values: 'per_newton' (every Newton iteration, default), "
            "'per_step' (once per load step), or 'every_N_iters:<N>' for a "
            "fixed integer cadence N>=1."
        ),
    )
    preconditioner_update_freq: str | None = Field(
        default=None,
        description=(
            "How often the preconditioner is rebuilt. Must be coarser-than-or-"
            "equal-to tangent_update_freq (i.e. period >= tangent period). "
            "When None, mirrors tangent_update_freq exactly. Valid values: "
            "'per_newton', 'per_step', 'every_N_iters:<N>'."
        ),
    )
    additive_schwarz: AdditiveSchwarzOptions | None = None
    hp_multigrid: HpMultigridOptions | None = None
    rtol: float = Field(default=1e-8, gt=0)
    atol: float = Field(default=1e-10, gt=0)
    maxiter: int = Field(default=500, gt=0)
    stagger_tol: float = Field(
        default=1e-6,
        gt=0,
        description=(
            "Displacement tolerance of the quasi-static thermo-mechanical stagger: the pass "
            "loop stops once ||u_k - u_(k-1)|| / max(||u_k||, 1e-6 * D * sqrt(n_nodes)) "
            "(nodal L2 norms, D the diagonal of the reference bounding box of the mesh) is "
            "below it, together with the temperature and phase-field checks. Dimensionless, "
            "so it does not depend on the length unit or the mesh size; the floor lets a body "
            "at rest converge on the first check. The phase-field change stays absolute "
            "(the field lies in [0, 1]) and is governed by solver.damage.stagger_tol. The "
            "transient routes take one pass per step and do not read it."
        ),
    )
    line_search: Literal["armijo", "strong_wolfe", "none"] = Field(
        default="armijo",
        description="Line search strategy for nonlinear solvers.",
    )
    armijo_c1: float = Field(
        default=1e-4,
        gt=0,
        lt=0.5,
        description="Armijo sufficient decrease parameter.",
    )
    armijo_rho: float = Field(
        default=0.5,
        gt=0,
        lt=1,
        description=(
            "Plain-halving fallback backtrack ratio for the Newton-Krylov "
            "Armijo line search; also used by nonlinear CG variants.  Only "
            "consulted when ``ls_interp='halving'`` or when the quadratic "
            "interpolant in the default ``'quadratic'`` mode is degenerate."
        ),
    )
    ls_interp: Literal["halving", "quadratic"] = Field(
        default="quadratic",
        description=(
            "Newton-Krylov backtracking interpolation strategy.  "
            "``'quadratic'`` (default) fits a quadratic to the two samples + "
            "slope ``-||F||^2`` and uses the safeguarded minimizer in "
            "``[0.1*alpha, 0.5*alpha]``.  ``'halving'`` is the legacy "
            "``alpha = rho * alpha`` backtrack."
        ),
    )
    ls_nonmonotone_M: int = Field(
        default=1,
        ge=1,
        description=(
            "Newton-Krylov nonmonotone Armijo window size "
            "(Grippo-Lampariello-Lucidi).  Default ``1`` is strict monotone; "
            "``M > 1`` tests against ``max(last M ||F||)`` instead of "
            "``||F_current||``.  Default kept at 1 after the May-2026 demo10 "
            "regression where unsafeguarded M=5 let Newton drift to a worse "
            "iterate -- only enable M>1 with an additional growth safeguard."
        ),
    )
    armijo_c1_adapt: bool = Field(
        default=False,
        description=(
            "Enable the Newton-Krylov adaptive c1 controller.  After a "
            "rapidly converging step (realized ratio ``r = ||F_new||/||F_old|| "
            "< 0.1``) it relaxes ``c1`` toward ``armijo_c1_min``; it never "
            "raises ``c1`` above ``armijo_c1`` (raising it from ``r`` made a "
            "steadily descending modified-Newton direction fail every "
            "backtrack, see lesson L301).  Default "
            "``False`` matches the tisolvers ``NewtonKrylov`` default."
        ),
    )
    armijo_c1_min: float = Field(
        default=1e-8,
        gt=0,
        description="Lower bound for the adaptive c1 controller.",
    )
    armijo_c1_max: float = Field(
        default=0.5,
        gt=0,
        lt=1,
        description=(
            "Upper bound for the adaptive c1 controller.  Adaptation never "
            "raises ``c1`` above this cap or above ``armijo_c1``."
        ),
    )
    max_ls_iterations: int = Field(
        default=20,
        gt=0,
        description="Maximum line-search iterations before accepting a step.",
    )
    tol_grad: float | None = Field(
        default=None,
        gt=0,
        description="Absolute gradient norm tolerance for LBFGS/NCG-style solvers.",
    )
    # L-BFGS; read only by type='lbfgs', which the SimConfig validator refuses for now.
    lbfgs_history_size: int = Field(default=10, gt=0)
    # Newton-Krylov
    nk_eta_choice: Literal["constant", "eisenstat_walker"] = "eisenstat_walker"
    nk_eta_constant: float = Field(
        default=1e-4,
        gt=0,
        lt=1,
        description="Constant forcing-term value when nk_eta_choice='constant'.",
    )
    nk_eta_initial: float = Field(
        default=0.5,
        gt=0,
        lt=1,
        description=(
            "Bootstrap forcing term for the first Newton iteration when "
            "nk_eta_choice='eisenstat_walker'. Canonical EW96 value: 0.5. "
            "Ignored when nk_eta_choice='constant'."
        ),
    )
    nk_krylov_maxiter: int = Field(
        default=100,
        gt=0,
        description="Maximum Krylov iterations per Newton step.",
    )
    load_predictor: Literal["none", "tangent"] = Field(
        default="tangent",
        description=(
            "Quasi-static load-step predictor. 'tangent' (default) lifts the Dirichlet "
            "increment into the interior with one linearised solve at the converged "
            "state, K_ff du_f = -(R_f + K_fd du_d), before Newton, so the first "
            "iterate is not a distorted state with the whole increment in the "
            "boundary element layer; it is kept only when it lowers ||R||. 'none' "
            "starts Newton from the old interior with the new boundary values. The "
            "Newton tolerance reference is ||R|| at that plain start either way."
        ),
    )
    load_predictor_rtol: float = Field(
        default=1.0e-5,
        gt=0,
        lt=1,
        description=(
            "Relative Krylov tolerance of the load_predictor='tangent' solve "
            "(at most nk_krylov_maxiter iterations). On a linear problem the predictor "
            "is then the solution to this tolerance, so Newton's last correction does "
            "not leave the answer less accurate than without the predictor."
        ),
    )
    nk_krylov_restart: int = Field(
        default=30,
        gt=0,
        description="GMRES restart parameter for Newton-Krylov inner solves.",
    )
    residual_floor_factor: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Newton-Krylov round-off floor of the mechanical residual. When set to C, the "
            "operator also assembles a_i = sum_e |f^e_i| + |f_ext_i| (free DOFs) and Newton ends "
            "as converged ('converged_at_floor') once an iteration with a converged inner solve "
            "fails to halve ||R|| and ||R|| <= C * eps * ||a||_2 (eps of the run precision), "
            "even if atol and rtol are not met. 64 is a typical value. None (default) keeps the "
            "atol/rtol test alone. Read by the quasi-static Newton solve on the elastic, J2/EVP "
            "plastic and phase-field mechanical integrators; other routes log that it is unused. "
            "Experimental: needs allow_experimental: true."
        ),
        json_schema_extra=experimental_field(),
    )
    reduction_mode: Literal["pairwise", "kahan"] = Field(
        default="kahan",
        description=(
            "Dot-product reduction mode forwarded to tisolvers constructors. "
            "'pairwise' is faster on GPU; 'kahan' gives compensated summation "
            "for extreme dynamic range problems."
        ),
    )

    @model_validator(mode="after")
    def _validate_update_freqs(self) -> MechanicalSolverConfig:
        """Validate the update-frequency strings and that the preconditioner refreshes no more often than the tangent.

        Reuses tisolvers' NK parsers so schema and runtime agree.
        """
        # local import keeps tisolvers out of lightweight schema imports
        from tisolvers.nonlinear.newton_krylov import (
            _parse_freq,
            _validate_freq_coarseness,
        )

        def _validate_freq(freq_str: str, field_name: str):
            try:
                _parse_freq(freq_str)
            except ValueError as exc:
                raise ValueError(f"{field_name}: {exc}") from exc

        _validate_freq(self.tangent_update_freq, "tangent_update_freq")

        if self.preconditioner_update_freq is not None:
            _validate_freq(self.preconditioner_update_freq, "preconditioner_update_freq")

            try:
                _validate_freq_coarseness(self.tangent_update_freq, self.preconditioner_update_freq)
            except ValueError as exc:
                raise ValueError(
                    "preconditioner_update_freq must be coarser-than-or-equal-to "
                    f"tangent_update_freq: {exc}"
                ) from exc
        newton = self.type in ("newton_krylov", "newton_raphson")
        if newton:
            _validate_minres_newton_preconditioner(self.linear_solver, self.preconditioner)
        _validate_as_krylov_compat(self.linear_solver, self.preconditioner, self.additive_schwarz)
        _validate_hp_multigrid_compat(
            self.linear_solver, self.preconditioner, self.hp_multigrid, newton=newton
        )
        return self


class PhiSolverConfig(BaseModel):
    """Phase-field sub-solver configuration."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["cg", "fista", "pdas_cg", "pdas_vi", "hybrid"] = Field(
        default="cg", json_schema_extra=experimental_values("hybrid")
    )
    rtol: float = Field(
        default=1e-8,
        gt=0,
        description=(
            "Relative tolerance of the PF solve: FISTA rtol (on the projected residual, with "
            "its 1e-6 absolute floor), the inner CG/Krylov tolerance of PDAS-CG / PDAS-VI / "
            "hybrid, the CG rtol of the linear history increment."
        ),
    )
    maxiter: int = Field(
        default=500,
        gt=0,
        description=(
            "Iteration budget of the PF solve: FISTA max_iter, the inner CG/Krylov budget of "
            "PDAS-CG / PDAS-VI / hybrid, the CG maxiter of the linear history increment. A box "
            "solve that does not converge is retried once and then stops the run."
        ),
    )
    preconditioner: Literal["none", "diagonal", "additive_schwarz"] = "diagonal"
    additive_schwarz: AdditiveSchwarzOptions | None = None
    inner_method: Literal["cg", "minres", "gmres"] = Field(
        default="cg",
        description="Inner Krylov method for PDAS-VI solves.",
    )
    reduction_mode: Literal["pairwise", "kahan"] = Field(
        default="kahan",
        description=(
            "Dot-product reduction mode forwarded to the damage-solver "
            "constructors (FISTA / PDAS-CG / PDAS-VI / hybrid)."
        ),
    )

    @model_validator(mode="after")
    def _validate_as_compat(self) -> PhiSolverConfig:
        _validate_as_krylov_compat(self.type, self.preconditioner, self.additive_schwarz)
        return self


class DamageSolverConfig(BaseModel):
    """Damage coupling strategy; only ``staggered_iteration`` runs (``monolithic`` warns)."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["staggered_iteration", "monolithic"] = "staggered_iteration"
    stagger_tol: float = Field(
        default=1e-6,
        gt=0,
        description=(
            "Phase-field tolerance of every stagger loop: the absolute change of phi (and "
            "phi_shear) between passes, dimensionless because the field lies in [0, 1]. The "
            "quasi-static and explicit phase-field staggers compare max|phi_k - phi_(k-1)|; "
            "the thermo-mechanical stagger compares the nodal L2 norm of the change. It does "
            "not govern displacement (solver.mechanical.stagger_tol) or temperature "
            "(solver.thermal.stagger_tol)."
        ),
    )
    max_stagger: int = Field(default=10, gt=0)
    on_stagger_failure: Literal["accept_best", "accept_last", "raise"] = Field(
        default="accept_best",
        description=(
            "What a step does when the PF stagger has not met stagger_tol after max_stagger "
            "iterations. The stagger residual of iterate k is max|phi_k - phi_(k-1)| over the "
            "phase fields (phi_(-1) = the start-of-step field), i.e. how far the damage moved "
            "after the mechanical pass that used phi_(k-1). 'accept_best': keep the iterate "
            "with the smallest residual (explicit dynamics re-runs that iterate's mechanical "
            "pass; quasi-static keeps the last one); 'accept_last': keep the last iterate; "
            "'raise': stop the run. A kept step is committed like a converged one (phase-field "
            "lower bound, drive history and plastic state advance) and reported as not "
            "converged. With max_stagger 1 the single pass is always kept. Every unconverged "
            "step logs its residual."
        ),
    )
    phi_solver: PhiSolverConfig = Field(default_factory=PhiSolverConfig)

    @field_validator("type", mode="after")
    @classmethod
    def _warn_unsupported_type(cls, value: str) -> str:
        """Warn (``DeprecationWarning``) for ``type`` values with no runtime implementation."""
        if value == "monolithic":
            warnings.warn(
                "DamageSolverConfig.type='monolithic' has no runtime implementation "
                "in SolverFactory and will be treated as 'staggered_iteration'. "
                "Set type='staggered_iteration' explicitly to silence this warning.",
                DeprecationWarning,
                stacklevel=2,
            )
        return value


class ThermalSolverConfig(BaseModel):
    """Thermal solver configuration."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["implicit", "explicit", "implicit_mcv"] = Field(
        default="implicit", json_schema_extra=experimental_values("implicit_mcv")
    )
    linear_solver: Literal["cg", "gmres", "bicgstab"] = "cg"
    preconditioner: Literal["none", "diagonal", "additive_schwarz"] = "diagonal"
    additive_schwarz: AdditiveSchwarzOptions | None = None
    rtol: float = Field(
        default=1e-8, gt=0, description="Relative residual tolerance of the linear thermal solve."
    )
    maxiter: int = Field(default=500, gt=0)
    stagger_tol: float = Field(
        default=1e-6,
        gt=0,
        description=(
            "Temperature tolerance of the quasi-static thermo-mechanical stagger: the pass "
            "loop stops once ||T_k - T_(k-1)|| / max(||T_k||, 1 K * sqrt(n_nodes)) (nodal L2 "
            "norms) is below it, together with the displacement and phase-field checks. "
            "Dimensionless; the transient routes take one pass per step and do not read it."
        ),
    )
    on_stagger_failure: Literal["accept_last", "raise"] = Field(
        default="raise",
        description=(
            "What a quasi-static thermo-mechanical step does when its stagger has not met the "
            "displacement, temperature and phase-field tolerances after solver.damage."
            "max_stagger passes (10 without a solver.damage block). 'raise': stop the run with "
            "the step, the pass count and each field change against its tolerance. "
            "'accept_last': keep the last pass, commit it like a converged step (plastic "
            "state, eigenstrain start temperature, phase field and drive history advance), "
            "log a warning and report the step as not converged. The displacement check is "
            "the mechanical convergence test of this route (one linear solve per pass), so an "
            "accepted step is not in equilibrium to stagger_tol. A pass compares with the one "
            "before it, the first with the step start: with max_stagger 1 any step in which a "
            "field moves is unconverged. The transient routes take one pass per step and do "
            "not read it."
        ),
    )

    # Maxwell-Cattaneo-Vernotte options, only for type == "implicit_mcv" (Newmark in time)
    mcv_time_scheme: Literal["newmark_avg_accel", "newmark_linear_accel"] = "newmark_avg_accel"
    mcv_beta: float = Field(
        default=0.25, gt=0, le=0.5, description="Newmark beta for the MCV T-equation."
    )
    mcv_gamma: float = Field(
        default=0.5, ge=0.5, le=1.0, description="Newmark gamma for the MCV T-equation."
    )
    include_dsource_dt: bool = Field(
        default=False,
        description=(
            "Assemble the tau*ds/dt correction on the RHS. In staggered coupling "
            "the plastic source is piecewise-constant over the thermal sub-step, "
            "so this term vanishes by construction; flip on only for monolithic "
            "experiments."
        ),
    )

    @model_validator(mode="after")
    def _validate_as_compat(self) -> ThermalSolverConfig:
        _validate_as_krylov_compat(self.linear_solver, self.preconditioner, self.additive_schwarz)
        return self

    @model_validator(mode="after")
    def _check_newmark_stability(self) -> ThermalSolverConfig:
        """Enforce Newmark unconditional stability 2*beta >= gamma >= 1/2 for MCV."""
        if self.type == "implicit_mcv" and not (2 * self.mcv_beta >= self.mcv_gamma >= 0.5):
            raise ValueError(
                "MCV Newmark stability requires 2*beta >= gamma >= 1/2; "
                f"got beta={self.mcv_beta}, gamma={self.mcv_gamma}"
            )
        return self


class NewmarkConfig(BaseModel):
    """Newmark parameters for implicit dynamics; default beta = 0.25, gamma = 0.5 (average acceleration).

    For numerical damping use gamma > 0.5 with beta >= (gamma + 0.5)^2 / 4.
    """

    model_config = ConfigDict(extra="forbid")

    beta: float = Field(default=0.25, gt=0.0, le=0.5, description="Newmark beta parameter")
    gamma: float = Field(default=0.5, ge=0.0, le=1.0, description="Newmark gamma parameter")

    @model_validator(mode="after")
    def _check_stability(self) -> NewmarkConfig:
        """Warn if unconditional stability condition is violated."""
        threshold = (self.gamma + 0.5) ** 2 / 4.0
        if self.beta < threshold - 1e-12:
            warnings.warn(
                f"Newmark parameters (beta={self.beta}, gamma={self.gamma}) "
                f"violate unconditional stability: beta >= {threshold:.6f} required. "
                f"The scheme is conditionally stable (CFL-limited).",
                UserWarning,
                stacklevel=2,
            )
        return self


class SolverConfig(BaseModel):
    """Top-level solver configuration."""

    model_config = ConfigDict(extra="forbid")

    time: TimeConfig
    mechanical: MechanicalSolverConfig = Field(default_factory=MechanicalSolverConfig)
    damage: DamageSolverConfig | None = None
    thermal: ThermalSolverConfig | None = None
    newmark: NewmarkConfig = Field(default_factory=NewmarkConfig)
    n_phi_skip: int = Field(
        default=1,
        ge=1,
        description="Phase-field solve frequency: solve every n_phi_skip steps",
    )
    n_T_skip: int = Field(
        default=1,
        ge=1,
        description=(
            "Thermal solve frequency: solve every n_T_skip steps. Must be 1 with "
            "physics.thermal.enabled (a skipped step's heat would be lost)."
        ),
    )


class ElementDumpConfig(BaseModel):
    """Element-level dump of F, PK2 and C_PK2 (material frame, tensorial Voigt) at listed steps.

    PK1 and C_PK1 are derived on load (``tifem.IOPost.element_dump``). Steps are 0-indexed like
    the ``step_<N>`` output directories. TL plastic integrators only.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(
        default=False,
        description="Enable element-level dumps at the listed steps.",
    )
    steps: list[int] = Field(
        default_factory=list,
        description=(
            "0-indexed step indices at which to dump. Matches the "
            "step_<N> directory convention in OutputManager._write_npz."
        ),
    )
    every: int | None = Field(
        default=None,
        description=(
            "Optional cadence: dump every Nth step (steps 0, N, 2N, ...). "
            "May be set instead of or alongside ``steps``; the effective "
            "schedule is the union. Must be a positive integer."
        ),
    )
    tangent_kind: Literal["algorithmic", "continuum"] = Field(
        default="algorithmic",
        description=(
            "Which 4th-order tangent to dump as ``C_PK2``. "
            "'algorithmic' (default) calls ``get_Cep_cpp_alg`` — the "
            "consistent algorithmic tangent matching the discrete return "
            "map (what Newton converges with). 'continuum' calls "
            "``get_Cep_cpp`` — the metric-consistent continuum tangent "
            "evaluated at the end-of-step state. The latter is the "
            "natural choice for explicit-dynamic runs where the "
            "algorithmic form is never assembled. Either way the dumped "
            "tensor is ∂S/∂E in the material PK2 frame (tensorial Voigt) "
            "via the same kinematics push-back."
        ),
    )
    quantities: list[Literal["F", "PK2", "C_PK2"]] = Field(
        default_factory=lambda: ["F", "PK2", "C_PK2"],
        description=(
            "Subset of {F, PK2, C_PK2} to write per dump step. "
            "PK1 and C_PK1 are derived by the loader and never stored."
        ),
    )
    directory: Path = Field(
        default=Path("element_dumps"),
        description="Sub-directory under output.directory.",
    )

    @model_validator(mode="after")
    def _validate(self) -> ElementDumpConfig:
        """Enforce structural invariants when ``enabled``."""
        if not self.enabled:
            return self
        if not self.steps and self.every is None:
            raise ValueError(
                "output.element_dump requires at least one of 'steps' or 'every' when enabled=True"
            )
        if len(set(self.steps)) != len(self.steps):
            raise ValueError("output.element_dump.steps must be unique")
        if any(s < 0 for s in self.steps):
            raise ValueError("output.element_dump.steps must all be ≥ 0")
        if self.every is not None and self.every <= 0:
            raise ValueError(
                f"output.element_dump.every must be a positive integer "
                f"(got {self.every}); omit the key for explicit-step-only mode"
            )
        if not self.quantities:
            raise ValueError("output.element_dump.quantities must be non-empty when enabled=True")
        return self


class OutputConfig(BaseModel):
    """Simulation output configuration."""

    model_config = ConfigDict(extra="forbid")

    directory: Path = Path("results/")
    mode: Literal["step_count", "time_interval"] = "step_count"
    frequency: int = Field(default=1, gt=0)
    time_interval: float | None = Field(default=None, gt=0)
    format: Literal["vtu", "npz"] = "vtu"
    fields: list[str] = Field(default_factory=lambda: ["displacement", "stress", "strain"])
    element_dump: ElementDumpConfig | None = Field(
        default=None,
        description=(
            "Optional element-level per-step dump (F, PK2, C_PK2). "
            "Default None = feature off, zero hot-path cost."
        ),
    )

    @model_validator(mode="after")
    def _validate_schedule(self) -> OutputConfig:
        """Ensure the selected output schedule has the required parameter."""
        if self.mode == "time_interval" and self.time_interval is None:
            raise ValueError(
                "output.time_interval must be provided when output.mode='time_interval'"
            )
        return self


class RestartConfig(BaseModel):
    """Checkpoint / restart.

    ``checkpoint_frequency > 0`` writes ``<checkpoint_directory>/step_<N>/{fields.npz, metadata.json}``
    (registered state, layout identity, step, time, dt); ``restart_from`` (+ optional
    ``restart_step``, default latest) resumes a compatible layout.
    """

    model_config = ConfigDict(extra="forbid")

    checkpoint_frequency: int = Field(
        default=0,
        ge=0,
        description="Write checkpoint every N steps (0 = disabled)",
    )
    checkpoint_directory: Path = Field(
        default=Path("checkpoints/"),
        description="Directory for checkpoint files",
    )
    restart_from: Path | None = Field(
        default=None,
        description="Path to checkpoint directory to restart from",
    )
    restart_step: int | None = Field(
        default=None,
        ge=0,
        description="Step to restart from (None = latest available)",
    )
    keep_last: int = Field(
        default=3,
        ge=1,
        description="Number of recent checkpoints to retain (older ones are pruned)",
    )


class OptimizationConfig(BaseModel):
    """Performance optimization settings."""

    model_config = ConfigDict(extra="forbid")

    field_allocation: Literal["global", "compact", "adaptive"] = "adaptive"
    compact_threshold: float = Field(default=0.3, ge=0, le=1)
    enable_permutation: bool = Field(
        default=True, description="Group bulk elements by material and physics for traversal."
    )
    enable_morton_sort: bool = Field(
        default=True,
        description="Sort within domains spatially; disabled when permutation is disabled.",
    )
    ti_type: Literal["f32", "f64"] = "f64"
    native_gtn_tangent_store: bool = Field(
        default=False,
        json_schema_extra=experimental_field(),
        description=(
            "Classical GTN only (experimental, needs allow_experimental: true): the "
            "total-Lagrangian tangent store of the classical GTN integrators (the midpoint "
            "rotation and the pull-back of the 6x6 tangent) uses the NW_Engine Mandel "
            "transform (tensors.tensor4_transform) on every backend and dtype the engine "
            "provides it for; without it the store falls back to the Taichi reference. The "
            "Plastic and PF_Plastic stores are unaffected. The CUDA f64 store already takes "
            "the engine transform by default. Results agree with the reference to rounding, "
            "not bit for bit. Measured on one GB10 in f64 at 262,144 points (store and "
            "material update, native over reference): 0.83 on CUDA, 0.81 on the CPU, first "
            "launch 0.9 s against 2.5 s. Not run on an A100 or on x86_64."
        ),
    )
    native_generalized_gtn_lu: bool = Field(
        default=False,
        json_schema_extra=experimental_field(),
        description=(
            "Generalized GTN only (experimental, needs allow_experimental: true): the 9x9 "
            "LU factor and solves of the generalized GTN local Newton (and of its exact "
            "tangent) use the NW_Engine solvers.lu_factor and solvers.lu_solve (engine "
            "capabilities version 7 or later) on every backend and dtype the engine provides "
            "them for; without them the return falls back to the Taichi reference LU. The "
            "generalized model's tangent store has no engine path and is unchanged. Results "
            "agree with the reference to rounding, not bit for bit. Measured on one GB10 in "
            "f64, native over reference: 0.82 on CUDA at 262,144 points, but 1.16 on CUDA at "
            "4,096 points and 1.09 on the CPU, so it is slower on small fields and on the "
            "CPU. Not run on an A100 or on x86_64."
        ),
    )


class DebugConfig(BaseModel):
    """Debug settings; ``check_nan_inf`` scans the primary fields every step (costly on GPU)."""

    model_config = ConfigDict(extra="forbid")

    check_nan_inf: bool = Field(
        default=False,
        description="Scan fields for NaN/Inf after every time step (debug only)",
    )
    nan_inf_raise: bool = Field(
        default=True,
        description="Raise RuntimeError on detection (False = emit warning only)",
    )
    print_solver_diagnostics: bool = Field(
        default=False,
        description="Print per-step nonlinear solver diagnostics to stdout",
    )
    solver_iteration_csv: Path | None = Field(
        default=None,
        description="Optional CSV path for per-Newton solver diagnostics",
    )
    step_diagnostics_csv: Path | None = Field(
        default=None,
        description="Optional CSV path for per-step diagnostics such as time and dt",
    )


class ParallelConfig(BaseModel):
    """Domain decomposition of a distributed run; the rank count comes from the launcher.

    ``decomposition: centroid_slab`` sorts the elements by centroid along ``axis`` into one
    piece of equal element count per rank (``tifem.parallel.decomposition``). It is
    experimental (``allow_experimental: true``); ``axis``, ``transport``, ``check_ghosts`` and
    ``debug`` are valid only with it. ``transport: nccl`` (device-resident exchange) is marked
    experimental on its own as well, so it keeps that status until it has its own CUDA
    reference run. The admitted routes are in ``tifem.parallel.admission``. Device binding and
    rendezvous are launcher properties, not config.
    """

    model_config = ConfigDict(extra="forbid")

    decomposition: Literal["none", "centroid_slab"] = Field(
        default="none",
        description=(
            "Domain decomposition: 'none' (one process) or 'centroid_slab' (elements sorted by "
            "centroid along parallel.axis into one piece of equal element count per rank). "
            "centroid_slab runs f64 HEX8 explicit dynamics with one material card: Elastic "
            "without damage, or PowerLawModel with forward-Euler spall damage (no erosion, no "
            "damage subcycling, no initial_damage)."
        ),
        json_schema_extra=experimental_field(),
    )
    axis: Literal["auto", "x", "y", "z"] = Field(
        default="auto",
        description=(
            "Axis the element centroids are sorted along; 'auto' takes the longest extent of "
            "the mesh bounding box (the first of equal extents)."
        ),
    )
    transport: Literal["auto", "host", "nccl", "cuda_mpi"] = Field(
        default="auto",
        description=(
            "Transport for centroid_slab: 'auto' (serial on one rank, the launcher's loopback "
            "connection under tidist.loopback, host otherwise), 'host' (mpi4py or gloo, "
            "staged through host memory), 'nccl' (exchanged rows stay on the GPU; needs "
            "TI_BACKEND=cuda, one GPU per rank and nw-tidist[torch]). 'cuda_mpi' is a reserved "
            "name, refused while the config validates."
        ),
        json_schema_extra=experimental_values("nccl"),
    )
    check_ghosts: int = Field(
        default=0,
        ge=0,
        description=(
            "Debug: every N steps refresh the ghost nodes into scratch storage and report the "
            "largest difference from their owners in ulps (0 = off)."
        ),
    )
    debug: bool = Field(
        default=False,
        description=(
            "Debug mode: exchanges carry a sequence word and check their schedule signature, "
            "and every step asserts that dt agrees bitwise across ranks."
        ),
    )

    @model_validator(mode="after")
    def _knobs_need_a_decomposition(self) -> ParallelConfig:
        """Reject the knobs without a decomposition, and the reserved ``cuda_mpi``."""
        if self.transport == "cuda_mpi":
            raise ValueError(
                "parallel.transport='cuda_mpi' is reserved and not implemented yet: no "
                "CUDA-aware MPI has been qualified. Use 'auto', 'host' or 'nccl'."
            )
        if self.decomposition == "none":
            set_knobs = [
                name
                for name, default in (
                    ("axis", "auto"),
                    ("transport", "auto"),
                    ("check_ghosts", 0),
                    ("debug", False),
                )
                if getattr(self, name) != default
            ]
            if set_knobs:
                raise ValueError(
                    f"parallel.{', parallel.'.join(set_knobs)} apply only with "
                    "parallel.decomposition='centroid_slab'."
                )
        return self


#: Plastic material types accepted with ``mesh.hourglass_control`` (small-strain J2 power law).
_HOURGLASS_PLASTIC_TYPES = frozenset({"PowerLawSimp", "PowerLawModel"})
#: Material types accepted with ``mesh.hourglass_control`` on the explicit TL phase-field (VPF)
#: route, whose incremental stabilisation follows the return map's tangent and damage.
_HOURGLASS_EXPLICIT_PF_TYPES = frozenset({"JohnsonCook"})


def _phase_dirichlet_values(value: Any) -> list[float] | None:
    """Every value a phase Dirichlet entry takes, or None when it is not bounded by its points."""
    if not isinstance(value, TimeVaryingValue):
        return [float(value)]
    if value.type in {"ramp", "cosine_ramp"}:
        return [float(value.start), float(value.end)]
    if value.type == "tabular":
        return [float(row[1]) for row in value.table or []]
    return None


def _phase_dirichlet_refusal(damage: Any, dbc: DirichletBC) -> str | None:
    """Why a phase Dirichlet entry cannot be applied, or None when it can.

    ``phase_field`` targets the run's phase field, the spall field under ``pf_type: coupled``;
    ``phase_field_shear`` targets the shear field and exists only in a coupled run.
    """
    if damage is None or not damage.enabled or damage.model not in {"phase_field", "auto"}:
        return "it is applied by the phase-field solve only; enable phase-field damage"
    if dbc.field == "phase_field_shear" and damage.pf_type != "coupled":
        return (
            "only pf_type='coupled' has a shear phase field; prescribe the single phase field "
            "with field 'phase_field'"
        )
    values = _phase_dirichlet_values(dbc.value)
    if values is None or any(not 0.0 <= v <= 1.0 for v in values):
        return "its values must lie in [0, 1] (a constant, ramp, cosine_ramp or tabular value)"
    return None


PFCZM_OVERRIDE_FIELD = "allow_pfczm_nonconvex_onset"
_PFCZM_MODELS = ("wu_pfczm", "zhang_spall_pfczm")


def pf_blocks(card: MaterialConfig) -> list[tuple[str, PFParams]]:
    """``(label, params)`` of every phase-field block of one card (both drivers of a coupled card)."""
    params = card.PF_model.params if card.PF_model is not None else None
    if params is None:
        return []
    if isinstance(params, CoupledPFParams):
        return [("PF_model.params.asb", params.asb), ("PF_model.params.spall", params.spall)]
    return [("PF_model.params", params)]


def pfczm_blocks(card: MaterialConfig) -> list[tuple[str, PFParams]]:
    """``(label, params)`` of the ``wu_pfczm`` / ``zhang_spall_pfczm`` blocks of one card."""
    return [(label, block) for label, block in pf_blocks(card) if block.model in _PFCZM_MODELS]


def _pf_onset_convexities(card: MaterialConfig) -> list[tuple[str, Any]]:
    """``(subject, PFOnsetConvexity)`` of each phase-field block of a card that can be checked.

    Every model of the unified family is checked on its own law (``canonical`` on its explicit
    or default coefficients). The PF-CZM presets use the moduli the build calibrates with: E
    and ``K = E/(3(1-2nu))`` of an isotropic ``Elastic`` block, and the EOS tangent
    ``rho0 C0^2`` except on a GTN card, whose builder calibrates without the EOS.
    """
    blocks = pf_blocks(card)
    if not blocks:
        return []
    from ticonstit.PFF.normalize_pf_params import pf_onset_convexity

    elastic_E = elastic_K = eos_Kvol = None
    if isinstance(card.Elastic, ElasticParams):
        elastic_E = float(card.Elastic.E)
        elastic_K = elastic_E / (3.0 * (1.0 - 2.0 * float(card.Elastic.nu)))
    if card.EOS is not None and card.GTN is None and card.EOS.rho0 is not None:
        eos_Kvol = float(card.EOS.rho0) * float(card.EOS.C0) ** 2
    checks = []
    for label, block in blocks:
        raw = block.model_dump(exclude_none=True)
        raw.pop("drive", None)
        check = pf_onset_convexity(raw, elastic_E=elastic_E, elastic_K=elastic_K, eos_Kvol=eos_Kvol)
        if check is not None:
            checks.append((f"material id={card.id} {label}", check))
    return checks


def check_pf_onset_convexity(materials: list[MaterialConfig], *, allow_nonconvex: bool) -> None:
    """Apply the onset-convexity floor (and the PF-CZM advisory) to every material card.

    A block whose ``a1`` is below the floor of its crack function (``m + a2`` for ``xi = 1``,
    ``m + a2 + 1/2`` for ``xi = 2``; none for ``xi = 0``) raises unless ``allow_nonconvex``,
    which turns the error into a warning. A PF-CZM block above ``b = l_ch/4`` that meets the
    floor, and an ``xi = 0`` law whose homogeneous path jumps, warn. At most one
    :class:`PFCZMLengthScaleWarning` per card.
    """
    from ticonstit.PFF.normalize_pf_params import PFCZMLengthScaleWarning

    errors = []
    for card in materials:
        messages = []
        for subject, check in _pf_onset_convexities(card):
            if not check.floor_satisfied:
                text = check.floor_message(subject)
                if allow_nonconvex:
                    messages.append(f"{text} Allowed by {PFCZM_OVERRIDE_FIELD}: true.")
                else:
                    errors.append(text)
            else:
                advisory = check.advisory_message(subject)
                if advisory:
                    messages.append(advisory)
        if messages:
            warnings.warn(" ".join(messages), PFCZMLengthScaleWarning, stacklevel=2)
    if errors:
        raise ValueError(
            " ".join(errors)
            + f" Set {PFCZM_OVERRIDE_FIELD}: true at the top level of the config to run it "
            "anyway, with a warning."
        )


class SimConfig(BaseModel):
    """Root configuration model (``extra='forbid'`` catches YAML key typos)."""

    model_config = ConfigDict(extra="forbid")

    version: str = "1.0"
    name: str
    mesh: MeshConfig
    physics: PhysicsConfig
    materials: list[MaterialConfig] = Field(min_length=1)
    boundary_conditions: BCConfig
    solver: SolverConfig
    output: OutputConfig = Field(default_factory=OutputConfig)
    optimization: OptimizationConfig = Field(default_factory=OptimizationConfig)
    restart: RestartConfig = Field(default_factory=RestartConfig)
    debug: DebugConfig = Field(default_factory=DebugConfig)
    parallel: ParallelConfig = Field(default_factory=ParallelConfig)
    composite_boxel: CompositeBoxelConfig | None = Field(
        default=None,
        json_schema_extra=experimental_field(),
        description=(
            "Composite boxels with a Chen (2021) cohesive interface on the pair elements of a "
            "tiprpo voxel HEX8 mesh: the per-element geometry file and the interface law. "
            "Quasi-static small strain, full HEX8, f64."
        ),
    )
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
            "for xi = 0). Covers every law of the unified family, canonical cards included, not "
            "only the PF-CZM presets (whose floor is a largest length scale b). Their damage "
            "jumps from 0 at onset; the run warns instead of failing validation and records the "
            "override in run_metadata.json."
        ),
    )

    @model_validator(mode="after")
    def _require_experimental_opt_in(self) -> SimConfig:
        """Refuse experimental options set without ``allow_experimental: true``, naming each path."""
        require_experimental_opt_in(self, allowed=self.allow_experimental)
        return self

    @model_validator(mode="after")
    def _check_pf_onset_convexity(self) -> SimConfig:
        """Onset-convexity floor (error unless overridden) and advisories (warnings)."""
        check_pf_onset_convexity(self.materials, allow_nonconvex=self.allow_pfczm_nonconvex_onset)
        return self

    @model_validator(mode="after")
    def _admit_decomposition(self) -> SimConfig:
        """Refuse a decomposition for combinations that have no distributed implementation."""
        from tifem.parallel.admission import centroid_slab_refusals, refusal_message

        reasons = centroid_slab_refusals(self)
        if reasons:
            raise ValueError(refusal_message(reasons))
        return self

    @model_validator(mode="after")
    def _validate_composite_boxel_scope(self) -> SimConfig:
        """Keep ``composite_boxel`` to the route that runs it (``composite_boxel.scope_problems``)."""
        if self.composite_boxel is None:
            return self
        from tifem.Sim_managers.config.composite_boxel import scope_problems

        problems = scope_problems(self)
        if problems:
            raise ValueError("composite_boxel: " + "; ".join(problems) + ".")
        return self

    @model_validator(mode="after")
    def _refuse_return_map_closure_on_degraded_elastic_route(self) -> SimConfig:
        """Refuse ``deviatoric_spall_closure: mean_stress_unilateral`` where nothing applies it.

        The closure lives in the plastic (``EVP_Uni``) and GTN return maps. A configuration with
        no ``Plastic`` card and no GTN damage runs the degraded-elastic phase-field integrator,
        whose stress is ``g(phi) C : eps`` and never calls a return map, so the closure would be
        silently ignored.
        """
        from tifem.Sim_managers.config.predicates import has_gtn, has_plasticity

        cards = [
            card.id
            for card in self.materials
            if card.PF_model is not None
            and card.PF_model.deviatoric_spall_closure == "mean_stress_unilateral"
        ]
        if not cards or has_plasticity(self) or has_gtn(self):
            return self
        raise ValueError(
            f"material(s) {cards}: PF_model.deviatoric_spall_closure='mean_stress_unilateral' "
            "acts in the plastic and GTN return maps only; this configuration has no Plastic "
            "card or GTN damage, so it runs the degraded-elastic phase-field route (sigma = "
            "g(phi) C : eps), where the closure would be ignored. Remove it, or on the elastic "
            "route use a tension/compression split: PF_model.pf_type and "
            "mechanical_degradation 'modal_amor' (Amor on an isotropic stiffness) or "
            "mechanical_degradation 'spectral' (Miehe), both experimental "
            "(allow_experimental: true)."
        )

    @model_validator(mode="after")
    def _validate_mechanical_split_envelope(self) -> SimConfig:
        """Keep the spectral / modal-Amor splits on the route that implements them.

        Implemented: quasi-static, small strain, ``disp_pf`` degraded-elastic mechanics
        (``type: Elastic`` with an isotropic ``Elastic`` block), f64, no eigenstrain, HEX8 or
        HEX20 or the other standard elements. Refused, naming the reason: total-Lagrangian or
        updated-Lagrangian kinematics (the split is a small-strain law), explicit or implicit
        dynamics (the explicit VPF and dynamic routes do not call the split), plastic, GTN, EOS,
        hyperelastic, anisotropic or oriented materials, and a ``damage.pf_type`` that does not
        name the card's drive.
        """
        cards = [
            (card, card.PF_model)
            for card in self.materials
            if card.PF_model is not None
            and (
                card.PF_model.pf_type in _EXPERIMENTAL_SPLIT_VALUES
                or card.PF_model.mechanical_degradation in _EXPERIMENTAL_SPLIT_VALUES
            )
        ]
        if not cards:
            return self
        mechanics = self.physics.mechanics
        damage = self.physics.damage
        route = []
        if mechanics.analysis_type != "quasi_static":
            route.append(
                f"analysis_type='{mechanics.analysis_type}' (quasi_static only: the explicit "
                "VPF and implicit dynamic routes do not call the split)"
            )
        if mechanics.formulation != "small_strain":
            route.append(
                f"formulation='{mechanics.formulation}' (small_strain only: the split is a "
                "small-strain law)"
            )
        if getattr(mechanics, "eigenstrains", None):
            route.append("physics.mechanics.eigenstrains (not verified with the split)")
        if self.optimization.ti_type != "f64":
            route.append(f"optimization.ti_type='{self.optimization.ti_type}' (f64 only)")
        if damage is None or not damage.enabled or damage.model != "phase_field":
            route.append("physics.damage must enable model='phase_field'")
        for card, pf in cards:
            label = f"material id={card.id}"
            if card.type != "Elastic" or card.Plastic is not None:
                route.append(f"{label}: type='{card.type}' (type: Elastic without Plastic only)")
            for block in ("GTN", "EOS", "HyperElastic", "Cohesive", "Behaviour", "Criterion"):
                if getattr(card, block) is not None:
                    route.append(f"{label}: {block} block")
            if not isinstance(card.Elastic, ElasticParams):
                route.append(f"{label}: needs an isotropic Elastic block")
            if card.orientation is not None:
                route.append(f"{label}: orientation (oriented materials are not supported)")
            if damage is not None and damage.pf_type not in (None, pf.pf_type):
                route.append(
                    f"{label}: physics.damage.pf_type='{damage.pf_type}' differs from "
                    f"PF_model.pf_type='{pf.pf_type}'"
                )
        if route:
            raise ValueError(
                "The experimental spectral / modal-Amor phase-field split runs on the "
                "quasi-static small-strain degraded-elastic route only; refused: "
                + "; ".join(route)
            )
        return self

    @model_validator(mode="after")
    def _validate_eigenstrains(self) -> SimConfig:
        """Check the eigenstrain switches against the material cards.

        ``thermal`` needs a ``stress_free_temperature`` on every card with nonzero expansion
        and a driving temperature: the nodal field with ``physics.thermal.enabled``; without
        it, the adiabatic Gauss-point temperature, which the plastic state of rate-form plastic
        cards carries (quasi-static, implicit-dynamic or explicit-dynamic analysis; the operator
        factory names the route when another one is selected). An expanding card without a
        Plastic block takes it only beside such cards, whose state covers every element. The orthotropic coefficients and the stress-free
        temperature are read only through that switch, so setting them without it is refused
        rather than silently ignored.
        """
        listed = self.physics.mechanics.eigenstrains
        thermal_on = "thermal" in listed
        if thermal_on and not getattr(self.physics.thermal, "enabled", False):
            mechanics = self.physics.mechanics
            not_plastic = [
                card.id
                for card in self.materials
                if card.Plastic is None
                and card.Thermal is not None
                and (
                    card.Thermal.thermal_expansion != 0.0
                    or any(a != 0.0 for a in card.Thermal.thermal_expansion_principal or ())
                )
            ]
            if not_plastic and all(card.Plastic is None for card in self.materials):
                raise ValueError(
                    "physics.mechanics.eigenstrains: [thermal] with physics.thermal.enabled: "
                    "false is driven by the adiabatic Gauss-point temperature, which only "
                    "rate-form plastic cards carry, and no card has a Plastic block (analysis_type="
                    f"'{mechanics.analysis_type}', expanding cards without a Plastic block: "
                    f"{not_plastic}). Enable physics.thermal for a nodal temperature."
                )
        for card in self.materials:
            thermal = card.Thermal
            if thermal is None:
                continue
            principal = thermal.thermal_expansion_principal
            if principal is not None and thermal.thermal_expansion != 0.0:
                raise ValueError(
                    f"material {card.id}: Thermal.thermal_expansion and "
                    "Thermal.thermal_expansion_principal are exclusive."
                )
            if not thermal_on:
                for name in ("thermal_expansion_principal", "stress_free_temperature"):
                    if getattr(thermal, name) is not None:
                        raise ValueError(
                            f"material {card.id}: Thermal.{name} is read only when "
                            "physics.mechanics.eigenstrains lists 'thermal'."
                        )
                continue
            expands = thermal.thermal_expansion != 0.0 or (
                principal is not None and any(a != 0.0 for a in principal)
            )
            if expands and thermal.stress_free_temperature is None:
                raise ValueError(
                    f"material {card.id}: physics.mechanics.eigenstrains lists 'thermal' and the "
                    "card has a nonzero thermal expansion, but no Thermal.stress_free_temperature "
                    "[K]. It has no default: set the temperature at which this material is "
                    "stress-free (T_ref is the Johnson-Cook / Voce softening reference, not this)."
                )
        return self

    @model_validator(mode="after")
    def _validate_damage_solver_required(self) -> SimConfig:
        """Require ``solver.damage`` for phase field with ``solver_approach='damage_solver'``."""
        damage = self.physics.damage
        if (
            damage is not None
            and damage.enabled
            and damage.model == "phase_field"
            and damage.solver_approach == "damage_solver"
            and self.solver.damage is None
        ):
            raise ValueError(
                "solver.damage config is required when damage.solver_approach='damage_solver'"
            )
        return self

    @model_validator(mode="after")
    def _validate_tl_tangent_linear_solver(self) -> SimConfig:
        """An unsymmetric TL tangent (``'exact'``, ``'consistent'``) refuses the symmetric Krylov solvers."""
        mechanics = self.physics.mechanics
        if mechanics is None:
            return self
        consistent = mechanics.tl_tangent == "consistent"
        if not (consistent or mechanics.tl_tangent_effective()):
            return self
        linear_solver = self.solver.mechanical.linear_solver
        if linear_solver in _SYMMETRIC_KRYLOV_SOLVERS:
            detail = (
                "(the full derivative of the discrete Hughes-Winget step)"
                if consistent
                else "(the S (x) C^-1 pull-back term, or the PK1 tangent of the history route, #929)"
            )
            raise ValueError(
                f"physics.mechanics.tl_tangent='{mechanics.tl_tangent}' assembles an unsymmetric "
                f"tangent {detail}, but solver.mechanical.linear_solver="
                f"'{linear_solver}' requires a symmetric operator. Set linear_solver to one of "
                f"{sorted(_NONSYMMETRIC_KRYLOV_SOLVERS)}, or keep tl_tangent='symmetric'."
            )
        if consistent and self.solver.mechanical.type != "newton_krylov":
            raise ValueError(
                "physics.mechanics.tl_tangent='consistent' requires "
                "solver.mechanical.type='newton_krylov'."
            )
        dump = self.output.element_dump
        if consistent and dump is not None and dump.enabled and "C_PK2" in dump.quantities:
            raise ValueError(
                "physics.mechanics.tl_tangent='consistent' cannot dump C_PK2: that 6x6 tangent "
                "is the stretch linearisation of the other variants, not the assembled dP/dF. "
                "Set output.element_dump.quantities to a subset of ['F', 'PK2']."
            )
        return self

    @model_validator(mode="after")
    def _validate_pressure_loads_explicit(self) -> SimConfig:
        """Pressure loads are assembled by the explicit-dynamic strategies only."""
        analysis = self.physics.mechanics.analysis_type
        for load in self.boundary_conditions.loads:
            if load.type == "pressure" and analysis != "explicit_dynamic":
                raise ValueError(
                    f"pressure load on '{load.region}' requires analysis_type='explicit_dynamic'; "
                    f"got '{analysis}'"
                )
        return self

    @model_validator(mode="after")
    def _validate_contact_after_ramp(self) -> SimConfig:
        """``after_ramp='contact'`` is enforced by the explicit-dynamic strategies only."""
        if self.physics.mechanics.analysis_type == "explicit_dynamic":
            return self
        for dbc in self.boundary_conditions.dirichlet:
            if dbc.after_ramp == "contact":
                raise ValueError(
                    "after_ramp='contact' requires analysis_type='explicit_dynamic'; got "
                    f"'{self.physics.mechanics.analysis_type}' (region '{dbc.region}')"
                )
        return self

    @model_validator(mode="after")
    def _validate_dirichlet_fields_applied(self) -> SimConfig:
        """Refuse a Dirichlet entry that no solver of this run applies.

        The boundary factory builds a constraint for every entry, but each field is read by one
        solver only: ``displacement`` by the mechanical solve, ``velocity`` by explicit dynamics
        (as the nodal velocity) and implicit dynamics (through the Newmark displacement update),
        ``temperature`` by the thermal solve, ``phase_field`` by the phase-field solve of a
        phase-field damage run (the spall driver under ``pf_type: coupled``) and
        ``phase_field_shear`` by the shear driver of a coupled run; phase values must lie in
        [0, 1]. An entry outside these cases would be dropped without notice, so it is an
        error. The component factory refuses a phase entry whose driver the run does not build.
        """
        mechanics = self.physics.mechanics
        thermal_on = self.physics.thermal is not None and self.physics.thermal.enabled
        for index, dbc in enumerate(self.boundary_conditions.dirichlet):
            reason = None
            if dbc.field in {"displacement", "velocity"} and not mechanics.enabled:
                reason = "physics.mechanics is disabled, so no mechanical solve reads it"
            elif dbc.field == "velocity" and mechanics.analysis_type == "quasi_static":
                reason = (
                    "a quasi-static solve has no velocity; prescribe the displacement "
                    "(field: displacement, e.g. a ramp) instead"
                )
            elif (
                dbc.field == "velocity"
                and mechanics.analysis_type == "implicit_dynamic"
                and self.solver.newmark.gamma == 0.0
            ):
                reason = (
                    "with solver.newmark.gamma = 0 the Newmark step velocity does not depend on "
                    "the displacement, so it cannot be prescribed; use gamma > 0"
                )
            elif dbc.field == "temperature" and not thermal_on:
                reason = "it is applied by the thermal solve only; set physics.thermal.enabled"
            elif dbc.field in {"phase_field", "phase_field_shear"}:
                reason = _phase_dirichlet_refusal(self.physics.damage, dbc)
            if reason is not None:
                raise ValueError(
                    f"boundary_conditions.dirichlet[{index}] (field '{dbc.field}', region "
                    f"'{dbc.region}') would be ignored: {reason}."
                )
        return self

    @model_validator(mode="after")
    def _warn_one_point_hex8_several_cards(self) -> SimConfig:
        """Warn that one-point HEX8 with several material cards resists no hourglass mode.

        Hourglass control binds a single elastic law, so the schema allows it for one material
        only; with several cards the one-point element runs unstabilised and its twelve
        zero-energy modes per element are free. A motion that excites none of them (an affine
        field, a laterally held column) is still computed correctly, so this warns instead of
        refusing.
        """
        mesh = self.mesh
        if (
            self.physics.mechanics.enabled
            and len(self.materials) > 1
            and mesh.element_type == "hex8"
            and mesh.integration == "reduced"
        ):
            warnings.warn(
                f"mesh.integration='reduced' on HEX8 with {len(self.materials)} material cards: "
                "hourglass control is not available with several material cards, so the "
                "one-point element's zero-energy (hourglass) modes are not resisted. Use "
                "integration: full unless the loading cannot excite them.",
                UserWarning,
                stacklevel=2,
            )
        return self

    @model_validator(mode="after")
    def _validate_initial_velocity_dynamic(self) -> SimConfig:
        """``initial_velocity`` seeds dynamic mechanics only; a quasi-static or thermal-only
        run has no inertia to carry it and would drop it."""
        entries = self.boundary_conditions.initial_velocity
        mechanics = self.physics.mechanics
        if not entries:
            return self
        if not mechanics.enabled or mechanics.analysis_type not in {
            "explicit_dynamic",
            "implicit_dynamic",
        }:
            analysis = mechanics.analysis_type if mechanics.enabled else "mechanics disabled"
            regions = ", ".join(repr(entry.region) for entry in entries)
            raise ValueError(
                "boundary_conditions.initial_velocity (regions "
                f"{regions}) requires physics.mechanics.analysis_type 'explicit_dynamic' or "
                f"'implicit_dynamic'; got '{analysis}'. A quasi-static solve has no inertia, "
                "so the velocity would be ignored: remove it, or prescribe the motion with a "
                "displacement or velocity Dirichlet condition."
            )
        return self

    @model_validator(mode="after")
    def _validate_explicit_damage_approach(self) -> SimConfig:
        """``solver_approach='explicit'`` needs explicit dynamics, phase field and ``pf_viscosity > 0``.

        Warns that ``solver.damage`` is ignored (single forward pass).
        """
        damage = self.physics.damage
        overrides = any(
            getattr(card.PF_model, "explicit_time_viscosity", None) is not None
            for card in self.materials
        )
        if overrides and not (
            damage is not None
            and damage.enabled
            and damage.model == "phase_field"
            and damage.pf_type == "spall"
            and damage.solver_approach == "explicit"
            and 0.0 < damage.pf_viscosity < math.inf
            and not damage.erosion.enabled
            and self.physics.mechanics.analysis_type == "explicit_dynamic"
            and not getattr(self.physics.thermal, "enabled", False)
            and self.mesh.element_type == "hex8"
            and len(self.materials) == 2
            and all(
                card.type == "JohnsonCook"
                and card.EOS is None
                and card.PF_model is not None
                and card.PF_model.pf_type == "spall"
                for card in self.materials
            )
        ):
            raise ValueError(
                "explicit_time_viscosity requires two active non-EOS Johnson–Cook spall owners "
                "on the grouped explicit HEX8 route without erosion"
            )
        subcycling = self.solver.time.damage_subcycling
        if subcycling.enabled and (
            damage is None
            or not damage.enabled
            or damage.solver_approach != "explicit"
            or damage.model != "phase_field"
        ):
            raise ValueError(
                "solver.time.damage_subcycling.enabled needs the forward-Euler phase-field "
                "route: damage.enabled with model='phase_field' and solver_approach='explicit'"
            )
        if damage is None or damage.solver_approach != "explicit":
            return self

        if self.physics.mechanics.analysis_type != "explicit_dynamic":
            raise ValueError(
                "solver_approach='explicit' requires analysis_type='explicit_dynamic'; "
                f"got '{self.physics.mechanics.analysis_type}'"
            )

        if damage.model != "phase_field" and not uses_partial_explicit_spall(self.physics):
            raise ValueError(
                "solver_approach='explicit' requires damage.model='phase_field' "
                "or single-spall damage.model='auto'; "
                f"got '{damage.model}'"
            )

        # forward-Euler stability needs viscous regularisation
        if damage.pf_viscosity <= 0:
            raise ValueError(
                "solver_approach='explicit' requires pf_viscosity > 0 "
                "(viscous regularisation η is needed for forward-Euler stability); "
                f"got pf_viscosity={damage.pf_viscosity}"
            )

        # coupled: the ASB (runtime SHEAR) driver needs pf_viscosity_asb > 0 too
        if damage.pf_type == "coupled" and damage.pf_viscosity_asb <= 0:
            raise ValueError(
                "solver_approach='explicit' with pf_type='coupled' requires "
                "pf_viscosity_asb > 0 (ASB driver eta_s needed for the SHEAR "
                "forward-Euler sweep and Mass_phi_shear lumped mass); "
                f"got pf_viscosity_asb={damage.pf_viscosity_asb}"
            )

        if self.solver.damage is not None:
            warnings.warn(
                "solver.damage is set but solver_approach='explicit' performs a "
                "single forward-Euler pass — stagger_tol, max_stagger, and phi_solver "
                "knobs in solver.damage are ignored.",
                UserWarning,
                stacklevel=2,
            )

        return self

    @model_validator(mode="after")
    def _validate_erosion_route(self) -> SimConfig:
        """``damage.erosion`` runs on the explicit TL phase-field route only; refuse it elsewhere."""
        damage = self.physics.damage
        if damage is None or not damage.erosion.enabled:
            return self
        mechanics = self.physics.mechanics
        if mechanics.analysis_type != "explicit_dynamic":
            raise ValueError(
                "damage.erosion requires analysis_type='explicit_dynamic' (got "
                f"'{mechanics.analysis_type}'): an implicit solve has no lumped mass to remove "
                "and a deleted element leaves its stiffness singular. Disable erosion for "
                "implicit and quasi-static runs."
            )
        if not damage.enabled or damage.model != "phase_field":
            raise ValueError(
                "damage.erosion erodes phase-field elements: it requires damage.enabled with "
                f"model='phase_field' (got enabled={damage.enabled}, model='{damage.model}'); "
                "GTN deletion is set by gp_failure_fraction / ramp_window."
            )
        if mechanics.formulation != "total_lagrangian":
            raise ValueError(
                "damage.erosion requires physics.mechanics.formulation='total_lagrangian' "
                f"(got '{mechanics.formulation}')."
            )
        if damage.erosion.field == "shear" and damage.pf_type != "coupled":
            raise ValueError(
                "damage.erosion.field='shear' needs the shear phase field of pf_type='coupled' "
                f"(got pf_type='{damage.pf_type}')."
            )
        return self

    @model_validator(mode="after")
    def _validate_explicit_thermal_damage(self) -> SimConfig:
        """Refuse the explicit phase-field settings the thermo-mechanical stagger does not run.

        With ``physics.thermal.enabled`` an explicit run goes through the stagger, which steps
        the mechanics with the strategy the same run without the thermal PDE uses: the explicit
        phase-field strategy (``solver_approach`` ``history`` or ``damage_solver``) with its
        stagger iteration and element erosion. The forward-Euler phase-field strategy
        (``solver_approach='explicit'``) is not one of its steppers: its reaction-limited dt,
        in-place phase-field archive and grouped per-material trial are not wired into the
        stagger's state archive. ``solver.n_phi_skip > 1`` is refused because the explicit
        phase-field step solves the phase field every step, as on the plain route.
        """
        thermal, damage = self.physics.thermal, self.physics.damage
        if (
            not getattr(thermal, "enabled", False)
            or damage is None
            or not damage.enabled
            or self.physics.mechanics.analysis_type != "explicit_dynamic"
        ):
            return self
        if damage.solver_approach == "explicit":
            raise ValueError(
                "damage.solver_approach='explicit' (forward-Euler phase field) is not supported "
                "with physics.thermal.enabled on explicit dynamics: the thermo-mechanical "
                "stagger steps the mechanics with the explicit phase-field strategy of "
                "solver_approach 'history' or 'damage_solver', and the forward-Euler strategy "
                "(reaction-limited dt, in-place phase-field archive, grouped per-material "
                "trial) is not wired into the stagger's state archive. Use solver_approach "
                "'history' or 'damage_solver', or disable the thermal physics."
            )
        if damage.model == "phase_field" and self.solver.n_phi_skip != 1:
            raise ValueError(
                f"solver.n_phi_skip={self.solver.n_phi_skip} is not supported with "
                "physics.thermal.enabled on explicit dynamics: the explicit phase-field step "
                "solves the phase field every step, as on the plain explicit route. Use "
                "n_phi_skip: 1."
            )
        return self

    @model_validator(mode="after")
    def _warn_gtn_rate_tangent_with_implicit_solver(self) -> SimConfig:
        """Warn on ``GTN.update_flag='rate_tangent'`` with an implicit mechanical solver.

        The Peirce-Needleman rate tangent is not a consistent Newton tangent; on implicit
        paths use ``update_flag='implicit'`` (Aravas). Separate from the strategy-map combination gate.
        """
        damage = self.physics.damage
        if damage is None or not damage.enabled or damage.model != "gtn":
            return self

        mech_type = self.solver.mechanical.type
        if mech_type == "explicit_central_diff":
            return self

        rate_tangent_mats = [
            m.id
            for m in self.materials
            if m.GTN is not None and m.GTN.update_flag == "rate_tangent"
        ]
        if rate_tangent_mats:
            warnings.warn(
                "GTN.update_flag='rate_tangent' is paired with an implicit "
                f"global mechanical solver (solver.mechanical.type='{mech_type}') "
                f"on material(s) {rate_tangent_mats}. The Peirce-Needleman rate "
                "tangent is a single-step explicit-dynamic tangent, not a "
                "consistent Newton tangent; the outer implicit iteration may "
                "converge slowly or stall. Use update_flag='implicit' (Aravas "
                "return map) for implicit/quasi-static solves, or "
                "solver.mechanical.type='explicit_central_diff' for the rate path.",
                UserWarning,
                stacklevel=2,
            )
        return self

    @model_validator(mode="after")
    def _validate_gtn_cards_need_gtn_damage(self) -> SimConfig:
        """Refuse a GTN card unless ``physics.damage`` enables ``model: gtn``.

        The GTN integrators are selected by the damage block alone; without it a card with a
        ``GTN`` block (or a ``GeneralizedAnisotropicGTN`` behaviour) runs on the plain plastic
        integrator, with no void growth and nothing reported. A thermal-only run (mechanics
        disabled) reads no mechanical law and is not refused.
        """
        if not self.physics.mechanics.enabled:
            return self
        damage = self.physics.damage
        if damage is not None and damage.enabled and damage.model == "gtn":
            return self
        cards = [
            m.id
            for m in self.materials
            if m.GTN is not None
            or getattr(m.Behaviour, "model", None) == "GeneralizedAnisotropicGTN"
        ]
        if not cards:
            return self
        if damage is None:
            got = "physics.damage is absent"
        elif not damage.enabled:
            got = f"physics.damage.enabled=False (model={damage.model!r})"
        else:
            got = f"physics.damage.model={damage.model!r}"
        raise ValueError(
            f"material(s) {cards} carry a GTN law (a GTN block or a GeneralizedAnisotropicGTN "
            f"behaviour), but {got}. The GTN integrators run only with "
            "physics.damage: {enabled: true, model: gtn}; without that key the card would run "
            "on the plain plastic integrator with no void growth. Add the key, or remove the "
            "GTN law from the card."
        )

    @model_validator(mode="after")
    def _validate_anisotropic_criterion_is_wired(self) -> SimConfig:
        """Refuse a material-level anisotropic ``Criterion`` on a card whose return ignores it.

        Only the generalized-GTN integrator (``Behaviour: GeneralizedAnisotropicGTN``) reads the
        material-level ``Criterion``. Every other yielding card is built by ticonstit's
        ``evp`` family (``EVP_Uni``, a ``Plastic`` card), its ``gtn`` family (``GTN_Uni``,
        classical GTN) or its ``hyperelastic`` family (which reads ``HyperElastic.Criterion``
        instead). The EVP and GTN returns are J2 whatever the criterion, on every formulation
        and analysis type, so a ``hill48``, ``yld2004_18p``, ``yld2011_27p`` or ``nixon_j2j3``
        selector there would run as isotropic J2. An elastic card has no return and is not
        refused; neither is a thermal-only run. Wiring the criteria: issue #1082.
        """
        if not self.physics.mechanics.enabled:
            return self
        ignored = []
        for m in self.materials:
            selector = getattr(m.Criterion, "model", "j2")
            if selector == "j2":
                continue
            if getattr(m.Behaviour, "model", None) == "GeneralizedAnisotropicGTN":
                continue
            if m.Plastic is None and m.GTN is None and m.HyperElastic is None:
                continue
            if m.HyperElastic is not None:
                kind = "HyperElastic"
            elif m.GTN is not None:
                kind = "classical GTN"
            else:
                kind = f"{m.type} plastic"
            ignored.append(f"material id={m.id} ({kind} card, Criterion.model={selector!r})")
        if ignored:
            raise ValueError(
                "An anisotropic Criterion is not wired on this route: "
                + "; ".join(ignored)
                + ". The EVP and classical-GTN returns integrate isotropic J2 whatever the "
                "material-level Criterion says, on every formulation and analysis type. The "
                "criterion is honoured by HyperElastic: {model: log_strain_associative, "
                "Criterion: ...} on formulation='total_lagrangian', and by a GTN card with "
                "Behaviour: {model: GeneralizedAnisotropicGTN} on explicit_dynamic "
                "total_lagrangian. Remove the Criterion (J2) or use one of those routes."
            )
        return self

    @model_validator(mode="after")
    def _validate_thermal_solver_required(self) -> SimConfig:
        """Ensure thermal solver config is provided when thermal is enabled."""
        thermal = self.physics.thermal
        if thermal is not None and thermal.enabled and self.solver.thermal is None:
            raise ValueError("solver.thermal config is required when physics.thermal.enabled=True")
        return self

    @model_validator(mode="after")
    def _validate_thermal_skip(self) -> SimConfig:
        """Refuse ``solver.n_T_skip != 1`` when the thermal PDE is solved.

        Every thermal route (the quasi-static stagger, the explicit and implicit dynamic
        couplings and the thermal-only run) advances the temperature by one step of the
        mechanical dt on every ``n_T_skip``-th step and not at all on the others: the
        conduction, boundary heat and the plastic heat of the skipped steps are lost, because
        ``Heat_Source`` holds only the last step's power and the Gauss-point temperature is
        reset to the nodal one after every step. Without thermal physics the setting is not read.
        """
        thermal = self.physics.thermal
        if self.solver.n_T_skip == 1 or thermal is None or not thermal.enabled:
            return self
        raise ValueError(
            f"solver.n_T_skip={self.solver.n_T_skip} is not supported with "
            "physics.thermal.enabled: the thermal step advances the temperature by one "
            "mechanical dt only on every n_T_skip-th step, so the conduction, boundary heat and "
            "plastic heat of the skipped steps are lost (the plastic heat source holds only the "
            "last step's power and the Gauss-point temperature is reset to the nodal one after "
            "every step). Use n_T_skip: 1."
        )

    @model_validator(mode="after")
    def _validate_mcv_thermal_consistency(self) -> SimConfig:
        """For ``implicit_mcv``: every active ``Thermal`` material needs ``tau_relaxation``, and
        ``include_dsource_dt`` is forbidden under staggered coupling (the term is identically zero).
        """
        solver_thermal = self.solver.thermal
        if solver_thermal is None or solver_thermal.type != "implicit_mcv":
            return self

        missing = [
            m.id
            for m in self.materials
            if m.Thermal is not None and m.Thermal.enabled and m.Thermal.tau_relaxation is None
        ]
        if missing:
            raise ValueError(
                "solver.thermal.type='implicit_mcv' requires Thermal.tau_relaxation "
                f"on every active Thermal material; missing on material(s): {missing}"
            )

        thermal = self.physics.thermal
        if (
            solver_thermal.include_dsource_dt
            and thermal is not None
            and thermal.coupling == "staggered"
        ):
            raise ValueError(
                "solver.thermal.include_dsource_dt=True is invalid under staggered "
                "thermal coupling: the plastic source is piecewise-constant over the "
                "thermal sub-step, so tau*ds/dt vanishes. Use sequential/monolithic "
                "coupling for the source-rate term."
            )
        return self

    @model_validator(mode="after")
    def _validate_density_required_for_dynamics(self) -> SimConfig:
        """Raise "no density from any source" for explicit_dynamic / implicit_dynamic without a density (cohesive included)."""
        from tifem.Sim_managers.config.predicates import material_resolves_density

        analysis = self.physics.mechanics.analysis_type
        if analysis not in {"explicit_dynamic", "implicit_dynamic"}:
            return self

        missing = [m.id for m in self.materials if not material_resolves_density(m)]
        if missing:
            raise ValueError(
                f"analysis_type={analysis!r} requires a density on every material "
                f"for mass assembly / CFL, but material(s) {missing} have no density "
                f"from any source (Physical.rho, Elastic.rho, or EOS.rho0 are all "
                f"unset)."
            )
        return self

    @model_validator(mode="after")
    def _validate_cp_required_for_plastic_work(self) -> SimConfig:
        """``Plastic`` / ``GTN`` materials need a specific heat, even when adiabatic (else 0/0 -> NaN)."""
        from tifem.Sim_managers.config.predicates import (
            material_requires_specific_heat,
            material_resolves_specific_heat,
        )

        missing = [
            m.id
            for m in self.materials
            if material_requires_specific_heat(m) and not material_resolves_specific_heat(m)
        ]
        if missing:
            raise ValueError(
                "every material with a Plastic or GTN block must resolve a specific "
                "heat for plastic-work heating (Physical.cp or Thermal.specific_heat); "
                f"missing on material(s): {missing}"
            )
        return self

    @model_validator(mode="after")
    def _validate_no_energy_minimiser(self) -> SimConfig:
        """Refuse ``lbfgs`` and ``fr_ncg`` as the mechanical solver.

        Both minimise an energy through an objective and its gradient, but tifem assembles a
        residual and a tangent only: no route supplies the energy (a rate-form plastic law has
        no stored potential). The quasi-static step would fail on the missing residual
        interface, and implicit dynamics would run its Newton loop instead of the requested
        method, so the configuration is refused here for every route.
        """
        solver_type = self.solver.mechanical.type
        if solver_type in ("lbfgs", "fr_ncg"):
            raise ValueError(
                f"solver.mechanical.type={solver_type!r} is not available in tifem: it minimises "
                "an energy, and tifem assembles a residual and tangent only. Available: "
                "newton_krylov or newton_raphson for quasi_static and implicit_dynamic, "
                "explicit_central_diff for explicit_dynamic."
            )
        return self

    @model_validator(mode="after")
    def _validate_explicit_needs_dynamic(self) -> SimConfig:
        """``explicit_central_diff`` requires ``analysis_type='explicit_dynamic'``.

        A structural check only; physics combinations belong to the strategy map
        (see lesson L009).
        """
        mech = self.physics.mechanics
        solver_type = self.solver.mechanical.type
        if solver_type == "explicit_central_diff" and mech.analysis_type != "explicit_dynamic":
            raise ValueError(
                "explicit_central_diff solver requires analysis_type='explicit_dynamic'"
            )
        return self

    @model_validator(mode="after")
    def _validate_no_monolithic_coupling(self) -> SimConfig:
        """Reject monolithic coupling (not yet implemented)."""
        if self.physics.coupling_mode == "monolithic":
            raise NotImplementedError(
                "Monolithic coupling is not yet implemented. Use 'staggered' coupling mode instead."
            )
        thermal = self.physics.thermal
        if thermal is not None and thermal.coupling == "monolithic":
            raise NotImplementedError(
                "Monolithic thermal coupling is not yet implemented. "
                "Use 'sequential' or 'staggered' instead."
            )
        damage = self.physics.damage
        if damage is not None and damage.coupling == "monolithic":
            raise NotImplementedError(
                "Monolithic damage coupling is not yet implemented. Use 'staggered' instead."
            )
        return self

    @model_validator(mode="after")
    def _validate_anisotropic_elastic_requires_total_lagrangian(self) -> SimConfig:
        """``Elastic.model='anisotropic'`` requires ``total_lagrangian`` (see lesson L010)."""
        formulation = self.physics.mechanics.formulation
        if formulation == "total_lagrangian":
            return self
        for mat in self.materials:
            if mat.Elastic is not None and mat.Elastic.model == "anisotropic":
                raise ValueError(
                    f"Elastic.model='anisotropic' is not supported with "
                    f"physics.mechanics.formulation='{formulation}'. "
                    "Anisotropic elastic is currently implemented only via the "
                    "total_lagrangian oriented route (eval_pk2 / C_pattern2). "
                    "The small_strain and updated_lagrangian paths consume "
                    "get_Lmat directly, which uses a different Voigt convention "
                    "(Pattern-1, shear columns NOT ×2) than ElasticIsotropic "
                    "(Pattern-2, 2·mu on shear diagonal) — a silent ~2× "
                    "shear-stiffness under-count. Switch to "
                    "formulation='total_lagrangian' or use an isotropic "
                    "Elastic model for small_strain/updated_lagrangian runs."
                )
        return self

    @model_validator(mode="after")
    def _validate_elastic_field(self) -> SimConfig:
        """Restrict ``Elastic.model='field'`` to the routes that consume it.

        Needs TL or small strain (no orientation under small strain), ``type='Elastic'``, no
        damage, and a single material: only the elastic integrator reads the indexed law.
        """
        field_mats = [
            m for m in self.materials if m.Elastic is not None and m.Elastic.model == "field"
        ]
        if not field_mats:
            return self
        formulation = self.physics.mechanics.formulation
        if formulation not in ("total_lagrangian", "small_strain"):
            raise ValueError(
                "Elastic.model='field' requires physics.mechanics.formulation="
                f"'total_lagrangian' or 'small_strain' (got '{formulation}'): the "
                "per-Gauss-point stiffness law exposes only the indexed eval_pk2_gp "
                "(finite strain) and get_Lmat_gp (small strain) routes."
            )
        if formulation == "small_strain":
            for m in field_mats:
                if m.orientation is not None:
                    raise ValueError(
                        f"Elastic.model='field' with formulation='small_strain' does not "
                        f"support an orientation palette (material {m.id}): the "
                        "small-strain kernels do not rotate the stiffness. Give the "
                        "field in the global frame, or use formulation='total_lagrangian'."
                    )
        for m in field_mats:
            if m.type != "Elastic":
                raise ValueError(
                    f"Elastic.model='field' requires type='Elastic' (material {m.id} has "
                    f"type='{m.type}'); plastic models do not consume the field."
                )
        if len(self.materials) != 1:
            raise ValueError(
                "Elastic.model='field' must be the only material "
                f"(got {len(self.materials)}); the elastic TL route assembles every "
                "element with the single bound law."
            )
        damage = self.physics.damage
        if damage is not None and getattr(damage, "enabled", False):
            raise ValueError(
                "Elastic.model='field' does not support physics.damage (the phase-field "
                "integrators read a constant get_Lmat stiffness)."
            )
        return self

    @model_validator(mode="after")
    def _warn_unbounded_history_phase_field(self) -> SimConfig:
        """Warn when the linear history increment runs a law that needs the [d_old, 1] box.

        ``solver_approach='history'`` with ``phi_solver.type='cg'`` takes one unconstrained
        Newton increment; only the lower bound ``d >= d_old`` is enforced afterwards. That is
        sound for AT2 (``xi = 0``, also ``model='at2_miehe'``: convex, d < 1 for finite H) but
        not for AT1 (``xi = 1``, whose sub-threshold increment is unbounded below) or PF-CZM
        (``xi = 2``, which ``model='wu_pfczm'`` and ``'zhang_spall_pfczm'`` force: non-convex,
        indefinite ``K_phi``), where ``d`` can leave [0, 1]. A box ``phi_solver.type`` (fista,
        pdas_cg, pdas_vi, hybrid) keeps the history drive and solves on [d_old, 1] with
        tisolvers.
        """
        damage = self.physics.damage
        if (
            damage is None
            or not damage.enabled
            or damage.model != "phase_field"
            or damage.solver_approach != "history"
        ):
            return self
        dmg_solver = self.solver.damage
        phi_solver = getattr(dmg_solver, "phi_solver", None) if dmg_solver is not None else None
        if getattr(phi_solver, "type", "cg") != "cg":
            return self
        laws: list[str] = []
        for mat in self.materials:
            pf = mat.PF_model
            if pf is None or pf.params is None:
                continue
            params = pf.params
            subs = (
                [("asb", params.asb), ("spall", params.spall)]
                if isinstance(params, CoupledPFParams)
                else [(pf.pf_type, params)]
            )
            for name, sub in subs:
                if sub is None:
                    continue
                if sub.model == "zhang_spall_pfczm" or sub.xi != 0.0:
                    laws.append(f"material {mat.id} {name} (model={sub.model}, xi={sub.xi:g})")
        if laws:
            warnings.warn(
                "physics.damage.solver_approach='history' with phi_solver.type='cg' takes an "
                f"unconstrained phase-field increment, but {', '.join(laws)} is not AT2 (xi=0), "
                "so the damage can leave [0, 1]. Set solver.damage.phi_solver.type='fista' "
                "(or pdas_cg / pdas_vi / hybrid) to solve on [d_old, 1] with the history drive.",
                UserWarning,
                stacklevel=2,
            )
        return self

    @model_validator(mode="after")
    def _validate_generated_plasticity_scope(self) -> SimConfig:
        """Admit a generated plasticity law only on the routes its tests cover.

        Covered, small-strain or total-Lagrangian, f64, without damage or eigenstrains: one
        card on quasi-static, explicit or implicit dynamics, with the staggered thermal PDE
        on quasi-static or explicit mechanics; several J2 plastic cards (generated or typed)
        on the grouped quasi-static and explicit rate-form routes, without the thermal PDE.
        The other axes have no generated-law test.
        """
        generated = [
            card for card in self.materials if isinstance(card.Plastic, GeneratedPlasticParams)
        ]
        if not generated:
            return self
        card = generated[0]
        prefix = f"material id={card.id} names the generated plasticity law {card.type!r}, which"
        mech = self.physics.mechanics
        thermal = self.physics.thermal
        if len(self.materials) > 1:
            # Several cards select the grouped per-material rate-form routes; they are
            # verified with generated laws for J2 plastic owners on quasi-static and explicit
            # mechanics without the thermal PDE.
            extra_blocks = ("GTN", "EOS", "PF_model", "HyperElastic", "Cohesive")
            mixed = [
                other.id
                for other in self.materials
                if other.Plastic is None or any(getattr(other, n) is not None for n in extra_blocks)
            ]
            if mixed:
                raise ValueError(
                    f"{prefix} shares the mesh with material ids {mixed}; with several cards "
                    "every card must be a J2 plastic card (a Plastic block and no GTN, EOS, "
                    "PF_model, HyperElastic or Cohesive block)."
                )
            if mech.analysis_type not in ("quasi_static", "explicit_dynamic"):
                raise ValueError(
                    f"{prefix} runs with several cards on quasi-static or explicit-dynamic "
                    f"mechanics only (got {mech.analysis_type!r})."
                )
            if thermal is not None and thermal.enabled:
                raise ValueError(
                    f"{prefix} runs with several cards without the thermal PDE only: the "
                    "grouped checked Fourier coupling is verified for PowerLawModel cards."
                )
        if mech.formulation not in ("small_strain", "total_lagrangian"):
            raise ValueError(
                f"{prefix} runs with physics.mechanics.formulation 'small_strain' or "
                f"'total_lagrangian' only (got {mech.formulation!r})."
            )
        if self.optimization.ti_type != "f64":
            raise ValueError(f"{prefix} is verified in f64 only (optimization.ti_type='f64').")
        damage = self.physics.damage
        if damage is not None and damage.enabled:
            raise ValueError(f"{prefix} does not support physics.damage.")
        if thermal is not None and thermal.enabled and mech.analysis_type == "implicit_dynamic":
            raise ValueError(
                f"{prefix} runs the thermal PDE (physics.thermal.enabled) with quasi-static or "
                "explicit-dynamic mechanics only; implicit dynamics with the thermal stagger "
                "has no generated-law test."
            )
        if mech.eigenstrains:
            raise ValueError(f"{prefix} does not support physics.mechanics.eigenstrains.")
        return self

    @model_validator(mode="after")
    def _validate_hourglass_tangent_route(self) -> SimConfig:
        """Restrict ``mesh.hourglass_tangent='factored'`` to the route that implements it.

        Small-strain elasticity with an implicit analysis: there K_h is constant and the
        elastic integrator serves every consumer of the tangent from the factors. The
        total-Lagrangian tangent depends on the element rotation, the plastic integrator
        assembles K_h, and explicit dynamics applies no tangent; a config that names the
        factored form on one of these fails here instead of running in assembled form.
        """
        if self.mesh.hourglass_tangent != "factored":
            return self
        prefix = "mesh.hourglass_tangent='factored'"
        mech = self.physics.mechanics
        if mech.formulation != "small_strain":
            raise ValueError(
                f"{prefix} requires physics.mechanics.formulation='small_strain' (got "
                f"'{mech.formulation}'): the total-Lagrangian stabilisation tangent depends on "
                "the element rotation and is available in assembled form only."
            )
        if mech.analysis_type == "explicit_dynamic":
            raise ValueError(
                f"{prefix} does not apply to analysis_type='explicit_dynamic', which applies "
                "no tangent; remove the key or use an implicit analysis."
            )
        types = sorted({mat.type for mat in self.materials})
        if types != ["Elastic"]:
            raise ValueError(
                f"{prefix} is implemented for type='Elastic' materials only (got {types}): "
                "the plastic integrator applies the stabilisation tangent in assembled form."
            )
        return self

    @model_validator(mode="after")
    def _validate_hourglass_control_envelope(self) -> SimConfig:
        """Restrict ``mesh.hourglass_control`` to its supported envelope.

        Single-physics mechanics in f64 with one isotropic material: ``type: Elastic`` on the
        small-strain or SVK total-Lagrangian route (any analysis type), or a small-strain
        quasi-static J2 power-law material (``PowerLawSimp`` / ``PowerLawModel``) with the
        elastic stabilisation. Or the explicit total-Lagrangian phase-field route
        (``MechanicalVPFIntegrator``) with a ``JohnsonCook`` material, with or without an EOS
        (the return then takes its pressure from the EOS), with the incremental state-scaled
        stabilisation. Anything else fails here instead of running
        with a stabilisation whose derivation does not cover it.
        """
        mode = self.mesh.hourglass_control
        if mode == "none":
            return self
        prefix = f"mesh.hourglass_control='{mode}'"
        mech = self.physics.mechanics
        if mech.formulation not in ("small_strain", "total_lagrangian"):
            raise ValueError(
                f"{prefix} requires physics.mechanics.formulation='small_strain' or "
                f"'total_lagrangian' (got '{mech.formulation}')."
            )
        thermal = self.physics.thermal
        damage = self.physics.damage
        if thermal is not None and thermal.enabled:
            raise ValueError(
                f"{prefix} does not support the thermal PDE; disable physics.thermal "
                "(locally adiabatic heating at the Gauss point is supported on the "
                "explicit phase-field route)."
            )
        has_damage = damage is not None and damage.enabled
        if has_damage and damage.model != "phase_field":
            raise ValueError(
                f"{prefix} supports phase-field damage only (physics.damage.model="
                f"'{damage.model}'; GTN is not supported)."
            )
        if self.optimization.ti_type != "f64":
            raise ValueError(f"{prefix} is qualified in f64 only (optimization.ti_type='f64').")
        if len(self.materials) != 1:
            raise ValueError(
                f"{prefix} requires exactly one material (got {len(self.materials)}): the "
                "stabilisation stiffness uses the single bound elastic law."
            )
        mat = self.materials[0]
        if mat.Elastic is None or mat.Elastic.model != "isotropic":
            raise ValueError(
                f"{prefix} requires an isotropic elastic block (material {mat.id}: "
                f"Elastic.model={getattr(mat.Elastic, 'model', None)!r})."
            )
        if has_damage:
            if mech.analysis_type != "explicit_dynamic" or mech.formulation != "total_lagrangian":
                raise ValueError(
                    f"{prefix} with phase-field damage is supported on the explicit "
                    "total-Lagrangian route only (got formulation="
                    f"'{mech.formulation}', analysis_type='{mech.analysis_type}')."
                )
            if mat.type not in _HOURGLASS_EXPLICIT_PF_TYPES or mat.Plastic is None:
                raise ValueError(
                    f"{prefix} on the explicit phase-field route supports material types "
                    f"{sorted(_HOURGLASS_EXPLICIT_PF_TYPES)} with a Plastic block (material "
                    f"{mat.id} has type='{mat.type}')."
                )
            pf_blocks = ("HyperElastic", "GTN", "Cohesive", "Behaviour", "Criterion", "orientation")
            extra_blocks = [name for name in pf_blocks if getattr(mat, name) is not None]
            if extra_blocks:
                raise ValueError(
                    f"{prefix} on the explicit phase-field route supports isotropic J2 "
                    f"Johnson-Cook only; material {mat.id} also sets {extra_blocks}."
                )
            return self
        extra_blocks = [
            name
            for name in (
                "HyperElastic",
                "GTN",
                "EOS",
                "PF_model",
                "Cohesive",
                "Behaviour",
                "Criterion",
                "orientation",
            )
            if getattr(mat, name) is not None
        ]
        if extra_blocks:
            raise ValueError(
                f"{prefix} supports isotropic elasticity and J2 power-law plasticity only; "
                f"material {mat.id} also sets {extra_blocks}."
            )
        if mat.type == "Elastic":
            if mat.Plastic is not None:
                raise ValueError(f"{prefix}: a type='Elastic' material cannot carry Plastic.")
        elif mat.type in _HOURGLASS_PLASTIC_TYPES:
            if mat.Plastic is None:
                raise ValueError(f"{prefix}: material type '{mat.type}' needs a Plastic block.")
            if mech.formulation != "small_strain" or mech.analysis_type != "quasi_static":
                raise ValueError(
                    f"{prefix} with plastic material type '{mat.type}' is supported on the "
                    "small-strain quasi-static route only (got formulation="
                    f"'{mech.formulation}', analysis_type='{mech.analysis_type}'): the "
                    "corotational TL plastic tangent passes are not wired, and plastic "
                    "dynamics is not qualified."
                )
        else:
            raise ValueError(
                f"{prefix} supports type='Elastic' and the J2 power-law types "
                f"{sorted(_HOURGLASS_PLASTIC_TYPES)}, and {sorted(_HOURGLASS_EXPLICIT_PF_TYPES)} "
                f"with explicit TL phase-field damage (material {mat.id} has type='{mat.type}')."
            )
        if mech.formulation == "total_lagrangian" and not mech.geometric_stiffness:
            warnings.warn(
                f"{prefix} with formulation='total_lagrangian' and geometric_stiffness=False "
                "assembles an APPROXIMATE tangent: the base element omits its initial-stress "
                "term (the stabilisation tangent stays consistent), so Newton convergence is "
                "no longer quadratic.",
                UserWarning,
                stacklevel=2,
            )
        return self

    @model_validator(mode="after")
    def _validate_fbar_envelope(self) -> SimConfig:
        """Restrict ``mesh.volumetric='fbar'`` to the explicit TL phase-field (VPF) route in f64.

        F-bar is wired into ``MechanicalVPFIntegrator`` only. Its consistent tangent is
        non-symmetric, so the implicit routes stay refused until that tangent and a GMRES
        Newton-Krylov path exist.
        """
        if self.mesh.volumetric != "fbar":
            return self
        prefix = "mesh.volumetric='fbar'"
        mech = self.physics.mechanics
        if mech.formulation != "total_lagrangian":
            raise ValueError(
                f"{prefix} requires physics.mechanics.formulation='total_lagrangian' (got "
                f"'{mech.formulation}'); the small-strain route has no F-bar."
            )
        if mech.analysis_type != "explicit_dynamic":
            raise ValueError(
                f"{prefix} is implemented for analysis_type='explicit_dynamic' only (got "
                f"'{mech.analysis_type}'). The F-bar tangent is non-symmetric: an implicit "
                "route needs that tangent and a GMRES Newton-Krylov solve (CG / MINRES "
                "assume symmetry), and neither is wired yet."
            )
        damage = self.physics.damage
        if damage is None or not damage.enabled or damage.model != "phase_field":
            raise ValueError(
                f"{prefix} is wired into the explicit phase-field mechanics "
                "(MechanicalVPFIntegrator) only: enable physics.damage with "
                "model='phase_field'. The explicit plastic route without phase field, "
                "GTN and the elastic routes have no F-bar."
            )
        if self.optimization.ti_type != "f64":
            raise ValueError(f"{prefix} is qualified in f64 only (optimization.ti_type='f64').")
        return self

    @model_validator(mode="after")
    def _validate_element_dump_scope(self) -> SimConfig:
        """Restrict ``output.element_dump`` to the TL plastic integrators (the only ones with ``_tl_Spk2`` / ``_tl_Cmat``)."""
        dump = self.output.element_dump
        if dump is None or not dump.enabled:
            return self
        mech = self.physics.mechanics
        if mech.formulation != "total_lagrangian":
            raise ValueError(
                "output.element_dump.enabled=True requires "
                "physics.mechanics.formulation='total_lagrangian' "
                f"(got '{mech.formulation}'). PK2 / F / C_PK2 are TL concepts. "
                "Disable element_dump or switch to a TL formulation."
            )
        has_plastic = any(m.Plastic is not None for m in self.materials)
        if not has_plastic:
            raise ValueError(
                "output.element_dump.enabled=True requires at least one "
                "material with a Plastic block (v1 supports the TL plastic "
                "integrators only — Disp_Plastic / Disp_PF_Plastic). "
                "Elastic / PF-elastic / VPF integrators do not support "
                "element dumps."
            )
        return self
