"""Pydantic schema for microstructure preprocessing configuration.

Entry point: :class:`MicrostructureConfig`, a union discriminated by ``type``
(``random_spheres``, ``voxel_file``, ``order_parameter_voxel``,
``composite_boxel_bundle``). ``composite_boxel_bundle`` YAML keys are frozen.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

_ORDER_PARAMETER_FIELDS = Literal["phis", "c", "c_i"]


class RandomSpheresParams(BaseModel):
    """Parameters for the ``random_spheres`` microstructure generator."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["random_spheres"] = "random_spheres"
    dims: tuple[int, int, int] = Field(
        ...,
        description="Voxel-grid shape (nx, ny, nz) of the generated phase array.",
    )
    nphases: int = Field(
        2,
        ge=2,
        description=(
            "Number of distinct phases. Phase 0 is the matrix; phases "
            "1..nphases-1 are inclusion labels (chosen uniformly per sphere)."
        ),
    )
    volume_fraction: float = Field(
        ...,
        gt=0.0,
        lt=1.0,
        description="Target inclusion volume fraction; must lie strictly in (0, 1).",
    )
    r_min: float = Field(
        ...,
        gt=0.0,
        description="Minimum sphere radius (in voxel units).",
    )
    r_max: float = Field(
        ...,
        gt=0.0,
        description="Maximum sphere radius (in voxel units); must satisfy r_min <= r_max.",
    )
    seed: int = Field(
        ...,
        description="Required RNG seed for reproducibility (numpy default_rng).",
    )

    @model_validator(mode="after")
    def _check_radius_ordering(self) -> RandomSpheresParams:
        if self.r_min > self.r_max:
            raise ValueError(f"r_min ({self.r_min}) must be <= r_max ({self.r_max})")
        return self


class VoxelFileParams(BaseModel):
    """Parameters for loading a microstructure from a saved voxel file."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["voxel_file"] = "voxel_file"
    path: Path = Field(
        ...,
        description="Path to an .npz file containing an integer phase array.",
    )


class OrderParameterVoxelParams(BaseModel):
    """Parameters for loading continuous order-parameter / concentration fields."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["order_parameter_voxel"] = "order_parameter_voxel"
    path: Path = Field(
        ...,
        description=(
            "Path to an .npz file written by the tipf handoff dumper. "
            "Must contain a ``schema_version`` key."
        ),
    )
    fields: tuple[_ORDER_PARAMETER_FIELDS, ...] = Field(
        default=("phis",),
        description=(
            "Tuple of field names to load. Each element must be one of "
            "``'phis'``, ``'c'``, ``'c_i'``."
        ),
    )


class FinePhaseLabels(BaseModel):
    """Fine four-phase label image used as the exact-fraction source."""

    model_config = ConfigDict(extra="forbid")

    path: Path = Field(
        ...,
        description="Path to an .npz archive holding the fine integer phase labels.",
    )
    dataset: str = Field(
        "phases",
        description="Dataset / array name inside the .npz (frozen default: phases).",
    )
    axis_order: Literal["xyz"] = Field(
        "xyz",
        description="Spatial axis order of the stored labels. First release is xyz only.",
    )


class PairResultEntry(BaseModel):
    """One pairwise ComBoNormal HDF5 plus its declared binary orientation."""

    model_config = ConfigDict(extra="forbid")

    plus_phase: int = Field(
        ...,
        ge=0,
        le=3,
        description="Physical phase encoded as binary 1 in the pair file (c⁺).",
    )
    minus_phase: int = Field(
        ...,
        ge=0,
        le=3,
        description="Physical phase encoded as binary 0 in the pair file.",
    )
    path: Path = Field(
        ...,
        description="Path to the pairwise ComBoNormal HDF5 (writer datasets under /combi/).",
    )


class CompositeBoxelBundleParams(BaseModel):
    """Parameters for a four-phase pairwise composite-boxel bundle.

    YAML keys are frozen (shared contract with the bundle consumers); do not add
    a silent ``phase_fractions`` key.
    """

    model_config = ConfigDict(extra="forbid")

    type: Literal["composite_boxel_bundle"] = "composite_boxel_bundle"
    phase_ids: tuple[int, int, int, int] = Field(
        ...,
        description="Physical phase IDs. First release is exactly [0, 1, 2, 3].",
    )
    fine_phase_labels: FinePhaseLabels = Field(
        ...,
        description="Fine label image plus dataset / axis_order (preferred fraction source).",
    )
    block_shape: tuple[int, int, int] = Field(
        ...,
        description="Coarse-boxel block shape (sx, sy, sz) in xyz voxel counts.",
    )
    pair_results: list[PairResultEntry] = Field(
        ...,
        description="Pair manifest: one entry per supplied unordered pair.",
    )
    phase_fraction_tol: float = Field(
        1.0e-12,
        gt=0.0,
        description="Tolerance on sum_p c_p = 1 after the single integer-count divide.",
    )
    pair_fraction_tol: float = Field(
        1.0e-8,
        gt=0.0,
        description="Tolerance |vol_frac - c⁺/(c⁺+c⁻)| on accepted pair boxels.",
    )
    normal_norm_tol: float = Field(
        1.0e-8,
        gt=0.0,
        description=(
            "Zero-normal threshold and allowed |‖n‖-1| repair window. "
            "Larger deviations are grossly non-unit."
        ),
    )
    invalid_pair_policy: Literal["error", "voigt"] = Field(
        "error",
        description="error (default) hard-fails pair checks; voigt reclassifies to runtime 10.",
    )
    multiphase_policy: Literal["voigt"] = Field(
        "voigt",
        description="Fallback for |A(v)| in {3, 4}. First release is voigt only.",
    )
    write_validated_bundle: Path | None = Field(
        None,
        description="Optional path for the validated coarse-bundle HDF5.",
    )

    @model_validator(mode="after")
    def _check_first_release_invariants(self) -> CompositeBoxelBundleParams:
        if self.phase_ids != (0, 1, 2, 3):
            raise ValueError(
                f"first release requires phase_ids [0, 1, 2, 3]; got {list(self.phase_ids)}"
            )
        if any(s < 1 for s in self.block_shape):
            raise ValueError(f"block_shape entries must be >= 1; got {self.block_shape}")
        seen: set[frozenset[int]] = set()
        for entry in self.pair_results:
            if entry.plus_phase == entry.minus_phase:
                raise ValueError(f"plus_phase and minus_phase must differ; got {entry.plus_phase}")
            key = frozenset((entry.plus_phase, entry.minus_phase))
            if key in seen:
                i, j = sorted(key)
                raise ValueError(
                    f"duplicate or reversed-duplicate pair_results entry for "
                    f"unordered pair {{{i}, {j}}}"
                )
            seen.add(key)
        return self


_MicrostructureParams = Annotated[
    RandomSpheresParams | VoxelFileParams | OrderParameterVoxelParams | CompositeBoxelBundleParams,
    Field(discriminator="type"),
]


class MicrostructureConfig(BaseModel):
    """Top-level microstructure-source configuration."""

    model_config = ConfigDict(extra="forbid")

    type: Literal[
        "random_spheres",
        "voxel_file",
        "order_parameter_voxel",
        "composite_boxel_bundle",
    ]
    params: _MicrostructureParams

    @model_validator(mode="before")
    @classmethod
    def _propagate_type_to_params(cls, data):
        """Copy the top-level ``type`` into ``params`` so it need not be repeated."""
        if isinstance(data, dict):
            top_type = data.get("type")
            params = data.get("params")
            if top_type is not None and isinstance(params, dict) and "type" not in params:
                params = {**params, "type": top_type}
                data = {**data, "params": params}
        return data

    @model_validator(mode="after")
    def _check_type_matches_params(self) -> MicrostructureConfig:
        # Defensive against post-construction mutation; the union checks input.
        if self.type != self.params.type:
            raise ValueError(
                f"top-level type='{self.type}' disagrees with params.type='{self.params.type}'"
            )
        return self


__all__ = [
    "CompositeBoxelBundleParams",
    "FinePhaseLabels",
    "MicrostructureConfig",
    "OrderParameterVoxelParams",
    "PairResultEntry",
    "RandomSpheresParams",
    "VoxelFileParams",
]
