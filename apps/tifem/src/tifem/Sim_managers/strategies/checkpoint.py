"""Checkpoint save/load for simulation restart (``CheckpointManager``).

Each checkpoint is ``<checkpoint_directory>/step_<8-digit step>/`` holding
``fields.npz`` and ``metadata.json``. Production checkpoints describe the
mesh, material ownership, storage layout, and required state fields.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

import numpy as np

from tifem.Sim_managers.allocation.field_registry import COMPACT_THERMAL_ELEMENT_FIELDS
from tifem.Sim_managers.strategies.state_registry import StateRegistry, resolve_state_field
from tifem.utils.gpu_warnings import warn_gpu_cpu_fallback

if TYPE_CHECKING:
    from tifem.Sim_managers.config.schema import RestartConfig, SimConfig

logger = logging.getLogger(__name__)


# Controller state that older checkpoints may carry and no strategy restores. No strategy scales
# the forward-Euler damage limits with the deformed mesh (the phase-field operator is assembled
# on the reference mesh), so a saved ``_damage_dt_scale`` below 1 must not shrink the restarted
# step; it is dropped on load.
_RETIRED_CONTROLS = frozenset({"_damage_dt_scale"})
# Controller state that may be null (no cutback in progress, no damage-increment cap, a damage
# driver whose tangent was not read yet) or, for the reaction tangents, zero (AT1 at no drive).
_NULLABLE_CONTROLS = frozenset(
    {"_cutback_dt", "_subcycle_dt_cap", "_subcycle_k2_spall", "_subcycle_k2_shear"}
)
_NONNEGATIVE_CONTROLS = frozenset({"_subcycle_k2_spall", "_subcycle_k2_shear"})
_RECONSTRUCTED_FIELDS = frozenset({"ICON", "position", "Vol0", "material", "orient_id"})

# Identity entries that hold one integer per element or node. Metadata stores
# their SHA-256 (see ``wire_identity``) instead of the list itself.
_DIGESTED_KEYS = frozenset(
    {
        "original_element_ids",
        "original_node_ids",
        "element_type_ids",
        "material_ids",
        "physics_masks",
    }
)


def identity_array_digest(values: Any) -> str:
    """Return the metadata form of an integer identity array: ``sha256:<hex>``."""
    digest = hashlib.sha256()
    _hash_array(digest, np.asarray(values, dtype=np.int64))
    return f"sha256:{digest.hexdigest()}"


def wire_identity(value: Any) -> Any:
    """Return *value* with every per-element/per-node integer list replaced by its digest.

    Already-digested entries pass through unchanged, so this also normalises
    identities read from checkpoints written with the plain list form.
    """
    if isinstance(value, dict):
        return {
            key: _digest_or_keep(item)
            if key in _DIGESTED_KEYS and isinstance(item, (list, tuple, np.ndarray))
            else wire_identity(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [wire_identity(item) for item in value]
    return value


def _digest_or_keep(values: Any) -> Any:
    # A malformed saved list stays as it is, so it fails the comparison instead of raising.
    try:
        return identity_array_digest(values)
    except (TypeError, ValueError, OverflowError):
        return values


def uncaptured_checkpoint_state(
    config: SimConfig, mechanical_op: Any, grouped_erosion: bool
) -> tuple[str, ...]:
    """Name the run state a checkpoint of *config* would not contain.

    Such checkpoints can still be written (for output or inspection), but a run
    cannot restart from them: the missing state would restart from its initial
    value.
    """
    mechanics = config.physics.mechanics
    damage = config.physics.damage
    explicit = mechanics is not None and mechanics.analysis_type == "explicit_dynamic"
    missing = []
    if config.mesh.cohesive_block is not None:
        missing.append("cohesive interface history")
    if getattr(config, "composite_boxel", None) is not None:
        missing.append("composite-boxel interface damage")
    if damage is not None and damage.erosion.enabled and not grouped_erosion:
        missing.append("the erosion latch, reduced lumped mass and energy ledger")
    if not grouped_erosion and any(
        bc.after_ramp == "contact" for bc in config.boundary_conditions.dirichlet
    ):
        missing.append("rigid-wall contact state")
    material_flags = getattr(mechanical_op, "explicit_failure_flags", None)
    grouped_explicit = isinstance(material_flags, tuple) and bool(material_flags)
    if (
        explicit
        and not grouped_explicit
        and any(
            bc.field in {"displacement", "velocity"} and not isinstance(bc.value, (int, float))
            for bc in config.boundary_conditions.dirichlet
        )
    ):
        missing.append("time-varying prescribed-motion history")
    if (
        explicit
        and config.mesh.hourglass_control != "none"
        and mechanics.formulation == "total_lagrangian"
        and damage is not None
        and damage.enabled
        and damage.model == "phase_field"
    ):
        missing.append("incremental hourglass forces")
    return tuple(missing)


@dataclass(frozen=True)
class CheckpointLayout:
    """Identity of the production fields and their element ownership."""

    identity: dict[str, Any]
    homogeneous: bool
    legacy_hash: str
    # Run state the checkpoint does not contain; restart is refused when non-empty.
    uncaptured: tuple[str, ...] = ()

    @classmethod
    def from_components(cls, config: SimConfig, components: Any) -> CheckpointLayout:
        """Build identity from the original bulk mesh, independent of domain traversal."""
        fields = components.fields
        mesh = components.mesh
        dm = mesh.domain_manager
        if dm is None or not dm._validated:
            raise ValueError("Checkpointing requires validated element ownership")
        compact = fields.metadata.mode == "compact"
        gp_views = fields.compact_gp_views
        owned_porous = "generalized_gtn" in gp_views
        thermal_support = getattr(fields, "thermal_support", None)
        phase_support = getattr(fields, "phase_support", None)
        from tifem.Sim_managers.allocation.scope_support import ScopeSupport

        # Compact rows are saved per owner, keyed by original element ID, so a scope may
        # cover part of the mesh. Compact nodal numbering has no such registration.
        if compact and (
            not gp_views
            or not all(isinstance(view, ScopeSupport) for view in gp_views.values())
            or fields.compact_dof_maps
        ):
            raise ValueError(
                "Checkpointing requires registered original-element IDs for compact fields"
            )
        if owned_porous and len(gp_views["generalized_gtn"].original_ids) != dm.NELM:
            # The mirrored plastic fields are left out of the checkpoint by name and rebuilt
            # from the porous history, which an ordinary plastic owner does not have.
            raise ValueError(
                "Checkpointing generalized GTN on part of the mesh is not available: the "
                "plastic state of the other owners would not be saved"
            )

        damage = config.physics.damage
        operators = getattr(components, "fe_operators", {})
        mechanical_op = operators.get("mechanical")
        erosion_checkpoint = None
        if damage is not None and damage.erosion.enabled:
            from tifem.Sim_managers.strategies._erosion_checkpoint import (
                erosion_checkpoint_identity,
            )

            erosion_checkpoint = erosion_checkpoint_identity(config, components, operators)
        uncaptured = uncaptured_checkpoint_state(
            config, mechanical_op, grouped_erosion=erosion_checkpoint is not None
        )

        material_ids = [material.id for material in config.materials]
        if len(set(material_ids)) != len(material_ids):
            raise ValueError("Checkpoint material IDs must be unique")
        material_indices = dm.mat_id_orig
        if np.any(material_indices < 0) or np.any(material_indices >= len(material_ids)):
            raise ValueError("Checkpoint material ownership references an unknown material")
        owners = [material_ids[index] for index in material_indices]
        original_types = np.asarray(dm.etype_id_orig)
        mesh_hash = hashlib.sha256()
        _hash_array(mesh_hash, np.asarray(mesh.XYZnp))
        for etype in sorted(dm.conn_per_type):
            mesh_hash.update(str(etype).encode())
            _hash_array(mesh_hash, dm.conn_per_type[etype])

        config_dict = config.model_dump(mode="json", exclude={"restart", "output", "debug"})
        for card, material in zip(config_dict["materials"], config.materials, strict=True):
            thermal = card.get("Thermal")
            if thermal is None:
                continue
            # Hash thermal cards as version-one checkpoints did: no ``enabled`` key when
            # the card is active, and ``QT_factor`` always present.
            if thermal.get("enabled") is True:
                del thermal["enabled"]
            if "QT_factor" not in thermal:
                thermal["QT_factor"] = material.Thermal.QT_factor
        legacy_hash = compute_config_hash(config_dict)
        cards = sorted(config_dict["materials"], key=lambda card: card["id"])
        solver = config_dict["solver"]
        solver["time"] = {
            key: value for key, value in solver["time"].items() if key not in {"total", "n_steps"}
        }
        element = components.element
        thermal_op = getattr(components, "fe_operators", {}).get("thermal")
        thermal_flux_integration = getattr(thermal_op, "thermal_flux_integration", None)
        boundary = {
            "boundary_conditions": config_dict["boundary_conditions"],
            "hourglass_control": config.mesh.hourglass_control,
        }
        if isinstance(thermal_flux_integration, str):
            # Accepted heat depends on the bound integration rule. See lesson L20261111-vap2.
            boundary["thermal_flux_integration"] = thermal_flux_integration
        identity = {
            "storage": "compact-gp" if compact else "global-original",
            "mesh_sha256": mesh_hash.hexdigest(),
            "original_element_ids": list(range(dm.NELM)),
            "element_type_ids": original_types.tolist(),
            "quadrature": {
                "type": config.mesh.element_type,
                "integration": config.mesh.integration,
                "gauss_points": int(getattr(element, "nGP", fields.metadata.ngp)),
            },
            "material_ids": owners,
            "physics_masks": dm.phys_id_orig.tolist(),
            "physics_channels": [
                name
                for name in ("Displacement", "Temperature", "Phi", "Phi_shear")
                if fields.has_field(name)
            ],
            "constitutive_hash": compute_config_hash(
                {"materials": cards, "physics": config_dict["physics"]}
            ),
            # Boundary identity must match on restart; solver settings (tolerances,
            # iteration limits, dt, cutback, preconditioner) may change with a warning.
            # State layout changes are caught by the storage and field-schema checks.
            "boundary_hash": compute_config_hash(boundary),
            "solver_hash": compute_config_hash(solver),
        }
        from tifem.Sim_managers.config.predicates import uses_partial_explicit_spall

        if uses_partial_explicit_spall(config.physics):
            active_rows = np.flatnonzero(dm.phys_id_orig & dm.PHYS_SPALL)
            (connectivity,) = dm.conn_per_type.values()
            identity["explicit_spall_support"] = {
                "original_node_ids": np.unique(connectivity[active_rows]).tolist(),
                "original_element_ids": active_rows.tolist(),
            }
        if erosion_checkpoint is not None:
            identity["grouped_erosion"] = erosion_checkpoint
        element_blocks = getattr(getattr(mechanical_op, "sim", None), "element_blocks", {})
        if element_blocks:
            identity["storage"] = "global-nodes-with-type-local-elements"
            identity["quadrature"] = {
                block.name: {
                    "integration": config.mesh.integration
                    if block.name in {"hex8", "hex20"}
                    else "standard",
                    "gauss_points": int(block.element.nGP),
                    "vertices": int(block.nverts),
                }
                for block in element_blocks.values()
            }
            identity["state_blocks"] = {
                block.name: {
                    "field_names": sorted(block.state_fields),
                    "original_element_ids": block.original_ids.tolist(),
                }
                for block in element_blocks.values()
            }
            identity["mixed_displacement_dirichlet"] = dict(mesh.mixed_displacement_nodes)
            load_nodes = getattr(mesh, "mixed_load_nodes", ())
            if load_nodes:
                # The boundary hash covers load names and values; node-set membership
                # under an unchanged name is recorded here.
                identity["mixed_nodal_loads"] = [
                    {"type": kind, "region": region, "original_node_ids": list(nodes)}
                    for kind, region, nodes in load_nodes
                ]
        coupled_dirichlet = getattr(mechanical_op, "coupled_displacement_dirichlet", None)
        if isinstance(coupled_dirichlet, tuple):
            identity["coupled_displacement_dirichlet"] = [
                {"region": region, "components": list(components), "original_node_ids": list(nodes)}
                for region, components, nodes in coupled_dirichlet
            ]
        if thermal_support is not None:
            identity["storage"] = "compact-thermal"
            identity["thermal_support"] = {
                "original_node_ids": thermal_support.dofs.dof2node.tolist(),
                "original_element_ids": thermal_support.original_element_ids.tolist(),
                "inactive_gp_temperature": {
                    "policy": "retained_initial",
                    "initial_kelvin": thermal_support.retained.initial_kelvin,
                },
            }
        flux_faces = getattr(thermal_op, "thermal_flux_faces", None)
        if isinstance(flux_faces, tuple):
            # Node-set names do not identify their members. See lesson L20261112-vdh3.
            identity["thermal_flux_faces"] = _face_identity_rows(flux_faces)
        radiation_faces = getattr(thermal_op, "thermal_radiation_faces", None)
        if isinstance(radiation_faces, tuple):
            identity["thermal_radiation"] = {
                "rule": "mean_face_linearized_backward_euler",
                "regions": _face_identity_rows(radiation_faces),
            }
        fixed_temperature = getattr(thermal_op, "held_temperature_values", None)
        if isinstance(fixed_temperature, tuple):
            identity["thermal_dirichlet"] = {
                "rule": "held_from_initial_state",
                "wire_axis": "original_active_nodes" if thermal_support else "original_nodes",
                "node_values_kelvin": [list(item) for item in fixed_temperature],
            }
        if thermal_support is not None and thermal_support.owner_temperatures:
            policy = identity["thermal_support"]["inactive_gp_temperature"]
            policy["policy"] = "retained_owner_initial"
            policy["owner_initial_kelvin"] = [
                list(item) for item in thermal_support.owner_temperatures
            ]
        if phase_support is not None:
            original = phase_support.storage_original_element_ids[
                phase_support.storage_to_checkpoint
            ]
            identity["storage"] = "compact-spall"
            identity["phase_field_support"] = {
                "original_node_ids": phase_support.dofs.dof2node.tolist(),
                "original_element_ids": original.tolist(),
            }
        if owned_porous:
            from tifem.Sim_managers.allocation.field_registry import GENERALIZED_GTN_MIRRORS

            identity["storage"] = "global-original-with-owned-porous-gp"
            identity["derived_fields"] = sorted(GENERALIZED_GTN_MIRRORS)
        if compact or owned_porous:
            identity["state_blocks"] = {
                name: {
                    "field_names": list(view.field_names),
                    "original_element_ids": view.original_ids.tolist(),
                    "element_type": config.mesh.element_type,
                }
                for name, view in sorted(gp_views.items())
            }
        return cls(
            identity,
            not compact
            and not owned_porous
            and thermal_support is None
            and phase_support is None
            and "thermal_flux_integration" not in boundary
            and "thermal_dirichlet" not in identity
            and "thermal_radiation" not in identity
            and len(config.materials) == 1
            and len(np.unique(original_types)) == 1,
            legacy_hash,
            uncaptured,
        )


def _face_identity_rows(bindings):
    return [
        {
            "region": region,
            "faces": [{"owner_element": owner, "node_ids": list(nodes)} for owner, nodes in faces],
        }
        for region, faces in bindings
    ]


def _hash_array(digest: Any, array: np.ndarray) -> None:
    digest.update(json.dumps([array.shape, array.dtype.str]).encode())
    digest.update(np.ascontiguousarray(array).tobytes())


class CheckpointManager:
    """Save, load and prune step checkpoints for the given field names."""

    def __init__(
        self,
        config: RestartConfig,
        field_names: frozenset[str],
        config_hash: str = "",
        *,
        layout: CheckpointLayout | None = None,
        extra_fields: Mapping[str, Any] | None = None,
    ) -> None:
        self._config = config
        self._field_names = field_names
        self._config_hash = config_hash
        self._layout = layout
        self._extra_fields = dict(extra_fields or {})
        if self._extra_fields and (layout is None or self._extra_fields.keys() & field_names):
            raise ValueError("Supplemental checkpoint fields require a distinct production layout")
        self._checkpoint_dir = Path(config.checkpoint_directory)
        self._keep_last = config.keep_last
        self.restored_controls: dict[str, int | float | None] = {}
        self._erosion_checkpoint = None
        self._erosion_field_names: frozenset[str] = frozenset()
        self._wire_identity = wire_identity(layout.identity) if layout is not None else None
        uncaptured = ", ".join(layout.uncaptured) if layout is not None else ""
        if uncaptured and config.restart_from is not None:
            raise ValueError(
                f"Cannot restart this run from a checkpoint: checkpoints do not contain "
                f"{uncaptured}. Remove restart.restart_from to start from the initial state."
            )
        if uncaptured and config.checkpoint_frequency > 0:
            logger.warning(
                "Checkpoints of this run do not contain %s; a run cannot restart from them.",
                uncaptured,
            )

    def register_grouped_erosion(self, driver, fields: Mapping[str, Any]) -> None:
        """Bind the current driver to the registered fields. See lesson L20261112-5ya5."""
        from tifem.Sim_managers.strategies._erosion_checkpoint import (
            PREVIOUS_REACTION,
            GroupedErosionCheckpoint,
        )

        existing = self._extra_fields.keys() - self._erosion_field_names
        if (
            self._layout is None
            or "grouped_erosion" not in self._layout.identity
            or not fields
            or (
                self._erosion_field_names
                and (
                    fields.keys() != self._erosion_field_names
                    or any(self._extra_fields[name] is not field for name, field in fields.items())
                )
            )
            or fields.keys() & (self._field_names | existing | {PREVIOUS_REACTION})
        ):
            raise ValueError("Grouped erosion checkpoint fields require their validated layout")
        erosion = GroupedErosionCheckpoint(driver, self._layout.identity["grouped_erosion"])
        self._extra_fields.update(fields)
        self._extra_fields[PREVIOUS_REACTION] = erosion.previous_reaction
        self._erosion_field_names = frozenset(fields)
        self._erosion_checkpoint = erosion

    def _require_erosion_registration(self) -> None:
        if (
            self._layout is not None
            and "grouped_erosion" in self._layout.identity
            and self._erosion_checkpoint is None
        ):
            raise RuntimeError("Grouped erosion checkpoint state must be registered before use")

    @property
    def enabled(self) -> bool:
        """True when periodic checkpointing is active."""
        return self._config.checkpoint_frequency > 0

    @property
    def frequency(self) -> int:
        return self._config.checkpoint_frequency

    @property
    def restart_requested(self) -> bool:
        """True when the config requests loading a checkpoint."""
        return self._config.restart_from is not None

    @property
    def grouped_erosion_restart_requested(self) -> bool:
        return (
            self.restart_requested
            and self._layout is not None
            and "grouped_erosion" in self._layout.identity
        )

    def should_save(self, step: int) -> bool:
        """Return whether a checkpoint is due at *step* (never at step 0)."""
        if not self.enabled:
            return False
        return step > 0 and step % self._config.checkpoint_frequency == 0

    def save(
        self,
        sim: Any,
        step: int,
        time: float,
        dt: float,
        *,
        controls: dict[str, int | float | None] | None = None,
    ) -> Path:
        """Write the checkpoint for *step* and prune old ones; return its directory.

        An existing checkpoint for the same step is replaced.
        """
        step_dir = self._checkpoint_dir / f"step_{step:08d}"
        if step < 0 or not math.isfinite(time) or not math.isfinite(dt) or dt <= 0:
            raise ValueError("Checkpoint step, time and dt must be valid")

        self._require_erosion_registration()
        warn_gpu_cpu_fallback("checkpoint save", "field.to_numpy() [serialising fields to .npz]")
        registry = self._state_registry(sim)
        arrays = self._collect_arrays(registry)
        if self._layout is not None:
            arrays = self._remap_compact_arrays(sim, arrays)
        metadata = {
            "step": step,
            "time": time,
            "dt": dt,
            "config_hash": self._config_hash,
            "n_fields": len(arrays),
            "field_names": sorted(arrays),
        }
        if self._layout is not None:
            metadata.update(
                layout_version=2,
                identity=self._wire_identity,
                field_schema=self._field_schema(arrays),
                aliases=registry.aliases,
                controls=self._validate_controls({"controls": controls or {}}, 2, controls or {}),
            )

        if self._erosion_checkpoint is not None:
            metadata["erosion"] = self._erosion_checkpoint.snapshot()

        self._checkpoint_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".checkpoint-", dir=self._checkpoint_dir) as temp:
            staging = Path(temp) / "new"
            staging.mkdir()
            np.savez_compressed(staging / "fields.npz", **arrays)
            (staging / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False))
            # A rerun or an earlier restart may reach a step that already has a checkpoint.
            # Move the old one aside before publishing, so the final name only ever holds a
            # complete checkpoint; the old copy is deleted with the staging directory.
            replaced = Path(temp) / "old"
            if step_dir.exists():
                step_dir.rename(replaced)
                logger.info("Replacing existing checkpoint %s", step_dir)
            try:
                staging.rename(step_dir)
            except BaseException:
                if replaced.exists() and not step_dir.exists():
                    replaced.rename(step_dir)
                raise

        logger.info(
            "Checkpoint saved: step=%d, time=%.6e, %d fields → %s",
            step,
            time,
            len(arrays),
            step_dir,
        )

        self._prune()

        return step_dir

    def load(
        self,
        sim: Any,
        step: int | None = None,
        *,
        controls: dict[str, int | float | None] | None = None,
    ) -> tuple[int, float, float]:
        """Restore the accepted fields at *step*, or the latest when omitted."""
        restart_dir = Path(self._config.restart_from)  # type: ignore[arg-type]

        if step is not None:
            step_dir = restart_dir / f"step_{step:08d}"
        else:
            step_dir = self._find_latest(restart_dir)

        if not step_dir.exists():
            raise FileNotFoundError(f"Checkpoint not found: {step_dir}")

        meta_path = step_dir / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing metadata: {meta_path}")

        metadata = json.loads(meta_path.read_text())
        ckpt_step = int(metadata["step"])
        ckpt_time = float(metadata["time"])
        ckpt_dt = float(metadata["dt"])
        if (
            ckpt_step < 0
            or step_dir.name != f"step_{ckpt_step:08d}"
            or not math.isfinite(ckpt_time)
            or not math.isfinite(ckpt_dt)
            or ckpt_dt <= 0
        ):
            raise ValueError(f"Invalid step, time or dt in {meta_path}")

        version = metadata.get("layout_version", 1)
        self._require_erosion_registration()
        self._validate_layout(metadata, version)
        restored_controls = self._validate_controls(metadata, version, controls or {})
        fields_path = step_dir / "fields.npz"
        if not fields_path.exists():
            raise FileNotFoundError(f"Missing fields archive: {fields_path}")

        # The archive itself is checked against the live fields below; the metadata's
        # field list and schema only describe it.
        with np.load(fields_path, allow_pickle=False) as data:
            arrays = {name: data[name] for name in data.files}

        warn_gpu_cpu_fallback("checkpoint load", "field.from_numpy() [restoring fields from .npz]")
        if self._layout is None:
            self._load_standalone(sim, arrays)
        else:
            registry = self._state_registry(sim)
            previous = self._collect_arrays(registry)
            if version == 1:
                self._validate_legacy_geometry(sim, arrays)
                arrays = {
                    name: array
                    for name, array in arrays.items()
                    if name not in _RECONSTRUCTED_FIELDS
                }
            elif metadata.get("aliases") != registry.aliases:
                raise ValueError("Checkpoint state aliases differ from the current layout")

            # Check every array before upload. See lesson L20261111-cx2q.
            expected = self._field_schema(previous)
            if self._field_schema(arrays) != expected:
                missing = sorted(expected.keys() - arrays.keys())
                extra = sorted(arrays.keys() - expected.keys())
                raise ValueError(
                    f"Checkpoint field schema differs from the required fields or their "
                    f"shape/dtype (missing={missing}, extra={extra})"
                )
            self._validate_held_temperature(arrays, registry.aliases)
            identity = self._layout.identity
            support = identity.get("explicit_spall_support")
            if support is not None:
                inactive = np.ones(len(arrays["Phi"]), dtype=bool)
                inactive[support["original_node_ids"]] = False
                capacity = arrays["Mass_phi"][~inactive]
                if not np.all(np.isfinite(capacity) & (capacity > 0.0)):
                    raise ValueError(
                        "Checkpoint Mass_phi must be positive and finite on explicit spall support"
                    )
                for name in ("Phi", "Force_phi", "Mass_phi"):
                    if np.any(arrays[name][inactive] != 0.0):
                        raise ValueError(
                            f"Checkpoint {name} must be zero outside explicit spall support"
                        )
            # Routes whose restored state must be finite everywhere. See lesson L20261112-cgtm.
            if identity.keys() & {
                "explicit_spall_support",
                "mixed_displacement_dirichlet",
                "grouped_erosion",
            }:
                for name, array in arrays.items():
                    if not np.all(np.isfinite(array)):
                        raise ValueError(f"Checkpoint {name} must contain finite state")
            if support is not None:
                if np.any((arrays["Phi"] < 0.0) | (arrays["Phi"] > 1.0)):
                    raise ValueError("Checkpoint Phi must lie in [0, 1]")
                if np.any(arrays["PF_Reaction_Max"] < 0.0):
                    raise ValueError("Checkpoint PF_Reaction_Max must be nonnegative")
            if "thermal_radiation" in identity:
                for name in ("Temperature", "Temperature0", "T_GP"):
                    field = arrays.get(registry.aliases.get(name, name))
                    if field is None or not np.all(np.isfinite(field) & (field > 0.0)):
                        raise ValueError(
                            f"Checkpoint {name} must contain positive finite Kelvin temperatures"
                        )
            erosion = self._erosion_checkpoint
            restored_erosion = (
                erosion.prepare(metadata, arrays, registry.aliases) if erosion is not None else None
            )
            native = self._remap_compact_arrays(sim, arrays, from_original=True)
            self._upload_state(registry, native)
            if erosion is not None:
                erosion.restore(restored_erosion)

        logger.info(
            "Checkpoint loaded: step=%d, time=%.6e, %d fields from %s",
            ckpt_step,
            ckpt_time,
            len(arrays),
            step_dir,
        )
        self.restored_controls = restored_controls
        return ckpt_step, ckpt_time, ckpt_dt

    def _state_registry(self, sim: Any) -> StateRegistry:
        names = set(self._field_names)
        if self._layout is not None:
            derived = self._layout.identity.get("derived_fields", ())
            names.difference_update(_RECONSTRUCTED_FIELDS, derived)
            names.update(
                name
                for name, target in getattr(sim, "aliases", {}).items()
                if target not in derived
            )
        # Resolve physical names first, so their archive aliases cannot become owners.
        owners = sorted(names & self._field_names)
        aliases = sorted(names - self._field_names)
        return StateRegistry(
            sim, [*owners, *aliases], required=True, extra_fields=self._extra_fields
        )

    @staticmethod
    def _collect_arrays(registry: StateRegistry) -> dict[str, np.ndarray]:
        arrays = {}
        for name, field in registry.fields.items():
            array = field.to_numpy()
            if not isinstance(array, np.ndarray) or array.dtype.kind not in "biufc":
                raise ValueError(f"State field {name!r} must provide a numeric NumPy array")
            arrays[name] = array.copy()
        return arrays

    @staticmethod
    def _remap_compact_arrays(
        sim: Any,
        arrays: dict[str, np.ndarray],
        *,
        from_original: bool = False,
    ) -> dict[str, np.ndarray]:
        gp_views = getattr(sim, "compact_gp_views", None)
        phase = getattr(sim, "phase_support", None)
        thermal = getattr(sim, "thermal_support", None)
        if not gp_views and phase is None and thermal is None:
            return arrays
        remapped = dict(arrays)
        for name, array in arrays.items():
            if thermal is not None and name in COMPACT_THERMAL_ELEMENT_FIELDS:
                remapped[name] = thermal.checkpoint_rows(array, from_original=from_original)
            if phase is not None and name in {"History", "History0", "KPF"}:
                indices = (
                    phase.checkpoint_to_storage if from_original else phase.storage_to_checkpoint
                )
                remapped[name] = array[indices]
            view = sim.gp_view(name) if gp_views else None
            if view is not None:
                remapped[name] = (
                    view.from_original(array) if from_original else view.to_original(array)
                )
        return remapped

    @staticmethod
    def _field_schema(arrays: dict[str, np.ndarray]) -> dict[str, Any]:
        return {
            name: {"shape": list(array.shape), "dtype": array.dtype.str}
            for name, array in arrays.items()
        }

    def _validate_layout(self, metadata: dict[str, Any], version: int) -> None:
        if type(version) is not int or version not in (1, 2):
            raise ValueError(f"Unsupported checkpoint layout version {version!r}")
        if self._layout is None:
            if version != 1:
                raise ValueError("A production checkpoint requires a validated layout")
            saved_hash = metadata.get("config_hash", "")
            if self._config_hash and saved_hash and saved_hash != self._config_hash:
                logger.warning(
                    "Config hash mismatch: checkpoint=%s, current=%s", saved_hash, self._config_hash
                )
            return
        if version == 1:
            if not self._layout.homogeneous:
                raise ValueError(
                    "Legacy checkpoint (no layout identity) can only restore a run with one "
                    "material, one element type and global storage"
                )
            saved_hash = metadata.get("config_hash") or ""
            if saved_hash and saved_hash != self._layout.legacy_hash:
                raise ValueError("Legacy checkpoint config hash differs from the current config")
            if not saved_hash:
                # Production version-one checkpoints never recorded a config hash; they
                # restore as before, checked only for geometry and field shapes.
                logger.warning(
                    "Restoring a legacy checkpoint without layout identity: only the mesh "
                    "connectivity, node positions and field shapes are checked. Materials, "
                    "boundary conditions and solver settings must match the run that wrote it."
                )
            return

        identity = metadata.get("identity")
        if not isinstance(identity, dict):
            raise ValueError("Checkpoint layout identity is missing")
        identity = wire_identity(identity)
        current = dict(self._wire_identity)
        # These entries must also be absent from the checkpoint when the current run lacks them.
        compared = dict.fromkeys(
            (
                "thermal_dirichlet",
                "thermal_flux_faces",
                "thermal_radiation",
                "coupled_displacement_dirichlet",
                "mixed_nodal_loads",
            )
        )
        solver_hash = current.pop("solver_hash", None)
        # A combined ``route_hash`` without ``boundary_hash`` marks a checkpoint from an earlier
        # revision that hashed boundary conditions and solver settings together. It is refused,
        # after the state identity so that a state mismatch still names its own key.
        combined_only = "route_hash" in identity and "boundary_hash" not in identity
        if combined_only:
            current.pop("boundary_hash", None)
        elif solver_hash is not None and identity.get("solver_hash") != solver_hash:
            logger.warning(
                "Solver settings differ from the run that wrote the checkpoint; the restart "
                "uses the current settings and resumes from the checkpoint's dt"
            )
        compared.update(dict.fromkeys(current))
        for key in compared:
            if identity.get(key) != current.get(key):
                raise ValueError(f"Checkpoint layout mismatch for {key}")
        if combined_only:
            raise ValueError(
                "Checkpoint was written by an earlier revision of this work: it records one "
                "combined route_hash for boundary conditions and solver settings instead of "
                "boundary_hash and solver_hash, so it cannot be verified against the current "
                "boundary conditions and solver settings. Restart from a checkpoint written by "
                "the current version."
            )

    def _validate_held_temperature(
        self, arrays: dict[str, np.ndarray], aliases: dict[str, str]
    ) -> None:
        """Validate held values in original-node archive order before upload."""
        identity = self._layout.identity
        boundary = identity.get("thermal_dirichlet")
        if boundary is None:
            return
        pairs = boundary["node_values_kelvin"]
        nodes = np.array([node for node, _ in pairs], dtype=np.intp)
        if boundary["wire_axis"] == "original_active_nodes":
            nodes = np.searchsorted(identity["thermal_support"]["original_node_ids"], nodes)
        values = np.array([value for _, value in pairs], dtype=np.float64)
        for name in ("Temperature", "Temperature0", "dTemperature"):
            field = arrays.get(aliases.get(name, name))
            expected = np.zeros_like(values) if name == "dTemperature" else values
            if field is None or not np.array_equal(field[nodes], expected):
                raise ValueError(f"Checkpoint {name} violates held temperature state")

    @staticmethod
    def _validate_controls(
        metadata: dict[str, Any],
        version: int,
        controls: dict[str, int | float | None],
    ) -> dict[str, int | float | None]:
        if version == 1:
            if controls:
                logger.warning(
                    "Legacy checkpoint has no strategy controller state; %s restart from "
                    "their initial values",
                    ", ".join(sorted(controls)),
                )
            return {}
        saved = metadata.get("controls")
        if not isinstance(saved, dict):
            raise ValueError("Checkpoint strategy controller state is missing")
        retired = saved.keys() & _RETIRED_CONTROLS
        if retired:
            logger.info(
                "Checkpoint carries retired controller state %s; it is ignored",
                ", ".join(sorted(retired)),
            )
            saved = {name: value for name, value in saved.items() if name not in retired}
            controls = {name: value for name, value in controls.items() if name not in retired}
        cutback = {"_cutback_dt", "_cutback_successes"}
        if (saved.keys() ^ controls.keys()) == cutback:
            # Cutback was switched on or off: a new cutback starts from the nominal dt,
            # and saved cutback state no longer applies.
            logger.warning(
                "Cutback settings changed since the checkpoint; cutback state starts fresh"
            )
            saved = {name: value for name, value in saved.items() if name not in cutback}
            controls = {name: value for name, value in controls.items() if name not in cutback}
        if saved.keys() != controls.keys():
            raise ValueError(
                "Checkpoint strategy controller state differs from current requirements"
            )
        for name, value in saved.items():
            if name in _NULLABLE_CONTROLS and value is None:
                continue
            if type(controls[name]) is int:
                valid = type(value) is int and value >= 0
            elif name in _NONNEGATIVE_CONTROLS:
                valid = type(value) in (int, float) and math.isfinite(value) and value >= 0
            else:
                valid = type(value) in (int, float) and math.isfinite(value) and value > 0
            if not valid:
                raise ValueError(f"Invalid checkpoint strategy controller value for {name}")
        return saved

    @staticmethod
    def _validate_legacy_geometry(sim: Any, arrays: dict[str, np.ndarray]) -> None:
        for name in ("ICON", "position"):
            field = resolve_state_field(sim, name)
            saved = arrays.get(name)
            if field is None or saved is None or not np.array_equal(field.to_numpy(), saved):
                raise ValueError(f"Legacy checkpoint cannot verify original-order {name}")

    def _load_standalone(self, sim: Any, arrays: dict[str, np.ndarray]) -> None:
        if self._field_names and arrays.keys() != self._field_names:
            raise ValueError("Checkpoint archive differs from the requested fields")
        registry = StateRegistry(sim, sorted(arrays), required=True)
        if registry.aliases:
            raise ValueError("A standalone checkpoint cannot verify field aliases")
        previous = self._collect_arrays(registry)
        if self._field_schema(arrays) != self._field_schema(previous):
            raise ValueError("Checkpoint state shape or dtype differs from the requested fields")
        self._upload_state(registry, arrays)

    @staticmethod
    def _upload_state(registry: StateRegistry, arrays: dict[str, np.ndarray]) -> None:
        """Upload validated arrays.

        Every check runs before this call, so a malformed archive never reaches live state.
        A device error during the upload leaves the state partly restored; the run aborts on
        any load error, so nothing reads it.
        """
        for name, field in registry.fields.items():
            field.from_numpy(arrays[name])

    def _find_latest(self, restart_dir: Path) -> Path:
        """Find the checkpoint directory with the highest step number."""
        candidates = sorted(
            (d for d in restart_dir.iterdir() if d.is_dir() and d.name.startswith("step_")),
            key=lambda d: d.name,
        )
        if not candidates:
            raise FileNotFoundError(f"No checkpoints found in {restart_dir}")
        return candidates[-1]

    def _prune(self) -> None:
        """Delete the oldest checkpoints beyond ``keep_last``."""
        if not self._checkpoint_dir.exists():
            return
        candidates = sorted(
            (
                d
                for d in self._checkpoint_dir.iterdir()
                if d.is_dir() and d.name.startswith("step_")
            ),
            key=lambda d: d.name,
        )
        while len(candidates) > self._keep_last:
            oldest = candidates.pop(0)
            for f in oldest.iterdir():
                f.unlink()
            oldest.rmdir()
            logger.debug("Pruned old checkpoint: %s", oldest)


def compute_config_hash(config_dict: dict) -> str:
    """Compute a short hash of the config for compatibility checks."""
    raw = json.dumps(config_dict, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]
