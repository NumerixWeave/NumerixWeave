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
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

import numpy as np

from tifem.Sim_managers.allocation.field_registry import COMPACT_THERMAL_ELEMENT_FIELDS
from tifem.Sim_managers.config.predicates import has_user_law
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
# The forward-Euler tangents outside damage subcycling: a checkpoint written without them loads,
# and the strategy measures them on the restored state.
_REACTION_CONTROLS = frozenset({"_reaction_k2_spall", "_reaction_k2_shear"})
_NONNEGATIVE_CONTROLS = _REACTION_CONTROLS | {"_subcycle_k2_spall", "_subcycle_k2_shear"}
_NULLABLE_CONTROLS = _NONNEGATIVE_CONTROLS | {"_cutback_dt", "_subcycle_dt_cap"}
# The stable Courant number an explicit run measured on the deformed mesh, under the names of the
# explicit strategy and of the thermo-mechanical stagger. Checkpoints written without it restart
# from the value of the start mesh.
_STABLE_COURANT_CONTROLS = frozenset(
    prefix + name
    for prefix in ("", "_explicit")
    for name in ("_stable_courant", "_shape_courant", "_shape_length")
)
# Arrays a strategy adds to the state fields when it has them (``save(arrays=...)``).
_OPTIONAL_ARRAYS = frozenset({"stable_courant_displacement"})
_RECONSTRUCTED_FIELDS = frozenset({"ICON", "position", "Vol0", "material", "orient_id"})
# State fields added later whose start value is 0: a checkpoint that does not list them restarts
# from 0, and the layout identity does not name them. The plastic strain since coalescence of a
# GTN point: a point that had coalesced before the checkpoint starts to lose strength there.
_ZERO_WHEN_ABSENT_FIELDS = frozenset({"CoalStrain", "CoalStrain0"})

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
    if damage is not None and damage.erosion.enabled and not grouped_erosion:
        missing.append("the erosion latch, reduced lumped mass and energy ledger")
    if not grouped_erosion and any(
        bc.after_ramp == "contact" for bc in config.boundary_conditions.dirichlet
    ):
        missing.append("rigid-wall contact state")
    if getattr(config.solver, "path", "none") == "arc_length":
        missing.append("arc-length path state (lambda, step size and previous increment)")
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


def user_law_mismatch(saved: Any, current: Any) -> str | None:
    """Say how the law identity of a checkpoint (``saved``) differs from the run's
    (``current``), or ``None`` when they are equal; either may be ``None`` (no Law card)."""
    if saved == current:
        return None
    if current is None:
        return "the checkpoint holds the state of a Law card and this run has none"
    if not isinstance(saved, dict):
        return (
            f"this run's Law card {current.get('name')!r} needs the law's state, and the "
            "checkpoint holds none"
        )

    def label(identity: dict) -> str:
        return f"{identity.get('name')!r} version {identity.get('version')!r}"

    differences = []
    if saved.get("name") != current.get("name"):
        differences.append(f"the law is {label(saved)} in the checkpoint, {label(current)} now")
    elif saved.get("version") != current.get("version"):
        differences.append(
            f"law {current.get('name')!r} has version {saved.get('version')!r} in the "
            f"checkpoint, {current.get('version')!r} now"
        )
    for key, what in (("contract", "contract"), ("dtype", "precision")):
        if saved.get(key) != current.get(key):
            differences.append(
                f"the {what} is {saved.get(key)!r} in the checkpoint, {current.get(key)!r} now"
            )
    if saved.get("state_layout") != current.get("state_layout"):
        differences.append(
            f"the state layout is {_layout_text(saved.get('state_layout'))} in the checkpoint, "
            f"{_layout_text(current.get('state_layout'))} now"
        )
    saved_package = saved.get("package")
    package = current.get("package")
    if saved_package != package:
        if not isinstance(saved_package, dict) or not isinstance(package, dict):
            where = {True: "an installed package", False: "ticonstit"}
            differences.append(
                f"the law comes from {where[isinstance(saved_package, dict)]} in the "
                f"checkpoint, from {where[isinstance(package, dict)]} now"
            )
        else:
            if saved_package.get("distribution") != package.get("distribution"):
                differences.append(
                    f"the law's distribution is {saved_package.get('distribution')!r} in the "
                    f"checkpoint, {package.get('distribution')!r} now"
                )
            saved_files = saved_package.get("files") or {}
            files = package.get("files") or {}
            changed = sorted(
                name
                for name in saved_files.keys() | files.keys()
                if saved_files.get(name) != files.get(name)
            )
            for name in changed:
                if name not in files:
                    differences.append(f"package file {name!r} is not used by the law now")
                elif name not in saved_files:
                    differences.append(f"package file {name!r} is new")
                else:
                    differences.append(
                        f"package file {name!r} has changed (sha256 {saved_files[name]} in "
                        f"the checkpoint, {files[name]} now)"
                    )
    if not differences:
        differences.append("the law identity differs")
    return "; ".join(differences)


def _layout_text(layout: Any) -> str:
    if not isinstance(layout, list):
        return repr(layout)
    items = []
    for var in layout:
        if not isinstance(var, dict):
            items.append(repr(var))
            continue
        items.append(
            f"{var.get('name')} ({var.get('kind')}, shape {tuple(var.get('shape') or ())}, "
            f"{var.get('frame')}, {var.get('transport')})"
        )
    return "[" + ", ".join(items) + "]"


def boundary_binding_identity(bc_context: Any) -> list[dict[str, Any]]:
    """Digests of what every boundary condition and load of a run acts on, in configuration
    order: the Dirichlet entries with their field, components and node ids, the nodal loads
    with their node ids, and each pressure with its faces in the order the load uses them
    (``BCContext.bindings``)."""
    bindings = getattr(bc_context, "bindings", None)
    if bindings is None:
        raise ValueError(
            "Checkpointing a Law card requires the resolved boundary conditions and loads"
        )
    rows = []
    for binding in bindings:
        row = {
            key: binding[key]
            for key in ("condition", "field", "type", "region", "components")
            if key in binding
        }
        load = binding.get("load")
        if load is not None:
            faces = load.faces
            if not isinstance(faces, Mapping):
                faces = {"quad4": faces}
            row["faces"] = {
                str(kind): identity_array_digest(np.asarray(nodes))
                for kind, nodes in sorted(faces.items())
            }
        else:
            row["original_node_ids"] = identity_array_digest(binding["node_ids"])
        rows.append(row)
    return rows


def roller_and_start_binding_identity(config: SimConfig, mesh: Any) -> list[dict[str, Any]]:
    """Digests of the nodes of every contact roller and initial velocity, in configuration
    order. A roller's candidates follow from its nodes and the mesh, which has its own hash."""
    from tifem.Sim_managers.factories.bc_factory import _resolve_nodes

    entries = [
        ("contact.rollers", "roller", getattr(config.contact, "rollers", None) or ()),
        ("initial_velocity", "initial_velocity", config.boundary_conditions.initial_velocity),
    ]
    rows = []
    for section, kind, items in entries:
        for index, item in enumerate(items):
            nodes = _resolve_nodes(mesh, int(np.asarray(mesh.XYZnp).shape[0]), item.region)
            if nodes is None:
                raise ValueError(f"{section}[{index}] region {item.region!r} not found in mesh")
            row = {"condition": f"{section}[{index}]", "type": kind, "region": item.region}
            row["original_node_ids"] = identity_array_digest(np.unique(nodes))
            rows.append(row)
    return rows


def boundary_binding_mismatch(saved: Any, current: Any) -> str | None:
    """Name the boundary conditions, loads, rollers and initial velocities whose nodes or faces
    differ between a checkpoint (``saved``) and the run (``current``), or ``None`` when the
    bindings are equal."""
    if saved == current:
        return None
    if not isinstance(saved, list) or not isinstance(current, list):
        return "the checkpoint does not record the nodes its boundary conditions act on"
    if len(saved) != len(current):
        return (
            f"the checkpoint records {len(saved)} boundary conditions and loads, this run "
            f"has {len(current)}"
        )
    differences = []
    for old, new in zip(saved, current, strict=True):
        if old == new:
            continue
        if not isinstance(old, dict) or not isinstance(new, dict):
            differences.append(f"boundary condition {new!r} differs")
            continue
        kind = new.get("field") or new.get("type")
        section = "" if str(new.get("condition")).startswith("contact.") else "boundary_conditions."
        label = f"{section}{new.get('condition')} ({kind}, region {new.get('region')!r})"
        what = "faces" if "faces" in new else "nodes"
        described = {
            key: value for key, value in new.items() if key not in {"faces", "original_node_ids"}
        }
        described_old = {
            key: value for key, value in old.items() if key not in {"faces", "original_node_ids"}
        }
        if described != described_old:
            differences.append(f"{label} is not the one of the checkpoint")
        else:
            differences.append(f"the {what} of {label} differ from those of the checkpoint")
    return "; ".join(differences)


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

        config_dict = hashed_config_dict(config)
        legacy_hash = compute_config_hash(config_dict)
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
        contact = config_dict.get("contact")
        if contact is not None:
            # Rollers load the body like a boundary condition; added only when present so
            # that runs without contact keep their hash. The history cadence is output only.
            boundary["contact"] = {
                key: value for key, value in contact.items() if key != "history_every"
            }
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
            "constitutive_hash": constitutive_hash(config_dict),
            # Boundary identity must match on restart; solver settings (tolerances,
            # iteration limits, dt, cutback, preconditioner) may change with a warning.
            # State layout changes are caught by the storage and field-schema checks.
            "boundary_hash": compute_config_hash(boundary),
            "solver_hash": compute_config_hash(solver),
        }
        table = getattr(element, "table", None)
        if getattr(config.mesh, "table_element", None) is not None and table is not None:
            # The table decides the points and their order; recorded only when one is used.
            identity["quadrature"]["table_element"] = table.identity()
        if has_user_law(config):
            # Recorded only with a Law card, so other runs keep their identity.
            law_identity = getattr(
                getattr(mechanical_op, "integrator", None), "law_checkpoint_identity", None
            )
            if not callable(law_identity):
                raise ValueError("Checkpointing a Law card requires its built law integrator")
            identity["user_law"] = law_identity()
        bc_context = getattr(components, "bc_context", None)
        if has_user_law(config) or getattr(bc_context, "bindings", None) is not None:
            # Node-set names do not identify their members. See lesson L20261112-vdh3. The
            # standalone thermal contexts have no bindings; their entries below name the nodes.
            identity["boundary_bindings"] = boundary_binding_identity(bc_context)
        roller_and_start = roller_and_start_binding_identity(config, mesh)
        if roller_and_start:
            # An entry of its own: a checkpoint may record the conditions above and not these.
            identity["roller_and_start_bindings"] = roller_and_start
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
        composite_identity = getattr(mechanical_op, "checkpoint_identity", None)
        if getattr(config, "composite_boxel", None) is not None:
            from tifem.Sim_managers.strategies._composite_checkpoint import IDENTITY_KEY

            if not callable(composite_identity):
                raise ValueError("Composite-boxel checkpoints need the composite-boxel operator")
            identity[IDENTITY_KEY] = composite_identity(config)
        cohesive_interface, unrecorded = _cohesive_interface_identity(
            config,
            mesh,
            getattr(components, "materials", None),
            getattr(getattr(mechanical_op, "sim", None), "cohesive_element", None),
        )
        if cohesive_interface is not None:
            identity["cohesive_interface"] = cohesive_interface
            uncaptured += unrecorded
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
                    "field_names": [
                        field for field in view.field_names if field not in _ZERO_WHEN_ABSENT_FIELDS
                    ],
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
            and "contact" not in boundary
            and "thermal_dirichlet" not in identity
            and "thermal_radiation" not in identity
            and "cohesive_interface" not in identity
            and len(config.materials) == 1
            and len(np.unique(original_types)) == 1,
            legacy_hash,
            uncaptured,
        )


#: Solver keys added after checkpoints were first hashed. Each is left out of the hashed
#: settings while unset, so that a configuration without it keeps its earlier hash.
UNSET_SOLVER_KEYS = (
    ("time", "cutback", "max_cohesive_driven_damage"),
    ("arc_length", "control", "max_driven_damage"),
    ("monolithic",),
)
#: Mesh keys added after checkpoints were first hashed, left out while unset for the same
#: reason.
UNSET_MESH_KEYS = ("table_element",)


def hashed_config_dict(config: SimConfig) -> dict[str, Any]:
    """The settings a checkpoint hashes: the configuration without restart, output and debug,
    keys added later left out while unset, and thermal cards in their version-one form."""
    from tifem.Sim_managers.config.schema import PowerLawSimpleParams

    config_dict = config.model_dump(mode="json", exclude={"restart", "output", "debug"})
    _drop_unset_solver_keys(config_dict)
    mesh = config_dict.get("mesh")
    for key in UNSET_MESH_KEYS:
        if isinstance(mesh, dict) and key in mesh and mesh[key] is None:
            del mesh[key]
    for card, material in zip(config_dict["materials"], config.materials, strict=True):
        if card.get("Law") is None:
            # Written out as null, the key would refuse checkpoints older than Law cards.
            card.pop("Law", None)
        if isinstance(material.Plastic, PowerLawSimpleParams):
            # Added later. The default is the value the law always used, so a card at the
            # default has the results, and keeps the hash, of a card without the key.
            if material.Plastic.p0 == PowerLawSimpleParams.model_fields["p0"].default:
                card["Plastic"].pop("p0", None)
        if material.GTN is not None:
            # Added later too: a card at the default keeps the hash of a card without the key.
            drop = type(material.GTN).model_fields["coalescence_drop_strain"].default
            if material.GTN.coalescence_drop_strain == drop:
                card["GTN"].pop("coalescence_drop_strain", None)
        thermal = card.get("Thermal")
        if thermal is None:
            continue
        # Hash thermal cards as version-one checkpoints did: no ``enabled`` key when
        # the card is active, and ``QT_factor`` always present.
        if thermal.get("enabled") is True:
            del thermal["enabled"]
        if "QT_factor" not in thermal:
            thermal["QT_factor"] = material.Thermal.QT_factor
    return config_dict


def constitutive_hash(config_dict: dict[str, Any]) -> str:
    """Hash of the material cards, in order of their ids, and the physics settings."""
    cards = sorted(config_dict["materials"], key=lambda card: card["id"])
    return compute_config_hash({"materials": cards, "physics": config_dict["physics"]})


def _drop_unset_solver_keys(config_dict: dict[str, Any]) -> None:
    for *parents, key in UNSET_SOLVER_KEYS:
        section = config_dict.get("solver")
        for name in parents:
            section = section.get(name) if isinstance(section, dict) else None
        if isinstance(section, dict) and section.get(key, 0) is None:
            del section[key]


#: Per-point interface history a checkpoint carries. A checkpoint written before the committed
#: opening (the step start of the viscous dissipation, ticonstit 0.20) records none.
COHESIVE_HISTORY = ["max_delta", "damage", "opening_n", "opening_s"]


def _cohesive_interface_identity(
    config: SimConfig, mesh: Any, materials: Any, cohesive_element: Any = None
) -> tuple[dict[str, Any] | None, tuple[str, ...]]:
    """Identity of the cohesive interface whose history a checkpoint carries, or ``None``.

    The saved history is one row per interface element: the rows of ``mesh.cohesive_block``,
    then those of ``mesh.precrack_block``, each holding the integration points of
    ``mesh.cohesive_quadrature``. Either block may be the only one. Neither the bulk mesh
    hash nor the array shape pins that down: exchanging the two block names, naming the same
    faces as the other block, re-pairing faces or changing the rule can all keep the shape.
    So the identity records each block's role, name and ordered connectivity, and the rule.

    With ``mesh.cohesive_regions`` the rows of one interface run with parameters resolved
    from the deck (``cohesive_element.law_params``), and the saved damage belongs to them. The
    identity then also records the digest of that parameter table (``None`` when no region
    sets parameters) and the rows of every region by name, so a restart under other resolved
    regions is refused. Without regions nothing is added.

    With one cohesive material card it also records the id of that card (``materials`` are
    the built material objects). The constitutive hash covers the parameters of every card
    under its id, but not which card the interface runs with.

    With several cohesive cards the interface runs with the first in deck order, and the
    constitutive hash is the same for every order. The second item returned then names that
    choice as run state the checkpoint does not contain, which refuses a restart of the run;
    it is empty otherwise.
    """
    from tifem.Sim_managers.config.predicates import cohesive_block_names
    from tifem.Sim_managers.factories.component_factory import cohesive_law_cards

    roles = {"cohesive_block": "intact", "precrack_block": "precracked"}
    named = cohesive_block_names(config.mesh)
    if not named:
        return None, ()
    laws = cohesive_law_cards(materials) if isinstance(materials, dict) else []
    cards = [card for card, _ in laws]
    if not cards:
        raise ValueError("Checkpointing a cohesive run requires its built cohesive material card")
    el_dict = getattr(mesh, "El_dict", None)
    blocks = []
    for key, name in named:
        role = roles[key]
        entry = el_dict.get(name) if isinstance(el_dict, dict) else None
        if not isinstance(entry, dict) or "connectivity" not in entry:
            raise ValueError(
                f"Checkpointing a cohesive run requires the connectivity of block {name!r} "
                "in mesh.El_dict"
            )
        blocks.append(
            {
                "role": role,
                "name": name,
                "connectivity": identity_array_digest(entry["connectivity"]),
            }
        )
    identity = {
        "blocks": blocks,
        "quadrature": config.mesh.cohesive_quadrature,
        "history": list(COHESIVE_HISTORY),
    }
    regions = _cohesive_regions_identity(cohesive_element)
    if regions is not None:
        identity["regions"] = regions
    if len(cards) == 1:
        identity["law"] = {"card": int(cards[0])}
        return identity, ()
    return identity, (
        "the choice of the interface law among the Cohesive material cards with ids "
        f"{sorted(cards)} (the interface takes the first in deck order)",
    )


def _cohesive_regions_identity(cohesive_element: Any) -> dict[str, Any] | None:
    """Digest of the resolved regional parameters and the rows of each region, or ``None``."""
    rows = getattr(cohesive_element, "region_rows", None)
    if not rows:
        return None
    table = getattr(cohesive_element, "law_params", None)
    parameters = None
    if table is not None:
        digest = hashlib.sha256()
        _hash_array(digest, np.asarray(table.to_numpy(), dtype=np.float64))
        parameters = f"sha256:{digest.hexdigest()}"
    return {
        "parameters": parameters,
        "rows": {str(name): identity_array_digest(picked) for name, picked in sorted(rows.items())},
    }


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
        state_guard: Callable[[], str | None] | None = None,
    ) -> None:
        """``state_guard`` is asked before every save and load; a text it returns refuses
        either (the live run does not match the identity its configuration gives) and names why."""
        self._config = config
        self._state_guard = state_guard
        self._field_names = field_names
        self._config_hash = config_hash
        self._layout = layout
        self._extra_fields = dict(extra_fields or {})
        if self._extra_fields and (layout is None or self._extra_fields.keys() & field_names):
            raise ValueError("Supplemental checkpoint fields require a distinct production layout")
        self._checkpoint_dir = Path(config.checkpoint_directory)
        self._keep_last = config.keep_last
        self.restored_controls: dict[str, int | float | None] = {}
        self.restored_arrays: dict[str, np.ndarray] = {}
        # Set by a load: the solver settings (``total`` and ``n_steps`` aside) are not those of
        # the run that wrote the checkpoint.
        self.solver_settings_changed = False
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
        arrays: Mapping[str, np.ndarray] | None = None,
    ) -> Path:
        """Write the checkpoint for *step* and prune old ones; return its directory.

        ``arrays`` (names of ``_OPTIONAL_ARRAYS``) are stored beside the state fields; a load
        returns them in ``restored_arrays``.
        An existing checkpoint for the same step is replaced.
        """
        step_dir = self._checkpoint_dir / f"step_{step:08d}"
        if step < 0 or not math.isfinite(time) or not math.isfinite(dt) or dt <= 0:
            raise ValueError("Checkpoint step, time and dt must be valid")

        self._require_erosion_registration()
        problem = self._state_guard() if self._state_guard is not None else None
        if problem:
            raise ValueError(f"Checkpoint of step {step} is not written: {problem}")
        warn_gpu_cpu_fallback("checkpoint save", "field.to_numpy() [serialising fields to .npz]")
        optional = dict(arrays or {})
        if not optional.keys() <= _OPTIONAL_ARRAYS:
            raise ValueError(f"Unknown checkpoint arrays {sorted(optional)}")
        registry = self._state_registry(sim)
        arrays = self._collect_arrays(registry)
        law_run = self._layout is not None and "user_law" in self._layout.identity
        if law_run:
            # A load refuses a nonfinite state of a Law card (the same arrays); refused here
            # before anything is written, so the earlier checkpoints stay (none is pruned).
            for name, array in arrays.items():
                if not np.all(np.isfinite(array)):
                    raise ValueError(
                        f"Checkpoint of step {step} is not written: {name} holds nonfinite values"
                    )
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
            saved_controls = self._validate_controls(
                {"controls": controls or {}}, 2, controls or {}
            )
            metadata.update(
                layout_version=2,
                identity=self._wire_identity,
                field_schema=self._field_schema(arrays),
                aliases=registry.aliases,
                controls=saved_controls,
                # Tells a control that was never written from one that was lost.
                control_names=sorted(saved_controls),
            )

        if law_run:
            # Provenance only, outside the compared identity: a load warns when it differs.
            metadata["provenance"] = {"nw-ticonstit": _ticonstit_version()}

        if self._erosion_checkpoint is not None:
            metadata["erosion"] = self._erosion_checkpoint.snapshot()

        self._checkpoint_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".checkpoint-", dir=self._checkpoint_dir) as temp:
            staging = Path(temp) / "new"
            staging.mkdir()
            np.savez_compressed(staging / "fields.npz", **arrays, **optional)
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
        problem = self._state_guard() if self._state_guard is not None else None
        if problem:
            raise ValueError(f"Checkpoint of step {ckpt_step} is not loaded: {problem}")
        self._warn_on_other_ticonstit(metadata)
        restored_controls = self._validate_controls(metadata, version, controls or {})
        fields_path = step_dir / "fields.npz"
        if not fields_path.exists():
            raise FileNotFoundError(f"Missing fields archive: {fields_path}")

        # The archive itself is checked against the live fields below; the metadata's
        # field list and schema only describe it.
        with np.load(fields_path, allow_pickle=False) as data:
            arrays = {name: data[name] for name in data.files}
        optional = {name: arrays.pop(name) for name in _OPTIONAL_ARRAYS & arrays.keys()}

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

            # Only a checkpoint that does not list the fields was written before they existed. One
            # that lists them without holding them is incomplete and fails the check below.
            recorded = {
                *arrays,
                *(metadata.get("field_names") or ()),
                *(metadata.get("field_schema") or ()),
            }
            added = _ZERO_WHEN_ABSENT_FIELDS & previous.keys()
            if added and not _ZERO_WHEN_ABSENT_FIELDS & recorded:
                logger.warning(
                    "Checkpoint was written before the state fields %s existed; they start from 0",
                    ", ".join(sorted(added)),
                )
                arrays.update((name, np.zeros_like(previous[name])) for name in added)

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
            # Routes whose restored state must be finite everywhere (a Law card's committed
            # state included). See lesson L20261112-cgtm.
            if identity.keys() & {
                "explicit_spall_support",
                "mixed_displacement_dirichlet",
                "grouped_erosion",
                "user_law",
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
        self.restored_arrays = optional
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
        if version == 1 and "user_law" in self._layout.identity:
            raise ValueError(
                "A run with a Law card restores only from a checkpoint with layout version 2, "
                "which records the law's identity; this one has layout version 1"
            )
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
                "cohesive_interface",
                "user_law",
            )
        )
        solver_hash = current.pop("solver_hash", None)
        self.solver_settings_changed = False
        # A combined ``route_hash`` without ``boundary_hash`` marks a checkpoint from an earlier
        # revision that hashed boundary conditions and solver settings together. It is refused,
        # after the state identity so that a state mismatch still names its own key.
        combined_only = "route_hash" in identity and "boundary_hash" not in identity
        if combined_only:
            current.pop("boundary_hash", None)
        elif solver_hash is not None and identity.get("solver_hash") != solver_hash:
            self.solver_settings_changed = True
            logger.warning(
                "Solver settings differ from the run that wrote the checkpoint; the restart "
                "uses the current settings. An explicit run keeps the checkpoint's dt where the "
                "current settings allow a larger one"
            )
        from tifem.Sim_managers.strategies._composite_checkpoint import (
            IDENTITY_KEY,
            identity_mismatch,
        )

        # Named before the generic comparison, which would only name the key.
        saved_interface = identity.get("cohesive_interface")
        current_interface = current.get("cohesive_interface")
        if (
            isinstance(saved_interface, dict)
            and isinstance(current_interface, dict)
            and saved_interface.get("history") != current_interface.get("history")
        ):
            raise ValueError(
                "Checkpoint cohesive history differs from the current one: it holds "
                f"{saved_interface.get('history') or ['max_delta', 'damage']}, the current "
                f"interface needs {current_interface.get('history')}. A checkpoint written "
                "before the committed opening (ticonstit 0.20 viscous dissipation) does not "
                "load; restart from a checkpoint written by the current version."
            )
        # Named before the constitutive hash, which another law also changes.
        law = user_law_mismatch(identity.get("user_law"), current.get("user_law"))
        if law is not None:
            raise ValueError(f"Checkpoint law state does not fit this run: {law}")
        # A checkpoint written before these entries existed lacks them. A Law card's has always
        # had the first.
        optional = ["roller_and_start_bindings"]
        if "user_law" not in current:
            optional.append("boundary_bindings")
        unrecorded = [current.pop(key, None) for key in optional if key not in identity]
        if any(unrecorded):
            logger.warning(
                "The checkpoint does not record the nodes and faces of all its boundary "
                "conditions, loads, rollers and initial velocities, so those are not compared: "
                "the node sets must be those of the run that wrote it"
            )
        # Named when mesh and boundary conditions are otherwise the same (a changed mesh or
        # condition is refused by its hash below).
        if all(identity.get(key) == current.get(key) for key in ("mesh_sha256", "boundary_hash")):
            for key in ("boundary_bindings", "roller_and_start_bindings"):
                bindings = boundary_binding_mismatch(identity.get(key), current.get(key))
                if bindings is not None:
                    raise ValueError(
                        f"Checkpoint boundary nodes differ from this run's: {bindings}"
                    )
        composite = identity_mismatch(identity.get(IDENTITY_KEY), current.get(IDENTITY_KEY))
        if composite is not None:
            raise ValueError(f"Checkpoint composite-boxel mismatch: {composite}")
        compared.update(dict.fromkeys(current))
        compared.setdefault("boundary_bindings")
        compared.setdefault("roller_and_start_bindings")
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

    def _warn_on_other_ticonstit(self, metadata: dict[str, Any]) -> None:
        """Warn when a Law card's checkpoint was written with another nw-ticonstit."""
        if self._layout is None or "user_law" not in self._layout.identity:
            return
        provenance = metadata.get("provenance")
        saved = provenance.get("nw-ticonstit") if isinstance(provenance, dict) else None
        current = _ticonstit_version()
        if saved != current:
            logger.warning(
                "The checkpoint was written with nw-ticonstit %s, this run has %s. A law "
                "shipped with ticonstit is identified by its name and version only; if its "
                "update changed without a new version, the restart continues with the new one.",
                saved or "of an unrecorded version",
                current or "of an unknown version",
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
        # Checkpoints from before the names were recorded are judged by their controls alone.
        lost = sorted(set(metadata.get("control_names") or ()) - saved.keys())
        if lost:
            raise ValueError(
                f"Checkpoint strategy controller state is incomplete: {', '.join(lost)} was "
                "written and is missing now"
            )
        retired = saved.keys() & _RETIRED_CONTROLS
        if retired:
            logger.info(
                "Checkpoint carries retired controller state %s; it is ignored",
                ", ".join(sorted(retired)),
            )
            saved = {name: value for name, value in saved.items() if name not in retired}
            controls = {name: value for name, value in controls.items() if name not in retired}
        differing = (saved.keys() ^ controls.keys()) & _STABLE_COURANT_CONTROLS
        if differing:
            logger.info(
                "Checkpoint and run do not both follow the stable Courant number of the deformed "
                "mesh; it restarts from the value of the start mesh"
            )
            saved = {name: value for name, value in saved.items() if name not in differing}
            controls = {name: value for name, value in controls.items() if name not in differing}
        if not saved.keys() & _REACTION_CONTROLS:
            controls = {k: value for k, value in controls.items() if k not in _REACTION_CONTROLS}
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

    @staticmethod
    def _step_dirs(directory: Path) -> list[Path]:
        """The checkpoints in ``directory``, by step number."""
        return sorted(
            (d for d in directory.iterdir() if d.is_dir() and d.name.startswith("step_")),
            key=lambda d: d.name,
        )

    def replaces_later(self, step: int | None) -> bool:
        """Whether a run that starts anew (``step`` ``None``) or restarts from ``step`` writes its
        checkpoints where those of the run before may be. A restart from another folder leaves the
        folder it writes to as it is, which may be of another run."""
        if not self.enabled:
            return False
        if step is None:
            return True
        return Path(self._config.restart_from).resolve() == self._checkpoint_dir.resolve()

    def set_aside_later(self, step: int | None) -> None:
        """Rename the checkpoints after ``step``, the one a run restarts from, or all for a new run
        (``None``), when the run writes its own into the same folder (``replaces_later``).

        They belong to the run that this one leaves behind. As ``superseded_<step>`` they are
        seen neither by the search for the latest checkpoint nor by the pruning; none is deleted.
        The manifests of a decomposed run there become ``step_<step>.abandoned_<token>.json``, the
        name under which :mod:`tidist.checkpoint` keeps their shards.
        """
        if not self.replaces_later(step) or not self._checkpoint_dir.is_dir():
            return
        kept = "" if step is None else f"step_{step:08d}"
        renamed = []
        for path in self._step_dirs(self._checkpoint_dir):
            if path.name <= kept:
                continue
            name = "superseded_" + path.name.removeprefix("step_")
            target, copy = path.with_name(name), 2
            while target.exists():
                target, copy = path.with_name(f"{name}_{copy}"), copy + 1
            path.rename(target)
            renamed.append(f"{path.name} -> {target.name}")
        if renamed:
            which = (
                "checkpoints of an earlier run"
                if step is None
                else f"checkpoints after step {step}, from which this run restarts"
            )
            logger.warning(
                "%s holds %s; they are kept under other names and no longer used: %s",
                self._checkpoint_dir,
                which,
                ", ".join(renamed),
            )
        if any(self._checkpoint_dir.glob("step_*.json")):
            from tidist import serial_context
            from tidist.checkpoint import ShardedCheckpoint

            store = ShardedCheckpoint(serial_context(), self._checkpoint_dir, identity={})
            store.retire_later(0 if step is None else step)

    def _find_latest(self, restart_dir: Path) -> Path:
        """Find the checkpoint directory with the highest step number."""
        candidates = self._step_dirs(restart_dir)
        if not candidates:
            if any(restart_dir.glob("step_*.json")):
                raise ValueError(
                    f"{restart_dir} holds checkpoints of a decomposed run (parallel.decomposition); "
                    "a run without a decomposition cannot restart from them"
                )
            raise FileNotFoundError(f"No checkpoints found in {restart_dir}")
        return candidates[-1]

    def _prune(self) -> None:
        """Delete the oldest checkpoints beyond ``keep_last``."""
        if not self._checkpoint_dir.exists():
            return
        candidates = self._step_dirs(self._checkpoint_dir)
        while len(candidates) > self._keep_last:
            oldest = candidates.pop(0)
            for f in oldest.iterdir():
                f.unlink()
            oldest.rmdir()
            logger.debug("Pruned old checkpoint: %s", oldest)


def _ticonstit_version() -> str | None:
    """The installed version of nw-ticonstit, or ``None`` when its metadata is missing."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("nw-ticonstit")
    except PackageNotFoundError:
        return None


def compute_config_hash(config_dict: dict) -> str:
    """Compute a short hash of the config for compatibility checks."""
    raw = json.dumps(config_dict, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]
