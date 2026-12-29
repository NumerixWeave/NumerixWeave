"""Checkpoint identity and state of the composite-boxel interface.

The committed interface state of every pair group, the damage ``z_accepted`` and the local
unknowns ``q_accepted`` at each of its Gauss points, is saved as two supplemental fields per
group (``composite_interface_pair_<name>_z`` and ``..._q``; ``<name>`` is ``<i>_<j>``, the
sorted phase ids, followed by ``_bodies_<a>_<b>`` when body cards split a pair code over several
groups), in the group's owned-element order. The groups share one integrator; each group's
fields are its rows of the shared record (``CompositeBoxelGroup``), so the arrays and names are
those the earlier per-group integrators wrote, and their checkpoints
load unchanged. The layout identity records, per group, that order
(a digest of the original element ids), the geometry the local solve reads, and fingerprints of
the group's resolved Chen card and of each phase's material stiffness and orientation; with a
body-labelled geometry also, per body pair, its group, elements, geometry and card. A restart
with a changed law or geometry is refused naming the body pair, pair or phase and what differs.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from typing import Any

import numpy as np

#: Layout identity key of the composite-boxel entries.
IDENTITY_KEY = "composite_boxel"


def _pair_name(binding: Any) -> str:
    name = getattr(binding, "name", "")
    if name:
        return name
    i, j = sorted((int(binding.plus_phase), int(binding.minus_phase)))
    return f"{i}_{j}"


def _digest(*arrays: Any) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        a = np.ascontiguousarray(array)
        digest.update(str(a.dtype).encode())
        digest.update(str(a.shape).encode())
        digest.update(a.tobytes())
    return "sha256:" + digest.hexdigest()


def _json_digest(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(text.encode()).hexdigest()


def state_field_names(binding: Any) -> tuple[str, str]:
    """Names of a pair group's committed damage and local-unknown fields."""
    base = f"composite_interface_pair_{_pair_name(binding)}"
    return f"{base}_z", f"{base}_q"


def checkpoint_state_fields(integrators: Any) -> dict[str, Any]:
    """Supplemental checkpoint fields of the pair groups (device fields, no copy)."""
    fields = {}
    for integrator in integrators:
        z_name, q_name = state_field_names(integrator.binding)
        fields[z_name] = integrator.z_accepted
        fields[q_name] = integrator.q_accepted
    return fields


def checkpoint_identity(config: Any, integrators: Any) -> dict[str, Any]:
    """Per-pair and per-phase fingerprints of the composite-boxel route (JSON-ready)."""
    from tifem.Sim_managers.allocation.composite_boxel_geometry import phase_orientation

    cards = {int(region): card for card in config.materials for region in card.regions}
    phases = {}
    pairs = {}
    bodies = {}
    for integrator in integrators:
        binding = integrator.binding
        for phase in (int(binding.plus_phase), int(binding.minus_phase)):
            card = cards[phase]
            phases[str(phase)] = {
                "stiffness": _json_digest(card.Elastic.model_dump(mode="json", exclude={"rho"})),
                "orientation": _digest(np.round(phase_orientation(card), 15)),
            }
        pairs[_pair_name(binding)] = {
            "plus_phase": int(binding.plus_phase),
            "region": int(binding.region),
            "gauss_points": int(integrator.nGP),
            "original_element_ids": _digest(np.asarray(binding.element_ids, dtype=np.int64)),
            "geometry": _digest(binding.c_plus, binding.normal, binding.a_gamma),
            "chen_card": _json_digest(dataclasses.asdict(integrator.params)),
        }
        for a, b in getattr(binding, "body_pairs", ()):
            at = binding.body_pair_elements((a, b))
            bodies[f"{a}_{b}"] = {
                "group": _pair_name(binding),
                "plus_body": int(binding.body_plus[at[0]]),
                "original_element_ids": _digest(
                    np.asarray(binding.element_ids, dtype=np.int64)[at]
                ),
                "geometry": _digest(binding.c_plus[at], binding.normal[at], binding.a_gamma[at]),
                "chen_card": pairs[_pair_name(binding)]["chen_card"],
            }
    identity = {"pairs": pairs, "phases": phases}
    if bodies:
        identity["bodies"] = bodies
    return identity


def identity_mismatch(saved: Any, current: Any) -> str | None:
    """The first difference between two composite-boxel identities, named; None when equal."""
    if saved == current:
        return None
    if saved is None or current is None:
        which = "has no" if saved is None else "has"
        return f"the checkpoint {which} composite-boxel interface state and this run differs"
    labels = {
        "chen_card": "the Chen interface card",
        "geometry": "the geometry (plus fraction, normal or cut area)",
        "original_element_ids": "the pair elements",
        "plus_phase": "the plus phase",
        "plus_body": "the plus body",
        "group": "the pair group",
        "region": "the mesh region",
        "gauss_points": "the Gauss points",
        "stiffness": "the elastic stiffness",
        "orientation": "the orientation",
    }
    saved_bodies, current_bodies = saved.get("bodies", {}), current.get("bodies", {})
    if saved_bodies.keys() != current_bodies.keys():
        return (
            f"body pairs differ: checkpoint {_named(saved_bodies)}, this run "
            f"{_named(current_bodies)}"
        )
    for name in sorted(current_bodies, key=_body_order):
        for key in labels:
            if saved_bodies[name].get(key) != current_bodies[name].get(key):
                pair = name.replace("_", ", ")
                return f"body pair [{pair}]: {labels[key]} differs"
    saved_pairs, current_pairs = saved.get("pairs", {}), current.get("pairs", {})
    if saved_pairs.keys() != current_pairs.keys():
        return (
            f"phase pairs differ: checkpoint {sorted(saved_pairs)}, this run "
            f"{sorted(current_pairs)}"
        )
    for name in sorted(current_pairs):
        for key in labels:
            if saved_pairs[name].get(key) != current_pairs[name].get(key):
                if key in current_pairs[name] or key in saved_pairs[name]:
                    pair = name.replace("_", ", ")
                    return f"pair [{pair}]: {labels[key]} differs"
    saved_phases, current_phases = saved.get("phases", {}), current.get("phases", {})
    for phase in sorted(current_phases.keys() | saved_phases.keys()):
        for key in ("stiffness", "orientation"):
            if saved_phases.get(phase, {}).get(key) != current_phases.get(phase, {}).get(key):
                return f"phase {phase}: {labels[key]} differs"
    return "the composite-boxel identity differs"


def _body_order(name: str) -> tuple[int, ...]:
    return tuple(int(v) for v in name.split("_"))


def _named(entries: Any) -> str:
    return (
        "[" + ", ".join(f"[{n.replace('_', ', ')}]" for n in sorted(entries, key=_body_order)) + "]"
    )
