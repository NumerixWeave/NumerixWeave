"""Mechanical route of the ``composite_boxel`` block: elastic phase groups plus pair groups.

Every pure element runs in one ``CompositeBoxelElasticIntegrator``, whose stiffness is a row of
a per-card table: the Pattern-2 stiffness of an anisotropic card's global-frame ticonstit law
(``composite_boxel_geometry.anisotropic_phase_laws``, the law whose 4-tensor the pair elements
of that phase use), or the isotropic group law's own stiffness. Each pair group (one pair code
and one resolved interface card, ``composite_boxel_geometry.composite_pair_bindings``) is a
parameter slot of the one ``CompositeBoxelIntegrator`` that runs every pair element, group by
group, with the Chen parameters of that card; the pair elements are the ones the geometry file
names, taken out of the lower phase card's group that bookkeeps them. With a body-labelled
geometry the interfaces between different bodies of one material pair and card share a group.
Stiffnesses and parameters reach the kernels as tables, so the elastic and the interface
kernels each compile once, whatever the number of phases and groups. Both integrators
accumulate into the shared nodal fields of a ``GroupedMechanicalOperator``.

Checkpoints hold each pair group's committed interface state (``checkpoint_state_fields``) and
the fingerprints a restart must match (``checkpoint_identity``); see
``strategies/_composite_checkpoint.py``.

Transaction: the interface state is committed by :meth:`CompositeBoxelMechanicalOperator.commit_step`,
which the quasi-static strategy calls once a load step converged. The operator's trial fields are
the 0-D local-failure flags of the pair groups; a raised flag makes the Newton-Krylov residual
norm raise, and the strategy restores the step's snapshot and cuts the step back. Nothing else
needs restoring: a solve never writes the committed state.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from tifem.Sim_managers.factories.operator_factory import (
    GroupedMechanicalOperator,
    _GroupMechanicalSubOperator,
    _per_material_groups,
)

#: Prefix of the trial-field name of a pair group's local-failure flag (suffix: mesh region).
LOCAL_FAILURE_PREFIX = "composite_local_failure_region_"
#: Prefix of the flag of a body-labelled pair group (suffix: the group name).
LOCAL_FAILURE_GROUP_PREFIX = "composite_local_failure_pair_"
#: Interface output fields, arrays over all elements and Gauss points (zero off the pairs;
#: the body fields are -1 there and give the plus/minus phase without body labels).
INTERFACE_OUTPUT_NAMES = (
    "interface_z",
    "interface_s",
    "interface_traction",
    "interface_body_plus",
    "interface_body_minus",
)


def interface_law(
    config: Any, plus_phase: int, minus_phase: int, bodies: tuple[int, int] | None = None
):
    """Resolved Chen-2021 parameters of an interface's ``composite_boxel.interface`` card.

    The pair is unordered. A single card governs every pair; a list gives the body pair's own
    card, the phase pair's card or the default one (``ValueError`` naming the interface when
    there is none). The mapping of the card's keys is tifft's.
    """
    return _resolved_params(config.composite_boxel.interface_card(plus_phase, minus_phase, bodies))


def binding_law(config: Any, binding: Any):
    """Resolved Chen-2021 parameters of a pair group's card (``binding.card_index``)."""
    interface = config.composite_boxel.interface
    card = interface if binding.card_index is None else interface[binding.card_index]
    return _resolved_params(card)


def _resolved_params(iface: Any):
    from ticonstit.CohesiveChen2021 import resolve_chen2021_params

    return resolve_chen2021_params(
        {
            "t0n": iface.t0n,
            "t0t": iface.t0t,
            "GIc": iface.GIc,
            "GIIc": iface.GIIc,
            "eta": iface.eta_shape,
            "mu_interface": iface.mu_interface,
            "viscosity": 0.0,
        }
    )


class CompositeBoxelMechanicalOperator(GroupedMechanicalOperator):
    """Grouped operator that also commits and reports the pair groups' interface state."""

    def __init__(self, group_operators: Any, sim: Any, composite: Any) -> None:
        super().__init__(group_operators, sim=sim)
        #: The integrator of all pair groups, and its per-group views.
        self.composite = composite
        self.composite_integrators = tuple(composite.groups)

    def trial_state_fields(self) -> dict[str, Any]:
        """The base flags plus one local-failure flag per pair group."""
        fields = super().trial_state_fields()
        for integrator in self.composite_integrators:
            fields[failure_flag_name(integrator.binding)] = integrator.failure
        return fields

    def composite_failure_report(self, flag_name: str) -> str | None:
        """Why the pair group behind ``flag_name`` failed: its region and, with body labels,
        the body pairs whose local solve did not converge (one host read, on failure only)."""
        for integrator in self.composite_integrators:
            binding = integrator.binding
            if failure_flag_name(binding) != flag_name:
                continue
            text = (
                "the local surface-jump solve did not converge at a Gauss point of the "
                f"composite boxels of pair region {binding.region}"
            )
            if binding.body_plus is None:
                return text
            status = integrator.status()
            failed = np.flatnonzero(status.reshape(-1, integrator.nGP).max(axis=1) != 0)
            lo = np.minimum(binding.body_plus[failed], binding.body_minus[failed])
            hi = np.maximum(binding.body_plus[failed], binding.body_minus[failed])
            pairs = sorted({(int(a), int(b)) for a, b in zip(lo, hi, strict=True)})
            return text + " between body pair(s) " + ", ".join(f"[{a}, {b}]" for a, b in pairs)
        return None

    def checkpoint_state_fields(self) -> dict[str, Any]:
        """Committed interface damage and local unknowns of every pair group, for checkpoints."""
        from tifem.Sim_managers.strategies._composite_checkpoint import checkpoint_state_fields

        return checkpoint_state_fields(self.composite_integrators)

    def checkpoint_identity(self, config: Any) -> dict[str, Any]:
        """Per-pair and per-phase fingerprints a restart must match (see ``_composite_checkpoint``)."""
        from tifem.Sim_managers.strategies._composite_checkpoint import checkpoint_identity

        return checkpoint_identity(config, self.composite_integrators)

    def commit_step(self, sim: Any = None) -> None:
        """Accept the interface state at the converged displacement (device copies only)."""
        self.composite.commit_step()

    def interface_output_fields(self, names: Any = None) -> dict[str, np.ndarray]:
        """``interface_z`` ``(NELM, nGP)``, ``interface_s`` / ``interface_traction``
        ``(NELM, nGP, 3)`` of the last solve, zero on elements without an interface.

        ``names`` restricts the result (None: all). Separation in m and traction in Pa for SI
        decks, global frame.
        """
        wanted = INTERFACE_OUTPUT_NAMES if names is None else tuple(names)
        wanted = tuple(name for name in INTERFACE_OUTPUT_NAMES if name in wanted)
        if not wanted:
            return {}
        nelm = int(self.sim.NELM)
        ngp = int(self.sim.element.nGP)
        out = {}
        for name in wanted:
            if name in _BODY_OUTPUTS:
                out[name] = np.full((nelm, ngp), -1, dtype=np.int32)
            else:
                out[name] = np.zeros((nelm, ngp) if name == "interface_z" else (nelm, ngp, 3))
        for integrator in self.composite_integrators:
            binding = integrator.binding
            ids = np.asarray(binding.element_ids, dtype=np.int64)
            solved = [name for name in wanted if name not in _BODY_OUTPUTS]
            if solved:
                values = integrator.interface_outputs()
                for name in solved:
                    out[name][ids] = values[name]
            for name in wanted:
                if name in _BODY_OUTPUTS:
                    out[name][ids] = _body_column(binding, _BODY_OUTPUTS[name])[:, None]
        return out


_BODY_OUTPUTS = {"interface_body_plus": "plus", "interface_body_minus": "minus"}


def _body_column(binding: Any, side: str) -> np.ndarray:
    """Each element's plus or minus body (its phase without body labels)."""
    bodies = binding.body_plus if side == "plus" else binding.body_minus
    if bodies is None:
        phase = binding.plus_phase if side == "plus" else binding.minus_phase
        return np.full(len(binding.element_ids), int(phase), dtype=np.int32)
    return np.asarray(bodies, dtype=np.int32)


def failure_flag_name(binding: Any) -> str:
    """Trial-flag name of a pair group: by region, or by group name with body labels."""
    if binding.body_plus is None:
        return f"{LOCAL_FAILURE_PREFIX}{binding.region}"
    return f"{LOCAL_FAILURE_GROUP_PREFIX}{binding.name}"


def _refuse_unused_cards(config: Any, bindings: Any) -> None:
    """A listed phase pair or body pair that no element of the geometry joins is a typo."""
    block = config.composite_boxel
    unused = block.unused_pair_cards((b.plus_phase, b.minus_phase) for b in bindings)
    if unused:
        present = sorted({tuple(sorted((b.plus_phase, b.minus_phase))) for b in bindings})
        raise ValueError(
            "composite_boxel.interface lists phase pair(s) "
            f"{[list(pair) for pair in unused]} that no element of the geometry joins (pairs "
            f"present: {[list(pair) for pair in present]}); remove the card(s) or fix the pair"
        )
    labelled = any(b.body_plus is not None for b in bindings)
    present_bodies = sorted({pair for b in bindings for pair in b.body_pairs})
    unused = block.unused_body_cards(present_bodies)
    if unused and not labelled:
        raise ValueError(
            f"composite_boxel.interface lists body pair(s) {[list(p) for p in unused]}, but the "
            "geometry file has no body labels (format version 1); write it from a body-labelled "
            "image (tiprpo composite_boxel_geometry with body_phase) or key the cards by pair"
        )
    if unused:
        raise ValueError(
            "composite_boxel.interface lists body pair(s) "
            f"{[list(pair) for pair in unused]} that no pair element of the geometry joins "
            f"(body pairs present: {[list(pair) for pair in present_bodies]}); remove the "
            "card(s) or fix the bodies"
        )


def build_composite_boxel_operator(config: Any, sim: Any) -> dict[str, Any]:
    """Build the route's mechanical operator (see the module docstring)."""
    from tifem.FE_integrators.FE_integrator_Disp_CompositeBoxel import CompositeBoxelIntegrator
    from tifem.FE_integrators.FE_integrator_Disp_CompositeBoxelElastic import (
        CompositeBoxelElasticIntegrator,
    )
    from tifem.Sim_managers.allocation.composite_boxel_geometry import (
        anisotropic_phase_laws,
        composite_pair_bindings,
        load_geometry,
    )

    mode = getattr(getattr(getattr(sim, "fields", None), "metadata", None), "mode", None)
    if mode == "compact":
        raise NotImplementedError(
            "composite_boxel runs on global field storage; set "
            "optimization.field_allocation='global' or 'adaptive'."
        )
    # One global-frame law per anisotropic card, shared by its pure and pair elements.
    phase_laws = anisotropic_phase_laws(config)
    bindings = composite_pair_bindings(config, phase_laws)
    # The cards are checked against the interfaces present before any kernel is built.
    params = [binding_law(config, b) for b in bindings]
    _refuse_unused_cards(config, bindings)
    nelm = int(sim.NELM)
    pair_ids = np.concatenate([b.element_ids for b in bindings]).astype(np.int64)
    is_pair = np.zeros(nelm, dtype=bool)
    is_pair[pair_ids] = True

    # Card id of every pure element, from its region (pure phase p is region p). The material
    # groups cannot tell anisotropic cards apart: their parameter rows leave the orientation
    # out, so two plies of one stiffness share a row.
    card_of_element = np.full(nelm, -1, dtype=np.int64)
    if phase_laws:
        region_card = {int(r): int(card.id) for card in config.materials for r in card.regions}
        regions = np.asarray(load_geometry(config).mat_id, dtype=np.int64)
        for region, card_id in region_card.items():
            card_of_element[regions == region] = card_id

    sub_ops = []
    covered = np.zeros(nelm, dtype=np.int64)
    card_constitutive, card_elements, card_pattern2 = [], [], []
    for group in _per_material_groups(sim):
        ids = np.asarray(group.element_ids, dtype=np.int64).reshape(-1)
        ids = ids[~is_pair[ids]]
        if not ids.size:
            continue
        cards = np.unique(card_of_element[ids])
        if not any(int(card) in phase_laws for card in cards):
            # Isotropic cards: one table row per group, as without anisotropic phases.
            subsets = [(ids, None)]
        else:
            subsets = [
                (ids[card_of_element[ids] == card], phase_laws.get(int(card))) for card in cards
            ]
        for subset, law in subsets:
            card_constitutive.append(group.constitutive)
            card_elements.append(subset)
            card_pattern2.append(law)
            covered[subset] += 1
    # One elastic integrator over every pure element, card by card in the order above: the
    # stiffness is a per-card table row, so its kernels compile once.
    if card_elements:
        elastic = CompositeBoxelElasticIntegrator(sim)
        elastic._formulation = "small_strain"
        elastic.bind_cards(card_constitutive, card_elements, card_pattern2)
        sub_ops.append(_GroupMechanicalSubOperator(sim, elastic))
    # One integrator for every pair group (its points group by group): one set of kernels.
    composite = CompositeBoxelIntegrator(sim, bindings, params)
    sub_ops.append(_GroupMechanicalSubOperator(sim, composite))
    for binding in bindings:
        covered[np.asarray(binding.element_ids, dtype=np.int64)] += 1
    if np.any(covered != 1):
        bad = int(np.flatnonzero(covered != 1)[0])
        raise RuntimeError(
            f"composite_boxel route: element {bad} is assigned to {int(covered[bad])} groups; "
            "every element must belong to exactly one phase or pair group."
        )
    return {"mechanical": CompositeBoxelMechanicalOperator(sub_ops, sim, composite)}
