"""Mechanical route of the ``composite_boxel`` block: elastic phase groups plus pair groups.

Pure elements run the constant-stiffness elastic integrator of their phase card. Each pair code
runs one ``CompositeBoxelIntegrator`` over its elements (the elements its geometry file names,
taken out of the lower phase card's group that bookkeeps them). All groups accumulate into the
shared nodal fields of a ``GroupedMechanicalOperator``.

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
#: Interface output fields, arrays over all elements and Gauss points (zero off the pairs).
INTERFACE_OUTPUT_NAMES = ("interface_z", "interface_s", "interface_traction")


def interface_law(config: Any):
    """Resolved Chen-2021 parameters of ``composite_boxel.interface`` (tifft's mapping)."""
    from ticonstit.CohesiveChen2021 import resolve_chen2021_params

    iface = config.composite_boxel.interface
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

    def __init__(self, group_operators: Any, sim: Any, composite_integrators: Any) -> None:
        super().__init__(group_operators, sim=sim)
        self.composite_integrators = tuple(composite_integrators)

    def trial_state_fields(self) -> dict[str, Any]:
        """The base flags plus one local-failure flag per pair group."""
        fields = super().trial_state_fields()
        for integrator in self.composite_integrators:
            fields[f"{LOCAL_FAILURE_PREFIX}{integrator.binding.region}"] = integrator.failure
        return fields

    def commit_step(self, sim: Any = None) -> None:
        """Accept the interface state at the converged displacement (device copies only)."""
        for integrator in self.composite_integrators:
            integrator.commit_step()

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
        out = {
            name: np.zeros((nelm, ngp) if name == "interface_z" else (nelm, ngp, 3))
            for name in wanted
        }
        for integrator in self.composite_integrators:
            values = integrator.interface_outputs()
            ids = np.asarray(integrator.binding.element_ids, dtype=np.int64)
            for name in wanted:
                out[name][ids] = values[name]
        return out


def build_composite_boxel_operator(config: Any, sim: Any) -> dict[str, Any]:
    """Build the route's mechanical operator (see the module docstring)."""
    from tifem.FE_integrators.FE_integrator_Disp_CompositeBoxel import CompositeBoxelIntegrator
    from tifem.FE_integrators.FE_integrator_Disp_Elastic import (
        MechanicalIntegrator as ElasticMechanicalIntegrator,
    )
    from tifem.Sim_managers.allocation.composite_boxel_geometry import composite_pair_bindings

    mode = getattr(getattr(getattr(sim, "fields", None), "metadata", None), "mode", None)
    if mode == "compact":
        raise NotImplementedError(
            "composite_boxel runs on global field storage; set "
            "optimization.field_allocation='global' or 'adaptive'."
        )
    params = interface_law(config)
    bindings = composite_pair_bindings(config)
    nelm = int(sim.NELM)
    pair_ids = np.concatenate([b.element_ids for b in bindings]).astype(np.int64)
    is_pair = np.zeros(nelm, dtype=bool)
    is_pair[pair_ids] = True

    sub_ops = []
    covered = np.zeros(nelm, dtype=np.int64)
    for group in _per_material_groups(sim):
        ids = np.asarray(group.element_ids, dtype=np.int64).reshape(-1)
        ids = ids[~is_pair[ids]]
        if not ids.size:
            continue
        integrator = ElasticMechanicalIntegrator(sim)
        integrator._formulation = "small_strain"
        integrator.set_constitutive_group(group.constitutive, ids)
        sub_ops.append(_GroupMechanicalSubOperator(sim, integrator))
        covered[ids] += 1
    composite = []
    for binding in bindings:
        integrator = CompositeBoxelIntegrator(sim, binding, params)
        composite.append(integrator)
        sub_ops.append(_GroupMechanicalSubOperator(sim, integrator))
        covered[np.asarray(binding.element_ids, dtype=np.int64)] += 1
    if np.any(covered != 1):
        bad = int(np.flatnonzero(covered != 1)[0])
        raise RuntimeError(
            f"composite_boxel route: element {bad} is assigned to {int(covered[bad])} groups; "
            "every element must belong to exactly one phase or pair group."
        )
    return {"mechanical": CompositeBoxelMechanicalOperator(sub_ops, sim, composite)}
