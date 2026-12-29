from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .constraints import ConstraintPolicyBase
from .loads import ExternalLoadBase
from .utils import zero_field


@dataclass
class BCContext:
    constraints: ConstraintPolicyBase | None = None
    loads: list[ExternalLoadBase] | None = None
    field_constraints: dict[str, ConstraintPolicyBase] | None = None
    # Follower loads the explicit strategies subtract from the internal force each step
    # (``subtract_from_internal_force``); kept out of ``loads``, whose f_ext the implicit
    # operators assemble.
    explicit_loads: list[ExternalLoadBase] | None = None
    # What each boundary condition and load of the configuration was resolved to, in
    # configuration order (``BCContextFactory.create``): the node ids, or for a pressure the
    # load whose ``faces`` it acts on. A checkpoint records their digests, since region names do
    # not identify their members; ``None`` for a run without checkpoints.
    bindings: tuple[dict[str, Any], ...] | None = None

    def build(self, state: Any) -> None:
        if self.constraints is not None:
            self.constraints.build(state)
        if self.field_constraints:
            for constraint in self.field_constraints.values():
                if constraint is not None:
                    constraint.build(state)
        if self.loads:
            for load in self.loads:
                load.build(state)

    def get_constraints(self, field: str) -> ConstraintPolicyBase | None:
        if field == "displacement":
            return self.constraints
        if self.field_constraints:
            return self.field_constraints.get(field)
        return None

    def assemble_fext(self, state: Any, out_fext, *, add: bool = False) -> None:
        if not add:
            zero_field(out_fext)
        if self.loads:
            for load in self.loads:
                load.assemble_fext(state, out_fext, add=True)

    def apply_Kext(self, v, state: Any, out_y, *, add: bool = True) -> None:
        # Convention: out_y += Kext*v (caller subtracts later)
        if not add:
            zero_field(out_y)
        if self.loads:
            for load in self.loads:
                if load.contributes_tangent():
                    load.apply_Kext(v, state, out_y)
