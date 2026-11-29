"""Confirm each ``phi_solver.type`` is factory-backed without running a simulation.

Entry point: :func:`probe_factory`. Phi types come from the live schema ``Literal``;
each is checked against the ``SolverFactory._create_damage_solver`` branch that
tests it (AST-parsed) and against an import from ``tisolvers.damage``.
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from collections.abc import Callable
from dataclasses import dataclass

from tifem.capabilities.authoring_data.evidence import EvidenceLevel

#: Expected ``phi_solver.type`` -> class (cg and fista both build a FISTASolver).
_EXPECTED_PHI_CLASS: dict[str, str] = {
    "cg": "FISTASolver",
    "fista": "FISTASolver",
    "pdas_cg": "PDASCGSolver",
    "pdas_vi": "PDASVISolver",
    "hybrid": "HybridDamageSolver",
}


def _string_consts(node: ast.AST) -> set[str]:
    """All string-literal values appearing anywhere under ``node`` (e.g. a test)."""
    return {
        n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str)
    }


def _returned_call_names(stmts: list[ast.stmt]) -> set[str]:
    """Callee names of ``return SomeClass(...)`` statements within ``stmts``."""
    names: set[str] = set()
    for stmt in stmts:
        for n in ast.walk(stmt):
            if isinstance(n, ast.Return) and isinstance(n.value, ast.Call):
                func = n.value.func
                if isinstance(func, ast.Name):
                    names.add(func.id)
                elif isinstance(func, ast.Attribute):
                    names.add(func.attr)
    return names


def _phi_branch_classes(func: Callable[..., object]) -> dict[str, set[str]]:
    """Map each dispatch ``phi`` token to the classes its own ``if`` branch returns.

    Per-branch pairing catches a cross-wiring that whole-function matching would mask.
    """
    tree = ast.parse(textwrap.dedent(inspect.getsource(func)))
    fn: ast.FunctionDef | None = next(
        (
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == func.__name__
        ),
        None,
    )
    mapping: dict[str, set[str]] = {}
    if fn is None:
        return mapping
    for node in ast.walk(fn):
        if not isinstance(node, ast.If):
            continue
        tokens = _string_consts(node.test)
        returned = _returned_call_names(node.body)
        if not returned:
            continue
        for token in tokens:
            mapping.setdefault(token, set()).update(returned)
    return mapping


@dataclass(frozen=True)
class PhiSolverSupport:
    """Factory support verdict for one ``phi_solver.type`` value."""

    phi_type: str
    solver_class: str
    factory_backed: bool
    importable: bool
    evidence: EvidenceLevel = EvidenceLevel.factory_constructible


@dataclass(frozen=True)
class FactoryProbe:
    """Per-phi-type factory support, plus the HybridDamageSolver verdict."""

    phi_supports: tuple[PhiSolverSupport, ...]
    hybrid_constructible: bool

    def all_backed(self) -> bool:
        """True iff every reflected phi type is factory-backed and importable."""
        return bool(self.phi_supports) and all(
            s.factory_backed and s.importable for s in self.phi_supports
        )

    def support(self, phi_type: str) -> PhiSolverSupport | None:
        """Return the support verdict for ``phi_type``, or ``None``."""
        for s in self.phi_supports:
            if s.phi_type == phi_type:
                return s
        return None


def probe_factory() -> FactoryProbe:
    """Reflect ``_create_damage_solver`` and ``tisolvers.damage`` to confirm phi support.

    Raises:
        RuntimeError: a live phi type has no entry in :data:`_EXPECTED_PHI_CLASS`.
    """
    import tisolvers.damage as td
    from tifem.capabilities.authoring_data.schema_probe import _literal_values
    from tifem.Sim_managers.config.schema import PhiSolverConfig
    from tifem.Sim_managers.factories.solver_factory import _create_damage_solver

    # _literal_values unwraps Optional/Union/Annotated Pydantic v2 annotations.
    ann = PhiSolverConfig.model_fields["type"].annotation
    phi_types = _literal_values(ann)
    if not phi_types:
        raise RuntimeError(
            "factory_probe: PhiSolverConfig.type is not a Literal (or Union of "
            f"Literals) ({ann!r}) — cannot enumerate phi solver types."
        )

    branch_classes = _phi_branch_classes(_create_damage_solver)

    supports: list[PhiSolverSupport] = []
    for phi in phi_types:
        expected_cls = _EXPECTED_PHI_CLASS.get(phi)
        if expected_cls is None:
            raise RuntimeError(
                f"factory_probe: phi_solver.type={phi!r} has no known factory class; "
                "the schema added a solver type this probe does not yet map. Update "
                "_EXPECTED_PHI_CLASS after confirming its _create_damage_solver branch."
            )
        factory_backed = expected_cls in branch_classes.get(phi, set())
        cls_obj = getattr(td, expected_cls, None)
        importable = isinstance(cls_obj, type)
        supports.append(
            PhiSolverSupport(
                phi_type=phi,
                solver_class=expected_cls,
                factory_backed=factory_backed,
                importable=importable,
            )
        )

    hybrid = next((s for s in supports if s.phi_type == "hybrid"), None)
    hybrid_constructible = bool(hybrid and hybrid.factory_backed and hybrid.importable)

    return FactoryProbe(
        phi_supports=tuple(supports),
        hybrid_constructible=hybrid_constructible,
    )


__all__ = ["FactoryProbe", "PhiSolverSupport", "probe_factory"]
