#!/usr/bin/env python3
"""Inventory branches inside ``@ti.func`` and ``@ti.kernel`` callables.

The audit deliberately distinguishes *observation* from *policy*: runtime
``if`` statements are valid Taichi, so they are reported as review candidates
rather than treated as errors by default.  Use ``--fail-on-findings`` only
after the repository's runtime branches have been triaged.

The implementation combines two lightweight analysis layers:

* ripgrep (when available) enumerates repository Python files while respecting
  ignore rules; a pathlib fallback keeps the command portable;
* Python's AST identifies Taichi decorators, resolves ordinary Taichi import
  aliases, scopes branches to the decorated callable, and recognizes
  ``ti.static(...)`` conditions without importing Taichi.

JSON output contains every decorated callable, including callables with no
``if`` statements, so external LSP/agent tooling can consume the complete
inventory rather than reconstructing it from human-readable findings.
Directory scans exclude test sources by default so the planning report stays
focused on shipped code.  Pass ``--include-tests`` for a whole-repository
inventory; an explicitly named Python file is always audited.

Usage::

    python tools/audit_taichi_branches.py
    python tools/audit_taichi_branches.py libs apps --summary-only
    python tools/audit_taichi_branches.py --json
    python tools/audit_taichi_branches.py --fail-on-findings

Exit codes::

    0  audit completed (findings are informational by default)
    1  non-static branches found with ``--fail-on-findings``
    2  discovery, read, or parse errors prevented a complete audit
"""

from __future__ import annotations

import argparse
import ast
import html
import json
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import quote

from repo_paths import repo_root

_SKIP_DIRS = frozenset(
    {
        ".git",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        ".venv",
        "__pycache__",
        "build",
        "dist",
        "site",
    }
)
_TEST_DIRS = frozenset({"test", "tests"})


@dataclass(frozen=True)
class BranchAudit:
    """One ``if`` statement within a Taichi callable."""

    line: int
    column: int
    condition: str
    static: bool
    loop_depth: int


@dataclass(frozen=True)
class FocusedSuggestion:
    """Focused branch-removal advice plus a large-batch scaling assessment."""

    category: str
    action: str
    scaling: str
    negligible_at_large_batch: bool


@dataclass(frozen=True)
class CallableAudit:
    """One function or method decorated as a Taichi callable."""

    path: str
    qualname: str
    decorator: str
    definition_line: int
    decorator_line: int
    source_start_line: int
    end_line: int
    resolution: str
    branches: tuple[BranchAudit, ...] = field(default_factory=tuple)
    suggestion: FocusedSuggestion | None = None


@dataclass(frozen=True)
class AuditIssue:
    """A file that could not be read or parsed completely."""

    path: str
    message: str


@dataclass
class AuditResult:
    """Complete result returned by :func:`audit_paths`."""

    root: str
    discovery: str
    files_discovered: int
    tests_included: bool
    files_parsed: int = 0
    callables: list[CallableAudit] = field(default_factory=list)
    issues: list[AuditIssue] = field(default_factory=list)
    source_by_path: dict[str, str] = field(default_factory=dict, repr=False)

    @property
    def non_static_branches(self) -> list[tuple[CallableAudit, BranchAudit]]:
        return [
            (callable_audit, branch)
            for callable_audit in self.callables
            for branch in callable_audit.branches
            if not branch.static
        ]

    @property
    def static_branch_count(self) -> int:
        return sum(branch.static for item in self.callables for branch in item.branches)

    def as_dict(self) -> dict[str, object]:
        funcs = sum(item.decorator == "ti.func" for item in self.callables)
        kernels = sum(item.decorator == "ti.kernel" for item in self.callables)
        return {
            "root": self.root,
            "discovery": self.discovery,
            "files_discovered": self.files_discovered,
            "files_parsed": self.files_parsed,
            "tests_included": self.tests_included,
            "summary": {
                "callables": len(self.callables),
                "functions": funcs,
                "kernels": kernels,
                "static_branches": self.static_branch_count,
                "non_static_branches": len(self.non_static_branches),
                "issues": len(self.issues),
            },
            "callables": [asdict(item) for item in self.callables],
            "issues": [asdict(issue) for issue in self.issues],
        }


@dataclass(frozen=True)
class _TaichiBindings:
    module_aliases: frozenset[str]
    decorators: dict[str, str]
    static_aliases: frozenset[str]


def _bindings(tree: ast.Module) -> _TaichiBindings:
    """Resolve normal module-level Taichi import aliases without importing it."""
    module_aliases: set[str] = set()
    decorators: dict[str, str] = {}
    static_aliases: set[str] = set()

    for statement in tree.body:
        if isinstance(statement, ast.Import):
            for alias in statement.names:
                if alias.name == "taichi":
                    module_aliases.add(alias.asname or "taichi")
        elif isinstance(statement, ast.ImportFrom) and statement.module == "taichi":
            for alias in statement.names:
                bound_name = alias.asname or alias.name
                if alias.name in {"func", "kernel"}:
                    decorators[bound_name] = f"ti.{alias.name}"
                elif alias.name == "static":
                    static_aliases.add(bound_name)

    return _TaichiBindings(
        module_aliases=frozenset(module_aliases),
        decorators=decorators,
        static_aliases=frozenset(static_aliases),
    )


def _decorator_kind(decorator: ast.expr, bindings: _TaichiBindings) -> tuple[str, str] | None:
    """Return ``(kind, resolution)`` for a recognized Taichi decorator."""
    if isinstance(decorator, ast.Attribute) and decorator.attr in {"func", "kernel"}:
        if isinstance(decorator.value, ast.Name):
            if decorator.value.id in bindings.module_aliases:
                return f"ti.{decorator.attr}", "import-binding"
            if decorator.value.id == "ti":
                # Preserve useful results for snippets that receive ``ti`` from
                # an execution harness instead of importing it in this file.
                return f"ti.{decorator.attr}", "syntactic-ti"
    elif isinstance(decorator, ast.Name) and decorator.id in bindings.decorators:
        return bindings.decorators[decorator.id], "import-binding"
    return None


def _is_static_test(test: ast.expr, bindings: _TaichiBindings) -> bool:
    """Whether an ``if`` condition is directly wrapped by Taichi ``static``."""
    if not isinstance(test, ast.Call):
        return False
    function = test.func
    if isinstance(function, ast.Name):
        return function.id in bindings.static_aliases
    return (
        isinstance(function, ast.Attribute)
        and function.attr == "static"
        and isinstance(function.value, ast.Name)
        and (function.value.id in bindings.module_aliases or function.value.id == "ti")
    )


def _condition_text(source: str, node: ast.expr) -> str:
    text = ast.get_source_segment(source, node)
    if text is None:
        try:
            text = ast.unparse(node)
        except Exception:  # pragma: no cover - defensive for future AST nodes
            text = "<condition unavailable>"
    return " ".join(text.split())


class _BranchCollector(ast.NodeVisitor):
    """Collect branches in one callable while excluding nested scopes."""

    def __init__(self, source: str, bindings: _TaichiBindings) -> None:
        self.source = source
        self.bindings = bindings
        self.branches: list[BranchAudit] = []
        self.if_nodes: list[ast.If] = []
        self.loop_depth = 0

    def visit_If(self, node: ast.If) -> None:
        self.if_nodes.append(node)
        self.branches.append(
            BranchAudit(
                line=node.lineno,
                column=node.col_offset + 1,
                condition=_condition_text(self.source, node.test),
                static=_is_static_test(node.test, self.bindings),
                loop_depth=self.loop_depth,
            )
        )
        self.generic_visit(node)

    def _visit_loop(self, node: ast.For | ast.AsyncFor | ast.While) -> None:
        self.loop_depth += 1
        self.generic_visit(node)
        self.loop_depth -= 1

    def visit_For(self, node: ast.For) -> None:
        self._visit_loop(node)

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self._visit_loop(node)

    def visit_While(self, node: ast.While) -> None:
        self._visit_loop(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        return

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        return

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        return

    def visit_Lambda(self, node: ast.Lambda) -> None:
        return


def _template_parameter_names(node: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    template_names: set[str] = set()
    arguments = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
    if node.args.vararg is not None:
        arguments.append(node.args.vararg)
    if node.args.kwarg is not None:
        arguments.append(node.args.kwarg)
    for argument in arguments:
        annotation = argument.annotation
        if annotation is None:
            continue
        try:
            annotation_text = ast.unparse(annotation).replace(" ", "")
        except Exception:  # pragma: no cover - defensive for future AST nodes
            continue
        if annotation_text.endswith(".template()") or annotation_text == "template()":
            template_names.add(argument.arg)
    return template_names


def _condition_names(node: ast.If) -> set[str]:
    return {
        child.id
        for child in ast.walk(node.test)
        if isinstance(child, ast.Name) and child.id != "ti"
    }


def _assigned_value(statement: ast.stmt) -> tuple[str, ast.expr] | None:
    if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
        return ast.dump(statement.targets[0], include_attributes=False), statement.value
    if isinstance(statement, ast.AnnAssign) and statement.value is not None:
        return ast.dump(statement.target, include_attributes=False), statement.value
    return None


def _is_safe_select_candidate(node: ast.If) -> bool:
    """Whether a two-arm assignment can plausibly become ``ti.select``."""
    if len(node.body) != 1 or len(node.orelse) != 1 or isinstance(node.orelse[0], ast.If):
        return False
    left = _assigned_value(node.body[0])
    right = _assigned_value(node.orelse[0])
    if left is None or right is None or left[0] != right[0]:
        return False
    unsafe = (ast.Await, ast.Call, ast.NamedExpr, ast.Subscript, ast.Yield, ast.YieldFrom)
    return not any(
        isinstance(child, unsafe) for value in (left[1], right[1]) for child in ast.walk(value)
    )


def _looks_like_index_name(name: str) -> bool:
    lowered = name.lower()
    return (
        lowered in {"i", "ii", "j", "jj", "k", "kk", "l", "ll", "m", "p", "q", "r"}
        or lowered in {"col", "column", "row"}
        or "index" in lowered
        or "idx" in lowered
        or lowered.endswith(("_i", "_j", "_k", "_row", "_col"))
    )


def _is_index_expression(expression: ast.expr) -> bool:
    if any(
        isinstance(child, (ast.Attribute, ast.Call, ast.Subscript))
        for child in ast.walk(expression)
    ):
        return False
    names = [child.id for child in ast.walk(expression) if isinstance(child, ast.Name)]
    return bool(names) and all(_looks_like_index_name(name) for name in names)


def _is_index_relation(expression: ast.expr) -> bool:
    if isinstance(expression, ast.BoolOp):
        return bool(expression.values) and all(
            _is_index_relation(value) for value in expression.values
        )
    if not isinstance(expression, ast.Compare):
        return False
    relation_operators = (ast.Eq, ast.Gt, ast.GtE, ast.Lt, ast.LtE, ast.NotEq)
    if not all(isinstance(operator, relation_operators) for operator in expression.ops):
        return False
    operands = [expression.left, *expression.comparators]
    return all(_is_index_expression(operand) for operand in operands)


def _is_direct_index_relation(expression: ast.expr) -> bool:
    if isinstance(expression, ast.BoolOp):
        return bool(expression.values) and all(
            _is_direct_index_relation(value) for value in expression.values
        )
    return (
        isinstance(expression, ast.Compare)
        and all(
            isinstance(operator, (ast.Eq, ast.Gt, ast.GtE, ast.Lt, ast.LtE, ast.NotEq))
            for operator in expression.ops
        )
        and all(
            isinstance(operand, ast.Name) for operand in (expression.left, *expression.comparators)
        )
    )


def _relation_has_not_equal(expression: ast.expr) -> bool:
    return any(isinstance(child, ast.NotEq) for child in ast.walk(expression))


def _relation_has_ordering(expression: ast.expr) -> bool:
    return any(
        isinstance(child, (ast.Gt, ast.GtE, ast.Lt, ast.LtE)) for child in ast.walk(expression)
    )


def _is_boundary_index_guard(expression: ast.expr) -> bool:
    """Recognize index-versus-bound predicates such as ``i < n - 1``."""
    if isinstance(expression, ast.BoolOp):
        return bool(expression.values) and all(
            _is_boundary_index_guard(value) for value in expression.values
        )
    if not isinstance(expression, ast.Compare):
        return False
    if not all(
        isinstance(operator, (ast.Gt, ast.GtE, ast.Lt, ast.LtE)) for operator in expression.ops
    ):
        return False
    operands = [expression.left, *expression.comparators]
    index_operands = [_is_index_expression(operand) for operand in operands]
    return any(index_operands) and not all(index_operands)


def _integer_literal(expression: ast.expr) -> int | None:
    if isinstance(expression, ast.Constant) and isinstance(expression.value, int):
        return expression.value
    if (
        isinstance(expression, ast.UnaryOp)
        and isinstance(expression.op, ast.USub)
        and isinstance(expression.operand, ast.Constant)
        and isinstance(expression.operand.value, int)
    ):
        return -expression.operand.value
    return None


def _nonnegative_sentinel_name(expression: ast.expr) -> str | None:
    """Return the local guarded by ``node >= 0``-style sentinel logic."""
    if not isinstance(expression, ast.Compare) or len(expression.ops) != 1:
        return None
    left = expression.left
    right = expression.comparators[0]
    operator = expression.ops[0]

    if isinstance(left, ast.Name):
        limit = _integer_literal(right)
        if (isinstance(operator, ast.GtE) and limit == 0) or (
            isinstance(operator, ast.Gt) and limit == -1
        ):
            return left.id
        if isinstance(operator, ast.NotEq) and limit == -1:
            return left.id
    if isinstance(right, ast.Name):
        limit = _integer_literal(left)
        if (isinstance(operator, ast.LtE) and limit == 0) or (
            isinstance(operator, ast.Lt) and limit == -1
        ):
            return right.id
        if isinstance(operator, ast.NotEq) and limit == -1:
            return right.id
    return None


def _subscript_value_uses_name(expression: ast.expr, name: str) -> bool:
    return any(
        isinstance(child, ast.Subscript)
        and any(
            isinstance(index_part, ast.Name) and index_part.id == name
            for index_part in ast.walk(child.slice)
        )
        for child in ast.walk(expression)
    )


def _guard_has_gather_reduction(node: ast.If, sentinel_name: str) -> bool:
    """Recognize a guarded field gather, optionally paired with a lane count."""
    for statement in node.body:
        if (
            isinstance(statement, (ast.AnnAssign, ast.Assign, ast.AugAssign))
            and statement.value is not None
            and _subscript_value_uses_name(statement.value, sentinel_name)
        ):
            return True
    return False


def _guard_has_indexed_access(node: ast.If, sentinel_name: str) -> bool:
    return any(
        isinstance(child, ast.Subscript)
        and any(
            isinstance(index_part, ast.Name) and index_part.id == sentinel_name
            for index_part in ast.walk(child.slice)
        )
        for statement in node.body
        for child in ast.walk(statement)
    )


def _static_sentinel_reductions(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    bindings: _TaichiBindings,
) -> list[tuple[str, str]]:
    """Find fixed-lane sentinel-filtered gathers inside ``ti.static`` loops."""
    matches: list[tuple[str, str]] = []
    for candidate in ast.walk(node):
        if not isinstance(candidate, ast.For) or not _is_static_test(candidate.iter, bindings):
            continue

        assignments: set[str] = set()
        for statement in candidate.body:
            if (
                isinstance(statement, ast.Assign)
                and len(statement.targets) == 1
                and isinstance(statement.targets[0], ast.Name)
                and isinstance(statement.value, ast.Subscript)
            ):
                assignments.add(statement.targets[0].id)
                continue
            if not isinstance(statement, ast.If):
                continue
            sentinel_name = _nonnegative_sentinel_name(statement.test)
            if (
                sentinel_name is None
                or sentinel_name not in assignments
                or not _guard_has_gather_reduction(statement, sentinel_name)
            ):
                continue

            bound = "fixed lane count"
            static_call = candidate.iter
            if static_call.args and isinstance(static_call.args[0], ast.Call):
                range_call = static_call.args[0]
                if (
                    isinstance(range_call.func, ast.Name)
                    and range_call.func.id == "range"
                    and range_call.args
                ):
                    try:
                        bound = ast.unparse(range_call.args[-1])
                    except Exception:  # pragma: no cover - defensive for future AST nodes
                        pass
            matches.append((sentinel_name, bound))
    return matches


def _focused_suggestion(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    decorator: str,
    branches: Sequence[BranchAudit],
    if_nodes: Sequence[ast.If],
    bindings: _TaichiBindings,
) -> FocusedSuggestion | None:
    non_static_branches = [branch for branch in branches if not branch.static]
    non_static_nodes = [item for item in if_nodes if not _is_static_test(item.test, bindings)]
    if not non_static_branches:
        return None

    template_names = _template_parameter_names(node)
    names_by_condition = [_condition_names(item) for item in non_static_nodes]
    if names_by_condition and all(
        not names or names <= template_names for names in names_by_condition
    ):
        return FocusedSuggestion(
            category="compile-time",
            action=(
                "Make the condition explicitly compile-time with ti.static(...), or move "
                "the choice to Python before kernel compilation. The condition only uses "
                "literals or ti.template() parameters."
            ),
            scaling=(
                "After compile-time specialization there is no runtime divergence, so the "
                "branch cost remains zero at and above 5e5 work items."
            ),
            negligible_at_large_batch=True,
        )

    sentinel_reductions = _static_sentinel_reductions(node, bindings)
    if sentinel_reductions:
        sentinel_name, lane_bound = sentinel_reductions[0]
        return FocusedSuggestion(
            category="sentinel-masked-reduction",
            action=(
                f"Treat the `{sentinel_name} >= 0` pattern in the statically unrolled "
                f"`{lane_bound}` lanes as a small masked gather/reduction. Pack the padded "
                "node IDs into a local ti.Vector, form `valid = nodes >= 0`, then compute "
                "`safe_nodes = ti.select(valid, nodes, 0)` before any field access. Gather "
                "each safe lane in the existing ti.static-unrolled loop, form "
                "`masked_values = ti.select(valid, gathered_values, 0)`, and reduce both "
                "masked values and cast validity lanes. Do not put a raw -1 field lookup "
                "inside ti.select. For guarded atomic scatters in the same callable, prefer "
                "compact face-node connectivity plus counts/offsets; redirecting invalid "
                "lanes to node 0 would add useless atomics and contention."
            ),
            scaling=(
                "For k fixed lanes over N faces this predicate is O(kN), so increasing N "
                "does not make a mixed-validity pattern disappear (k=8 gives about four "
                "million predicate evaluations at N=5e5). The vector mask removes lane "
                "divergence but still loads a safe value for padded lanes. If nearly every "
                "face has the same valid count, the original branch may be coherent and "
                "negligible; compare the masked reduction and compact-connectivity forms "
                "with the production face-topology mix."
            ),
            negligible_at_large_batch=False,
        )

    sentinel_accesses = [
        (item, sentinel_name)
        for item in non_static_nodes
        if (sentinel_name := _nonnegative_sentinel_name(item.test)) is not None
        and _guard_has_indexed_access(item, sentinel_name)
    ]
    if sentinel_accesses and len(sentinel_accesses) == len(non_static_nodes):
        sentinel_name = sentinel_accesses[0][1]
        return FocusedSuggestion(
            category="sentinel-index-access",
            action=(
                f"This is an optional-index access guarded by `{sentinel_name} >= 0`. For "
                "reads, compute `valid`, select a safe nonnegative index before the field "
                "lookup, and select the neutral result afterwards. For writes/scatters, "
                "precompute a compact active-index list or dense-to-active map and launch "
                "only valid entries; do not redirect invalid writes to index 0. If the "
                "active map cannot be reused, keeping a coherent guard may be cheaper than "
                "building compaction every step."
            ),
            scaling=(
                "The valid/invalid fraction need not change above 5e5, so this per-item "
                "branch is not automatically negligible. A reusable compact map amortizes "
                "well; a one-off scan/compaction may cost more than a coherent guard. "
                "Profile with the production occupancy and update frequency."
            ),
            negligible_at_large_batch=False,
        )

    index_relations = [item for item in non_static_nodes if _is_index_relation(item.test)]
    index_relation_leads = bool(index_relations) and index_relations[0] is non_static_nodes[0]
    index_relation_dominates = len(index_relations) * 2 >= len(non_static_nodes)
    if index_relations and (index_relation_leads or index_relation_dominates):
        try:
            relation = ast.unparse(index_relations[0].test)
        except Exception:  # pragma: no cover - defensive for future AST nodes
            relation = non_static_branches[0].condition
        remaining_count = len(non_static_nodes) - len(index_relations)
        mixed_note = (
            f" This removes {len(index_relations)} index-relation branch(es); the remaining "
            f"{remaining_count} state/numerical branch(es) need separate treatment."
            if remaining_count
            else ""
        )
        ordered_relation = any(_relation_has_ordering(item.test) for item in index_relations)
        if all(_is_direct_index_relation(item.test) for item in index_relations):
            if ordered_relation:
                structural_action = (
                    "For a triangular relation, decode one compact triangular index into "
                    "(i, j), or precompute the permitted pair list. If both triangles are "
                    "needed, launch them as separate uniform passes; exploit symmetry only "
                    "when the update is algebraically symmetric."
                )
            elif any(_relation_has_not_equal(item.test) for item in index_relations):
                structural_action = (
                    "For off-diagonal pairs, iterate a precomputed/custom (i, j) list or "
                    "decode p in [0, n*(n-1)) into i=p//(n-1), j=p%(n-1), then shift j "
                    "past i. When the dense operation is algebraically reversible, another "
                    "option is a uniform all-pairs pass followed by a short diagonal "
                    "correction pass."
                )
            else:
                structural_action = (
                    "For diagonal pairs, launch a one-index pass and set j=i, or precompute "
                    "the compact diagonal pair list. If both diagonal and off-diagonal work "
                    "are required, separate them into uniform passes; a reversible dense "
                    "operation can instead use a short diagonal correction pass."
                )
        else:
            structural_action = (
                "Precompute the allowed (i, j) relation/stencil offsets and iterate that "
                "compact list, or split diagonal and band/neighbor contributions into "
                "uniform passes. If the dense operation is algebraically reversible, a "
                "short correction pass can remove disallowed pairs afterwards."
            )
        if ordered_relation:
            relation_scaling = (
                "A triangular half of an n-by-n pair space remains about 50% as n grows, "
                "so this branch does not become negligible above 5e5 pairs. Compact "
                "triangular indexing removes both rejected work and divergence; for a "
                "fixed small pair dimension repeated over many points, reuse a precomputed "
                "pair list."
            )
        else:
            relation_scaling = (
                "For a growing square n-by-n pair space, diagonal work is only 1/n; it is "
                "below about 0.15% once n^2 exceeds 5e5 and continues shrinking, although "
                "warp impact still depends on layout. If n is a fixed small tensor/phase "
                "dimension repeated over more spatial points, that fraction does not shrink; "
                "prefer the custom pair list or correction pass."
            )
        return FocusedSuggestion(
            category="iteration-space",
            action=(
                f"Encode `{relation}` in the iteration space instead of selecting values. "
                f"{structural_action}{mixed_note}"
            ),
            scaling=relation_scaling,
            negligible_at_large_batch=False,
        )

    boundary_guards = [item for item in non_static_nodes if _is_boundary_index_guard(item.test)]
    boundary_leads = bool(boundary_guards) and boundary_guards[0] is non_static_nodes[0]
    boundary_dominates = len(boundary_guards) * 2 >= len(non_static_nodes)
    if boundary_guards and (boundary_leads or boundary_dominates):
        return FocusedSuggestion(
            category="boundary-domain-split",
            action=(
                "Encode the full interior in the launch bounds and handle endpoints, fringe "
                "tiles, or halo cells in a separate short pass. For a padded tiled kernel, "
                "launch a branch-free full-tile region plus right/bottom/corner fringe "
                "kernels; for a 1-D stencil, launch [1, n-1) and update the two endpoints "
                "separately. This avoids evaluating a boundary predicate in every interior "
                "lane without forcing eager invalid reads."
            ),
            scaling=(
                "A fixed number of 1-D endpoints becomes negligible as n grows, and a true "
                "surface fringe shrinks relative to volume. That argument does not apply "
                "when 5e5 work items are many repeated short rows/tiles: their boundary "
                "fraction stays fixed, so benchmark the split using the real shape."
            ),
            negligible_at_large_batch=False,
        )

    if decorator == "ti.kernel" and all(branch.loop_depth == 0 for branch in non_static_branches):
        return FocusedSuggestion(
            category="amortized-kernel-scope",
            action=(
                "Keep this kernel-scope decision, or dispatch to two specialized kernels "
                "from Python if the condition is invariant between launches. It is not "
                "inside a Taichi loop, so per-lane predication would add complexity without "
                "removing meaningful divergence."
            ),
            scaling=(
                "The direct decision is O(1) per kernel launch and is amortized by a batch "
                "above 5e5. It stays negligible when the kernel is launched once per "
                "batch and called helpers do not reintroduce the condition per element."
            ),
            negligible_at_large_batch=True,
        )

    condition_text = " ".join(branch.condition.lower() for branch in non_static_branches)
    boundary_tokens = (
        "neighbor",
        "boundary",
        "bounds",
        "index",
        "idx",
        ".shape",
        "d_size",
        "n_grid",
        "n_nodes",
    )
    if any(token in condition_text for token in boundary_tokens):
        return FocusedSuggestion(
            category="boundary-index",
            action=(
                "Replace wrap/clamp chains with modulo or min/max when those operations "
                "preserve the boundary semantics. Otherwise split a branch-free interior "
                "pass from a small boundary pass so interior lanes follow one path."
            ),
            scaling=(
                "Do not assume the current branch stays negligible above 5e5: when it is "
                "evaluated per lane its cost is O(N). A split pass improves with size only "
                "when boundary work grows like surface area rather than volume."
            ),
            negligible_at_large_batch=False,
        )

    if non_static_nodes and all(_is_safe_select_candidate(item) for item in non_static_nodes):
        return FocusedSuggestion(
            category="predication-candidate",
            action=(
                "First check whether the predicate describes a regular subset that can be "
                "encoded in the loop/index mapping. If it does not, these two assignments "
                "are a predication candidate because both arms are simple, side-effect-free "
                "expressions writing the same target; use ti.select only after confirming "
                "that evaluating both values is safe and cheap."
            ),
            scaling=(
                "The current branch is per invocation and its divergence may persist above "
                "5e5. Predication removes divergence but performs both cheap arms, so "
                "confirm the representative large-batch kernel time before keeping it."
            ),
            negligible_at_large_batch=False,
        )

    numerical_tokens = (
        "epsilon",
        " eps",
        "tol",
        "isnan",
        "isfinite",
        "det(",
        "norm",
        "== 0",
        "!= 0",
    )
    if any(token in f" {condition_text}" for token in numerical_tokens):
        return FocusedSuggestion(
            category="numerical-guard",
            action=(
                "Preserve the guard unless both alternatives are numerically safe when "
                "evaluated eagerly. Prefer algebraic regularization or a masked safe "
                "denominator over ti.select when the rejected arm can divide by zero, "
                "overflow, or produce NaN."
            ),
            scaling=(
                "A per-lane numerical guard is O(N); its effect at 5e5 depends on how "
                "rare and spatially coherent the exceptional states are. Static analysis "
                "cannot guarantee that it stays negligible, so profile the target state "
                "distribution."
            ),
            negligible_at_large_batch=False,
        )

    state_tokens = (
        "active",
        "converged",
        "damage",
        "fallback",
        "flag",
        "kind",
        "mask",
        "material",
        "phase",
        "plastic",
        "status",
        "success",
        "type",
        "valid",
        "yield",
    )
    if any(token in condition_text for token in state_tokens):
        return FocusedSuggestion(
            category="state-divergence",
            action=(
                "Partition or sort work by this state and launch homogeneous passes when a "
                "compact active-index list can be reused. For a sparse exceptional set, run "
                "a uniform main pass plus a short correction pass. Consider mask/ti.select "
                "only when both paths are cheap, safe, and structural filtering costs more."
            ),
            scaling=(
                "State heterogeneity can remain constant as N grows, so divergence is not "
                "guaranteed to become negligible above 5e5. Profile with the production "
                "state mix rather than a uniform synthetic field."
            ),
            negligible_at_large_batch=False,
        )

    focus_condition = non_static_branches[0].condition
    if len(focus_condition) > 140:
        focus_condition = f"{focus_condition[:137]}..."
    return FocusedSuggestion(
        category="profile-required",
        action=(
            f"For `{focus_condition}`, first ask whether a custom index/active list can omit "
            "one path, or whether a uniform pass plus a short correction is exact. If the "
            "condition is launch-invariant, dispatch specialized kernels from Python; if it "
            "is spatially localized, split homogeneous passes. Use ti.select only when both "
            "paths are safe and cheap, and otherwise keep the branch until profiling shows "
            "that it is material."
        ),
        scaling=(
            "This condition may execute per element, so its cost can grow as O(N) and "
            "cannot be declared negligible at 5e5 from syntax alone. Measure divergence "
            "and kernel time with representative data at or above that size."
        ),
        negligible_at_large_batch=False,
    )


class _CallableCollector(ast.NodeVisitor):
    """Find decorated definitions and retain their qualified names."""

    def __init__(self, path: str, source: str, bindings: _TaichiBindings) -> None:
        self.path = path
        self.source = source
        self.bindings = bindings
        self.scope: list[str] = []
        self.callables: list[CallableAudit] = []

    def _visit_callable(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self.scope.append(node.name)
        for decorator in node.decorator_list:
            resolved = _decorator_kind(decorator, self.bindings)
            if resolved is None:
                continue
            kind, resolution = resolved
            branches = _BranchCollector(self.source, self.bindings)
            for statement in node.body:
                branches.visit(statement)
            self.callables.append(
                CallableAudit(
                    path=self.path,
                    qualname=".".join(self.scope),
                    decorator=kind,
                    definition_line=node.lineno,
                    decorator_line=decorator.lineno,
                    source_start_line=min(
                        (item.lineno for item in node.decorator_list), default=node.lineno
                    ),
                    end_line=node.end_lineno or node.lineno,
                    resolution=resolution,
                    branches=tuple(
                        sorted(branches.branches, key=lambda item: (item.line, item.column))
                    ),
                    suggestion=_focused_suggestion(
                        node,
                        kind,
                        branches.branches,
                        branches.if_nodes,
                        self.bindings,
                    ),
                )
            )
            break
        self.generic_visit(node)
        self.scope.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_callable(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_callable(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()


def _is_test_source(path: Path) -> bool:
    """Whether a discovered path follows repository test-source conventions."""
    return (
        any(part.lower() in _TEST_DIRS for part in path.parts)
        or path.name == "conftest.py"
        or path.name.startswith("test_")
        or path.name.endswith("_test.py")
    )


def _pathlib_python_files(
    directory: Path, *, include_hidden: bool, include_tests: bool
) -> list[Path]:
    return sorted(
        path
        for path in directory.rglob("*.py")
        if not any(part in _SKIP_DIRS for part in path.relative_to(directory).parts)
        and (include_tests or not _is_test_source(path))
        and (
            include_hidden
            or not any(part.startswith(".") for part in path.relative_to(directory).parts)
        )
    )


def discover_python_files(
    paths: Sequence[Path],
    *,
    use_rg: bool = True,
    include_hidden: bool = False,
    include_tests: bool = False,
) -> tuple[list[Path], str, list[AuditIssue]]:
    """Discover Python inputs, excluding test sources unless requested."""
    discovered: set[Path] = set()
    issues: list[AuditIssue] = []
    rg_available = use_rg and shutil.which("rg") is not None
    methods: set[str] = set()

    for raw_path in paths:
        path = raw_path.resolve()
        if path.is_file():
            methods.add("explicit")
            if path.suffix == ".py":
                discovered.add(path)
            else:
                issues.append(AuditIssue(str(path), "input file is not Python source"))
            continue
        if not path.is_dir():
            issues.append(AuditIssue(str(path), "input path does not exist"))
            continue

        if rg_available:
            rg_command = ["rg", "--files"]
            if include_hidden:
                rg_command.append("--hidden")
            rg_command.extend(
                [
                    "-g",
                    "*.py",
                    *(
                        exclusion
                        for directory in sorted(_SKIP_DIRS)
                        for exclusion in ("-g", f"!**/{directory}/**")
                    ),
                ]
            )
            try:
                completed = subprocess.run(
                    rg_command,
                    cwd=path,
                    capture_output=True,
                    text=True,
                    check=False,
                )
            except OSError:
                completed = None
            if completed is not None and completed.returncode == 0:
                methods.add("ripgrep")
                candidates = (path / line for line in completed.stdout.splitlines())
                discovered.update(
                    candidate
                    for candidate in candidates
                    if include_tests or not _is_test_source(candidate)
                )
                continue

        methods.add("pathlib")
        discovered.update(
            _pathlib_python_files(
                path,
                include_hidden=include_hidden,
                include_tests=include_tests,
            )
        )

    method = "none" if not methods else "+".join(sorted(methods))
    return sorted(discovered), method, issues


def _display_path(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path.resolve())


def audit_paths(
    paths: Sequence[Path],
    *,
    root: Path | None = None,
    use_rg: bool = True,
    include_hidden: bool = False,
    include_tests: bool = False,
) -> AuditResult:
    """Audit all Python source beneath ``paths``."""
    display_root = (root or repo_root()).resolve()
    files, method, discovery_issues = discover_python_files(
        paths,
        use_rg=use_rg,
        include_hidden=include_hidden,
        include_tests=include_tests,
    )
    result = AuditResult(
        root=str(display_root),
        discovery=method,
        files_discovered=len(files),
        tests_included=include_tests,
        issues=discovery_issues,
    )

    for path in files:
        display_path = _display_path(path, display_root)
        try:
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=display_path)
        except (OSError, UnicodeError, SyntaxError) as exc:
            if isinstance(exc, SyntaxError):
                detail = f"{exc.msg} at line {exc.lineno}, column {exc.offset}"
            else:
                detail = str(exc)
            result.issues.append(AuditIssue(display_path, detail))
            continue

        result.files_parsed += 1
        result.source_by_path[display_path] = source
        collector = _CallableCollector(display_path, source, _bindings(tree))
        collector.visit(tree)
        result.callables.extend(collector.callables)

    result.callables.sort(key=lambda item: (item.path, item.definition_line, item.qualname))
    result.issues.sort(key=lambda item: item.path)
    return result


def _source_html(result: AuditResult, callable_audit: CallableAudit, *, anchor_prefix: str) -> str:
    """Render one callable's exact source with branch-line highlighting."""
    source = result.source_by_path.get(callable_audit.path, "")
    source_lines = source.splitlines()
    start = max(callable_audit.source_start_line, 1)
    end = min(callable_audit.end_line, len(source_lines))
    branch_lines: dict[int, bool] = {}
    for branch in callable_audit.branches:
        # False (runtime/non-static) takes visual precedence if a compact line
        # happens to contain more than one branch node.
        branch_lines[branch.line] = branch_lines.get(branch.line, True) and branch.static

    rendered: list[str] = []
    for line_number in range(start, end + 1):
        static = branch_lines.get(line_number)
        if static is None:
            branch_class = ""
        elif static:
            branch_class = " branch-static"
        else:
            branch_class = " branch-non-static"
        source_line = html.escape(source_lines[line_number - 1]) or " "
        rendered.append(
            f'<span class="source-line{branch_class}" '
            f'id="{anchor_prefix}-L{line_number}">'
            f'<span class="line-number">{line_number}</span>'
            f'<span class="source-code">{source_line}</span></span>'
        )
    return "\n".join(rendered)


def _vscode_href(result: AuditResult, callable_audit: CallableAudit) -> str:
    """Build a VS Code URI while keeping the report label repo-relative."""
    source_path = Path(callable_audit.path)
    if not source_path.is_absolute():
        source_path = Path(result.root) / source_path
    encoded_path = quote(str(source_path.resolve()), safe="/:")
    return f"vscode://file{encoded_path}:{callable_audit.definition_line}:1"


def render_html_report(result: AuditResult) -> str:
    """Return a self-contained, searchable HTML planning report."""
    candidates = [item for item in result.callables if any(not b.static for b in item.branches)]
    func_count = sum(item.decorator == "ti.func" for item in candidates)
    kernel_count = sum(item.decorator == "ti.kernel" for item in candidates)
    scope_note = (
        "Test sources are included in this report."
        if result.tests_included
        else "Test sources are excluded; regenerate with --include-tests to include them."
    )

    cards: list[str] = []
    for index, callable_audit in enumerate(candidates, start=1):
        non_static = [branch for branch in callable_audit.branches if not branch.static]
        static_count = sum(branch.static for branch in callable_audit.branches)
        suggestion = callable_audit.suggestion
        assert suggestion is not None  # candidate callables always receive advice
        searchable = " ".join(
            [
                callable_audit.path,
                callable_audit.qualname,
                callable_audit.decorator,
                *(branch.condition for branch in non_static),
                suggestion.category,
                suggestion.action,
                suggestion.scaling,
            ]
        ).lower()
        branch_items = "".join(
            "<li>"
            f'<a href="#card-{index}-L{branch.line}">line {branch.line}</a>'
            f"<code>{html.escape(branch.condition)}</code>"
            "</li>"
            for branch in non_static
        )
        static_badge = (
            f'<span class="badge static">{static_count} static</span>' if static_count else ""
        )
        scale_class = "negligible" if suggestion.negligible_at_large_batch else "profile"
        scale_label = (
            "negligible at 5e5+" if suggestion.negligible_at_large_batch else "verify at 5e5+"
        )
        cards.append(
            f'<details class="callable-card" data-kind="{callable_audit.decorator}" '
            f'data-scale="{scale_class}" '
            f'data-search="{html.escape(searchable, quote=True)}" id="card-{index}">'
            "<summary>"
            '<span class="summary-main">'
            f'<span class="decorator">@{callable_audit.decorator}</span>'
            f'<span class="qualname">{html.escape(callable_audit.qualname)}</span>'
            f'<a class="path" href="{html.escape(_vscode_href(result, callable_audit), quote=True)}" '
            f'title="Open in VS Code">{html.escape(callable_audit.path)}:'
            f"{callable_audit.definition_line}</a>"
            "</span>"
            '<span class="badges">'
            f'<span class="badge runtime">{len(non_static)} to review</span>'
            f'{static_badge}<span class="badge {scale_class}">{scale_label}</span></span>'
            "</summary>"
            '<div class="card-body">'
            '<section class="suggestion">'
            '<div class="suggestion-heading">'
            "<h3>Focused suggestion</h3>"
            f'<span class="category">{html.escape(suggestion.category.replace("-", " "))}</span>'
            "</div>"
            f"<p>{html.escape(suggestion.action)}</p>"
            '<p class="scaling"><strong>5 &times; 10<sup>5</sup>+ assessment:</strong> '
            f"{html.escape(suggestion.scaling)}</p>"
            "</section>"
            "<h3>Non-static branch conditions</h3>"
            f'<ul class="branch-list">{branch_items}</ul>'
            '<div class="legend">'
            '<span><i class="swatch runtime"></i>non-static branch</span>'
            '<span><i class="swatch static"></i>ti.static branch</span>'
            "</div>"
            f'<pre class="source" id="card-{index}-source"><code>'
            f"{_source_html(result, callable_audit, anchor_prefix=f'card-{index}')}"
            "</code></pre>"
            "</div></details>"
        )

    issue_html = "".join(
        f"<li><code>{html.escape(issue.path)}</code>: {html.escape(issue.message)}</li>"
        for issue in result.issues
    )
    issues = (
        f'<section class="issues"><h2>Incomplete inputs</h2><ul>{issue_html}</ul></section>'
        if issue_html
        else ""
    )
    empty = (
        '<p class="empty">No non-static branches were found in decorated Taichi callables.</p>'
        if not cards
        else ""
    )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NumerixWeave Taichi branch audit</title>
<style>
:root {{ color-scheme: light dark; --bg:#f6f7fb; --panel:#fff; --text:#182230;
  --muted:#64748b; --border:#d9e0ea; --runtime:#b42318; --runtime-bg:#fff1ef;
  --static:#027a48; --static-bg:#ecfdf3; --code:#111827; --code-text:#e5e7eb; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#0b1220; --panel:#111827;
  --text:#e5e7eb; --muted:#9ca3af; --border:#334155; --runtime:#f97066;
  --runtime-bg:#3b1717; --static:#32d583; --static-bg:#113528; }} }}
* {{ box-sizing:border-box; }} body {{ margin:0; background:var(--bg); color:var(--text);
  font:15px/1.5 ui-sans-serif,system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; }}
main {{ width:min(1500px,96vw); margin:0 auto; padding:32px 0 64px; }}
h1 {{ margin:0 0 6px; font-size:30px; }} .subtitle {{ color:var(--muted); margin:0 0 22px; }}
.method-note {{ border-left:4px solid #7c3aed; background:var(--panel); padding:10px 12px; border-radius:6px; }}
.stats {{ display:grid; grid-template-columns:repeat(4,minmax(130px,1fr)); gap:12px; margin:18px 0; }}
.stat {{ background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:14px; }}
.stat strong {{ display:block; font-size:24px; }} .stat span {{ color:var(--muted); }}
.toolbar {{ position:sticky; top:0; z-index:5; display:flex; flex-wrap:wrap; gap:9px;
  padding:12px; margin:18px 0; background:color-mix(in srgb,var(--panel) 92%,transparent);
  border:1px solid var(--border); border-radius:10px; backdrop-filter:blur(8px); }}
input,select,button {{ color:var(--text); background:var(--panel); border:1px solid var(--border);
  border-radius:7px; padding:8px 10px; font:inherit; }} input {{ flex:1; min-width:260px; }}
button {{ cursor:pointer; }} #visible-count {{ align-self:center; color:var(--muted); margin-left:auto; }}
.callable-card {{ background:var(--panel); border:1px solid var(--border); border-radius:10px;
  margin:10px 0; overflow:hidden; }} .callable-card[hidden] {{ display:none; }}
summary {{ display:flex; justify-content:space-between; gap:12px; padding:13px 15px; cursor:pointer; }}
.summary-main {{ display:flex; flex-wrap:wrap; align-items:baseline; gap:9px; min-width:0; }}
.decorator {{ color:#7c3aed; font:600 13px ui-monospace,SFMono-Regular,Consolas,monospace; }}
.qualname {{ font-weight:700; }} .path {{ color:var(--muted); font:12px ui-monospace,SFMono-Regular,Consolas,monospace; }}
.badges {{ display:flex; gap:6px; white-space:nowrap; }} .badge {{ border-radius:999px; padding:2px 8px; font-size:12px; }}
.badge.runtime {{ color:var(--runtime); background:var(--runtime-bg); }}
.badge.static {{ color:var(--static); background:var(--static-bg); }}
.badge.negligible {{ color:var(--static); background:var(--static-bg); }}
.badge.profile {{ color:#9a6700; background:#fff8c5; }}
.card-body {{ border-top:1px solid var(--border); padding:14px; }} .card-body h3 {{ margin:0 0 6px; font-size:14px; }}
.suggestion {{ border:1px solid var(--border); border-radius:8px; padding:12px; margin-bottom:14px; }}
.suggestion-heading {{ display:flex; align-items:center; justify-content:space-between; gap:10px; }}
.suggestion p {{ margin:6px 0 0; }} .suggestion .scaling {{ color:var(--muted); }}
.category {{ color:var(--muted); font-size:12px; text-transform:uppercase; letter-spacing:.04em; }}
.branch-list {{ margin:4px 0 12px; padding-left:24px; }} .branch-list li {{ margin:4px 0; }}
.branch-list a {{ color:var(--runtime); margin-right:8px; }} .branch-list code {{ overflow-wrap:anywhere; }}
.legend {{ display:flex; gap:18px; color:var(--muted); font-size:12px; margin:8px 0; }}
.swatch {{ display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:5px; }}
.swatch.runtime {{ background:var(--runtime); }} .swatch.static {{ background:var(--static); }}
.source {{ margin:0; overflow:auto; background:var(--code); color:var(--code-text); border-radius:8px;
  padding:10px 0; font:12px/1.55 ui-monospace,SFMono-Regular,Consolas,"Liberation Mono",monospace; }}
.source-line {{ display:block; min-width:max-content; padding-right:16px; }}
.source-line.branch-non-static {{ background:rgba(180,35,24,.32); box-shadow:inset 4px 0 var(--runtime); }}
.source-line.branch-static {{ background:rgba(2,122,72,.27); box-shadow:inset 4px 0 var(--static); }}
.line-number {{ display:inline-block; width:62px; padding-right:12px; color:#8492a6; text-align:right; user-select:none; }}
.source-code {{ white-space:pre; }} .issues {{ color:var(--runtime); }} .empty {{ color:var(--muted); }}
@media (max-width:760px) {{ .stats {{ grid-template-columns:repeat(2,1fr); }} summary {{ display:block; }}
  .badges {{ margin-top:8px; }} #visible-count {{ width:100%; margin-left:0; }} }}
</style>
</head>
<body><main>
<h1>Taichi branch audit</h1>
<p class="subtitle">Collapsible source inventory for planning runtime branches versus compile-time <code>ti.static</code> branches.</p>
<p class="method-note"><strong>Planning aid:</strong> suggestions are conservative AST heuristics, not proof of equivalent physics or faster kernels. A green large-batch badge is reserved for compile-time removal or an O(1) kernel-scope decision; amber cards require representative profiling at 5e5 or more work items. {scope_note}</p>
<section class="stats">
  <div class="stat"><strong>{len(candidates)}</strong><span>callables to review</span></div>
  <div class="stat"><strong>{len(result.non_static_branches)}</strong><span>non-static branches</span></div>
  <div class="stat"><strong>{func_count}</strong><span>functions</span></div>
  <div class="stat"><strong>{kernel_count}</strong><span>kernels</span></div>
</section>
<div class="toolbar">
  <input id="search" type="search" placeholder="Filter by path, callable, or condition…" autofocus>
  <select id="kind"><option value="">All callables</option><option value="ti.func">@ti.func</option><option value="ti.kernel">@ti.kernel</option></select>
  <select id="scale"><option value="">All assessments</option><option value="negligible">Negligible at 5e5+</option><option value="profile">Verify at 5e5+</option></select>
  <button type="button" id="expand">Expand visible</button>
  <button type="button" id="collapse">Collapse all</button>
  <span id="visible-count"></span>
</div>
{issues}{empty}{"".join(cards)}
</main>
<script>
const cards = [...document.querySelectorAll('.callable-card')];
const search = document.getElementById('search');
const kind = document.getElementById('kind');
const scale = document.getElementById('scale');
const visibleCount = document.getElementById('visible-count');
function applyFilter() {{
  const query = search.value.trim().toLowerCase();
  let visible = 0;
  for (const card of cards) {{
    const show = (!query || card.dataset.search.includes(query)) &&
      (!kind.value || card.dataset.kind === kind.value) &&
      (!scale.value || card.dataset.scale === scale.value);
    card.hidden = !show;
    if (show) visible += 1;
  }}
  visibleCount.textContent = `${{visible}} / ${{cards.length}} callables`;
}}
search.addEventListener('input', applyFilter);
kind.addEventListener('change', applyFilter);
scale.addEventListener('change', applyFilter);
document.getElementById('expand').addEventListener('click', () =>
  cards.filter(card => !card.hidden).forEach(card => card.open = true));
document.getElementById('collapse').addEventListener('click', () =>
  cards.forEach(card => card.open = false));
applyFilter();
</script>
</body></html>
"""


def write_html_report(result: AuditResult, output_path: Path) -> Path:
    """Write a self-contained HTML report and return its resolved path."""
    resolved = output_path.expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(render_html_report(result), encoding="utf-8")
    return resolved


def _print_human(result: AuditResult, *, summary_only: bool, show_static: bool) -> None:
    if not summary_only:
        for callable_audit in result.callables:
            for branch in callable_audit.branches:
                if branch.static and not show_static:
                    continue
                status = "static" if branch.static else "non-static"
                print(
                    f"{callable_audit.path}:{branch.line}:{branch.column}: "
                    f"{status} if in {callable_audit.decorator} "
                    f"{callable_audit.qualname}: {branch.condition}"
                )

    funcs = sum(item.decorator == "ti.func" for item in result.callables)
    kernels = sum(item.decorator == "ti.kernel" for item in result.callables)
    print(
        "Taichi branch audit: "
        f"{result.files_parsed}/{result.files_discovered} files parsed via "
        f"{result.discovery}; {len(result.callables)} callables "
        f"({funcs} funcs, {kernels} kernels); "
        f"{result.static_branch_count} static branches; "
        f"{len(result.non_static_branches)} non-static branches; "
        f"{len(result.issues)} issues; "
        f"tests {'included' if result.tests_included else 'excluded'}."
    )
    for issue in result.issues:
        print(f"error: {issue.path}: {issue.message}", file=sys.stderr)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inventory if statements inside @ti.func and @ti.kernel callables.",
        epilog=(
            "Runtime branches are valid Taichi and remain informational unless "
            "--fail-on-findings is requested."
        ),
    )
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="Python files or directories to audit (default: repository root)",
    )
    parser.add_argument("--json", action="store_true", help="emit the complete JSON inventory")
    parser.add_argument(
        "--html",
        type=Path,
        metavar="PATH",
        help="write a self-contained collapsible HTML planning report",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="suppress per-branch human-readable findings",
    )
    parser.add_argument(
        "--show-static",
        action="store_true",
        help="include branches already wrapped by ti.static in human output",
    )
    parser.add_argument(
        "--fail-on-findings",
        action="store_true",
        help="return exit 1 when any non-static branch is found",
    )
    parser.add_argument(
        "--no-rg",
        action="store_true",
        help="force portable pathlib discovery instead of ripgrep",
    )
    parser.add_argument(
        "--hidden",
        action="store_true",
        help="include hidden directories such as agent skill templates",
    )
    parser.add_argument(
        "--include-tests",
        action="store_true",
        help="include test directories and test_*.py, *_test.py, and conftest.py sources",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    root = repo_root()
    paths = args.paths or [root]
    result = audit_paths(
        paths,
        root=root,
        use_rg=not args.no_rg,
        include_hidden=args.hidden,
        include_tests=args.include_tests,
    )

    html_path: Path | None = None
    if args.html is not None:
        try:
            html_path = write_html_report(result, args.html)
        except OSError as exc:
            print(f"error: could not write HTML report: {exc}", file=sys.stderr)
            return 2

    if args.json:
        print(json.dumps(result.as_dict(), indent=2, sort_keys=True))
        if html_path is not None:
            print(f"HTML report: {html_path}", file=sys.stderr)
    else:
        _print_human(
            result,
            summary_only=args.summary_only or html_path is not None,
            show_static=args.show_static,
        )
        if html_path is not None:
            print(f"HTML report: {html_path}")

    if result.issues:
        return 2
    if args.fail_on_findings and result.non_static_branches:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
