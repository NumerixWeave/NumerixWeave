from __future__ import annotations

import ast
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .ast_backend import IGNORED_DIRS
from .models import SourceRoutingInfo


def _iter_py_files(repo: Path) -> Iterable[Path]:
    for path in repo.rglob("*.py"):
        if any(part in IGNORED_DIRS for part in path.parts):
            continue
        yield path


def _rel(path: Path, repo: Path) -> str:
    try:
        return str(path.resolve().relative_to(repo.resolve()))
    except Exception:
        return str(path)


def _target_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _target_name(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return None


def _assigned_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Assign):
        for target in node.targets:
            name = _target_name(target)
            if name:
                return name.split(".")[-1]
    if isinstance(node, ast.AnnAssign):
        name = _target_name(node.target)
        if name:
            return name.split(".")[-1]
    return None


def _literal_or_none(node: ast.AST | None) -> Any:
    if node is None:
        return None
    try:
        return ast.literal_eval(node)
    except Exception:
        return None


def _stringify_key(key: Any) -> str:
    if isinstance(key, tuple):
        return "|".join("None" if v is None else str(v) for v in key)
    return "None" if key is None else str(key)


def _stringify_value(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Constant):
        return str(node.value)
    try:
        return ast.unparse(node)
    except Exception:
        return None


def _parse_literal_name_dict(node: ast.Dict) -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in zip(node.keys, node.values):
        key = _literal_or_none(k)
        val = _stringify_value(v)
        if key is not None and val:
            out[_stringify_key(key)] = val
    return out


def _test_key_equals(test: ast.AST) -> str | None:
    """Return the literal in tests like ``key == 'vpf'`` or ``'vpf' == key``."""
    if (
        not isinstance(test, ast.Compare)
        or len(test.ops) != 1
        or not isinstance(test.ops[0], ast.Eq)
    ):
        return None
    if len(test.comparators) != 1:
        return None
    left, right = test.left, test.comparators[0]

    if isinstance(left, ast.Name) and left.id == "key":
        value = _literal_or_none(right)
        return str(value) if value is not None else None
    if isinstance(right, ast.Name) and right.id == "key":
        value = _literal_or_none(left)
        return str(value) if value is not None else None
    return None


def _condition_text(node: ast.AST | None) -> str:
    if node is None:
        return "default"
    try:
        return ast.unparse(node)
    except Exception:
        return ast.dump(node)


class _FunctionReturnExtractor(ast.NodeVisitor):
    """Collect return statements with their surrounding if-condition stack."""

    def __init__(self) -> None:
        self.conditions: list[ast.AST] = []
        self.returns: list[dict[str, Any]] = []

    def visit_If(self, node: ast.If) -> Any:
        self.conditions.append(node.test)
        for stmt in node.body:
            self.visit(stmt)
        self.conditions.pop()

        # Else branch is recorded with a synthetic negated condition string.
        if node.orelse:
            self.conditions.append(ast.UnaryOp(op=ast.Not(), operand=node.test))
            for stmt in node.orelse:
                self.visit(stmt)
            self.conditions.pop()

    def visit_Return(self, node: ast.Return) -> Any:
        value = _stringify_value(node.value) if node.value is not None else None
        self.returns.append(
            {
                "value": value,
                "conditions": [_condition_text(c) for c in self.conditions] or ["default"],
                "line": getattr(node, "lineno", None),
            }
        )


class _ImportIntegratorExtractor(ast.NodeVisitor):
    """Extract likely key -> returned integrator class targets from _import_integrator."""

    def __init__(self) -> None:
        self.key_stack: list[str] = []
        self.map: dict[str, list[str]] = {}

    def visit_If(self, node: ast.If) -> Any:
        key = _test_key_equals(node.test)
        if key is not None:
            self.key_stack.append(key)
            for stmt in node.body:
                self.visit(stmt)
            self.key_stack.pop()
            for stmt in node.orelse:
                self.visit(stmt)
            return
        self.generic_visit(node)

    def visit_Return(self, node: ast.Return) -> Any:
        if not self.key_stack:
            return
        value = _stringify_value(node.value) if node.value is not None else None
        if not value:
            return
        key = self.key_stack[-1]
        self.map.setdefault(key, [])
        if value not in self.map[key]:
            self.map[key].append(value)


class SourceRoutingExtractor:
    """Extract small routing tables from NumerixWeave/TiFEM source.

    This is intentionally conservative. It extracts literal class maps and
    simple key-dispatch functions, then the specializer uses those facts before
    falling back to runtime/config hardcoded defaults.
    """

    def __init__(self, repo: Path) -> None:
        self.repo = repo.resolve()

    def extract(self) -> SourceRoutingInfo:
        info = SourceRoutingInfo()
        for py in _iter_py_files(self.repo):
            try:
                tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
            except Exception as exc:
                info.notes.append(f"Skipped {_rel(py, self.repo)}: {exc}")
                continue
            self._extract_from_tree(tree, py, info)
        return info

    def _extract_from_tree(self, tree: ast.AST, path: Path, info: SourceRoutingInfo) -> None:
        rel = _rel(path, self.repo)
        used = False

        for node in ast.walk(tree):
            # Literal factory maps: _STRATEGY_MAP, MODEL_TABLE, etc.
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                name = _assigned_name(node)
                value = getattr(node, "value", None)
                if name and isinstance(value, ast.Dict):
                    mapping = _parse_literal_name_dict(value)
                    if mapping:
                        if name == "_STRATEGY_MAP":
                            info.strategy_map.update(mapping)
                            used = True
                        elif (
                            name.endswith("MAP")
                            or name.endswith("TABLE")
                            or name in {"MODEL_TABLE"}
                        ):
                            info.literal_maps[f"{rel}:{name}"] = mapping
                            used = True

            if isinstance(node, ast.FunctionDef):
                if node.name == "_select_integrator_class":
                    ex = _FunctionReturnExtractor()
                    ex.visit(node)
                    for item in ex.returns:
                        item = dict(item)
                        item["file"] = rel
                        info.select_integrator_returns.append(item)
                    used = True
                elif node.name == "_import_integrator":
                    ex2 = _ImportIntegratorExtractor()
                    ex2.visit(node)
                    for key, values in ex2.map.items():
                        dst = info.import_integrator_map.setdefault(key, [])
                        for v in values:
                            if v not in dst:
                                dst.append(v)
                    used = True

        if used and rel not in info.files:
            info.files.append(rel)
