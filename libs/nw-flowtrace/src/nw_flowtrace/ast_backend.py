from __future__ import annotations

import ast
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .models import CallEdge, CallGraph, EdgeEvidence, SymbolInfo

IGNORED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    "node_modules",
    "dist",
    "build",
}


def iter_py_files(repo: Path) -> Iterable[Path]:
    for path in repo.rglob("*.py"):
        if any(part in IGNORED_DIRS for part in path.parts):
            continue
        yield path


def module_name_from_path(path: Path, repo: Path) -> str:
    rel = path.resolve().relative_to(repo.resolve())
    parts = list(rel.parts)
    if "src" in parts:
        idx = parts.index("src")
        parts = parts[idx + 1 :]
    if not parts:
        return path.stem
    if parts[-1] == "__init__.py":
        parts = parts[:-1]
    elif parts[-1].endswith(".py"):
        parts[-1] = parts[-1][:-3]
    return ".".join(p for p in parts if p)


def call_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = call_name(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    if isinstance(node, ast.Call):
        return call_name(node.func)
    return None


class ModuleVisitor(ast.NodeVisitor):
    def __init__(self, file: Path, module: str, repo: Path) -> None:
        self.file = file
        self.repo = repo
        self.module = module
        self.graph = CallGraph()
        self.imports: dict[str, str] = {}
        self.class_stack: list[str] = []
        self.func_stack: list[SymbolInfo] = []
        self.calls_by_function: dict[str, list[str]] = {}

    def _rel_file(self) -> str:
        try:
            return str(self.file.resolve().relative_to(self.repo.resolve()))
        except Exception:
            return str(self.file)

    def _parent(self) -> str | None:
        if self.func_stack:
            return self.func_stack[-1].qname
        if self.class_stack:
            return ".".join([self.module, *self.class_stack])
        return None

    def _qname(self, name: str, kind: str) -> str:
        if kind == "class":
            return ".".join([self.module, *self.class_stack, name])
        if kind == "method":
            return ".".join([self.module, *self.class_stack, name])
        return f"{self.module}.{name}"

    def _add_symbol(self, sym: SymbolInfo) -> None:
        self.graph.add_node(sym)

    def visit_Import(self, node: ast.Import) -> Any:
        for alias in node.names:
            asname = alias.asname or alias.name.split(".")[0]
            self.imports[asname] = alias.name
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> Any:
        if node.module is None:
            return
        for alias in node.names:
            asname = alias.asname or alias.name
            self.imports[asname] = f"{node.module}.{alias.name}"
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> Any:
        qname = self._qname(node.name, "class")
        sym = SymbolInfo(
            qname=qname,
            short_name=node.name,
            kind="class",
            module=self.module,
            file=self._rel_file(),
            line=node.lineno,
            end_line=getattr(node, "end_lineno", None),
            parent=self._parent(),
            decorators=[call_name(d) or ast.dump(d) for d in node.decorator_list],
            doc=ast.get_docstring(node),
        )
        self._add_symbol(sym)
        self.class_stack.append(node.name)
        self.generic_visit(node)
        self.class_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> Any:
        kind = "method" if self.class_stack else "function"
        qname = self._qname(node.name, kind)
        sym = SymbolInfo(
            qname=qname,
            short_name=node.name,
            kind=kind,
            module=self.module,
            file=self._rel_file(),
            line=node.lineno,
            end_line=getattr(node, "end_lineno", None),
            parent=self._parent(),
            decorators=[call_name(d) or ast.dump(d) for d in node.decorator_list],
            doc=ast.get_docstring(node),
        )
        self._add_symbol(sym)
        self.func_stack.append(sym)
        self.generic_visit(node)
        self.func_stack.pop()

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> Any:
        self.visit_FunctionDef(node)  # close enough for trace metadata

    def visit_Assign(self, node: ast.Assign) -> Any:
        if self.func_stack and isinstance(node.value, ast.Call):
            val = call_name(node.value.func)
            if val:
                val = self._resolve_name(val) or val
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        self.func_stack[-1].local_var_types[target.id] = val
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> Any:
        if self.func_stack and isinstance(node.value, ast.Call):
            val = call_name(node.value.func)
            if val and isinstance(node.target, ast.Name):
                self.func_stack[-1].local_var_types[node.target.id] = self._resolve_name(val) or val
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> Any:
        if self.func_stack:
            raw = call_name(node.func)
            if raw:
                callee = self._resolve_call(raw, self.func_stack[-1])
                caller = self.func_stack[-1].qname
                self.graph.add_edge(
                    CallEdge(
                        caller=caller,
                        callee=callee,
                        kind="call",
                        evidence={EdgeEvidence.AST_STATIC},
                        confidence="low" if callee == raw else "medium",
                    )
                )
        self.generic_visit(node)

    def _resolve_name(self, raw: str) -> str | None:
        parts = raw.split(".")
        if not parts:
            return None
        first = parts[0]
        if first in self.imports:
            base = self.imports[first]
            rest = ".".join(parts[1:])
            return base if not rest else f"{base}.{rest}"
        return None

    def _resolve_call(self, raw: str, caller: SymbolInfo) -> str:
        parts = raw.split(".")
        if len(parts) == 1:
            resolved = self._resolve_name(raw)
            if resolved:
                return resolved
            return f"{self.module}.{raw}"

        # manager.run(), where manager = SomeClass(...)
        if len(parts) == 2 and parts[0] in caller.local_var_types:
            cls = caller.local_var_types[parts[0]].split(".")[-1]
            return f"*.{cls}.{parts[1]}"

        resolved = self._resolve_name(raw)
        return resolved or raw


class AstStaticAnalyzer:
    """Simple static backend producing a normalized call graph from Python AST."""

    def __init__(self, repo: Path) -> None:
        self.repo = repo.resolve()

    def build(self) -> CallGraph:
        graph = CallGraph()
        for py in iter_py_files(self.repo):
            try:
                text = py.read_text(encoding="utf-8")
                tree = ast.parse(text, filename=str(py))
            except Exception:
                continue
            module = module_name_from_path(py, self.repo)
            visitor = ModuleVisitor(py, module, self.repo)
            visitor.visit(tree)
            graph = graph.merge(visitor.graph)
        return self._post_resolve_edges(graph)

    def _post_resolve_edges(self, graph: CallGraph) -> CallGraph:
        """Resolve wildcard method calls and suffix calls when possible."""
        out = CallGraph(nodes=dict(graph.nodes), edges=[])
        for edge in graph.edges:
            callee = edge.callee
            resolved = None
            if callee.startswith("*."):
                parts = callee.split(".")
                if len(parts) >= 3:
                    resolved = graph.find_class_method(parts[-2], parts[-1])
            elif callee not in graph.nodes:
                resolved = graph.find_by_suffix(callee)
            if resolved:
                edge = CallEdge(
                    caller=edge.caller,
                    callee=resolved.qname,
                    kind=edge.kind,
                    evidence=set(edge.evidence),
                    reason=edge.reason,
                    confidence="medium",
                )
            out.add_edge(edge)
        return out
