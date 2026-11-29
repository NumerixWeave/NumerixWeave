from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .models import CallEdge, CallGraph, EdgeEvidence, SymbolInfo


class ExternalGraphLoader:
    """Load a precomputed JARVIS/PyCG/CodeQL-like call graph into CallGraph.

    The loader accepts a few common shapes:
      1. {"nodes": {qname: {...}}, "edges": [{"caller": ..., "callee": ...}]}
      2. {"caller": ["callee1", "callee2"]}
      3. [{"caller": ..., "callee": ...}, ...]

    Real JARVIS/CodeQL exporters vary. Normalize them into shape 1 if needed.
    """

    def __init__(self, path: Path, evidence: EdgeEvidence = EdgeEvidence.EXTERNAL_STATIC) -> None:
        self.path = path
        self.evidence = evidence

    def load(self) -> CallGraph:
        text = self.path.read_text(encoding="utf-8")
        stripped = text.lstrip()
        if stripped.startswith("digraph") or "->" in stripped[:4096]:
            return self._load_dot(text)

        raw = json.loads(text)
        graph = CallGraph()

        # Common normalized shape.
        if isinstance(raw, dict) and "nodes" in raw and "edges" in raw:
            self._load_nodes(raw.get("nodes") or {}, graph)
            self._load_edges(raw.get("edges") or [], graph)
            return graph

        # Some tools use callgraph/calls keys.
        if isinstance(raw, dict) and "callgraph" in raw:
            return ExternalGraphLoader._from_nested(raw["callgraph"], self.evidence)
        if isinstance(raw, dict) and "calls" in raw:
            self._load_edges(raw.get("calls") or [], graph)
            return graph

        if isinstance(raw, dict):
            # PyCG/JARVIS-ish caller -> list/dict callees.
            for caller, callees in raw.items():
                if caller in {"meta", "metadata", "version"}:
                    continue
                self._ensure_symbol(graph, str(caller))
                if isinstance(callees, dict):
                    callee_iter = (
                        callees.get("calls")
                        or callees.get("callees")
                        or callees.get("targets")
                        or []
                    )
                else:
                    callee_iter = callees or []
                for callee in callee_iter:
                    callee_name = callee.get("callee") if isinstance(callee, dict) else callee
                    if not callee_name:
                        continue
                    self._ensure_symbol(graph, str(callee_name))
                    graph.add_edge(
                        CallEdge(str(caller), str(callee_name), evidence={self.evidence})
                    )
        elif isinstance(raw, list):
            self._load_edges(raw, graph)
        else:
            raise ValueError(f"Unsupported graph JSON shape in {self.path}")
        return graph

    @staticmethod
    def _from_nested(raw: Any, evidence: EdgeEvidence) -> CallGraph:
        tmp = ExternalGraphLoader(Path("__dummy__"), evidence=evidence)
        graph = CallGraph()
        if isinstance(raw, dict):
            for caller, callees in raw.items():
                tmp._ensure_symbol(graph, str(caller))
                for callee in callees or []:
                    callee_name = callee.get("callee") if isinstance(callee, dict) else callee
                    if not callee_name:
                        continue
                    tmp._ensure_symbol(graph, str(callee_name))
                    graph.add_edge(CallEdge(str(caller), str(callee_name), evidence={evidence}))
        return graph

    def _load_dot(self, text: str) -> CallGraph:
        graph = CallGraph()
        edge_re = re.compile(r'"?([^";\n]+?)"?\s*->\s*"?([^";\n]+?)"?\s*(?:\[.*?\])?\s*;')
        for match in edge_re.finditer(text):
            caller = match.group(1).strip()
            callee = match.group(2).strip()
            if not caller or not callee:
                continue
            self._ensure_symbol(graph, caller)
            self._ensure_symbol(graph, callee)
            graph.add_edge(CallEdge(caller, callee, evidence={self.evidence}, kind="dot_edge"))
        return graph

    def _load_nodes(self, nodes: Any, graph: CallGraph) -> None:
        if isinstance(nodes, dict):
            for qname, info in nodes.items():
                if isinstance(info, dict):
                    graph.add_node(
                        SymbolInfo(
                            qname=str(qname),
                            short_name=str(info.get("short_name") or str(qname).split(".")[-1]),
                            kind=str(info.get("kind", "unknown")),
                            module=str(info.get("module") or ".".join(str(qname).split(".")[:-1])),
                            file=info.get("file"),
                            line=info.get("line"),
                            end_line=info.get("end_line"),
                            parent=info.get("parent"),
                        )
                    )
                else:
                    self._ensure_symbol(graph, str(qname))
        elif isinstance(nodes, list):
            for item in nodes:
                if isinstance(item, str):
                    self._ensure_symbol(graph, item)
                elif isinstance(item, dict):
                    q = item.get("qname") or item.get("name") or item.get("id")
                    if q:
                        self._ensure_symbol(graph, str(q))

    def _load_edges(self, edges: Any, graph: CallGraph) -> None:
        for edge in edges:
            if not isinstance(edge, dict):
                continue
            caller = edge.get("caller") or edge.get("source") or edge.get("src")
            callee = edge.get("callee") or edge.get("target") or edge.get("dst")
            if not caller or not callee:
                continue
            caller = str(caller)
            callee = str(callee)
            self._ensure_symbol(graph, caller)
            self._ensure_symbol(graph, callee)
            graph.add_edge(
                CallEdge(
                    caller=caller,
                    callee=callee,
                    kind=str(edge.get("kind", "call")),
                    evidence={self.evidence},
                    reason=edge.get("reason"),
                    confidence=str(edge.get("confidence", "medium")),
                )
            )

    @staticmethod
    def _ensure_symbol(graph: CallGraph, qname: str) -> None:
        if qname in graph.nodes:
            return
        graph.add_node(
            SymbolInfo(
                qname=qname,
                short_name=qname.split(".")[-1],
                kind="unknown",
                module=".".join(qname.split(".")[:-1]),
            )
        )
