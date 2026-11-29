from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


class TraceMode(str, Enum):
    """Trace construction modes supported by the pipeline."""

    STATIC = "static"
    INSPECT = "inspect"
    HYBRID = "hybrid"


class EdgeEvidence(str, Enum):
    """Where a node/edge came from."""

    AST_STATIC = "ast_static"
    EXTERNAL_STATIC = "external_static"
    JARVIS_STATIC = "jarvis_static"
    RUNTIME_SEEN = "runtime_seen"
    RUNTIME_OBJECT = "runtime_object"
    CONFIG_SELECTED = "config_selected"
    CONFIG_RESOLVED = "config_resolved"
    KERNEL_HINT = "kernel_hint"
    MANUAL_HINT = "manual_hint"
    UNRESOLVED = "unresolved"
    SOURCE_DERIVED = "source_derived"


@dataclass(slots=True)
class SymbolInfo:
    """A Python definition discovered by a static backend."""

    qname: str
    short_name: str
    kind: str
    module: str
    file: str | None = None
    line: int | None = None
    end_line: int | None = None
    parent: str | None = None
    decorators: list[str] = field(default_factory=list)
    doc: str | None = None
    local_var_types: dict[str, str] = field(default_factory=dict)

    def label(self) -> str:
        return self.qname or self.short_name


@dataclass(slots=True)
class CallEdge:
    """A directed call edge in a call graph."""

    caller: str
    callee: str
    kind: str = "call"
    evidence: set[EdgeEvidence] = field(default_factory=set)
    reason: str | None = None
    confidence: str = "medium"

    def with_evidence(self, *items: EdgeEvidence) -> CallEdge:
        self.evidence.update(items)
        return self


@dataclass
class CallGraph:
    """Normalized static/dynamic call graph."""

    nodes: dict[str, SymbolInfo] = field(default_factory=dict)
    edges: list[CallEdge] = field(default_factory=list)
    # Path fragment of the primary app whose symbols should win when the same
    # name is defined in several workspace members (e.g. SimConfig /
    # UnifiedSimManager exist in apps/tipf, apps/tifft AND apps/tifem). For a
    # TiFEM flow trace this is "/apps/tifem/".
    prefer_path: str | None = None

    def add_node(self, node: SymbolInfo) -> None:
        self.nodes[node.qname] = node

    def add_edge(self, edge: CallEdge) -> None:
        self.edges.append(edge)

    def adjacency(self) -> dict[str, list[CallEdge]]:
        adj: dict[str, list[CallEdge]] = {}
        for edge in self.edges:
            adj.setdefault(edge.caller, []).append(edge)
        return adj

    def merge(self, other: CallGraph) -> CallGraph:
        merged = CallGraph(nodes=dict(self.nodes), edges=list(self.edges))
        for key, value in other.nodes.items():
            merged.nodes.setdefault(key, value)
        merged.edges.extend(other.edges)
        return merged

    def find_by_suffix(self, suffix: str) -> SymbolInfo | None:
        suffix = suffix if suffix.startswith(".") else f".{suffix}"
        matches = [node for qname, node in self.nodes.items() if qname.endswith(suffix)]
        if not matches:
            return None

        def score(node: SymbolInfo) -> tuple[int, int]:
            # Normalize to an absolute-style path with a leading slash so the
            # "/segment/" patterns match whether node.file is relative
            # ("apps/tipf/...") or absolute ("/path/to/checkout/apps/tipf/...").
            file = "/" + (node.file or "").replace("\\", "/").lstrip("/")
            penalty = 0
            for bad in (
                "/tests/",
                "/dev/",
                "/docs/",
                "/scratch/",
                "/archived/",
                "/.claude/",
                "/worktrees/",
                "/.venv/",
            ):
                if bad in file:
                    penalty += 10
            if "/apps/" in file or "/libs/" in file:
                penalty -= 3
            # Prefer the primary app when the same symbol is duplicated across
            # workspace members (tipf/tifft scaffolding shadows tifem).
            if self.prefer_path and self.prefer_path in file:
                penalty -= 8
            return penalty, len(node.qname)

        return sorted(matches, key=score)[0]

    def find_class_method(self, class_name: str, method: str) -> SymbolInfo | None:
        return self.find_by_suffix(f".{class_name}.{method}")


@dataclass(slots=True)
class RuntimeEvent:
    module: str
    function: str
    file: str | None
    line: int | None
    class_name: str | None = None
    event: str = "call"

    @property
    def label(self) -> str:
        return f"{self.class_name}.{self.function}" if self.class_name else self.function


@dataclass
class RuntimeObjectInfo:
    role: str
    class_name: str | None
    module: str | None = None
    file: str | None = None
    line: int | None = None
    qualname: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def qname(self) -> str | None:
        if self.module and self.qualname:
            return f"{self.module}.{self.qualname}"
        if self.module and self.class_name:
            return f"{self.module}.{self.class_name}"
        return self.class_name


@dataclass
class RuntimeTrace:
    events: list[RuntimeEvent] = field(default_factory=list)
    objects: dict[str, RuntimeObjectInfo] = field(default_factory=dict)
    elapsed_seconds: float | None = None
    notes: list[str] = field(default_factory=list)


@dataclass(slots=True)
class SourceRoutingInfo:
    """Routing facts extracted from repository source code.

    Keys use compact strings so the object serializes cleanly to JSON.
    Strategy-map keys are ``"analysis_type|damage_model"`` with ``None`` for
    no damage model, for example ``"explicit_dynamic|phase_field"``.
    """

    strategy_map: dict[str, str] = field(default_factory=dict)
    import_integrator_map: dict[str, list[str]] = field(default_factory=dict)
    select_integrator_returns: list[dict[str, Any]] = field(default_factory=list)
    literal_maps: dict[str, dict[str, str]] = field(default_factory=dict)
    files: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @staticmethod
    def strategy_key(analysis_type: str, damage_model: str | None) -> str:
        return f"{analysis_type}|{damage_model if damage_model is not None else 'None'}"

    def strategy_for(self, analysis_type: str, damage_model: str | None) -> str | None:
        return self.strategy_map.get(self.strategy_key(analysis_type, damage_model))

    def integrator_targets_for_key(self, key: str) -> list[str]:
        return list(self.import_integrator_map.get(key, []))

    @property
    def has_data(self) -> bool:
        return bool(
            self.strategy_map
            or self.import_integrator_map
            or self.select_integrator_returns
            or self.literal_maps
        )


@dataclass(slots=True)
class TraceNode:
    key: str
    label: str
    category: str = "normal"  # normal, decision, kernel, output
    symbol: SymbolInfo | None = None
    evidence: set[EdgeEvidence] = field(default_factory=set)
    note: str | None = None


@dataclass(slots=True)
class TraceEdge:
    src: str
    dst: str
    label: str | None = None
    dashed: bool = False
    evidence: set[EdgeEvidence] = field(default_factory=set)
    reason: str | None = None


@dataclass
class FlowTrace:
    nodes: list[TraceNode] = field(default_factory=list)
    edges: list[TraceEdge] = field(default_factory=list)
    decisions: list[dict[str, Any]] = field(default_factory=list)
    runtime: RuntimeTrace | None = None
    static_graph: CallGraph | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def node_by_key(self) -> dict[str, TraceNode]:
        return {n.key: n for n in self.nodes}


@dataclass(slots=True)
class RunOptions:
    repo: Path
    config: Path
    entry: Path | None = None
    mode: TraceMode = TraceMode.HYBRID
    output_html: Path | None = None
    output_json: Path | None = None
    static_backend: str = "ast"  # ast, external-json, or jarvis
    external_graph: Path | None = None
    jarvis_command: str | None = None
    jarvis_output: Path | None = None
    jarvis_entry_symbol: str | None = None
    jarvis_package_root: Path | None = None
    jarvis_workdir: Path | None = None
    jarvis_timeout: int = 600
    jarvis_run: bool = True
    jarvis_enrich_ast: bool = True
    assume_spall_only: bool = False
    run_initialize: bool = True
    backend: str = "cpu"
    html: bool = True
    json: bool = True
    expand_depth: int = 1
    trace_prefixes: tuple[str, ...] = ("tifem", "ticonstit", "tiprpo", "tisolvers")
    extra_sys_paths: tuple[Path, ...] = ()
    source_extractors: bool = True


@dataclass(slots=True)
class ConfigFacts:
    raw: dict[str, Any]
    name: str
    analysis_type: str
    formulation: str
    damage_enabled: bool
    damage_model: str | None
    pf_type: str
    solver_approach: str
    output_format: str
    output_directory: str
    ti_type: str
    material_type: str | None
    has_plasticity: bool

    @staticmethod
    def from_raw(raw: Mapping[str, Any], assume_spall_only: bool = False) -> ConfigFacts:
        d = dict(raw)

        def g(path: str, default: Any = None) -> Any:
            cur: Any = d
            for part in path.split("."):
                if not isinstance(cur, Mapping) or part not in cur:
                    return default
                cur = cur[part]
            return cur

        mats = g("materials", []) or []
        mat0 = mats[0] if isinstance(mats, list) and mats and isinstance(mats[0], Mapping) else {}
        damage_enabled = bool(g("physics.damage.enabled", False))
        damage_model = g("physics.damage.model") if damage_enabled else None
        pf = "spall" if assume_spall_only else str(g("physics.damage.pf_type", "none"))

        return ConfigFacts(
            raw=d,
            name=str(g("name", "simulation")),
            analysis_type=str(g("physics.mechanics.analysis_type", "unknown")),
            formulation=str(g("physics.mechanics.formulation", "small_strain")),
            damage_enabled=damage_enabled,
            damage_model=damage_model,
            pf_type=pf,
            solver_approach=str(g("physics.damage.solver_approach", "history")),
            output_format=str(g("output.format", "npz")),
            output_directory=str(g("output.directory", "results")),
            ti_type=str(g("optimization.ti_type", "f32")),
            material_type=str(mat0.get("type")) if mat0 else None,
            has_plasticity=bool(mat0.get("Plastic") is not None),
        )
