from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .ast_backend import AstStaticAnalyzer
from .config import load_config_facts
from .external_graph import ExternalGraphLoader
from .jarvis_backend import JarvisGraphBuilder, JarvisOptions
from .models import CallGraph, RunOptions, TraceMode
from .renderer_html import HtmlRenderer
from .runtime_inspector import RuntimeInspector
from .source_extractors import SourceRoutingExtractor
from .specializer import NumerixWeaveSpecializer


class FlowTracePipeline:
    """Top-level orchestrator.

    Modes:
      - static: build/load static graph, specialize from config only.
      - inspect: run runtime inspection, use object graph plus minimal static data.
      - hybrid: static graph + runtime inspection + config specialization.
    """

    def __init__(self, options: RunOptions) -> None:
        self.options = options
        self.repo = options.repo.resolve()
        self.config = options.config.resolve()

    def run(self):
        facts = load_config_facts(self.config, assume_spall_only=self.options.assume_spall_only)

        graph = CallGraph()
        runtime = None
        runtime_error: str | None = None
        source_routes = (
            SourceRoutingExtractor(self.repo).extract() if self.options.source_extractors else None
        )

        if self.options.mode in (TraceMode.STATIC, TraceMode.HYBRID):
            graph = self._build_static_graph()

        if self.options.mode in (TraceMode.INSPECT, TraceMode.HYBRID):
            # Runtime inspection imports and instantiates the target repo, which
            # can fail for reasons outside our control — e.g. the repo's own
            # Taichi kernels being incompatible with the installed Taichi. In
            # hybrid mode the static/JARVIS graph is already built, so a runtime
            # failure should degrade to static-only with a warning rather than
            # taking the whole run down.
            try:
                runtime = RuntimeInspector(
                    repo=self.repo,
                    config_path=self.config,
                    backend=self.options.backend,
                    run_initialize=self.options.run_initialize,
                    trace_prefixes=self.options.trace_prefixes,
                    extra_sys_paths=self.options.extra_sys_paths,
                ).run()
            except Exception as exc:
                runtime = None
                runtime_error = f"{type(exc).__name__}: {exc}"
                print(
                    f"[nw-flowtrace] WARNING: runtime inspection failed; continuing "
                    f"with static results only.\n[nw-flowtrace]   {runtime_error}"
                )
            # Inspect mode still benefits from AST metadata if no graph was built.
            if self.options.mode == TraceMode.INSPECT and not graph.nodes:
                try:
                    graph = AstStaticAnalyzer(self.repo).build()
                except Exception:
                    graph = CallGraph()

        # The real entrypoint is the demo's run.py next to the config, so the
        # entry node does not mis-resolve to an arbitrary ``.main`` in the tree.
        run_py = self.config.parent / "run.py"
        entry_file = str(run_py) if run_py.exists() else None

        flow = NumerixWeaveSpecializer(
            facts, graph=graph, runtime=runtime, source_routes=source_routes, entry_file=entry_file
        ).build()
        flow.metadata.update(
            {
                "repo": str(self.repo),
                "config": str(self.config),
                "mode": self.options.mode.value,
                "static_backend": self.options.static_backend,
                "assume_spall_only": self.options.assume_spall_only,
                "run_initialize": self.options.run_initialize,
                "source_extractors": self.options.source_extractors,
                "jarvis_output": str(self.options.jarvis_output)
                if self.options.jarvis_output
                else None,
                "jarvis_entry_symbol": self.options.jarvis_entry_symbol,
                "runtime_inspection_error": runtime_error,
            }
        )

        if self.options.output_json and self.options.json:
            self._write_json(flow, self.options.output_json)

        if self.options.output_html and self.options.html:
            HtmlRenderer(title=f"NumerixWeave flow trace - {facts.name}").render(
                flow, self.options.output_html
            )

        return flow

    def _build_static_graph(self) -> CallGraph:
        if self.options.static_backend == "external-json":
            if not self.options.external_graph:
                raise ValueError("--static-backend external-json requires --external-graph")
            return ExternalGraphLoader(self.options.external_graph).load()
        if self.options.static_backend == "jarvis":
            return JarvisGraphBuilder(
                JarvisOptions(
                    repo=self.repo,
                    config=self.config,
                    entry=self.options.entry,
                    entry_symbol=self.options.jarvis_entry_symbol,
                    package_root=self.options.jarvis_package_root,
                    command_template=self.options.jarvis_command,
                    raw_output=self.options.jarvis_output,
                    workdir=self.options.jarvis_workdir,
                    timeout=self.options.jarvis_timeout,
                    run_command=self.options.jarvis_run,
                    enrich_with_ast=self.options.jarvis_enrich_ast,
                )
            ).build()
        if self.options.static_backend == "ast":
            return AstStaticAnalyzer(self.repo).build()
        raise ValueError(f"Unknown static backend: {self.options.static_backend}")

    @staticmethod
    def _write_json(flow, path: Path) -> None:
        def default(obj: Any) -> Any:
            if isinstance(obj, set):
                return sorted(getattr(x, "value", str(x)) for x in obj)
            if hasattr(obj, "__dataclass_fields__"):
                return asdict(obj)
            return str(obj)

        path.write_text(json.dumps(flow, default=default, indent=2), encoding="utf-8")
