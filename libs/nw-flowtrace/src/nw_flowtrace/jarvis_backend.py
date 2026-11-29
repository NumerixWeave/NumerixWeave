from __future__ import annotations

import ast
import os
import shlex
import subprocess
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from .ast_backend import AstStaticAnalyzer
from .external_graph import ExternalGraphLoader
from .models import CallGraph, EdgeEvidence, SymbolInfo


@dataclass(slots=True)
class JarvisOptions:
    """Options for a JARVIS-oriented call-graph construction run.

    JARVIS installations differ in command-line shape.  This adapter therefore
    does not pretend there is one blessed command.  Instead it accepts a command
    template with placeholders and normalizes the produced graph through
    ExternalGraphLoader.

    Supported placeholders in command_template:
      {repo}          absolute repository root
      {config}        absolute config YAML path
      {entry}         absolute entrypoint file, if provided
      {entry_symbol}  symbol to seed JARVIS with
      {package_root}  directory that is the PARENT of the top-level package to
                      analyze (e.g. <repo>/apps/tifem/src). JARVIS/PyCG names
                      internal modules relative to this path, so it must be the
                      import root — not the repo root — or module names get
                      mangled and call edges fail to link.
      {output}        raw JARVIS output path expected by this adapter
      {workdir}       working directory for temporary/intermediate outputs

    Example command template:
      "jarvis --project {package_root} --entry {entry_symbol} --output {output}"
    """

    repo: Path
    config: Path
    entry: Path | None = None
    entry_symbol: str | None = None
    package_root: Path | None = None
    command_template: str | None = None
    raw_output: Path | None = None
    workdir: Path | None = None
    timeout: int = 600
    run_command: bool = True
    shell: bool = True
    enrich_with_ast: bool = True


class JarvisGraphBuilder:
    """Build a normalized CallGraph from a JARVIS run or a JARVIS output file.

    This is intentionally a thin adapter.  It gives the pipeline a first-class
    `--static-backend jarvis` path while keeping JARVIS itself optional.  The
    reason for that tiny indignity is practical: research-tool CLIs mutate more
    than constitutive tangents under a bad rotation test.
    """

    def __init__(self, options: JarvisOptions) -> None:
        self.options = options
        self.repo = options.repo.resolve()
        self.config = options.config.resolve()
        self.entry = options.entry.resolve() if options.entry else None
        self.workdir = (
            options.workdir or Path(tempfile.mkdtemp(prefix="nw_flowtrace_jarvis_"))
        ).resolve()
        self.workdir.mkdir(parents=True, exist_ok=True)

    def build(self) -> CallGraph:
        raw_output = self._resolve_raw_output()

        if self.options.run_command:
            if not self.options.command_template:
                raise ValueError(
                    "--static-backend jarvis requires --jarvis-command unless "
                    "--jarvis-no-run is used with --jarvis-output. Provide a command "
                    "template that writes a JSON/DOT graph to {output}."
                )
            self._run_jarvis(raw_output)

        if not raw_output.is_file():
            raise FileNotFoundError(
                f"JARVIS graph output was not found: {raw_output}. "
                "Either run with --jarvis-command or pass an existing file via "
                "--jarvis-output --jarvis-no-run."
            )

        graph = ExternalGraphLoader(raw_output, evidence=EdgeEvidence.JARVIS_STATIC).load()
        if self.options.enrich_with_ast:
            self._enrich_with_ast(graph)
        return graph

    def _resolve_raw_output(self) -> Path:
        if self.options.raw_output is not None:
            return self.options.raw_output.resolve()
        return self.workdir / "jarvis_callgraph.json"

    def _src_roots(self) -> list[Path]:
        """Discover `src` package roots in the (monorepo) repository.

        NumerixWeave is a monorepo whose importable packages live under
        ``apps/<name>/src`` and ``libs/<name>/src`` (plus an optional top-level
        ``src``). These must be on PYTHONPATH so JARVIS can resolve cross-package
        imports; otherwise it can't follow ``import tifem`` and leaves the
        package's call edges empty. Discovered dynamically rather than hardcoded
        so new packages are picked up automatically.
        """
        roots: list[Path] = []
        for parent in ("apps", "libs"):
            base = self.repo / parent
            if base.is_dir():
                roots.extend(sorted(p for p in base.glob("*/src") if p.is_dir()))
        top = self.repo / "src"
        if top.is_dir():
            roots.append(top)
        return roots

    def _resolve_package_root(self) -> Path:
        """The directory PyCG should treat as the import root (``--package``).

        Priority: an explicit ``--jarvis-package-root`` wins. Otherwise, detect
        it from the entry file's imports — the src root whose package the entry
        imports is the one to analyze deeply. Falls back to the repo root, which
        matches JARVIS's original (shallow) behaviour.
        """
        if self.options.package_root is not None:
            return self.options.package_root.resolve()

        src_roots = self._src_roots()
        if self.entry and self.entry.is_file() and src_roots:
            # Map top-level package name -> its src root (dir name under src/).
            pkg_to_root = {p.name: root for root in src_roots for p in root.iterdir() if p.is_dir()}
            for top_name in self._entry_top_imports():
                if top_name in pkg_to_root:
                    return pkg_to_root[top_name].resolve()
        return self.repo

    def _entry_top_imports(self) -> list[str]:
        """Top-level package names imported (directly) by the entry file."""
        try:
            tree = ast.parse(self.entry.read_text(encoding="utf-8"))  # type: ignore[union-attr]
        except Exception:
            return []
        names: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names.extend(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                names.append(node.module.split(".")[0])
        # Preserve first-seen order, de-duplicated.
        return list(dict.fromkeys(names))

    def _format_command(self, output: Path) -> str:
        entry_symbol = self.options.entry_symbol or self._default_entry_symbol()
        replacements: Mapping[str, str] = {
            "repo": str(self.repo),
            "config": str(self.config),
            "entry": str(self.entry or ""),
            "entry_symbol": entry_symbol,
            "package_root": str(self._resolve_package_root()),
            "output": str(output),
            "workdir": str(self.workdir),
        }
        assert self.options.command_template is not None
        return self.options.command_template.format_map(replacements)

    def _run_jarvis(self, output: Path) -> None:
        output.parent.mkdir(parents=True, exist_ok=True)
        cmd = self._format_command(output)
        env = os.environ.copy()
        # Put every discovered src root on PYTHONPATH so JARVIS can resolve the
        # repo's cross-package imports (with its empty-source loader, so no real
        # code — e.g. Taichi kernels — executes). The command template must NOT
        # clobber PYTHONPATH (no `env PYTHONPATH=...` prefix) or this is lost.
        existing = env.get("PYTHONPATH", "")
        roots = os.pathsep.join(str(p) for p in self._src_roots())
        env["PYTHONPATH"] = os.pathsep.join(x for x in (roots, existing) if x)

        completed = subprocess.run(
            cmd if self.options.shell else shlex.split(cmd),
            shell=self.options.shell,
            cwd=str(self.repo),
            env=env,
            text=True,
            capture_output=True,
            timeout=self.options.timeout,
        )
        (self.workdir / "jarvis_stdout.log").write_text(completed.stdout or "", encoding="utf-8")
        (self.workdir / "jarvis_stderr.log").write_text(completed.stderr or "", encoding="utf-8")
        if completed.returncode != 0:
            raise RuntimeError(
                "JARVIS command failed with exit code "
                f"{completed.returncode}. Logs: {self.workdir / 'jarvis_stdout.log'} "
                f"and {self.workdir / 'jarvis_stderr.log'}"
            )

    def _default_entry_symbol(self) -> str:
        if self.entry is None:
            return "main"
        try:
            rel = self.entry.relative_to(self.repo)
        except ValueError:
            return "main"

        parts = list(rel.parts)
        if "src" in parts:
            i = parts.index("src")
            mod_parts = parts[i + 1 :]
        else:
            mod_parts = parts
        if not mod_parts:
            return "main"
        if mod_parts[-1].endswith(".py"):
            mod_parts[-1] = mod_parts[-1][:-3]
        if mod_parts[-1] == "__init__":
            mod_parts = mod_parts[:-1]
        return ".".join([*mod_parts, "main"])

    def _enrich_with_ast(self, graph: CallGraph) -> None:
        """Fill missing file/line/kind metadata from the built-in AST index.

        JARVIS/PyCG graph outputs often carry only symbols and edges.  The HTML
        renderer needs file:line references, so AST remains useful as a metadata
        resolver even when JARVIS is the static call-graph source.
        """
        try:
            ast_graph = AstStaticAnalyzer(self.repo).build()
        except Exception:
            return

        for qname, node in list(graph.nodes.items()):
            exact = ast_graph.nodes.get(qname)
            match = exact or ast_graph.find_by_suffix(qname)
            if match is None:
                continue
            graph.nodes[qname] = SymbolInfo(
                qname=node.qname,
                short_name=node.short_name or match.short_name,
                kind=node.kind if node.kind != "unknown" else match.kind,
                module=node.module or match.module,
                file=node.file or match.file,
                line=node.line or match.line,
                end_line=node.end_line or match.end_line,
                parent=node.parent or match.parent,
                decorators=node.decorators or match.decorators,
                doc=node.doc or match.doc,
                local_var_types=node.local_var_types or match.local_var_types,
            )
