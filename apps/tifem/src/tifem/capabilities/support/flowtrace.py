"""Static-mode nw_flowtrace preview (Mermaid ``flowchart LR`` + routing decisions) for a config.

Entry points: :func:`preview`, :func:`prewarm`, :func:`is_available`. Only
``TraceMode.STATIC`` is used, so the pipeline never imports taichi. Each call
rebuilds the AST graph (~16 s), hence it is opt-in. ``nw-flowtrace`` is an unpublished
workspace member that no extra installs; :func:`preview` returns ``None`` without it.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict

import yaml

import tifem

try:
    from nw_flowtrace import FlowTracePipeline, RunOptions, TraceMode

    _AVAILABLE = True
except ImportError:  # pragma: no cover - exercised via monkeypatch in tests
    FlowTracePipeline = None  # type: ignore[assignment,misc]
    RunOptions = None  # type: ignore[assignment,misc]
    TraceMode = None  # type: ignore[assignment,misc]
    _AVAILABLE = False

if TYPE_CHECKING:  # pragma: no cover - typing only
    from nw_flowtrace.models import FlowTrace


# parents[4] of tifem/__init__.py is the repo root.
_REPO_ROOT = Path(tifem.__file__).resolve().parents[4]

# The AST graph is config-independent, so any real demo config warms it.
_PREWARM_EXAMPLE = _REPO_ROOT / "examples" / "fem" / "demos" / "01_taylor_impact" / "config.yaml"


class FlowtracePreview(TypedDict, total=False):
    """Return shape of :func:`preview`; a missing ``evidence`` means no per-node labels."""

    mermaid_src: str
    decisions: list[dict[str, Any]]
    evidence: list[dict[str, Any]]


def is_available() -> bool:
    """Return ``True`` when ``nw-flowtrace`` is importable."""
    return _AVAILABLE


def _run_static(config_path: Path) -> FlowTrace:
    """Run a single STATIC-mode pipeline against *config_path* (the only STATIC reference)."""
    options = RunOptions(
        repo=_REPO_ROOT,
        config=config_path,
        mode=TraceMode.STATIC,
        static_backend="ast",
        output_html=None,
        output_json=None,
    )
    return FlowTracePipeline(options).run()


def prewarm() -> None:
    """Warm OS and import caches with one static run; no-op if unavailable, errors swallowed."""
    if not _AVAILABLE or not _PREWARM_EXAMPLE.exists():
        return
    try:
        _run_static(_PREWARM_EXAMPLE)
    except Exception:
        return


def _mermaid_flowchart_lr(flow: FlowTrace) -> str:
    """Render a FlowTrace as a Mermaid ``flowchart LR`` (decisions as ``{...}``, others ``[...]``)."""

    def esc(text: str) -> str:
        return text.replace('"', '\\"')

    lines = ["flowchart LR"]
    for node in flow.nodes:
        label = esc(str(node.label))
        if getattr(node, "category", "normal") == "decision":
            lines.append(f'  {node.key}{{"{label}"}}')
        else:
            lines.append(f'  {node.key}["{label}"]')
    for edge in flow.edges:
        arrow = "-.->" if getattr(edge, "dashed", False) else "-->"
        if edge.label:
            lines.append(f'  {edge.src} {arrow}|"{esc(str(edge.label))}"| {edge.dst}')
        else:
            lines.append(f"  {edge.src} {arrow} {edge.dst}")
    return "\n".join(lines)


def _evidence(flow: FlowTrace) -> list[dict[str, Any]]:
    """Project per-node evidence labels into a JSON-serialisable list."""
    evidence: list[dict[str, Any]] = []
    for node in flow.nodes:
        labels = sorted(getattr(ev, "value", str(ev)) for ev in getattr(node, "evidence", ()))
        if labels:
            evidence.append({"node": node.key, "labels": labels})
    return evidence


def preview(config_dict: dict[str, Any]) -> FlowtracePreview | None:
    """Build a static-mode flow preview for an already-validated config.

    Returns ``None`` when ``nw-flowtrace`` is unavailable, else ``mermaid_src``,
    ``decisions`` and ``evidence``.
    """
    if not _AVAILABLE:
        return None

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", delete=False, encoding="utf-8"
    ) as handle:
        yaml.safe_dump(config_dict, handle, sort_keys=False)
        tmp_path = Path(handle.name)

    try:
        flow = _run_static(tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)

    return FlowtracePreview(
        mermaid_src=_mermaid_flowchart_lr(flow),
        decisions=list(flow.decisions),
        evidence=_evidence(flow),
    )
