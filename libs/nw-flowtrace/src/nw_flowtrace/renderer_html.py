from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from .models import EdgeEvidence, FlowTrace, TraceNode


def esc(x: Any) -> str:
    return html.escape(str(x), quote=True)


def evidence_text(items: set[EdgeEvidence]) -> str:
    if not items:
        return ""
    return ", ".join(sorted(i.value for i in items))


class HtmlRenderer:
    """Render a FlowTrace into a standalone HTML report."""

    def __init__(self, *, title: str = "NumerixWeave flow trace") -> None:
        self.title = title

    def render(self, flow: FlowTrace, output: Path | None = None) -> str:
        text = self._html(flow)
        if output is not None:
            output.write_text(text, encoding="utf-8")
        return text

    def _node_label(self, node: TraceNode) -> str:
        label = esc(node.label)
        if node.symbol and node.symbol.file:
            loc = f"{node.symbol.file}:{node.symbol.line or '?'}"
            label += f"<br/><small>{esc(loc)}</small>"
        elif node.note:
            label += f"<br/><small>{esc(node.note)}</small>"
        return label

    def _mermaid(self, flow: FlowTrace) -> str:
        lines = ["flowchart TD"]
        for node in flow.nodes:
            label = self._node_label(node).replace('"', '\\"')
            if node.category == "decision":
                lines.append(f'  {node.key}{{"{label}"}}')
            else:
                lines.append(f'  {node.key}["{label}"]')
        for edge in flow.edges:
            arrow = "-.->" if edge.dashed else "-->"
            if edge.label:
                lines.append(f'  {edge.src} {arrow}|"{esc(edge.label)}"| {edge.dst}')
            else:
                lines.append(f"  {edge.src} {arrow} {edge.dst}")
        lines.extend(
            [
                "  classDef normal fill:#e8f1ff,stroke:#3767a6,stroke-width:1.5px,color:#10233f;",
                "  classDef decision fill:#fff2cc,stroke:#a87800,stroke-width:1.5px,color:#3f2c00;",
                "  classDef kernel fill:#f3e8ff,stroke:#7442a8,stroke-width:1.5px,color:#2d1746;",
                "  classDef output fill:#e6f6ea,stroke:#2c7a3f,stroke-width:1.5px,color:#153b20;",
            ]
        )
        for category in ("normal", "decision", "kernel", "output"):
            keys = ",".join(n.key for n in flow.nodes if n.category == category)
            if keys:
                lines.append(f"  class {keys} {category};")
        return "\n".join(lines)

    def _decisions_table(self, flow: FlowTrace) -> str:
        rows = []
        for d in flow.decisions:
            rows.append(
                "<tr>"
                f"<td>{esc(d.get('decision', ''))}</td>"
                f"<td><code>{esc(d.get('source', ''))}</code></td>"
                f"<td>{esc(d.get('value', ''))}</td>"
                f"<td>{esc(d.get('selected', ''))}</td>"
                "</tr>"
            )
        return f"""
<table>
<thead><tr><th>Decision</th><th>Source</th><th>Value</th><th>Selected branch</th></tr></thead>
<tbody>{"".join(rows)}</tbody>
</table>
"""

    def _nodes_table(self, flow: FlowTrace) -> str:
        rows = []
        for n in flow.nodes:
            loc = ""
            qname = ""
            kind = ""
            if n.symbol:
                loc = f"{n.symbol.file or ''}:{n.symbol.line or ''}"
                qname = n.symbol.qname
                kind = n.symbol.kind
            else:
                loc = "unresolved"
            rows.append(
                "<tr>"
                f"<td>{esc(n.label)}</td>"
                f"<td>{esc(n.category)}</td>"
                f"<td>{esc(loc)}</td>"
                f"<td><code>{esc(qname)}</code></td>"
                f"<td>{esc(kind)}</td>"
                f"<td>{esc(evidence_text(n.evidence))}</td>"
                "</tr>"
            )
        return f"""
<table>
<thead><tr><th>Node</th><th>Category</th><th>File:line</th><th>Symbol</th><th>Kind</th><th>Evidence</th></tr></thead>
<tbody>{"".join(rows)}</tbody>
</table>
"""

    def _edges_table(self, flow: FlowTrace) -> str:
        labels = flow.node_by_key()
        rows = []
        for e in flow.edges:
            src = labels.get(e.src).label if e.src in labels else e.src
            dst = labels.get(e.dst).label if e.dst in labels else e.dst
            rows.append(
                "<tr>"
                f"<td>{esc(src)}</td>"
                f"<td>{esc(dst)}</td>"
                f"<td>{esc(e.label or '')}</td>"
                f"<td>{'yes' if e.dashed else 'no'}</td>"
                f"<td>{esc(evidence_text(e.evidence))}</td>"
                "</tr>"
            )
        return f"""
<table>
<thead><tr><th>Source</th><th>Target</th><th>Label</th><th>Dashed</th><th>Evidence</th></tr></thead>
<tbody>{"".join(rows)}</tbody>
</table>
"""

    def _runtime_table(self, flow: FlowTrace) -> str:
        if flow.runtime is None:
            return "<p>No runtime inspection was run.</p>"
        rows = []
        for role, obj in flow.runtime.objects.items():
            rows.append(
                "<tr>"
                f"<td>{esc(role)}</td>"
                f"<td>{esc(obj.class_name)}</td>"
                f"<td>{esc(obj.module)}</td>"
                f"<td>{esc(obj.file)}:{esc(obj.line)}</td>"
                f"<td><code>{esc(obj.qname)}</code></td>"
                "</tr>"
            )
        notes = "".join(f"<li>{esc(n)}</li>" for n in flow.runtime.notes)
        return f"""
<p>Elapsed setup/inspect time: <code>{esc(flow.runtime.elapsed_seconds)}</code> seconds.</p>
<ul>{notes}</ul>
<table>
<thead><tr><th>Role</th><th>Class</th><th>Module</th><th>File:line</th><th>QName</th></tr></thead>
<tbody>{"".join(rows)}</tbody>
</table>
"""

    def _runtime_events_table(self, flow: FlowTrace) -> str:
        if flow.runtime is None:
            return "<p>No runtime events.</p>"
        rows = []
        for ev in flow.runtime.events[:500]:
            rows.append(
                "<tr>"
                f"<td>{esc(ev.module)}</td>"
                f"<td>{esc(ev.class_name or '')}</td>"
                f"<td>{esc(ev.function)}</td>"
                f"<td>{esc(ev.file)}:{esc(ev.line)}</td>"
                "</tr>"
            )
        omitted = max(0, len(flow.runtime.events) - 500)
        tail = f"<p class='muted'>Omitted {omitted} additional events.</p>" if omitted else ""
        return f"""
{tail}
<table>
<thead><tr><th>Module</th><th>Class</th><th>Function</th><th>File:line</th></tr></thead>
<tbody>{"".join(rows)}</tbody>
</table>
"""

    def _source_routing_table(self, flow: FlowTrace) -> str:
        routing = flow.metadata.get("source_routing") if isinstance(flow.metadata, dict) else None
        if not routing:
            return "<p>No source-derived routing extraction metadata was recorded.</p>"

        rows: list[str] = []
        strategy_map = routing.get("strategy_map") or {}
        for key, value in strategy_map.items():
            rows.append(
                "<tr>"
                "<td>_STRATEGY_MAP</td>"
                f"<td><code>{esc(key)}</code></td>"
                f"<td>{esc(value)}</td>"
                "</tr>"
            )

        import_map = routing.get("import_integrator_map") or {}
        for key, values in import_map.items():
            rows.append(
                "<tr>"
                "<td>_import_integrator</td>"
                f"<td><code>{esc(key)}</code></td>"
                f"<td>{esc(', '.join(values))}</td>"
                "</tr>"
            )

        select_returns = routing.get("select_integrator_returns") or []
        for item in select_returns:
            cond = " && ".join(item.get("conditions", []))
            loc = f"{item.get('file', '')}:{item.get('line', '')}"
            rows.append(
                "<tr>"
                "<td>_select_integrator_class</td>"
                f"<td><code>{esc(cond)}</code><br><small>{esc(loc)}</small></td>"
                f"<td>{esc(item.get('value', ''))}</td>"
                "</tr>"
            )

        literal_maps = routing.get("literal_maps") or {}
        for map_name, mapping in literal_maps.items():
            for key, value in mapping.items():
                rows.append(
                    "<tr>"
                    f"<td>{esc(map_name)}</td>"
                    f"<td><code>{esc(key)}</code></td>"
                    f"<td>{esc(value)}</td>"
                    "</tr>"
                )

        if not rows:
            rows.append("<tr><td colspan='3'>No source-derived routing facts found.</td></tr>")

        files = routing.get("files") or []
        notes = routing.get("notes") or []
        files_html = "".join(f"<li><code>{esc(f)}</code></li>" for f in files) or "<li>None</li>"
        notes_html = "".join(f"<li>{esc(n)}</li>" for n in notes[:20]) or "<li>None</li>"
        more_notes = max(0, len(notes) - 20)
        if more_notes:
            notes_html += f"<li class='muted'>Omitted {more_notes} additional notes.</li>"

        return f"""
<table>
<thead><tr><th>Source construct</th><th>Selector / condition</th><th>Extracted target</th></tr></thead>
<tbody>{"".join(rows)}</tbody>
</table>
<h3>Source files used</h3>
<ul>{files_html}</ul>
<h3>Extractor notes</h3>
<ul>{notes_html}</ul>
"""

    def _html(self, flow: FlowTrace) -> str:
        mermaid = self._mermaid(flow)
        metadata_json = esc(json.dumps(flow.metadata, indent=2))
        return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{esc(self.title)}</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<script src="https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.min.js"></script>
<script>
mermaid.initialize({{startOnLoad: true, securityLevel: "loose", flowchart: {{htmlLabels: true, curve: "basis"}}, theme: "default"}});
</script>
<style>
body {{ margin: 0; background: #f7f9fc; color: #152033; font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; line-height: 1.45; }}
header {{ padding: 28px 36px 18px; background: #101828; color: white; }}
header h1 {{ margin: 0 0 8px; font-size: 24px; }}
header p {{ margin: 0; color: #cbd5e1; }}
main {{ padding: 24px 36px 48px; max-width: 1500px; margin: auto; }}
section {{ background: white; border: 1px solid #d8dee9; border-radius: 16px; padding: 22px; margin-bottom: 22px; box-shadow: 0 8px 24px rgba(16, 24, 40, 0.05); }}
h2 {{ margin-top: 0; font-size: 20px; }}
code {{ background: #eef2f7; padding: 2px 5px; border-radius: 5px; }}
.mermaid-wrap {{ overflow-x: auto; border: 1px solid #d8dee9; border-radius: 12px; padding: 16px; background: white; }}
.legend {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 12px; }}
.legend-card {{ border-radius: 12px; padding: 12px; border: 1.5px solid; font-size: 14px; }}
.normal {{ background:#e8f1ff; border-color:#3767a6; }}
.decision {{ background:#fff2cc; border-color:#a87800; }}
.kernel {{ background:#f3e8ff; border-color:#7442a8; }}
.output {{ background:#e6f6ea; border-color:#2c7a3f; }}
.dash-note {{ margin-top: 12px; padding: 12px; border-left: 4px dashed #a87800; background: #fffaf0; border-radius: 8px; }}
table {{ width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 14px; }}
th, td {{ border-bottom: 1px solid #d8dee9; text-align: left; vertical-align: top; padding: 10px 12px; }}
th {{ background: #f2f4f7; }}
.muted {{ color: #667085; }}
pre.raw {{ white-space: pre-wrap; word-break: break-word; background: #0b1020; color: #d7e1ff; padding: 16px; border-radius: 12px; }}
</style>
</head>
<body>
<header>
<h1>{esc(self.title)}</h1>
<p>Evidence-aware static/runtime flow trace. Blue is setup/control flow, yellow is routing decisions, purple is kernel/constitutive hot path, green is output.</p>
</header>
<main>
<section>
<h2>Legend</h2>
<div class="legend">
<div class="legend-card normal"><b>Blue</b><br>Ordinary setup/control-flow nodes.</div>
<div class="legend-card decision"><b>Yellow</b><br>Config/runtime routing decisions.</div>
<div class="legend-card kernel"><b>Purple</b><br>Kernel/constitutive hot-path nodes.</div>
<div class="legend-card output"><b>Green</b><br>Output collection and dump stages.</div>
</div>
<div class="dash-note"><b>Dashed arrow:</b> coupling/dependency handoff, not a plain direct call. In the default flow it marks mechanics to phase-field history coupling.</div>
</section>
<section><h2>Decision points</h2>{self._decisions_table(flow)}</section>
<section><h2>Flowchart</h2><div class="mermaid-wrap"><pre class="mermaid">{mermaid}</pre></div></section>
<section><h2>Resolved flow nodes</h2>{self._nodes_table(flow)}</section>
<section><h2>Selected edges</h2>{self._edges_table(flow)}</section>
<section><h2>Runtime object graph</h2>{self._runtime_table(flow)}</section>
<section><h2>Source-derived routing facts</h2>{self._source_routing_table(flow)}</section>
<section><h2>Runtime Python call events</h2>{self._runtime_events_table(flow)}</section>
<section><h2>Metadata</h2><pre class="raw">{metadata_json}</pre></section>
</main>
</body>
</html>
"""
