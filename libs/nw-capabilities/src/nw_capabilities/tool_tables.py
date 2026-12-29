"""The tables of the documentation page about the case tools, written from the list of tools.

``python -m nw_capabilities.tool_tables`` brings the page of a source checkout up to date. Only
the text between the markers is replaced; everything else on the page is written by hand.
"""

from __future__ import annotations

from pathlib import Path

from .tool_list import TOOLS, TOPICS

#: Where the page stands in a source checkout.
PAGE = "docs/capabilities/assistant.md"


def tool_table() -> str:
    rows = ["| Assistant | Command | What it does | First rule |", "|---|---|---|---|"]
    rows += [f"| `{tool.name}` | `{tool.usage}` | {tool.summary} | {tool.rule} |" for tool in TOOLS]
    return "\n".join(rows)


def topic_table() -> str:
    rows = ["| Topic | What a page holds |", "|---|---|"]
    rows += [f"| `{topic}` | {text} |" for topic, text in TOPICS.items()]
    return "\n".join(rows)


TABLES = {"tools": tool_table, "topics": topic_table}


def render_page(text: str) -> str:
    """``text`` with every table replaced by the current one."""
    for name, table in TABLES.items():
        begin, end = f"<!-- generated: {name} -->", f"<!-- end of generated: {name} -->"
        before, found, rest = text.partition(begin)
        _, closed, after = rest.partition(end)
        if not found or not closed:
            raise ValueError(f"the page needs the lines {begin!r} and {end!r}")
        text = f"{before}{begin}\n{table()}\n{end}{after}"
    return text


def write_page(path: Path) -> None:
    path.write_text(render_page(path.read_text(encoding="utf-8")), encoding="utf-8")


if __name__ == "__main__":  # pragma: no cover - entry point for a source checkout
    write_page(Path(__file__).resolve().parents[4] / PAGE)


__all__ = ["PAGE", "TABLES", "render_page", "tool_table", "topic_table", "write_page"]
