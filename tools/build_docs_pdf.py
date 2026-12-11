#!/usr/bin/env python3
"""Compile the unified NumerixWeave Markdown documentation into one PDF.

The package order matches the root MkDocs navigation and includes every
library, application, and the developer-tools section.

Requires ``pandoc`` and ``xelatex``.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS = REPO_ROOT / "docs"

SECTIONS = [
    ("Library — tiConstit", DOCS / "libs" / "ticonstit"),
    ("Library — tiSolvers", DOCS / "libs" / "tisolvers"),
    ("Library — tiPRPO", DOCS / "libs" / "tiprpo"),
    ("Library — tiDist", DOCS / "libs" / "tidist"),
    ("Library — nw-flowtrace", DOCS / "libs" / "nw-flowtrace"),
    ("Application — tiFEM", DOCS / "apps" / "tifem"),
    ("Application — tiFFT", DOCS / "apps" / "tifft"),
    ("Application — tiPF", DOCS / "apps" / "tipf"),
    ("Developer Tools", DOCS / "tools"),
]

ROOT_PAGES = [
    ("Home", DOCS / "index.md"),
    ("Testing Strategy", DOCS / "testing_strategy.md"),
]

NAV_MD = re.compile(r":\s*['\"]?([\w./-]+\.md)['\"]?\s*$")
NW_ACCENT_RGB = "232,85,42"

PDF_THEME_TEX = r"""
\usepackage{xcolor}
\definecolor{nwaccent}{RGB}{__RGB__}
\usepackage{titlesec}
\titleformat{\chapter}[display]
  {\normalfont\huge\bfseries\color{nwaccent}}
  {\chaptertitlename\ \thechapter}{14pt}{\Huge}
\titleformat{\section}
  {\normalfont\Large\bfseries\color{nwaccent}}{\thesection}{1em}{}
\titleformat{\subsection}
  {\normalfont\large\bfseries\color{nwaccent!85!black}}
  {\thesubsection}{1em}{}
"""


def nav_md_files(mkdocs_yml: Path) -> list[Path]:
    """Return existing Markdown files from a package nav in source order."""
    if not mkdocs_yml.is_file():
        return []
    base = mkdocs_yml.parent
    out: list[Path] = []
    in_nav = False
    for line in mkdocs_yml.read_text(encoding="utf-8").splitlines():
        if re.match(r"^nav:\s*$", line):
            in_nav = True
            continue
        if in_nav and re.match(r"^\S", line):
            break
        if not in_nav:
            continue
        match = NAV_MD.search(line)
        if not match:
            continue
        path = (base / match.group(1)).resolve()
        if path.is_file() and path not in out:
            out.append(path)
    return out


def normalize_math_alphanumerics(text: str) -> str:
    """Fold Unicode mathematical alphanumerics to renderable base glyphs."""
    return "".join(
        unicodedata.normalize("NFKC", char) if 0x1D400 <= ord(char) <= 0x1D7FF else char
        for char in text
    )


def build_combined_markdown() -> tuple[str, int, int]:
    parts: list[str] = []
    seen: set[str] = set()
    file_count = 0

    for title, path in ROOT_PAGES:
        if not path.is_file():
            continue
        parts.extend(
            [
                f"\n\n# {title}\n\n",
                f"<!-- source: {path.relative_to(REPO_ROOT)} -->\n\n",
                path.read_text(encoding="utf-8"),
                "\n\n\\newpage\n\n",
            ]
        )
        file_count += 1

    for title, directory in SECTIONS:
        pages = nav_md_files(directory / "mkdocs.yml")
        if not pages:
            print(
                f"warning: no nav Markdown resolved for {title} ({directory})",
                file=sys.stderr,
            )
            continue
        if title not in seen:
            parts.append(f"\n\n# {title}\n\n")
            seen.add(title)
        for page in pages:
            parts.extend(
                [
                    f"\n\n<!-- source: {page.relative_to(REPO_ROOT)} -->\n\n",
                    page.read_text(encoding="utf-8"),
                    "\n\n\\newpage\n\n",
                ]
            )
            file_count += 1

    return normalize_math_alphanumerics("".join(parts)), file_count, len(seen)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build one PDF from the complete NumerixWeave MkDocs nav."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "site" / "NumerixWeave-Documentation.pdf",
        help="output file (default: site/NumerixWeave-Documentation.pdf, which git ignores; "
        "the PDF is attached to a release, not committed)",
    )
    parser.add_argument("--mainfont", default=None, help="Main font (e.g. 'DejaVu Sans')")
    parser.add_argument("--mathfont", default=None, help="Math font (e.g. 'STIX Two Math')")
    parser.add_argument("--monofont", default=None, help="Mono font (e.g. 'DejaVu Sans Mono')")
    args = parser.parse_args(argv)

    for executable in ("pandoc", "xelatex"):
        if shutil.which(executable) is None:
            print(f"error: required executable not found: {executable}", file=sys.stderr)
            return 3

    combined, file_count, section_count = build_combined_markdown()
    if file_count == 0:
        print("error: no documentation pages resolved", file=sys.stderr)
        return 2

    args.out = args.out.resolve()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    resource_dirs = [DOCS, *(directory for _, directory in SECTIONS)]
    resource_path = os.pathsep.join(str(path) for path in resource_dirs)

    with tempfile.TemporaryDirectory(prefix="numerixweave-docs-") as temp_dir:
        temp = Path(temp_dir)
        combined_path = temp / "combined.md"
        theme_path = temp / "theme.tex"
        combined_path.write_text(combined, encoding="utf-8")
        theme_path.write_text(
            PDF_THEME_TEX.replace("__RGB__", NW_ACCENT_RGB),
            encoding="utf-8",
        )

        cmd = [
            "pandoc",
            str(combined_path),
            "-o",
            str(args.out),
            "--pdf-engine=xelatex",
            "--toc",
            "--toc-depth=2",
            "-V",
            "geometry:margin=1in",
            "-V",
            "documentclass=report",
        ]

        if args.mainfont:
            cmd.extend(["-V", f"mainfont={args.mainfont}"])
        if args.mathfont:
            cmd.extend(["-V", f"mathfont={args.mathfont}"])
        if args.monofont:
            cmd.extend(["-V", f"monofont={args.monofont}"])

        cmd.extend(
            [
                "-V",
                "colorlinks=true",
                "-V",
                "linkcolor=nwaccent",
                "-V",
                "urlcolor=nwaccent",
                "-V",
                "toccolor=nwaccent",
                "-H",
                str(theme_path),
                "--metadata",
                "title=NumerixWeave — Documentation",
                "--metadata",
                "author=Shmuel Osovski",
                f"--resource-path={resource_path}",
                "--from",
                "markdown+raw_tex-yaml_metadata_block",
            ]
        )

        print(f"Building {file_count} pages across {section_count} included sections.")
        result = subprocess.run(cmd, cwd=REPO_ROOT, check=False)

    if result.returncode != 0:
        print(f"error: pandoc failed with exit code {result.returncode}", file=sys.stderr)
        return 1

    print(f"Wrote {args.out} ({args.out.stat().st_size // 1024} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
