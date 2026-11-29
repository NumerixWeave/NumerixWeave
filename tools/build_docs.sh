#!/usr/bin/env bash
# Build all NumerixWeave documentation.
#
# Outputs:
#   site/                          — unified MkDocs site (all packages)
#   site/tifem-theory/             — tiFEM Quarto HTML embedded into MkDocs site
#   docs/apps/tifem/_build/        — tiFEM Quarto HTML raw output (requires quarto CLI)
#   docs/apps/tifem/_build-pdf/    — tiFEM Quarto PDF  (requires quarto + pdflatex)
#
# Navigation links:
#   MkDocs tiFEM → "Theory & Modules" nav item → /tifem-theory/
#   Quarto navbar → "← NumerixWeave Docs"       → /
#
# Usage:
#   bash tools/build_docs.sh           # build everything available
#   bash tools/build_docs.sh --serve   # build then serve unified site at :8000

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

SERVE=false
for arg in "$@"; do
  [[ "$arg" == "--serve" ]] && SERVE=true
done

QUARTO_OK=false
PDF_OK=false

# ── 1. tiFEM Quarto HTML ──────────────────────────────────────────────────────
if command -v quarto >/dev/null 2>&1; then
  echo "=== [1/3] Building tiFEM Quarto HTML ==="
  (cd docs/apps/tifem && bash render_all.sh)
  QUARTO_OK=true
else
  echo "⚠  [1/3] quarto not found — skipping tiFEM Quarto HTML"
  echo "         Install: https://quarto.org/docs/get-started/ or 'brew install quarto'"
fi

# ── 2. tiFEM Quarto PDF ───────────────────────────────────────────────────────
if $QUARTO_OK && command -v pdflatex >/dev/null 2>&1; then
  echo "=== [2/3] Building tiFEM Quarto PDF ==="
  (cd docs/apps/tifem && quarto render --profile pdf) \
    && PDF_OK=true \
    || echo "⚠  PDF render failed (see above) — continuing"
else
  if ! $QUARTO_OK; then
    echo "⚠  [2/3] Skipping PDF (quarto not found)"
  else
    echo "⚠  [2/3] Skipping PDF (pdflatex not found)"
  fi
fi

# ── 3. Unified MkDocs site ────────────────────────────────────────────────────
echo "=== [3/3] Building unified MkDocs site ==="
uv run --group docs mkdocs build -f mkdocs.yml --site-dir site/

# ── 4. Embed Quarto output into MkDocs site ───────────────────────────────────
# Copies the Quarto HTML tree into site/tifem-theory/ so both sites are served
# from the same root. MkDocs "Theory & Modules" nav links to /tifem-theory/ and
# the Quarto navbar "← NumerixWeave Docs" links back to /.
if $QUARTO_OK; then
  echo "=== [4/4] Embedding Quarto output into site/tifem-theory/ ==="
  rm -rf site/tifem-theory
  cp -r docs/apps/tifem/_build site/tifem-theory
else
  echo "⚠  [4/4] Skipping embed (Quarto build was skipped)"
fi

# ── Summary ───────────────────────────────────────────────────────────────────
echo ""
echo "╔══════════════════════════════════════════════════════╗"
echo "║  Build Summary                                       ║"
echo "╠══════════════════════════════════════════════════════╣"
printf "║  %-51s║\n" "MkDocs unified site  →  site/"
if $QUARTO_OK; then
  printf "║  %-51s║\n" "tiFEM theory embedded →  site/tifem-theory/"
  printf "║  %-51s║\n" "tiFEM Quarto raw     →  docs/apps/tifem/_build/"
else
  printf "║  %-51s║\n" "tiFEM theory         →  SKIPPED (quarto not found)"
fi
if $PDF_OK; then
  printf "║  %-51s║\n" "tiFEM Quarto PDF     →  docs/apps/tifem/_build-pdf/"
else
  printf "║  %-51s║\n" "tiFEM Quarto PDF     →  SKIPPED"
fi
echo "╚══════════════════════════════════════════════════════╝"

# ── Serve (optional) ─────────────────────────────────────────────────────────
# Uses python http.server (not mkdocs serve) so the full site/ tree is served —
# including site/tifem-theory/ from the Quarto build.
if $SERVE; then
  echo ""
  echo "Serving unified site at http://127.0.0.1:8000 …  (Ctrl-C to stop)"
  python3 -m http.server 8000 --directory site/
fi
