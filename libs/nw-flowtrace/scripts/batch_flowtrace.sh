#!/usr/bin/env bash
# Batch-generate JARVIS-backed flow traces for many demo folders.
#
# For each folder listed in FOLDERS_FILE, this runs nw-flowtrace twice with the
# JARVIS static backend:
#   1. --mode hybrid  -> <name>_jarvis_hybrid.{html,json}   (static + runtime overlay)
#   2. --mode static  -> <name>_jarvis_static.{html,json}   (static + source-derived routing)
# The "static" run is the source-derived graph: it never imports the repo and
# relies on JARVIS + the source-routing extractor (always on unless you pass
# --no-source-extractors via EXTRA_ARGS).
#
# Usage:
#   ./scripts/batch_flowtrace.sh FOLDERS_FILE REPO_ROOT [OUTPUT_DIR]
#
#   FOLDERS_FILE  Text file, one demo folder per line. Blank lines and lines
#                 starting with '#' are ignored. Each folder must contain a
#                 config.yaml; run.py is used as --entry when present.
#   REPO_ROOT     NumerixWeave repository root (passed as --repo).
#   OUTPUT_DIR    Where to write reports + per-demo JARVIS workdirs.
#                 Defaults to ./flowtrace_out.
#
# Extra nw-flowtrace flags can be appended via the EXTRA_ARGS env var, e.g.:
#   EXTRA_ARGS="--assume-spall-only" ./scripts/batch_flowtrace.sh demos.txt /path/to/NW
#
# JARVIS must already be installed (scripts/install_jarvis.sh); the tracer
# auto-discovers its command template, so --jarvis-command is not needed here.

set -uo pipefail   # NOT -e: a single demo failure must not abort the batch.

# ── Args ─────────────────────────────────────────────────────────────────────
if [ "$#" -lt 2 ]; then
    echo "Usage: $0 FOLDERS_FILE REPO_ROOT [OUTPUT_DIR]" >&2
    echo "       EXTRA_ARGS=\"--assume-spall-only\" $0 demos.txt /path/to/NumerixWeave out/" >&2
    exit 2
fi

FOLDERS_FILE="$1"
REPO_ROOT="$2"
OUTPUT_DIR="${3:-./flowtrace_out}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

[ -f "$FOLDERS_FILE" ] || { echo "[batch] ERROR: folders file not found: $FOLDERS_FILE" >&2; exit 1; }
[ -d "$REPO_ROOT" ]    || { echo "[batch] ERROR: repo root not found: $REPO_ROOT" >&2; exit 1; }
REPO_ROOT="$(cd "$REPO_ROOT" && pwd)"
mkdir -p "$OUTPUT_DIR"
OUTPUT_DIR="$(cd "$OUTPUT_DIR" && pwd)"

# ── How to invoke nw-flowtrace ───────────────────────────────────────────────
# Prefer `uv run` from the project (repo is uv-managed); fall back to plain
# python -m if uv isn't available or the user already activated the venv.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMPL_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
if command -v uv >/dev/null 2>&1 && [ -f "$IMPL_DIR/pyproject.toml" ]; then
    RUNNER=(uv run --project "$IMPL_DIR" python -m nw_flowtrace)
else
    RUNNER=(python -m nw_flowtrace)
fi

# ── Drive one mode for one demo ──────────────────────────────────────────────
run_one() {
    local name="$1" mode="$2" config="$3" entry="$4" tag="$5"
    local html="$OUTPUT_DIR/${name}_jarvis_${tag}.html"
    local json="$OUTPUT_DIR/${name}_jarvis_${tag}.json"
    local workdir="$OUTPUT_DIR/$name/jarvis_${tag}"

    local cmd=("${RUNNER[@]}"
        --repo "$REPO_ROOT"
        --config "$config"
        --mode "$mode"
        --static-backend jarvis
        --jarvis-workdir "$workdir"
        --output-html "$html"
        --output-json "$json")
    [ -n "$entry" ] && cmd+=(--entry "$entry")
    # shellcheck disable=SC2206  # intentional word-splitting of EXTRA_ARGS
    [ -n "$EXTRA_ARGS" ] && cmd+=($EXTRA_ARGS)

    echo "[batch] $name ($mode) -> $(basename "$html")"
    if "${cmd[@]}"; then
        return 0
    else
        echo "[batch]   FAILED: $name ($mode) — see above / $workdir logs" >&2
        return 1
    fi
}

# ── Main loop ────────────────────────────────────────────────────────────────
total=0 ok=0 failed=0
declare -a FAILURES=()

while IFS= read -r raw || [ -n "$raw" ]; do
    # Trim whitespace; skip blanks and comments.
    folder="${raw#"${raw%%[![:space:]]*}"}"   # ltrim
    folder="${folder%"${folder##*[![:space:]]}"}"  # rtrim
    [ -z "$folder" ] && continue
    case "$folder" in \#*) continue ;; esac

    # Resolve the folder. Lines are read verbatim (no shell var expansion), so a
    # leading env-var like $NW is literal text — resolve relative paths against
    # REPO_ROOT, which is exactly what that argument is for.
    if [ ! -d "$folder" ] && [ -d "$REPO_ROOT/$folder" ]; then
        folder="$REPO_ROOT/$folder"
    fi
    if [ ! -d "$folder" ]; then
        echo "[batch] SKIP (not a directory): $folder" >&2
        continue
    fi
    folder="$(cd "$folder" && pwd)"
    name="$(basename "$folder")"
    config="$folder/config.yaml"
    if [ ! -f "$config" ]; then
        echo "[batch] SKIP (no config.yaml): $folder" >&2
        continue
    fi
    entry=""
    [ -f "$folder/run.py" ] && entry="$folder/run.py"

    for pair in "hybrid hybrid" "static source"; do
        set -- $pair
        mode="$1"; tag="$2"
        total=$((total + 1))
        if run_one "$name" "$mode" "$config" "$entry" "$tag"; then
            ok=$((ok + 1))
        else
            failed=$((failed + 1))
            FAILURES+=("$name ($mode)")
        fi
    done
done < "$FOLDERS_FILE"

# ── Summary ──────────────────────────────────────────────────────────────────
echo ""
echo "[batch] Done: $ok/$total runs succeeded, $failed failed."
echo "[batch] Reports in: $OUTPUT_DIR"
if [ "$failed" -gt 0 ]; then
    printf '[batch]   failed: %s\n' "${FAILURES[@]}" >&2
    exit 1
fi
