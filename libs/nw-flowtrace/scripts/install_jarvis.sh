#!/usr/bin/env bash
# Install JARVIS (pythonJaRvis) into a self-contained Python 3.8 venv.
#
# Usage:
#   ./scripts/install_jarvis.sh [DEST_DIR]
#
# DEST_DIR defaults to ~/.local/share/nw_flowtrace/jarvis
# The script prints the --jarvis-command template to paste into nw-flowtrace invocations.

# ── Guard against being sourced ──────────────────────────────────────────────
# If this file is sourced (`. script` / `source script`) instead of executed,
# `set -e` and every `exit` below act on the *interactive* shell — so the first
# error, or even normal completion, closes the terminal window. Sourcing also
# ignores the shebang, so a zsh user runs this bash script under zsh, breaking
# the bash-specific traps. Detect the sourced case and re-run ourselves as a
# separate bash process so the caller's shell is never affected.
__ift_sourced=0
__ift_self=""
if [ -n "${ZSH_VERSION:-}" ]; then
    case "${ZSH_EVAL_CONTEXT:-}" in *:file*) __ift_sourced=1 ;; esac
    __ift_self="${(%):-%x}"
elif [ -n "${BASH_VERSION:-}" ]; then
    [ "${BASH_SOURCE[0]}" != "${0}" ] && __ift_sourced=1
    __ift_self="${BASH_SOURCE[0]}"
fi
if [ "$__ift_sourced" = 1 ]; then
    echo "[jarvis] Note: script was sourced; re-running as a subprocess so it can't close your shell." >&2
    bash "$__ift_self" "$@"
    return $?
fi

set -euo pipefail

# ── Loud, readable failures ──────────────────────────────────────────────────
# Without this, any failing command under `set -e` exits silently — and if the
# script is launched in a way that runs it in the current shell (double-click,
# `source`), the terminal window just closes. Report the failing line/command,
# and if we're attached to a terminal, pause so the message stays on screen.
on_error() {
    local exit_code=$?
    echo "" >&2
    echo "[jarvis] ERROR: command failed (exit $exit_code) at line $1:" >&2
    echo "           $2" >&2
    echo "[jarvis] Installation did not complete. See the message above." >&2
    if [ -t 0 ]; then
        read -r -p "Press Enter to close..." _ || true
    fi
    exit "$exit_code"
}
trap 'on_error "$LINENO" "$BASH_COMMAND"' ERR

JARVIS_REPO="https://github.com/pythonJaRvis/pythonJaRvis.github.io.git"
# Honour XDG_DATA_HOME (common on Linux) but fall back to ~/.local/share, which
# is a valid writable location on macOS too. Avoids OS-specific paths.
DEST="${1:-${XDG_DATA_HOME:-$HOME/.local/share}/nw_flowtrace/jarvis}"
# Expand ~ and make absolute without relying on GNU realpath -m
DEST="${DEST/#\~/$HOME}"
DEST="$(mkdir -p "$DEST" && cd "$DEST" && pwd)"
VENV="$DEST/.venv"
# Linux and macOS both place venv executables under bin/ (only Windows differs).
PYTHON="$VENV/bin/python"
TOOL_DIR="$DEST/Jarvis/tool"
JARVIS_CLI="$TOOL_DIR/Jarvis/jarvis_cli.py"
PYCG_DIR="$TOOL_DIR/pycg"

# ── Clone or update ──────────────────────────────────────────────────────────
if [ -d "$DEST/.git" ]; then
    echo "[jarvis] Repo already present at $DEST — pulling latest."
    git -C "$DEST" pull --ff-only
else
    echo "[jarvis] Cloning JARVIS repo to $DEST ..."
    git clone "$JARVIS_REPO" "$DEST"
fi

# ── Python 3.8 venv ──────────────────────────────────────────────────────────
# Interpreter discovery is OS-agnostic: prefer uv (which downloads 3.8 on either
# OS), else any interpreter on PATH that actually reports 3.8. macOS rarely ships
# a bare `python3.8`, and Linux distros expose it under different names, so we
# probe candidates by querying their real version instead of guessing.
find_python38() {
    local cand
    for cand in python3.8 python3 python; do
        command -v "$cand" >/dev/null 2>&1 || continue
        if "$cand" -c 'import sys; sys.exit(0 if sys.version_info[:2]==(3,8) else 1)' 2>/dev/null; then
            command -v "$cand"
            return 0
        fi
    done
    return 1
}

if command -v uv >/dev/null 2>&1; then
    echo "[jarvis] Creating Python 3.8 venv with uv ..."
    # --seed installs pip/setuptools into the venv; without it uv omits pip.
    uv venv --seed --python 3.8 "$VENV"
elif PY38="$(find_python38)"; then
    echo "[jarvis] Creating Python 3.8 venv with $PY38 ..."
    "$PY38" -m venv "$VENV"
else
    echo "[jarvis] ERROR: Python 3.8 not found. Install it (e.g. 'uv python install 3.8'," >&2
    echo "         or 'brew install python@3.8' on macOS) and retry." >&2
    exit 1
fi

# Guarantee pip exists regardless of how the venv was created (uv --seed and the
# stdlib venv both provide it, but ensurepip is cheap insurance on either OS).
if ! "$PYTHON" -m pip --version >/dev/null 2>&1; then
    echo "[jarvis] Bootstrapping pip with ensurepip ..."
    "$PYTHON" -m ensurepip --upgrade
fi

# ── PyCG ─────────────────────────────────────────────────────────────────────
# Current upstream vendors PyCG as an in-tree package under tool/pycg (no
# setup.py/pyproject.toml). In that case it is imported via PYTHONPATH=$TOOL_DIR
# rather than installed. Jarvis itself needs only setuptools (pkg_resources),
# which --seed already provided. Only pip-install when PyCG is a real project
# (older layout) or missing entirely.
if [ -f "$PYCG_DIR/setup.py" ] || [ -f "$PYCG_DIR/pyproject.toml" ]; then
    echo "[jarvis] Installing bundled PyCG project from $PYCG_DIR ..."
    "$PYTHON" -m pip install --quiet -e "$PYCG_DIR"
elif [ -d "$PYCG_DIR" ]; then
    echo "[jarvis] Using in-tree PyCG at $PYCG_DIR (imported via PYTHONPATH)."
else
    echo "[jarvis] PyCG not found in the cloned repo; installing pycg from PyPI ..."
    "$PYTHON" -m pip install --quiet pycg
fi

# ── Sanity check ─────────────────────────────────────────────────────────────
if [ ! -f "$JARVIS_CLI" ]; then
    echo "[jarvis] ERROR: jarvis_cli.py not found at $JARVIS_CLI — the repo layout may have changed." >&2
    exit 1
fi

# No 'env PYTHONPATH=' prefix: running jarvis_cli.py by absolute path puts its
# own dir (.../Jarvis) on sys.path automatically, so JARVIS resolves its own
# imports without help. Critically, nw-flowtrace injects the target repo's src
# roots into PYTHONPATH for this subprocess so JARVIS can follow the repo's
# imports — and a clobbering 'env PYTHONPATH=...' prefix here would wipe that
# out. '{package_root}' (not '{repo}') is the PyCG import root: nw-flowtrace
# auto-detects it from the entry's imports (e.g. .../apps/tifem/src) so module
# names resolve correctly and call edges link.
JARVIS_COMMAND="$PYTHON $JARVIS_CLI {entry} --package {package_root} -o {output}"
JARVIS_COMMAND_DECY="$PYTHON $JARVIS_CLI {entry} --package {package_root} --decy -o {output}"

# Persist the templates to plain one-line files next to the install. This is the
# low-friction path: callers feed them straight into nw-flowtrace with
# `--jarvis-command "$(cat <file>)"` instead of copy-pasting absolute paths.
CMD_FILE="$DEST/jarvis_command.txt"
CMD_FILE_DECY="$DEST/jarvis_command_decy.txt"
printf '%s\n' "$JARVIS_COMMAND" > "$CMD_FILE"
printf '%s\n' "$JARVIS_COMMAND_DECY" > "$CMD_FILE_DECY"

echo ""
echo "[jarvis] Installation complete."
echo ""
echo "Command template saved to (copy nothing — read it from here):"
echo "  $CMD_FILE          (standard)"
echo "  $CMD_FILE_DECY   (with --decy)"
echo ""
echo "Recommended — let the shell read the file for you:"
echo ""
echo "  python -m nw_flowtrace ... \\"
echo "    --static-backend jarvis \\"
echo "    --jarvis-command \"\$(cat '$CMD_FILE')\" \\"
echo "    --jarvis-workdir .nw_flowtrace/jarvis_run"
echo ""
echo "Or paste the flags directly:"
echo ""
echo "  --static-backend jarvis \\"
echo "  --jarvis-command '$JARVIS_COMMAND' \\"
echo "  --jarvis-workdir .nw_flowtrace/jarvis_run"
echo ""
echo "Add --decy to also analyse third-party dependencies (see $CMD_FILE_DECY)."
echo ""
