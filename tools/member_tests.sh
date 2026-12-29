#!/usr/bin/env bash
# Runs a list of test files from a checkout or worktree with a given Python and the
# checkout's member sources first on PYTHONPATH, one pytest process per workspace member
# (or per file).
#
#   member_tests.sh <checkout> <python> <file list> [<log dir>]
#
# <checkout> is the workspace root (the folder with libs/ and apps/) or a folder that
# holds it as public/. <file list> holds one test path per line, relative to the
# workspace root (apps/...) or with a leading public/; blank lines and # comments are
# skipped. Members run one after another, because several members' tests/ packages share
# module names and collide in one pytest process. TI_ARCH is unset, so Taichi picks the
# CPU. Each member writes <log dir>/<member>.log (default: a new directory under
# ${TMPDIR:-/tmp}); one line per member gives its exit status, seconds and pytest's
# summary, followed by its FAILED and ERROR lines. The same lines go to
# <log dir>/summary.txt, which ends with "== done". Exits 1 if any run failed.
#
#   MEMBER_TESTS_PER_FILE=1   one pytest process per file, one summary line per file
#   MEMBER_TESTS_TIMEOUT=N    stop each pytest process after N seconds (rc=142)
#
# Use it to run a branch's touched tests in a worktree that has no venv of its own, for
# example with the main checkout's venv:
#   member_tests.sh ../NumerixWeave-x .venv/bin/python files.txt
set -uo pipefail

if [ "$#" -lt 3 ]; then
    sed -n '2,23p' "$0"
    exit 2
fi
checkout="$(cd "$1" && pwd)" || exit 2
py="$2"
list="$3"
logs="${4:-$(mktemp -d "${TMPDIR:-/tmp}/member-tests.XXXXXX")}"
mkdir -p "$logs"
logs="$(cd "$logs" && pwd)"
pub="$checkout"
[ -d "$checkout/public/libs" ] && pub="$checkout/public"
[ -d "$pub/libs" ] || { echo "no libs/ in $checkout or $checkout/public" >&2; exit 2; }
per_file="${MEMBER_TESTS_PER_FILE:-0}"
limit="${MEMBER_TESTS_TIMEOUT:-0}"
summary="$logs/summary.txt"
: > "$summary"

src=""
for rel in libs/ticonstit/src libs/tisolvers/src libs/tiprpo/src libs/tidist/src \
    libs/nw-capabilities/src apps/tifem/src apps/tifft/src apps/tipf/src; do
    [ -d "$pub/$rel" ] && src="${src:+$src:}$pub/$rel"
done

# One pytest process with an optional alarm (perl, since macOS has no timeout(1)).
run_pytest() {
    local log="$1"
    shift
    local cmd=(env -u TI_ARCH PYTHONPATH="$src" "$py" -m pytest -q -p no:cacheprovider -rfE "$@")
    if [ "$limit" -gt 0 ]; then
        cmd=(perl -e 'alarm shift; exec @ARGV' "$limit" "${cmd[@]}")
    fi
    (cd "$pub" && "${cmd[@]}") > "$log" 2>&1
}

report() {
    echo "$1" | tee -a "$summary"
}

# pytest's last line, or the timeout when the alarm stopped the process.
outcome() {
    if [ "$1" -eq 142 ] && [ "$limit" -gt 0 ]; then
        echo "timed out after ${limit}s"
    else
        tail -1 "$2"
    fi
}

# Normalize to paths under the workspace root and group by member (libs/<m> or apps/<m>).
files=$(sed -e 's/#.*//' -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' -e 's#^public/##' "$list" \
    | awk 'NF')
members=$(printf '%s\n' "$files" | awk -F/ 'NF >= 2 {print $1 "/" $2}' | awk '!seen[$0]++')

failed=0
for m in $members; do
    name="${m##*/}"
    # shellcheck disable=SC2207
    mine=($(printf '%s\n' "$files" | awk -v m="$m/" 'index($0, m) == 1'))
    report "== $m (${#mine[@]} files) $(date +%H:%M)"
    if [ "$per_file" = 1 ]; then
        for f in "${mine[@]}"; do
            log="$logs/$(echo "$f" | tr '/' '_').log"
            t0=$(date +%s)
            run_pytest "$log" "$f"
            rc=$?
            report "rc=$rc $(( $(date +%s) - t0 ))s $f :: $(outcome "$rc" "$log")"
            [ "$rc" -ne 0 ] && failed=1
        done
    else
        t0=$(date +%s)
        run_pytest "$logs/$name.log" --durations=10 "${mine[@]}"
        rc=$?
        report "rc=$rc $(( $(date +%s) - t0 ))s $m :: $(outcome "$rc" "$logs/$name.log")"
        grep -E '^(FAILED|ERROR) ' "$logs/$name.log" | head -20 | tee -a "$summary"
        [ "$rc" -ne 0 ] && failed=1
    fi
done
report "== done $(date +%H:%M), logs in $logs"
exit "$failed"
