#!/usr/bin/env bash
set -u

pid="${1:-}"
if [[ -z "$pid" ]]; then
  echo "Usage: $0 <pid>" >&2
  exit 2
fi

pattern='compile_kernel|KernelCompiler|optimize_module|launch|Mat_Vec|PF_K|Calc_'
sample_file="${TMPDIR:-/tmp}/demo13.${pid}.sample.txt"

while true; do
  date
  ps -o pid,etime,%cpu,%mem,rss,command -p "$pid"
  sample "$pid" 2 20 -file "$sample_file" >/dev/null 2>&1
  rg -m 5 -e "$pattern" "$sample_file" || true

  sleep 15
done
