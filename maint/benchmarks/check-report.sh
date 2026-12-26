#!/usr/bin/env bash
# Check a benchmark report in Markdown against the style rules in RUNBOOK.md.
#
# Usage:   bash check-report.sh report.md [HOSTNAME...]
#          HOSTNAME   names of your computers, which must not be in the report
set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo 'Usage: bash check-report.sh report.md [HOSTNAME...]' >&2
  exit 64
fi
report=$1; shift
found=0

check() {
  local what=$1 hits
  shift
  if hits=$(grep -nEi "$@" "$report"); then
    echo "$what:"
    echo "$hits" | cut -c1-200
    found=1
  fi
}

check 'IP address' '\b([0-9]{1,3}\.){3}[0-9]{1,3}\b'
for name in "$@"; do
  check "host name $name" -w -e "$(printf '%s' "$name" | sed 's/[.[\*^$()+?{|]/\\&/g')"
done
check 'verdict instead of a metric' '\b(pass/fail|passed|failed)\b'
check '"tensor" instead of "ndarray"' '(^|[^[:alnum:]_/`-])tensors?\b'
check 'empty metric cell' '\|[[:space:]]*`?(—|-|n/a)`?[[:space:]]*\|'

[ "$found" -eq 0 ] && echo "nothing found in $report"
exit "$found"
