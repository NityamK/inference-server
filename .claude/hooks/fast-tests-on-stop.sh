#!/usr/bin/env bash
# Stop hook: before Claude finishes a turn, run the fast (fake-model) test suite
# if any Python file changed. Failing tests send Claude back to fix them.
set -uo pipefail

input=$(cat)
# Avoid infinite loops: if we already blocked once this turn, let Claude stop.
active=$(python3 -c 'import json,sys; print(json.loads(sys.argv[1]).get("stop_hook_active", False))' "$input" 2>/dev/null)
[[ "$active" == "True" ]] && exit 0

cd "$CLAUDE_PROJECT_DIR" || exit 0
[[ -d tests ]] || exit 0
# Only run when Python files have uncommitted changes.
git status --porcelain 2>/dev/null | grep -qE '\.py$' || exit 0

TO=""; command -v timeout >/dev/null && TO="timeout 120"   # macOS lacks `timeout` unless coreutils installed
if ! out=$($TO uv run --quiet pytest -m "not gpu" -q -x 2>&1); then
  echo "Fast tests are failing. Fix them (or explain why) before finishing:" >&2
  echo "$out" | tail -n 40 >&2
  exit 2
fi
exit 0
