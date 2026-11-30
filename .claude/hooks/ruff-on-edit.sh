#!/usr/bin/env bash
# PostToolUse(Edit|Write): auto-format + lint the Python file Claude just touched.
# Remaining lint errors are fed back to Claude (exit 2 -> stderr shown to Claude).
set -uo pipefail

file_path=$(python3 -c 'import json,sys; print(json.load(sys.stdin).get("tool_input",{}).get("file_path",""))')
[[ "$file_path" == *.py ]] || exit 0
[[ -f "$file_path" ]] || exit 0

cd "$CLAUDE_PROJECT_DIR" || exit 0
uv run --quiet ruff format "$file_path" >/dev/null 2>&1
if ! out=$(uv run --quiet ruff check --fix "$file_path" 2>&1); then
  echo "ruff found issues in $file_path — please fix:" >&2
  echo "$out" >&2
  exit 2
fi
exit 0
