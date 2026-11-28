#!/usr/bin/env bash
# Run the full test suite and only then commit (and optionally push).
#   tools/commit.sh <message-file> [push]
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/Scripts/python -m pytest -q -rs > .pytest_last.txt 2>&1 || { tail -30 .pytest_last.txt; echo "TESTS FAILED - not committing"; exit 1; }
tail -4 .pytest_last.txt
git add -A
git commit -q -F "$1"
if [ "${2:-}" = "push" ]; then git push -q origin main; fi
git log --oneline | head -1
