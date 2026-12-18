#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
step="compile runtime requirements"
trap 'echo "Failed to $step (exit $?). Check uv and the resolver output above." >&2' ERR
echo "Compiling Python 3.12 runtime pins..."
uv pip compile --python-version 3.12 --universal requirements.in -o requirements.txt

step="compile development requirements"
echo "Compiling development pins against the same runtime versions..."
uv pip compile --python-version 3.12 --universal requirements-dev.in \
    -c requirements.txt -o requirements-dev.txt
echo "Review and commit requirements.txt and requirements-dev.txt together."
