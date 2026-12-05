#!/usr/bin/env bash
# Smoke test against an installed caketool (CI runs it from a clean venv with the built wheel).
# Grows with the CLI: each lifecycle command gets a line here once it exists.
set -euo pipefail
cd "$(dirname "$0")"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

python -c "import caketool, caketool.core, caketool.data, caketool.tracking, caketool.modeling, caketool.registry, caketool.serving, caketool.monitoring, caketool.cli; print('import ok', caketool.__version__)"
caketool version
caketool env > /dev/null
caketool validate-config smoke_config.yaml --set seed=7 > "$work/resolved.yaml"
grep -q "seed: 7" "$work/resolved.yaml"
echo "smoke ok"
