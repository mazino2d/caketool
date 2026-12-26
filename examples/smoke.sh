#!/usr/bin/env bash
# Smoke test against an installed caketool (CI runs it from a clean venv with the built
# wheel and core dependencies only): imports, then the whole lifecycle through the CLI.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
cd "$work"

python -c "import caketool, caketool.core, caketool.data, caketool.tracking, caketool.modeling, caketool.registry, caketool.serving, caketool.monitoring, caketool.pipelines, caketool.cli; print('import ok', caketool.__version__)"
caketool version
caketool env > /dev/null
caketool validate-config "$here/smoke_config.yaml" --set seed=7 > resolved.yaml
grep -q "seed: 7" resolved.yaml

python - <<'PY'
import numpy as np, pandas as pd
rng = np.random.default_rng(0)
n = 800
df = pd.DataFrame({"id": range(n), "a": rng.normal(size=n), "b": rng.normal(size=n), "c": rng.choice(list("xyz"), n)})
df["target"] = (df.a + (df.c == "x") + rng.normal(scale=0.5, size=n) > 0.3).astype(int)
import os; os.makedirs("data", exist_ok=True)
df.to_csv("data/train.csv", index=False)
df.drop(columns="target").to_csv("data/new.csv", index=False)
df.assign(a=df.a + 3).drop(columns="target").to_csv("data/shifted.csv", index=False)
PY

caketool init config.yaml --name smoke
caketool check config.yaml --set 'data.id_columns=[id]' --fail-on error
caketool train config.yaml --set 'data.id_columns=[id]' --promote prod > train.log
grep -q "promoted: smoke:1 -> @prod" train.log
run_id="$(sed -n 's/^run: //p' train.log)"
caketool runs list -m test.auc | grep "$run_id" > /dev/null
caketool models list | grep "@prod=v1" > /dev/null
caketool reproduce "$run_id" | grep identical > /dev/null
caketool check data/new.csv --against smoke@prod --fail-on error
if caketool check data/shifted.csv --against smoke@prod --fail-on warn > check.log; then
  echo "expected schema warnings on shifted data" >&2; exit 1
else
  test "$?" -eq 2
fi
grep -q "WARN tails" check.log
caketool predict smoke@prod -i data/new.csv -o out/pred.csv --id id --log-dir .caketool/predictions
test "$(wc -l < out/pred.csv)" -eq 801
caketool eval smoke@prod -d data/train.csv | grep auc > /dev/null
caketool drift smoke@prod --log-dir .caketool/predictions --fail-on drift > /dev/null
if caketool drift smoke@prod -c data/shifted.csv --fail-on drift > drift.log; then
  echo "expected drift on shifted data" >&2; exit 1
fi
grep -q "DRIFT a" drift.log
echo "smoke ok"
