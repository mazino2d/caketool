"""caketool dogfood: Spaceship Titanic (binary classification).

Kaggle kernel script. Only the CONFIG / KAGGLE blocks are meant to change between
competitions; the code below them is the same for every dogfood notebook.
"""

import subprocess
import sys

CAKETOOL_VERSION = "2.0.0a1"
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "--pre", f"caketool[lightgbm]=={CAKETOOL_VERSION}"], check=True
)

CONFIG = """
name: spaceship-titanic
task: binary
seed: 42
data:
  target: Transported
  id_columns: [PassengerId]
  drop_columns: [Name]
  check_params:
    missing_rate: {warn: 0.5}
split:
  method: stratified
  test_size: 0.2
  valid_size: 0.15
model:
  type: lightgbm
  early_stopping_rounds: 50
  params:
    n_estimators: 2000
    learning_rate: 0.03
    num_leaves: 31
evaluation:
  primary_metric: auc
tracking:
  uri: /kaggle/working/.caketool
registry:
  uri: /kaggle/working/.caketool
  model_name: spaceship-titanic
  gate:
    min_value: 0.80
"""

KAGGLE = {
    "train": "train.csv",
    "test": "test.csv",
    "id_column": "PassengerId",
    "submission_column": "Transported",
    "output": "label",  # "label" or "proba"
}

# --- generic runner (identical in every dogfood notebook) ------------------------------
import pathlib  # noqa: E402

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

import caketool  # noqa: E402
from caketool.data import DataSchema  # noqa: E402
from caketool.registry import get_registry, register_run  # noqa: E402
from caketool.tracking import get_tracker  # noqa: E402


def find_input(name: str) -> str:
    """Locate a competition file: Kaggle has mounted data under several layouts."""
    hits = sorted(pathlib.Path("/kaggle/input").rglob(name))
    if not hits:
        raise FileNotFoundError(f"{name} not found under /kaggle/input")
    return str(hits[0])


caketool.core.set_verbosity("INFO")
print("caketool", caketool.__version__)

cfg = caketool.load_config(yaml.safe_load(CONFIG))
train = pd.read_csv(find_input(KAGGLE["train"]))
test = pd.read_csv(find_input(KAGGLE["test"]))

result = caketool.Trainer(cfg).fit(train)
print("Quality findings:\n" + result.quality.summary("warn"))
print({k: round(v, 4) for k, v in sorted(result.metrics.items())})

tracker, registry = get_tracker(cfg), get_registry(cfg)
name = cfg.registry.model_name or cfg.name
version = register_run(result.run_id, name, tracker, registry)
promotion = registry.promote(name, version.version, "prod", cfg.registry.gate)
print(f"Registered {version.ref}; promoted to prod: {promotion.promoted} {promotion.reasons}")

ref = f"{name}@prod" if promotion.promoted else version.ref
model = registry.load_model(ref)
schema = DataSchema.model_validate_json((registry.version_path(name, version.version) / "schema.json").read_text())
report = schema.check(test)
print("Test schema check:", "ok" if report.ok else report.errors, f"({len(report.warnings)} warnings)")
for w in report.warnings[:10]:
    print("  ", w.column, w.message)
X_test = schema.enforce(test)

if KAGGLE["output"] == "proba":
    pred = model.predict_score(X_test)
else:
    pred = model.predict(X_test)
submission = pd.DataFrame({KAGGLE["id_column"]: test[KAGGLE["id_column"]], KAGGLE["submission_column"]: pred})
submission.to_csv("/kaggle/working/submission.csv", index=False)
print(submission.head())
