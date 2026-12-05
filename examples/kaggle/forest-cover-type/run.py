"""caketool dogfood: Forest Cover Type (multiclass).

Kaggle kernel script. Only the CONFIG / KAGGLE blocks are meant to change between
competitions; the code below them is the same for every dogfood notebook.
"""

import subprocess
import sys

CAKETOOL_VERSION = "2.0.0b1"
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "--pre", f"caketool[lightgbm]=={CAKETOOL_VERSION}"],
    check=True,
)

CONFIG = """
name: forest-cover-type
task: multiclass
seed: 42
data:
  target: Cover_Type
  id_columns: [Id]
split:
  method: stratified
  test_size: 0.15
  valid_size: 0.15
model:
  type: lightgbm
  early_stopping_rounds: 100
  params:
    n_estimators: 3000
    learning_rate: 0.05
    num_leaves: 63
    colsample_bytree: 0.7
evaluation:
  primary_metric: accuracy
tracking:
  uri: /kaggle/working/.caketool
registry:
  uri: /kaggle/working/.caketool
  model_name: forest-cover-type
  gate:
    min_value: 0.75
"""

KAGGLE = {
    "train": "train.csv",
    "test": "test.csv",
    "id_column": "Id",
    "submission_column": "Cover_Type",
    "output": "label",  # "label" (prediction) or "proba" (score)
}

# --- generic runner (identical in every dogfood notebook) ------------------------------
import pathlib  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

import caketool  # noqa: E402
from caketool.monitoring import DriftDetector  # noqa: E402
from caketool.pipelines import reproduce_run, run_training_pipeline  # noqa: E402
from caketool.serving import Predictor  # noqa: E402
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
if KAGGLE.get("log_target"):
    train[cfg.data.target] = np.log1p(train[cfg.data.target])

# train -> evaluate -> track -> register -> promote to @prod behind the gate
result = run_training_pipeline(cfg, train, promote_to="prod")
metrics = {**result.metrics, **result.train.cv_metrics}
print({k: round(v, 4) for k, v in sorted(metrics.items()) if not k.startswith("train.")})
print(f"Registered {result.version.ref}; promoted: {result.promotion.promoted} {result.promotion.reasons}")

# serve: schema-checked predictions from the registry
ref = f"{result.version.name}@prod" if result.promotion.promoted else result.version.ref
predictor = Predictor.from_registry(ref, cfg.registry.uri)
pred = predictor.predict_frame(test, id_columns=[KAGGLE["id_column"]], output="all")
values = pred["score"] if KAGGLE["output"] == "proba" else pred["prediction"]
if KAGGLE.get("log_target"):
    values = np.expm1(values)
submission = pd.DataFrame({KAGGLE["id_column"]: pred[KAGGLE["id_column"]], KAGGLE["submission_column"]: values})
submission.to_csv("/kaggle/working/submission.csv", index=False)
print(submission.head())

# monitor: drift of the competition test set against the training reference
drift = DriftDetector.from_bundle(predictor.bundle).detect(test, scores=predictor.predict_score(test))
print(drift.summary())

# reproduce: retrain from the stored config, metrics must match exactly
rep = reproduce_run(result.run_id, df=train, tracker=get_tracker(cfg))
print("reproduced identically:", rep.identical, rep.differences or "", rep.warnings or "")
