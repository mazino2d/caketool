"""caketool dogfood: Home Credit Default Risk (binary classification, credit scoring).

Uses all six related tables: point-in-time aggregates (bureau_balance nested into
bureau), derived ratios, target/WOE encoders and null-importance selection.

Kaggle kernel script. Only the CONFIG / KAGGLE blocks are meant to change between
competitions; the code below them is the same for every dogfood notebook.
"""

import subprocess
import sys

CAKETOOL_VERSION = "2.1.0"
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", f"caketool[lightgbm,optuna]=={CAKETOOL_VERSION}"],
    check=True,
)

CONFIG = """
name: home-credit-default-risk
task: binary
seed: 42
data:
  target: TARGET
  id_columns: [SK_ID_CURR]
  fail_on: error
split:
  method: stratified
  test_size: 0.15
  valid_size: 0.15
model:
  type: lightgbm
  early_stopping_rounds: 100
  params:
    n_estimators: 5000
    learning_rate: 0.03
    num_leaves: 31
    min_child_samples: 100
    subsample: 0.8
    subsample_freq: 1
    colsample_bytree: 0.5
    reg_lambda: 1.0
tuning:
  enabled: true
  n_trials: 15
  search_space:
    num_leaves: {type: int, low: 16, high: 64}
    min_child_samples: {type: int, low: 50, high: 400, log: true}
    colsample_bytree: {type: float, low: 0.3, high: 0.8}
evaluation:
  primary_metric: auc
features:
  as_of: {value: 0, inclusive: true}
  tables:
    bureau:
      source: {uri: bureau.csv}
      key: SK_ID_CURR
      time_column: DAYS_CREDIT
      derived:
        - {name: is_active, expr: "CREDIT_ACTIVE == 'Active'"}
        - {name: debt_ratio, expr: "AMT_CREDIT_SUM_DEBT / AMT_CREDIT_SUM"}
        - {name: is_overdue, expr: "CREDIT_DAY_OVERDUE > 0"}
    bureau_balance:
      source: {uri: bureau_balance.csv}
      key: SK_ID_BUREAU
      time_column: MONTHS_BALANCE
      derived:
        - {name: is_late, expr: "STATUS in ['1', '2', '3', '4', '5']"}
    previous:
      source: {uri: previous_application.csv}
      key: SK_ID_CURR
      time_column: DAYS_DECISION
      derived:
        - {name: approved, expr: "NAME_CONTRACT_STATUS == 'Approved'"}
        - {name: refused, expr: "NAME_CONTRACT_STATUS == 'Refused'"}
        - {name: app_credit_ratio, expr: "AMT_APPLICATION / AMT_CREDIT"}
    inst:
      source: {uri: installments_payments.csv}
      key: SK_ID_CURR
      time_column: DAYS_INSTALMENT
      derived:
        - {name: late_days, expr: "DAYS_ENTRY_PAYMENT - DAYS_INSTALMENT"}
        - {name: is_late, expr: "DAYS_ENTRY_PAYMENT > DAYS_INSTALMENT"}
        - {name: paid_ratio, expr: "AMT_PAYMENT / AMT_INSTALMENT"}
        - {name: underpaid, expr: "AMT_INSTALMENT - AMT_PAYMENT"}
    pos:
      source: {uri: POS_CASH_balance.csv}
      key: SK_ID_CURR
      time_column: MONTHS_BALANCE
    cc:
      source: {uri: credit_card_balance.csv}
      key: SK_ID_CURR
      time_column: MONTHS_BALANCE
      derived:
        - {name: utilization, expr: "AMT_BALANCE / AMT_CREDIT_LIMIT_ACTUAL"}
  aggregations:
    - {table: bureau_balance, into: bureau, prefix: bb, columns: [is_late], funcs: [mean, sum]}
    - {table: bureau_balance, into: bureau, prefix: bb, funcs: [count]}
    - table: bureau
      columns: [AMT_CREDIT_SUM, AMT_CREDIT_SUM_DEBT, AMT_CREDIT_SUM_OVERDUE, DAYS_CREDIT,
                DAYS_CREDIT_ENDDATE, is_active, debt_ratio, is_overdue, bb_is_late_mean, bb_is_late_sum, bb_count]
      funcs: [mean, max, sum]
      windows: [null, 730]
    - {table: bureau, funcs: [count], windows: [null, 730]}
    - table: previous
      columns: [AMT_APPLICATION, AMT_CREDIT, AMT_ANNUITY, CNT_PAYMENT, DAYS_DECISION, approved, refused, app_credit_ratio]
      funcs: [mean, max, min]
      windows: [null, 730]
    - {table: previous, funcs: [count], windows: [null, 730]}
    - table: inst
      columns: [late_days, is_late, paid_ratio, underpaid, AMT_PAYMENT]
      funcs: [mean, max, sum]
      windows: [null, 365]
    - {table: pos, columns: [SK_DPD, SK_DPD_DEF, CNT_INSTALMENT_FUTURE], funcs: [mean, max], windows: [null, 12]}
    - {table: cc, columns: [AMT_BALANCE, utilization, AMT_DRAWINGS_CURRENT, SK_DPD], funcs: [mean, max], windows: [null, 12]}
  derived:
    - {name: credit_income, expr: "AMT_CREDIT / AMT_INCOME_TOTAL"}
    - {name: annuity_income, expr: "AMT_ANNUITY / AMT_INCOME_TOTAL"}
    - {name: credit_term, expr: "AMT_ANNUITY / AMT_CREDIT"}
    - {name: employed_age, expr: "DAYS_EMPLOYED / DAYS_BIRTH"}
    - {name: ext_mean, expr: "(EXT_SOURCE_1 + EXT_SOURCE_2 + EXT_SOURCE_3) / 3"}
  encoders:
    - {type: target, columns: [ORGANIZATION_TYPE, OCCUPATION_TYPE]}
    - {type: woe, columns: [NAME_INCOME_TYPE, NAME_EDUCATION_TYPE], keep_original: true}
selection:
  steps:
    - {type: missing, max_rate: 0.95}
    - {type: constant}
    - {type: correlation, threshold: 0.98}
    - {type: importance, null_runs: 3, percentile: 75, params: {n_estimators: 300, learning_rate: 0.1}}
tracking:
  uri: /kaggle/working/.caketool
registry:
  uri: /kaggle/working/.caketool
  model_name: home-credit
  gate:
    min_value: 0.74
"""

KAGGLE = {
    "train": "application_train.csv",
    "test": "application_test.csv",
    "id_column": "SK_ID_CURR",
    "submission_column": "TARGET",
    "output": "proba",  # "label" (prediction) or "proba" (score)
}

# --- generic runner (identical in every dogfood notebook) ------------------------------
import pathlib  # noqa: E402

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

raw = yaml.safe_load(CONFIG)
# related tables may name competition files ("bureau.csv"): resolve them under /kaggle/input
for table in (raw.get("features") or {}).get("tables", {}).values():
    uri = table["source"].get("uri", "")
    if uri and "/" not in uri:
        table["source"]["uri"] = find_input(uri)
cfg = caketool.load_config(raw)
train = pd.read_csv(find_input(KAGGLE["train"]))
test = pd.read_csv(find_input(KAGGLE["test"]))

# train -> evaluate -> track -> register -> promote to @prod behind the gate
result = run_training_pipeline(cfg, train, promote_to="prod")
metrics = {**result.metrics, **result.train.cv_metrics}
print({k: round(v, 4) for k, v in sorted(metrics.items()) if not k.startswith("train.")})
print(f"{len(result.train.features)} features")
print(f"Registered {result.version.ref}; promoted: {result.promotion.promoted} {result.promotion.reasons}")

# serve: schema-checked predictions from the registry
ref = f"{result.version.name}@prod" if result.promotion.promoted else result.version.ref
predictor = Predictor.from_registry(ref, cfg.registry.uri)
pred = predictor.predict_frame(test, id_columns=[KAGGLE["id_column"]], output="all")
values = pred["score"] if KAGGLE["output"] == "proba" else pred["prediction"]
submission = pd.DataFrame({KAGGLE["id_column"]: pred[KAGGLE["id_column"]], KAGGLE["submission_column"]: values})
submission.to_csv("/kaggle/working/submission.csv", index=False)
print(submission.head())

# monitor: drift of the competition test set against the training reference
drift = DriftDetector.from_bundle(predictor.bundle).detect(predictor.build(test), scores=predictor.predict_score(test))
print(drift.summary())

# reproduce: retrain from the stored config, metrics must match exactly
rep = reproduce_run(result.run_id, df=train, tracker=get_tracker(cfg))
print("reproduced identically:", rep.identical, rep.differences or "", rep.warnings or "")
