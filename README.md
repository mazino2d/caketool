# caketool

An opinionated layer over the machine learning lifecycle: one config and one interface from
experiment to production.

- **Reproducible**: every run records its resolved config and hash, seed, environment,
  git commit and data fingerprints; `caketool reproduce <run_id>` retrains it and checks
  the metrics match exactly.
- **Low boilerplate**: data checks, splits, params, metrics, artifacts, schema and drift
  reference are tracked without extra code.
- **Dev → prod with the same interface**: the model you train is the one you register,
  promote behind a gate, serve in batch or online, and monitor for drift.

caketool does not replace scikit-learn, LightGBM, MLflow, Optuna or FastAPI: it ties them
together behind small, pluggable interfaces, and runs locally with no server.

> **Status:** 2.0 is a full rewrite with a stable API. 1.x is no longer maintained;
> pin `caketool<2` if you still depend on it.

Supports Python 3.10–3.12, pandas 2 and 3.

## Installation

```bash
pip install caketool                 # core: config, data, tracking, registry, serving, monitoring, sklearn models
pip install "caketool[lightgbm]"     # LightGBM adapter      ([xgboost] for XGBoost)
pip install "caketool[optuna]"       # hyperparameter tuning
pip install "caketool[serve]"        # online serving (FastAPI)
pip install "caketool[mlflow]"       # MLflow tracker and model registry
pip install "caketool[wandb]"        # Weights & Biases tracker
pip install "caketool[vertex]"       # Vertex AI Experiments tracker (not in [all])
pip install "caketool[parquet]"      # Parquet input/output
pip install "caketool[gcs]"          # gs:// files
pip install "caketool[bigquery]"     # BigQuery sources and feature engine
pip install "caketool[duckdb]"       # DuckDB feature engine
pip install "caketool[feast]"        # Feast feature catalog (Python 3.11+, not in [all])
pip install "caketool[all]"
```

## Quick start (command line)

```bash
caketool init config.yaml --name churn --target churned --data data/churn.csv
caketool check config.yaml --fail-on warn        # quality checks without training
caketool train config.yaml --promote prod        # checks → split → fit → evaluate → track → register → promote
caketool runs list -m test.auc
caketool check data/new.csv --against churn@prod  # schema checks without predicting
caketool predict churn@prod -i data/new.csv -o out/pred.csv --id customer_id --log-dir .caketool/predictions
caketool drift churn@prod --log-dir .caketool/predictions --fail-on drift
caketool reproduce <run_id>                       # exit 1 if the metrics differ
caketool serve churn@prod                         # POST /predict, GET /health, GET /metadata
```

Use `caketool check` as a CI or pre-flight gate. The config mode loads the configured
data, builds configured features, and runs the same pre-split quality checks as training
(including `data.checks` and `data.check_params`); it does not split, fit or track a run.
The `--against` mode reads a CSV or Parquet with the model's input feature columns
(already built if needed) and checks its saved schema in the local registry (`--uri`).
Both modes report findings and exit 2 when they reach `--fail-on error|warn|never`.
The default is `data.fail_on` for configs and `error` for schemas; operational errors
(e.g. an unknown model) still fail even with `never`.

New schemas record training missing rates and empirical finite numeric p01/p99
bounds. `DataSchema.check` reports observed null rates and, for known categorical
baselines, distinct unseen values and their fraction of all rows in
`SchemaReport.column_stats`. It warns on missing-rate increases of at least 10
percentage points and 2× the baseline (any new missing values in non-nullable
columns still warn), and when more than 10% of finite inputs (at least two values)
fall outside the training p01/p99 bounds. Customize these with `null_rate_increase`,
`null_rate_ratio`, `tail_rate` and `tail_min_count` keyword arguments. Rates describe
the checked batch, so small batches can be noisy; existing min/max and unseen
category warnings still apply. Old bundles load without the new baseline statistics.

Everything is stored under `.caketool/` (SQLite + files). Point `tracking.backend` and
`registry.backend` at `mlflow` to use an MLflow server instead, or `tracking.backend` at
`wandb` or `vertex`. With `vertex`, runs go to Vertex AI Experiments and their artifacts to
Cloud Storage; every part of the uri is explicit, so nothing falls back to the default
project of the credentials:

```yaml
tracking:
  backend: vertex
  uri: vertex://my-project/asia-southeast1/my-runs-bucket   # [/prefix]
```

The tracker never creates a Vertex TensorBoard (which is billed): Vertex keeps params and
the latest value of each metric, and the full metric history goes to `metrics.jsonl` next
to the run's artifacts when it ends. Experiment names are lowercase letters, digits and
hyphens.

## Quick start (Python)

```yaml
# config.yaml
name: churn
task: binary                 # binary | multiclass | regression
seed: 42
data:
  path: data/churn.csv
  target: churned
  id_columns: [customer_id]
split:
  method: stratified         # random | stratified | time | group | kfold
  test_size: 0.2
  valid_size: 0.1
model:
  type: lightgbm             # sklearn | xgboost | lightgbm
  early_stopping_rounds: 50
  params: {n_estimators: 2000, learning_rate: 0.03}
registry:
  gate: {min_value: 0.75, must_beat_current: true}
```

```python
import caketool
from caketool.serving import PredictionLog

result = caketool.run_training_pipeline("config.yaml", promote_to="prod")
print(result.metrics["test.auc"], result.version.ref, result.promotion.promoted)

predictor = caketool.Predictor.from_registry("churn@prod")     # schema-checked
scores = predictor.predict_frame(new_df, id_columns=["customer_id"])

log = PredictionLog(".caketool/predictions")
predictor.predict_batch("data/new.csv", "out/pred.parquet", id_columns=["customer_id"], log=log)
report = caketool.DriftDetector.from_bundle(predictor.bundle).detect_log(log.read("churn"))
print(report.summary())
```

A complete runnable script (train → promote → serve → drift → delayed labels →
reproduce) is in [`examples/end_to_end`](examples/end_to_end).

## Data sources

`data.path` reads a local CSV or Parquet file. `data.source` reads from anywhere a
source plugin can: the built-in `file` source takes a local path, a Parquet directory or
an fsspec URL such as `gs://` (`pip install "caketool[gcs]"`); the `bigquery` source
(`[bigquery]` extra) reads a table or a query. Connections are declared
once; an option value `env:NAME` is read from the environment, so secrets stay out of
the config. Every run records the source's location and a version token (size + mtime,
or the object's generation/etag) next to the content fingerprint of the data.

```yaml
connections:
  lake: {type: storage, options: {project: my-gcp-project, token: env:GCS_TOKEN}}
data:
  source: {uri: gs://my-bucket/churn/train.parquet, connection: lake}
  target: churned
```

## Feature engineering and selection

`features` adds aggregates of related tables and derived columns to the main table
before the split. Aggregations are point-in-time: with `as_of`, a related row counts
only if it happened strictly before the main row's observation time, so future events
cannot leak into training. Expressions (`where`, `expr`, table `derived`) use a small
safe language (columns, `+ - * /`, comparisons, `and`/`or`/`not`, `in [...]`,
`a if c else b`, `log1p`, `coalesce`, …) that every engine compiles the same way.
`selection` then drops features using training rows only.

```yaml
features:
  as_of: {value: 0}                    # or {column: application_date}
  tables:
    bureau:
      source: {uri: data/bureau.parquet}
      key: customer_id
      time_column: days_credit         # relative days, so as_of is 0
      derived:
        - {name: is_active, expr: "status == 'Active'"}
  aggregations:
    - {table: bureau, columns: [amount, is_active], funcs: [mean, max, sum], windows: [null, 365]}
    - {table: bureau, funcs: [count]}
  derived:
    - {name: credit_income_ratio, expr: "credit / income"}
  encoders:                            # fitted on the target inside the model, out of fold
    - {type: target, columns: [occupation]}
    - {type: woe, columns: [region], bins: 10}
selection:
  steps:
    - {type: missing, max_rate: 0.95}
    - {type: constant}
    - {type: correlation, threshold: 0.95}
    - {type: importance, null_runs: 5, percentile: 75, params: {n_estimators: 300}}
```

Encoders live in the model: training rows are encoded out of fold, so the model never
sees a row's own target, and the same encoders score new rows. The `importance` step
(null importance) uses training rows only, so validation and test metrics stay honest.
Each run writes `feature_report.json`: every candidate feature with its origin, kept or
dropped (step and reason), missing rate, importance and, for WOE columns, IV.

A registered model builds its features at prediction time the way training did:
`Predictor`, `run_batch_inference` and `caketool predict` read the configured related
tables (or the ones you pass: `tables={...}`, `--table name=path`), compute aggregates
and derived columns, and log the built features for drift monitoring. The online
service expects aggregates in the request and adds derived features itself.

Aggregations run on an engine: `pandas` (default), `duckdb` (`[duckdb]` extra) or
`bigquery` (`[bigquery]` extra). The SQL engines compile the same plan to SQL, with
quoted identifiers and every value passed as a query parameter; `bigquery` runs it in
the warehouse, so related tables are never downloaded, only the feature table comes
back. A dry run checks the bytes scanned against `max_bytes_billed` first.

```yaml
connections:
  dwh: {type: bigquery, options: {project: my-project, scratch_dataset: tmp, max_bytes_billed: 50000000000}}
features:
  engine: bigquery
  connection: dwh
  as_of: {column: application_date}
  tables:
    bureau: {source: {type: bigquery, table: my-project.risk.bureau, connection: dwh}, key: customer_id, time_column: event_date}
  aggregations:
    - {table: bureau, columns: [amount], funcs: [sum, max], windows: [null, "365d"]}
```

Each run records `features.json` (every feature with its table, function and window),
the fingerprint of the built features, and `selection.json` (every dropped feature with
the step and reason). In Python, `run_training_pipeline(cfg, df, tables={"bureau": df_b})`
passes related tables already in memory.

### Feature groups

Teams share features as **feature groups**: a named, versioned definition (entity,
tables, aggregations, derived features, owner) published to a feature catalog. An
experiment lists the groups it reuses and adds its own features:

```yaml
features:
  as_of: {column: as_of}
  catalog: {backend: local, uri: gs://my-bucket/features}   # or dbt (a manifest.json) or feast (a registry)
  groups: [hn.activity, hn.engagement:2]                     # latest, or a pinned version
  derived:
    - {name: my_ratio, expr: "hn_activity_items_count_w7d / hn_activity_items_count_w30d"}
```

```bash
caketool features publish group.yaml --catalog gs://my-bucket/features
caketool features list --catalog gs://my-bucket/features
caketool features show hn.activity --catalog gs://my-bucket/features
caketool features usage hn.activity        # runs that used it
```

A group's features join on its `entity` column of the main table and are named
`{group}_{table}_...` unless the group sets a prefix. A published version never
changes (its hash covers everything that affects values), and every run records the
group versions and hashes it used. The `local` catalog keeps YAML files in a directory
or bucket; the `dbt` catalog reads groups from `meta.caketool` of dbt models in a
`manifest.json`, and resolves `{type: dbt, table: <model>}` sources to the model's
BigQuery table for the target the manifest was compiled for.

#### From training to dbt

Build features in the experiment from raw tables; once a group is published, export it as
a dbt model that a scheduler builds every day from the same sources:

```bash
caketool features export hn.activity --catalog gs://my-bucket/features --out models/features --lookback 90d
caketool features verify hn.activity --catalog target/manifest.json --sample 1000   # dbt catalog
```

The model `hn_activity_v1` holds one row per entity and `snapshot_date`: the features as
of 00:00 UTC of that day, for entities with rows in the group's timed tables in the
`lookback` before it. It is incremental (`insert_overwrite` by `snapshot_date`, vars
`snapshot_from` / `snapshot_to`, default the run's date), and its YAML carries the group
in `meta.caketool`, so the dbt catalog serves it. Train on the same rule with
`as_of: {column: snapshot_date, granularity: day}`: `as_of` floors to the start of its
day, so a row of day D sees events before 00:00 of D. `verify` recomputes a stable sample
of one snapshot (default the latest) with caketool and fails on any mismatch.

`--layers 2` exports two models instead: `<group>_partials_v1` holds, per entity and day,
the counts, sums, sums of squares, minimum, maximum and distinct-value sketches the
aggregations need, and each run rebuilds only the last `--reload` days (default `30d`, for
rows that arrive late or change); `<group>_v1` adds up the partials of the days in each
window. Same columns and values as one model (`nunique` uses BigQuery HyperLogLog++: exact
for small counts, about 0.5% off for large ones, and `verify` allows 2% there); the cost of
a daily run stays flat instead of growing with the history. It needs windows of whole days
and every aggregation into the main table, on a table with a `time_column`.

#### Batch scoring and evaluating features

Batch scoring can read a model's feature groups from their dbt snapshots instead of
recomputing them; the experiment's own features are still built from raw:

```bash
caketool predict churn@prod -i users.parquet -o scores.parquet --snapshots target/manifest.json --snapshot-date 2026-12-24
```

```python
store = GroupSnapshots("target/manifest.json", project="my-project")
Predictor.from_registry("churn@prod", snapshots=store).predict_frame(users)  # latest snapshot
```

A missing snapshot, or a model exported from another definition of the group, raises.
Entities not in a snapshot (no rows in its lookback) get counts of 0 and missing values,
exactly as training computes them, as long as the group's windows fit in the lookback.

Does a new feature help? `caketool features evaluate experiment.yaml --new <feature or group>`
trains with and without it on the same folds and reports the metric difference ± its standard
deviation, the folds it wins, and each new feature's importance, missing rate and PSI (earliest
vs latest quarter by `data.time_column`). `examples/feature-store-hn/` runs the whole flow on
Hacker News data.

#### Feast

The `feast` catalog keeps groups in a [Feast](https://feast.dev) registry (a file or
`gs://…/registry.db`), so Feast tools see them too. Each group version becomes a feature
view `<group>_v<N>` on its dbt features table, with one field per feature, the group's
entity, owner and description, a one-day TTL, and the definition and hash in its tags:

```bash
caketool features publish group.yaml --backend feast --catalog gs://my-bucket/registry.db \
    --option table=my-project.features.{model}
caketool features list --backend feast --catalog gs://my-bucket/registry.db
```

```yaml
catalog:
  backend: feast
  uri: gs://my-bucket/registry.db
  options: {manifest: target/manifest.json, connection: dwh}   # where the groups' dbt sources live
```

```python
cat = FeastCatalog("gs://my-bucket/registry.db")
group = cat.get("hn.activity")
cat.store.get_historical_features(entity_df=users, features=cat.feature_refs(group)).to_df()
```

caketool is the only writer: republishing a version with another definition is refused,
republishing the same one refreshes its Feast objects, and a view changed outside caketool
(its definition no longer matches its hash tag) is refused when read. `verify` also fails if
the dbt model was generated from another definition than the catalog's. Feast needs
Python 3.11+ and pandas < 3. Its BigQuery offline store needs a TIMESTAMP event column, so
the source is a query adding `snapshot_ts = TIMESTAMP(snapshot_date)`; partitions are still
pruned.

## What each step does

| Step | What caketool does for you |
| --- | --- |
| Data | Sources (local or `gs://` CSV/Parquet), point-in-time aggregates of related tables and derived features, quality checks (missing, constant, duplicates, infinite, target leakage), dataset fingerprint, feature schema inferred from training rows |
| Split | Seeded random / stratified / time (cutoff, no leakage) / group / k-fold; checks id and group overlap between parts |
| Select | Missing, constant, correlated, unstable and null-importance features dropped using training rows only; target/WOE encoders fitted out of fold |
| Train | Preprocessing fitted on training rows only, early stopping on validation rows only, optional Optuna tuning (each trial a child run), optional `log1p` target transform |
| Evaluate | Task metrics per split and per fold (AUC, gini, KS, logloss, F1, RMSE, RMSLE, …) |
| Track | Config, seed, environment, git commit, params, metrics, artifacts; local, MLflow or W&B |
| Register | Versions with lineage to the run, aliases (`candidate` / `staging` / `prod`), promotion gates |
| Serve | `ModelBundle` + `Predictor`: schema errors raise, warnings are logged; batch files in chunks; FastAPI app |
| Monitor | Drift (PSI, JS, KS, chi-square) against the reference profile stored with each version; performance once delayed labels arrive |

## Modules

| Package | Purpose |
| --- | --- |
| `caketool.core` | Config schema, plugin registry, seeding, environment capture, errors |
| `caketool.data` | Data sources, quality checks, fingerprints, schema, splitters, loading |
| `caketool.features` | Feature plans, expression language, pandas/DuckDB/BigQuery engines, feature selection |
| `caketool.modeling` | Model adapters, preprocessing, metrics, evaluator, tuning, `Trainer` |
| `caketool.tracking` | `start_run`, local tracker, MLflow, W&B and Vertex AI trackers, run queries |
| `caketool.registry` | Model versions, aliases, promotion gates; local and MLflow registries |
| `caketool.serving` | Model bundle, predictor, prediction log, FastAPI app |
| `caketool.monitoring` | Reference profiles, drift detection, performance with delayed ground truth |
| `caketool.pipelines` | Lifecycle functions for any scheduler: train, reproduce, evaluate, infer, monitor |
| `caketool.cli` | The `caketool` command |

Every extension point (source, engine, selector, model, tracker, registry, splitter, check, metric, tuner) is a
plugin looked up by name; third-party packages add their own through the
`caketool.plugins` entry-point group.

## Documentation

Blog and API reference: <https://mazino2d.github.io/caketool>

## License

MIT
