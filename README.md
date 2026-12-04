# caketool

An opinionated layer over the machine learning lifecycle: one config and one interface from
experiment to production.

- **Reproducible**: every run records its resolved config, seed, environment and data
  fingerprint, and can be re-run from them.
- **Low boilerplate**: params, metrics, artifacts and environment metadata are tracked
  without extra code.
- **Dev → prod with the same interface**: the model you train is the one you register,
  serve in batch or online, and monitor for drift.

caketool does not replace MLflow, Optuna or FastAPI: it ties them together behind small,
pluggable interfaces, and runs locally with no server.

> **Status:** 2.0 is a full rewrite and is in progress. 1.x stays on PyPI but is no longer
> maintained. Pre-releases are published as `2.0.0aN` / `2.0.0bN`:
> `pip install --pre caketool`.

Supports Python 3.10–3.12.

## Installation

```bash
pip install --pre caketool                 # core: config, data, tracking, registry, sklearn models
pip install --pre "caketool[xgboost]"      # XGBoost adapter
pip install --pre "caketool[lightgbm]"     # LightGBM adapter
pip install --pre "caketool[optuna]"       # hyperparameter tuning
pip install --pre "caketool[mlflow]"       # MLflow tracker and registry
pip install --pre "caketool[wandb]"        # Weights & Biases tracker
pip install --pre "caketool[serve]"        # online serving (FastAPI)
pip install --pre "caketool[all]"
```

## Quick start

```yaml
# config.yaml
name: churn
task: binary
seed: 42
data:
  path: data/churn.csv
  target: churned
  id_columns: [customer_id]
model:
  type: sklearn
  estimator: sklearn.ensemble.HistGradientBoostingClassifier
  params:
    max_depth: 6
```

```python
import caketool

cfg = caketool.load_config("config.yaml", overrides=["model.params.max_depth=4"])
print(cfg.config_hash())
```

```bash
caketool validate-config config.yaml --set seed=7
```

Training, tracking, registry, serving and monitoring land during the 2.0 pre-releases.

## Modules

| Package | Purpose |
|---|---|
| `caketool.core` | Config schema, plugin registry, seeding, environment capture, errors |
| `caketool.data` | Data quality checks, dataset and split fingerprints, splitters |
| `caketool.modeling` | Model adapters, trainer, evaluator, tuning hook |
| `caketool.tracking` | Run context, local SQLite/file tracker, MLflow and W&B adapters |
| `caketool.registry` | Model versions, aliases (candidate/staging/prod), promotion gates |
| `caketool.serving` | Model bundle, batch and online predictor, input schema validation |
| `caketool.monitoring` | Feature and prediction drift, delayed ground-truth evaluation |
| `caketool.pipelines` | End-to-end lifecycle functions |
| `caketool.cli` | `caketool` command line |

## Documentation

Blog and API reference: <https://mazino2d.github.io/caketool>

## License

MIT
