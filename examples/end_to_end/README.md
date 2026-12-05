# End-to-end example

The whole lifecycle on scikit-learn's bundled breast cancer data (no download needed).

## Python

```bash
python run.py
```

`run.py` trains and registers a model, promotes it to `@prod` behind a promotion gate,
scores a "production" batch with a prediction log, checks drift, joins labels that
arrive later to measure performance, and reproduces the training run.

## Command line

The same steps with the `caketool` CLI, after `python run.py` has written `data/`:

```bash
caketool train config.yaml --promote prod     # checks → split → fit → evaluate → track → register → promote
caketool runs list -m test.auc
caketool models show breast-cancer
caketool predict breast-cancer@prod -i data/train.csv -o out/pred.csv --id patient_id --log-dir .caketool/predictions
caketool drift breast-cancer@prod --log-dir .caketool/predictions
caketool reproduce <run_id>                    # exit code 1 if the metrics differ
caketool serve breast-cancer@prod              # needs caketool[serve]; POST /predict
```
