# Kaggle dogfood notebooks

Real competitions used to try each caketool pre-release end to end before the API is
frozen. Every `run.py` has the same generic runner; only its `CONFIG` (the caketool
experiment YAML) and `KAGGLE` (file names, id and submission columns) blocks differ.

| Folder | Task | Exercises |
| --- | --- | --- |
| `spaceship-titanic` | binary, small | full flow in about a minute |
| `home-credit-default-risk` | binary, credit scoring | data checks, LightGBM early stopping, Optuna tuning |
| `house-prices` | regression | log1p target transform, k-fold CV, many categorical and missing columns |
| `forest-cover-type` | multiclass | multiclass metrics and predictions |

Flow: install `caketool==<pre-release>` → `run_training_pipeline` (checks, split, train,
evaluate, track under `/kaggle/working/.caketool`, register, promote to `@prod` behind
the gate) → `Predictor.from_registry` (schema-checked) → `submission.csv` →
`DriftDetector` (test set vs training reference) → `reproduce_run` (metrics must match).

Push and run (needs the Kaggle CLI and the competition rules accepted):

```bash
kaggle kernels push -p examples/kaggle/spaceship-titanic
kaggle kernels status khoidd/caketool-spaceship-titanic
kaggle kernels output khoidd/caketool-spaceship-titanic -p /tmp/out
```

Friction found while running them is filed as GitHub issues labelled `dogfood`.
