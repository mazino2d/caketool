# Kaggle dogfood notebooks

Real competitions used to try each caketool pre-release end to end before the API is
frozen. Every `run.py` has the same generic runner; only its `CONFIG` (the caketool
experiment YAML) and `KAGGLE` (paths, id and submission columns) blocks differ.

| Folder | Task | Exercises |
|---|---|---|
| `spaceship-titanic` | binary, small | full flow in about a minute |
| `home-credit-default-risk` | binary, credit scoring | data checks, LightGBM early stopping, Optuna tuning |

Flow: install `caketool==<pre-release>` → `Trainer.fit` (checks, split, train, evaluate,
track under `/kaggle/working/.caketool`) → `register_run` → `promote` to `@prod` behind
the gate → schema check of the test file → `submission.csv`.

Push and run (needs the Kaggle CLI and an accepted competition):

```bash
kaggle kernels push -p examples/kaggle/spaceship-titanic
kaggle kernels status khoidd/caketool-spaceship-titanic
kaggle kernels output khoidd/caketool-spaceship-titanic -p /tmp/out
```

Friction found while running them is filed as GitHub issues labelled `dogfood`.
