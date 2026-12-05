"""The whole caketool lifecycle in one script, on scikit-learn's breast cancer data.

Run from this folder (writes ``data/`` and ``.caketool/`` next to it)::

    python run.py

The same steps from the shell: see ``README.md`` in this folder.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

import caketool
from caketool.monitoring import performance_over_time
from caketool.pipelines import reproduce_run, run_monitoring
from caketool.serving import PredictionLog
from caketool.tracking import get_tracker

HERE = Path(__file__).parent


def prepare_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Training file plus a later 'production' batch whose labels arrive afterwards."""
    raw = load_breast_cancer(as_frame=True)
    df = raw.data.rename(columns=lambda c: c.replace(" ", "_"))
    df.insert(0, "patient_id", np.arange(len(df)))
    df["malignant"] = (raw.target == 0).astype(int)
    df = df.sample(frac=1.0, random_state=0).reset_index(drop=True)
    train, production = df.iloc[:450], df.iloc[450:]
    (HERE / "data").mkdir(exist_ok=True)
    train.to_csv(HERE / "data" / "train.csv", index=False)
    return train, production


def main() -> None:
    train, production = prepare_data()
    cfg = caketool.load_config(HERE / "config.yaml")
    cfg.data.path = str(HERE / "data" / "train.csv")
    cfg.tracking.uri = cfg.registry.uri = str(HERE / ".caketool")

    # 1. Train: data checks, split, fit, evaluate, track, register, promote behind the gate.
    result = caketool.run_training_pipeline(cfg, promote_to="prod")
    print(f"run {result.run_id}: test AUC {result.metrics['test.auc']:.4f}")
    print(f"registered {result.version.ref}, promoted to @prod: {result.promotion.promoted}")

    # 2. Serve: the registered model, with its schema checked on every input.
    predictor = caketool.Predictor.from_registry("breast-cancer@prod", cfg.registry.uri)
    log = PredictionLog(HERE / ".caketool" / "predictions")
    features = production.drop(columns="malignant")
    scored = predictor.predict_batch(features, id_columns=["patient_id"], log=log)
    print(scored.head(3).to_string(index=False))

    # 3. Monitor: drift of the logged production inputs and scores vs the training reference.
    report = run_monitoring("breast-cancer@prod", registry=cfg.registry.uri, log=log, tracker=get_tracker(cfg))
    print(report.summary())

    # 4. Labels arrive later: join them to the logged predictions and measure performance.
    truth = production[["patient_id", "malignant"]]
    perf = performance_over_time(
        log.read("breast-cancer"),
        truth,
        on="patient_id",
        target="malignant",
        task="binary",
        classes=predictor.bundle.metadata.classes,
        threshold=predictor.threshold,
        metrics=["auc", "accuracy"],
    )
    print(perf.to_string(index=False))

    # 5. Reproduce: retrain from the run's stored config; the metrics must match exactly.
    rep = reproduce_run(result.run_id, tracker=get_tracker(cfg))
    print("reproduced identically:", rep.identical)


if __name__ == "__main__":
    main()
