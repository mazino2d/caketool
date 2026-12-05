"""Evaluate a fitted adapter on one or more datasets with the configured metrics."""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from caketool.core.config import EvaluationConfig, Task
from caketool.core.errors import ConfigError

from .adapters import ModelAdapter
from .metrics import DEFAULT_METRICS, DEFAULT_PRIMARY, Metric, get_metric


def resolve_metrics(task: Task, config: EvaluationConfig | None = None) -> list[Metric]:
    """Metrics from the config (or the task defaults), primary metric included."""
    config = config or EvaluationConfig()
    names = list(config.metrics) if config.metrics is not None else list(DEFAULT_METRICS[task])
    primary = primary_metric_name(task, config)
    if primary not in names:
        names.insert(0, primary)
    return [get_metric(n, task) for n in dict.fromkeys(names)]


def primary_metric_name(task: Task, config: EvaluationConfig | None = None) -> str:
    config = config or EvaluationConfig()
    return config.primary_metric or DEFAULT_PRIMARY[task]


def primary_metric(task: Task, config: EvaluationConfig | None = None) -> Metric:
    return get_metric(primary_metric_name(task, config), task)


class Evaluator:
    """Compute metrics for a task.

    Parameters
    ----------
    task : {"binary", "multiclass", "regression"}
    config : EvaluationConfig, optional
    """

    def __init__(self, task: Task, config: EvaluationConfig | None = None) -> None:
        self.task = task
        self.config = config or EvaluationConfig()
        self.metrics = resolve_metrics(task, self.config)
        self.primary = primary_metric(task, self.config)

    def evaluate(self, model: ModelAdapter, X: pd.DataFrame, y: pd.Series | np.ndarray) -> dict[str, float]:
        """Metric name → value on ``(X, y)``."""
        if len(X) == 0:
            raise ConfigError("Cannot evaluate on zero rows")
        y = np.asarray(y)
        cache: dict[str, np.ndarray] = {}
        if model.is_classifier:
            assert model.label_encoder_ is not None
            unseen = set(np.unique(y)) - set(model.label_encoder_.classes_)
            if unseen:
                raise ConfigError(f"Evaluation labels not seen in training: {sorted(map(str, unseen))}")
            y_enc = model.label_encoder_.transform(y)
            proba = model.predict_proba(X)
            cache["proba"] = proba
            if self.task == "binary":
                cache["score"] = proba[:, 1]
                cache["label"] = (proba[:, 1] >= self.config.threshold).astype(int)
            else:
                cache["label"] = proba.argmax(axis=1)
            target = y_enc
        else:
            cache["value"] = model.predict(X)
            target = y.astype(float)
        return {m.name: m(target, cache[m.needs]) for m in self.metrics}

    def evaluate_parts(self, model: ModelAdapter, parts: dict[str, tuple[pd.DataFrame, pd.Series]]) -> dict[str, float]:
        """``"<part>.<metric>"`` → value for every part (e.g. train/valid/test)."""
        out = {}
        for part, (X, y) in parts.items():
            if len(X):
                out.update({f"{part}.{k}": v for k, v in self.evaluate(model, X, y).items()})
        return out

    def better(self, a: float, b: float) -> bool:
        """Whether primary-metric value ``a`` beats ``b`` (NaN never wins)."""
        if np.isnan(a):
            return False
        if np.isnan(b):
            return True
        return a > b if self.primary.greater_is_better else a < b


def aggregate_folds(fold_metrics: Sequence[dict[str, float]]) -> dict[str, float]:
    """Mean and std over folds: ``cv.<metric>.mean`` / ``cv.<metric>.std``."""
    out = {}
    for key in fold_metrics[0]:
        values = np.array([m[key] for m in fold_metrics], dtype=float)
        out[f"cv.{key}.mean"] = float(np.nanmean(values)) if not np.isnan(values).all() else float("nan")
        out[f"cv.{key}.std"] = float(np.nanstd(values)) if not np.isnan(values).all() else float("nan")
    return out
