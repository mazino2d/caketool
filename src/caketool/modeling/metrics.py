"""Metrics registered under the ``metric`` plugin kind.

A metric is a `Metric`: a function ``fn(y_true, pred) -> float`` plus what it consumes
(``needs``: ``"score"`` positive-class probability, ``"proba"`` probability matrix,
``"label"`` predicted labels, ``"value"`` regression predictions), the tasks it applies
to, and whether higher is better.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from sklearn import metrics as skm

from caketool.core.config import Task
from caketool.core.errors import ConfigError
from caketool.core.registry import get_plugin, plugins

Needs = Literal["score", "proba", "label", "value"]


@dataclass(frozen=True)
class Metric:
    name: str
    fn: Callable[..., float]
    needs: Needs
    tasks: tuple[Task, ...]
    greater_is_better: bool = True

    def __call__(self, y_true: np.ndarray, pred: np.ndarray) -> float:
        return float(self.fn(y_true, pred))


def register_metric(
    name: str, needs: Needs, tasks: tuple[Task, ...], greater_is_better: bool = True
) -> Callable[[Callable[..., float]], Callable[..., float]]:
    """Register ``fn(y_true, pred) -> float`` as a metric."""

    def decorator(fn: Callable[..., float]) -> Callable[..., float]:
        plugins.register("metric", name, Metric(name, fn, needs, tasks, greater_is_better))
        return fn

    return decorator


def get_metric(name: str, task: Task) -> Metric:
    metric = get_plugin("metric", name)
    if task not in metric.tasks:
        raise ConfigError(f"Metric {name!r} does not apply to {task} tasks (only {', '.join(metric.tasks)})")
    return metric


DEFAULT_METRICS: dict[str, tuple[str, ...]] = {
    "binary": ("auc", "gini", "logloss", "brier", "ks", "accuracy", "f1", "precision", "recall"),
    "multiclass": ("accuracy", "f1_macro", "logloss_multi", "auc_ovr"),
    "regression": ("rmse", "mae", "r2"),
}
DEFAULT_PRIMARY: dict[str, str] = {"binary": "auc", "multiclass": "logloss_multi", "regression": "rmse"}

B: tuple[Task, ...] = ("binary",)
M: tuple[Task, ...] = ("multiclass",)
R: tuple[Task, ...] = ("regression",)


def _two_classes(y: np.ndarray) -> bool:
    return len(np.unique(y)) == 2


@register_metric("auc", "score", B)
def auc(y, s):
    return skm.roc_auc_score(y, s) if _two_classes(y) else float("nan")


@register_metric("gini", "score", B)
def gini(y, s):
    return 2 * auc(y, s) - 1


@register_metric("ks", "score", B)
def ks(y, s):
    if not _two_classes(y):
        return float("nan")
    fpr, tpr, _ = skm.roc_curve(y, s)
    return float(np.max(tpr - fpr))


@register_metric("logloss", "score", B, greater_is_better=False)
def logloss(y, s):
    return skm.log_loss(y, np.clip(s, 1e-15, 1 - 1e-15), labels=[0, 1])


@register_metric("brier", "score", B, greater_is_better=False)
def brier(y, s):
    return skm.brier_score_loss(y, s)


@register_metric("accuracy", "label", B + M)
def accuracy(y, p):
    return skm.accuracy_score(y, p)


@register_metric("f1", "label", B)
def f1(y, p):
    return skm.f1_score(y, p, zero_division=0)


@register_metric("precision", "label", B)
def precision(y, p):
    return skm.precision_score(y, p, zero_division=0)


@register_metric("recall", "label", B)
def recall(y, p):
    return skm.recall_score(y, p, zero_division=0)


@register_metric("f1_macro", "label", M)
def f1_macro(y, p):
    return skm.f1_score(y, p, average="macro", zero_division=0)


@register_metric("logloss_multi", "proba", M, greater_is_better=False)
def logloss_multi(y, proba):
    return skm.log_loss(y, np.clip(proba, 1e-15, 1), labels=np.arange(proba.shape[1]))


@register_metric("auc_ovr", "proba", M)
def auc_ovr(y, proba):
    if len(np.unique(y)) != proba.shape[1]:
        return float("nan")
    return skm.roc_auc_score(y, proba, multi_class="ovr", labels=np.arange(proba.shape[1]))


@register_metric("rmse", "value", R, greater_is_better=False)
def rmse(y, p):
    return float(np.sqrt(skm.mean_squared_error(y, p)))


@register_metric("mae", "value", R, greater_is_better=False)
def mae(y, p):
    return skm.mean_absolute_error(y, p)


@register_metric("r2", "value", R)
def r2(y, p):
    return skm.r2_score(y, p) if len(y) > 1 else float("nan")


@register_metric("rmsle", "value", R, greater_is_better=False)
def rmsle(y, p):
    """RMSE of ``log(1 + y)`` vs ``log(1 + p)``; NaN if any value is <= -1."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    if (y <= -1).any() or (p <= -1).any():
        return float("nan")
    return float(np.sqrt(np.mean((np.log1p(y) - np.log1p(p)) ** 2)))


@register_metric("mape", "value", R, greater_is_better=False)
def mape(y, p):
    return skm.mean_absolute_percentage_error(y, p)
