import math

import numpy as np
import pytest

from caketool.core import ConfigError, EvaluationConfig, ModelConfig
from caketool.modeling import Evaluator, aggregate_folds, build_model, get_metric, resolve_metrics
from caketool.modeling.metrics import auc, gini, ks, rmse
from tests.test_adapters import make_data


class TestMetrics:
    def test_values(self):
        y = np.array([0, 0, 1, 1])
        s = np.array([0.1, 0.4, 0.35, 0.8])
        assert auc(y, s) == 0.75
        assert gini(y, s) == 0.5
        assert ks(y, s) == 0.5
        assert rmse(np.array([1.0, 2.0]), np.array([1.0, 4.0])) == pytest.approx(math.sqrt(2))

    def test_single_class_gives_nan(self):
        assert math.isnan(auc(np.array([1, 1]), np.array([0.2, 0.3])))

    def test_task_mismatch(self):
        with pytest.raises(ConfigError, match="does not apply"):
            get_metric("rmse", "binary")

    def test_resolve_adds_primary(self):
        names = [m.name for m in resolve_metrics("binary", EvaluationConfig(metrics=["f1"], primary_metric="ks"))]
        assert names == ["ks", "f1"]


class TestEvaluator:
    @pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
    def test_defaults(self, task):
        X, y = make_data(task)
        model = build_model(ModelConfig(), task).fit(X, y)
        out = Evaluator(task).evaluate(model, X, y)
        assert set(out) == set(m.name for m in resolve_metrics(task))
        assert all(isinstance(v, float) for v in out.values())

    def test_threshold(self):
        X, y = make_data("binary")
        model = build_model(ModelConfig(), "binary").fit(X, y)
        low = Evaluator("binary", EvaluationConfig(metrics=["recall"], threshold=0.01)).evaluate(model, X, y)
        assert low["recall"] == 1.0

    def test_parts_and_better(self):
        X, y = make_data("regression")
        model = build_model(ModelConfig(), "regression").fit(X, y)
        ev = Evaluator("regression")
        out = ev.evaluate_parts(model, {"train": (X, y), "test": (X.iloc[:0], y.iloc[:0])})
        assert "train.rmse" in out and not any(k.startswith("test.") for k in out)
        assert ev.better(1.0, 2.0) and not ev.better(float("nan"), 2.0) and ev.better(1.0, float("nan"))

    def test_unseen_label(self):
        X, y = make_data("binary")
        model = build_model(ModelConfig(), "binary").fit(X, y)
        with pytest.raises(ConfigError, match="not seen"):
            Evaluator("binary").evaluate(model, X, y.replace("yes", "maybe"))


def test_aggregate_folds():
    out = aggregate_folds([{"auc": 0.8}, {"auc": 0.6}, {"auc": float("nan")}])
    assert out["cv.auc.mean"] == pytest.approx(0.7) and out["cv.auc.std"] == pytest.approx(0.1)
