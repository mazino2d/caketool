import sys

import numpy as np
import pandas as pd
import pytest

from caketool.core import ConfigError, ModelConfig, SchemaError
from caketool.modeling import ModelAdapter, build_model


def make_data(task, n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n), "c": rng.choice(["x", "y", "z"], size=n)})
    signal = X["a"] + (X["c"] == "x")
    if task == "binary":
        y = pd.Series(np.where(signal + rng.normal(scale=0.5, size=n) > 0.3, "yes", "no"))
    elif task == "multiclass":
        y = pd.Series(pd.cut(signal, 3, labels=["lo", "mid", "hi"]).astype(str))
    else:
        y = pd.Series(signal * 2 + rng.normal(scale=0.1, size=n))
    return X, y


MODELS = [
    {"type": "sklearn"},
    {"type": "sklearn", "estimator": "sklearn.linear_model.LogisticRegression"},
    {"type": "xgboost", "params": {"n_estimators": 20}},
    {"type": "lightgbm", "params": {"n_estimators": 20}},
]


@pytest.mark.parametrize("model", MODELS, ids=lambda m: m.get("estimator", m["type"]).split(".")[-1])
@pytest.mark.parametrize("task", ["binary", "multiclass"])
def test_classification(model, task):
    X, y = make_data(task)
    adapter = build_model(ModelConfig(**model), task, seed=1).fit(X, y)
    proba = adapter.predict_proba(X)
    assert proba.shape == (len(X), len(adapter.classes_))
    assert np.allclose(proba.sum(axis=1), 1)
    assert set(adapter.predict(X)) <= set(y)
    assert (adapter.predict(X) == y).mean() > 0.6
    assert adapter.predict_score(X).shape == (len(X),)


@pytest.mark.parametrize("model", ["sklearn", "xgboost", "lightgbm"])
def test_regression(model):
    X, y = make_data("regression")
    adapter = build_model(ModelConfig(type=model), "regression").fit(X, y)
    pred = adapter.predict(X)
    assert pred.dtype == float and np.corrcoef(pred, y)[0, 1] > 0.9
    with pytest.raises(ConfigError):
        adapter.predict_proba(X)


def test_binary_positive_class_is_second_sorted():
    X, y = make_data("binary")
    adapter = build_model(ModelConfig(), "binary").fit(X, y)
    assert list(adapter.classes_) == ["no", "yes"]
    score = adapter.predict_score(X)
    assert score[(y == "yes").to_numpy()].mean() > score[(y == "no").to_numpy()].mean()


@pytest.mark.parametrize("model", ["xgboost", "lightgbm"])
def test_early_stopping(model):
    X, y = make_data("binary", n=600)
    cfg = ModelConfig(type=model, early_stopping_rounds=5, params={"n_estimators": 500, "learning_rate": 0.3})
    adapter = build_model(cfg, "binary").fit(X[:400], y[:400], X[400:], y[400:])
    assert adapter.best_iteration_ is not None and adapter.best_iteration_ < 499


def test_xgboost_early_stopping_without_valid():
    X, y = make_data("binary")
    cfg = ModelConfig(type="xgboost", early_stopping_rounds=5, params={"n_estimators": 10})
    build_model(cfg, "binary").fit(X, y)


def test_reproducible():
    X, y = make_data("binary")
    cfg = ModelConfig(type="lightgbm", params={"n_estimators": 20, "subsample": 0.7, "subsample_freq": 1})
    a = build_model(cfg, "binary", seed=3).fit(X, y).predict_proba(X)
    b = build_model(cfg, "binary", seed=3).fit(X, y).predict_proba(X)
    np.testing.assert_array_equal(a, b)


def test_auto_preprocessing_choice():
    X, y = make_data("binary")
    linear = build_model(ModelConfig(estimator="sklearn.linear_model.LogisticRegression"), "binary").fit(X, y)
    assert linear.preprocessor_.categorical == "onehot" and linear.preprocessor_.impute
    tree = build_model(ModelConfig(), "binary").fit(X, y)
    assert tree.preprocessor_.categorical == "ordinal" and not tree.preprocessor_.impute


def test_linear_handles_nan():
    X, y = make_data("binary")
    X.loc[::5, "a"] = np.nan
    build_model(ModelConfig(estimator="sklearn.linear_model.LogisticRegression"), "binary").fit(X, y)


def test_feature_importance_grouped():
    X, y = make_data("binary")
    imp = build_model(ModelConfig(estimator="sklearn.linear_model.LogisticRegression"), "binary").fit(X, y)
    importance = imp.feature_importance()
    assert set(importance.index) == {"a", "b", "c"}
    assert importance.index[0] in ("a", "c")


def test_save_load(tmp_path):
    X, y = make_data("binary")
    adapter = build_model(ModelConfig(type="lightgbm", params={"n_estimators": 10}), "binary").fit(X, y)
    path = adapter.save(tmp_path / "m")
    assert (path / "adapter.json").exists()
    loaded = ModelAdapter.load(path)
    np.testing.assert_array_equal(loaded.predict_proba(X), adapter.predict_proba(X))
    assert loaded.feature_names_ == ["a", "b", "c"]


class TestErrors:
    def test_unknown_estimator(self):
        X, y = make_data("binary")
        with pytest.raises(ConfigError, match="Cannot import"):
            build_model(ModelConfig(estimator="sklearn.nope.Model"), "binary").fit(X, y)

    def test_bad_params(self):
        X, y = make_data("binary")
        with pytest.raises(ConfigError, match="Invalid params"):
            build_model(ModelConfig(params={"bogus": 1}), "binary").fit(X, y)

    def test_classifier_without_proba(self):
        X, y = make_data("binary")
        with pytest.raises(ConfigError, match="predict_proba"):
            build_model(ModelConfig(estimator="sklearn.svm.LinearSVC"), "binary").fit(X, y)

    def test_binary_with_three_classes(self):
        X, y = make_data("multiclass")
        with pytest.raises(SchemaError, match="exactly 2"):
            build_model(ModelConfig(), "binary").fit(X, y)

    def test_unseen_valid_label(self):
        X, y = make_data("binary")
        with pytest.raises(SchemaError, match="not seen"):
            build_model(ModelConfig(type="lightgbm"), "binary").fit(X, y, X, pd.Series(["maybe"] * len(y)))

    def test_not_fitted(self):
        X, _ = make_data("binary")
        with pytest.raises(SchemaError, match="not fitted"):
            build_model(ModelConfig(), "binary").predict(X)

    def test_empty(self):
        X, y = make_data("binary")
        with pytest.raises(SchemaError):
            build_model(ModelConfig(), "binary").fit(X.iloc[:0], y.iloc[:0])

    def test_missing_extra(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "xgboost", None)
        X, y = make_data("binary")
        with pytest.raises(ImportError, match=r"caketool\[xgboost\]"):
            build_model(ModelConfig(type="xgboost"), "binary").fit(X, y)


def test_lightgbm_predict_has_no_feature_name_warning():
    """Regression for #30: LightGBM < 4.7 warned at every predict on array input."""
    import warnings

    pytest.importorskip("lightgbm")
    X, y = make_data("binary")
    X["c"] = X["c"].replace({"x": "x{1}"})  # JSON characters LightGBM rejects in names
    model = build_model(ModelConfig(type="lightgbm", categorical="onehot", early_stopping_rounds=5), "binary")
    model.fit(X[:200], y[:200], X[200:], y[200:])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.predict_proba(X)
    assert set(model.feature_importance().index) == {"a", "b", "c"}


@pytest.mark.parametrize("model_type", ["sklearn", "lightgbm"])
def test_log1p_target_transform(model_type, tmp_path):
    """#38: fit on log1p(y), predict on the original scale."""
    if model_type == "lightgbm":
        pytest.importorskip("lightgbm")
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=500), "b": rng.normal(size=500)})
    y = np.exp(11 + 0.5 * X["a"] + rng.normal(scale=0.05, size=500))
    cfg = ModelConfig(type=model_type, target_transform="log1p", early_stopping_rounds=20)
    model = build_model(cfg, "regression").fit(X[:400], y[:400], X[400:], y[400:])
    pred = model.predict(X[400:])
    assert pred.min() > 1e3  # original scale, not log
    assert np.median(np.abs(np.log(pred) - np.log(y[400:]))) < 0.1
    loaded = ModelAdapter.load(model.save(tmp_path / "m"))
    np.testing.assert_allclose(loaded.predict(X[400:]), pred)
    import json

    assert json.loads((tmp_path / "m" / "adapter.json").read_text())["target_transform"] == "log1p"
    with pytest.raises(SchemaError, match="> -1"):
        build_model(cfg, "regression").fit(X, np.full(500, -2.0))


def test_target_transform_validation():
    from caketool.core import load_config

    with pytest.raises(ConfigError, match="regression"):
        build_model(ModelConfig(target_transform="log1p"), "binary")
    with pytest.raises(ConfigError, match="regression"):
        load_config({"name": "x", "task": "binary", "data": {"target": "y"}, "model": {"target_transform": "log1p"}})
    with pytest.raises(ConfigError):
        load_config({"name": "x", "task": "regression", "data": {"target": "y"}, "model": {"target_transform": "sqrt"}})


def test_rmsle_metric():
    from caketool.modeling import get_metric

    m = get_metric("rmsle", "regression")
    assert m(np.array([1.0, 2.0]), np.array([1.0, 2.0])) == 0 and not m.greater_is_better
    assert np.isclose(m(np.array([np.e - 1]), np.array([0.0])), 1.0)
    assert np.isnan(m(np.array([-2.0]), np.array([1.0])))
