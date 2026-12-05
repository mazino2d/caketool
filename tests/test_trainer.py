import numpy as np
import pandas as pd
import pytest

from caketool.core import ConfigError, DataQualityError, load_config
from caketool.data import DataSchema
from caketool.modeling import ModelAdapter, Trainer
from caketool.tracking import LocalTracker


@pytest.fixture
def df():
    rng = np.random.default_rng(0)
    n = 600
    out = pd.DataFrame(
        {
            "id": np.arange(n),
            "a": rng.normal(size=n),
            "b": rng.normal(size=n),
            "c": rng.choice(["x", "y"], size=n),
            "t": pd.Timestamp("2024-01-01") + pd.to_timedelta(np.arange(n), unit="h"),
        }
    )
    out["y"] = (out["a"] + (out["c"] == "x") + rng.normal(scale=0.5, size=n) > 0.5).astype(int)
    return out


def cfg(tmp_path, **extra):
    base = {
        "name": "exp",
        "task": "binary",
        "data": {"target": "y", "id_columns": ["id"], "time_column": "t"},
        "split": {"valid_size": 0.2},
        "model": {"type": "lightgbm", "params": {"n_estimators": 50}, "early_stopping_rounds": 5},
        "tracking": {"uri": str(tmp_path / "store")},
    }
    for key, value in extra.items():
        base[key] = {**base.get(key, {}), **value} if isinstance(value, dict) else value
    return load_config(base)


class TestTrainer:
    def test_end_to_end(self, df, tmp_path):
        result = Trainer(cfg(tmp_path)).fit(df)
        assert result.metrics["test.auc"] > 0.75
        assert {"train.auc", "valid.auc", "test.auc"} <= set(result.metrics)
        assert result.features == ["a", "b", "c"]
        assert result.split.sizes == {"train": 360, "valid": 120, "test": 120}

        tracker = LocalTracker(tmp_path / "store")
        info = tracker.get_run(result.run_id)
        assert info.status == "finished" and info.tags["kind"] == "train"
        assert info.metrics["test.auc"] == result.metrics["test.auc"]
        assert info.params["split.fingerprint"] == result.split.fingerprint()
        assert "data.full.fingerprint" in info.params
        arts = set(tracker.list_artifacts(result.run_id))
        assert {
            "model/model.joblib",
            "model/adapter.json",
            "schema.json",
            "quality.json",
            "split.npz",
            "feature_importance.csv",
        } <= arts
        loaded = ModelAdapter.load(tracker.download_artifact(result.run_id, "model"))
        X = df[result.features]
        np.testing.assert_array_equal(loaded.predict_proba(X), result.model.predict_proba(X))
        schema = DataSchema.model_validate_json(tracker.download_artifact(result.run_id, "schema.json").read_text())
        assert schema == result.schema

    def test_reproducible(self, df, tmp_path):
        a = Trainer(cfg(tmp_path)).fit(df)
        b = Trainer(cfg(tmp_path)).fit(df)
        assert a.metrics == b.metrics
        assert a.split.fingerprint() == b.split.fingerprint()

    def test_loads_from_path(self, df, tmp_path):
        path = tmp_path / "d.csv"
        df.drop(columns="t").to_csv(path, index=False)
        c = load_config(
            {
                "name": "e",
                "task": "binary",
                "data": {"target": "y", "path": str(path), "id_columns": ["id"]},
                "tracking": {"uri": str(tmp_path / "s")},
            }
        )
        assert Trainer(c).fit().metrics["test.auc"] > 0.7

    def test_quality_failure_marks_run_failed(self, df, tmp_path):
        df.loc[1, "id"] = 0
        with pytest.raises(DataQualityError, match="duplicate ids"):
            Trainer(cfg(tmp_path)).fit(df)
        runs = LocalTracker(tmp_path / "store").search_runs()
        assert runs[0].status == "failed"
        assert "quality.json" in LocalTracker(tmp_path / "store").list_artifacts(runs[0].run_id)

    def test_fail_on_never(self, df, tmp_path):
        df["const"] = 1
        Trainer(cfg(tmp_path, data={"fail_on": "never"})).fit(df)
        with pytest.raises(DataQualityError):
            Trainer(cfg(tmp_path, data={"fail_on": "warn"})).fit(df)

    def test_time_split(self, df, tmp_path):
        result = Trainer(cfg(tmp_path, split={"method": "time"})).fit(df)
        assert not result.quality.errors
        assert result.split.test.min() > result.split.train.max()

    def test_kfold_cv_and_booster_rounds(self, df, tmp_path):
        result = Trainer(cfg(tmp_path, split={"method": "kfold", "valid_size": 0, "n_splits": 3})).fit(df)
        assert "cv.auc.mean" in result.cv_metrics and "cv.auc.std" in result.cv_metrics
        assert "valid.auc" not in result.metrics
        assert 1 <= result.params["n_estimators"] <= 50

    def test_regression_and_multiclass(self, df, tmp_path):
        reg = Trainer(cfg(tmp_path, task="regression", data={"target": "a"}, split={"method": "random"}))
        assert "test.rmse" in reg.fit(df.drop(columns="y")).metrics
        df["k"] = pd.cut(df["a"], 3, labels=["l", "m", "h"]).astype(str)
        multi = Trainer(cfg(tmp_path, task="multiclass", data={"target": "k", "drop_columns": ["a", "y"]}))
        assert "test.logloss_multi" in multi.fit(df).metrics


class TestTuning:
    def test_tunes_on_valid(self, df, tmp_path):
        c = cfg(
            tmp_path,
            tuning={
                "enabled": True,
                "n_trials": 3,
                "search_space": {"num_leaves": {"type": "int", "low": 4, "high": 16}},
            },
        )
        result = Trainer(c).fit(df)
        assert result.tuning is not None and result.tuning.n_trials == 3
        assert result.params["num_leaves"] == result.tuning.best_params["num_leaves"]
        tracker = LocalTracker(tmp_path / "store")
        trials = tracker.search_runs(parent_run_id=result.run_id)
        assert len(trials) == 3 and all(t.tags["kind"] == "tuning-trial" for t in trials)
        assert "tuning.json" in tracker.list_artifacts(result.run_id)
        again = Trainer(c).fit(df)
        assert again.tuning.best_params == result.tuning.best_params

    def test_tunes_on_folds(self, df, tmp_path):
        c = cfg(
            tmp_path,
            split={"method": "kfold", "valid_size": 0, "n_splits": 3},
            tuning={
                "enabled": True,
                "n_trials": 2,
                "search_space": {"max_depth": {"type": "int", "low": 2, "high": 4}},
            },
        )
        assert Trainer(c).fit(df).tuning.n_trials == 2

    def test_needs_validation_rows(self, df, tmp_path):
        c = cfg(
            tmp_path,
            split={"valid_size": 0},
            tuning={"enabled": True, "search_space": {"num_leaves": {"type": "int", "low": 4, "high": 8}}},
        )
        with pytest.raises(ConfigError, match="validation rows"):
            Trainer(c).fit(df)

    @pytest.mark.parametrize(
        "space",
        [
            {},
            {"x": {"type": "int", "low": 5, "high": 1}},
            {"x": {"type": "float", "low": 0, "high": 1, "log": True}},
            {"x": {"type": "categorical", "choices": []}},
            {"x": {"type": "weird"}},
            {"x": {"type": "int", "low": 1, "high": 2, "oops": 1}},
        ],
    )
    def test_bad_search_space(self, space):
        from caketool.modeling import validate_search_space

        with pytest.raises(ConfigError):
            validate_search_space(space)
