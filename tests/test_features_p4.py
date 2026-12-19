"""Target-based encoders, importance selection, feature report, and prediction with features."""

import numpy as np
import pandas as pd
import pytest

from caketool.core import ConfigError, EncoderConfig, SchemaError, load_config
from caketool.features.encoders import FeatureEncoders, WOEColumn
from caketool.modeling import Trainer
from caketool.pipelines import run_batch_inference, run_training_pipeline
from caketool.serving import ModelBundle, PredictionLog, Predictor
from caketool.tracking import LocalTracker


def _noise_category(n=3000, seed=0):
    """A high-cardinality category that is pure noise, plus one real signal."""
    rng = np.random.default_rng(seed)
    signal = rng.normal(size=n)
    y = (signal + rng.normal(size=n) > 0).astype(int)
    return pd.DataFrame({"noise_cat": rng.integers(0, n // 2, n).astype(str), "signal": signal, "y": y})


class TestEncoders:
    def test_woe_column(self):
        s = pd.Series([1.0, 2.0, 3.0, 4.0, np.nan, np.nan] * 20)
        y = np.array([0, 0, 1, 1, 1, 0] * 20)
        w = WOEColumn(bins=2).fit(s, y)
        out = w.transform(pd.Series([1.0, 4.0, np.nan, 99.0]))
        assert out[1] > 0 > out[0] and out[3] == out[1]  # 99 falls in the top bin
        assert w.iv_ > 0

    def test_target_and_woe_replace_columns(self):
        df = _noise_category(400)
        df["cat2"] = np.where(df["y"] == 1, "hi", "lo")
        X, y = df[["noise_cat", "cat2", "signal"]], df["y"].to_numpy()
        enc = FeatureEncoders(
            [
                EncoderConfig(type="target", columns=["noise_cat"]),
                EncoderConfig(type="woe", columns=["cat2"], keep_original=True),
            ],
            task="binary",
        )
        out = enc.fit_transform(X, y)
        assert list(out.columns) == ["cat2", "signal", "noise_cat_te", "cat2_woe"]
        assert enc.output_columns_ == {"noise_cat_te": "noise_cat", "cat2_woe": "cat2"}
        assert enc.iv_["cat2"] > 1
        new = enc.transform(pd.DataFrame({"noise_cat": ["unseen", None], "cat2": ["hi", None], "signal": [0.0, 1.0]}))
        assert new.shape == (2, 4) and np.isfinite(new["noise_cat_te"]).all()

    def test_errors(self):
        X = pd.DataFrame({"a": ["x", "y"] * 10})
        with pytest.raises(ConfigError, match="binary"):
            FeatureEncoders([EncoderConfig(type="woe", columns=["a"])], task="regression").fit_transform(
                X, np.arange(20)
            )
        with pytest.raises(SchemaError, match="not in the features"):
            FeatureEncoders([EncoderConfig(type="target", columns=["zz"])], task="binary").fit_transform(
                X, np.arange(20) % 2
            )
        with pytest.raises(ConfigError, match="twice"):
            FeatureEncoders(
                [EncoderConfig(type="target", columns=["a"]), EncoderConfig(type="woe", columns=["a"])], task="binary"
            ).fit_transform(X, np.arange(20) % 2)


def _train(df, features=None, selection=None, tmp_path=None, model=None, **extra):
    cfg = {
        "name": "p4",
        "task": "binary",
        "data": {"target": "y"},
        "model": model or {"type": "sklearn"},
    }
    if features is not None:
        cfg["features"] = features
    if selection is not None:
        cfg["selection"] = selection
    cfg.update(extra)
    tracker = LocalTracker(tmp_path / ".caketool")
    return Trainer(load_config(cfg), tracker=tracker).fit(df), tracker


class TestTargetLeakage:
    def test_out_of_fold_encoding_keeps_noise_at_chance(self, tmp_path):
        df = _noise_category()[["noise_cat", "y"]]
        result, _ = _train(df, {"encoders": [{"type": "target", "columns": ["noise_cat"]}]}, tmp_path=tmp_path)
        assert abs(result.metrics["test.auc"] - 0.5) < 0.06
        # In-sample encoding would let the model memorise the training target.
        assert result.metrics["train.auc"] < 0.7

    def test_encoders_travel_with_the_model(self, tmp_path):
        df = _noise_category(800)
        df["grade"] = np.where(df["signal"] > 0, "A", "B")
        result, tracker = _train(
            df.drop(columns="signal"),
            {"encoders": [{"type": "woe", "columns": ["grade"]}, {"type": "target", "columns": ["noise_cat"]}]},
            tmp_path=tmp_path,
        )
        assert result.metrics["test.auc"] > 0.7
        assert result.model.feature_names_ == ["noise_cat", "grade"]
        importance = result.model.feature_importance()
        assert importance is None or set(importance.index) <= {"noise_cat", "grade"}
        bundle = ModelBundle.from_model(result.model)
        scores = Predictor(bundle).predict_score(df.head(5))
        assert len(scores) == 5

    def test_selection_never_drops_encoder_columns(self, tmp_path):
        df = _noise_category(800)
        df.loc[df.index[:700], "noise_cat"] = None  # 87% missing: the missing step would drop it
        result, _ = _train(
            df,
            {"encoders": [{"type": "target", "columns": ["noise_cat"]}]},
            selection={"steps": [{"type": "missing", "max_rate": 0.5}]},
            tmp_path=tmp_path,
        )
        assert result.features == ["noise_cat", "signal"]

    def test_importance_selection_with_encoders(self, tmp_path):
        df = _noise_category(800)
        df["grade"] = np.where(df["signal"] > 0, "A", "B")
        result, _ = _train(
            df,
            {"encoders": [{"type": "target", "columns": ["noise_cat"]}, {"type": "woe", "columns": ["grade"]}]},
            selection={"steps": [{"type": "importance", "null_runs": 2}]},
            tmp_path=tmp_path,
            model={
                "type": "sklearn",
                "estimator": "sklearn.ensemble.RandomForestClassifier",
                "params": {"n_estimators": 30},
            },
        )
        assert {"noise_cat", "grade"} <= set(result.features)


class TestImportanceSelection:
    def test_null_importance_drops_noise(self, tmp_path):
        rng = np.random.default_rng(1)
        n = 1500
        signal = rng.normal(size=n)
        df = pd.DataFrame({f"noise{i}": rng.normal(size=n) for i in range(6)})
        df["signal"] = signal
        df["y"] = (signal + 0.3 * rng.normal(size=n) > 0).astype(int)
        sel = {"steps": [{"type": "importance", "null_runs": 4, "percentile": 90}]}
        result, tracker = _train(
            df,
            selection=sel,
            tmp_path=tmp_path,
            model={
                "type": "sklearn",
                "estimator": "sklearn.ensemble.RandomForestClassifier",
                "params": {"n_estimators": 60, "min_samples_leaf": 5},
            },
        )
        assert "signal" in result.features
        assert len(result.features) <= 3
        report = tracker.download_artifact(result.run_id, "feature_report.json", tmp_path / "r")
        import json

        rows = {r["name"]: r for r in json.loads(report.read_text())["features"]}
        assert rows["signal"]["kept"] and rows["signal"]["importance"] > 0
        assert any(not r["kept"] and r["step"] == "importance" for r in rows.values())

    def test_keep_top_and_needs_importance(self, tmp_path):
        rng = np.random.default_rng(2)
        df = pd.DataFrame({f"x{i}": rng.normal(size=300) for i in range(5)})
        df["y"] = (df["x0"] > 0).astype(int)
        result, _ = _train(
            df,
            selection={"steps": [{"type": "importance", "null_runs": 0, "keep_top": 2}]},
            tmp_path=tmp_path,
            model={
                "type": "sklearn",
                "estimator": "sklearn.ensemble.RandomForestClassifier",
                "params": {"n_estimators": 60, "min_samples_leaf": 5},
            },
        )
        assert len(result.features) == 2 and "x0" in result.features
        with pytest.raises(ConfigError, match="importance"):
            _train(
                df,
                selection={"steps": [{"type": "importance"}]},
                tmp_path=tmp_path,
                model={"type": "sklearn", "estimator": "sklearn.neighbors.KNeighborsClassifier"},
            )


# -- prediction with features -------------------------------------------------------------


def _multi_table(n=600, seed=0):
    rng = np.random.default_rng(seed)
    main = pd.DataFrame({"cid": np.arange(n), "x": rng.normal(size=n)})
    events = pd.DataFrame(
        {"cid": rng.integers(0, n, 5 * n), "t": rng.integers(-50, 0, 5 * n), "v": rng.normal(size=5 * n)}
    )
    total = events.groupby("cid")["v"].sum().reindex(main["cid"]).fillna(0).to_numpy()
    main["y"] = (total + main["x"] + rng.normal(size=n) > 0).astype(int)
    return main, events


def _fe_config(tmp_path, ev_path):
    return {
        "name": "fe",
        "task": "binary",
        "data": {"target": "y", "id_columns": ["cid"]},
        "model": {"type": "sklearn"},
        "tracking": {"uri": str(tmp_path / ".caketool")},
        "registry": {"uri": str(tmp_path / ".caketool")},
        "features": {
            "as_of": {"value": 0},
            "tables": {"ev": {"source": {"uri": str(ev_path)}, "key": "cid", "time_column": "t"}},
            "aggregations": [{"table": "ev", "columns": ["v"], "funcs": ["sum", "count"]}],
            "derived": [{"name": "v_per_x", "expr": "ev_v_sum / x"}],
        },
    }


class TestPredictWithFeatures:
    @pytest.fixture
    def trained(self, tmp_path):
        main, events = _multi_table()
        ev_path = tmp_path / "ev.csv"
        events.to_csv(ev_path, index=False)
        cfg = load_config(_fe_config(tmp_path, ev_path))
        result = run_training_pipeline(cfg, main, promote_to="prod")
        return result, main, events, tmp_path

    def test_predictor_builds_features_from_configured_sources(self, trained):
        result, main, events, tmp_path = trained
        assert result.metrics["test.auc"] > 0.75
        predictor = Predictor.from_registry("fe@prod", tmp_path / ".caketool")
        raw = main.drop(columns="y").head(50)
        scores = predictor.predict_score(raw)
        # Same as building the features yourself and passing the full frame.
        from caketool.features import build_features

        built = build_features(raw, predictor.bundle.config.features).frame
        np.testing.assert_allclose(predictor.predict_score(built), scores)

    def test_tables_override_and_batch_log(self, trained):
        result, main, events, tmp_path = trained
        predictor = Predictor.from_registry("fe@prod", tmp_path / ".caketool")
        raw = main.drop(columns="y")
        no_events = predictor.predict_frame(raw.head(20), id_columns=["cid"])
        with_empty = Predictor.from_registry("fe@prod", tmp_path / ".caketool", tables={"ev": events.head(0)})
        diff = with_empty.predict_frame(raw.head(20), id_columns=["cid"])
        assert not np.allclose(no_events["score"], diff["score"])
        log = PredictionLog(tmp_path / "log")
        run_batch_inference("fe@prod", raw, registry=tmp_path / ".caketool", log=log, chunk_size=200)
        logged = log.read("fe")
        assert "ev_v_sum" in logged.columns  # built features are logged for drift monitoring

    def test_partial_features_and_online_mode(self, trained):
        result, main, events, tmp_path = trained
        predictor = Predictor.from_registry("fe@prod", tmp_path / ".caketool", build_aggregates=False)
        raw = main.drop(columns="y").head(5)
        with pytest.raises(SchemaError, match="ev_v_sum"):
            predictor.predict_score(raw)
        from caketool.features import build_features

        built = build_features(raw, predictor.bundle.config.features).frame.drop(columns="v_per_x")
        assert len(predictor.predict_score(built)) == 5  # derived features are computed online
        with pytest.raises(SchemaError, match="some aggregate"):
            Predictor.from_registry("fe@prod", tmp_path / ".caketool").predict_score(built.drop(columns="ev_v_count"))


def test_cli_predict_with_tables(tmp_path):
    from typer.testing import CliRunner

    from caketool.cli import app

    main, events = _multi_table()
    ev_path = tmp_path / "ev.csv"
    events.to_csv(ev_path, index=False)
    run_training_pipeline(load_config(_fe_config(tmp_path, ev_path)), main, promote_to="prod")
    raw = tmp_path / "raw.csv"
    main.drop(columns="y").head(30).to_csv(raw, index=False)
    empty = tmp_path / "empty.csv"
    events.head(0).to_csv(empty, index=False)
    runner = CliRunner()
    base = ["predict", "fe@prod", "-i", str(raw), "--id", "cid", "--uri", str(tmp_path / ".caketool")]
    first = runner.invoke(app, [*base, "-o", str(tmp_path / "a.csv")])
    second = runner.invoke(app, [*base, "-o", str(tmp_path / "b.csv"), "--table", f"ev={empty}"])
    assert first.exit_code == 0, first.output
    assert second.exit_code == 0, second.output
    a, b = pd.read_csv(tmp_path / "a.csv"), pd.read_csv(tmp_path / "b.csv")
    assert len(a) == 30 and not np.allclose(a["score"], b["score"])
    bad = runner.invoke(app, [*base, "-o", str(tmp_path / "c.csv"), "--table", "nope"])
    assert bad.exit_code == 1 and "name=path" in bad.output
