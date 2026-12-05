from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from caketool.core import ConfigError, SchemaError
from caketool.monitoring import (
    CategoricalProfile,
    DriftDetector,
    DriftThresholds,
    NumericProfile,
    ReferenceProfile,
    evaluate_predictions,
    join_ground_truth,
    js_divergence,
    ks_from_quantiles,
    performance_over_time,
    psi,
)
from caketool.monitoring.reference import QUANTILES
from caketool.serving import ModelBundle, PredictionLog, Predictor


def frame(n=2000, seed=0, shift=0.0, scale=1.0, cat_p=(0.5, 0.3, 0.2), missing=0.0):
    rng = np.random.default_rng(seed)
    num = rng.normal(shift, scale, size=n)
    num[rng.random(n) < missing] = np.nan
    return pd.DataFrame(
        {
            "num": num,
            "int": rng.integers(0, 5, size=n),
            "flag": rng.random(n) < 0.3,
            "cat": rng.choice(["a", "b", "c"], size=n, p=list(cat_p)),
            "when": pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 100, size=n), unit="D"),
        }
    )


class TestStatistics:
    def test_psi_and_js(self):
        p = np.array([0.5, 0.3, 0.2])
        assert psi(p, p) == pytest.approx(0, abs=1e-12) and js_divergence(p, p) == pytest.approx(0, abs=1e-12)
        q = np.array([0.2, 0.3, 0.5])
        assert psi(p, q) > 0.25 and 0 < js_divergence(p, q) < 1
        assert psi(p, q * 1000) == pytest.approx(psi(p, q))  # counts or shares
        assert psi(np.array([1.0, 0]), np.array([0, 1.0])) > 5  # disjoint stays finite

    def test_ks_matches_scipy(self):
        from scipy import stats

        rng = np.random.default_rng(0)
        ref = rng.normal(size=5000)
        q = np.quantile(ref, QUANTILES)
        for cur in (rng.normal(size=3000), rng.normal(0.3, size=3000), rng.normal(0, 2, size=3000)):
            assert ks_from_quantiles(q, cur) == pytest.approx(stats.ks_2samp(ref, cur).statistic, abs=0.01)
        const = np.quantile(np.zeros(10), QUANTILES)
        assert ks_from_quantiles(const, np.zeros(5)) == 0 and ks_from_quantiles(const, np.ones(5)) == 1
        assert ks_from_quantiles([], np.ones(3)) is None and ks_from_quantiles(q, np.array([np.nan])) is None


class TestReference:
    def test_profiles(self):
        df = frame(missing=0.1)
        ref = ReferenceProfile.from_frame(df, scores=np.linspace(0, 1, len(df)))
        num = ref.features["num"]
        assert isinstance(num, NumericProfile) and len(num.edges) == 9 and len(num.proportions) == 11
        assert num.missing_rate == pytest.approx(0.1, abs=0.02) and num.proportions[-1] == pytest.approx(
            num.missing_rate
        )
        assert sum(num.proportions) == pytest.approx(1) and len(num.quantiles) == 101
        assert isinstance(ref.features["int"], NumericProfile) and len(ref.features["int"].edges) <= 4
        assert isinstance(ref.features["flag"], NumericProfile)
        assert isinstance(ref.features["when"], NumericProfile)
        cat = ref.features["cat"]
        assert isinstance(cat, CategoricalProfile) and cat.categories == ["a", "b", "c"] and len(cat.proportions) == 5
        assert ref.prediction is not None and ref.n_rows == len(df)
        again = ReferenceProfile.from_dict(ref.model_dump(mode="json"))
        assert again == ref

    def test_edge_cases(self):
        df = pd.DataFrame({"const": [1.0] * 10, "empty": [np.nan] * 10, "s": [f"id{i}" for i in range(10)]})
        ref = ReferenceProfile.from_frame(df, max_categories=3)
        assert ref.features["const"].edges == [] and ref.features["empty"].missing_rate == 1
        s = ref.features["s"]
        assert len(s.categories) == 3 and s.proportions[3] == pytest.approx(0.7)  # other bucket
        with pytest.raises(SchemaError):
            ReferenceProfile.from_frame(df, bins=1)


class TestDrift:
    def test_no_drift_on_same_distribution(self):
        detector = DriftDetector().fit(frame(seed=0), scores=np.random.default_rng(0).random(2000))
        report = detector.detect(frame(seed=1), scores=np.random.default_rng(1).random(2000))
        assert report.status == "ok" and report.drifted == [] and report.warned == []
        assert "prediction=ok" in report.summary().splitlines()[0]  # #39
        assert all(f.psi < 0.05 for f in report.features) and report.prediction.status == "ok"

    def test_detects_shifts(self):
        detector = DriftDetector().fit(frame(seed=0))
        current = frame(seed=1, shift=1.0, cat_p=(0.1, 0.2, 0.7))
        current["when"] = current["when"] + pd.Timedelta(days=365)
        report = detector.detect(current)
        assert set(report.drifted) == {"num", "cat", "when"} and report.status == "drift"
        num = next(f for f in report.features if f.feature == "num")
        assert num.ks > 0.3 and num.chi2_pvalue < 1e-6
        df = report.to_frame()
        assert df["status"].iloc[0] == "drift" and len(df) == 5
        assert "DRIFT" in report.summary() and report.metrics()["drift.n_drift"] == 3

    def test_missing_rate_shift_and_missing_column(self):
        detector = DriftDetector().fit(frame(seed=0))
        report = detector.detect(frame(seed=1, missing=0.5).drop(columns=["int"]))
        status = {f.feature: f.status for f in report.features}
        assert status["num"] == "drift" and status["int"] == "missing" and report.missing == ["int"]
        assert report.status == "missing"
        with pytest.raises(SchemaError, match="None of the reference"):
            detector.detect(pd.DataFrame({"x": [1]}))
        with pytest.raises(SchemaError, match="not fitted"):
            DriftDetector().detect(frame())

    def test_thresholds(self):
        detector = DriftDetector(DriftThresholds(metric="ks", warn=0.05, drift=0.5)).fit(frame(seed=0))
        report = detector.detect(frame(seed=1, shift=0.3))
        num = next(f for f in report.features if f.feature == "num")
        assert num.metric == "ks" and num.status == "warn"
        cat = next(f for f in report.features if f.feature == "cat")
        assert cat.metric == "psi"  # KS does not apply to categorical features
        assert DriftThresholds(metric="js").drift == 0.1
        with pytest.raises(ValueError):
            DriftThresholds(warn=0.3, drift=0.1)

    def test_report_log(self, tmp_path):
        from caketool.tracking import LocalTracker, start_run

        report = DriftDetector().fit(frame(seed=0)).detect(frame(seed=1, shift=1.0))
        tracker = LocalTracker(tmp_path)
        with start_run(tracker=tracker, experiment="monitor") as run:
            report.log(run)
        info = tracker.get_run(run.run_id)
        assert info.metrics["drift.n_drift"] == 1 and "drift.psi.num" in info.metrics
        assert "drift.json" in tracker.list_artifacts(run.run_id)


class TestWithModel:
    def test_reference_travels_with_version(self, registered):
        registry, result, df = registered
        bundle = ModelBundle.from_registry("churn@prod", registry)
        assert bundle.reference is not None
        ref = ReferenceProfile.from_dict(bundle.reference)
        assert set(ref.features) == {"a", "b", "c"} and ref.prediction is not None

    def test_drift_from_prediction_log(self, registered, tmp_path):
        registry, _, df = registered
        predictor = Predictor.from_registry("churn@prod", registry)
        detector = DriftDetector.from_bundle(predictor.bundle)
        assert detector.model_ == "churn:1"
        log = PredictionLog(tmp_path / "log")
        predictor.predict_batch(df, id_columns=["id"], log=log)
        assert detector.detect_log(log.read()).status in ("ok", "warn")
        shifted = df.assign(a=df["a"] + 3)
        predictor.predict_batch(shifted, id_columns=["id"], log=PredictionLog(tmp_path / "shifted"))
        report = detector.detect_log(PredictionLog(tmp_path / "shifted").read())
        assert "a" in report.drifted and report.prediction is not None and report.prediction.status == "drift"
        assert report.model == "churn:1"

    def test_bundle_without_reference(self, registered):
        registry, _, _ = registered
        bundle = ModelBundle.from_registry("churn", registry)
        bundle.reference = None
        with pytest.raises(SchemaError, match="no reference profile"):
            DriftDetector.from_bundle(bundle)


def logged(n=6, start="2024-01-01"):
    t0 = pd.Timestamp(start, tz="UTC")
    return pd.DataFrame(
        {
            "id": np.arange(n),
            "prediction": ["yes", "no"] * (n // 2),
            "score": np.linspace(0.9, 0.1, n),
            "_predicted_at": [t0 + pd.Timedelta(days=3 * i) for i in range(n)],
        }
    )


class TestPerformance:
    def test_join_keeps_latest_prediction_before_outcome(self):
        preds = logged()
        rescored = preds.iloc[[0]].assign(score=0.2, _predicted_at=pd.Timestamp("2024-01-05", tz="UTC"))
        late = preds.iloc[[1]].assign(score=0.3, _predicted_at=pd.Timestamp("2024-03-01", tz="UTC"))
        all_preds = pd.concat([preds, rescored, late], ignore_index=True)
        truth = pd.DataFrame({"id": [0, 1, 9], "y": ["no", "yes", "no"], "seen": ["2024-01-10"] * 3})
        joined = join_ground_truth(all_preds, truth, on="id", target="y")
        assert joined.set_index("id")["score"].to_dict() == {0: 0.2, 1: 0.3}  # latest wins
        joined = join_ground_truth(all_preds, truth, on="id", target="y", truth_time_column="seen")
        assert joined.set_index("id")["score"].to_dict() == {0: 0.2, 1: pytest.approx(0.74)}  # not after outcome
        joined = join_ground_truth(
            all_preds, truth, on="id", target="y", truth_time_column="seen", max_delay=timedelta(days=2)
        )
        assert joined["id"].tolist() == []
        with pytest.raises(ConfigError):
            join_ground_truth(all_preds, truth, on="id", target="y", max_delay="1D")
        with pytest.raises(SchemaError, match="duplicate"):
            join_ground_truth(all_preds, pd.concat([truth, truth]), on="id", target="y")
        with pytest.raises(SchemaError, match="missing"):
            join_ground_truth(all_preds, truth, on="nope", target="y")

    def test_evaluate_predictions(self):
        df = logged().assign(_truth=["yes", "no", "yes", "no", "no", "yes"])
        m = evaluate_predictions(df, "binary", classes=["no", "yes"], metrics=["auc", "accuracy"])
        assert set(m) == {"auc", "accuracy"} and 0 <= m["auc"] <= 1
        assert evaluate_predictions(df, "binary", classes=["no", "yes"], metrics=["accuracy"], threshold=0.0)[
            "accuracy"
        ] == pytest.approx(0.5)
        with pytest.raises(SchemaError, match="not among"):
            evaluate_predictions(df.assign(_truth="maybe"), "binary", classes=["no", "yes"])
        with pytest.raises(ConfigError):
            evaluate_predictions(df, "binary")
        reg = pd.DataFrame({"prediction": [1.0, 2.0], "_truth": [1.0, 3.0]})
        assert evaluate_predictions(reg, "regression", metrics=["mae"])["mae"] == pytest.approx(0.5)
        multi = pd.DataFrame(
            {"proba_a": [0.8, 0.1], "proba_b": [0.1, 0.8], "proba_c": [0.1, 0.1], "_truth": ["a", "b"]}
        )
        assert evaluate_predictions(multi, "multiclass", classes=["a", "b", "c"], metrics=["accuracy"])["accuracy"] == 1
        assert evaluate_predictions(df.iloc[0:0], "binary", classes=["no", "yes"]) == {}

    def test_performance_over_time(self):
        preds = logged(n=8)
        truth = pd.DataFrame({"id": [0, 1, 2, 3], "y": ["yes", "no", "no", "no"]})
        perf = performance_over_time(
            preds, truth, on="id", target="y", task="binary", classes=["no", "yes"], freq="W", metrics=["accuracy"]
        )
        assert perf["n_predictions"].sum() == 8 and perf["n_labeled"].sum() == 4
        assert perf["coverage"].iloc[0] == 1 and perf["coverage"].iloc[-1] == 0
        assert np.isnan(perf["accuracy"].iloc[-1])

    def test_end_to_end_with_log(self, registered, tmp_path):
        registry, _, df = registered
        predictor = Predictor.from_registry("churn@prod", registry)
        log = PredictionLog(tmp_path / "log")
        for day in range(3):
            part = df.iloc[day * 100 : (day + 1) * 100]
            when = datetime(2024, 1, 1, tzinfo=timezone.utc) + timedelta(days=7 * day)
            log.write(predictor.bundle, part, predictor.predict_frame(part, id_columns=["id"]), predicted_at=when)
        perf = performance_over_time(
            log.read("churn"),
            df[["id", "y"]].iloc[:200],
            on="id",
            target="y",
            task="binary",
            classes=predictor.bundle.metadata.classes,
            threshold=predictor.threshold,
        )
        assert perf["n_predictions"].tolist() == [100, 100, 100] and perf["n_labeled"].tolist() == [100, 100, 0]
        assert perf["auc"].iloc[0] > 0.7


def test_small_batches_do_not_raise_false_alarms():
    """PSI on ~100 rows is inflated by sampling noise; the chi-square gate keeps it ok."""
    detector = DriftDetector().fit(frame(seed=0, n=2000))
    small = frame(seed=1, n=100)
    gated = detector.detect(small)
    assert gated.drifted == [] and gated.warned == []
    ungated = DriftDetector(DriftThresholds(alpha=None)).fit(frame(seed=0, n=2000)).detect(small)
    assert any(f.psi >= 0.1 for f in ungated.features)  # the noise the gate absorbs
    shifted = detector.detect(frame(seed=1, n=100, shift=1.5))
    assert "num" in shifted.drifted  # a real shift is still caught on a small batch
