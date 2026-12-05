import numpy as np
import pandas as pd
import pytest

from caketool.core import ConfigError, SchemaError, load_config
from caketool.core.config import ModelConfig
from caketool.data import DataSchema
from caketool.modeling import Trainer, build_model
from caketool.registry import get_registry, register_run
from caketool.serving import ModelBundle, PredictionLog, Predictor, create_app, records_to_frame
from caketool.tracking import get_tracker
from tests.test_adapters import make_data


def make_df(n=400, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "id": np.arange(n),
            "a": rng.normal(size=n),
            "b": rng.normal(size=n),
            "c": rng.choice(["x", "y", "z"], size=n),
        }
    )
    df["y"] = np.where(df["a"] + (df["c"] == "x") + rng.normal(scale=0.5, size=n) > 0.3, "yes", "no")
    return df


@pytest.fixture
def registered(tmp_path):
    """A model trained with threshold 0.3, registered as churn:1 and promoted to prod."""
    store = str(tmp_path / "store")
    cfg = load_config(
        {
            "name": "churn",
            "task": "binary",
            "data": {"target": "y", "id_columns": ["id"]},
            "evaluation": {"threshold": 0.3},
            "tracking": {"uri": store},
            "registry": {"uri": store},
        }
    )
    df = make_df()
    result = Trainer(cfg).fit(df)
    registry = get_registry(cfg)
    version = register_run(result.run_id, "churn", get_tracker(cfg), registry)
    registry.promote("churn", version.version, "prod")
    return registry, result, df


def bundle_for(task):
    X, y = make_data(task)
    model = build_model(ModelConfig(), task).fit(X, y)
    return ModelBundle.from_model(model, DataSchema.infer(X), name="m", version=1), X


class TestBundle:
    def test_from_registry(self, registered):
        registry, result, df = registered
        bundle = ModelBundle.from_registry("churn@prod", registry)
        meta = bundle.metadata
        assert bundle.ref == "churn:1" and meta.run_id == result.run_id and meta.task == "binary"
        assert meta.features == ["a", "b", "c"] and meta.classes == ["no", "yes"]
        assert meta.threshold == 0.3 and meta.metrics["test.auc"] == result.metrics["test.auc"]
        assert bundle.schema is not None and bundle.schema.names == ["a", "b", "c"]
        assert bundle.config_text and "threshold: 0.3" in bundle.config_text

    def test_registry_by_path(self, registered):
        registry, _, _ = registered
        assert ModelBundle.from_registry("churn:1", registry.root).ref == "churn:1"

    def test_export_roundtrip(self, registered, tmp_path):
        registry, _, df = registered
        bundle = ModelBundle.from_registry("churn", registry)
        out = bundle.export(tmp_path / "export")
        assert {"model", "schema.json", "bundle.json", "config.yaml"} <= {p.name for p in out.iterdir()}
        again = ModelBundle.load(out)
        assert again.metadata == bundle.metadata and again.schema == bundle.schema
        np.testing.assert_array_equal(
            again.model.predict_proba(df[["a", "b", "c"]]), bundle.model.predict_proba(df[["a", "b", "c"]])
        )
        with pytest.raises(FileExistsError):
            bundle.export(out)
        bundle.export(out, overwrite=True)

    def test_load_rejects_non_bundle(self, tmp_path):
        with pytest.raises(SchemaError, match="not a model bundle"):
            ModelBundle.load(tmp_path)

    def test_from_model(self):
        bundle, _ = bundle_for("multiclass")
        assert bundle.ref == "m:1" and bundle.metadata.classes == ["hi", "lo", "mid"]
        assert ModelBundle.from_model(bundle.model).ref == "unregistered"


class TestPredictor:
    def test_threshold_from_training_config(self, registered):
        registry, result, df = registered
        p = Predictor.from_registry("churn@prod", registry)
        assert p.threshold == 0.3
        proba = result.model.predict_proba(df[["a", "b", "c"]])[:, 1]
        np.testing.assert_array_equal(p.predict(df), np.where(proba >= 0.3, "yes", "no"))
        np.testing.assert_allclose(p.predict_score(df), proba)
        assert Predictor.from_registry("churn", registry, threshold=0.9).threshold == 0.9
        with pytest.raises(ConfigError):
            Predictor.from_registry("churn", registry, threshold=1.0)

    def test_predict_frame_binary(self, registered):
        registry, _, df = registered
        p = Predictor.from_registry("churn@prod", registry)
        out = p.predict_frame(df.iloc[10:20], id_columns=["id"])
        assert list(out.columns) == ["id", "prediction", "score", "proba_no", "proba_yes"]
        assert out["id"].tolist() == list(range(10, 20))
        np.testing.assert_allclose(out["proba_yes"], out["score"])
        assert list(p.predict_frame(df, output="label").columns) == ["prediction"]
        assert list(p.predict_frame(df, output="score").columns) == ["score"]
        assert list(p.predict_frame(df, output="proba").columns) == ["proba_no", "proba_yes"]
        with pytest.raises(ConfigError):
            p.predict_frame(df, output="nope")
        with pytest.raises(SchemaError, match="id column"):
            p.predict_frame(df, id_columns=["missing"])

    @pytest.mark.parametrize("task", ["multiclass", "regression"])
    def test_predict_frame_other_tasks(self, task):
        bundle, X = bundle_for(task)
        p = Predictor(bundle)
        out = p.predict_frame(X)
        if task == "regression":
            assert list(out.columns) == ["prediction"]
            np.testing.assert_allclose(out["prediction"], bundle.model.predict(X))
        else:
            assert list(out.columns) == ["prediction", "score", "proba_hi", "proba_lo", "proba_mid"]
            np.testing.assert_array_equal(out["prediction"], bundle.model.predict(X))

    def test_schema_errors_and_warnings(self, registered, caplog):
        registry, _, df = registered
        p = Predictor.from_registry("churn@prod", registry)
        with pytest.raises(SchemaError, match="b: missing column"):
            p.predict(df.drop(columns=["b"]))
        bad = df.copy()
        bad["a"] = "text"
        with pytest.raises(SchemaError, match="a:"):
            p.predict(bad)
        odd = df.head(5).copy()
        odd.loc[0, "c"] = "unseen"
        odd = odd[["b", "c", "a"]]  # column order does not matter
        assert len(p.predict(odd)) == 5
        assert p.last_report is not None and p.last_report.warnings
        assert "schema warning" in caplog.text
        with pytest.raises(SchemaError, match="strict"):
            Predictor.from_registry("churn@prod", registry, strict=True).predict(odd)
        with pytest.raises(SchemaError, match="DataFrame"):
            p.predict(odd.to_numpy())

    def test_without_schema_checks_columns(self):
        bundle, X = bundle_for("binary")
        bundle.schema = None
        p = Predictor(bundle)
        assert len(p.predict(X)) == len(X)
        with pytest.raises(SchemaError, match="missing column"):
            p.predict(X.drop(columns=["a"]))

    def test_empty_input(self, registered):
        registry, _, df = registered
        out = Predictor.from_registry("churn", registry).predict_frame(df.head(0), id_columns=["id"])
        assert len(out) == 0 and "proba_yes" in out.columns


class TestBatch:
    def test_dataframe_in_chunks_matches_single_pass(self, registered):
        registry, _, df = registered
        p = Predictor.from_registry("churn@prod", registry)
        chunked = p.predict_batch(df, id_columns=["id"], chunk_size=37)
        pd.testing.assert_frame_equal(chunked, p.predict_frame(df, id_columns=["id"]))
        with pytest.raises(ConfigError):
            p.predict_batch(df, chunk_size=0)

    @pytest.mark.parametrize("suffix", [".csv", ".parquet"])
    def test_files(self, registered, tmp_path, suffix):
        registry, _, df = registered
        src = tmp_path / f"in{suffix}"
        df.drop(columns=["y"]).to_csv(src, index=False) if suffix == ".csv" else df.drop(columns=["y"]).to_parquet(src)
        p = Predictor.from_registry("churn@prod", registry)
        out = p.predict_batch(src, tmp_path / f"out{suffix}", id_columns=["id"], chunk_size=150)
        got = pd.read_csv(out) if suffix == ".csv" else pd.read_parquet(out)
        expected = p.predict_frame(df, id_columns=["id"])
        assert got["id"].tolist() == expected["id"].tolist()
        np.testing.assert_allclose(got["score"], expected["score"])
        with pytest.raises(ConfigError, match="not found"):
            p.predict_batch(tmp_path / "missing.csv")

    def test_prediction_log(self, registered, tmp_path):
        registry, _, df = registered
        p = Predictor.from_registry("churn@prod", registry)
        log = PredictionLog(tmp_path / "preds")
        p.predict_batch(df, id_columns=["id"], chunk_size=150, log=log)
        assert len(log.files("churn", 1)) == 3 and log.files("other") == []
        logged = log.read("churn")
        assert len(logged) == len(df) and logged["_model"].unique().tolist() == ["churn:1"]
        assert {"id", "prediction", "score", "a", "b", "c", "_predicted_at"} <= set(logged.columns)
        assert str(logged["_predicted_at"].dt.tz) == "UTC"
        assert len(log.read(start="2000-01-01", end="2000-01-02")) == 0
        assert len(PredictionLog(tmp_path / "none").read()) == 0
        no_feat = PredictionLog(tmp_path / "nf", include_features=False)
        no_feat.write(p.bundle, df.head(3), p.predict_frame(df.head(3), id_columns=["id"]))
        assert "a" not in no_feat.read().columns
        with pytest.raises(ValueError, match="differ"):
            log.write(p.bundle, df.head(3), p.predict_frame(df.head(2)))


class TestOnline:
    @pytest.fixture
    def client(self, registered, tmp_path):
        from fastapi.testclient import TestClient

        registry, _, df = registered
        log = PredictionLog(tmp_path / "online")
        app = create_app(Predictor.from_registry("churn@prod", registry), log=log, max_records=50)
        return TestClient(app), df, log

    def test_health_and_metadata(self, client):
        c, _, _ = client
        assert c.get("/health").json() == {"status": "ok", "model": "churn:1"}
        meta = c.get("/metadata").json()
        assert meta["model"] == "churn:1" and meta["threshold"] == 0.3
        assert [col["name"] for col in meta["schema"]["columns"]] == ["a", "b", "c"]

    def test_predict(self, client, registered):
        c, df, log = client
        registry, _, _ = registered
        records = df.head(5).drop(columns=["y"]).to_dict(orient="records")
        r = c.post("/predict", json={"records": records, "id_columns": ["id"]})
        assert r.status_code == 200, r.text
        body = r.json()
        expected = Predictor.from_registry("churn@prod", registry).predict_frame(df.head(5), id_columns=["id"])
        assert body["model"] == "churn:1" and [p["id"] for p in body["predictions"]] == list(range(5))
        np.testing.assert_allclose([p["score"] for p in body["predictions"]], expected["score"])
        assert body["warnings"] == [] and len(log.read()) == 5
        r = c.post("/predict", json={"records": records, "output": "label"})
        assert set(r.json()["predictions"][0]) == {"prediction"}

    def test_predict_nulls_and_errors(self, client):
        c, df, _ = client
        rec = {"a": None, "b": 0.1, "c": "x"}
        r = c.post("/predict", json={"records": [rec]})
        assert r.status_code == 200, r.text and r.json()["warnings"]
        r = c.post("/predict", json={"records": [{"a": 1.0, "c": "x"}]})
        assert r.status_code == 422 and "b: missing column" in r.json()["detail"]
        assert c.post("/predict", json={"records": [{"a": "oops", "b": 1, "c": "x"}]}).status_code == 422
        assert c.post("/predict", json={"records": []}).status_code == 422
        assert c.post("/predict", json={"records": [rec], "output": "bad"}).status_code == 422
        assert c.post("/predict", json={"records": [rec] * 51}).status_code == 413

    def test_records_to_frame(self):
        schema = DataSchema.model_validate(
            {
                "columns": [
                    {"name": "n", "kind": "numeric", "dtype": "float64", "nullable": True},
                    {"name": "t", "kind": "datetime", "dtype": "datetime64[ns]", "nullable": False},
                    {"name": "s", "kind": "numeric", "dtype": "float64", "nullable": False},
                ]
            }
        )
        df = records_to_frame([{"n": None, "t": "2024-01-02T03:04:05", "s": "1.5"}], schema)
        assert df["n"].dtype == float and pd.api.types.is_datetime64_any_dtype(df["t"]) and df["s"].iloc[0] == 1.5
        df = records_to_frame([{"n": "abc", "t": "nope", "s": 1}], schema)
        assert df["n"].iloc[0] == "abc" and df["t"].iloc[0] == "nope"
        assert records_to_frame([{"x": 1}], None)["x"].iloc[0] == 1
