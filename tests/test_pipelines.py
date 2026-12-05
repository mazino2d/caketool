import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from caketool.cli import app
from caketool.core import ConfigError, load_config
from caketool.core.config import PromotionGate
from caketool.pipelines import (
    evaluate_model,
    promote_version,
    reproduce_run,
    run_batch_inference,
    run_monitoring,
    run_training_pipeline,
)
from caketool.registry import LocalRegistry
from caketool.serving import PredictionLog
from caketool.tracking import LocalTracker

runner = CliRunner()


def make_data(n=600, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"id": np.arange(n), "a": rng.normal(size=n), "b": rng.normal(size=n)})
    df["c"] = rng.choice(["x", "y", "z"], size=n)
    df["target"] = (df["a"] + (df["c"] == "x") + rng.normal(scale=0.5, size=n) > 0.3).astype(int)
    return df


@pytest.fixture
def project(tmp_path):
    """A data file and a config whose store lives in tmp_path."""
    df = make_data()
    (tmp_path / "data").mkdir()
    df.to_csv(tmp_path / "data" / "train.csv", index=False)
    df.drop(columns="target").to_csv(tmp_path / "data" / "new.csv", index=False)
    df.assign(a=df["a"] + 3).drop(columns="target").to_csv(tmp_path / "data" / "shifted.csv", index=False)
    store = str(tmp_path / "store")
    cfg = {
        "name": "churn",
        "task": "binary",
        "data": {"path": str(tmp_path / "data" / "train.csv"), "target": "target", "id_columns": ["id"]},
        "split": {"valid_size": 0.1},
        "tracking": {"uri": store},
        "registry": {"uri": store, "gate": {"min_value": 0.7}},
    }
    import yaml

    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))
    return tmp_path, store, df


class TestPipelines:
    def test_training_pipeline(self, project):
        path, store, _ = project
        result = run_training_pipeline(path / "config.yaml", promote_to="prod")
        assert result.version.ref == "churn:1" and result.promotion.promoted
        assert result.metrics["test.auc"] > 0.8
        again = run_training_pipeline(path / "config.yaml", overrides=["seed=1"], promote_to="prod")
        # Must beat the current holder: a different seed rarely scores exactly higher, check consistency.
        assert again.promotion.promoted == (again.metrics["test.auc"] > result.metrics["test.auc"])
        only_train = run_training_pipeline(path / "config.yaml", register=False)
        assert only_train.version is None and len(LocalRegistry(store).list_versions("churn")) == 2

    def test_training_pipeline_gate_and_errors(self, project):
        path, _, _ = project
        cfg = load_config(path / "config.yaml")
        result = run_training_pipeline(cfg, promote_to="prod", gate=PromotionGate(min_value=0.999))
        assert not result.promotion.promoted and result.promotion.reasons
        with pytest.raises(ConfigError, match="overrides"):
            run_training_pipeline(cfg, overrides=["seed=1"])
        with pytest.raises(ConfigError, match="register"):
            run_training_pipeline(cfg, register=False, promote_to="prod")

    def test_reproduce(self, project):
        path, store, df = project
        result = run_training_pipeline(path / "config.yaml")
        rep = reproduce_run(result.run_id, uri=store)
        assert rep.identical and rep.data_fingerprint_match and rep.differences == {}
        assert LocalTracker(store).get_run(rep.new_run_id).tags["reproduces"] == result.run_id
        changed = reproduce_run(result.run_id, df=df.iloc[:-50], uri=store)
        assert changed.data_fingerprint_match is False and not changed.identical
        assert any("fingerprint" in w for w in changed.warnings)
        run_id = LocalTracker(store).create_run("bare")
        with pytest.raises(ConfigError, match="config.yaml"):
            reproduce_run(run_id, uri=store)

    def test_evaluate_inference_monitoring(self, project):
        path, store, df = project
        run_training_pipeline(path / "config.yaml", promote_to="prod")
        metrics = evaluate_model("churn@prod", path / "data" / "train.csv", registry=store)
        assert metrics["auc"] > 0.8
        assert set(evaluate_model("churn", df, registry=store, metrics=["auc"])) == {"auc"}
        with pytest.raises(ConfigError, match="target"):
            evaluate_model("churn", df.drop(columns="target"), registry=store)

        log = PredictionLog(path / "log")
        out = run_batch_inference(
            "churn@prod", path / "data" / "new.csv", path / "pred.csv", registry=store, id_columns=["id"], log=log
        )
        assert len(pd.read_csv(out)) == len(df) and len(log.read()) == len(df)

        tracker = LocalTracker(store)
        report = run_monitoring("churn@prod", path / "data" / "shifted.csv", registry=store, tracker=tracker)
        assert "a" in report.drifted and report.prediction.status == "drift"
        monitor = tracker.search_runs(experiment="monitor-churn")[0]
        assert monitor.tags["drift.status"] == "drift" and monitor.metrics["drift.n_drift"] >= 1
        from_log = run_monitoring("churn@prod", registry=store, log=log)
        assert from_log.status in ("ok", "warn")
        with pytest.raises(ConfigError, match="No logged"):
            run_monitoring("churn@prod", registry=store, log=log, start="2100-01-01")
        with pytest.raises(ConfigError, match="current data or a prediction log"):
            run_monitoring("churn@prod", registry=store)

    def test_promote_version(self, project):
        path, store, _ = project
        run_training_pipeline(path / "config.yaml")
        assert promote_version("churn", 1, "staging", registry=store).promoted
        assert LocalRegistry(store).resolve("churn@staging").version == 1


class TestCli:
    def invoke(self, *args):
        return runner.invoke(app, [str(a) for a in args])

    def test_init(self, tmp_path):
        target = tmp_path / "cfg" / "config.yaml"
        r = self.invoke("init", target, "--name", "churn", "--task", "regression", "--target", "y")
        assert r.exit_code == 0, r.output
        cfg = load_config(target)
        assert cfg.name == "churn" and cfg.task == "regression" and cfg.data.target == "y"
        assert self.invoke("init", target).exit_code == 1
        assert self.invoke("init", target, "--force").exit_code == 0
        assert self.invoke("init", tmp_path / "bad.yaml", "--task", "ranking").exit_code == 1

    def test_full_lifecycle(self, project):
        path, store, _ = project
        r = self.invoke("train", path / "config.yaml", "--promote", "prod")
        assert r.exit_code == 0, r.output
        assert "registered: churn:1" in r.output and "promoted: churn:1 -> @prod" in r.output
        run_id = r.output.split("run: ")[1].split()[0]

        r = self.invoke("runs", "list", "--uri", store, "-m", "test.auc")
        assert r.exit_code == 0 and run_id in r.output and "test.auc" in r.output
        r = self.invoke("runs", "show", run_id, "--uri", store)
        assert r.exit_code == 0 and "config_hash" in r.output and "model/model.joblib" in r.output
        r = self.invoke("models", "list", "--uri", store)
        assert r.exit_code == 0 and "@prod=v1" in r.output
        r = self.invoke("models", "show", "churn", "--uri", store)
        assert r.exit_code == 0 and "test.auc" in r.output

        r = self.invoke("reproduce", run_id, "--uri", store)
        assert r.exit_code == 0 and "identical" in r.output, r.output

        r = self.invoke("train", path / "config.yaml", "-s", "seed=5", "--no-register")
        assert r.exit_code == 0 and "registered" not in r.output
        run2 = r.output.split("run: ")[1].split()[0]
        r = self.invoke("runs", "compare", run_id, run2, "--uri", store)
        assert r.exit_code == 0 and "config.seed" in r.output

        r = self.invoke("register", run2, "--name", "churn", "--uri", store)
        assert r.exit_code == 0 and "churn:2" in r.output
        r = self.invoke("promote", "churn", 2, "--min-value", 0.999, "--uri", store)
        assert r.exit_code == 1 and "rejected" in r.output
        r = self.invoke("promote", "churn", 2, "--no-gate", "--alias", "staging", "--uri", store)
        assert r.exit_code == 0 and "@staging" in r.output

        out = path / "out" / "pred.parquet"
        r = self.invoke(
            "predict", "churn@prod", "-i", path / "data" / "new.csv", "-o", out, "--id", "id",
            "--log-dir", path / "log", "--uri", store,
        )  # fmt: skip
        assert r.exit_code == 0, r.output
        assert list(pd.read_parquet(out).columns[:3]) == ["id", "prediction", "score"]

        r = self.invoke("eval", "churn@prod", "-d", path / "data" / "train.csv", "--uri", store)
        assert r.exit_code == 0 and "auc" in r.output

        r = self.invoke(
            "drift", "churn@prod", "-c", path / "data" / "shifted.csv", "--fail-on", "drift", "--uri", store
        )
        assert r.exit_code == 2 and "DRIFT a" in r.output
        r = self.invoke("drift", "churn@prod", "--log-dir", path / "log", "--json", "--no-track", "--uri", store)
        assert r.exit_code == 0 and '"features"' in r.output

    def test_errors(self, project):
        path, store, _ = project
        r = self.invoke("predict", "nope@prod", "-i", path / "data" / "new.csv", "-o", path / "x.csv", "--uri", store)
        assert r.exit_code == 1 and "nope" in r.output and "Traceback" not in r.output
        assert self.invoke("drift", "nope", "--uri", store).exit_code == 1
        assert self.invoke("drift", "m", "--fail-on", "bad", "--uri", store).exit_code == 1
        assert self.invoke("reproduce", "missing-run", "--uri", store).exit_code == 1
        assert self.invoke("models", "show", "nope", "--uri", store).exit_code == 1
        assert "(none)" in self.invoke("runs", "list", "--uri", store).output
