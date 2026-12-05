"""MLflow end to end on a real local store; W&B against an in-memory fake module."""

import itertools
import shutil
import sys
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from caketool.core import PluginError, TrackingError, load_config
from caketool.core.registry import get_plugin
from caketool.tracking import start_run


def make_df(n=400, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"id": np.arange(n), "a": rng.normal(size=n), "b": rng.normal(size=n)})
    df["y"] = (df["a"] + rng.normal(scale=0.5, size=n) > 0).astype(int)
    return df


class TestPluginsResolve:
    def test_lazy_backends_registered(self):
        pytest.importorskip("mlflow")
        from caketool.registry.mlflow import MLflowRegistry
        from caketool.tracking.mlflow import MLflowTracker

        assert get_plugin("tracker", "mlflow") is MLflowTracker
        assert get_plugin("registry", "mlflow") is MLflowRegistry
        with pytest.raises(PluginError, match="Registered"):
            get_plugin("tracker", "nope")


class TestMLflowEndToEnd:
    @pytest.fixture
    def cfg(self, tmp_path):
        pytest.importorskip("mlflow")
        store = str(tmp_path / "mlstore")
        return load_config(
            {
                "name": "churn",
                "task": "binary",
                "data": {"target": "y", "id_columns": ["id"]},
                "tracking": {"backend": "mlflow", "uri": store},
                "registry": {"backend": "mlflow", "uri": store},
            }
        )

    def test_train_register_serve_reproduce(self, cfg):
        from caketool.pipelines import reproduce_run, run_training_pipeline
        from caketool.registry import get_registry
        from caketool.serving import Predictor
        from caketool.tracking import get_tracker

        df = make_df()
        result = run_training_pipeline(cfg, df, promote_to="prod")
        tracker = get_tracker(cfg)
        assert type(tracker).__name__ == "MLflowTracker"
        info = tracker.get_run(result.run_id)
        assert info.tags["config_hash"] == cfg.config_hash() and info.params["config.task"] == "binary"
        assert {"config.yaml", "schema.json", "reference.json", "model/model.joblib"} <= set(
            tracker.list_artifacts(result.run_id)
        )
        assert result.version.ref == "churn:1" and result.promotion.promoted

        registry = get_registry(cfg)
        assert registry.resolve("churn@prod").metrics["test.auc"] == result.metrics["test.auc"]
        predictor = Predictor.from_registry("churn@prod", registry)
        assert predictor.ref == "churn:1" and predictor.bundle.reference is not None
        np.testing.assert_allclose(predictor.predict_score(df), result.train.model.predict_score(df[["a", "b"]]))

        rep = reproduce_run(result.run_id, df=df, tracker=tracker)
        assert rep.identical, rep.differences

    def test_registry_cache_and_history(self, cfg, tmp_path):
        from caketool.core.config import ModelConfig
        from caketool.modeling import build_model
        from caketool.registry.mlflow import MLflowRegistry

        df = make_df()
        model_dir = build_model(ModelConfig(), "binary").fit(df[["a", "b"]], df["y"]).save(tmp_path / "m")
        reg = MLflowRegistry(cfg.registry.uri, cache_dir=tmp_path / "cache")
        reg.create_version("m", model_dir, metrics={"test.auc": 0.8}, primary_metric="test.auc")
        reg.set_alias("m", "prod", 1)
        shutil.rmtree(tmp_path / "cache")  # a fresh process: bundle is downloaded again
        other = MLflowRegistry(cfg.registry.uri, cache_dir=tmp_path / "cache2")
        assert other.get_alias("m", "prod").version == 1
        assert (Path(other.version_path("m", 1)) / "model" / "model.joblib").exists()
        reg.delete_alias("m", "prod")
        assert [e["action"] for e in other.alias_history("m")] == ["set", "delete"]


class FakeConfig(dict):
    def update(self, values, allow_val_change=False):
        for k, v in values.items():
            if k in self and self[k] != v and not allow_val_change:
                raise ValueError(f"config {k} changed")
        super().update(values)


class FakeFile:
    def __init__(self, name):
        self.name = name


class FakeArtifact:
    def __init__(self, name, type, metadata=None):
        self.name, self.type, self.metadata = name, type, metadata or {}
        self.entries = {}  # name -> source path

    def add_file(self, path, name):
        self.entries[name] = Path(path)

    def add_dir(self, path, name):
        for p in Path(path).rglob("*"):
            if p.is_file():
                self.entries[f"{name}/{p.relative_to(path).as_posix()}"] = p

    def finalize(self, store):
        for name, src in list(self.entries.items()):
            dst = store / self.name / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            self.entries[name] = dst

    def files(self):
        return [FakeFile(n) for n in self.entries]

    def download(self, root):
        for name, src in self.entries.items():
            dst = Path(root) / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        return root


class FakeRun:
    def __init__(self, store, ids, created, **kwargs):
        self.id = f"w{next(ids)}"
        self.name, self.group = kwargs.get("name"), kwargs.get("group")
        self.config = FakeConfig(kwargs.get("config") or {})
        self.summary, self.state, self.created_at = {}, "running", created
        self.history, self.artifacts, self.store = [], [], store
        self.init_kwargs = kwargs

    def log(self, values, step=None):
        self.history.append({**values, "_step": step if step is not None else len(self.history), "_timestamp": 1.0})
        self.summary.update(values)

    def log_artifact(self, artifact):
        artifact.finalize(self.store)
        self.artifacts.append(artifact)

    def logged_artifacts(self):
        return self.artifacts

    def finish(self, exit_code=0):
        self.state = "finished" if exit_code == 0 else "failed"

    def scan_history(self, keys):
        return [{k: row.get(k) for k in keys} for row in self.history]


@pytest.fixture
def fake_wandb(monkeypatch, tmp_path):
    import importlib.machinery

    runs = {}
    ids = itertools.count(1)
    clock = itertools.count()
    module = types.ModuleType("wandb")
    module.__spec__ = importlib.machinery.ModuleSpec("wandb", None)
    t0 = datetime(2024, 1, 1, tzinfo=timezone.utc)

    def init(**kwargs):
        run = FakeRun(tmp_path / "wandb-store", ids, t0 + timedelta(seconds=next(clock)), **kwargs)
        runs[run.id] = run
        return run

    class Api:
        def run(self, path):
            run_id = path.rsplit("/", 1)[-1]
            if run_id not in runs:
                raise ValueError("not found")
            return runs[run_id]

        def runs(self, path, filters=None, order=None):
            found = [
                r
                for r in runs.values()
                if all(r.config.get(k.removeprefix("config.")) == v for k, v in (filters or {}).items())
            ]
            return sorted(found, key=lambda r: r.created_at, reverse=True)

    module.init, module.Api, module.Artifact = init, Api, FakeArtifact
    monkeypatch.setitem(sys.modules, "wandb", module)
    return runs


class TestWandbTracker:
    def make(self, uri="team/proj"):
        from caketool.tracking.wandb import WandbTracker

        return WandbTracker(uri)

    def test_uri_forms(self, fake_wandb, tmp_path):
        assert (self.make().entity, self.make().project) == ("team", "proj")
        assert (self.make("proj").entity, self.make("proj").project) == (None, "proj")
        local = self.make(str(tmp_path / ".caketool"))
        assert local.project == "caketool" and local.dir == str(tmp_path / ".caketool")

    def test_run_lifecycle(self, fake_wandb, tmp_path):
        t = self.make()
        parent = t.create_run("exp", name="p", tags={"kind": "train"})
        child = t.create_run("exp", parent_run_id=parent)
        assert fake_wandb[parent].init_kwargs["group"] == "exp" and fake_wandb[parent].init_kwargs["project"] == "proj"
        t.log_params(parent, {"model": {"type": "lgbm", "params": {"lr": 0.1}}})
        t.log_params(parent, {"model.type": "lgbm"})  # same value is fine
        with pytest.raises(TrackingError, match="immutable"):
            t.log_params(parent, {"model.type": "xgb"})
        t.log_metrics(parent, {"auc": 0.7}, step=0)
        t.log_metrics(parent, {"auc": 0.8}, step=1)
        with pytest.raises(TypeError):
            t.log_metrics(parent, {"auc": "high"})
        t.set_tags(parent, {"kind": "retrain"})
        f = tmp_path / "report.txt"
        f.write_text("hello")
        d = tmp_path / "model"
        d.mkdir()
        (d / "model.joblib").write_text("x")
        assert t.log_artifact(parent, f, "reports/r.txt") == "reports/r.txt"
        t.log_artifact(parent, d, "model")
        with pytest.raises(TrackingError):
            t.log_artifact(parent, tmp_path / "f", "../escape")
        t.end_run(child, "failed")
        t.end_run(parent)
        with pytest.raises(TrackingError, match="no longer accepts"):
            t.log_metrics(parent, {"auc": 1.0})
        with pytest.raises(TrackingError, match="not active"):
            t.log_metrics("other", {"auc": 1.0})

        info = t.get_run(parent)
        assert info.experiment == "exp" and info.status == "finished" and info.name == "p"
        assert info.params == {"model.type": "lgbm", "model.params.lr": 0.1}
        assert info.metrics == {"auc": 0.8} and info.tags == {"kind": "retrain"}
        assert t.get_run(child).status == "failed" and t.get_run(child).parent_run_id == parent
        assert [p.value for p in t.metric_history(parent, "auc")] == [0.7, 0.8]

        assert t.list_artifacts(parent) == ["model/model.joblib", "reports/r.txt"]
        out = t.download_artifact(parent, "reports/r.txt", tmp_path / "dl")
        assert out.read_text() == "hello"
        assert (t.download_artifact(parent, "model", tmp_path / "dl2") / "model.joblib").exists()
        with pytest.raises(TrackingError, match="no artifact"):
            t.download_artifact(parent, "missing")
        with pytest.raises(TrackingError, match="Unknown run"):
            t.get_run("ghost")

        assert [r.run_id for r in t.search_runs(experiment="exp")] == [child, parent]
        assert [r.run_id for r in t.search_runs(parent_run_id=parent)] == [child]
        assert [r.run_id for r in t.search_runs(tags={"kind": "retrain"})] == [parent]
        assert [r.run_id for r in t.search_runs(status="failed")] == [child]
        assert len(t.search_runs(limit=1)) == 1 and t.search_runs(experiment="none") == []

    def test_start_run_and_trainer(self, fake_wandb, tmp_path):
        from caketool.modeling import Trainer
        from caketool.tracking.wandb import WandbTracker

        cfg = load_config(
            {"name": "w", "task": "binary", "data": {"target": "y"}, "tracking": {"backend": "wandb", "uri": "proj"}}
        )
        from caketool.tracking import get_tracker

        tracker = get_tracker(cfg)
        assert isinstance(tracker, WandbTracker)
        with start_run(cfg, tracker=tracker) as run:
            run.log_metrics({"x": 1.0})
        assert tracker.get_run(run.run_id).tags["config_hash"] == cfg.config_hash()
        result = Trainer(cfg, tracker=tracker).fit(make_df())
        info = tracker.get_run(result.run_id)
        assert info.status == "finished" and info.metrics["test.auc"] == result.metrics["test.auc"]
        assert "model/model.joblib" in tracker.list_artifacts(result.run_id)

        from caketool.registry import LocalRegistry, register_run

        version = register_run(result.run_id, "w", tracker, LocalRegistry(tmp_path / "reg"))
        assert version.ref == "w:1" and version.metrics["test.auc"] == result.metrics["test.auc"]
