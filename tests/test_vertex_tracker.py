"""Vertex AI Experiments tracker against in-memory fakes of the Vertex SDK and Cloud Storage."""

import itertools
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("google.cloud.aiplatform")

from google.api_core import exceptions  # noqa: E402
from google.cloud.aiplatform_v1.types.execution import Execution  # noqa: E402

from caketool.core import TrackingError, load_config  # noqa: E402
from caketool.core.registry import get_plugin  # noqa: E402
from caketool.tracking import get_tracker, start_run  # noqa: E402
from caketool.tracking.vertex import VertexTracker, parse_uri  # noqa: E402

URI = "vertex://proj/asia-southeast1/runs-bucket/caketool"


def make_df(n=400, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"id": np.arange(n), "a": rng.normal(size=n), "b": rng.normal(size=n)})
    df["y"] = (df["a"] + rng.normal(scale=0.5, size=n) > 0).astype(int)
    return df


def _sdk_location():
    from google.cloud.aiplatform import initializer

    return initializer.global_config._project, initializer.global_config._location


class Store:
    """What Vertex and GCS hold, shared by every fake handle."""

    def __init__(self):
        self.experiments, self.runs, self.blobs, self.calls = {}, {}, {}, []
        self.fail_params = False
        self.defaults = set()  # SDK default (project, location) seen by writes


class FakeExperiment:
    store: Store

    def __init__(self, name):
        self.name = name

    @classmethod
    def get_or_create(cls, name, project=None, location=None):
        cls.store.calls.append(("experiment", name, project, location))
        cls.store.experiments.setdefault(name, cls(name))
        return cls.store.experiments[name]

    @classmethod
    def get(cls, name, project=None, location=None):
        return cls.store.experiments.get(name)

    @classmethod
    def list(cls, project=None, location=None):
        return list(cls.store.experiments.values())


class FakeExperimentRun:
    store: Store
    order = itertools.count()

    def __init__(self, run_name, experiment, project=None, location=None):
        key = (getattr(experiment, "name", experiment), run_name)
        if key not in self.store.runs:
            raise exceptions.NotFound("no such run")
        self.__dict__ = self.store.runs[key].__dict__

    @classmethod
    def create(cls, run_name, experiment=None, tensorboard=None, project=None, location=None):
        run = cls.__new__(cls)
        run.name, run.experiment, run.tensorboard = run_name, experiment.name, tensorboard
        run.params, run.metrics, run.state, run.seq = {}, {}, Execution.State.RUNNING, next(cls.order)
        run.where = (project, location)
        cls.store.runs[(experiment.name, run_name)] = run
        return run

    @classmethod
    def list(cls, experiment=None, project=None, location=None):
        # like the SDK, listed runs report their state by name
        return [ListedRun(r) for (e, _), r in cls.store.runs.items() if e == experiment.name]

    @property
    def resource_id(self):
        return f"{self.experiment}-{self.name}"

    def delete(self):
        del self.store.runs[(self.experiment, self.name)]

    def log_params(self, params):
        if self.store.fail_params:
            raise exceptions.NotFound("Requested Metadata Store default not found")
        self.store.defaults.add(_sdk_location())
        # Vertex keeps metadata in a protobuf Struct: every number comes back as a double
        self.params.update({k: float(v) if isinstance(v, (int, float)) else v for k, v in params.items()})

    def log_metrics(self, metrics):
        self.store.defaults.add(_sdk_location())
        self.metrics.update({k: float(v) if isinstance(v, (int, float)) else v for k, v in metrics.items()})

    def get_params(self):
        return dict(self.params)

    def get_metrics(self):
        return dict(self.metrics)

    def get_state(self):
        return self.state

    def end_run(self, state=Execution.State.COMPLETE):
        self.state = state


class ListedRun:
    def __init__(self, run):
        self._run = run

    def __getattr__(self, name):
        return getattr(self._run, name)

    def get_state(self):
        return self._run.state.name


class FakeBlob:
    def __init__(self, store, name):
        self.store, self.name = store, name

    def upload_from_string(self, body, content_type=None):
        self.store.blobs[self.name] = body.encode() if isinstance(body, str) else body

    def upload_from_filename(self, path):
        self.store.blobs[self.name] = Path(path).read_bytes()

    def download_to_filename(self, path):
        Path(path).write_bytes(self.store.blobs[self.name])

    def download_as_text(self):
        return self.store.blobs[self.name].decode()

    def exists(self):
        return self.name in self.store.blobs


class FakeBucket:
    def __init__(self, store):
        self.store = store
        self.client = self

    def blob(self, name):
        return FakeBlob(self.store, name)

    def list_blobs(self, bucket, prefix=""):
        return [FakeBlob(self.store, n) for n in sorted(self.store.blobs) if n.startswith(prefix)]


@pytest.fixture
def vertex(monkeypatch):
    from google.cloud.aiplatform.metadata import experiment_resources, experiment_run_resource

    store = Store()
    exp_cls = type("Experiment", (FakeExperiment,), {"store": store})
    run_cls = type("ExperimentRun", (FakeExperimentRun,), {"store": store})
    monkeypatch.setattr(experiment_resources, "Experiment", exp_cls)
    monkeypatch.setattr(experiment_run_resource, "ExperimentRun", run_cls)
    monkeypatch.setattr(VertexTracker, "_gcs", lambda self: FakeBucket(store))
    return store


class TestUri:
    def test_parts(self):
        assert parse_uri(URI) == ("proj", "asia-southeast1", "runs-bucket", "caketool")
        assert parse_uri("vertex://p/l/b") == ("p", "l", "b", "")
        assert parse_uri("vertex://p/l/b/a/b/") == ("p", "l", "b", "a/b")

    @pytest.mark.parametrize("uri", [".caketool", "vertex://p/l", "vertex://p//b", "gs://b/x"])
    def test_rejects_incomplete(self, uri):
        with pytest.raises(TrackingError, match="vertex://<project>"):
            parse_uri(uri)

    def test_plugin(self, vertex):
        assert get_plugin("tracker", "vertex") is VertexTracker
        cfg = load_config(
            {"name": "x", "task": "binary", "data": {"target": "y"}, "tracking": {"backend": "vertex", "uri": URI}}
        )
        t = get_tracker(cfg)
        assert isinstance(t, VertexTracker) and (t.project, t.location, t.bucket) == (
            "proj",
            "asia-southeast1",
            "runs-bucket",
        )


class TestVertexTracker:
    def test_run_lifecycle(self, vertex, tmp_path):
        t = VertexTracker(URI)
        parent = t.create_run("exp", name="p", tags={"kind": "train"})
        child = t.create_run("exp", parent_run_id=parent)
        assert parent.startswith("exp-") and len(parent) == len("exp-") + 32
        run = vertex.runs[("exp", parent[4:])]
        assert run.tensorboard is None and run.where == ("proj", "asia-southeast1")
        assert ("experiment", "exp", "proj", "asia-southeast1") in vertex.calls

        t.log_params(
            parent,
            {
                "model": {"type": "lgbm", "params": {"lr": 0.1, "n": 300}},
                "flag": True,
                "cols": ["a", "b"],
                "none": None,
            },
        )
        t.log_params(parent, {"model.params.n": 300})  # same value is fine
        with pytest.raises(TrackingError, match="immutable"):
            t.log_params(parent, {"model.type": "xgb"})
        with pytest.raises(TrackingError, match="reserved"):
            t.log_params(parent, {"caketool:name": "x"})
        t.log_metrics(parent, {"auc": 0.7, "gap": math.nan}, step=0)
        t.log_metrics(parent, {"auc": 0.8, "big": math.inf}, step=1)
        with pytest.raises(TypeError):
            t.log_metrics(parent, {"auc": "high"})
        t.set_tags(parent, {"kind": "retrain"})

        f = tmp_path / "report.txt"
        f.write_text("hello")
        d = tmp_path / "model"
        (d / "sub").mkdir(parents=True)
        (d / "model.joblib").write_text("x")
        (d / "sub" / "meta.json").write_text("{}")
        assert t.log_artifact(parent, f, "reports/r.txt") == "reports/r.txt"
        assert t.log_artifact(parent, d) == "model"
        with pytest.raises(TrackingError):
            t.log_artifact(parent, f, "../escape")
        with pytest.raises(TrackingError, match="not found"):
            t.log_artifact(parent, tmp_path / "missing")

        t.end_run(child, "failed")
        t.end_run(parent)
        assert vertex.runs[("exp", child[4:])].state == Execution.State.FAILED
        assert run.state == Execution.State.COMPLETE
        with pytest.raises(TrackingError, match="no longer accepts"):
            t.log_metrics(parent, {"auc": 1.0})
        with pytest.raises(TrackingError, match="Unknown run"):
            t.get_run("ghost")
        with pytest.raises(TrackingError, match="Unknown run"):
            t.get_run("exp-" + "0" * 32)

        # the SDK writes some updates through its default location, so every call sets it
        assert vertex.defaults == {("proj", "asia-southeast1")}
        assert _sdk_location() == (None, None)

        fresh = VertexTracker(URI)  # another process: everything is read back from Vertex and GCS
        info = fresh.get_run(parent)
        assert info.experiment == "exp" and info.status == "finished" and info.name == "p"
        assert info.end_time is not None and info.end_time >= info.start_time
        assert info.params == {
            "model.type": "lgbm",
            "model.params.lr": 0.1,
            "model.params.n": 300,
            "flag": True,
            "cols": ["a", "b"],
            "none": None,
        }
        assert type(info.params["model.params.n"]) is int
        assert info.metrics["auc"] == 0.8 and math.isnan(info.metrics["gap"]) and info.metrics["big"] == math.inf
        assert info.tags == {"kind": "retrain"}
        assert info.artifact_uri == f"gs://runs-bucket/caketool/exp/{parent}/artifacts"
        assert fresh.get_run(child).status == "failed" and fresh.get_run(child).parent_run_id == parent

        history = fresh.metric_history(parent, "auc")
        assert [(p.step, p.value) for p in history] == [(0, 0.7), (1, 0.8)]
        assert math.isnan(fresh.metric_history(parent, "gap")[0].value)
        assert fresh.metric_history(parent, "nope") == []

        assert fresh.list_artifacts(parent) == ["model/model.joblib", "model/sub/meta.json", "reports/r.txt"]
        assert fresh.download_artifact(parent, "reports/r.txt", tmp_path / "dl").read_text() == "hello"
        out = fresh.download_artifact(parent, "model", tmp_path / "dl2")
        assert out == tmp_path / "dl2" / "model" and (out / "sub" / "meta.json").read_text() == "{}"
        assert fresh.download_artifact(parent, "model/model.joblib").read_text() == "x"
        with pytest.raises(TrackingError, match="no artifact"):
            fresh.download_artifact(parent, "missing")
        assert f"caketool/exp/{parent}/metrics.jsonl" in vertex.blobs

        assert [r.run_id for r in fresh.search_runs(experiment="exp")] == [child, parent]
        assert [r.run_id for r in fresh.search_runs(parent_run_id=parent)] == [child]
        assert [r.run_id for r in fresh.search_runs(tags={"kind": "retrain"})] == [parent]
        assert [r.run_id for r in fresh.search_runs(status="failed")] == [child]
        assert len(fresh.search_runs(limit=1)) == 1 and fresh.search_runs(experiment="none") == []

    def test_unended_run_and_other_runs(self, vertex):
        t = VertexTracker(URI)
        run_id = t.create_run("exp")
        t.log_metrics(run_id, {"auc": 0.6}, step=3)
        assert [(p.step, p.value) for p in t.metric_history(run_id, "auc")] == [(3, 0.6)]
        fresh = VertexTracker(URI)
        # never ended (crashed): the history is lost, the summary is kept
        assert [(p.step, p.value) for p in fresh.metric_history(run_id, "auc")] == [(None, 0.6)]
        fresh.log_metrics(run_id, {"auc": 0.65})  # still running, so another process may log
        assert fresh.get_run(run_id).status == "running"
        # without caketool's status (or start time), Vertex's state and creation time stand in
        raw = vertex.runs[("exp", run_id[4:])]
        del raw.params["caketool:status"], raw.params["caketool:start_time"]
        raw.state = Execution.State.FAILED
        (listed,) = fresh.search_runs()
        assert listed.status == "failed" and fresh.get_run(run_id).status == "failed"
        raw.state = Execution.State.RUNNING
        # a run made outside caketool is ignored
        FakeExperimentRun.create.__func__(type(vertex.runs[("exp", run_id[4:])]), "manual", vertex.experiments["exp"])
        assert [r.run_id for r in fresh.search_runs()] == [run_id]

    def test_failed_create_leaves_no_run(self, vertex):
        vertex.fail_params = True
        with pytest.raises(exceptions.NotFound):
            VertexTracker(URI).create_run("exp")
        assert vertex.runs == {}

    @pytest.mark.parametrize("name", ["Exp", "my_exp", "", "-x", "a" * 96])
    def test_experiment_names(self, vertex, name):
        with pytest.raises(TrackingError):
            VertexTracker(URI).create_run(name)

    def test_start_run_trainer_and_registry(self, vertex, tmp_path):
        from caketool.modeling import Trainer
        from caketool.registry import LocalRegistry, register_run

        cfg = load_config(
            {"name": "v", "task": "binary", "data": {"target": "y"}, "tracking": {"backend": "vertex", "uri": URI}}
        )
        tracker = get_tracker(cfg)
        with start_run(cfg, tracker=tracker) as run:
            run.log_metrics({"x": 1.0})
        assert tracker.get_run(run.run_id).tags["config_hash"] == cfg.config_hash()
        result = Trainer(cfg, tracker=tracker).fit(make_df())
        info = VertexTracker(URI).get_run(result.run_id)
        assert info.status == "finished" and info.metrics["test.auc"] == result.metrics["test.auc"]
        assert "model/model.joblib" in tracker.list_artifacts(result.run_id)
        version = register_run(result.run_id, "v", VertexTracker(URI), LocalRegistry(tmp_path / "reg"))
        assert version.ref == "v:1" and version.metrics["test.auc"] == result.metrics["test.auc"]
