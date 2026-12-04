import json
import random

import numpy as np
import pandas as pd
import pytest
import yaml

import caketool
from caketool.core import TrackingError, load_config
from caketool.tracking import LocalTracker, active_run, get_tracker, log_metrics, log_params, start_run


@pytest.fixture
def cfg(tmp_path):
    return load_config(
        {
            "name": "churn",
            "task": "binary",
            "seed": 7,
            "data": {"target": "y"},
            "model": {"params": {"max_depth": 3}},
            "tracking": {"uri": str(tmp_path / "store"), "tags": {"owner": "ds"}},
        }
    )


class TestStartRun:
    def test_records_config_env_and_seed(self, cfg):
        with start_run(cfg, name="first") as run:
            r1 = random.random()
        info = run.info
        assert info.status == "finished" and info.experiment == "churn" and info.name == "first"
        assert info.params["config.model.params.max_depth"] == 3
        assert info.params["config.seed"] == 7
        assert info.tags["config_hash"] == cfg.config_hash()
        assert info.tags["owner"] == "ds" and info.tags["task"] == "binary"
        assert info.tags["caketool.version"] == caketool.__version__
        arts = run.tracker.list_artifacts(run.run_id)
        assert {"config.yaml", "environment.json"} <= set(arts)
        saved = yaml.safe_load(run.load_artifact_path("config.yaml").read_text())
        assert load_config(saved).config_hash() == cfg.config_hash()
        env = json.loads(run.load_artifact_path("environment.json").read_text())
        assert "numpy" in env["packages"]
        caketool.seed_everything(7)
        assert random.random() == r1

    def test_tracker_from_config(self, cfg, tmp_path):
        assert isinstance(get_tracker(cfg), LocalTracker)
        with start_run(cfg) as run:
            pass
        assert (tmp_path / "store" / "tracking.db").exists()
        assert run.tracker.root == tmp_path / "store"

    def test_failure_marks_failed_and_reraises(self, cfg):
        with pytest.raises(ValueError, match="boom"):
            with start_run(cfg) as run:
                raise ValueError("boom")
        assert run.info.status == "failed"
        assert active_run() is None

    def test_keyboard_interrupt_marks_killed(self, cfg):
        with pytest.raises(KeyboardInterrupt):
            with start_run(cfg) as run:
                raise KeyboardInterrupt
        assert run.info.status == "killed"

    def test_without_config(self, tmp_path):
        tracker = LocalTracker(tmp_path)
        with start_run(tracker=tracker, tags={"k": 1}) as run:
            run.log_metric("m", 1.0)
        info = run.info
        assert info.experiment == "default" and info.tags["k"] == "1" and info.metrics == {"m": 1.0}

    def test_nested(self, cfg):
        with start_run(cfg) as parent:
            with start_run(name="trial-1") as child:
                assert active_run() is child
                child.log_metric("score", 0.5)
            assert active_run() is parent
        assert child.info.parent_run_id == parent.run_id
        assert child.info.experiment == "churn"
        assert child.tracker is parent.tracker
        assert "environment.json" not in child.tracker.list_artifacts(child.run_id)

    def test_nested_without_parent(self, tmp_path):
        with pytest.raises(TrackingError, match="no active run"):
            with start_run(tracker=LocalTracker(tmp_path), nested=True):
                pass

    def test_module_level_logging(self, cfg):
        with pytest.raises(TrackingError, match="No active run"):
            log_metrics({"a": 1})
        with start_run(cfg) as run:
            log_params({"extra": "x"})
            log_metrics({"a": 1}, step=0)
        assert run.info.params["extra"] == "x" and run.info.metrics == {"a": 1.0}

    def test_git_tags(self, cfg, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "caketool.tracking.run.capture_environment",
            lambda: {"packages": {}, "git": {"sha": "abc", "branch": "main", "dirty": True}},
        )
        with start_run(cfg) as run:
            pass
        assert run.info.tags["git.sha"] == "abc" and run.info.tags["git.dirty"] == "true"


class TestRunLogging:
    def test_artifact_helpers(self, cfg):
        df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
        with start_run(cfg) as run:
            run.log_dict({"k": [1, 2]}, "reports/summary.json")
            run.log_text("hello", "notes.txt")
            run.log_object({"weights": np.arange(3)}, "objects/model.joblib")
            run.log_frame(df, "tables/sample.csv")
            fp = run.log_dataset(df, "train")
        import joblib

        assert json.loads(run.load_artifact_path("reports/summary.json").read_text()) == {"k": [1, 2]}
        assert run.load_artifact_path("notes.txt").read_text() == "hello"
        assert joblib.load(run.load_artifact_path("objects/model.joblib"))["weights"].tolist() == [0, 1, 2]
        assert pd.read_csv(run.load_artifact_path("tables/sample.csv")).equals(df)
        params = run.info.params
        assert params["data.train.rows"] == 2 and params["data.train.fingerprint"] == fp
