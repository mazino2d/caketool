import math

import pytest

from caketool.core import TrackingError
from caketool.tracking import LocalTracker, best_run, compare_runs, flatten, runs_to_frame


@pytest.fixture(params=["local", "mlflow"])
def tracker(request, tmp_path):
    """Every tracker backend must pass the same contract."""
    if request.param == "mlflow":
        pytest.importorskip("mlflow")
        from caketool.tracking.mlflow import MLflowTracker

        return MLflowTracker(tmp_path / "store")
    return LocalTracker(tmp_path / "store")


class TestRuns:
    def test_lifecycle(self, tracker):
        run_id = tracker.create_run("exp", name="r1", tags={"a": "1"})
        info = tracker.get_run(run_id)
        assert info.status == "running" and info.name == "r1" and info.tags == {"a": "1"}
        tracker.end_run(run_id, "failed")
        info = tracker.get_run(run_id)
        assert info.status == "failed" and info.end_time is not None

    def test_unknown_run(self, tracker):
        with pytest.raises(TrackingError, match="Unknown run"):
            tracker.get_run("nope")
        with pytest.raises(TrackingError):
            tracker.log_metrics("nope", {"a": 1})

    def test_ended_run_rejects_logging(self, tracker):
        run_id = tracker.create_run("exp")
        tracker.end_run(run_id)
        with pytest.raises(TrackingError, match="no longer accepts"):
            tracker.log_metrics(run_id, {"a": 1})
        tracker.set_tags(run_id, {"note": "tags still allowed"})

    def test_parent_must_exist(self, tracker):
        with pytest.raises(TrackingError):
            tracker.create_run("exp", parent_run_id="ghost")

    def test_empty_experiment(self, tracker):
        with pytest.raises(TrackingError):
            tracker.create_run("")

    def test_reopen_store(self, tmp_path):
        run_id = LocalTracker(tmp_path).create_run("exp")
        assert LocalTracker(tmp_path).get_run(run_id).experiment == "exp"


class TestParams:
    def test_nested_flattened_and_typed(self, tracker):
        run_id = tracker.create_run("exp")
        tracker.log_params(run_id, {"model": {"depth": 3, "lr": 0.1, "cols": ["a", "b"]}, "flag": True, "none": None})
        assert tracker.get_run(run_id).params == {
            "model.depth": 3,
            "model.lr": 0.1,
            "model.cols": ["a", "b"],
            "flag": True,
            "none": None,
        }

    def test_immutable(self, tracker):
        run_id = tracker.create_run("exp")
        tracker.log_params(run_id, {"a": 1})
        tracker.log_params(run_id, {"a": 1})  # same value is fine
        with pytest.raises(TrackingError, match="immutable"):
            tracker.log_params(run_id, {"a": 2})


class TestMetrics:
    def test_latest_and_history(self, tracker):
        run_id = tracker.create_run("exp")
        for step, v in enumerate([0.5, 0.6, 0.55]):
            tracker.log_metrics(run_id, {"auc": v}, step=step)
        assert tracker.get_run(run_id).metrics == {"auc": 0.55}
        assert [(p.step, p.value) for p in tracker.metric_history(run_id, "auc")] == [(0, 0.5), (1, 0.6), (2, 0.55)]

    def test_nan_and_inf(self, tracker):
        run_id = tracker.create_run("exp")
        tracker.log_metrics(run_id, {"n": float("nan"), "i": float("inf")})
        m = tracker.get_run(run_id).metrics
        assert math.isnan(m["n"]) and m["i"] == math.inf

    def test_numpy_values(self, tracker):
        import numpy as np

        run_id = tracker.create_run("exp")
        tracker.log_metrics(run_id, {"a": np.float32(0.5), "b": np.int64(3)})
        assert tracker.get_run(run_id).metrics == {"a": 0.5, "b": 3.0}

    @pytest.mark.parametrize("bad", [True, "0.5", None, [1]])
    def test_rejects_non_numbers(self, tracker, bad):
        run_id = tracker.create_run("exp")
        with pytest.raises(TypeError):
            tracker.log_metrics(run_id, {"a": bad})


class TestArtifacts:
    def test_file_and_dir(self, tracker, tmp_path):
        run_id = tracker.create_run("exp")
        f = tmp_path / "report.txt"
        f.write_text("hi")
        d = tmp_path / "model"
        (d / "sub").mkdir(parents=True)
        (d / "sub" / "w.bin").write_bytes(b"x")
        assert tracker.log_artifact(run_id, f) == "report.txt"
        tracker.log_artifact(run_id, d, "bundle/model")
        tracker.log_artifact(run_id, f, "nested/dir/r.txt")
        assert tracker.list_artifacts(run_id) == ["bundle/model/sub/w.bin", "nested/dir/r.txt", "report.txt"]
        assert tracker.download_artifact(run_id, "report.txt").read_text() == "hi"
        copy = tracker.download_artifact(run_id, "bundle/model", tmp_path / "out")
        assert (copy / "sub" / "w.bin").exists()

    @pytest.mark.parametrize("path", ["../escape.txt", "/abs.txt", "a/../../b"])
    def test_path_traversal_rejected(self, tracker, tmp_path, path):
        run_id = tracker.create_run("exp")
        f = tmp_path / "f.txt"
        f.write_text("x")
        with pytest.raises(TrackingError, match="relative"):
            tracker.log_artifact(run_id, f, path)
        with pytest.raises(TrackingError):
            tracker.download_artifact(run_id, path)

    def test_missing(self, tracker, tmp_path):
        run_id = tracker.create_run("exp")
        with pytest.raises(TrackingError, match="not found"):
            tracker.log_artifact(run_id, tmp_path / "nope")
        with pytest.raises(TrackingError, match="no artifact"):
            tracker.download_artifact(run_id, "nope")


class TestSearch:
    def test_filters_and_order(self, tracker):
        a = tracker.create_run("e1", tags={"team": "risk"})
        b = tracker.create_run("e1", tags={"team": "growth"})
        c = tracker.create_run("e2", parent_run_id=a)
        tracker.end_run(a)
        assert [r.run_id for r in tracker.search_runs(experiment="e1")] == [b, a]
        assert [r.run_id for r in tracker.search_runs(tags={"team": "risk"})] == [a]
        assert [r.run_id for r in tracker.search_runs(status="finished")] == [a]
        assert [r.run_id for r in tracker.search_runs(parent_run_id=a)] == [c]
        assert len(tracker.search_runs(limit=2)) == 2

    def test_query_helpers(self, tracker):
        ids = []
        for depth, auc in [(3, 0.7), (5, 0.8), (7, float("nan"))]:
            run_id = tracker.create_run("e")
            tracker.log_params(run_id, {"depth": depth, "seed": 1})
            tracker.log_metrics(run_id, {"auc": auc, "loss": 1 - auc})
            tracker.end_run(run_id)
            ids.append(run_id)
        assert best_run(tracker, "auc", "e").run_id == ids[1]
        assert best_run(tracker, "loss", "e", mode="min").run_id == ids[1]
        with pytest.raises(TrackingError):
            best_run(tracker, "missing")
        frame = runs_to_frame(tracker.search_runs(experiment="e"))
        assert {"metrics.auc", "params.depth"} <= set(frame.columns) and len(frame) == 3
        diff = compare_runs(tracker, ids[:2])
        assert "params.depth" in diff.index and "params.seed" not in diff.index


def test_flatten():
    assert flatten({"a": {"b": {"c": 1}}, "d": {}, "e": 2}) == {"a.b.c": 1, "d": {}, "e": 2}
