import numpy as np
import pandas as pd
import pytest

from caketool.core import ModelConfig, PromotionGate, RegistryError, load_config
from caketool.modeling import ModelAdapter, Trainer, build_model
from caketool.registry import LocalRegistry, ModelVersion, evaluate_gate, get_registry, parse_ref, register_run
from caketool.tracking import LocalTracker
from tests.test_adapters import make_data


@pytest.fixture(params=["local", "mlflow"])
def registry(request, tmp_path):
    """Every registry backend must pass the same contract."""
    if request.param == "mlflow":
        pytest.importorskip("mlflow")
        from caketool.registry.mlflow import MLflowRegistry

        return MLflowRegistry(tmp_path / "store", cache_dir=tmp_path / "cache")
    return LocalRegistry(tmp_path / "store")


@pytest.fixture
def model_dir(tmp_path):
    X, y = make_data("binary")
    return build_model(ModelConfig(), "binary").fit(X, y).save(tmp_path / "m")


def mv(version=1, auc=0.8, greater=True, metric="test.auc"):
    from datetime import datetime, timezone

    return ModelVersion(
        name="m",
        version=version,
        created_at=datetime.now(timezone.utc),
        metrics={"test.auc": auc},
        primary_metric=metric,
        greater_is_better=greater,
    )


class TestRefs:
    @pytest.mark.parametrize(
        "ref,expected", [("m", ("m", None, None)), ("m:3", ("m", 3, None)), ("m@prod", ("m", None, "prod"))]
    )
    def test_parse(self, ref, expected):
        assert parse_ref(ref) == expected

    @pytest.mark.parametrize("ref", ["", "m:x", "@prod", "m@", ":3"])
    def test_invalid(self, ref):
        with pytest.raises(RegistryError):
            parse_ref(ref)


class TestVersions:
    def test_create_and_get(self, registry, model_dir, tmp_path):
        schema = tmp_path / "schema.json"
        schema.write_text("{}")
        v1 = registry.create_version("churn", model_dir, metrics={"test.auc": 0.8}, extra_files={"schema.json": schema})
        v2 = registry.create_version("churn", model_dir, tags={"k": 1})
        assert (v1.version, v2.version) == (1, 2)
        assert v2.tags == {"k": "1"}
        assert registry.latest_version("churn").version == 2
        assert registry.get_version("churn", 1).metrics == {"test.auc": 0.8}
        assert [v.version for v in registry.list_versions("churn")] == [1, 2]
        assert registry.list_models() == ["churn"]
        path = registry.version_path("churn", 1)
        assert (path / "model" / "model.joblib").exists() and (path / "schema.json").exists()
        assert (path / "version.json").exists()

    def test_load_model(self, registry, model_dir):
        registry.create_version("churn", model_dir)
        assert isinstance(registry.load_model("churn"), ModelAdapter)
        assert isinstance(registry.load_model("churn:1"), ModelAdapter)

    def test_errors(self, registry, model_dir, tmp_path):
        with pytest.raises(RegistryError, match="not a saved model"):
            registry.create_version("churn", tmp_path)
        with pytest.raises(RegistryError, match="Invalid model name"):
            registry.create_version("bad name!", model_dir)
        with pytest.raises(RegistryError, match="Unknown model"):
            registry.latest_version("nope")
        with pytest.raises(RegistryError, match="no version"):
            registry.get_version("nope", 1)
        with pytest.raises(RegistryError, match="Invalid extra"):
            registry.create_version("churn", model_dir, extra_files={"../x": model_dir})


class TestAliases:
    def test_set_get_delete_history(self, registry, model_dir):
        registry.create_version("churn", model_dir)
        registry.create_version("churn", model_dir)
        registry.set_alias("churn", "staging", 1)
        registry.set_alias("churn", "staging", 2)
        assert registry.resolve("churn@staging").version == 2
        assert registry.get_version("churn", 2).aliases == ["staging"]
        registry.delete_alias("churn", "staging")
        with pytest.raises(RegistryError, match="no alias"):
            registry.get_alias("churn", "staging")
        history = registry.alias_history("churn", "staging")
        assert [(h["version"], h["action"]) for h in history] == [(1, "set"), (2, "set"), (None, "delete")]

    @pytest.mark.parametrize("alias", ["Prod", "1st", "latest", "a b"])
    def test_invalid_alias(self, registry, model_dir, alias):
        registry.create_version("churn", model_dir)
        with pytest.raises(RegistryError):
            registry.set_alias("churn", alias, 1)

    def test_alias_to_missing_version(self, registry, model_dir):
        registry.create_version("churn", model_dir)
        with pytest.raises(RegistryError):
            registry.set_alias("churn", "prod", 9)


class TestGate:
    def test_no_gate_passes(self):
        assert evaluate_gate(mv(), None, PromotionGate(must_beat_current=False)) == []

    def test_threshold_both_directions(self):
        assert evaluate_gate(mv(auc=0.7), None, PromotionGate(min_value=0.75))
        assert not evaluate_gate(mv(auc=0.8), None, PromotionGate(min_value=0.75))
        assert evaluate_gate(mv(auc=0.8, greater=False), None, PromotionGate(min_value=0.75))

    def test_must_beat_current(self):
        gate = PromotionGate()
        assert evaluate_gate(mv(2, 0.8), mv(1, 0.8), gate)  # equal is not better
        assert not evaluate_gate(mv(2, 0.81), mv(1, 0.8), gate)
        assert not evaluate_gate(mv(1, 0.8), mv(1, 0.8), gate)  # same version

    def test_missing_metric(self):
        assert "no value" in evaluate_gate(mv(metric="test.ks"), None, PromotionGate())[0]
        assert evaluate_gate(mv(auc=float("nan")), None, PromotionGate())

    def test_promote(self, registry, model_dir):
        registry.create_version("churn", model_dir, metrics={"test.auc": 0.8}, primary_metric="test.auc")
        registry.create_version("churn", model_dir, metrics={"test.auc": 0.7}, primary_metric="test.auc")
        assert registry.promote("churn", 1, "prod", PromotionGate()).promoted
        rejected = registry.promote("churn", 2, "prod", PromotionGate())
        assert not rejected.promoted and rejected.previous_version == 1 and rejected.reasons
        assert registry.resolve("churn@prod").version == 1
        with pytest.raises(RegistryError, match="rejected"):
            registry.promote("churn", 2, "prod", PromotionGate(), raise_on_reject=True)
        assert registry.promote("churn", 2, "prod").promoted  # no gate given
        assert registry.resolve("churn@prod").version == 2


class TestRegisterRun:
    @pytest.fixture
    def trained(self, tmp_path):
        rng = np.random.default_rng(0)
        df = pd.DataFrame({"a": rng.normal(size=400), "b": rng.normal(size=400)})
        df["y"] = (df["a"] + rng.normal(scale=0.5, size=400) > 0).astype(int)
        cfg = load_config(
            {
                "name": "churn",
                "task": "binary",
                "data": {"target": "y"},
                "tracking": {"uri": str(tmp_path / "store")},
                "registry": {"uri": str(tmp_path / "store")},
            }
        )
        return cfg, Trainer(cfg).fit(df), df

    def test_from_trainer(self, trained, tmp_path):
        cfg, result, df = trained
        tracker = LocalTracker(tmp_path / "store")
        registry = get_registry(cfg)
        version = register_run(result.run_id, "churn", tracker, registry, description="first")
        assert version.run_id == result.run_id and version.task == "binary" and version.experiment == "churn"
        assert version.primary_metric == "test.auc" and version.greater_is_better
        assert version.metrics["test.auc"] == result.metrics["test.auc"]
        assert version.tags["config_hash"] == cfg.config_hash()
        path = registry.version_path("churn", 1)
        assert {"schema.json", "config.yaml", "quality.json", "reference.json"} <= {p.name for p in path.iterdir()}
        model = registry.load_model("churn")
        np.testing.assert_array_equal(model.predict_proba(df[["a", "b"]]), result.model.predict_proba(df[["a", "b"]]))

    def test_rejects_unfinished_or_modelless_runs(self, tmp_path):
        tracker = LocalTracker(tmp_path)
        registry = LocalRegistry(tmp_path)
        run_id = tracker.create_run("e")
        with pytest.raises(RegistryError, match="running"):
            register_run(run_id, "m", tracker, registry)
        tracker.end_run(run_id)
        with pytest.raises(RegistryError, match="no 'model'"):
            register_run(run_id, "m", tracker, registry)
