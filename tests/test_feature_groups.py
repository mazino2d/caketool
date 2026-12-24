"""Feature groups, catalogs (local, dbt) and the dbt source."""

import json

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from caketool.cli import app
from caketool.core import CatalogConfig, ConfigError, FeatureGroup, FeaturesConfig, load_config
from caketool.core.config import SourceConfig, config_hash
from caketool.data.dbt import dbt_relation, dbt_source
from caketool.features import DbtCatalog, LocalCatalog, build_features, expand_groups, get_catalog, group_usage
from caketool.pipelines import run_training_pipeline
from caketool.serving import Predictor
from caketool.tracking import LocalTracker


def _data(n=500, seed=0):
    rng = np.random.default_rng(seed)
    users = [f"u{i}" for i in range(n)]
    main = pd.DataFrame({"user": users, "x": rng.normal(size=n)})
    m = 6 * n
    events = pd.DataFrame(
        {
            "user": rng.choice(users, m),
            "t": rng.integers(-100, 0, m),
            "v": rng.normal(size=m),
            "kind": rng.choice(["a", "b"], m),
        }
    )
    total = events.groupby("user")["v"].sum().reindex(main["user"]).fillna(0).to_numpy()
    main["y"] = (total + main["x"] + rng.normal(size=n) > 0).astype(int)
    return main, events


def _group(path, name="team.activity", version=1, **extra):
    data = {
        "name": name,
        "version": version,
        "entity": "user",
        "owner": "team-a",
        "tables": {"ev": {"source": {"uri": str(path)}, "key": "user", "time_column": "t"}},
        "aggregations": [
            {"table": "ev", "columns": ["v"], "funcs": ["sum", "mean"], "windows": [None, 30]},
            {"table": "ev", "funcs": ["count"], "where": "kind == 'a'", "prefix": "team_a_events"},
        ],
        "derived": [{"name": "team_v_per_event", "expr": "team_activity_ev_v_sum / team_a_events_count"}],
    }
    data.update(extra)
    return FeatureGroup.model_validate(data)


@pytest.fixture
def setup(tmp_path):
    main, events = _data()
    path = tmp_path / "ev.csv"
    events.to_csv(path, index=False)
    catalog = LocalCatalog(str(tmp_path / "catalog"))
    catalog.publish(_group(path))
    return main, events, path, catalog, tmp_path


class TestFeatureGroup:
    def test_hash_ignores_owner_and_description(self, tmp_path):
        g = _group(tmp_path / "ev.csv")
        assert g.ref == "team.activity:1"
        assert g.hash == _group(tmp_path / "ev.csv", owner="other", description="x").hash
        assert g.hash != _group(tmp_path / "ev.csv", entity="customer").hash

    def test_validation(self, tmp_path):
        with pytest.raises(ValueError, match="pattern"):
            _group(tmp_path / "ev.csv", name="Team Activity")
        with pytest.raises(ValueError, match="not defined"):
            _group(tmp_path / "ev.csv", aggregations=[{"table": "nope", "funcs": ["count"]}])
        with pytest.raises(ValueError, match="name:version"):
            FeaturesConfig(groups=["team.activity:latest"])

    def test_config_hash_unchanged_without_groups(self):
        cfg = {
            "name": "x",
            "task": "binary",
            "data": {"target": "y"},
            "features": {"derived": [{"name": "a", "expr": "b"}]},
        }
        dumped = load_config(cfg).model_dump(mode="json")["features"]
        assert "groups" not in dumped and "catalog" not in dumped
        with_empty = dict(cfg, features={**cfg["features"], "groups": []})
        assert config_hash(load_config(cfg)) == config_hash(load_config(with_empty))


class TestLocalCatalog:
    def test_publish_get_and_immutability(self, setup):
        main, events, path, catalog, tmp_path = setup
        assert [g.ref for g in catalog.list()] == ["team.activity:1"]
        assert catalog.publish(_group(path, owner="someone else")).ref == "team.activity:1"  # same definition
        with pytest.raises(ConfigError, match="version 2"):
            catalog.publish(_group(path, entity="customer"))
        catalog.publish(_group(path, version=2, description="v2"))
        assert catalog.get("team.activity").version == 2
        assert catalog.get("team.activity", 1).version == 1
        with pytest.raises(ConfigError, match="no version 7"):
            catalog.get("team.activity", 7)
        with pytest.raises(ConfigError, match="not in the catalog"):
            catalog.get("nope")
        assert get_catalog(CatalogConfig(uri=catalog.uri)).get("team.activity").version == 2


class TestExpandGroups:
    def test_group_equals_inline_features(self, setup):
        main, events, path, catalog, tmp_path = setup
        cfg = FeaturesConfig(
            as_of={"value": 0},
            groups=["team.activity:1"],
            derived=[{"name": "mine", "expr": "team_activity_ev_v_sum * x"}],
        )
        expanded, groups = expand_groups(cfg, catalog)
        assert [g.ref for g in groups] == ["team.activity:1"]
        assert list(expanded.tables) == ["team_activity__ev"]
        assert expanded.aggregations[0].on == "user" and expanded.aggregations[0].prefix == "team_activity_ev"
        built = build_features(main.drop(columns="y"), cfg, catalog=catalog)
        assert built.features == [
            "team_activity_ev_v_sum",
            "team_activity_ev_v_mean",
            "team_activity_ev_v_sum_w30",
            "team_activity_ev_v_mean_w30",
            "team_a_events_count",
            "team_v_per_event",
            "mine",
        ]
        assert built.to_dict()["groups"][0]["hash"] == groups[0].hash
        inline = FeaturesConfig(
            as_of={"value": 0},
            tables={"ev": {"source": {"uri": str(path)}, "key": "user", "time_column": "t"}},
            aggregations=[{"table": "ev", "columns": ["v"], "funcs": ["sum"], "windows": [None, 30]}],
        )
        ref = build_features(main.drop(columns="y"), inline).frame
        np.testing.assert_allclose(built.frame["team_activity_ev_v_sum_w30"], ref["ev_v_sum_w30"])
        # A related table can be replaced by name, as {group}__{table}.
        empty = build_features(
            main.drop(columns="y"), cfg, tables={"team_activity__ev": events.head(0)}, catalog=catalog
        )
        assert (empty.frame["team_a_events_count"] == 0).all()

    def test_errors(self, setup):
        main, events, path, catalog, tmp_path = setup
        with pytest.raises(ConfigError, match="twice"):
            expand_groups(FeaturesConfig(as_of={"value": 0}, groups=["team.activity", "team.activity:1"]), catalog)
        clash = FeaturesConfig(
            as_of={"value": 0},
            groups=["team.activity"],
            tables={"team_activity__ev": {"source": {"uri": str(path)}, "key": "user"}},
        )
        with pytest.raises(ConfigError, match="collide"):
            expand_groups(clash, catalog)
        with pytest.raises(ConfigError, match="as_of"):
            expand_groups(FeaturesConfig(groups=["team.activity"]), catalog)

    def test_two_groups(self, setup):
        main, events, path, catalog, tmp_path = setup
        catalog.publish(
            FeatureGroup(
                name="team.kinds",
                entity="user",
                tables={"ev": {"source": {"uri": str(path)}, "key": "user"}},
                aggregations=[{"table": "ev", "columns": ["kind"], "funcs": ["nunique"]}],
            )
        )
        cfg = FeaturesConfig(as_of={"value": 0}, groups=["team.activity", "team.kinds"])
        built = build_features(main.drop(columns="y"), cfg, catalog=catalog)
        assert "team_kinds_ev_kind_nunique" in built.features and len(built.groups) == 2


def _manifest(tmp_path, group):
    manifest = {
        "nodes": {
            "model.dp.stg_hn_items": {
                "resource_type": "model",
                "name": "stg_hn_items",
                "relation_name": "`proj-dev`.`hn_staging`.`stg_hn_items`",
            },
            "model.dp.hn_activity_v1": {
                "resource_type": "model",
                "name": "hn_activity_v1",
                "config": {"meta": {"caketool": group}},
            },
            "model.dp.other": {"resource_type": "model", "name": "other", "config": {"meta": {}}},
        },
        "sources": {
            "source.dp.hacker_news.items": {
                "source_name": "hacker_news",
                "name": "items",
                "database": "proj-dev",
                "schema": "hacker_news_raw",
                "identifier": "items",
            }
        },
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path


class TestDbt:
    GROUP = {
        "name": "hn.activity",
        "entity": "user_name",
        "tables": {"items": {"source": {"type": "dbt", "table": "stg_hn_items"}, "key": "user_name"}},
        "aggregations": [{"table": "items", "funcs": ["count"]}],
    }

    def test_relation_and_source(self, tmp_path):
        path = _manifest(tmp_path, self.GROUP)
        manifest = json.loads(path.read_text())
        assert dbt_relation(manifest, "stg_hn_items") == "proj-dev.hn_staging.stg_hn_items"
        assert dbt_relation(manifest, "hacker_news.items") == "proj-dev.hacker_news_raw.items"
        with pytest.raises(ConfigError, match="no model"):
            dbt_relation(manifest, "missing")
        src = dbt_source(
            SourceConfig(type="dbt", table="stg_hn_items", options={"manifest": str(path), "location": "US"})
        )
        assert src.table == "proj-dev.hn_staging.stg_hn_items" and src.location == "US"
        with pytest.raises(ConfigError, match="manifest"):
            dbt_source(SourceConfig(type="dbt", table="stg_hn_items"))
        with pytest.raises(ValueError, match="dbt source"):
            SourceConfig(type="dbt", uri="x")

    def test_catalog_reads_meta_and_sets_manifest(self, tmp_path):
        path = _manifest(tmp_path, self.GROUP)
        catalog = get_catalog(CatalogConfig(backend="dbt", uri=str(path), options={"connection": "dwh"}))
        assert isinstance(catalog, DbtCatalog)
        group = catalog.get("hn.activity")
        source = group.tables["items"].source
        assert source.options["manifest"] == str(path) and source.connection == "dwh"
        with pytest.raises(ConfigError, match="read-only"):
            catalog.publish(group)
        bad = _manifest(tmp_path, {"name": "Bad Name", "entity": "u", "tables": {}})
        with pytest.raises(ConfigError, match="meta.caketool"):
            DbtCatalog(str(bad)).list()


class TestTrainingAndServing:
    def test_runs_record_groups_and_predictor_builds_them(self, setup):
        main, events, path, catalog, tmp_path = setup
        cfg = load_config(
            {
                "name": "churn",
                "task": "binary",
                "data": {"target": "y", "id_columns": ["user"]},
                "model": {"type": "sklearn"},
                "tracking": {"uri": str(tmp_path / ".caketool")},
                "registry": {"uri": str(tmp_path / ".caketool")},
                "features": {
                    "as_of": {"value": 0},
                    "groups": ["team.activity:1"],
                    "catalog": {"uri": catalog.uri},
                },
            }
        )
        result = run_training_pipeline(cfg, main, promote_to="prod")
        assert result.metrics["test.auc"] > 0.7
        tracker = LocalTracker(tmp_path / ".caketool")
        info = tracker.get_run(result.run_id)
        assert info.params["features.groups"] == ["team.activity:1"]
        usage = group_usage(tracker, "team.activity")
        assert [u["run_id"] for u in usage] == [result.run_id] and usage[0]["version"] == 1
        features = json.loads(tracker.download_artifact(result.run_id, "features.json", tmp_path / "a").read_text())
        assert features["groups"][0]["name"] == "team.activity"

        predictor = Predictor.from_registry("churn@prod", tmp_path / ".caketool")
        raw = main.drop(columns="y").head(40)
        built = build_features(raw, cfg.features, catalog=catalog).frame
        np.testing.assert_allclose(predictor.predict_score(raw), predictor.predict_score(built))


class TestCli:
    def test_publish_list_show_usage(self, tmp_path):
        main, events = _data(50)
        path = tmp_path / "ev.csv"
        events.to_csv(path, index=False)
        spec = tmp_path / "group.yaml"
        import yaml

        spec.write_text(yaml.safe_dump(_group(path).model_dump(mode="json")))
        cat = str(tmp_path / "catalog")
        runner = CliRunner()
        out = runner.invoke(app, ["features", "publish", str(spec), "--catalog", cat])
        assert out.exit_code == 0 and "published team.activity:1" in out.output
        out = runner.invoke(app, ["features", "list", "--catalog", cat])
        assert out.exit_code == 0 and "team.activity:1" in out.output and "features=6" in out.output
        out = runner.invoke(app, ["features", "show", "team.activity", "--catalog", cat])
        assert out.exit_code == 0 and "team_activity_ev_v_sum_w30" in out.output
        out = runner.invoke(app, ["features", "show", "nope", "--catalog", cat])
        assert out.exit_code == 1 and "not in the catalog" in out.output
        out = runner.invoke(app, ["features", "usage", "team.activity", "--uri", str(tmp_path / ".caketool")])
        assert out.exit_code == 0 and "(none)" in out.output


def test_feast_catalog_without_feast_names_the_extra(tmp_path):
    import importlib.util

    if importlib.util.find_spec("feast") is not None:
        pytest.skip("feast is installed")
    from caketool.core.config import CatalogConfig
    from caketool.features import get_catalog

    cat = get_catalog(CatalogConfig(backend="feast", uri=str(tmp_path / "registry.db")))
    with pytest.raises(ConfigError, match=r"caketool\[feast\]"):
        cat.list()
