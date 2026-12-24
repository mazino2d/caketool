"""The feast catalog backend: groups as Feast feature views in a Feast registry."""

import json

import numpy as np
import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

from caketool.cli import app
from caketool.core import ConfigError, FeatureGroup
from caketool.core.config import CatalogConfig, FeaturesConfig
from caketool.features import LocalCatalog, build_features, get_catalog

feast = pytest.importorskip("feast")

from caketool.features.feast_catalog import TAG_GROUP, FeastCatalog, group_features  # noqa: E402

TABLE = "proj.features.{model}"


def _group(version=1, owner="growth", windows=("7d", "30d")):
    return FeatureGroup.model_validate(
        {
            "name": "hn.activity",
            "version": version,
            "entity": "user",
            "owner": owner,
            "description": "How active a user is.",
            "tables": {
                "ev": {
                    "source": {"type": "dbt", "table": "events", "connection": "dwh"},
                    "key": "user",
                    "time_column": "ts",
                }
            },
            "aggregations": [
                {"table": "ev", "funcs": ["count"], "windows": list(windows)},
                {"table": "ev", "columns": ["v"], "funcs": ["mean", "max"], "windows": ["30d"]},
                {"table": "ev", "columns": ["kind"], "funcs": ["nunique"], "windows": ["30d"]},
            ],
            "derived": [{"name": "trend", "expr": f"hn_activity_ev_count_w{windows[0]} / hn_activity_ev_count_w30d"}],
        }
    )


def _catalog(tmp_path, **options):
    return FeastCatalog(uri=str(tmp_path / "registry.db"), table=TABLE, **options)


def test_publish_round_trip(tmp_path):
    cat = _catalog(tmp_path)
    assert cat.list() == []  # no registry yet
    group = _group()
    cat.publish(group)

    fresh = _catalog(tmp_path)  # a new process reads the registry file
    [got] = fresh.list()
    assert got.hash == group.hash and got.ref == "hn.activity:1"
    assert got.owner == "growth" and got.description == "How active a user is."
    assert got.tables["ev"].source.connection is None  # environment bindings are not stored
    assert fresh.get("hn.activity").hash == group.hash

    view = fresh.store.get_feature_view("hn_activity_v1")
    assert view.batch_source.query == (
        "SELECT *, TIMESTAMP(snapshot_date) AS snapshot_ts FROM `proj.features.hn_activity_v1`"
    )
    assert view.batch_source.timestamp_field == "snapshot_ts"
    assert view.tags["caketool.table"] == "proj.features.hn_activity_v1"
    assert view.ttl == pd.Timedelta("1D") and view.online is False
    assert [(e.name, str(e.dtype)) for e in view.entity_columns] == [("user", "String")]
    assert view.owner == "growth"
    assert view.tags["caketool.version"] == "1" and view.tags["caketool.hash"] == group.hash
    fields = {f.name: str(f.dtype) for f in view.features}
    assert list(fields) == [
        "hn_activity_ev_count_w7d",
        "hn_activity_ev_count_w30d",
        "hn_activity_ev_v_mean_w30d",
        "hn_activity_ev_v_max_w30d",
        "hn_activity_ev_kind_nunique_w30d",
        "trend",
    ]
    assert fields["hn_activity_ev_count_w7d"] == fields["hn_activity_ev_kind_nunique_w30d"] == "Int64"
    assert fields["hn_activity_ev_v_mean_w30d"] == fields["trend"] == "Float64"
    assert fresh.feature_refs(group)[0] == "hn_activity_v1:hn_activity_ev_count_w7d"
    assert [f for f, _ in group_features(group)] == list(fields)


def test_versions_and_immutability(tmp_path):
    cat = _catalog(tmp_path)
    cat.publish(_group())
    cat.publish(_group(owner="someone else"))  # owner is not part of the definition: no-op
    assert cat.get("hn.activity").owner == "growth"
    moved = FeastCatalog(uri=cat.uri, table="other.features.{model}")
    moved.publish(_group())  # the same definition again refreshes the Feast objects
    view = moved.store.get_feature_view("hn_activity_v1")
    assert view.tags["caketool.table"] == "other.features.hn_activity_v1" and view.owner == "growth"
    with pytest.raises(ConfigError, match="publish it as version 2"):
        cat.publish(_group(windows=("14d", "30d")))
    cat.publish(_group(version=2, windows=("14d", "30d")))
    assert [g.version for g in _catalog(tmp_path).list()] == [1, 2]
    assert cat.get("hn.activity").version == 2 and cat.get("hn.activity", 1).hash == _group().hash
    assert len(cat.store.list_entities()) == 1  # groups on the same entity share it


def test_changes_outside_caketool_are_refused(tmp_path):
    cat = _catalog(tmp_path)
    cat.publish(_group())
    view = cat.store.get_feature_view("hn_activity_v1")
    tampered = json.loads(view.tags[TAG_GROUP])
    tampered["aggregations"][0]["windows"] = ["1d", "30d"]
    view.tags[TAG_GROUP] = json.dumps(tampered)
    cat.store.apply([view])
    with pytest.raises(ConfigError, match="changed outside caketool"):
        _catalog(tmp_path).list()


def test_views_not_from_caketool_are_ignored(tmp_path):
    cat = _catalog(tmp_path)
    cat.publish(_group())
    other = feast.FeatureView(
        name="other",
        entities=[feast.Entity(name="user", join_keys=["user"], value_type=feast.ValueType.STRING)],
        schema=[feast.Field(name="x", dtype=feast.types.Float64)],
        source=feast.BigQuerySource(name="other", table="p.d.other", timestamp_field="ts"),
    )
    cat.store.apply([other])
    assert [g.ref for g in _catalog(tmp_path).list()] == ["hn.activity:1"]


def test_options(tmp_path):
    with pytest.raises(ConfigError, match="needs uri"):
        FeastCatalog()
    with pytest.raises(ConfigError, match="entity_type"):
        FeastCatalog(uri="r.db", entity_type="float")
    with pytest.raises(ConfigError, match="table option"):
        FeastCatalog(uri=str(tmp_path / "r.db")).publish(_group())
    with pytest.raises(ConfigError, match="table option"):
        FeastCatalog(uri=str(tmp_path / "r.db"), table="proj.features.fixed").publish(_group())

    assert _catalog(tmp_path).offline_store == {"type": "bigquery", "project_id": "proj"}
    assert FeastCatalog(uri="r.db").offline_store == {"type": "bigquery"}
    _catalog(tmp_path).publish(_group())
    cat = get_catalog(
        CatalogConfig(
            backend="feast",
            uri=str(tmp_path / "registry.db"),
            options={"manifest": "target/manifest.json", "connection": "dwh"},
        )
    )
    source = cat.get("hn.activity").tables["ev"].source
    assert source.options["manifest"] == "target/manifest.json" and source.connection == "dwh"


def _events(n=3000, users=60, seed=0):
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2026-01-01", tz="UTC")
    return pd.DataFrame(
        {
            "user": rng.choice([f"u{i}" for i in range(users)], n).astype(object),
            "ts": start + pd.to_timedelta(rng.integers(0, 60 * 86400, n), unit="s"),
            "v": rng.normal(5, 2, n),
            "kind": rng.choice(["story", "comment"], n),
        }
    )


def test_experiment_builds_the_same_features_from_feast_and_local(tmp_path):
    events = _events()
    main = pd.DataFrame(
        {
            "user": [f"u{i}" for i in range(60)],
            "as_of": pd.Timestamp("2026-02-20 12:00", tz="UTC"),
        }
    )
    local = LocalCatalog(str(tmp_path / "local"))
    local.publish(_group())
    _catalog(tmp_path).publish(_group())
    config = FeaturesConfig(as_of={"column": "as_of"}, groups=["hn.activity:1"])
    tables = {"hn_activity__ev": events}
    a = build_features(main, config, tables=tables, catalog=local).frame
    b = build_features(main, config, tables=tables, catalog=_catalog(tmp_path)).frame
    pd.testing.assert_frame_equal(a, b)
    assert a["hn_activity_ev_count_w30d"].sum() > 0


def test_cli_publish_list_show(tmp_path):
    path = tmp_path / "group.yml"
    path.write_text(yaml.safe_dump(_group().model_dump(mode="json")), encoding="utf-8")
    registry = str(tmp_path / "registry.db")
    runner = CliRunner()
    args = ["--backend", "feast", "--catalog", registry]
    res = runner.invoke(app, ["features", "publish", str(path), *args, "--option", f"table={TABLE}"])
    assert res.exit_code == 0, res.output
    assert "published hn.activity:1" in res.output
    res = runner.invoke(app, ["features", "list", *args])
    assert res.exit_code == 0 and "hn.activity" in res.output, res.output
    res = runner.invoke(app, ["features", "show", "hn.activity:1", *args])
    assert res.exit_code == 0 and "trend" in res.output, res.output
    res = runner.invoke(app, ["features", "publish", str(path), *args, "--option", "table"])
    assert res.exit_code != 0 and "KEY=VALUE" in res.output
