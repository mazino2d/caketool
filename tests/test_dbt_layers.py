"""Two-layer incremental dbt export: daily partials + rollup equal caketool and the full build."""

import numpy as np
import pandas as pd
import pytest
import yaml

from caketool.core import ConfigError, FeatureGroup
from caketool.features.dbt_export import compare_features, export_dbt_model, verify_snapshot
from caketool.features.dbt_layers import approximate_features, export_dbt_layers, partials_name

duckdb = pytest.importorskip("duckdb")
jinja2 = pytest.importorskip("jinja2")

START = pd.Timestamp("2026-01-01", tz="UTC")


def _data(seed=0, n=6000, users=60):
    rng = np.random.default_rng(seed)
    names = [f"u{i}" for i in range(users)]
    seconds = rng.integers(0, 50 * 86400, n)
    seconds[:50] = (seconds[:50] // 86400) * 86400  # exactly at 00:00: belongs to its own day
    events = pd.DataFrame(
        {
            "id": np.arange(n),
            "user": rng.choice(names, n).astype(object),
            "ts": START + pd.to_timedelta(seconds, unit="s"),
            "v": rng.normal(10, 3, n),
            "kind": rng.choice(["a", "b", "it's"], n),
        }
    )
    events.loc[rng.choice(n, 200, replace=False), "v"] = np.nan
    events.loc[rng.choice(n, 30, replace=False), "user"] = None
    events["arrived"] = events["ts"] + pd.to_timedelta(rng.integers(0, 3 * 86400, n), unit="s")
    late = rng.choice(n, 300, replace=False)  # arrive up to 15 days late
    events.loc[late, "arrived"] += pd.to_timedelta(rng.integers(0, 15 * 86400, 300), unit="s")
    m = 800
    posts = pd.DataFrame(
        {
            "author": rng.choice(names + ["solo"], m).astype(object),
            "posted": (START + pd.to_timedelta(rng.integers(0, 50 * 86400, m), unit="s")).tz_localize(None),
            "score": rng.integers(0, 100, m).astype(float),
        }
    )
    return events, posts


def _group(**extra):
    data = {
        "name": "hn.activity",
        "entity": "user",
        "tables": {
            "ev": {
                "source": {"type": "dbt", "table": "events"},
                "key": "user",
                "time_column": "ts",
                "derived": [{"name": "v2", "expr": "v * 2"}],
            },
            "posts": {"source": {"type": "dbt", "table": "posts"}, "key": "author", "time_column": "posted"},
        },
        "aggregations": [
            {"table": "ev", "funcs": ["count"], "windows": ["7d", "30d", None]},
            {
                "table": "ev",
                "columns": ["v", "v2"],
                "funcs": ["sum", "mean", "std", "min", "max", "count"],
                "windows": ["7d", "30d"],
            },
            {"table": "ev", "funcs": ["count"], "where": 'kind == "it\'s"', "prefix": "q", "windows": ["30d"]},
            {"table": "ev", "columns": ["kind"], "funcs": ["nunique"], "windows": ["30d", None]},
            {"table": "posts", "columns": ["score"], "funcs": ["mean", "max"], "windows": ["30d"]},
        ],
        "derived": [{"name": "q_share", "expr": "q_count_w30d / hn_activity_ev_count_w30d"}],
    }
    data.update(extra)
    return FeatureGroup.model_validate(data)


class _RunStarted:
    def strftime(self, fmt):
        return "2026-02-20"


def _render(sql, snapshot_from, snapshot_to, incremental=False):
    values = {"snapshot_from": snapshot_from, "snapshot_to": snapshot_to}
    return (
        jinja2.Environment()
        .from_string(sql)
        .render(
            config=lambda **_: "",
            ref=lambda name: name,
            var=lambda k, d=None: values.get(k, d),
            run_started_at=_RunStarted(),
            is_incremental=lambda: incremental,
        )
    )


class Warehouse:
    """DuckDB standing in for BigQuery under dbt: incremental insert_overwrite by partition."""

    def __init__(self, models):
        self.con = duckdb.connect()
        self.con.execute("SET TimeZone = 'UTC'")
        self.partials, self.features = models

    def tables(self, events, posts):
        for name, frame in (("events", events), ("posts", posts)):
            self.con.register(f"{name}_df", frame)
            self.con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM {name}_df")

    def build_partials(self, snapshot_from, snapshot_to, incremental):
        sql = _render(self.partials.sql, snapshot_from, snapshot_to, incremental)
        name = self.partials.name
        if not incremental:
            self.con.execute(f"CREATE OR REPLACE TABLE {name} AS {sql}")
            return
        new = self.con.execute(sql).df()
        self.con.register("new_df", new)
        self.con.execute(f"DELETE FROM {name} WHERE partial_date IN (SELECT DISTINCT partial_date FROM new_df)")
        self.con.execute(f"INSERT INTO {name} SELECT * FROM new_df")

    def features_for(self, snapshot_from, snapshot_to):
        sql = _render(self.features.sql, snapshot_from, snapshot_to)
        return self.con.execute(sql).df().sort_values(["snapshot_date", "user"]).reset_index(drop=True)

    def table(self, name):
        cols = "user, partial_date"
        return self.con.execute(f"SELECT * FROM {name} ORDER BY {cols}").df()


def _caketool(group, rows, events, posts):
    return verify_snapshot(group, rows, tables={"hn_activity__ev": events, "hn_activity__posts": posts})


def test_two_layers_match_caketool_and_single_model():
    group = _group()
    events, posts = _data()
    models = export_dbt_layers(group, lookback="30d", reload="20d", dialect="duckdb")
    assert [m.name for m in models] == ["hn_activity_partials_v1", "hn_activity_v1"]
    wh = Warehouse(models)
    wh.tables(events.drop(columns="arrived"), posts)
    wh.build_partials("2026-02-05", "2026-02-15", incremental=False)
    # a day's partials are built only once the day is over
    assert pd.Timestamp(wh.table(models[0].name)["partial_date"].max()) == pd.Timestamp("2026-02-14")
    out = wh.features_for("2026-02-05", "2026-02-15")
    assert out.columns.tolist() == ["snapshot_date", "user"] + models[1].features
    assert len(out) > 300 and out["user"].notna().all()
    report = _caketool(group, out, events.drop(columns="arrived"), posts)
    assert report.ok, report.to_dict()

    # the single model gives the same rows and values
    single = export_dbt_model(group, lookback="30d", dialect="duckdb")
    assert single.features == models[1].features
    one = wh.con.execute(_render(single.sql, "2026-02-05", "2026-02-15")).df()
    one = one.sort_values(["snapshot_date", "user"]).reset_index(drop=True)
    assert one[["snapshot_date", "user"]].equals(out[["snapshot_date", "user"]])
    mismatches, _ = compare_features(one, out, single.features, ["snapshot_date", "user"])
    assert not any(mismatches.values()), mismatches


def test_incremental_runs_pick_up_late_and_changed_rows():
    group = _group()
    events, posts = _data(seed=3)
    models = export_dbt_layers(group, lookback="30d", reload="20d", dialect="duckdb")
    wh = Warehouse(models)

    def visible(day):
        cut = pd.Timestamp(day, tz="UTC")
        return events[events["arrived"] < cut].drop(columns="arrived")

    # first run: full build of the partials as of 2026-02-01
    wh.tables(visible("2026-02-01"), posts)
    wh.build_partials("2026-02-01", "2026-02-01", incremental=False)
    # daily runs: late rows arrive, and one value changes within the reload window
    for day in pd.date_range("2026-02-02", "2026-02-12").strftime("%Y-%m-%d"):
        now = visible(day)
        if day == "2026-02-08":
            changed = now["ts"] > pd.Timestamp("2026-02-01", tz="UTC")
            now.loc[changed, "v"] = now.loc[changed, "v"] + 1
            events.loc[events["ts"] > pd.Timestamp("2026-02-01", tz="UTC"), "v"] += 1
        wh.tables(now, posts)
        wh.build_partials(day, day, incremental=True)

    final = visible("2026-02-12")
    out = wh.features_for("2026-02-12", "2026-02-12")
    report = _caketool(group, out, final, posts)
    assert report.ok, report.to_dict()

    # the incremental partials equal a full refresh over the reload window and beyond the late rows
    incremental = wh.table(models[0].name)
    wh.build_partials("2026-02-12", "2026-02-12", incremental=False)
    full = wh.table(models[0].name)
    assert incremental.columns.tolist() == full.columns.tolist()
    assert len(incremental) == len(full)
    num = [c for c in full.columns if c not in ("user", "partial_date") and full[c].dtype != object]
    assert np.allclose(incremental[num].to_numpy(float), full[num].to_numpy(float), equal_nan=True)


def test_rows_older_than_reload_are_missed_until_a_full_refresh():
    group = _group()
    events, posts = _data(seed=5)
    models = export_dbt_layers(group, lookback="30d", reload="1d", dialect="duckdb")
    wh = Warehouse(models)
    early = events[events["ts"] < pd.Timestamp("2026-01-25", tz="UTC")].drop(columns="arrived")
    wh.tables(early.iloc[::2], posts)  # half the rows arrive first
    wh.build_partials("2026-01-30", "2026-01-30", incremental=False)
    wh.tables(early, posts)  # the rest arrive days late, outside the 1-day reload
    wh.build_partials("2026-01-31", "2026-01-31", incremental=True)
    report = _caketool(group, wh.features_for("2026-01-31", "2026-01-31"), early, posts)
    assert not report.ok
    wh.build_partials("2026-01-31", "2026-01-31", incremental=False)
    assert _caketool(group, wh.features_for("2026-01-31", "2026-01-31"), early, posts).ok


def test_bigquery_sql_and_yml():
    group = _group()
    partials, features = export_dbt_layers(group, lookback="30d", reload="30d")
    assert partials.name == partials_name(group)
    # partition pruning: DATE(col), never DATE(TIMESTAMP(col)), and literal bounds
    assert "DATE(r.`ts`) >= DATE_SUB(DATE '{{ snapshot_from }}', INTERVAL 30 DAY)" in partials.sql
    assert "{% if is_incremental() %}" in partials.sql and "HLL_COUNT.INIT(CAST(r.`kind` AS STRING))" in partials.sql
    assert "TIMESTAMP(" not in partials.sql
    assert "{{ ref('hn_activity_partials_v1') }}" in features.sql and "HLL_COUNT.MERGE" in features.sql
    assert "partition_by={'field': 'partial_date', 'data_type': 'date'}" in partials.sql
    meta = yaml.safe_load(features.yml)["models"][0]["config"]["meta"]
    assert FeatureGroup.model_validate(meta["caketool"]).hash == group.hash
    assert meta["caketool_build"]["layers"] == 2 and meta["caketool_build"]["partials"] == partials.name
    assert approximate_features(meta["caketool_build"]) == [
        "hn_activity_ev_kind_nunique_w30d",
        "hn_activity_ev_kind_nunique",
    ]
    doc = yaml.safe_load(partials.yml)["models"][0]
    assert doc["tests"][0]["dbt_utils.unique_combination_of_columns"]["combination_of_columns"] == [
        "user",
        "partial_date",
    ]


def test_only_combinable_groups():
    with pytest.raises(ConfigError, match="whole number of days"):
        export_dbt_layers(_group(aggregations=[{"table": "ev", "funcs": ["count"], "windows": ["36h"]}], derived=[]))
    with pytest.raises(ConfigError, match="whole number of days"):
        export_dbt_layers(_group(), lookback="12h")
    with pytest.raises(ConfigError, match="reload 'soon'"):
        export_dbt_layers(_group(), reload="soon")
    untimed = _group(
        tables={"ev": {"source": {"type": "dbt", "table": "events"}, "key": "user"}},
        aggregations=[{"table": "ev", "funcs": ["count"]}],
        derived=[],
    )
    with pytest.raises(ConfigError, match="time_column"):
        export_dbt_layers(untimed)


def test_verify_tolerates_approximate_nunique():
    a = pd.DataFrame({"k": [1, 2], "n": [100.0, 3.0]})
    b = pd.DataFrame({"n": [101.0, 3.0]})
    assert compare_features(a, b, ["n"], ["k"], exact={"n"})[0] == {"n": 1}
    assert compare_features(a, b, ["n"], ["k"], approximate={"n"})[0] == {"n": 0}
    b = pd.DataFrame({"n": [110.0, 3.0]})
    assert compare_features(a, b, ["n"], ["k"], approximate={"n"})[0] == {"n": 1}


def test_cli_export_layers_and_verify_reads_approximate(tmp_path, monkeypatch):
    import json

    from typer.testing import CliRunner

    from caketool.cli import app
    from caketool.features import LocalCatalog

    LocalCatalog(str(tmp_path / "cat")).publish(_group())
    runner = CliRunner()
    out = tmp_path / "models"
    args = ["features", "export", "hn.activity", "--catalog", str(tmp_path / "cat"), "--out", str(out)]
    result = runner.invoke(app, [*args, "--layers", "2", "--reload", "45d"])
    assert result.exit_code == 0, result.output
    assert sorted(p.name for p in out.iterdir()) == [
        "hn_activity_partials_v1.sql",
        "hn_activity_partials_v1.yml",
        "hn_activity_v1.sql",
        "hn_activity_v1.yml",
    ]
    assert "INTERVAL 45 DAY" in (out / "hn_activity_partials_v1.sql").read_text()
    assert runner.invoke(app, [*args, "--layers", "3"]).exit_code == 1

    meta = yaml.safe_load((out / "hn_activity_v1.yml").read_text())["models"][0]["config"]["meta"]
    node = {
        "resource_type": "model",
        "name": "hn_activity_v1",
        "relation_name": "p.d.hn_activity_v1",
        "config": {"meta": meta},
    }
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"nodes": {"model.x.hn_activity_v1": node}}))

    class Job:
        def to_dataframe(self):
            return pd.DataFrame()

    class BigQuery:
        pass

    BigQuery.Client = lambda **_: type("C", (), {"query": lambda self, sql: Job()})()
    seen = {}
    monkeypatch.setattr("caketool.data.bigquery.bigquery_module", lambda: BigQuery)
    monkeypatch.setattr(
        "caketool.features.dbt_export.verify_snapshot", lambda g, r, **kw: seen.update(kw) or verify_snapshot(g, r)
    )
    verify = ["features", "verify", "hn.activity", "--backend", "local", "--catalog", str(tmp_path / "cat")]
    runner.invoke(app, [*verify, "--manifest", str(manifest)])
    assert seen["approximate"] == ["hn_activity_ev_kind_nunique_w30d", "hn_activity_ev_kind_nunique"]

    # The catalog's definition must be the one the dbt model was generated from.
    other = _group().model_copy(update={"derived": []})
    LocalCatalog(str(tmp_path / "other")).publish(other)
    seen.clear()
    verify = ["features", "verify", "hn.activity", "--backend", "local", "--catalog", str(tmp_path / "other")]
    result = runner.invoke(app, [*verify, "--manifest", str(manifest)])
    assert result.exit_code == 1 and "another definition" in result.output, result.output
    assert not seen  # refused before recomputing anything
