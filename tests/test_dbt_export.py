"""dbt export of feature groups, day-granular as_of, SQL literals and verify."""

import json

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from caketool.cli import app
from caketool.core import ConfigError, FeatureGroup, FeaturesConfig
from caketool.features import LocalCatalog, build_features
from caketool.features.build import floor_day
from caketool.features.dbt_export import (
    _OneGroup,
    compare_features,
    export_dbt_model,
    model_name,
    snapshot_sql,
    verify_snapshot,
)
from caketool.features.sql import DIALECTS, sql_literal

duckdb = pytest.importorskip("duckdb")
jinja2 = pytest.importorskip("jinja2")


def _events(n=3000, users=80, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "user": rng.choice([f"u{i}" for i in range(users)], n),
            "ts": pd.Timestamp("2026-01-01", tz="UTC") + pd.to_timedelta(rng.integers(0, 60 * 86400, n), unit="s"),
            "v": rng.normal(size=n),
            "kind": rng.choice(["a", "b", "it's"], n),
        }
    )


def _group(**extra):
    data = {
        "name": "hn.activity",
        "entity": "user",
        "owner": "team",
        "description": "Activity.",
        "tables": {"ev": {"source": {"type": "dbt", "table": "events"}, "key": "user", "time_column": "ts"}},
        "aggregations": [
            {"table": "ev", "columns": ["v"], "funcs": ["sum", "mean", "count", "std"], "windows": [None, "7d"]},
            {"table": "ev", "funcs": ["count"], "where": 'kind == "it\'s"', "prefix": "q_events", "windows": ["30d"]},
            {"table": "ev", "columns": ["kind"], "funcs": ["nunique"]},
        ],
        "derived": [{"name": "ratio", "expr": "q_events_count_w30d / hn_activity_ev_v_count"}],
    }
    data.update(extra)
    return FeatureGroup.model_validate(data)


class _RunStarted:
    def strftime(self, fmt):
        return "2026-02-20"


def _render(sql, snapshot_from="2026-02-10", snapshot_to="2026-02-20"):
    values = {"snapshot_from": snapshot_from, "snapshot_to": snapshot_to}
    return (
        jinja2.Environment()
        .from_string(sql)
        .render(
            config=lambda **_: "",
            ref=lambda name: name,
            source=lambda s, t: f"{s}__{t}",
            var=lambda k, d=None: values.get(k, d),
            run_started_at=_RunStarted(),
        )
    )


def _run(model, events, **dates):
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")  # as BigQuery: zoned times compare in UTC
    con.register("events", events)
    return con.execute(_render(model.sql, **dates)).df().sort_values(["snapshot_date", "user"]).reset_index(drop=True)


def test_floor_day():
    zoned = pd.Series(pd.to_datetime(["2026-01-01 23:30"]).tz_localize("Asia/Ho_Chi_Minh"))
    assert floor_day(zoned).iloc[0] == pd.Timestamp("2026-01-01")
    assert floor_day(pd.Series([1.7, -0.5])).tolist() == [1.0, -1.0]
    assert floor_day("2026-03-04T15:00:00Z") == pd.Timestamp("2026-03-04")
    assert floor_day(2.5) == 2.0


def test_granularity_day_excludes_same_day_events():
    ev = pd.DataFrame(
        {
            "user": ["a", "a", "a"],
            "ts": pd.to_datetime(["2026-01-01 10:00", "2026-01-02 00:00", "2026-01-02 08:00"]).tz_localize("UTC"),
        }
    )
    main = pd.DataFrame({"user": ["a"], "d": [pd.Timestamp("2026-01-02 12:00", tz="UTC")]})
    for engine in ["pandas", "duckdb"]:
        for granularity, inclusive, expected in [(None, False, 3), ("day", False, 1), ("day", True, 2)]:
            config = FeaturesConfig(
                engine=engine,
                as_of={"column": "d", "granularity": granularity, "inclusive": inclusive},
                tables={"ev": {"source": {"uri": "x.csv"}, "key": "user", "time_column": "ts"}},
                aggregations=[{"table": "ev", "funcs": ["count"], "on": "user"}],
            )
            frame = build_features(main, config, tables={"ev": ev}).frame
            assert frame["ev_count"].iloc[0] == expected, (engine, granularity, inclusive)
            assert frame["d"].iloc[0] == main["d"].iloc[0]  # the main table is unchanged


def test_granularity_value_and_hash_stability():
    assert "granularity" not in FeaturesConfig(as_of={"value": 0}).model_dump(mode="json")["as_of"]
    assert FeaturesConfig(as_of={"value": 0, "granularity": "day"}).model_dump()["as_of"]["granularity"] == "day"
    config = FeaturesConfig(as_of={"value": "2026-01-02T12:00:00", "granularity": "day"})
    from caketool.features.build import floor_as_of

    _, floored = floor_as_of(pd.DataFrame({"x": [1]}), config)
    assert floored.as_of.value == "2026-01-02T00:00:00"


def test_sql_literal():
    bq, dd = DIALECTS["bigquery"], DIALECTS["duckdb"]
    assert sql_literal("it's \\ x\n", bq) == "'it\\'s \\\\ x\\n'"
    assert sql_literal("it's", dd) == "'it''s'"
    assert sql_literal(None, bq) == "NULL"
    assert sql_literal(True, dd) == "TRUE"
    assert sql_literal(3, bq) == "3"
    assert sql_literal(1.5, bq) == "1.5"
    with pytest.raises(ConfigError):
        sql_literal(float("nan"), bq)


def test_export_sql_and_yml():
    group = _group()
    model = export_dbt_model(group)
    assert model.name == model_name(group) == "hn_activity_v1"
    assert '{{ ref("events") }}' in model.sql
    assert "insert_overwrite" in model.sql and "GENERATE_DATE_ARRAY" in model.sql
    assert "@" not in model.sql.split("\n", 3)[3]  # literals are inline, no query parameters
    assert group.hash[:12] in model.sql
    doc = __import__("yaml").safe_load(model.yml)["models"][0]
    meta = doc["config"]["meta"]["caketool"]
    assert FeatureGroup.model_validate(meta).hash == group.hash
    assert [c["name"] for c in doc["columns"]][:2] == ["snapshot_date", "user"]
    assert model.features == [c["name"] for c in doc["columns"]][2:]
    assert model.features[-1] == "ratio"


def test_export_sources_and_errors():
    source = _group(tables={"ev": {"source": {"type": "dbt", "table": "hn.items"}, "key": "user", "time_column": "ts"}})
    assert '{{ source("hn", "items") }}' in export_dbt_model(source).sql
    bq = _group(tables={"ev": {"source": {"type": "bigquery", "table": "p.d.t"}, "key": "user", "time_column": "ts"}})
    assert "`p.d.t`" in export_dbt_model(bq).sql
    files = _group(tables={"ev": {"source": {"uri": "ev.csv"}, "key": "user", "time_column": "ts"}})
    with pytest.raises(ConfigError, match="dbt source"):
        export_dbt_model(files)
    untimed = _group(
        tables={"ev": {"source": {"type": "dbt", "table": "events"}, "key": "user"}},
        aggregations=[{"table": "ev", "funcs": ["count"]}],
        derived=[],
    )
    with pytest.raises(ConfigError, match="time_column"):
        export_dbt_model(untimed)
    with pytest.raises(ConfigError, match="lookback"):
        export_dbt_model(_group(), lookback="soon")


def test_export_matches_caketool():
    """The exported model, run in DuckDB, equals caketool's pandas engine row for row."""
    group, events = _group(), _events()
    model = export_dbt_model(group, lookback="30d", dialect="duckdb")
    out = _run(model, events)
    assert out.columns.tolist() == ["snapshot_date", "user"] + model.features
    assert len(out) == len(out.drop_duplicates(["snapshot_date", "user"])) > 0
    report = verify_snapshot(group, out, tables={"hn_activity__ev": events})
    assert report.ok, report.to_dict()
    # every entity active in the 30 days before a snapshot has a row, and only those
    snap = pd.Timestamp("2026-02-15", tz="UTC")
    active = events[(events.ts < snap) & (events.ts >= snap - pd.Timedelta("30d"))].user.unique()
    day = out[pd.to_datetime(out.snapshot_date) == pd.Timestamp("2026-02-15")]
    assert sorted(day.user) == sorted(active)


def test_verify_detects_tampering():
    group, events = _group(), _events(seed=1)
    out = _run(export_dbt_model(group, lookback="30d", dialect="duckdb"), events, snapshot_from="2026-02-20")
    out.loc[0, "hn_activity_ev_v_sum"] += 1e-3
    out.loc[1, "hn_activity_ev_v_count"] += 1
    report = verify_snapshot(group, out, tables={"hn_activity__ev": events})
    assert not report.ok
    assert report.mismatches["hn_activity_ev_v_sum"] == 1
    assert report.mismatches["hn_activity_ev_v_count"] == 1
    assert report.examples[0]["feature"] == "hn_activity_ev_v_sum"
    assert not verify_snapshot(group, out.iloc[:0]).ok


def test_compare_features_tolerance():
    a = pd.DataFrame({"k": [1, 2, 3], "f": [1.0, np.nan, 3.0], "c": [1.0, 2.0, 0.0]})
    b = pd.DataFrame({"f": [1.0 + 1e-12, np.nan, np.nan], "c": [1.0, 2.0, 1e-12]})
    mismatches, examples = compare_features(a, b, ["f", "c", "missing"], ["k"], exact={"c"})
    assert mismatches == {"f": 1, "c": 1, "missing": 3}
    assert examples[0]["k"] == "3" and examples[0]["feature"] == "f" and np.isnan(examples[0]["caketool"])


def test_snapshot_sql():
    sql = snapshot_sql("p.d.t", "user", 100, None)
    assert "MAX(`snapshot_date`)" in sql and "FARM_FINGERPRINT" in sql and sql.endswith("LIMIT 100")
    assert "DATE '2026-01-02'" in snapshot_sql("p.d.t", "user", 5, "2026-01-02")


def test_export_and_verify_cli(tmp_path, monkeypatch):
    group = _group()
    catalog = LocalCatalog(str(tmp_path / "catalog"))
    catalog.publish(group)
    runner = CliRunner()
    out = tmp_path / "models"
    result = runner.invoke(
        app, ["features", "export", "hn.activity", "--catalog", str(tmp_path / "catalog"), "--out", str(out)]
    )
    assert result.exit_code == 0, result.output
    assert (out / "hn_activity_v1.sql").exists() and (out / "hn_activity_v1.yml").exists()

    events = _events()
    rows = _run(export_dbt_model(group, dialect="duckdb"), events, snapshot_from="2026-02-20")
    queries = []

    class Job:
        def to_dataframe(self):
            return rows

    class Client:
        def __init__(self, **_):
            pass

        def query(self, sql):
            queries.append(sql)
            return Job()

    class BigQuery:
        pass

    BigQuery.Client = Client

    manifest = tmp_path / "manifest.json"
    node = {"resource_type": "model", "name": "hn_activity_v1", "relation_name": "`p`.`features`.`hn_activity_v1`"}
    manifest.write_text(json.dumps({"nodes": {"model.x.hn_activity_v1": node}}))
    monkeypatch.setattr("caketool.data.bigquery.bigquery_module", lambda: BigQuery)
    monkeypatch.setattr(
        "caketool.features.dbt_export.verify_snapshot",
        lambda g, r, **kw: verify_snapshot(g, r, tables={"hn_activity__ev": events}),
    )
    args = ["features", "verify", "hn.activity", "--backend", "local", "--catalog", str(tmp_path / "catalog")]
    result = runner.invoke(app, [*args, "--manifest", str(manifest)])
    assert result.exit_code == 0, result.output
    assert "p.features.hn_activity_v1" in queries[0] and "ok:" in result.output
    rows.loc[0, "hn_activity_ev_v_mean"] = 99.0
    result = runner.invoke(app, [*args, "--relation", "p.d.t"])
    assert result.exit_code == 1 and "MISMATCH hn_activity_ev_v_mean" in result.output
    result = runner.invoke(app, [*args, "--relation", "p.d.t", "--engine", "bigquery"])
    assert result.exit_code == 1 and "--scratch-dataset" in result.output
    seen = {}
    monkeypatch.setattr(
        "caketool.features.dbt_export.verify_snapshot",
        lambda g, r, **kw: seen.update(kw) or verify_snapshot(g, r, tables={"hn_activity__ev": events}),
    )
    rows.loc[0, "hn_activity_ev_v_mean"] = float("nan")
    flags = ["--relation", "p.d.t", "--engine", "bigquery", "--scratch-dataset", "tmp", "--project", "p"]
    runner.invoke(app, [*args, *flags])
    assert seen["connection"] == "verify"
    assert seen["connections"]["verify"].options == {"project": "p", "scratch_dataset": "tmp"}


def test_dbt_catalog_hash_ignores_bindings(tmp_path):
    group = _group()
    bound = group.model_copy(
        update={
            "tables": {
                "ev": group.tables["ev"].model_copy(
                    update={
                        "source": group.tables["ev"].source.model_copy(
                            update={"options": {"manifest": "m.json"}, "connection": "bq"}
                        )
                    }
                )
            }
        }
    )
    assert bound.hash == group.hash
    assert _OneGroup(group).get("hn.activity", 1).ref == "hn.activity:1"


def test_bigquery_sums_are_exact():
    """FLOAT64 sums differ run to run in BigQuery: sums, means and std go through BIGNUMERIC."""
    from caketool.features.dbt_export import export_dbt_model

    sql = export_dbt_model(_group()).sql
    assert "SUM(CAST(IF(IS_NAN(CAST(r.`v` AS FLOAT64))" in sql and "AS BIGNUMERIC)" in sql
    assert "STDDEV_SAMP(CAST(IF(IS_NAN" in sql and "AVG(CAST(IF(IS_NAN" in sql
    assert "BIGNUMERIC" not in export_dbt_model(_group(), dialect="duckdb").sql
