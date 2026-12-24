"""Batch scoring from dbt snapshots (train = serve) and `features evaluate`."""

import json

import numpy as np
import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

from caketool.cli import app
from caketool.core import ConfigError, FeatureGroup, load_config
from caketool.core.errors import SchemaError
from caketool.features import LocalCatalog
from caketool.features.dbt_layers import export_dbt_layers
from caketool.features.evaluation import evaluate_features
from caketool.features.store import GroupSnapshots
from caketool.pipelines import run_training_pipeline
from caketool.serving import Predictor

duckdb = pytest.importorskip("duckdb")
jinja2 = pytest.importorskip("jinja2")

START = pd.Timestamp("2026-01-01", tz="UTC")
DAY = "2026-02-20"


def _events(seed=0, n=8000, users=200):
    rng = np.random.default_rng(seed)
    weights = rng.gamma(0.6, 1.0, users)
    names = np.array([f"u{i}" for i in range(users)])
    return pd.DataFrame(
        {
            "user": rng.choice(names, n, p=weights / weights.sum()).astype(object),
            "ts": START + pd.to_timedelta(rng.integers(0, 50 * 86400, n), unit="s"),
            "v": rng.normal(5, 2, n),
            "kind": rng.choice(["story", "comment", "poll"], n, p=[0.3, 0.65, 0.05]),
        }
    )


def _group(windows=("7d", "30d")):
    return FeatureGroup.model_validate(
        {
            "name": "hn.activity",
            "entity": "user",
            "tables": {"ev": {"source": {"type": "dbt", "table": "events"}, "key": "user", "time_column": "ts"}},
            "aggregations": [
                {"table": "ev", "funcs": ["count"], "windows": list(windows)},
                {"table": "ev", "columns": ["v"], "funcs": ["mean", "max"], "windows": ["30d"]},
                {"table": "ev", "columns": ["kind"], "funcs": ["nunique"], "windows": ["30d"]},
            ],
            "derived": [
                {"name": "trend", "expr": f"hn_activity_ev_count_w{windows[0]} / hn_activity_ev_count_w30d"},
                {"name": "busy", "expr": "hn_activity_ev_count_w30d + 1"},  # 1, not missing, without rows
            ],
        }
    )


def _main(events, seed=1):
    """Users x as_of days (afternoons), labelled by their recent activity."""
    rng = np.random.default_rng(seed)
    rows = []
    for day in pd.date_range("2026-02-05", "2026-02-15", freq="2D", tz="UTC"):
        recent = events[(events.ts < day) & (events.ts >= day - pd.Timedelta("7D"))].groupby("user").size()
        for user in rng.choice(events.user.unique(), 120, replace=False):
            n = recent.get(user, 0)
            p = 1 / (1 + np.exp(-(n - 4) / 2))
            rows.append({"user": user, "as_of": day + pd.Timedelta("15h"), "y": int(rng.random() < p)})
    return pd.DataFrame(rows)


class _Client:
    """BigQuery stand-in: runs the store's queries in DuckDB."""

    def __init__(self, con):
        self.con, self.queries = con, []

    def query(self, sql):
        self.queries.append(sql)
        con = self.con

        class Job:
            def to_dataframe(self):
                return con.execute(sql.replace("`", '"')).df()

        return Job()


def _warehouse(group, events, days, tmp_path, lookback="30d", tamper=False):
    """Build the group's two dbt models in DuckDB for ``days``; return a GroupSnapshots over them."""
    partials, features = export_dbt_layers(group, lookback=lookback, reload="10d", dialect="duckdb")
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    con.register("events_df", events)
    con.execute("CREATE TABLE events AS SELECT * FROM events_df")

    def render(sql, start, end):
        values = {"snapshot_from": start, "snapshot_to": end}
        return (
            jinja2.Environment()
            .from_string(sql)
            .render(
                config=lambda **_: "",
                ref=lambda n: n if n == "events" else f'"p.d.{n}"',
                var=lambda k, d=None: values.get(k, d),
                run_started_at=pd.Timestamp(end),
                is_incremental=lambda: False,
            )
        )

    con.execute(f'CREATE TABLE "p.d.{partials.name}" AS {render(partials.sql, days[0], days[-1])}')
    con.execute(f'CREATE TABLE "p.d.{features.name}" AS {render(features.sql, days[0], days[-1])}')
    meta = yaml.safe_load(features.yml)["models"][0]["config"]["meta"]
    if tamper:
        meta["caketool"]["aggregations"][0]["windows"] = ["1d"]
    node = {"resource_type": "model", "name": features.name, "relation_name": f"p.d.{features.name}"}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"nodes": {"m": {**node, "config": {"meta": meta}}}}))
    return GroupSnapshots(manifest, client=_Client(con))


@pytest.fixture
def trained(tmp_path):
    events = _events()
    group = _group()
    catalog = LocalCatalog(str(tmp_path / "catalog"))
    catalog.publish(group)
    main = _main(events)
    cfg = load_config(
        {
            "name": "churn",
            "task": "binary",
            "data": {"target": "y", "group_column": "user", "time_column": "as_of"},
            "split": {"method": "group"},
            "model": {"type": "sklearn"},
            "tracking": {"uri": str(tmp_path / ".caketool")},
            "registry": {"uri": str(tmp_path / ".caketool")},
            "features": {
                "as_of": {"column": "as_of", "granularity": "day"},
                "groups": ["hn.activity:1"],
                "catalog": {"uri": catalog.uri},
                "tables": {"mine": {"source": {"uri": "unused.csv"}, "key": "user", "time_column": "ts"}},
                "aggregations": [{"table": "mine", "funcs": ["count"], "windows": ["3d"], "on": "user"}],
                "derived": [{"name": "own_ratio", "expr": "mine_count_w3d / (hn_activity_ev_count_w7d + 1)"}],
            },
        }
    )
    tables = {"hn_activity__ev": events, "mine": events}
    result = run_training_pipeline(cfg, main, promote_to="prod", tables=tables)
    return cfg, events, group, tables, result, tmp_path


def test_scoring_from_snapshots_equals_scoring_from_raw(trained):
    cfg, events, group, tables, result, tmp_path = trained
    assert result.metrics["test.auc"] > 0.6
    store = _warehouse(group, events, ["2026-02-18", DAY], tmp_path)
    # every user, including ones with no rows in the last 30 days (not in the snapshot)
    users = [f"u{i}" for i in range(220)]
    score = pd.DataFrame({"user": users, "as_of": pd.Timestamp(DAY, tz="UTC") + pd.Timedelta("9h")})
    raw = Predictor.from_registry("churn@prod", tmp_path / ".caketool", tables=tables)
    snap = Predictor.from_registry(
        "churn@prod", tmp_path / ".caketool", tables={"mine": events}, snapshots=store, snapshot_date=DAY
    )
    a, b = raw.build(score), snap.build(score)
    features = [c for c in a.columns if c.startswith(("hn_", "trend", "busy", "mine", "own"))]
    assert (b.loc[b["hn_activity_ev_count_w30d"] == 0, "busy"] == 1).all()
    pd.testing.assert_frame_equal(a[features], b[features], check_dtype=False, rtol=1e-9)
    np.testing.assert_allclose(raw.predict_score(score), snap.predict_score(score), rtol=1e-12)
    read = snap.last_snapshots.groups["hn.activity:1"]
    assert read["snapshot_date"] == DAY and read["relation"] == "p.d.hn_activity_v1"
    assert read["not_in_snapshot"] > 0  # users inactive for 30 days: counts 0, the rest missing

    # the latest snapshot by default
    latest = Predictor.from_registry("churn@prod", tmp_path / ".caketool", tables={"mine": events}, snapshots=store)
    latest.build(score)
    assert latest.last_snapshots.groups["hn.activity:1"]["snapshot_date"] == DAY
    # a missing snapshot is an error
    missing = Predictor.from_registry(
        "churn@prod", tmp_path / ".caketool", tables={"mine": events}, snapshots=store, snapshot_date="2026-03-01"
    )
    with pytest.raises(SchemaError, match="no rows for snapshot_date 2026-03-01"):
        missing.build(score)
    with pytest.raises(SchemaError, match="lack 'user'"):
        snap.build(score.drop(columns="user"))


def test_snapshot_guards(trained, tmp_path):
    cfg, events, group, tables, result, path = trained
    # an export of another definition of the group is refused
    tampered = _warehouse(group, events, [DAY], tmp_path, tamper=True)
    p = Predictor.from_registry("churn@prod", path / ".caketool", tables={"mine": events}, snapshots=tampered)
    with pytest.raises(ConfigError, match="hash differs"):
        p.build(pd.DataFrame({"user": ["u1"], "as_of": [pd.Timestamp(DAY, tz="UTC")]}))


def test_missing_entities_need_windows_within_lookback(tmp_path):
    from caketool.core.config import FeaturesConfig
    from caketool.features.store import fill_from_snapshots

    events = _events()
    group = _group(windows=("7d", "60d"))  # longer than the 30-day lookback
    group = group.model_copy(update={"derived": [], "aggregations": group.aggregations[:1]})
    catalog = LocalCatalog(str(tmp_path / "cat"))
    catalog.publish(group)
    store = _warehouse(group, events, [DAY], tmp_path)
    cfg = FeaturesConfig(as_of={"column": "as_of"}, groups=[group.ref], catalog={"uri": catalog.uri})
    active = pd.DataFrame({"user": ["u0"], "as_of": [pd.Timestamp(DAY, tz="UTC")]})
    frame, rest, read = fill_from_snapshots(active, cfg, store, DAY)
    assert read.groups[group.ref]["not_in_snapshot"] == 0 and not rest.groups
    unknown = pd.DataFrame({"user": ["nobody"], "as_of": [pd.Timestamp(DAY, tz="UTC")]})
    with pytest.raises(SchemaError, match="longer than its lookback"):
        fill_from_snapshots(unknown, cfg, store, DAY)


def test_evaluate_features(trained):
    cfg, events, group, tables, result, tmp_path = trained
    main = _main(events)
    rng = np.random.default_rng(3)
    main["noise"] = rng.normal(size=len(main))
    # baseline: noise only; new: the group and the experiment's own features
    new = ["hn.activity", "mine_count_w3d", "own_ratio"]
    report = evaluate_features(cfg, new, df=main, tables=tables, folds=4)
    assert report.metric == "auc" and len(report.baseline) == 4 and report.baseline_features == 1
    assert report.delta_mean > 0.05 and report.wins == 4
    names = [f["name"] for f in report.new_features]
    assert "hn_activity_ev_count_w7d" in names and "trend" in names
    assert all(0 <= f["missing_rate"] <= 1 for f in report.new_features)
    assert any(f["psi"] is not None for f in report.new_features)
    assert report.groups == ["hn.activity:1"]
    noise = evaluate_features(cfg, ["noise"], df=main, tables=tables, folds=4)
    assert abs(noise.delta_mean) < 0.03
    assert "delta" in noise.summary() and noise.to_dict()["folds"] == 4
    with pytest.raises(ConfigError, match="neither a feature"):
        evaluate_features(cfg, ["nope"], df=main, tables=tables, folds=4)


def test_evaluate_cli(tmp_path):
    rng = np.random.default_rng(0)
    n = 600
    df = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    df["y"] = (df["a"] + 0.3 * rng.normal(size=n) > 0).astype(int)
    df.to_csv(tmp_path / "d.csv", index=False)
    config = tmp_path / "c.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "name": "x",
                "task": "binary",
                "data": {"source": {"uri": str(tmp_path / "d.csv")}, "target": "y"},
                "model": {"type": "sklearn"},
            }
        )
    )
    out = tmp_path / "r.json"
    result = CliRunner().invoke(
        app, ["features", "evaluate", str(config), "--new", "a", "--folds", "3", "--json", str(out)]
    )
    assert result.exit_code == 0, result.output
    report = json.loads(out.read_text())
    assert report["folds"] == 3 and report["delta_mean"] > 0.2 and report["wins"] == 3


def test_evaluate_ignores_row_order(trained):
    cfg, events, group, tables, result, tmp_path = trained
    main = _main(events)
    main["noise"] = np.random.default_rng(3).normal(size=len(main))
    new = ["hn.activity", "mine_count_w3d", "own_ratio"]
    # stratified folds (no group column) assign rows by position
    cfg = cfg.model_copy(update={"data": cfg.data.model_copy(update={"group_column": None})})
    a = evaluate_features(cfg, new, df=main, tables=tables, folds=3)
    b = evaluate_features(cfg, new, df=main.sample(frac=1, random_state=7), tables=tables, folds=3)
    assert a.baseline == b.baseline and a.candidate == b.candidate


def test_predict_cli_reads_snapshots(trained, monkeypatch):
    cfg, events, group, tables, result, tmp_path = trained
    store = _warehouse(group, events, [DAY], tmp_path)
    seen = {}

    def fake_store(manifest, project=None, location=None):
        seen.update(manifest=manifest, project=project, location=location)
        return store

    monkeypatch.setattr("caketool.features.store.GroupSnapshots", fake_store)
    users = pd.DataFrame({"user": [f"u{i}" for i in range(30)], "as_of": pd.Timestamp(DAY, tz="UTC")})
    users.to_parquet(tmp_path / "users.parquet")
    events.to_csv(tmp_path / "events.csv", index=False)
    out = tmp_path / "scores.csv"
    args = [
        "predict",
        "churn@prod",
        "-i",
        str(tmp_path / "users.parquet"),
        "-o",
        str(out),
        "--id",
        "user",
        "--table",
        f"mine={tmp_path / 'events.csv'}",
        "--snapshots",
        "m.json",
        "--snapshot-date",
        DAY,
        "--project",
        "p",
        "--uri",
        str(tmp_path / ".caketool"),
    ]
    res = CliRunner().invoke(app, args)
    assert res.exit_code == 0, res.output
    assert seen == {"manifest": "m.json", "project": "p", "location": None}
    scores = pd.read_csv(out)
    raw = Predictor.from_registry("churn@prod", tmp_path / ".caketool", tables=tables)
    np.testing.assert_allclose(scores["score"].to_numpy(), raw.predict_score(users), rtol=1e-9)
