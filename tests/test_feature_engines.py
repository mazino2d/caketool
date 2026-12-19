"""Engine conformance (pandas vs SQL) and the BigQuery engine/source with a fake client."""

import types

import numpy as np
import pandas as pd
import pytest

from caketool.core import ConfigError, FeaturesConfig, SourceConfig, load_config
from caketool.data import open_source
from caketool.features import build_features, build_plan
from caketool.features.expr import parse_expr
from caketool.features.sql import DIALECTS, Params, TimeSpec, compile_expr, compile_plan

duckdb = pytest.importorskip("duckdb")


def _data(seed=0, n_main=60, n_tx=600):
    rng = np.random.default_rng(seed)
    main = pd.DataFrame(
        {
            "cid": rng.integers(0, 70, n_main),  # some customers have no rows, some repeat
            "asof_num": rng.integers(-20, 20, n_main),
            "asof_dt": pd.Timestamp("2024-03-01") + pd.to_timedelta(rng.integers(-60, 60, n_main), unit="D"),
            "income": rng.choice([0.0, 1000.0, 2500.0, np.nan], n_main),
        }
    )
    tx = pd.DataFrame(
        {
            "cid": rng.integers(0, 60, n_tx),
            "t": rng.integers(-100, 50, n_tx),
            "ts": pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 120 * 24, n_tx), unit="h"),
            "amt": np.where(rng.random(n_tx) < 0.1, np.nan, rng.normal(100, 50, n_tx).round(2)),
            "qty": rng.integers(0, 5, n_tx),
            "kind": rng.choice(["a", "b", "it's", None], n_tx),
            "bid": np.arange(n_tx),
        }
    )
    balance = pd.DataFrame(
        {"bid": rng.integers(0, n_tx, 3 * n_tx), "dpd": rng.choice([0.0, 0.0, 5.0, 30.0, np.nan], 3 * n_tx)}
    )
    return main, {"tx": tx, "balance": balance}


TABLES = {
    "tx": {
        "source": {"uri": "unused.csv"},
        "key": "cid",
        "time_column": "t",
        "derived": [
            {"name": "is_a", "expr": "kind == 'a'"},
            {"name": "unit", "expr": "amt / qty"},
            {"name": "safe", "expr": "coalesce(amt, 0) + log1p(qty) - sqrt(abs(amt)) + exp(qty / 10)"},
            {"name": "bounded", "expr": "clip(amt, 50, 150)"},
            {"name": "lg", "expr": "least(amt, qty * 30) + greatest(amt, 120)"},
            {"name": "cond", "expr": "1 if kind in ['a', \"it's\"] else (2 if isnull(kind) else 3)"},
            {"name": "neg", "expr": "-amt if not (qty >= 2 and amt > 100) else floor(amt) + ceil(qty / 3)"},
            {"name": "lgv", "expr": "log(amt)"},
        ],
    },
    "balance": {"source": {"uri": "unused.csv"}, "key": "bid"},
}

AGG_ALL = {
    "table": "tx",
    "columns": ["amt", "qty", "is_a", "unit", "safe", "bounded", "lg", "cond", "neg", "lgv"],
    "funcs": ["mean", "sum", "min", "max", "std", "count", "nunique"],
}

PLANS = {
    "no_time": {"aggregations": [AGG_ALL, {"table": "tx", "funcs": ["count"], "prefix": "n"}]},
    "where": {
        "aggregations": [
            {"table": "tx", "columns": ["amt"], "funcs": ["sum", "max"], "where": 'kind == "it\'s" or qty > 3'},
            {"table": "tx", "funcs": ["count"], "where": "kind not in ['a', 'b']", "prefix": "other"},
        ]
    },
    "constant_as_of": {
        "as_of": {"value": 0},
        "aggregations": [{**AGG_ALL, "windows": [None, 30, 7.5]}],
    },
    "constant_inclusive": {
        "as_of": {"value": 0, "inclusive": True},
        "aggregations": [{"table": "tx", "columns": ["amt"], "funcs": ["sum", "count"], "windows": [None, 10]}],
    },
    "per_row_numeric": {
        "as_of": {"column": "asof_num"},
        "aggregations": [{**AGG_ALL, "windows": [None, 25]}],
    },
    "per_row_datetime": {
        "as_of": {"column": "asof_dt"},
        "tables": {**TABLES, "tx": {**TABLES["tx"], "time_column": "ts"}},
        "aggregations": [
            {"table": "tx", "columns": ["amt", "is_a"], "funcs": ["mean", "count"], "windows": [None, "30d", "36h"]}
        ],
    },
    "constant_datetime": {
        "as_of": {"value": "2024-03-15"},
        "tables": {**TABLES, "tx": {**TABLES["tx"], "time_column": "ts"}},
        "aggregations": [{"table": "tx", "columns": ["amt"], "funcs": ["sum", "max"], "windows": [None, "14d"]}],
    },
    "nested": {
        "aggregations": [
            {"table": "balance", "columns": ["dpd"], "funcs": ["max", "mean", "count"], "into": "tx"},
            {"table": "balance", "funcs": ["count"], "into": "tx", "prefix": "bb_rows"},
            {
                "table": "tx",
                "columns": ["balance_dpd_max", "balance_dpd_count", "bb_rows_count"],
                "funcs": ["mean", "max"],
            },
        ]
    },
    "derived_main": {
        "aggregations": [{"table": "tx", "columns": ["amt"], "funcs": ["sum"]}],
        "derived": [{"name": "per_income", "expr": "tx_amt_sum / income"}],
    },
}


def _cfg(spec):
    return FeaturesConfig.model_validate({"tables": TABLES, **spec})


@pytest.mark.parametrize("name", list(PLANS))
def test_duckdb_matches_pandas(name):
    main, tables = _data()
    cfg = _cfg(PLANS[name])
    expected = build_features(main, cfg, tables=tables).frame
    actual = build_features(main, cfg.model_copy(update={"engine": "duckdb"}), tables=tables).frame
    assert list(actual.columns) == list(expected.columns)
    pd.testing.assert_frame_equal(actual, expected, check_exact=False, rtol=1e-9, atol=1e-9, check_dtype=False)


def test_hostile_names_and_values_are_safe():
    main = pd.DataFrame({'we"ird`key': [1, 2, 3]})
    tx = pd.DataFrame({"k": [1, 1, 2], 'a"; DROP TABLE x; --': [1.0, 2.0, 4.0], "s": ["'; DROP", "x", "'; DROP"]})
    cfg = FeaturesConfig.model_validate(
        {
            "tables": {"tx": {"source": {"uri": "u.csv"}, "key": "k", "on": 'we"ird`key'}},
            "aggregations": [
                {
                    "table": "tx",
                    "columns": ['a"; DROP TABLE x; --'],
                    "funcs": ["sum"],
                    "where": 's == "\'; DROP"',
                    "prefix": "p",
                }
            ],
        }
    )
    expected = build_features(main, cfg, tables={"tx": tx}).frame
    actual = build_features(main, cfg.model_copy(update={"engine": "duckdb"}), tables={"tx": tx}).frame
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False)
    assert expected.iloc[:, -1].tolist()[:2] == [1.0, 4.0]


def test_literals_are_parameters_and_identifiers_quoted():
    params = Params(DIALECTS["bigquery"])
    sql = compile_expr(parse_expr("col('a`b') / 0 + 3 > 1 and s == 'x\\' OR 1=1'"), DIALECTS["bigquery"], params)
    assert "SAFE_DIVIDE" in sql and "`a\\`b`" in sql
    assert "OR 1=1" not in sql and "'" not in sql
    assert list(params.values.values()) == [0, 3, 1, "x' OR 1=1"]


def test_compile_plan_bigquery_shape():
    cfg = _cfg(PLANS["per_row_datetime"])
    compiled = compile_plan(
        build_plan(cfg), "bigquery", {"tx": "`p.d.tx`", "balance": "`p.d.b`"}, TimeSpec(datetime=True)
    )
    assert "UNIX_SECONDS(TIMESTAMP(r.`ts`))" in compiled.sql and "@p" in compiled.sql
    assert compiled.main_columns == ["__row", "__as_of", "cid"]
    assert 30 * 86400 in compiled.params.values() and 36 * 3600 in compiled.params.values()


# -- BigQuery with a fake client ---------------------------------------------------------


class FakeJob:
    def __init__(self, frame=None, scanned=0):
        self.frame = frame
        self.total_bytes_processed = scanned

    def result(self):
        return self

    def to_dataframe(self):
        return self.frame


class FakeTable:
    def __init__(self):
        self.expires = None
        self.modified = "2024-01-01"
        self.num_rows = 10
        self.num_bytes = 100


class FakeClient:
    project = "proj"

    def __init__(self, result=None, scanned=1000, table=None):
        self.result = result
        self.scanned = scanned
        self.queries = []
        self.loaded = {}
        self.deleted = []
        self.table = table

    def load_table_from_dataframe(self, frame, table_id, job_config=None):
        self.loaded[table_id] = frame
        return FakeJob()

    def get_table(self, table_id):
        return FakeTable()

    def update_table(self, table, fields):
        return table

    def query(self, sql, job_config=None):
        self.queries.append((sql, job_config))
        if getattr(job_config, "dry_run", False):
            return FakeJob(scanned=self.scanned)
        return FakeJob(self.result)

    def delete_table(self, table_id, not_found_ok=False):
        self.deleted.append(table_id)

    def list_rows(self, table):
        return FakeJob(self.table)


@pytest.fixture
def fake_bigquery(monkeypatch):
    module = types.ModuleType("google.cloud.bigquery")

    class Config:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    module.QueryJobConfig = Config
    module.LoadJobConfig = Config
    module.ScalarQueryParameter = lambda name, kind, value: (name, kind, value)
    module.Client = lambda **kw: FakeClient()
    monkeypatch.setitem(__import__("sys").modules, "google.cloud.bigquery", module)
    return module


def _bq_config(engine_opts=None, table=None):
    return load_config(
        {
            "name": "x",
            "task": "binary",
            "data": {"target": "y"},
            "connections": {
                "dwh": {
                    "type": "bigquery",
                    "options": {"project": "proj", "scratch_dataset": "tmp", **(engine_opts or {})},
                }
            },
            "features": {
                "engine": "bigquery",
                "connection": "dwh",
                "as_of": {"value": 0},
                "tables": {
                    "tx": {
                        "source": {"type": "bigquery", "table": table or "proj.risk.tx", "connection": "dwh"},
                        "key": "cid",
                        "time_column": "t",
                    }
                },
                "aggregations": [{"table": "tx", "columns": ["amt"], "funcs": ["sum", "count"], "windows": [None, 30]}],
            },
        }
    )


class TestBigQueryEngine:
    def _engine(self, cfg, client):
        from caketool.features.sql_engines import BigQueryEngine

        return BigQueryEngine(connections=cfg.connections, connection="dwh", client=client)

    def test_runs_in_bigquery_and_cleans_up(self, fake_bigquery):
        cfg = _bq_config()
        main = pd.DataFrame({"cid": [5, 6, 7]})
        result = pd.DataFrame(
            {
                "__row": [1, 0],
                "tx_amt_sum": [3.0, 1.0],
                "tx_amt_count": [2.0, 1.0],
                "tx_amt_sum_w30": [None, 1.0],
                "tx_amt_count_w30": [0.0, 1.0],
            }
        )
        client = FakeClient(result=result)
        tables = {"tx": open_source(cfg.features.tables["tx"].source, cfg.connections)}
        engine = self._engine(cfg, client)
        out = engine.aggregate(main, build_plan(cfg.features), tables)
        assert out["tx_amt_sum"].tolist()[:2] == [1.0, 3.0] and np.isnan(out["tx_amt_sum"].iloc[2])
        ((table_id, uploaded),) = client.loaded.items()
        assert table_id.startswith("proj.tmp.caketool_main_") and list(uploaded.columns) == ["__row", "cid"]
        assert client.deleted == [table_id]
        sql, dry = client.queries[0]
        assert dry.dry_run and "`proj.risk.tx`" in sql and f"`{table_id}`" in sql
        assert ("p0", "INT64", 0) in dry.query_parameters

    def test_cost_guard_blocks_before_running(self, fake_bigquery):
        cfg = _bq_config({"max_bytes_billed": 500})
        client = FakeClient(scanned=10_000)
        tables = {"tx": open_source(cfg.features.tables["tx"].source, cfg.connections)}
        with pytest.raises(ConfigError, match="max_bytes_billed"):
            self._engine(cfg, client).aggregate(pd.DataFrame({"cid": [1]}), build_plan(cfg.features), tables)
        assert len(client.queries) == 1 and client.deleted  # only the dry run; temp table removed

    def test_needs_bigquery_sources_and_connection(self, fake_bigquery):
        from caketool.features.sql_engines import BigQueryEngine

        cfg = _bq_config()
        with pytest.raises(ConfigError, match="must be a bigquery source"):
            self._engine(cfg, FakeClient()).aggregate(
                pd.DataFrame({"cid": [1]}), build_plan(cfg.features), {"tx": pd.DataFrame({"cid": [1]})}
            )
        with pytest.raises(ConfigError, match="features.connection"):
            BigQueryEngine(connections=cfg.connections)
        no_scratch = {"dwh": cfg.connections["dwh"].model_copy(update={"options": {"project": "p"}})}
        with pytest.raises(ConfigError, match="scratch_dataset"):
            BigQueryEngine(connections=no_scratch, connection="dwh")


class TestBigQuerySource:
    def test_table_and_query(self, fake_bigquery):
        from caketool.data.bigquery import BigQuerySource

        frame = pd.DataFrame({"a": [1]})
        table = BigQuerySource(table="p.d.t", client=FakeClient(table=frame))
        assert table.describe().version["num_rows"] == 10 and table.describe().location == "p.d.t"
        assert table.read().equals(frame)
        query = BigQuerySource(query="SELECT 1", max_bytes_billed=10, client=FakeClient(result=frame, scanned=5))
        assert query.describe().location.startswith("query:") and query.read().equals(frame)
        with pytest.raises(ConfigError, match="max_bytes_billed"):
            BigQuerySource(query="SELECT 1", max_bytes_billed=10, client=FakeClient(scanned=50)).read()

    def test_view_is_queried(self, fake_bigquery):
        from caketool.data.bigquery import BigQuerySource

        class ViewClient(FakeClient):
            def get_table(self, table_id):
                t = FakeTable()
                t.table_type = "VIEW"
                return t

            def list_rows(self, table):
                raise AssertionError("views cannot be listed")

        frame = pd.DataFrame({"a": [1]})
        client = ViewClient(result=frame)
        assert BigQuerySource(table="p.d.v", client=client).read().equals(frame)
        assert client.queries[-1][0] == "SELECT * FROM `p.d.v`"

    def test_config(self):
        with pytest.raises(ValueError, match="exactly one of table or query"):
            SourceConfig(type="bigquery")
        with pytest.raises(ValueError, match="not a uri"):
            SourceConfig(type="bigquery", table="a.b.c", uri="x")
        with pytest.raises(ValueError, match="not a table"):
            SourceConfig(uri="x.csv", table="a.b.c")
        with pytest.raises(ConfigError, match="not defined in connections"):
            load_config({"name": "x", "task": "binary", "data": {"target": "y"}, "features": {"connection": "nope"}})

    def test_missing_extra(self, monkeypatch):
        from caketool.data.bigquery import BigQuerySource

        monkeypatch.setitem(__import__("sys").modules, "google.cloud.bigquery", None)
        with pytest.raises(ImportError, match=r"caketool\[bigquery\]"):
            BigQuerySource(table="p.d.t").describe()
