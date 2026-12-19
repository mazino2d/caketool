import numpy as np
import pandas as pd
import pytest

from caketool.core import ConfigError, FeaturesConfig, SelectionConfig, load_config
from caketool.features import (
    SelectionContext,
    build_features,
    build_plan,
    evaluate,
    parse_expr,
    select_features,
)
from caketool.features.expr import to_feature, to_mask
from caketool.modeling import Trainer
from caketool.pipelines import reproduce_run
from caketool.tracking import LocalTracker

# -- expressions -------------------------------------------------------------------------


class TestExpr:
    @pytest.fixture
    def df(self):
        return pd.DataFrame(
            {
                "a": [1.0, 2.0, np.nan, 4.0],
                "b": [0.0, 1.0, 2.0, np.nan],
                "s": ["x", "y", None, "x"],
                "flag": [True, False, True, False],
                "weird name": [1, 2, 3, 4],
            }
        )

    def test_columns_and_col(self):
        assert parse_expr("a / b + log1p(c)").columns() == {"a", "b", "c"}
        assert parse_expr("col('weird name') * 2").columns() == {"weird name"}

    @pytest.mark.parametrize(
        "text",
        ["a.b", "a[0]", "lambda: 1", "__import__('os')", "open('x')", "a ** 2", "a // 2", "a if", "f(x=1)", "a in b"],
    )
    def test_rejects_outside_grammar(self, text):
        with pytest.raises(ConfigError):
            parse_expr(text)

    def test_arithmetic_and_division_by_zero(self, df):
        out = evaluate(parse_expr("a / b"), df)
        assert np.isnan(out[0]) and out[1] == 2.0 and np.isnan(out[2]) and np.isnan(out[3])
        assert evaluate(parse_expr("-a + 1"), df).tolist()[:2] == [0.0, -1.0]

    def test_null_semantics(self, df):
        gt = evaluate(parse_expr("a > 1"), df)
        assert str(gt.dtype) == "boolean" and gt.isna().tolist() == [False, False, True, False]
        # Kleene logic: NA or True is True, NA and False is False.
        assert evaluate(parse_expr("a > 1 or flag"), df)[2]
        assert not evaluate(parse_expr("a > 1 and b > 5"), df)[2]
        assert to_mask(evaluate(parse_expr("a > 1"), df)).tolist() == [False, True, False, True]
        assert evaluate(parse_expr("isnull(a)"), df).tolist() == [False, False, True, False]

    def test_in_chain_and_conditional(self, df):
        isin = evaluate(parse_expr("s in ['x']"), df)
        assert isin.tolist()[:2] == [True, False] and pd.isna(isin[2])
        assert to_mask(evaluate(parse_expr("s not in ['x']"), df)).tolist() == [False, True, False, False]
        assert to_mask(evaluate(parse_expr("0 < a <= 2"), df)).tolist() == [True, True, False, False]
        assert evaluate(parse_expr("a if flag else b"), df).tolist()[:2] == [1.0, 1.0]
        assert evaluate(parse_expr("where(flag, 1, 0)"), df).tolist() == [1, 0, 1, 0]

    def test_functions(self, df):
        assert evaluate(parse_expr("coalesce(a, b, 0)"), df).tolist() == [1.0, 2.0, 2.0, 4.0]
        assert np.isnan(evaluate(parse_expr("least(a, b)"), df)[2])
        assert evaluate(parse_expr("greatest(a, b)"), df)[0] == 1.0
        assert np.isnan(evaluate(parse_expr("log(b)"), df)[0])
        assert evaluate(parse_expr("clip(a, 2, 3)"), df).tolist()[:2] == [2.0, 2.0]
        assert to_feature(evaluate(parse_expr("flag"), df)).tolist() == [1.0, 0.0, 1.0, 0.0]

    def test_unknown_column(self, df):
        with pytest.raises(ConfigError, match="zz"):
            evaluate(parse_expr("zz + 1"), df)


# -- plan --------------------------------------------------------------------------------


def _features(**kwargs):
    base = {
        "tables": {"tx": {"source": {"uri": "unused.csv"}, "key": "cid", "time_column": "t"}},
        "aggregations": [{"table": "tx", "columns": ["amt"], "funcs": ["mean", "count"]}],
    }
    base.update(kwargs)
    return FeaturesConfig.model_validate(base)


class TestPlan:
    def test_names(self):
        cfg = _features(
            as_of={"value": 0},
            aggregations=[
                {"table": "tx", "columns": ["amt"], "funcs": ["sum"], "windows": [None, 30, 7.0]},
                {"table": "tx", "funcs": ["count"], "prefix": "tx all"},
            ],
            derived=[{"name": "ratio", "expr": "tx_amt_sum / tx_all_count"}],
        )
        plan = build_plan(cfg)
        assert plan.output_names == ["tx_amt_sum", "tx_amt_sum_w30", "tx_amt_sum_w7", "tx_all_count", "ratio"]

    def test_duplicate_names(self):
        cfg = _features(aggregations=[{"table": "tx", "funcs": ["count"]}, {"table": "tx", "funcs": ["count"]}])
        with pytest.raises(ConfigError, match="twice"):
            build_plan(cfg)

    def test_validation(self):
        with pytest.raises(ValueError, match="as_of"):
            _features(aggregations=[{"table": "tx", "funcs": ["count"], "windows": [30]}])
        with pytest.raises(ValueError, match="not defined"):
            _features(aggregations=[{"table": "nope", "funcs": ["count"]}])
        with pytest.raises(ValueError, match="only use the 'count'"):
            _features(aggregations=[{"table": "tx", "funcs": ["mean"]}])
        with pytest.raises(ValueError, match="exactly one"):
            _features(as_of={"column": "d", "value": 0})
        two = {
            "a": {"source": {"uri": "a.csv"}, "key": "k"},
            "b": {"source": {"uri": "b.csv"}, "key": "k"},
        }
        with pytest.raises(ValueError, match="list nested aggregations first"):
            FeaturesConfig.model_validate(
                {
                    "tables": two,
                    "aggregations": [
                        {"table": "b", "funcs": ["count"]},
                        {"table": "a", "funcs": ["count"], "into": "b"},
                    ],
                }
            )
        with pytest.raises(ConfigError, match="time_column"):
            build_plan(
                FeaturesConfig.model_validate(
                    {
                        "as_of": {"value": 0},
                        "tables": two,
                        "aggregations": [{"table": "a", "funcs": ["count"], "windows": [3]}],
                    }
                )
            )

    def test_bad_expression(self):
        with pytest.raises(ConfigError):
            build_plan(_features(derived=[{"name": "x", "expr": "os.system('x')"}]))


# -- pandas engine -----------------------------------------------------------------------


@pytest.fixture
def main():
    return pd.DataFrame({"cid": [1, 2, 3], "x": [10.0, 20.0, 30.0]}, index=[100, 101, 102])


@pytest.fixture
def tx():
    return pd.DataFrame(
        {
            "cid": [1, 1, 1, 2, 9],
            "t": [-10, -3, 0, -1, -5],
            "amt": [1.0, 3.0, 100.0, np.nan, 7.0],
            "kind": ["a", "b", "a", "a", "a"],
        }
    )


class TestPandasEngine:
    def test_aggregates_and_empty_entities(self, main, tx):
        cfg = _features(
            aggregations=[
                {"table": "tx", "columns": ["amt"], "funcs": ["mean", "sum", "std", "count", "nunique"]},
                {"table": "tx", "funcs": ["count"], "prefix": "n"},
            ]
        )
        out = build_features(main, cfg, tables={"tx": tx}).frame
        assert list(out.index) == [100, 101, 102]
        assert out.loc[100, "tx_amt_mean"] == pytest.approx(104 / 3)
        assert out.loc[100, "n_count"] == 3 and out.loc[101, "n_count"] == 1 and out.loc[102, "n_count"] == 0
        # all-missing group: sum is missing (SQL semantics), count of values is 0
        assert np.isnan(out.loc[101, "tx_amt_sum"]) and out.loc[101, "tx_amt_count"] == 0
        assert np.isnan(out.loc[102, "tx_amt_mean"]) and out.loc[102, "tx_amt_count"] == 0
        assert np.isnan(out.loc[101, "tx_amt_std"])

    def test_constant_as_of_strict_inclusive_and_window(self, main, tx):
        aggs = [{"table": "tx", "columns": ["amt"], "funcs": ["sum"], "windows": [None, 5]}]
        strict = build_features(main, _features(as_of={"value": 0}, aggregations=aggs), tables={"tx": tx}).frame
        assert strict.loc[100, "tx_amt_sum"] == 4.0  # the event at t=0 is not before as_of
        assert strict.loc[100, "tx_amt_sum_w5"] == 3.0  # only t=-3 within [-5, 0)
        inclusive = build_features(
            main, _features(as_of={"value": 0, "inclusive": True}, aggregations=aggs), tables={"tx": tx}
        ).frame
        assert inclusive.loc[100, "tx_amt_sum"] == 104.0

    def test_where_and_table_derived(self, main, tx):
        cfg = _features(
            tables={
                "tx": {
                    "source": {"uri": "unused.csv"},
                    "key": "cid",
                    "derived": [{"name": "is_a", "expr": "kind == 'a'"}],
                }
            },
            aggregations=[
                {"table": "tx", "columns": ["is_a"], "funcs": ["mean"]},
                {"table": "tx", "columns": ["amt"], "funcs": ["max"], "where": "kind == 'b'", "prefix": "b"},
            ],
        )
        out = build_features(main, cfg, tables={"tx": tx}).frame
        assert out.loc[100, "tx_is_a_mean"] == pytest.approx(2 / 3)
        assert out.loc[100, "b_amt_max"] == 3.0 and np.isnan(out.loc[101, "b_amt_max"])

    def test_per_row_as_of_datetimes(self):
        main = pd.DataFrame({"cid": [1, 1, 2], "as_of": pd.to_datetime(["2024-01-10", "2024-02-10", "2024-01-10"])})
        tx = pd.DataFrame(
            {
                "cid": [1, 1, 1, 2],
                "t": pd.to_datetime(["2024-01-01", "2024-01-20", "2024-02-09", "2024-01-11"]),
                "amt": [1.0, 2.0, 4.0, 8.0],
            }
        )
        cfg = _features(
            as_of={"column": "as_of"},
            aggregations=[{"table": "tx", "columns": ["amt"], "funcs": ["sum", "count"], "windows": [None, "15d"]}],
        )
        out = build_features(main, cfg, tables={"tx": tx}).frame
        assert out["tx_amt_sum"].tolist()[:2] == [1.0, 7.0] and np.isnan(out["tx_amt_sum"][2])
        assert out["tx_amt_sum_w15d"].tolist()[1] == 4.0  # only 2024-02-09 within 15 days of 2024-02-10
        assert out["tx_amt_count"].tolist() == [1.0, 3.0, 0.0]

    def test_nested_aggregation(self, main):
        tables = {
            "bureau": {"source": {"uri": "b.csv"}, "key": "cid"},
            "balance": {"source": {"uri": "bb.csv"}, "key": "bid"},
        }
        bureau = pd.DataFrame({"cid": [1, 1, 2], "bid": [10, 11, 12]})
        balance = pd.DataFrame({"bid": [10, 10, 11, 12], "dpd": [0.0, 5.0, 1.0, 9.0]})
        cfg = FeaturesConfig.model_validate(
            {
                "tables": tables,
                "aggregations": [
                    {"table": "balance", "columns": ["dpd"], "funcs": ["max"], "into": "bureau"},
                    {"table": "bureau", "columns": ["balance_dpd_max"], "funcs": ["mean"]},
                ],
            }
        )
        out = build_features(main, cfg, tables={"bureau": bureau, "balance": balance}).frame
        assert out["bureau_balance_dpd_max_mean"].tolist()[:2] == [3.0, 9.0]
        assert list(out.columns) == ["cid", "x", "bureau_balance_dpd_max_mean"]

    def test_errors(self, main, tx):
        with pytest.raises(ConfigError, match="numeric"):
            build_features(
                main,
                _features(aggregations=[{"table": "tx", "columns": ["kind"], "funcs": ["mean"]}]),
                tables={"tx": tx},
            )
        with pytest.raises(ConfigError, match="collide"):
            build_features(main.assign(tx_amt_mean=1), _features(), tables={"tx": tx})
        with pytest.raises(ConfigError, match="not defined"):
            build_features(main, _features(), tables={"zz": tx})
        with pytest.raises(ConfigError, match="key column"):
            build_features(main, _features(), tables={"tx": tx.rename(columns={"cid": "id"})})

    def test_derived_uses_aggregates_and_source_is_recorded(self, main, tx, tmp_path):
        path = tmp_path / "tx.csv"
        tx.to_csv(path, index=False)
        cfg = _features(
            tables={"tx": {"source": {"uri": str(path)}, "key": "cid"}},
            derived=[{"name": "per_x", "expr": "tx_amt_count / x"}],
        )
        build = build_features(main, cfg)
        assert build.frame.loc[100, "per_x"] == pytest.approx(0.3)
        assert build.sources["tx"].location == str(path)
        assert [f["kind"] for f in build.to_dict()["features"]] == ["aggregation", "aggregation", "derived"]


# -- selection ---------------------------------------------------------------------------


class TestSelection:
    @pytest.fixture
    def X(self):
        rng = np.random.default_rng(0)
        n = 1000
        a = rng.normal(size=n)
        return pd.DataFrame(
            {
                "a": a,
                "a_copy": a * 2 + 1,
                "b": rng.normal(size=n),
                "const": 1.0,
                "mostly_missing": np.where(rng.random(n) < 0.99, np.nan, 1.0),
                "cat": rng.choice(list("xyz"), n),
                "drifting": np.arange(n, dtype=float),
            }
        )

    def test_steps(self, X):
        cfg = SelectionConfig.model_validate(
            {
                "steps": [
                    {"type": "missing", "max_rate": 0.95},
                    {"type": "constant"},
                    {"type": "correlation", "threshold": 0.95},
                    {"type": "stability", "max_psi": 0.25},
                ],
            }
        )
        time = pd.Series(np.arange(len(X)))
        result = select_features(X, cfg, SelectionContext(time=time))
        assert result.kept == ["a", "b", "cat"]
        assert result.dropped["a_copy"]["step"] == "correlation" and "with a" in result.dropped["a_copy"]["reason"]
        assert result.dropped["drifting"]["step"] == "stability"
        assert [s["dropped"] for s in result.steps] == [1, 1, 1, 1]

    def test_keep_and_errors(self, X):
        cfg = SelectionConfig.model_validate({"steps": [{"type": "constant"}], "keep": ["const"]})
        assert "const" in select_features(X, cfg).kept
        with pytest.raises(ConfigError, match="unknown features"):
            select_features(X, SelectionConfig.model_validate({"keep": ["zz"]}))
        with pytest.raises(ConfigError, match="time_column"):
            select_features(X, SelectionConfig.model_validate({"steps": [{"type": "stability"}]}))
        with pytest.raises(ConfigError, match="missing"):
            select_features(X, SelectionConfig.model_validate({"steps": [{"type": "missing", "bogus": 1}]}))
        with pytest.raises(ConfigError, match="every feature"):
            select_features(X[["const"]], SelectionConfig.model_validate({"steps": [{"type": "constant"}]}))

    def test_sampling_is_seeded(self, X):
        cfg = SelectionConfig.model_validate({"steps": [{"type": "correlation"}], "max_rows": 200})
        assert (
            select_features(X, cfg, SelectionContext(seed=1)).kept
            == select_features(X, cfg, SelectionContext(seed=1)).kept
        )


# -- training integration ----------------------------------------------------------------


def _leaky_data(n=2000, seed=0):
    """Each customer has one event before as_of (noise) and one after (equal to the target)."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    main = pd.DataFrame({"cid": np.arange(n), "noise": rng.normal(size=n), "y": y})
    before = pd.DataFrame({"cid": np.arange(n), "t": -5, "v": rng.normal(size=n)})
    after = pd.DataFrame({"cid": np.arange(n), "t": 3, "v": y * 10.0 + rng.normal(size=n)})
    return main, pd.concat([before, after], ignore_index=True)


def _config(feats, selection=None, **data):
    cfg = {
        "name": "fe",
        "task": "binary",
        "data": {"target": "y", "id_columns": ["cid"], **data},
        "model": {"type": "sklearn"},
        "features": feats,
    }
    if selection:
        cfg["selection"] = selection
    return load_config(cfg)


class TestTraining:
    def test_point_in_time_prevents_time_leakage(self, tmp_path):
        main, events = _leaky_data()
        feats = {
            "tables": {"ev": {"source": {"uri": "unused.csv"}, "key": "cid", "time_column": "t"}},
            "aggregations": [{"table": "ev", "columns": ["v"], "funcs": ["max"]}],
        }
        tracker = LocalTracker(tmp_path / ".caketool")
        leaky = Trainer(_config(feats), tracker=tracker).fit(main, tables={"ev": events})
        safe = Trainer(_config({**feats, "as_of": {"value": 0}}), tracker=tracker).fit(main, tables={"ev": events})
        assert leaky.metrics["test.auc"] > 0.95
        assert abs(safe.metrics["test.auc"] - 0.5) < 0.08

    def test_records_features_and_selection(self, tmp_path):
        main, events = _leaky_data(600)
        main["const"] = 1
        feats = {
            "as_of": {"value": 0},
            "tables": {"ev": {"source": {"uri": "unused.csv"}, "key": "cid", "time_column": "t"}},
            "aggregations": [{"table": "ev", "columns": ["v"], "funcs": ["max", "min"]}],
            "derived": [{"name": "v_range", "expr": "ev_v_max - ev_v_min"}],
        }
        sel = {"steps": [{"type": "constant"}, {"type": "correlation", "threshold": 0.99}]}
        tracker = LocalTracker(tmp_path / ".caketool")
        result = Trainer(_config(feats, sel), tracker=tracker).fit(main, tables={"ev": events})
        run = tracker.get_run(result.run_id)
        assert run.params["features.count"] == 3 and run.params["features.engine"] == "pandas"
        assert "data.features.fingerprint" in run.params
        assert {"features.json", "selection.json"} <= set(tracker.list_artifacts(result.run_id))
        assert "const" not in result.features and "ev_v_max" in result.features
        assert result.selection is not None and result.selection.dropped["const"]["step"] == "constant"

    def test_explicit_data_features_get_built_features(self, tmp_path):
        main, events = _leaky_data(400)
        feats = {
            "as_of": {"value": 0},
            "tables": {"ev": {"source": {"uri": "unused.csv"}, "key": "cid", "time_column": "t"}},
            "aggregations": [{"table": "ev", "funcs": ["count"]}],
        }
        result = Trainer(_config(feats, features=["noise"]), tracker=LocalTracker(tmp_path / ".c")).fit(
            main, tables={"ev": events}
        )
        assert result.features == ["noise", "ev_count"]

    def test_tables_need_features(self, tmp_path):
        main, events = _leaky_data(100)
        cfg = load_config({"name": "x", "task": "binary", "data": {"target": "y"}})
        with pytest.raises(ConfigError, match="no features"):
            Trainer(cfg, tracker=LocalTracker(tmp_path / ".c")).fit(main, tables={"ev": events})

    def test_reproduce_and_feature_drift_warning(self, tmp_path):
        main, events = _leaky_data(500)
        main_path, ev_path = tmp_path / "main.csv", tmp_path / "ev.csv"
        main.to_csv(main_path, index=False)
        events.to_csv(ev_path, index=False)
        feats = {
            "as_of": {"value": 0},
            "tables": {"ev": {"source": {"uri": str(ev_path)}, "key": "cid", "time_column": "t"}},
            "aggregations": [{"table": "ev", "columns": ["v"], "funcs": ["mean"]}],
        }
        cfg = _config(feats, path=str(main_path))
        tracker = LocalTracker(tmp_path / ".caketool")
        run_id = Trainer(cfg, tracker=tracker).fit().run_id
        same = reproduce_run(run_id, tracker=tracker)
        assert same.identical and not same.warnings
        events.assign(v=events["v"] + 1).to_csv(ev_path, index=False)
        changed = reproduce_run(run_id, tracker=tracker)
        assert any("built features differ" in w for w in changed.warnings)
