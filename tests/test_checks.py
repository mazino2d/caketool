import numpy as np
import pandas as pd
import pytest

from caketool.core import DataConfig, DataQualityError
from caketool.data import check_split, run_checks


@pytest.fixture
def df():
    rng = np.random.default_rng(1)
    n = 200
    return pd.DataFrame(
        {
            "id": np.arange(n),
            "x1": rng.normal(size=n),
            "x2": rng.choice(["a", "b", "c"], size=n),
            "y": rng.integers(0, 2, size=n),
        }
    )


def cfg(**kw):
    return DataConfig(target="y", id_columns=["id"], **kw)


def by_check(report, name):
    return [r for r in report.results if r.check == name]


class TestRunChecks:
    def test_clean_data(self, df):
        report = run_checks(df, cfg(), "binary")
        assert not report.errors and not report.warnings
        assert not report.failed("warn")

    def test_empty(self, df):
        report = run_checks(df.iloc[:0], cfg(), "binary")
        assert by_check(report, "empty")[0].level == "error"

    def test_missing_target_column(self, df):
        report = run_checks(df.drop(columns="y"), cfg(), "binary")
        assert report.errors

    def test_target_nan(self, df):
        df.loc[0, "y"] = np.nan
        assert any("missing target" in r.message for r in run_checks(df, cfg(), "binary").errors)

    def test_binary_needs_two_classes(self, df):
        df["y"] = 1
        assert any("2 classes" in r.message for r in run_checks(df, cfg(), "binary").errors)

    def test_rare_class_warns(self, df):
        df["y"] = 0
        df.loc[:3, "y"] = 1
        warns = [r for r in by_check(run_checks(df, cfg(), "binary"), "target") if r.level == "warn"]
        assert "only 4 rows" in warns[0].message

    def test_regression_target_dtype(self, df):
        df["y"] = df["x2"]
        assert run_checks(df, cfg(), "regression").errors

    def test_missing_rate(self, df):
        df["x1"] = np.where(np.arange(len(df)) < 150, np.nan, df["x1"])
        df["empty"] = np.nan
        report = run_checks(df, cfg(), "binary")
        levels = {r.column: r.level for r in by_check(report, "missing_rate")}
        assert levels == {"x1": "warn", "empty": "error"}

    def test_constant(self, df):
        df["c"] = 5
        assert by_check(run_checks(df, cfg(), "binary"), "constant")[0].column == "c"

    def test_duplicate_ids(self, df):
        df.loc[1, "id"] = 0
        assert any("duplicate ids" in r.message for r in run_checks(df, cfg(), "binary").errors)

    def test_duplicate_rows(self, df):
        dup = pd.concat([df.drop(columns="id")] * 2, ignore_index=True)
        report = run_checks(dup, DataConfig(target="y"), "binary")
        assert any("duplicate rows" in r.message for r in report.warnings)

    def test_infinite(self, df):
        df.loc[3, "x1"] = np.inf
        assert by_check(run_checks(df, cfg(), "binary"), "infinite")[0].column == "x1"

    def test_leakage_numeric(self, df):
        df["leak"] = df["y"] * 10 + np.random.default_rng(2).normal(scale=0.01, size=len(df))
        cols = [r.column for r in by_check(run_checks(df, cfg(), "binary"), "leakage")]
        assert cols == ["leak"]

    def test_leakage_categorical(self, df):
        df["leak"] = np.where(df["y"] == 1, np.where(df["id"] % 2, "p", "q"), np.where(df["id"] % 2, "r", "s"))
        cols = [r.column for r in by_check(run_checks(df, cfg(), "binary"), "leakage")]
        assert "leak" in cols

    def test_bool_and_nan_features_do_not_crash(self, df):
        df["b"] = df["x1"] > 0
        df["n"] = pd.array([1, None] * 100, dtype="Int64")
        run_checks(df, cfg(), "binary")

    def test_params_and_subset(self, df):
        df["x1"] = np.where(np.arange(len(df)) < 20, np.nan, df["x1"])
        report = run_checks(df, cfg(), "binary", checks=["missing_rate"], params={"missing_rate": {"warn": 0.05}})
        assert by_check(report, "missing_rate")[0].level == "warn"
        assert {r.check for r in report.results} == {"missing_rate"}

    def test_config_checks(self, df):
        report = run_checks(df, cfg(checks=["empty"]), "binary")
        assert report.results == []

    def test_no_features(self, df):
        report = run_checks(df[["id", "y"]], cfg(), "binary")
        assert report.errors[0].check == "features"

    def test_raise_if_failed(self, df):
        df["c"] = 1
        report = run_checks(df, cfg(), "binary")
        report.raise_if_failed("error")
        report.raise_if_failed("never")
        with pytest.raises(DataQualityError, match="constant"):
            report.raise_if_failed("warn")


class TestCheckSplit:
    def test_id_overlap(self, df):
        report = check_split({"train": df.iloc[:120], "test": df.iloc[100:]}, cfg())
        assert "20 ids in both train and test" in report.errors[0].message

    def test_group_overlap(self, df):
        df["g"] = df["id"] // 10
        report = check_split({"train": df.iloc[:105], "test": df.iloc[105:]}, DataConfig(target="y", group_column="g"))
        assert "1 groups" in report.errors[0].message

    def test_time_order(self, df):
        df["t"] = pd.date_range("2024-01-01", periods=len(df), freq="D")
        config = DataConfig(target="y", time_column="t")
        good = check_split({"train": df.iloc[:100], "valid": df.iloc[100:150], "test": df.iloc[150:]}, config, True)
        assert not good.results
        bad = check_split({"train": df.iloc[:100], "valid": df.iloc[0:0], "test": df.iloc[99:]}, config, True)
        assert bad.errors[0].check == "split_time_order"


def test_leakage_regression_spearman():
    rng = np.random.default_rng(5)
    x = rng.normal(size=100)
    df = pd.DataFrame({"x": x, "noise": rng.normal(size=100), "y": np.exp(x)})
    cols = [r.column for r in run_checks(df, DataConfig(target="y"), "regression").results if r.check == "leakage"]
    assert cols == ["x"]


def test_summary_truncates_per_check():
    from caketool.data.checks import CheckResult, QualityReport

    results = [CheckResult(check="missing_rate", level="warn", message="x", column=f"c{i}") for i in range(12)]
    results.append(CheckResult(check="constant", level="warn", message="y", column="k"))
    text = QualityReport(results=results).summary("warn", max_per_check=4)
    assert text.count("missing_rate [") == 4 and "missing_rate: … 8 more column(s)" in text and "constant [k]" in text
