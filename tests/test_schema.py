import numpy as np
import pandas as pd
import pytest

from caketool.core import SchemaError
from caketool.data import DataSchema, column_kind


@pytest.fixture
def train():
    return pd.DataFrame(
        {
            "age": [20, 30, 40, 50],
            "income": [1.0, 2.5, np.nan, 4.0],
            "city": ["a", "b", "a", "c"],
            "flag": [True, False, True, True],
            "when": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]),
            "cat": pd.Categorical(["x", "y", "x", "y"]),
        }
    )


class TestInfer:
    def test_kinds(self, train):
        schema = DataSchema.infer(train)
        kinds = {c.name: c.kind for c in schema.columns}
        assert kinds == {
            "age": "integer",
            "income": "numeric",
            "city": "categorical",
            "flag": "bool",
            "when": "datetime",
            "cat": "categorical",
        }
        assert schema.column("income").nullable is True
        assert schema.column("age").nullable is False
        assert (schema.column("age").min, schema.column("age").max) == (20, 50)
        assert schema.column("city").categories == ["a", "b", "c"]

    def test_high_cardinality_is_string(self):
        s = pd.Series([f"id{i}" for i in range(100)])
        assert column_kind(s, max_categories=50) == "string"

    def test_range_ignores_inf(self):
        schema = DataSchema.infer(pd.DataFrame({"x": [1.0, np.inf, 3.0]}))
        assert schema.column("x").max == 3.0

    def test_roundtrip_json(self, train):
        schema = DataSchema.infer(train)
        again = DataSchema.model_validate_json(schema.model_dump_json())
        assert again == schema

    def test_unknown_column(self, train):
        with pytest.raises(KeyError):
            DataSchema.infer(train).column("nope")


class TestCheck:
    def test_clean(self, train):
        schema = DataSchema.infer(train)
        report = schema.check(train)
        assert report.ok and not report.warnings

    def test_missing_column_is_error(self, train):
        report = DataSchema.infer(train).check(train.drop(columns=["age"]))
        assert not report.ok
        assert report.errors[0].column == "age"
        with pytest.raises(SchemaError, match="age: missing column"):
            report.raise_for_errors()

    def test_type_mismatch(self, train):
        bad = train.assign(age=["x", "y", "z", "w"])
        report = DataSchema.infer(train).check(bad)
        assert [e.column for e in report.errors] == ["age"]

    def test_all_null_numeric_is_not_type_error(self, train):
        bad = train.assign(age=[None] * 4)
        report = DataSchema.infer(train).check(bad)
        assert report.ok
        assert any("missing values" in w.message for w in report.warnings)

    def test_warnings(self, train):
        new = train.assign(age=[10, 30, 40, 99], city=["a", "z", "a", "b"], income=[1.0, np.inf, 2.0, 3.0])
        report = DataSchema.infer(train).check(new)
        assert report.ok
        messages = {w.column: w.message for w in report.warnings}
        assert "2 values outside" in messages["age"]
        assert "unseen categories: z" in messages["city"]
        assert "infinite" in messages["income"]

    def test_extra_columns_ignored_and_enforce_orders(self, train):
        schema = DataSchema.infer(train[["city", "age"]])
        out = schema.enforce(train.assign(extra=1))
        assert list(out.columns) == ["city", "age"]

    def test_structural_only(self, train):
        new = train.assign(city=["q"] * 4)
        assert not DataSchema.infer(train).check(new, check_values=False).issues


def test_report_summary_groups_by_kind():
    from caketool.data.schema import SchemaIssue, SchemaReport

    issues = [SchemaIssue(level="warn", column=f"c{i}", message="1 values outside", kind="range") for i in range(8)]
    issues.append(SchemaIssue(level="warn", column="n", message="2 missing values", kind="nulls"))
    text = SchemaReport(issues=issues).summary(max_per_kind=3)
    assert "range: 8 column(s)" in text and "… 5 more" in text and "nulls: 1 column(s): n: 2 missing values" in text
    assert SchemaReport().summary() == ""


class TestDriftChecks:
    def test_old_schema(self):
        legacy = """{"columns":[{"name":"n","kind":"numeric","dtype":"float64",
                     "nullable":true,"min":0,"max":100},{"name":"c","kind":"categorical",
                     "dtype":"object","nullable":true,"categories":["a"]}]}"""
        schema = DataSchema.model_validate_json(legacy)
        assert schema.column("n").null_rate is None
        assert schema.column("n").p01 is None
        report = schema.check(pd.DataFrame({"n": [0, 100, np.nan], "c": ["a", "a", None]}))
        assert report.ok and not report.warnings
        assert report.column_stats["n"].null_rate == pytest.approx(1 / 3)
        assert report.column_stats["c"].unseen_rate == 0

    def test_missing_rate_jump_and_overrides(self):
        train = pd.DataFrame({"x": [1.0] * 199 + [np.nan]})
        schema = DataSchema.infer(train)
        assert schema.column("x").null_rate == 0.005
        serving = pd.DataFrame({"x": [1.0] * 11 + [np.nan] * 9})
        report = schema.check(serving)
        assert report.column_stats["x"].null_rate == 0.45
        assert [w.kind for w in report.warnings] == ["null_rate"]
        assert not schema.check(serving, null_rate_increase=0.5).warnings
        assert not schema.check(serving, null_rate_ratio=100).warnings
        assert not schema.check(train).warnings

    def test_percentiles_detect_shift_within_min_max(self):
        schema = DataSchema.infer(pd.DataFrame({"x": np.r_[np.arange(100), 1e6, -1e6]}))
        spec = schema.column("x")
        assert (spec.min, spec.max, spec.p01, spec.p99) == (-1e6, 1e6, 0, 99)
        serving = pd.DataFrame({"x": [50.0] * 3 + [200.0] * 5 + [np.nan, np.inf]})
        warnings = schema.check(serving).warnings
        assert {w.kind for w in warnings} == {"nulls", "tails", "infinite"}
        assert "62.5%" in next(w.message for w in warnings if w.kind == "tails")
        assert not any(w.kind == "tails" for w in schema.check(serving, tail_rate=0.7).warnings)
        assert any(w.kind == "range" for w in schema.check(pd.DataFrame({"x": [1e7]})).warnings)

    def test_one_tail_value_in_small_batch(self):
        schema = DataSchema.infer(pd.DataFrame({"x": np.r_[np.arange(100), 1e6]}))
        serving = pd.DataFrame({"x": [50, 200]})
        assert not schema.check(serving).warnings
        assert [w.kind for w in schema.check(serving, tail_min_count=1).warnings] == ["tails"]

    def test_unseen_rate_counts_rows_not_levels(self):
        schema = DataSchema.infer(pd.DataFrame({"c": ["a", "b", None]}))
        report = schema.check(pd.DataFrame({"c": ["a", "z", "z", "z", "q", None]}))
        stats = report.column_stats["c"]
        assert stats.unseen_count == 2
        assert stats.unseen_rate == pytest.approx(4 / 6)
        assert any("66.7% of rows" in w.message for w in report.warnings)

    def test_nullable_extension_and_all_null_numeric(self):
        schema = DataSchema.infer(pd.DataFrame({"x": pd.Series([1, 2, 3, None], dtype="Int64")}))
        assert schema.column("x").p99 == 3
        for serving in [pd.Series([pd.NaT] * 4), pd.Series([pd.NA] * 4, dtype="Float64")]:
            report = schema.check(pd.DataFrame({"x": serving}))
            assert report.ok
            assert report.column_stats["x"].null_rate == 1
            assert [w.kind for w in report.warnings] == ["null_rate"]

    def test_empty_and_no_finite_baseline(self):
        frame = pd.DataFrame({"x": pd.Series([np.nan, np.inf], dtype="Float64"), "c": [None, None]})
        schema = DataSchema.infer(frame)
        assert schema.column("x").p01 is None
        assert schema.column("x").p99 is None
        empty = schema.check(frame.iloc[:0])
        assert empty.ok and not empty.warnings
        assert empty.column_stats["x"].null_rate is None
        assert empty.column_stats["c"].unseen_rate is None
        assert any(w.kind == "infinite" for w in schema.check(frame).warnings)
        assert not schema.check(frame, check_values=False).column_stats

    @pytest.mark.parametrize("kwargs", [{"tail_rate": -1}, {"null_rate_increase": 2}, {"null_rate_ratio": 0.5}])
    def test_bad_threshold(self, train, kwargs):
        with pytest.raises(ValueError):
            DataSchema.infer(train).check(train, **kwargs)

    def test_grouped_summary_and_failure_levels(self, train):
        report = DataSchema.infer(train).check(train.drop(columns=["age"]).assign(city="new"))
        assert "ERROR missing_column" in report.summary(include_errors=True)
        assert "WARN unseen" in report.summary(include_errors=True)
        assert "missing_column" not in report.summary()
        assert report.failed("error") and report.failed("warn") and not report.failed("never")
