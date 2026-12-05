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
