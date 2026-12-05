import numpy as np
import pandas as pd
import pytest

from caketool.core import SchemaError
from caketool.modeling import TabularPreprocessor


@pytest.fixture
def X():
    return pd.DataFrame(
        {
            "num": [1.0, np.inf, 3.0, np.nan],
            "int": pd.array([1, 2, None, 4], dtype="Int64"),
            "cat": ["a", None, "b", "a"],
            "flag": [True, False, True, False],
            "when": pd.to_datetime(["1970-01-02", None, "1970-01-03", "1970-01-04"]),
        }
    )


class TestTabularPreprocessor:
    def test_ordinal(self, X):
        p = TabularPreprocessor().fit(X)
        out = p.transform(X)
        assert p.feature_names_out_ == ["num", "int", "flag", "when", "cat"]
        assert np.isnan(out[1, 0])  # inf → NaN
        assert out[0, 3] == 86400.0
        assert out[:, 4].tolist() == [0.0, -1.0, 1.0, 0.0]  # missing → -1

    def test_unknown_category(self, X):
        p = TabularPreprocessor().fit(X)
        assert p.transform(X.assign(cat=["zzz"] * 4))[:, 4].tolist() == [-1.0] * 4

    def test_onehot_impute_scale(self, X):
        p = TabularPreprocessor(categorical="onehot", impute=True, scale=True).fit(X)
        out = p.transform(X)
        assert not np.isnan(out).any()
        assert "cat_a" in p.feature_names_out_
        assert np.allclose(out[:, 0].mean(), 0)

    def test_train_statistics_only(self, X):
        p = TabularPreprocessor(impute=True).fit(X)
        other = X.assign(num=[100.0, np.nan, 100.0, 100.0])
        assert p.transform(other)[1, 0] == 2.0  # median of training values 1 and 3

    def test_high_cardinality_falls_back_to_ordinal(self):
        X = pd.DataFrame({"c": [str(i) for i in range(100)]})
        p = TabularPreprocessor(categorical="onehot", max_onehot=10).fit(X)
        assert p.feature_names_out_ == ["c"]

    def test_all_nan_column_imputed_to_zero(self):
        X = pd.DataFrame({"a": [np.nan, np.nan], "b": [1.0, 2.0]})
        assert TabularPreprocessor(impute=True).fit(X).transform(X)[:, 0].tolist() == [0.0, 0.0]

    def test_missing_column(self, X):
        p = TabularPreprocessor().fit(X)
        with pytest.raises(SchemaError, match="cat"):
            p.transform(X.drop(columns="cat"))

    def test_column_order_independent(self, X):
        p = TabularPreprocessor().fit(X)
        np.testing.assert_array_equal(p.transform(X), p.transform(X[X.columns[::-1]]))
