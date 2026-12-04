import numpy as np
import pandas as pd
import pytest

from caketool.core import CaketoolError
from caketool.data import array_fingerprint, dataset_fingerprint


@pytest.fixture
def df():
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "a": rng.normal(size=100),
            "b": rng.integers(0, 5, size=100),
            "c": pd.Categorical(rng.choice(["x", "y"], size=100)),
            "d": rng.choice(["p", "q", None], size=100),
        }
    )


class TestDatasetFingerprint:
    def test_stable(self, df):
        assert dataset_fingerprint(df) == dataset_fingerprint(df.copy())
        assert len(dataset_fingerprint(df)) == 64

    def test_column_order_ignored(self, df):
        assert dataset_fingerprint(df) == dataset_fingerprint(df[["d", "c", "b", "a"]])

    def test_value_change(self, df):
        other = df.copy()
        other.loc[50, "a"] += 1e-9
        assert dataset_fingerprint(df) != dataset_fingerprint(other)

    def test_row_order_matters(self, df):
        assert dataset_fingerprint(df) != dataset_fingerprint(df.iloc[::-1])

    def test_index_matters(self, df):
        assert dataset_fingerprint(df) != dataset_fingerprint(df.set_axis(range(1, 101)))

    def test_dtype_matters(self, df):
        assert dataset_fingerprint(df) != dataset_fingerprint(df.astype({"b": "float64"}))

    def test_column_rename(self, df):
        assert dataset_fingerprint(df) != dataset_fingerprint(df.rename(columns={"a": "z"}))

    def test_missing_vs_value(self):
        a = pd.DataFrame({"x": [1.0, np.nan]})
        b = pd.DataFrame({"x": [1.0, 0.0]})
        assert dataset_fingerprint(a) != dataset_fingerprint(b)

    def test_empty(self):
        assert dataset_fingerprint(pd.DataFrame({"x": []})) != dataset_fingerprint(pd.DataFrame())

    def test_unhashable_cells(self):
        df = pd.DataFrame({"x": [[1, 2], [3]]})
        assert dataset_fingerprint(df) == dataset_fingerprint(df.copy())

    def test_sample(self, df):
        full = dataset_fingerprint(df)
        sampled = dataset_fingerprint(df, sample=10)
        assert sampled != full
        assert sampled == dataset_fingerprint(df.copy(), sample=10)
        assert dataset_fingerprint(df, sample=1000) == full  # no sampling when small

    def test_duplicate_columns(self):
        df = pd.DataFrame([[1, 2]], columns=["a", "a"])
        with pytest.raises(CaketoolError, match="Duplicate"):
            dataset_fingerprint(df)

    def test_not_a_frame(self):
        with pytest.raises(CaketoolError):
            dataset_fingerprint([1, 2])  # type: ignore[arg-type]


def test_array_fingerprint():
    a, b = np.array([1, 2]), np.array([3])
    assert array_fingerprint(a, b) == array_fingerprint([1, 2], [3])
    assert array_fingerprint(a, b) != array_fingerprint(np.array([1]), np.array([2, 3]))
