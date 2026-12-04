import sys

import pandas as pd
import pytest

from caketool.core import ConfigError, DataConfig, DataQualityError
from caketool.data import feature_columns, load_dataset, load_from_config, split_xy


@pytest.fixture
def df():
    return pd.DataFrame({"id": [1, 2], "t": ["2024-01-01", "2024-01-02"], "a": [1, 2], "b": [3, 4], "y": [0, 1]})


def test_feature_columns_default(df):
    cfg = DataConfig(target="y", id_columns=["id"], time_column="t")
    assert feature_columns(df, cfg) == ["a", "b"]


def test_feature_columns_explicit_and_drop(df):
    assert feature_columns(df, DataConfig(target="y", features=["b"])) == ["b"]
    assert feature_columns(df, DataConfig(target="y", drop_columns=["id", "t", "a"])) == ["b"]


def test_feature_columns_missing(df):
    with pytest.raises(DataQualityError, match="not in data"):
        feature_columns(df, DataConfig(target="y", features=["zz"]))


def test_split_xy(df):
    X, y = split_xy(df, DataConfig(target="y", id_columns=["id"], time_column="t"))
    assert list(X.columns) == ["a", "b"] and y.tolist() == [0, 1]
    with pytest.raises(DataQualityError):
        split_xy(df.drop(columns="y"), DataConfig(target="y"))


def test_load_csv(df, tmp_path):
    path = tmp_path / "d.csv"
    df.to_csv(path, index=False)
    assert load_dataset(path).shape == df.shape
    assert load_from_config(DataConfig(target="y", path=str(path))).shape == df.shape


def test_load_errors(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_dataset(tmp_path / "nope.csv")
    with pytest.raises(ConfigError, match="data.path"):
        load_from_config(DataConfig(target="y"))


def test_parquet_needs_pyarrow(tmp_path, monkeypatch):
    path = tmp_path / "d.parquet"
    path.write_bytes(b"x")
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    with pytest.raises(ImportError, match=r"caketool\[parquet\]"):
        load_dataset(path)
