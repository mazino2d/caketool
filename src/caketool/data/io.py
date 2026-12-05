"""Load a dataset and split it into feature/target columns according to `DataConfig`."""

from pathlib import Path

import pandas as pd

from caketool.core.config import DataConfig
from caketool.core.deps import check_dependencies
from caketool.core.errors import ConfigError, DataQualityError


def load_dataset(path: str | Path, format: str = "auto") -> pd.DataFrame:
    """Read a CSV or Parquet file.

    Parameters
    ----------
    path : str or Path
    format : {"auto", "csv", "parquet"}
        ``auto`` picks from the extension (``.parquet``/``.pq`` → parquet, else csv).
    """
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"Data file not found: {path}")
    if format == "auto":
        format = "parquet" if path.suffix.lower() in (".parquet", ".pq") else "csv"
    if format == "parquet":
        check_dependencies("pyarrow")
        return pd.read_parquet(path)
    if format == "csv":
        return pd.read_csv(path, float_precision="round_trip")  # exact floats on pandas 2 too
    raise ConfigError(f"Unsupported data format {format!r}")


def load_from_config(config: DataConfig) -> pd.DataFrame:
    """Load ``config.path`` with ``config.format``."""
    if not config.path:
        raise ConfigError("data.path is not set; pass a DataFrame instead or set data.path")
    return load_dataset(config.path, config.format)


def role_columns(config: DataConfig) -> list[str]:
    """Non-feature columns: target, ids, time, group and dropped columns."""
    cols = [config.target, *config.id_columns]
    cols += [c for c in (config.time_column, config.group_column) if c]
    cols += config.drop_columns
    return list(dict.fromkeys(cols))


def feature_columns(df: pd.DataFrame, config: DataConfig) -> list[str]:
    """Feature columns of ``df``: ``config.features`` if set, else every non-role column.

    Raises
    ------
    DataQualityError
        If configured columns are missing from ``df`` or no feature is left.
    """
    if config.features is not None:
        missing = [c for c in config.features if c not in df.columns]
        if missing:
            raise DataQualityError(f"Feature columns not in data: {missing}")
        features = list(config.features)
    else:
        roles = set(role_columns(config))
        features = [c for c in df.columns if c not in roles]
    if not features:
        raise DataQualityError("No feature columns left after removing target/id/time/group/drop columns")
    return features


def split_xy(df: pd.DataFrame, config: DataConfig) -> tuple[pd.DataFrame, pd.Series]:
    """Return ``(X, y)``: feature columns and the target column."""
    if config.target not in df.columns:
        raise DataQualityError(f"Target column {config.target!r} not in data")
    return df[feature_columns(df, config)], df[config.target]
