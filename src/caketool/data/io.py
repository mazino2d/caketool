"""Load a dataset and split it into feature/target columns according to `DataConfig`."""

from pathlib import Path

import pandas as pd

from caketool.core.config import ConnectionConfig, DataConfig, SourceConfig
from caketool.core.errors import ConfigError, DataQualityError

from .sources import FileSource, Source, open_source


def load_dataset(path: str | Path, format: str = "auto", storage_options: dict | None = None) -> pd.DataFrame:
    """Read a CSV or Parquet file from a local path or an fsspec URL (see `FileSource`).

    Parameters
    ----------
    path : str or Path
    format : {"auto", "csv", "parquet"}
        ``auto`` picks from the extension (``.parquet``/``.pq`` → parquet, else csv).
    storage_options : dict, optional
        fsspec options for URLs such as ``gs://``.
    """
    if format not in ("auto", "csv", "parquet"):
        raise ConfigError(f"Unsupported data format {format!r}")
    return FileSource(path, format, storage_options).read()  # type: ignore[arg-type]


def data_source(config: DataConfig, connections: dict[str, ConnectionConfig] | None = None) -> Source:
    """The `Source` for ``config.source``, or a file source for ``config.path``/``config.format``.

    Raises
    ------
    ConfigError
        If neither ``data.source`` nor ``data.path`` is set.
    """
    if config.source is not None:
        return open_source(config.source, connections)
    if not config.path:
        raise ConfigError("data.path or data.source is not set; pass a DataFrame instead or set one of them")
    return open_source(SourceConfig(uri=config.path, format=config.format))


def load_from_config(config: DataConfig, connections: dict[str, ConnectionConfig] | None = None) -> pd.DataFrame:
    """Read the data named by ``config.source`` or ``config.path``."""
    return data_source(config, connections).read()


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
