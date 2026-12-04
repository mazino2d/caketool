"""Content fingerprints for datasets and splits.

A fingerprint changes when any value, dtype, column name, row order or index label
changes, and is stable across processes and machines for the same data and the same
pandas major version (pandas 3 gives strings a new default dtype). Column order does
not matter. Runs store fingerprints so a result can be tied to the exact data that
produced it.
"""

import hashlib

import numpy as np
import pandas as pd

from caketool.core.errors import CaketoolError


def _hash_column(series: pd.Series) -> np.ndarray:
    try:
        return pd.util.hash_pandas_object(series, index=False).to_numpy()
    except TypeError:
        # Unhashable cells (lists, dicts): fall back to their string form.
        return pd.util.hash_pandas_object(series.map(repr), index=False).to_numpy()


def dataset_fingerprint(df: pd.DataFrame, sample: int | None = None) -> str:
    """SHA-256 fingerprint of a DataFrame's content.

    Parameters
    ----------
    df : pandas.DataFrame
    sample : int, optional
        Hash only ``sample`` evenly spaced rows (plus the shape, schema and index of all
        rows) for very large frames. Faster, but a change confined to unsampled rows goes
        unnoticed. ``None`` (default) hashes every row.

    Returns
    -------
    str
        Hex digest, 64 characters.
    """
    if not isinstance(df, pd.DataFrame):
        raise CaketoolError(f"dataset_fingerprint expects a DataFrame, got {type(df).__name__}")
    if sample is not None and sample < 1:
        raise ValueError(f"sample must be positive, got {sample}")
    if df.columns.has_duplicates:
        raise CaketoolError(f"Duplicate column names: {sorted(df.columns[df.columns.duplicated()].unique())}")

    h = hashlib.sha256()
    h.update(f"rows={len(df)};cols={df.shape[1]}".encode())
    h.update(pd.util.hash_pandas_object(df.index.to_series(), index=False).to_numpy().tobytes())

    rows = df
    if sample is not None and len(df) > sample:
        positions = np.linspace(0, len(df) - 1, num=sample).round().astype(np.int64)
        rows = df.iloc[np.unique(positions)]
        h.update(f"sample={sample}".encode())

    for name in sorted(df.columns, key=str):
        col = rows[name]
        h.update(f"|{name!s}:{col.dtype!s}|".encode())
        h.update(_hash_column(col).tobytes())
    return h.hexdigest()


def array_fingerprint(*arrays: np.ndarray) -> str:
    """SHA-256 of integer index arrays, e.g. the train/valid/test positions of a split."""
    h = hashlib.sha256()
    for i, arr in enumerate(arrays):
        a = np.ascontiguousarray(np.asarray(arr, dtype=np.int64))
        h.update(f"#{i}:{a.size};".encode())
        h.update(a.tobytes())
    return h.hexdigest()
