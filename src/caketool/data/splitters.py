"""Splitters: hold out validation/test rows (and CV folds) reproducibly.

A splitter is registered under the ``splitter`` plugin kind and called as
``splitter(df, split_config, *, target, seed, time_column, group_column) -> Split``.
All positions are integer row positions (``iloc``), sorted ascending inside each part.

Built-ins:

- ``random``: shuffled split by row fractions.
- ``stratified``: like ``random`` but keeps class proportions (classification).
- ``time``: training rows strictly before validation, validation strictly before test;
  rows sharing a timestamp never straddle a boundary. Uses ``cutoff`` if set.
- ``group``: whole groups go to one part (``group_column``); fractions are of groups.
- ``kfold``: a stratified (classification) or random test holdout, then K folds over the
  rest, stored in `Split.folds`.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

from caketool.core.config import ExperimentConfig, SplitConfig
from caketool.core.errors import ConfigError, DataQualityError
from caketool.core.registry import get_plugin, plugins

from .fingerprint import array_fingerprint

_EMPTY = np.array([], dtype=np.int64)


@dataclass(frozen=True)
class Split:
    """Row positions of each part of a split.

    Attributes
    ----------
    train, valid, test : numpy.ndarray
        Sorted integer positions; ``valid`` may be empty.
    folds : list of (train, valid) position pairs, optional
        Cross-validation folds over ``train`` (positions refer to the full frame).
    method : str
        The splitter that produced it.
    """

    train: np.ndarray
    valid: np.ndarray
    test: np.ndarray
    method: str
    folds: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)

    def __post_init__(self) -> None:
        parts = [self.train, self.valid, self.test]
        joined = np.concatenate(parts)
        if len(np.unique(joined)) != len(joined):
            raise DataQualityError("Split parts overlap")

    @property
    def sizes(self) -> dict[str, int]:
        return {"train": len(self.train), "valid": len(self.valid), "test": len(self.test)}

    def fingerprint(self) -> str:
        """SHA-256 over all part and fold positions."""
        arrays = [self.train, self.valid, self.test]
        for tr, va in self.folds:
            arrays += [tr, va]
        return array_fingerprint(*arrays)

    def apply(self, df: pd.DataFrame) -> dict[str, pd.DataFrame]:
        """Return ``{"train", "valid", "test"}`` sub-frames (``valid`` omitted when empty)."""
        out = {"train": df.iloc[self.train], "test": df.iloc[self.test]}
        if len(self.valid):
            out["valid"] = df.iloc[self.valid]
        return {k: out[k] for k in ("train", "valid", "test") if k in out}

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form (positions as lists)."""
        return {
            "method": self.method,
            "train": self.train.tolist(),
            "valid": self.valid.tolist(),
            "test": self.test.tolist(),
            "folds": [[tr.tolist(), va.tolist()] for tr, va in self.folds],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Split":
        def arr(x: list[int]) -> np.ndarray:
            return np.asarray(x, dtype=np.int64)

        return cls(
            train=arr(data["train"]),
            valid=arr(data["valid"]),
            test=arr(data["test"]),
            method=data["method"],
            folds=[(arr(tr), arr(va)) for tr, va in data.get("folds", [])],
        )


SplitterFn = Callable[..., Split]


def splitter(name: str) -> Callable[[SplitterFn], SplitterFn]:
    """Register a splitter function under ``name``."""
    return plugins.register("splitter", name)


def _sorted(a: np.ndarray) -> np.ndarray:
    return np.sort(np.asarray(a, dtype=np.int64))


def _n_rows(n: int, fraction: float) -> int:
    return int(round(n * fraction))


def _check_non_empty(n: int, cfg: SplitConfig) -> None:
    if n == 0:
        raise DataQualityError("Cannot split an empty dataset")
    n_test = _n_rows(n, cfg.test_size)
    n_valid = _n_rows(n, cfg.valid_size)
    if n_test == 0 or n - n_test - n_valid <= 0 or (cfg.valid_size > 0 and n_valid == 0):
        raise DataQualityError(f"{n} rows are too few for test_size={cfg.test_size}, valid_size={cfg.valid_size}")


def _target(df: pd.DataFrame, target: str | None) -> pd.Series:
    if target is None or target not in df.columns:
        raise DataQualityError(f"Target column {target!r} not in data")
    y = df[target]
    if y.isna().any():
        raise DataQualityError("Target has missing values; drop or fill them before splitting")
    return y


def _holdout(
    positions: np.ndarray, size: int, seed: int, stratify: np.ndarray | None, shuffle: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Split ``positions`` into (rest, held) with ``size`` held rows."""
    try:
        rest, held = train_test_split(positions, test_size=size, random_state=seed, shuffle=shuffle, stratify=stratify)
    except ValueError as e:
        raise DataQualityError(f"Cannot split: {e}") from e
    return rest, held


def _row_split(df: pd.DataFrame, cfg: SplitConfig, seed: int, stratify_by: pd.Series | None, method: str) -> Split:
    n = len(df)
    _check_non_empty(n, cfg)
    positions = np.arange(n, dtype=np.int64)
    strat = stratify_by.to_numpy() if stratify_by is not None else None
    rest, test = _holdout(positions, _n_rows(n, cfg.test_size), seed, strat, cfg.shuffle)
    valid = _EMPTY
    if cfg.valid_size > 0:
        strat_rest = strat[rest] if strat is not None else None
        rest, valid = _holdout(rest, _n_rows(n, cfg.valid_size), seed, strat_rest, cfg.shuffle)
    return Split(train=_sorted(rest), valid=_sorted(valid), test=_sorted(test), method=method)


@splitter("random")
def random_split(df: pd.DataFrame, cfg: SplitConfig, *, seed: int, **_: Any) -> Split:
    """Shuffled split by row fractions."""
    return _row_split(df, cfg, seed, None, "random")


@splitter("stratified")
def stratified_split(df: pd.DataFrame, cfg: SplitConfig, *, seed: int, target: str | None = None, **_: Any) -> Split:
    """Split keeping the class proportions of ``target`` in every part."""
    if not cfg.shuffle:
        raise ConfigError("split.method 'stratified' requires shuffle: true")
    return _row_split(df, cfg, seed, _target(df, target), "stratified")


def _time_boundary(times: pd.Series, n_after: int) -> Any:
    """Smallest timestamp such that about ``n_after`` rows are at or after it."""
    ordered = times.sort_values(kind="mergesort").to_numpy()
    return ordered[len(ordered) - n_after]


@splitter("time")
def time_split(df: pd.DataFrame, cfg: SplitConfig, *, time_column: str | None = None, **_: Any) -> Split:
    """Chronological split: train < valid < test in time, ties kept on one side.

    With ``cutoff``, test is every row at or after the cutoff; otherwise the latest
    ``test_size`` share of rows (rounded to a timestamp boundary). Validation is the
    latest ``valid_size`` share of the remaining rows.
    """
    if not time_column:
        raise ConfigError("split.method 'time' needs data.time_column")
    if time_column not in df.columns:
        raise DataQualityError(f"Time column {time_column!r} not in data")
    times = df[time_column]
    if not pd.api.types.is_datetime64_any_dtype(times) and not pd.api.types.is_numeric_dtype(times):
        try:
            times = pd.to_datetime(times)
        except (ValueError, TypeError) as e:
            raise DataQualityError(f"Time column {time_column!r} cannot be parsed as datetime: {e}") from e
    if times.isna().any():
        raise DataQualityError(f"Time column {time_column!r} has {int(times.isna().sum())} missing values")
    n = len(df)
    _check_non_empty(n, cfg)
    positions = np.arange(n, dtype=np.int64)

    if cfg.cutoff is not None:
        try:
            cutoff = pd.Timestamp(cfg.cutoff) if pd.api.types.is_datetime64_any_dtype(times) else float(cfg.cutoff)
        except (ValueError, TypeError) as e:
            raise ConfigError(f"split.cutoff {cfg.cutoff!r} does not match the time column type: {e}") from e
        if isinstance(cutoff, pd.Timestamp) and times.dt.tz is not None and cutoff.tzinfo is None:
            cutoff = cutoff.tz_localize(times.dt.tz)
        test_mask = (times >= cutoff).to_numpy()
    else:
        boundary = _time_boundary(times, _n_rows(n, cfg.test_size))
        test_mask = (times >= boundary).to_numpy()
    rest_mask = ~test_mask

    valid_mask = np.zeros(n, dtype=bool)
    if cfg.valid_size > 0 and rest_mask.any():
        rest_times = times[rest_mask]
        n_valid = min(_n_rows(n, cfg.valid_size), int(rest_mask.sum()))
        if n_valid > 0:
            boundary = _time_boundary(rest_times, n_valid)
            valid_mask = rest_mask & (times >= boundary).to_numpy()
    train_mask = rest_mask & ~valid_mask

    split = Split(train=positions[train_mask], valid=positions[valid_mask], test=positions[test_mask], method="time")
    if len(split.train) == 0 or len(split.test) == 0 or (cfg.valid_size > 0 and len(split.valid) == 0):
        raise DataQualityError(
            f"Time split left an empty part (sizes {split.sizes}); too many rows share a timestamp or the cutoff is outside the data"
        )
    return split


@splitter("group")
def group_split(df: pd.DataFrame, cfg: SplitConfig, *, seed: int, group_column: str | None = None, **_: Any) -> Split:
    """Whole groups per part; ``test_size``/``valid_size`` are fractions of groups."""
    if not group_column:
        raise ConfigError("split.method 'group' needs data.group_column")
    if group_column not in df.columns:
        raise DataQualityError(f"Group column {group_column!r} not in data")
    groups = df[group_column]
    if groups.isna().any():
        raise DataQualityError(f"Group column {group_column!r} has missing values")
    codes, uniques = pd.factorize(groups, sort=True)
    n_groups = len(uniques)
    _check_non_empty(n_groups, cfg)
    order = np.random.default_rng(seed).permutation(n_groups) if cfg.shuffle else np.arange(n_groups)
    n_test = _n_rows(n_groups, cfg.test_size)
    n_valid = _n_rows(n_groups, cfg.valid_size)
    test_groups = order[:n_test]
    valid_groups = order[n_test : n_test + n_valid]
    positions = np.arange(len(df), dtype=np.int64)
    test_mask = np.isin(codes, test_groups)
    valid_mask = np.isin(codes, valid_groups)
    return Split(
        train=positions[~test_mask & ~valid_mask],
        valid=positions[valid_mask],
        test=positions[test_mask],
        method="group",
    )


@splitter("kfold")
def kfold_split(
    df: pd.DataFrame, cfg: SplitConfig, *, seed: int, target: str | None = None, task: str = "binary", **_: Any
) -> Split:
    """Test holdout plus ``n_splits`` CV folds over the remaining rows.

    Stratified for classification tasks. ``valid_size`` must be 0: the folds play the
    validation role.
    """
    if cfg.valid_size > 0:
        raise ConfigError("split.method 'kfold' uses CV folds for validation; set split.valid_size to 0")
    classify = task in ("binary", "multiclass")
    base = _row_split(df, cfg, seed, _target(df, target) if classify else None, "kfold")
    rest = base.train
    if len(rest) < cfg.n_splits:
        raise DataQualityError(f"{len(rest)} training rows are too few for {cfg.n_splits} folds")
    if classify:
        y_rest = _target(df, target).to_numpy()[rest]
        kf: Any = StratifiedKFold(
            n_splits=cfg.n_splits, shuffle=cfg.shuffle, random_state=seed if cfg.shuffle else None
        )
        try:
            raw = list(kf.split(rest, y_rest))
        except ValueError as e:
            raise DataQualityError(f"Cannot build {cfg.n_splits} stratified folds: {e}") from e
    else:
        kf = KFold(n_splits=cfg.n_splits, shuffle=cfg.shuffle, random_state=seed if cfg.shuffle else None)
        raw = list(kf.split(rest))
    folds = [(_sorted(rest[tr]), _sorted(rest[va])) for tr, va in raw]
    return Split(train=rest, valid=_EMPTY, test=base.test, method="kfold", folds=folds)


def make_split(df: pd.DataFrame, config: ExperimentConfig) -> Split:
    """Split ``df`` with the splitter named by ``config.split.method``."""
    fn = get_plugin("splitter", config.split.method or "random")
    return fn(
        df,
        config.split,
        seed=config.seed,
        target=config.data.target,
        task=config.task,
        time_column=config.data.time_column,
        group_column=config.data.group_column,
    )
