"""Encoders fitted on the target, applied inside the model.

They live in the model (fitted in `ModelAdapter.fit`, saved in the bundle), so they are
fitted on training rows only and applied the same way at prediction time.

- ``target``: scikit-learn's `TargetEncoder` (smoothed mean of the target per category;
  per class for multiclass).
- ``woe``: weight of evidence per bin (numeric columns: training quantile bins;
  other columns: categories; missing values get their own bin), binary tasks only.
  Information value (IV) per column is kept in ``iv_``.

Training rows are encoded out of fold (``cv`` folds, seeded): each row's value comes from
an encoder that did not see that row, so the model cannot learn the row's own target.
Validation, test and new rows use the encoder fitted on all training rows.
"""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from caketool.core.config import EncoderConfig
from caketool.core.errors import ConfigError, SchemaError

MISSING = "__missing__"


def _category(s: pd.Series) -> pd.Series:
    return s.astype(object).where(s.notna(), MISSING).map(str)


class WOEColumn:
    """Weight of evidence of one column (binary target 0/1)."""

    def __init__(self, bins: int = 10, smoothing: float = 0.5) -> None:
        self.bins = bins
        self.smoothing = smoothing

    def _codes(self, s: pd.Series) -> pd.Series:
        if self.edges_ is not None:
            values = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)
            codes = np.searchsorted(self.edges_, values, side="right").astype(object)
            codes[np.isnan(values)] = MISSING
            return pd.Series(codes, index=s.index).map(str)
        return _category(s)

    def fit(self, s: pd.Series, y: np.ndarray) -> "WOEColumn":
        numeric = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
        self.edges_: np.ndarray | None = None
        if numeric:
            finite = pd.to_numeric(s, errors="coerce").dropna().to_numpy(dtype=float)
            edges = np.unique(np.quantile(finite, np.linspace(0, 1, self.bins + 1)[1:-1])) if len(finite) else []
            self.edges_ = np.asarray(edges, dtype=float)
        codes = self._codes(s)
        table = pd.crosstab(codes, y).reindex(columns=[0, 1], fill_value=0)
        events = table[1] + self.smoothing
        non_events = table[0] + self.smoothing
        dist_e = events / events.sum()
        dist_n = non_events / non_events.sum()
        woe = np.log(dist_e / dist_n)
        self.woe_ = woe.to_dict()
        self.iv_ = float(((dist_e - dist_n) * woe).sum())
        # Unseen categories: the WOE of a bin with no rows (smoothing only) is 0 on balance.
        return self

    def transform(self, s: pd.Series) -> np.ndarray:
        return self._codes(s).map(self.woe_).fillna(0.0).to_numpy(dtype=float)


class FeatureEncoders:
    """Fit and apply the configured encoders on a feature DataFrame.

    Parameters
    ----------
    specs : list of EncoderConfig
    task : {"binary", "multiclass", "regression"}
    seed : int
    """

    def __init__(self, specs: list[EncoderConfig], task: str, seed: int = 42) -> None:
        self.specs = list(specs)
        self.task = task
        self.seed = seed

    def _check(self, X: pd.DataFrame) -> None:
        seen: set[str] = set()
        for spec in self.specs:
            missing = [c for c in spec.columns if c not in X.columns]
            if missing:
                raise SchemaError(f"{spec.type} encoder: columns not in the features: {missing}")
            twice = seen & set(spec.columns)
            if twice:
                raise ConfigError(f"Columns encoded twice: {sorted(twice)}")
            seen |= set(spec.columns)
            if spec.type == "woe" and self.task != "binary":
                raise ConfigError("The woe encoder needs a binary task")

    def _new(self, spec: EncoderConfig) -> Any:
        if spec.type == "target":
            from sklearn.preprocessing import TargetEncoder

            target_type = {"binary": "binary", "multiclass": "multiclass", "regression": "continuous"}[self.task]
            smooth = spec.smooth if spec.smooth is not None else "auto"
            return TargetEncoder(target_type=target_type, smooth=smooth, cv=spec.cv, random_state=self.seed)
        return {c: WOEColumn(bins=spec.bins) for c in spec.columns}

    def _output_names(self, spec: EncoderConfig, enc: Any, column: str) -> list[str]:
        suffix = "te" if spec.type == "target" else "woe"
        if spec.type == "target" and self.task == "multiclass":
            return [f"{column}_{suffix}_{c}" for c in enc.classes_]
        return [f"{column}_{suffix}"]

    @staticmethod
    def _categories(X: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
        return pd.DataFrame({c: _category(X[c]) for c in columns}, index=X.index)

    def _split(self, spec: EncoderConfig, enc: Any, values: np.ndarray) -> dict[str, np.ndarray]:
        width = values.shape[1] // len(spec.columns)
        return {
            name: values[:, i * width + j]
            for i, c in enumerate(spec.columns)
            for j, name in enumerate(self._output_names(spec, enc, c))
        }

    def _apply(self, spec: EncoderConfig, enc: Any, X: pd.DataFrame) -> dict[str, np.ndarray]:
        if spec.type == "target":
            return self._split(spec, enc, enc.transform(self._categories(X, spec.columns)))
        return {f"{c}_woe": enc[c].transform(X[c]) for c in spec.columns}

    def _fit_woe(self, spec: EncoderConfig, X: pd.DataFrame, y: np.ndarray) -> dict[str, WOEColumn]:
        enc = self._new(spec)
        for c in spec.columns:
            enc[c].fit(X[c], y)
        return enc

    def _replace(self, X: pd.DataFrame, encoded: dict[str, dict[str, np.ndarray]]) -> pd.DataFrame:
        out = X.copy()
        for spec in self.specs:
            if not spec.keep_original:
                out = out.drop(columns=spec.columns)
        for values in encoded.values():
            for name, arr in values.items():
                if name in out.columns:
                    raise ConfigError(f"Encoded column {name!r} already exists")
                out[name] = arr
        return out

    def fit_transform(self, X: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
        """Fit on all rows (for later `transform`) and return the out-of-fold encoding of ``X``."""
        self._check(X)
        y = np.asarray(y)
        self.encoders_: list[Any] = []
        self.output_columns_: dict[str, str] = {}
        encoded: dict[str, dict[str, np.ndarray]] = {}
        for k, spec in enumerate(self.specs):
            if spec.type == "target":
                # fit_transform fits on all rows (kept for transform) and returns
                # cross-fitted values for the training rows.
                enc = self._new(spec)
                encoded[str(k)] = self._split(spec, enc, enc.fit_transform(self._categories(X, spec.columns), y))
            else:
                enc = self._fit_woe(spec, X, y)
                encoded[str(k)] = self._oof_woe(spec, X, y)
            self.encoders_.append(enc)
            for c in spec.columns:
                for name in self._output_names(spec, enc, c):
                    self.output_columns_[name] = c
        self.iv_ = {
            c: enc[c].iv_
            for spec, enc in zip(self.specs, self.encoders_, strict=True)
            if spec.type == "woe"
            for c in spec.columns
        }
        return self._replace(X, encoded)

    def _oof_woe(self, spec: EncoderConfig, X: pd.DataFrame, y: np.ndarray) -> dict[str, np.ndarray]:
        n = len(X)
        out = {f"{c}_woe": np.zeros(n) for c in spec.columns}
        n_splits = min(spec.cv, max(2, int(min(np.bincount(y.astype(int))))))
        if n_splits < 2 or n < 4:
            return self._apply(spec, self._fit_woe(spec, X, y), X)
        folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.seed).split(np.zeros(n), y)
        for tr, va in folds:
            enc = self._fit_woe(spec, X.iloc[tr], y[tr])
            for name, values in self._apply(spec, enc, X.iloc[va]).items():
                out[name][va] = values
        return out

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Encode new rows with the encoders fitted on all training rows."""
        self._check(X)
        encoded = {
            str(k): self._apply(s, e, X) for k, (s, e) in enumerate(zip(self.specs, self.encoders_, strict=True))
        }
        return self._replace(X, encoded)
