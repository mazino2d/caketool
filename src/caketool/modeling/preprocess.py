"""Tabular preprocessing fitted on training rows only.

Turns a feature DataFrame into a float matrix any estimator accepts:

- bool → 0/1; datetime → seconds since epoch (NaT stays missing);
- non-numeric columns → ordinal codes (unknown and missing → -1) or one-hot (unknown
  ignored);
- ±inf → NaN; numeric NaN optionally imputed with the training median;
- numeric columns optionally standardised.
"""

from typing import Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

from caketool.core.errors import SchemaError


def _is_numeric(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


class TabularPreprocessor(TransformerMixin, BaseEstimator):
    """Encode a mixed-type DataFrame as a float matrix.

    Parameters
    ----------
    categorical : {"ordinal", "onehot"}
    impute : bool
        Fill numeric NaN with the training median (all-NaN columns get 0).
    scale : bool
        Standardise numeric columns with training mean and std.
    max_onehot : int
        Columns with more categories than this are ordinal-encoded even with
        ``categorical="onehot"``.

    Attributes
    ----------
    feature_names_in_ : list of str
    feature_names_out_ : list of str
    """

    def __init__(
        self,
        categorical: Literal["ordinal", "onehot"] = "ordinal",
        impute: bool = False,
        scale: bool = False,
        max_onehot: int = 50,
    ) -> None:
        self.categorical = categorical
        self.impute = impute
        self.scale = scale
        self.max_onehot = max_onehot

    def _to_numeric_frame(self, X: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for col in self.numeric_cols_:
            s = X[col]
            if pd.api.types.is_bool_dtype(s):
                values = s.astype("float64")
            elif pd.api.types.is_datetime64_any_dtype(s):
                values = (s - pd.Timestamp(0, tz=s.dt.tz)) / pd.Timedelta(seconds=1)
            else:
                values = pd.to_numeric(s, errors="coerce").astype("float64")
            out[col] = values.replace([np.inf, -np.inf], np.nan)
        return pd.DataFrame(out, index=X.index)

    def fit(self, X: pd.DataFrame, y: object = None) -> "TabularPreprocessor":
        if not isinstance(X, pd.DataFrame):
            raise SchemaError("TabularPreprocessor expects a DataFrame")
        self.feature_names_in_ = [str(c) for c in X.columns]
        self.numeric_cols_ = [
            c
            for c in X.columns
            if _is_numeric(X[c]) or pd.api.types.is_bool_dtype(X[c]) or pd.api.types.is_datetime64_any_dtype(X[c])
        ]
        cat_cols = [c for c in X.columns if c not in self.numeric_cols_]
        self.onehot_cols_: list = []
        self.ordinal_cols_: list = []
        for c in cat_cols:
            many = X[c].nunique(dropna=True) > self.max_onehot
            (self.ordinal_cols_ if self.categorical == "ordinal" or many else self.onehot_cols_).append(c)
        self.ordinal_: OrdinalEncoder | None = None
        self.onehot_: OneHotEncoder | None = None
        if self.ordinal_cols_:
            self.ordinal_ = OrdinalEncoder(
                handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1, dtype=np.float64
            ).fit(self._cat(X, self.ordinal_cols_))
        if self.onehot_cols_:
            self.onehot_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float64).fit(
                self._cat(X, self.onehot_cols_)
            )
        num = self._to_numeric_frame(X)
        self.medians_ = num.median().fillna(0.0)
        filled = num.fillna(self.medians_) if self.impute else num
        self.means_ = filled.mean().fillna(0.0)
        std = filled.std(ddof=0)
        self.stds_ = std.where(std > 0, 1.0).fillna(1.0)
        names = [str(c) for c in self.numeric_cols_] + [str(c) for c in self.ordinal_cols_]
        if self.onehot_ is not None:
            names += list(self.onehot_.get_feature_names_out([str(c) for c in self.onehot_cols_]))
        self.feature_names_out_ = names
        return self

    @staticmethod
    def _cat(X: pd.DataFrame, cols: list) -> pd.DataFrame:
        # One string dtype per column keeps sklearn's encoders from mixing types; missing → NaN.
        values = X[cols].to_numpy(dtype=object).astype(str).astype(object)
        values[X[cols].isna().to_numpy()] = np.nan
        return pd.DataFrame(values, columns=[str(c) for c in cols], index=X.index)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        missing = [c for c in self.feature_names_in_ if c not in X.columns]
        if missing:
            raise SchemaError(f"Missing feature columns: {missing}")
        num = self._to_numeric_frame(X)
        if self.impute:
            num = num.fillna(self.medians_)
        if self.scale:
            num = (num - self.means_) / self.stds_
        parts = [num.to_numpy(dtype=np.float64)]
        if self.ordinal_ is not None:
            parts.append(self.ordinal_.transform(self._cat(X, self.ordinal_cols_)))
        if self.onehot_ is not None:
            parts.append(self.onehot_.transform(self._cat(X, self.onehot_cols_)))
        return np.hstack(parts) if len(parts) > 1 else parts[0]

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        return np.asarray(self.feature_names_out_, dtype=object)
