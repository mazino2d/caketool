"""Reference profile: a compact, JSON-serialisable summary of the training distribution.

Drift is measured against this profile, not against the raw training data, so it can
travel with the model version (``reference.json``) and be used where the training data
is not available.

- Numeric, integer, bool and datetime features: quantile bin edges from the reference
  rows, the share of rows per bin, a share for missing values (last bucket), and 101
  quantiles for an approximate Kolmogorov–Smirnov test.
- Categorical and string features: the most frequent categories, their shares, a share
  for all other categories and one for missing values.
"""

from datetime import datetime, timezone
from typing import Annotated, Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from caketool.core.errors import SchemaError
from caketool.data.schema import column_kind

OTHER = "__other__"
QUANTILES = np.linspace(0, 1, 101)


def as_numeric(s: pd.Series) -> np.ndarray:
    """Float values of a numeric, bool or datetime column; missing → NaN."""
    if pd.api.types.is_datetime64_any_dtype(s):
        ts = pd.to_datetime(s)
        tz = getattr(ts.dt, "tz", None)
        seconds = (ts - pd.Timestamp(0, tz=tz)).dt.total_seconds()
        return seconds.to_numpy(dtype=float, na_value=np.nan, copy=True)
    values = pd.to_numeric(s, errors="coerce").astype("float64")
    arr = values.to_numpy(dtype=float, na_value=np.nan, copy=True)
    arr[~np.isfinite(arr)] = np.nan
    return arr


def as_category(s: pd.Series) -> pd.Series:
    """String categories of a column; missing stays missing."""
    return s.astype(object).where(s.notna(), None).map(lambda v: None if v is None else str(v))


class NumericProfile(BaseModel):
    kind: Literal["numeric"] = "numeric"
    edges: list[float]
    proportions: list[float] = Field(description="Share per bin, then the missing share (last).")
    quantiles: list[float] = Field(default_factory=list)
    missing_rate: float
    mean: float | None = None
    std: float | None = None
    count: int

    def bucket_counts(self, values: np.ndarray) -> np.ndarray:
        """Counts per bin of ``values`` (NaN counted in the last, missing, bucket)."""
        missing = np.isnan(values)
        bins = np.searchsorted(np.asarray(self.edges, dtype=float), values[~missing], side="right")
        counts = np.bincount(bins, minlength=len(self.edges) + 1).astype(float)
        return np.append(counts, missing.sum())

    @classmethod
    def from_values(cls, values: np.ndarray, bins: int = 10) -> "NumericProfile":
        finite = values[~np.isnan(values)]
        if len(finite):
            edges = np.unique(np.quantile(finite, np.linspace(0, 1, bins + 1)[1:-1]))
            edges = edges[edges > finite.min()]  # an edge at the minimum leaves an empty bin
            quantiles = np.quantile(finite, QUANTILES).tolist()
        else:
            edges, quantiles = np.array([]), []
        profile = cls(
            edges=edges.tolist(),
            proportions=[],
            quantiles=quantiles,
            missing_rate=float(np.isnan(values).mean()) if len(values) else 0.0,
            mean=float(finite.mean()) if len(finite) else None,
            std=float(finite.std()) if len(finite) else None,
            count=len(values),
        )
        counts = profile.bucket_counts(values)
        profile.proportions = (counts / max(counts.sum(), 1)).tolist()
        return profile


class CategoricalProfile(BaseModel):
    kind: Literal["categorical"] = "categorical"
    categories: list[str]
    proportions: list[float] = Field(description="Share per category, then other, then missing.")
    missing_rate: float
    count: int

    def bucket_counts(self, values: pd.Series) -> np.ndarray:
        cats = as_category(values)
        index = {c: i for i, c in enumerate(self.categories)}
        n = len(self.categories)
        codes = cats.map(lambda v: n + 1 if v is None else index.get(v, n)).to_numpy(dtype=int)
        return np.bincount(codes, minlength=n + 2).astype(float)

    @classmethod
    def from_values(cls, values: pd.Series, max_categories: int = 50) -> "CategoricalProfile":
        cats = as_category(values)
        top = cats.dropna().value_counts().sort_index(kind="stable").sort_values(ascending=False, kind="stable")
        profile = cls(
            categories=[str(c) for c in top.index[:max_categories]],
            proportions=[],
            missing_rate=float(cats.isna().mean()) if len(cats) else 0.0,
            count=len(cats),
        )
        counts = profile.bucket_counts(values)
        profile.proportions = (counts / max(counts.sum(), 1)).tolist()
        return profile


FeatureProfile = Annotated[NumericProfile | CategoricalProfile, Field(discriminator="kind")]


def profile_column(s: pd.Series, bins: int = 10, max_categories: int = 50) -> FeatureProfile:
    """Profile one column according to its kind."""
    kind = column_kind(s, max_categories)
    if kind in ("integer", "numeric", "bool", "datetime"):
        return NumericProfile.from_values(as_numeric(s), bins)
    return CategoricalProfile.from_values(s, max_categories)


class ReferenceProfile(BaseModel):
    """Profiles of the reference features and, optionally, of the model's scores."""

    features: dict[str, FeatureProfile]
    prediction: NumericProfile | None = None
    n_rows: int
    bins: int = 10
    max_categories: int = 50
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @classmethod
    def from_frame(
        cls,
        df: pd.DataFrame,
        scores: np.ndarray | pd.Series | None = None,
        *,
        bins: int = 10,
        max_categories: int = 50,
    ) -> "ReferenceProfile":
        """Profile every column of ``df`` (pass the model features) and the ``scores``."""
        if bins < 2:
            raise SchemaError("bins must be >= 2")
        features = {str(c): profile_column(df[c], bins, max_categories) for c in df.columns}
        prediction = None
        if scores is not None:
            prediction = NumericProfile.from_values(np.asarray(scores, dtype=float), bins)
        return cls(features=features, prediction=prediction, n_rows=len(df), bins=bins, max_categories=max_categories)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ReferenceProfile":
        return cls.model_validate(data)
