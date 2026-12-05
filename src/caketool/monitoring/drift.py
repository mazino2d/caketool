"""Data and prediction drift against a `ReferenceProfile`.

Statistics per feature (all computed on the profile's buckets, missing values included
as their own bucket, so a jump in missing rate counts as drift):

- PSI, population stability index: ``Σ (a - e) · ln(a / e)``. Rule of thumb: < 0.1
  stable, 0.1–0.25 moderate shift, > 0.25 significant shift.
- JS, Jensen–Shannon divergence (base 2, in ``[0, 1]``).
- KS, Kolmogorov–Smirnov statistic (numeric only), approximated from the reference's
  101 quantiles.
- chi-square p-value of the current bucket counts against the reference shares.

The status of a feature (``ok`` / ``warn`` / ``drift``) comes from one statistic,
``DriftThresholds.metric`` (PSI by default), compared to its ``warn`` and ``drift``
thresholds. Columns the reference has but the current data lacks get ``missing``.
"""

from datetime import datetime, timezone
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, model_validator
from scipy import stats
from scipy.spatial.distance import jensenshannon

from caketool.core.errors import SchemaError

from .reference import (
    QUANTILES,
    CategoricalProfile,
    NumericProfile,
    ReferenceProfile,
    as_numeric,
)

Status = Literal["ok", "warn", "drift", "missing"]
_RANK = {"ok": 0, "warn": 1, "drift": 2, "missing": 3}
_EPS = 1e-4
_DEFAULTS = {"psi": (0.1, 0.25), "js": (0.05, 0.1), "ks": (0.1, 0.2)}


def _normalize(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    total = p.sum()
    p = (p / total if total > 0 else np.full(len(p), 1 / len(p))) + _EPS
    return p / p.sum()


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    """Population stability index between two distributions (shares or counts)."""
    e, a = _normalize(expected), _normalize(actual)
    return float(np.sum((a - e) * np.log(a / e)))


def js_divergence(expected: np.ndarray, actual: np.ndarray) -> float:
    """Jensen–Shannon divergence, base 2 (0 = identical, 1 = disjoint)."""
    return float(jensenshannon(_normalize(expected), _normalize(actual), base=2) ** 2)


def ks_from_quantiles(quantiles: list[float], values: np.ndarray) -> float | None:
    """KS statistic between the distribution given by reference quantiles and ``values``.

    The reference CDF is piecewise linear between distinct quantiles and right-continuous
    at repeated ones (a constant reference is a single step).
    """
    q = np.asarray(quantiles, dtype=float)
    x = np.sort(values[~np.isnan(values)])
    if len(q) == 0 or len(x) == 0:
        return None
    probs = QUANTILES[: len(q)]
    uq, last = np.unique(q[::-1], return_index=True)
    up = probs[::-1][last]  # highest probability at each distinct quantile
    up[-1] = 1.0
    points = np.union1d(x, uq)
    cur = np.searchsorted(x, points, side="right") / len(x)
    ref = np.interp(points, uq, up, left=0.0, right=1.0)
    return float(np.max(np.abs(cur - ref)))


def chi2_pvalue(expected: np.ndarray, counts: np.ndarray, n_ref: int | None = None) -> float | None:
    """p-value that ``counts`` come from the reference distribution.

    With ``n_ref`` (reference row count) it is a two-sample chi-square test on the
    reference and current bucket counts, which accounts for the reference being a sample
    too; without, a goodness-of-fit test against the shares ``expected``.
    """
    counts = np.asarray(counts, dtype=float)
    total = counts.sum()
    if total == 0:
        return None
    if n_ref:
        ref = np.asarray(expected, dtype=float) * n_ref
        keep = (ref + counts) > 0
        if keep.sum() < 2:
            return 1.0
        return float(stats.chi2_contingency(np.vstack([ref[keep], counts[keep]]), correction=False).pvalue)
    f_exp = _normalize(expected) * total
    return float(stats.chisquare(counts, f_exp).pvalue)


class DriftThresholds(BaseModel):
    """Which statistic decides a feature's status, and at what values.

    ``warn``/``drift`` default to 0.1/0.25 for PSI, 0.05/0.1 for JS and 0.1/0.2 for KS.
    KS does not apply to categorical features; they fall back to PSI.

    ``alpha``: a feature is flagged only if a chi-square test also rejects "same
    distribution" at this level. On small batches PSI and JS are inflated by sampling
    noise alone (expected PSI ≈ (buckets - 1) · (1/n + 1/n_ref), about 0.1 for 100 rows),
    so without this gate an unchanged feature can look drifted. ``None`` disables it.
    """

    metric: Literal["psi", "js", "ks"] = "psi"
    warn: float | None = None
    drift: float | None = None
    alpha: float | None = Field(0.05, gt=0, lt=1)

    @model_validator(mode="after")
    def _defaults(self) -> "DriftThresholds":
        warn, drift = _DEFAULTS[self.metric]
        self.warn = warn if self.warn is None else self.warn
        self.drift = drift if self.drift is None else self.drift
        if not 0 <= self.warn <= self.drift:
            raise ValueError("thresholds need 0 <= warn <= drift")
        return self

    def status(self, values: dict[str, float | None]) -> tuple[Status, str]:
        metric = self.metric if values.get(self.metric) is not None else "psi"
        warn, drift = (self.warn, self.drift) if metric == self.metric else _DEFAULTS["psi"]
        value = values[metric]
        assert value is not None and warn is not None and drift is not None
        if value >= drift:
            return "drift", metric
        return ("warn" if value >= warn else "ok"), metric


class FeatureDrift(BaseModel):
    """Drift statistics of one feature (or of the prediction)."""

    feature: str
    kind: Literal["numeric", "categorical"]
    status: Status
    metric: str | None = None
    psi: float | None = None
    js: float | None = None
    ks: float | None = None
    chi2_pvalue: float | None = None
    missing_rate_ref: float | None = None
    missing_rate_cur: float | None = None
    n: int = 0


class DriftReport(BaseModel):
    """Drift of every profiled feature and of the prediction."""

    features: list[FeatureDrift]
    prediction: FeatureDrift | None = None
    thresholds: DriftThresholds
    n_rows: int
    model: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def status(self) -> Status:
        """Worst status over features and prediction (``missing`` counts as worst)."""
        items = [*self.features, *([self.prediction] if self.prediction else [])]
        return max((i.status for i in items), key=_RANK.__getitem__, default="ok")

    @property
    def drifted(self) -> list[str]:
        return [f.feature for f in self.features if f.status == "drift"]

    @property
    def warned(self) -> list[str]:
        return [f.feature for f in self.features if f.status == "warn"]

    @property
    def missing(self) -> list[str]:
        return [f.feature for f in self.features if f.status == "missing"]

    def to_frame(self) -> pd.DataFrame:
        """One row per feature (prediction last, as ``__prediction__``), worst first."""
        rows = [f.model_dump() for f in self.features]
        if self.prediction is not None:
            rows.append({**self.prediction.model_dump(), "feature": "__prediction__"})
        df = pd.DataFrame(rows)
        if df.empty:
            return df
        df["_rank"] = df["status"].map(_RANK)
        return (
            df.sort_values(["_rank", "psi"], ascending=[False, False], kind="stable")
            .drop(columns="_rank")
            .reset_index(drop=True)
        )

    def summary(self, top: int = 10) -> str:
        lines = [
            f"Drift report ({self.n_rows} rows, metric={self.thresholds.metric}): status={self.status}, "
            f"{len(self.drifted)} drift, {len(self.warned)} warn, {len(self.missing)} missing "
            f"of {len(self.features)} features"
            + (f", prediction={self.prediction.status}" if self.prediction is not None else "")
        ]
        if self.prediction is not None:
            p = self.prediction
            lines.append(f"  prediction: {p.status} (psi={p.psi:.4f})")
        shown = [f for f in self.features if f.status != "ok"]
        shown.sort(key=lambda f: (-_RANK[f.status], -(f.psi or 0)))
        for f in shown[:top]:
            detail = "column missing" if f.status == "missing" else f"psi={f.psi:.4f} js={f.js:.4f}"
            if f.ks is not None:
                detail += f" ks={f.ks:.4f}"
            lines.append(f"  {f.status.upper():5s} {f.feature}: {detail}")
        if len(shown) > top:
            lines.append(f"  ... {len(shown) - top} more")
        return "\n".join(lines)

    def metrics(self) -> dict[str, float]:
        """Flat metrics for a tracker: counts and per-feature PSI."""
        out: dict[str, float] = {
            "drift.n_drift": float(len(self.drifted)),
            "drift.n_warn": float(len(self.warned)),
            "drift.n_missing": float(len(self.missing)),
            "drift.rows": float(self.n_rows),
        }
        for f in self.features:
            if f.psi is not None:
                out[f"drift.psi.{f.feature}"] = f.psi
        if self.prediction is not None and self.prediction.psi is not None:
            out["drift.psi.__prediction__"] = self.prediction.psi
        return out

    def log(self, run: Any) -> None:
        """Log `metrics` and the full report (``drift.json``) to a tracking `Run`."""
        run.log_metrics(self.metrics())
        run.log_dict(self.model_dump(mode="json"), "drift.json")


def _compare(name: str, profile: NumericProfile | CategoricalProfile, values: Any, th: DriftThresholds) -> FeatureDrift:
    expected = np.asarray(profile.proportions, dtype=float)
    if isinstance(profile, NumericProfile):
        arr = values if isinstance(values, np.ndarray) else as_numeric(values)
        counts = profile.bucket_counts(arr)
        ks = ks_from_quantiles(profile.quantiles, arr)
        missing = float(np.isnan(arr).mean()) if len(arr) else 0.0
    else:
        counts = profile.bucket_counts(values)
        ks = None
        missing = float(values.isna().mean()) if len(values) else 0.0
    stats_ = {"psi": psi(expected, counts), "js": js_divergence(expected, counts), "ks": ks}
    status, metric = th.status(stats_)
    p_value = chi2_pvalue(expected, counts, n_ref=profile.count)
    if th.alpha is not None and status != "ok" and p_value is not None and p_value >= th.alpha:
        status = "ok"  # within sampling noise
    return FeatureDrift(
        feature=name,
        kind=profile.kind,
        status=status,
        metric=metric,
        chi2_pvalue=p_value,
        missing_rate_ref=profile.missing_rate,
        missing_rate_cur=missing,
        n=int(counts.sum()),
        **stats_,
    )


class DriftDetector:
    """Compare current data (and scores) with a reference.

    Parameters
    ----------
    thresholds : DriftThresholds, optional
    bins, max_categories : int
        Used when `fit` builds the profile from a DataFrame.

    Examples
    --------
    >>> detector = DriftDetector().fit(train_df[features], scores=valid_scores)  # doctest: +SKIP
    >>> report = detector.detect(today_df, scores=today_scores)  # doctest: +SKIP
    >>> print(report.summary())  # doctest: +SKIP
    """

    def __init__(self, thresholds: DriftThresholds | None = None, bins: int = 10, max_categories: int = 50) -> None:
        self.thresholds = thresholds or DriftThresholds()
        self.bins = bins
        self.max_categories = max_categories
        self.reference_: ReferenceProfile | None = None
        self.model_: str | None = None

    def fit(
        self, reference: pd.DataFrame | ReferenceProfile | dict, scores: np.ndarray | None = None
    ) -> "DriftDetector":
        """Use ``reference``: a DataFrame to profile, a `ReferenceProfile` or its dict form."""
        if isinstance(reference, pd.DataFrame):
            reference = ReferenceProfile.from_frame(
                reference, scores, bins=self.bins, max_categories=self.max_categories
            )
        elif isinstance(reference, dict):
            reference = ReferenceProfile.from_dict(reference)
        self.reference_ = reference
        return self

    @classmethod
    def from_bundle(cls, bundle: Any, thresholds: DriftThresholds | None = None) -> "DriftDetector":
        """Detector for a `ModelBundle` whose version carries a reference profile."""
        if bundle.reference is None:
            raise SchemaError(
                f"{bundle.ref} has no reference profile (reference.json); retrain with caketool >= 2.0.0a2"
            )
        detector = cls(thresholds).fit(bundle.reference)
        detector.model_ = bundle.ref
        return detector

    def detect_log(self, logged: pd.DataFrame) -> DriftReport:
        """Drift of rows from `PredictionLog.read`: features plus the ``score`` column
        (classification) or ``prediction`` (regression) as the prediction."""
        column = "score" if "score" in logged.columns else "prediction"
        scores = logged[column] if column in logged.columns and pd.api.types.is_numeric_dtype(logged[column]) else None
        return self.detect(logged, scores=scores)

    def detect(self, current: pd.DataFrame, scores: np.ndarray | pd.Series | None = None) -> DriftReport:
        """Drift of ``current`` (and ``scores``) against the reference."""
        if self.reference_ is None:
            raise SchemaError("DriftDetector is not fitted")
        ref = self.reference_
        present = [f for f in ref.features if f in current.columns]
        if not present:
            raise SchemaError("None of the reference features are in the current data")
        results = []
        for name, profile in ref.features.items():
            if name not in current.columns:
                results.append(FeatureDrift(feature=name, kind=profile.kind, status="missing"))
                continue
            results.append(_compare(name, profile, current[name], self.thresholds))
        prediction = None
        if scores is not None and ref.prediction is not None:
            arr = np.asarray(scores, dtype=float)
            prediction = _compare("__prediction__", ref.prediction, arr, self.thresholds)
        return DriftReport(
            features=results, prediction=prediction, thresholds=self.thresholds, n_rows=len(current), model=self.model_
        )
