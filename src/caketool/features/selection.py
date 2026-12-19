"""Feature selection on training rows only.

Each step is a plugin of kind ``selector``: a function ``(X, context, **options)`` that
returns ``{feature: reason}`` for the features it drops. Steps run in order on the
features the previous steps kept. Statistics use at most ``max_rows`` training rows
(a seeded sample that keeps row order), never validation or test rows.

Built-in steps that do not use the target: ``missing``, ``constant``, ``correlation``,
``stability``. ``importance`` uses the target (null importance), still on training rows
only, so validation and test metrics stay honest.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from caketool.core.config import SelectionConfig
from caketool.core.errors import ConfigError
from caketool.core.logging import get_logger
from caketool.core.registry import plugins
from caketool.monitoring.drift import psi
from caketool.monitoring.reference import as_numeric, profile_column

logger = get_logger(__name__)


@dataclass
class SelectionContext:
    """What a selector may use besides the feature matrix."""

    y: pd.Series | None = None
    time: pd.Series | None = None
    task: str | None = None
    seed: int = 0
    fit_model: Callable[[pd.DataFrame, Any], Any] | None = None


@dataclass
class SelectionResult:
    """Kept features, dropped features with step and reason, and per-step counts."""

    kept: list[str]
    dropped: dict[str, dict[str, str]] = field(default_factory=dict)
    steps: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"kept": self.kept, "dropped": self.dropped, "steps": self.steps}


def selector(name: str) -> Callable:
    """Register a selection step under ``name``."""
    return plugins.register("selector", name)


def _numeric_matrix(X: pd.DataFrame) -> pd.DataFrame:
    cols = {}
    for c in X.columns:
        s = X[c]
        if pd.api.types.is_bool_dtype(s) or str(s.dtype) == "boolean":
            cols[c] = s.astype("Float64").astype(float)
        elif pd.api.types.is_numeric_dtype(s):
            cols[c] = s.astype(float)
    return pd.DataFrame(cols, index=X.index)


@selector("missing")
def select_missing(X: pd.DataFrame, ctx: SelectionContext, max_rate: float = 0.95) -> dict[str, str]:
    """Drop features missing in more than ``max_rate`` of training rows."""
    rates = X.isna().mean()
    return {c: f"missing rate {r:.3f} > {max_rate}" for c, r in rates.items() if r > max_rate}


@selector("constant")
def select_constant(X: pd.DataFrame, ctx: SelectionContext, max_share: float = 1.0) -> dict[str, str]:
    """Drop features whose most common value (missing counts as a value) covers at least
    ``max_share`` of training rows (``1.0``: only truly constant features)."""
    out = {}
    for c in X.columns:
        top = X[c].value_counts(dropna=False, normalize=True)
        share = float(top.iloc[0]) if len(top) else 1.0
        if share >= max_share:
            out[c] = "constant" if share >= 1.0 else f"top value share {share:.3f} >= {max_share}"
    return out


@selector("correlation")
def select_correlation(
    X: pd.DataFrame, ctx: SelectionContext, threshold: float = 0.95, method: str = "pearson"
) -> dict[str, str]:
    """Drop a numeric feature whose absolute correlation with an earlier kept feature is
    above ``threshold`` (features are visited in order; missing values are mean-filled)."""
    if method not in ("pearson", "spearman"):
        raise ConfigError("correlation method must be pearson or spearman")
    num = _numeric_matrix(X)
    if method == "spearman":
        num = num.rank()
    num = num.loc[:, num.std() > 0]
    if num.shape[1] < 2:
        return {}
    values = num.fillna(num.mean()).to_numpy()
    corr = np.abs(np.corrcoef(values, rowvar=False))
    names = list(num.columns)
    kept: list[int] = []
    out = {}
    for j in range(len(names)):
        hits = [i for i in kept if corr[i, j] > threshold]
        if hits:
            best = max(hits, key=lambda i: corr[i, j])
            out[names[j]] = f"|corr| {corr[best, j]:.3f} with {names[best]} > {threshold}"
        else:
            kept.append(j)
    return out


@selector("stability")
def select_stability(X: pd.DataFrame, ctx: SelectionContext, max_psi: float = 0.25, bins: int = 10) -> dict[str, str]:
    """Drop features whose distribution shifts over time: PSI between the older and the
    newer half of training rows (ordered by ``data.time_column``) above ``max_psi``."""
    if ctx.time is None:
        raise ConfigError("The stability step needs data.time_column to order training rows")
    order = np.argsort(pd.Series(ctx.time).to_numpy(), kind="stable")
    half = len(order) // 2
    if half == 0:
        return {}
    old, new = X.iloc[order[:half]], X.iloc[order[half:]]
    out = {}
    for c in X.columns:
        profile = profile_column(old[c], bins=bins)
        counts = profile.bucket_counts(new[c] if profile.kind == "categorical" else as_numeric(new[c]))
        value = psi(np.asarray(profile.proportions), counts)
        if value > max_psi:
            out[c] = f"psi {value:.3f} > {max_psi} between older and newer training rows"
    return out


@selector("importance")
def select_importance(
    X: pd.DataFrame,
    ctx: SelectionContext,
    null_runs: int = 5,
    percentile: float = 75.0,
    keep_top: int | None = None,
    params: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Null importance: fit the model on the real target and on ``null_runs`` shuffled
    targets; drop a feature whose real importance is not above the ``percentile`` of
    its null importances (with ``null_runs: 0``, drop zero-importance features). Then
    keep at most ``keep_top`` features by real importance. Uses training rows only."""
    if ctx.fit_model is None or ctx.y is None:
        raise ConfigError("The importance step needs the training target and a model")
    if not 0 <= percentile <= 100:
        raise ConfigError("importance percentile must be between 0 and 100")
    overrides = dict(params or {})

    def importances(y: pd.Series) -> pd.Series:
        values = ctx.fit_model(X, y, **overrides).feature_importance()  # type: ignore[misc]
        if values is None:
            raise ConfigError(
                "The importance step needs a model with feature importances or coefficients "
                "(for example lightgbm, xgboost or a random forest)"
            )
        return values.reindex(X.columns).fillna(0.0)

    real = importances(ctx.y)
    drops: dict[str, str] = {}
    if null_runs > 0:
        rng = np.random.default_rng(ctx.seed)
        nulls = [importances(pd.Series(rng.permutation(ctx.y.to_numpy()), index=ctx.y.index)) for _ in range(null_runs)]
        cutoff = pd.concat(nulls, axis=1).quantile(percentile / 100, axis=1)
        for c in X.columns:
            if real[c] <= cutoff[c]:
                drops[c] = f"importance {real[c]:.4g} <= null p{percentile:g} {cutoff[c]:.4g}"
    else:
        drops = {c: "zero importance" for c in X.columns if real[c] <= 0}
    if keep_top is not None:
        remaining = real.drop(index=list(drops)).sort_values(ascending=False, kind="stable")
        for rank, c in enumerate(remaining.index):
            if rank >= keep_top:
                drops[c] = f"not in the top {keep_top} by importance"
    return drops


def select_features(
    X: pd.DataFrame, config: SelectionConfig, context: SelectionContext | None = None
) -> SelectionResult:
    """Run the configured steps on training rows ``X``; returns the kept features in order.

    Raises
    ------
    ConfigError
        If ``keep`` names a feature not in ``X`` or a step's options are invalid.
    """
    ctx = context or SelectionContext()
    missing_keep = sorted(set(config.keep) - set(X.columns))
    if missing_keep:
        raise ConfigError(f"selection.keep names unknown features: {missing_keep}")
    if len(X) > config.max_rows:
        rng = np.random.default_rng(ctx.seed)
        rows = np.sort(rng.choice(len(X), size=config.max_rows, replace=False))
        X = X.iloc[rows]
        ctx = SelectionContext(
            y=None if ctx.y is None else ctx.y.iloc[rows],
            time=None if ctx.time is None else ctx.time.iloc[rows],
            task=ctx.task,
            seed=ctx.seed,
            fit_model=ctx.fit_model,
        )
    kept = list(X.columns)
    result = SelectionResult(kept=kept)
    for step in config.steps:
        options = dict(step.model_extra or {})
        fn = plugins.get("selector", step.type)
        candidates = [c for c in kept if c not in config.keep]
        try:
            drops = fn(X[candidates], ctx, **options) if candidates else {}
        except TypeError as e:
            raise ConfigError(f"selection step {step.type!r}: {e}") from e
        for name, reason in drops.items():
            result.dropped[name] = {"step": step.type, "reason": reason}
        kept = [c for c in kept if c not in drops]
        result.steps.append({"type": step.type, "dropped": len(drops), "kept": len(kept)})
        logger.info("selection %s: dropped %d, kept %d", step.type, len(drops), len(kept))
    result.kept = kept
    if not kept:
        raise ConfigError("Feature selection dropped every feature")
    return result
