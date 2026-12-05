"""Data quality checks.

A check is a callable ``check(ctx, **params) -> list[CheckResult]`` registered under the
``check`` plugin kind. `run_checks` runs a set of them over one DataFrame and returns a
`QualityReport`; `check_split` compares the parts of a split (overlap, time order).

Levels: ``error`` means training on this data gives a wrong or meaningless result;
``warn`` means it deserves a look; ``info`` is context.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.metrics import roc_auc_score

from caketool.core.config import DataConfig, Task
from caketool.core.errors import DataQualityError
from caketool.core.logging import get_logger
from caketool.core.registry import get_plugin, plugins

from .io import feature_columns

logger = get_logger(__name__)

Level = Literal["info", "warn", "error"]
_RANK = {"info": 0, "warn": 1, "error": 2}

DEFAULT_CHECKS = ("empty", "target", "missing_rate", "constant", "duplicates", "infinite", "leakage")


class CheckResult(BaseModel):
    """One finding of a check."""

    check: str
    level: Level
    message: str
    column: str | None = None
    value: float | None = None


class QualityReport(BaseModel):
    """All findings of a `run_checks` or `check_split` call."""

    results: list[CheckResult] = Field(default_factory=list)

    def at_least(self, level: Level) -> list[CheckResult]:
        return [r for r in self.results if _RANK[r.level] >= _RANK[level]]

    @property
    def errors(self) -> list[CheckResult]:
        return [r for r in self.results if r.level == "error"]

    @property
    def warnings(self) -> list[CheckResult]:
        return [r for r in self.results if r.level == "warn"]

    def failed(self, fail_on: Literal["error", "warn", "never"] = "error") -> bool:
        """Whether a finding at or above ``fail_on`` exists."""
        return fail_on != "never" and bool(self.at_least(fail_on))

    def raise_if_failed(self, fail_on: Literal["error", "warn", "never"] = "error") -> None:
        """Raise `DataQualityError` listing the findings at or above ``fail_on``."""
        if self.failed(fail_on):
            raise DataQualityError("Data quality check failed:\n" + self.summary(fail_on))

    def summary(self, min_level: Level = "info", max_per_check: int = 5) -> str:
        """Findings at ``min_level`` or above; a check with many column findings lists the
        first ``max_per_check`` and counts the rest."""
        lines = []
        counts: dict[tuple[str, str], int] = {}
        for r in self.at_least(min_level):
            key = (r.check, r.level)
            counts[key] = counts.get(key, 0) + 1
            if counts[key] > max_per_check:
                continue
            where = f" [{r.column}]" if r.column else ""
            lines.append(f"  {r.level.upper():5} {r.check}{where}: {r.message}")
        for (check, level), n in counts.items():
            if n > max_per_check:
                lines.append(f"  {level.upper():5} {check}: … {n - max_per_check} more column(s)")
        return "\n".join(lines) or "  no findings"

    def merge(self, other: "QualityReport") -> "QualityReport":
        return QualityReport(results=[*self.results, *other.results])


@dataclass
class CheckContext:
    """What a check sees."""

    df: pd.DataFrame
    config: DataConfig
    task: Task
    features: list[str]

    @property
    def target(self) -> pd.Series | None:
        return self.df[self.config.target] if self.config.target in self.df.columns else None


CheckFn = Callable[..., list[CheckResult]]


def check(name: str) -> Callable[[CheckFn], CheckFn]:
    """Register a check function under ``name``."""
    return plugins.register("check", name)


def _numeric(df: pd.DataFrame, cols: Sequence[str]) -> list[str]:
    return [c for c in cols if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]


@check("empty")
def check_empty(ctx: CheckContext) -> list[CheckResult]:
    """Error on a frame with no rows."""
    if len(ctx.df) == 0:
        return [CheckResult(check="empty", level="error", message="data has no rows")]
    return []


@check("target")
def check_target(ctx: CheckContext, min_class_count: int = 10) -> list[CheckResult]:
    """Target present, without missing values, and with a shape matching the task."""
    name = "target"
    y = ctx.target
    if y is None:
        return [CheckResult(check=name, level="error", message=f"target column {ctx.config.target!r} not in data")]
    out = []
    n_missing = int(y.isna().sum())
    if n_missing:
        out.append(
            CheckResult(check=name, level="error", message=f"{n_missing} rows with missing target", value=n_missing)
        )
    y = y.dropna()
    if len(y) == 0:
        return out
    n_classes = y.nunique()
    if ctx.task == "binary" and n_classes != 2:
        out.append(CheckResult(check=name, level="error", message=f"binary task needs 2 classes, found {n_classes}"))
    elif ctx.task == "multiclass" and n_classes < 3:
        level: Level = "error" if n_classes < 2 else "warn"
        out.append(CheckResult(check=name, level=level, message=f"multiclass task with {n_classes} classes"))
    elif ctx.task == "regression":
        if not pd.api.types.is_numeric_dtype(y) or pd.api.types.is_bool_dtype(y):
            out.append(CheckResult(check=name, level="error", message=f"regression target has dtype {y.dtype}"))
        elif not np.isfinite(y.to_numpy(dtype=float)).all():
            out.append(CheckResult(check=name, level="error", message="regression target has infinite values"))
        elif n_classes < 2:
            out.append(CheckResult(check=name, level="error", message="regression target is constant"))
    if ctx.task in ("binary", "multiclass") and n_classes >= 2:
        counts = y.value_counts()
        rare = counts[counts < min_class_count]
        for cls, cnt in rare.items():
            out.append(
                CheckResult(check=name, level="warn", message=f"class {cls!r} has only {cnt} rows", value=float(cnt))
            )
        minority = counts.min() / counts.sum()
        out.append(
            CheckResult(check=name, level="info", message=f"minority class share {minority:.2%}", value=minority)
        )
    return out


@check("missing_rate")
def check_missing_rate(ctx: CheckContext, warn: float = 0.5, error: float = 1.0) -> list[CheckResult]:
    """Share of missing values per feature: ``warn`` and ``error`` thresholds (inclusive)."""
    if len(ctx.df) == 0:
        return []
    out = []
    rates = ctx.df[ctx.features].isna().mean()
    for col, rate in rates.items():
        if rate >= error:
            out.append(
                CheckResult(
                    check="missing_rate", level="error", column=str(col), message=f"{rate:.1%} missing", value=rate
                )
            )
        elif rate >= warn:
            out.append(
                CheckResult(
                    check="missing_rate", level="warn", column=str(col), message=f"{rate:.1%} missing", value=rate
                )
            )
    return out


@check("constant")
def check_constant(ctx: CheckContext) -> list[CheckResult]:
    """Features with at most one distinct non-missing value carry no signal."""
    out = []
    for col in ctx.features:
        if ctx.df[col].nunique(dropna=True) <= 1:
            out.append(CheckResult(check="constant", level="warn", column=str(col), message="constant column"))
    return out


@check("duplicates")
def check_duplicates(ctx: CheckContext, warn: float = 0.01) -> list[CheckResult]:
    """Duplicate ids are an error (they break joins and leak across splits); duplicate
    full rows above ``warn`` share are a warning."""
    out = []
    ids = [c for c in ctx.config.id_columns if c in ctx.df.columns]
    if ids:
        n = int(ctx.df.duplicated(subset=ids).sum())
        if n:
            out.append(CheckResult(check="duplicates", level="error", message=f"{n} duplicate ids on {ids}", value=n))
    if len(ctx.df):
        try:
            share = float(ctx.df.duplicated().mean())
        except TypeError:  # unhashable cells
            share = 0.0
        if share >= warn:
            out.append(
                CheckResult(check="duplicates", level="warn", message=f"{share:.1%} duplicate rows", value=share)
            )
    return out


@check("infinite")
def check_infinite(ctx: CheckContext) -> list[CheckResult]:
    """Infinite values in numeric features."""
    out = []
    for col in _numeric(ctx.df, ctx.features):
        n = int(np.isinf(ctx.df[col].to_numpy(dtype=float, na_value=np.nan)).sum())
        if n:
            out.append(
                CheckResult(check="infinite", level="warn", column=str(col), message=f"{n} infinite values", value=n)
            )
    return out


@check("leakage")
def check_leakage(ctx: CheckContext, threshold: float = 0.98) -> list[CheckResult]:
    """Features that almost determine the target, usually a leaked label or a
    post-outcome field.

    - numeric feature, binary task: single-feature AUC (or 1 - AUC) ≥ ``threshold``;
    - numeric feature, regression: |Spearman| ≥ ``threshold``;
    - categorical feature, classification: more than 2 levels and every level maps to a
      single target value.

    Numeric features are not scored for multiclass targets."""
    y = ctx.target
    if y is None or len(ctx.df) < 10:
        return []
    out = []
    mask = y.notna()
    y = y[mask]
    if y.nunique() < 2:
        return []
    y_num = y.astype(float) if pd.api.types.is_numeric_dtype(y) else pd.Series(pd.factorize(y)[0], index=y.index)
    numeric = set(_numeric(ctx.df, ctx.features))
    for col in ctx.features:
        x = ctx.df.loc[mask, col]
        if col in numeric:
            valid = x.notna() & np.isfinite(x.to_numpy(dtype=float, na_value=np.nan))
            if valid.sum() < 10 or x[valid].nunique() < 2:
                continue
            xv = x[valid].astype(float)
            if ctx.task == "binary":
                if y_num[valid].nunique() < 2:
                    continue
                auc = roc_auc_score(y_num[valid], xv)
                score, label = max(auc, 1 - auc), "single-feature AUC"
            elif ctx.task == "regression":
                rho = xv.corr(y_num[valid], method="spearman")
                if pd.isna(rho):
                    continue
                score, label = abs(rho), "|spearman| with target"
            else:
                continue
            if score >= threshold:
                out.append(
                    CheckResult(
                        check="leakage", level="warn", column=str(col), message=f"{label} = {score:.3f}", value=score
                    )
                )
        elif ctx.task != "regression":
            pairs = pd.DataFrame({"x": x.astype("object"), "y": y}).dropna()
            n_levels = pairs["x"].nunique()
            if 2 < n_levels < len(pairs) * 0.5 and pairs.groupby("x")["y"].nunique().max() == 1:
                out.append(
                    CheckResult(
                        check="leakage",
                        level="warn",
                        column=str(col),
                        message="every category maps to a single target value",
                    )
                )
    return out


def run_checks(
    df: pd.DataFrame,
    config: DataConfig,
    task: Task,
    checks: Sequence[str] | None = None,
    params: dict[str, dict[str, Any]] | None = None,
) -> QualityReport:
    """Run data quality checks on ``df``.

    Parameters
    ----------
    df : pandas.DataFrame
        The full dataset (features, target and role columns).
    config : DataConfig
    task : {"binary", "multiclass", "regression"}
    checks : list of str, optional
        Check names; default ``config.checks`` or `DEFAULT_CHECKS`.
    params : dict, optional
        Per-check keyword arguments; default ``config.check_params``.

    Returns
    -------
    QualityReport
    """
    names = list(checks if checks is not None else (config.checks if config.checks is not None else DEFAULT_CHECKS))
    params = params if params is not None else config.check_params
    unknown_params = set(params) - set(names)
    if unknown_params:
        logger.warning("check_params given for checks that do not run: %s", sorted(unknown_params))
    try:
        features = feature_columns(df, config)
    except DataQualityError as e:
        return QualityReport(results=[CheckResult(check="features", level="error", message=str(e))])
    ctx = CheckContext(df=df, config=config, task=task, features=features)
    results: list[CheckResult] = []
    for name in names:
        fn = get_plugin("check", name)
        results.extend(fn(ctx, **params.get(name, {})))
    return QualityReport(results=results)


def check_split(parts: dict[str, pd.DataFrame], config: DataConfig, time_ordered: bool = False) -> QualityReport:
    """Check the parts of a split against each other.

    - The same id in two parts is an error (the model is evaluated on rows it trained on).
    - The same group in two parts is an error when ``config.group_column`` is set.
    - With ``time_ordered``, every training time must be strictly before every later part's
      earliest time, for every pair in the given order (train, valid, test).
    """
    results: list[CheckResult] = []
    names = list(parts)
    keys = [("id", config.id_columns)] if config.id_columns else []
    if config.group_column:
        keys.append(("group", [config.group_column]))
    for label, cols in keys:
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                da, db = parts[a], parts[b]
                if not all(c in da.columns and c in db.columns for c in cols):
                    continue
                left = pd.MultiIndex.from_frame(da[cols]) if len(cols) > 1 else pd.Index(da[cols[0]])
                right = pd.MultiIndex.from_frame(db[cols]) if len(cols) > 1 else pd.Index(db[cols[0]])
                n = len(left.unique().intersection(right.unique()))
                if n:
                    results.append(
                        CheckResult(
                            check="split_overlap", level="error", message=f"{n} {label}s in both {a} and {b}", value=n
                        )
                    )
    t = config.time_column
    if time_ordered and t:
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                da, db = parts[a], parts[b]
                if len(da) == 0 or len(db) == 0:
                    continue
                if da[t].max() >= db[t].min():
                    results.append(
                        CheckResult(
                            check="split_time_order",
                            level="error",
                            message=f"{a} ends at {da[t].max()} but {b} starts at {db[t].min()}",
                        )
                    )
    return QualityReport(results=results)
