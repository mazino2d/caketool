"""Data schema: inferred from training data, stored with the model, enforced at serving.

The schema records, for each feature, its kind, whether it had missing values, its range
(numeric) and its categories (low-cardinality categorical). Validation separates hard
errors (missing column, incompatible type) from warnings (unseen category, value out of
the training range, missing values where training had none, and shifts in missingness
or numeric tails), because a model can often still score the latter but they
deserve attention.
"""

from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from caketool.core.errors import SchemaError

ColumnKind = Literal["bool", "integer", "numeric", "datetime", "categorical", "string"]

DEFAULT_MAX_CATEGORIES = 50


def column_kind(series: pd.Series, max_categories: int = DEFAULT_MAX_CATEGORIES) -> ColumnKind:
    """Classify a column. Object/string columns with at most ``max_categories`` distinct
    values are ``categorical``, others ``string``."""
    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype):
        return "bool"
    if isinstance(dtype, pd.CategoricalDtype):
        return "categorical"
    if pd.api.types.is_integer_dtype(dtype):
        return "integer"
    if pd.api.types.is_numeric_dtype(dtype):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return "datetime"
    return "categorical" if series.nunique(dropna=True) <= max_categories else "string"


def _to_builtin(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


class ColumnSchema(BaseModel):
    """Expected properties of one column.

    Optional training null rate (fraction of rows) and finite numeric p01/p99
    bounds are absent in schemas saved before these statistics were introduced.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    kind: ColumnKind
    dtype: str
    nullable: bool
    min: float | None = None
    max: float | None = None
    categories: list[Any] | None = None
    null_rate: float | None = None
    p01: float | None = None
    p99: float | None = None


class SchemaIssue(BaseModel):
    """One validation finding."""

    level: Literal["error", "warn"]
    column: str | None
    message: str
    kind: str | None = None  # missing_column, type, nulls, null_rate, range, tails, infinite, unseen


class ColumnStats(BaseModel):
    """Observed rates for one checked column; rates are fractions of all input rows.

    A rate is undefined (None) for an empty input or an unavailable category baseline.
    Unseen count is the number of distinct unseen values, not the number of rows.
    """

    null_rate: float | None = None
    unseen_count: int | None = None
    unseen_rate: float | None = None


class SchemaReport(BaseModel):
    """Result of `DataSchema.check`."""

    issues: list[SchemaIssue] = Field(default_factory=list)
    column_stats: dict[str, ColumnStats] = Field(default_factory=dict)

    @property
    def errors(self) -> list[SchemaIssue]:
        return [i for i in self.issues if i.level == "error"]

    @property
    def warnings(self) -> list[SchemaIssue]:
        return [i for i in self.issues if i.level == "warn"]

    @property
    def ok(self) -> bool:
        """``True`` when there is no error (warnings allowed)."""
        return not self.errors

    def failed(self, fail_on: Literal["error", "warn", "never"] = "error") -> bool:
        """Whether findings reach the given severity."""
        return fail_on != "never" and bool(self.errors or (fail_on == "warn" and self.warnings))

    def summary(self, max_per_kind: int = 5, *, include_errors: bool = False) -> str:
        """Findings grouped by kind, with at most ``max_per_kind`` columns per group.

        By default only warnings are included, preserving the serving log format.
        """
        groups: dict[str, list[SchemaIssue]] = {}
        for issue in self.issues if include_errors else self.warnings:
            kind = issue.kind or "other"
            key = f"{issue.level.upper()} {kind}" if include_errors else kind
            groups.setdefault(key, []).append(issue)
        lines = []
        for kind, issues in groups.items():
            head = f"  {kind}: {len(issues)} column(s)"
            shown = "; ".join(f"{i.column}: {i.message}" for i in issues[:max_per_kind])
            more = f"; … {len(issues) - max_per_kind} more" if len(issues) > max_per_kind else ""
            lines.append(f"{head}: {shown}{more}")
        return "\n".join(lines)

    def raise_for_errors(self) -> None:
        """Raise `SchemaError` listing every error, if any."""
        if self.errors:
            lines = "\n".join(f"  {i.column or '<frame>'}: {i.message}" for i in self.errors)
            raise SchemaError(f"Input does not match the schema:\n{lines}")


class DataSchema(BaseModel):
    """Expected feature columns of a model's input.

    Examples
    --------
    >>> schema = DataSchema.infer(train_df[features])  # doctest: +SKIP
    >>> schema.check(request_df).raise_for_errors()  # doctest: +SKIP
    """

    model_config = ConfigDict(extra="forbid")

    columns: list[ColumnSchema]

    @property
    def names(self) -> list[str]:
        return [c.name for c in self.columns]

    def column(self, name: str) -> ColumnSchema:
        for c in self.columns:
            if c.name == name:
                return c
        raise KeyError(name)

    @classmethod
    def infer(cls, df: pd.DataFrame, max_categories: int = DEFAULT_MAX_CATEGORIES) -> "DataSchema":
        """Infer the schema of ``df`` (pass the feature columns only)."""
        cols = []
        for name in df.columns:
            s = df[name]
            kind = column_kind(s, max_categories)
            spec: dict[str, Any] = {
                "name": str(name),
                "kind": kind,
                "dtype": str(s.dtype),
                "nullable": bool(s.isna().any()),
                "null_rate": float(s.isna().mean()) if len(s) else None,
            }
            if kind in ("integer", "numeric"):
                values = s.to_numpy(dtype=float, na_value=np.nan)
                finite = values[np.isfinite(values)]
                if len(finite):
                    spec["min"] = float(finite.min())
                    spec["max"] = float(finite.max())
                    # Empirical quantiles keep bounds on observed values, including for
                    # discrete features and small training sets.
                    p01, p99 = np.quantile(finite, [0.01, 0.99], method="inverted_cdf")
                    spec["p01"], spec["p99"] = float(p01), float(p99)
            elif kind == "categorical":
                values = s.dropna().unique()
                spec["categories"] = sorted((_to_builtin(v) for v in values), key=lambda v: (type(v).__name__, str(v)))
            cols.append(ColumnSchema(**spec))
        return cls(columns=cols)

    def check(
        self,
        df: pd.DataFrame,
        *,
        check_values: bool = True,
        null_rate_increase: float = 0.10,
        null_rate_ratio: float = 2.0,
        tail_rate: float = 0.10,
        tail_min_count: int = 2,
    ) -> SchemaReport:
        """Check ``df`` against the schema. Extra columns are ignored.

        Parameters
        ----------
        df : pandas.DataFrame
        check_values : bool
            Also check nulls, ranges and categories (warnings). Turn off for a fast
            structural check.
        null_rate_increase : float
            Minimum absolute increase in missing fraction to warn (default 10 percentage points).
        null_rate_ratio : float
            Minimum serving/training missing-rate ratio (default 2). Both criteria must
            hold for nullable columns; new missing values in non-nullable columns always warn.
        tail_rate : float
            Warn when more than this fraction of finite serving values lies outside
            the empirical training p01/p99 bounds. Full-range warnings are unchanged.
        tail_min_count : int
            Minimum number of values outside p01/p99 (default 2), avoiding a tail
            warning on one extreme observation in a small request.
            Old schemas without the new baselines skip the corresponding drift checks.
        """
        if not 0 <= null_rate_increase <= 1 or not 0 <= tail_rate <= 1:
            raise ValueError("null_rate_increase and tail_rate must be between 0 and 1")
        if not np.isfinite(null_rate_ratio) or null_rate_ratio < 1:
            raise ValueError("null_rate_ratio must be finite and at least 1")
        if tail_min_count < 1:
            raise ValueError("tail_min_count must be at least 1")
        issues: list[SchemaIssue] = []
        column_stats: dict[str, ColumnStats] = {}
        for col in self.columns:
            if col.name not in df.columns:
                issues.append(
                    SchemaIssue(level="error", column=col.name, message="missing column", kind="missing_column")
                )
                continue
            s = df[col.name]
            problem = _type_problem(col, s)
            if problem:
                issues.append(SchemaIssue(level="error", column=col.name, message=problem, kind="type"))
                continue
            if check_values:
                stats = ColumnStats(null_rate=float(s.isna().mean()) if len(s) else None)
                column_stats[col.name] = stats
                issues.extend(
                    _value_issues(col, s, stats, null_rate_increase, null_rate_ratio, tail_rate, tail_min_count)
                )
        return SchemaReport(issues=issues, column_stats=column_stats)

    def enforce(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate, raise on errors, and return the schema columns in schema order."""
        self.check(df, check_values=False).raise_for_errors()
        return df[self.names]


def _type_problem(col: ColumnSchema, s: pd.Series) -> str | None:
    dtype = s.dtype
    if col.kind in ("integer", "numeric", "bool"):
        if pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype):
            return None
        if s.isna().all():
            return None
        return f"expected {col.kind}, got dtype {dtype}"
    if col.kind == "datetime":
        if pd.api.types.is_datetime64_any_dtype(dtype) or s.isna().all():
            return None
        return f"expected datetime, got dtype {dtype}"
    return None  # categorical/string accept any dtype; values are compared below


def _value_issues(
    col: ColumnSchema,
    s: pd.Series,
    stats: ColumnStats,
    null_rate_increase: float,
    null_rate_ratio: float,
    tail_rate: float,
    tail_min_count: int,
) -> list[SchemaIssue]:
    issues = []
    n_missing = int(s.isna().sum())
    if n_missing and not col.nullable:
        issues.append(
            SchemaIssue(
                level="warn",
                column=col.name,
                message=f"{n_missing} missing values; training data had none",
                kind="nulls",
            )
        )
    elif (
        col.null_rate is not None
        and stats.null_rate is not None
        and stats.null_rate > col.null_rate
        and stats.null_rate - col.null_rate + 1e-12 >= null_rate_increase
        and stats.null_rate + 1e-12 >= col.null_rate * null_rate_ratio
    ):
        issues.append(
            SchemaIssue(
                level="warn",
                column=col.name,
                message=f"missing rate increased from {col.null_rate:.1%} to {stats.null_rate:.1%}",
                kind="null_rate",
            )
        )
    if col.kind in ("integer", "numeric"):
        values = s.dropna().to_numpy(dtype=float, na_value=np.nan)
        finite = values[np.isfinite(values)]
        if len(finite) and col.p01 is not None and col.p99 is not None:
            outside = (finite < col.p01) | (finite > col.p99)
            rate = float(outside.mean())
            if rate > tail_rate and int(outside.sum()) >= tail_min_count:
                issues.append(
                    SchemaIssue(
                        level="warn",
                        column=col.name,
                        message=f"{rate:.1%} of finite values outside training p01/p99 [{col.p01:g}, {col.p99:g}]",
                        kind="tails",
                    )
                )
        n_out = (
            int(((finite < col.min) | (finite > col.max)).sum()) if col.min is not None and col.max is not None else 0
        )
        if n_out:
            issues.append(
                SchemaIssue(
                    level="warn",
                    column=col.name,
                    message=f"{n_out} values outside the training range [{col.min:g}, {col.max:g}]",
                    kind="range",
                )
            )
        n_inf = int(np.isinf(values).sum())
        if n_inf:
            issues.append(
                SchemaIssue(level="warn", column=col.name, message=f"{n_inf} infinite values", kind="infinite")
            )
    if col.kind == "categorical" and col.categories is not None:
        known = set(col.categories)
        unseen_values = [v for v in s.dropna().unique() if _to_builtin(v) not in known]
        unseen = sorted(str(v) for v in {_to_builtin(v) for v in unseen_values})
        stats.unseen_count = len(unseen)
        stats.unseen_rate = float(s.isin(unseen_values).mean()) if len(s) else None
        if unseen:
            shown = ", ".join(unseen[:5]) + (", …" if len(unseen) > 5 else "")
            issues.append(
                SchemaIssue(
                    level="warn",
                    column=col.name,
                    message=f"{len(unseen)} unseen categories: {shown} ({stats.unseen_rate:.1%} of rows)",
                    kind="unseen",
                )
            )
    return issues
