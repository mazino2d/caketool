"""Data schema: inferred from training data, stored with the model, enforced at serving.

The schema records, for each feature, its kind, whether it had missing values, its range
(numeric) and its categories (low-cardinality categorical). Validation separates hard
errors (missing column, incompatible type) from warnings (unseen category, value out of
the training range, missing values where training had none), because a model can often
still score the latter but they deserve attention.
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
    """Expected properties of one column."""

    model_config = ConfigDict(extra="forbid")

    name: str
    kind: ColumnKind
    dtype: str
    nullable: bool
    min: float | None = None
    max: float | None = None
    categories: list[Any] | None = None


class SchemaIssue(BaseModel):
    """One validation finding."""

    level: Literal["error", "warn"]
    column: str | None
    message: str
    kind: str | None = None  # missing_column, type, nulls, range, infinite, unseen


class SchemaReport(BaseModel):
    """Result of `DataSchema.check`."""

    issues: list[SchemaIssue] = Field(default_factory=list)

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

    def summary(self, max_per_kind: int = 5) -> str:
        """Warnings grouped by kind, at most ``max_per_kind`` columns listed per kind."""
        groups: dict[str, list[SchemaIssue]] = {}
        for issue in self.warnings:
            groups.setdefault(issue.kind or "other", []).append(issue)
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
            }
            if kind in ("integer", "numeric"):
                finite = s[np.isfinite(s.to_numpy(dtype=float, na_value=np.nan))]
                if len(finite):
                    spec["min"] = float(finite.min())
                    spec["max"] = float(finite.max())
            elif kind == "categorical":
                values = s.dropna().unique()
                spec["categories"] = sorted((_to_builtin(v) for v in values), key=lambda v: (type(v).__name__, str(v)))
            cols.append(ColumnSchema(**spec))
        return cls(columns=cols)

    def check(self, df: pd.DataFrame, *, check_values: bool = True) -> SchemaReport:
        """Check ``df`` against the schema. Extra columns are ignored.

        Parameters
        ----------
        df : pandas.DataFrame
        check_values : bool
            Also check nulls, ranges and categories (warnings). Turn off for a fast
            structural check.
        """
        issues: list[SchemaIssue] = []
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
                issues.extend(_value_issues(col, s))
        return SchemaReport(issues=issues)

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


def _value_issues(col: ColumnSchema, s: pd.Series) -> list[SchemaIssue]:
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
    if col.kind in ("integer", "numeric") and col.min is not None and col.max is not None:
        values = s.to_numpy(dtype=float, na_value=np.nan)
        finite = values[np.isfinite(values)]
        n_out = int(((finite < col.min) | (finite > col.max)).sum())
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
        seen = {_to_builtin(v) for v in s.dropna().unique()}
        unseen = sorted(str(v) for v in seen - known)
        if unseen:
            shown = ", ".join(unseen[:5]) + (", …" if len(unseen) > 5 else "")
            issues.append(
                SchemaIssue(
                    level="warn", column=col.name, message=f"{len(unseen)} unseen categories: {shown}", kind="unseen"
                )
            )
    return issues
