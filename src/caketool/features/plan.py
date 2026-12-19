"""Feature plan: a `FeaturesConfig` resolved into concrete, named steps.

The plan is what engines execute. It is engine independent: expressions are parsed
once (`caketool.features.expr`), every aggregation is expanded per window, and every
output column gets its final name, so the pandas and SQL engines produce the same
columns.
"""

import re
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from caketool.core.config import AsOfConfig, FeaturesConfig, TableConfig
from caketool.core.errors import ConfigError

from .expr import Expr, parse_expr

_NAME = re.compile(r"[^0-9A-Za-z_]+")


def clean_name(text: str) -> str:
    """Column-name-safe version of ``text`` (letters, digits and ``_``)."""
    return _NAME.sub("_", str(text)).strip("_") or "x"


def window_label(window: Any) -> str:
    if isinstance(window, float) and window.is_integer():
        window = int(window)
    return "w" + clean_name(str(window))


@dataclass(frozen=True)
class AggOutput:
    """One output column of an aggregation."""

    name: str
    column: str | None  # None: row count
    func: str


@dataclass(frozen=True)
class AggStep:
    """An aggregation for one window."""

    table: str
    into: str | None  # None: the main table
    key: str
    on: str
    time_column: str | None
    columns: tuple[str, ...]
    where: Expr | None
    where_text: str | None
    window: Any
    outputs: tuple[AggOutput, ...]


@dataclass
class FeaturePlan:
    """Engine-independent description of the features to build."""

    as_of: AsOfConfig | None
    tables: dict[str, TableConfig]
    table_derived: dict[str, list[tuple[str, Expr]]]
    steps: list[AggStep]
    derived: list[tuple[str, Expr]]
    derived_text: dict[str, str] = field(default_factory=dict)

    @property
    def aggregate_names(self) -> list[str]:
        """Aggregate columns added to the main table, in plan order."""
        return [o.name for s in self.steps if s.into is None for o in s.outputs]

    @property
    def output_names(self) -> list[str]:
        """Every column the plan adds to the main table."""
        return self.aggregate_names + [name for name, _ in self.derived]

    def tables_used(self) -> list[str]:
        return list(dict.fromkeys(s.table for s in self.steps))

    def describe(self) -> list[dict[str, Any]]:
        """One record per output feature: name, kind, table, column, func, window."""
        rows: list[dict[str, Any]] = []
        for s in self.steps:
            if s.into is not None:
                continue
            for o in s.outputs:
                rows.append(
                    {
                        "name": o.name,
                        "kind": "aggregation",
                        "table": s.table,
                        "column": o.column,
                        "func": o.func,
                        "window": s.window,
                        "where": s.where_text,
                    }
                )
        rows += [{"name": n, "kind": "derived", "expr": self.derived_text.get(n)} for n, _ in self.derived]
        return rows


def as_of_value(as_of: AsOfConfig) -> Any:
    """The constant ``as_of`` value; strings are parsed as timestamps."""
    if isinstance(as_of.value, str):
        try:
            return pd.Timestamp(as_of.value)
        except ValueError as e:
            raise ConfigError(f"features.as_of.value {as_of.value!r} is not a number or a timestamp") from e
    return as_of.value


def build_plan(config: FeaturesConfig) -> FeaturePlan:
    """Resolve ``config`` into a `FeaturePlan`.

    Raises
    ------
    ConfigError
        On invalid expressions, duplicate output names, or an aggregation that needs a
        time column it does not have.
    """
    table_derived = {
        name: [(d.name, parse_expr(d.expr)) for d in table.derived] for name, table in config.tables.items()
    }
    steps: list[AggStep] = []
    seen: set[tuple[str, str]] = set()
    for i, agg in enumerate(config.aggregations):
        table = config.tables[agg.table]
        key = agg.key or table.key
        on = agg.on or (table.on if agg.key is None else None) or key
        windows = list(agg.windows)
        if any(w is not None for w in windows) and table.time_column is None:
            raise ConfigError(f"aggregations[{i}] on {agg.table!r} uses windows but the table has no time_column")
        if agg.into is not None and config.as_of is not None and config.as_of.column and table.time_column:
            raise ConfigError(
                f"aggregations[{i}]: nested aggregation of {agg.table!r} with a time column needs "
                "features.as_of.value (a constant), not a per-row as_of column"
            )
        where = parse_expr(agg.where) if agg.where else None
        prefix = clean_name(agg.prefix or agg.table)
        for window in windows:
            outputs = []
            for func in agg.funcs:
                # count with columns counts non-missing values per column; without, rows.
                targets: list[str | None] = list(agg.columns) if agg.columns else [None]
                for column in targets:
                    parts = [prefix] + ([clean_name(column)] if column else []) + [func]
                    if window is not None:
                        parts.append(window_label(window))
                    name = "_".join(parts)
                    scope = (agg.into or "", name)
                    if scope in seen:
                        raise ConfigError(
                            f"aggregations[{i}]: output column {name!r} is produced twice; set a distinct prefix"
                        )
                    seen.add(scope)
                    outputs.append(AggOutput(name=name, column=column, func=func))
            steps.append(
                AggStep(
                    table=agg.table,
                    into=agg.into,
                    key=key,
                    on=on,
                    time_column=table.time_column,
                    columns=tuple(agg.columns),
                    where=where,
                    where_text=agg.where,
                    window=window,
                    outputs=tuple(outputs),
                )
            )
    derived = [(d.name, parse_expr(d.expr)) for d in config.derived]
    names = [o.name for s in steps if s.into is None for o in s.outputs] + [n for n, _ in derived]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise ConfigError(f"Feature names produced twice: {dupes}")
    return FeaturePlan(
        as_of=config.as_of,
        tables=dict(config.tables),
        table_derived=table_derived,
        steps=steps,
        derived=derived,
        derived_text={d.name: d.expr for d in config.derived},
    )
