"""Compile a `FeaturePlan` to SQL.

The compiler turns the plan's aggregations into one query over a ``__main`` table
(row number, join keys and ``as_of`` of every main row) and the related tables. It is
dialect aware (``bigquery``, ``duckdb``) and safe by construction:

- identifiers are always quoted (and embedded quote characters escaped);
- every literal, including window lengths and constant ``as_of`` values, is a query
  parameter, never pasted into the SQL text, except in ``inline`` mode (SQL for dbt
  models, which take no parameters), where `sql_literal` renders it escaped and
  type-checked;
- semantics match the pandas engine: division by zero, ``log`` of non-positive values,
  ``least``/``greatest`` and ``clip`` with a missing argument all give NULL.

Datetime time columns are compared as epoch seconds, so windows such as ``"90d"`` work
the same on ``DATE``, ``DATETIME`` and ``TIMESTAMP`` columns.
"""

import math
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from caketool.core.errors import ConfigError

from .expr import Bin, BoolOp, Call, Cmp, Col, Cond, Expr, IsIn, Lit, Neg, Not
from .plan import AggStep, FeaturePlan

ROW = "__row"
AS_OF = "__as_of"
MAIN = "__main"


@dataclass
class Dialect:
    """SQL dialect details."""

    name: str
    quote: str
    float_type: str
    param_prefix: str

    def ident(self, name: str) -> str:
        """Quoted identifier; an embedded quote character is escaped."""
        text = str(name)
        if self.quote == '"':
            text = text.replace('"', '""')
        else:  # BigQuery backticks: backslash escapes
            text = text.replace("\\", "\\\\").replace("`", "\\`")
        return f"{self.quote}{text}{self.quote}"

    def epoch(self, sql: str) -> str:
        if self.name == "bigquery":
            return f"UNIX_SECONDS(TIMESTAMP({sql}))"
        return f"epoch(CAST({sql} AS TIMESTAMP))"

    def safe_div(self, left: str, right: str) -> str:
        if self.name == "bigquery":
            return f"SAFE_DIVIDE({left}, {right})"
        return f"(CASE WHEN {right} = 0 THEN NULL ELSE CAST({left} AS {self.float_type}) / {right} END)"


DIALECTS = {
    "bigquery": Dialect("bigquery", "`", "FLOAT64", "@"),
    "duckdb": Dialect("duckdb", '"', "DOUBLE", "$"),
}


def sql_literal(value: Any, d: Dialect) -> str:
    """A SQL literal for ``value``: None, bool, int, finite float, str or timestamp.

    Raises
    ------
    ConfigError
        For any other type, or a non-finite float.
    """
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ConfigError(f"Cannot write the non-finite number {value!r} as a SQL literal")
        return repr(value)
    if isinstance(value, pd.Timestamp):
        return f"TIMESTAMP {sql_literal(value.isoformat(), d)}"
    if isinstance(value, str):
        if d.name == "bigquery":
            escaped = (
                value.replace("\\", "\\\\")
                .replace("'", "\\'")
                .replace("\n", "\\n")
                .replace("\r", "\\r")
                .replace("\t", "\\t")
            )
        else:
            escaped = value.replace("'", "''")
        return f"'{escaped}'"
    raise ConfigError(f"Cannot write {type(value).__name__} {value!r} as a SQL literal")


@dataclass
class Params:
    """Collected query parameters, named ``p0``, ``p1``, ...; with ``inline``, literals."""

    dialect: Dialect
    values: dict[str, Any] = field(default_factory=dict)
    inline: bool = False

    def add(self, value: Any) -> str:
        if self.inline:
            return sql_literal(value, self.dialect)
        name = f"p{len(self.values)}"
        self.values[name] = value
        return f"{self.dialect.param_prefix}{name}"


_BOOL_FUNCS = {"isnull", "notnull"}


def is_boolean(e: Expr) -> bool:
    """Whether ``e`` evaluates to a boolean (needs a cast to be a numeric feature)."""
    if isinstance(e, (Cmp, BoolOp, IsIn, Not)):
        return True
    if isinstance(e, Call):
        return e.fn in _BOOL_FUNCS
    if isinstance(e, Lit):
        return isinstance(e.value, bool)
    if isinstance(e, Cond):
        return is_boolean(e.then) and is_boolean(e.other)
    return False


def compile_expr(e: Expr, d: Dialect, params: Params, alias: str | None = None) -> str:
    """SQL for expression ``e``; columns are qualified with ``alias`` when given."""

    def c(x: Expr) -> str:
        return compile_expr(x, d, params, alias)

    def num(x: Expr) -> str:
        sql = c(x)
        return f"CAST({sql} AS {d.float_type})" if is_boolean(x) else sql

    if isinstance(e, Col):
        return f"{alias}.{d.ident(e.name)}" if alias else d.ident(e.name)
    if isinstance(e, Lit):
        if e.value is None:
            return "NULL"
        return params.add(e.value)
    if isinstance(e, Neg):
        return f"(-{num(e.x)})"
    if isinstance(e, Not):
        return f"(NOT {c(e.x)})"
    if isinstance(e, Cmp):
        op = {"==": "=", "!=": "<>"}.get(e.op, e.op)
        return f"({c(e.left)} {op} {c(e.right)})"
    if isinstance(e, BoolOp):
        return "(" + f" {e.op.upper()} ".join(c(i) for i in e.items) + ")"
    if isinstance(e, IsIn):
        values = [v for v in e.values if v is not None]
        if not values:
            return f"(CASE WHEN {c(e.x)} IS NULL THEN NULL ELSE {'TRUE' if e.negate else 'FALSE'} END)"
        inside = f"({c(e.x)} IN ({', '.join(params.add(v) for v in values)}))"
        return f"(NOT {inside})" if e.negate else inside
    if isinstance(e, Cond):
        then, other = (
            (num(e.then), num(e.other)) if is_boolean(e.then) != is_boolean(e.other) else (c(e.then), c(e.other))
        )
        return f"(CASE WHEN {c(e.cond)} THEN {then} ELSE {other} END)"
    if isinstance(e, Call):
        fn = e.fn
        if fn == "isnull":
            return f"({c(e.args[0])} IS NULL)"
        if fn == "notnull":
            return f"({c(e.args[0])} IS NOT NULL)"
        if fn == "coalesce":
            return f"COALESCE({', '.join(c(a) for a in e.args)})"
        args = [num(a) for a in e.args]
        if fn in ("least", "greatest"):
            any_null = " OR ".join(f"{a} IS NULL" for a in args)
            return f"(CASE WHEN {any_null} THEN NULL ELSE {fn.upper()}({', '.join(args)}) END)"
        x = args[0]
        if fn == "abs":
            return f"ABS({x})"
        if fn == "log":
            return f"(CASE WHEN {x} > 0 THEN LN({x}) END)"
        if fn == "log1p":
            return f"(CASE WHEN {x} > -1 THEN LN(1 + {x}) END)"
        if fn == "exp":
            return f"EXP({x})"
        if fn == "sqrt":
            return f"(CASE WHEN {x} >= 0 THEN SQRT({x}) END)"
        if fn == "floor":
            return f"FLOOR({x})"
        if fn == "ceil":
            return f"CEIL({x})"
        if fn == "clip":
            lo, hi = args[1], args[2]
            return f"(CASE WHEN {x} IS NULL OR {lo} IS NULL OR {hi} IS NULL THEN NULL ELSE LEAST(GREATEST({x}, {lo}), {hi}) END)"
        raise ConfigError(f"Function {fn!r} has no SQL translation")
    if isinstance(e, Bin):
        left, right = num(e.left), num(e.right)
        if e.op == "/":
            return d.safe_div(left, right)
        return f"({left} {e.op} {right})"
    raise ConfigError(f"Expression node {type(e).__name__} has no SQL translation")


def feature_sql(e: Expr, d: Dialect, params: Params, alias: str | None = None) -> str:
    """SQL for a derived feature: booleans become 0/1 floats."""
    sql = compile_expr(e, d, params, alias)
    return f"CAST({sql} AS {d.float_type})" if is_boolean(e) else sql


@dataclass
class TimeSpec:
    """How time columns and ``as_of`` compare."""

    datetime: bool
    as_of_value: Any = None  # constant as_of (epoch seconds when datetime)


def _window_seconds(window: Any, datetime: bool) -> float:
    if datetime:
        if not isinstance(window, str):
            raise ConfigError(f"Window {window!r} on a datetime column must be a duration such as '90d'")
        try:
            return pd.Timedelta(window).total_seconds()
        except ValueError as e:
            raise ConfigError(f"Window {window!r} is not a duration such as '90d'") from e
    if isinstance(window, str):
        raise ConfigError(f"Window {window!r} is a duration but as_of is not a datetime")
    return window


_AGG = {"mean": "AVG", "sum": "SUM", "min": "MIN", "max": "MAX", "std": "STDDEV_SAMP"}


def _agg_sql(step: AggStep, d: Dialect, r: str) -> list[str]:
    cols = []
    for out in step.outputs:
        name = d.ident(out.name)
        if out.column is None:
            cols.append(f"CAST(COUNT(*) AS {d.float_type}) AS {name}")
            continue
        col = f"{r}.{d.ident(out.column)}"
        if out.func == "count":
            cols.append(f"CAST(COUNT({col}) AS {d.float_type}) AS {name}")
        elif out.func == "nunique":
            cols.append(f"CAST(COUNT(DISTINCT {col}) AS {d.float_type}) AS {name}")
        elif d.name == "bigquery" and out.func in ("sum", "mean", "std"):
            # BigQuery adds FLOAT64 in a different order every run (results differ by ~1e-14,
            # enough to change a model): sum in BIGNUMERIC, exact and the same every run.
            # NaN and infinities count as missing.
            f = f"CAST({col} AS FLOAT64)"
            exact = f"CAST(IF(IS_NAN({f}) OR IS_INF({f}), NULL, {f}) AS BIGNUMERIC)"
            cols.append(f"CAST({_AGG[out.func]}({exact}) AS {d.float_type}) AS {name}")
        else:
            cols.append(f"CAST({_AGG[out.func]}(CAST({col} AS {d.float_type})) AS {d.float_type}) AS {name}")
    return cols


@dataclass
class CompiledPlan:
    """The query and its parameters; ``main_columns`` lists what ``__main`` must hold."""

    sql: str
    params: dict[str, Any]
    main_columns: list[str]
    outputs: list[str]


def compile_plan(
    plan: FeaturePlan, dialect: str, tables: dict[str, str], time: TimeSpec, inline: bool = False
) -> CompiledPlan:
    """Compile ``plan`` to one query returning ``__row`` and every aggregate column.

    Parameters
    ----------
    plan : FeaturePlan
    dialect : {"bigquery", "duckdb"}
    tables : dict
        SQL ``FROM`` item per table name (an already quoted table reference or a
        parenthesised subquery), plus ``__main``.
    time : TimeSpec
        Whether time columns are datetimes, and the constant ``as_of`` if there is one.
    inline : bool
        Write literals into the SQL (escaped) instead of query parameters.
    """
    if dialect not in DIALECTS:
        raise ConfigError(f"Unknown SQL dialect {dialect!r}")
    d = DIALECTS[dialect]
    params = Params(d, inline=inline)
    ctes: list[str] = []
    current: dict[str, str] = {}

    for name, derived in plan.table_derived.items():
        if name not in tables:
            continue
        base = tables[name]
        if derived:
            extra = ", ".join(f"{feature_sql(e, d, params, 't')} AS {d.ident(col)}" for col, e in derived)
            cte = f"tbl_{len(ctes)}"
            ctes.append(f"{cte} AS (SELECT t.*, {extra} FROM {base} AS t)")
            current[name] = cte
        else:
            current[name] = base

    main_ref = tables.get(MAIN, d.ident(MAIN))
    as_of = plan.as_of
    main_columns = [ROW]
    if as_of is not None and as_of.column is not None:
        main_columns.append(AS_OF)
    step_ctes: list[tuple[str, AggStep]] = []
    for i, step in enumerate(plan.steps):
        src = current[step.table]
        conds = []
        if step.where is not None:
            conds.append(compile_expr(step.where, d, params, "r"))
        has_time = as_of is not None and step.time_column is not None
        if step.into is None:
            if step.on not in main_columns:
                main_columns.append(step.on)
            if has_time:
                assert as_of is not None and step.time_column is not None
                t = f"r.{d.ident(step.time_column)}"
                t = d.epoch(t) if time.datetime else t
                ref = f"m.{d.ident(AS_OF)}" if as_of.column is not None else params.add(time.as_of_value)
                conds.append(f"{t} {'<=' if as_of.inclusive else '<'} {ref}")
                if step.window is not None:
                    conds.append(f"{t} >= {ref} - {params.add(_window_seconds(step.window, time.datetime))}")
            where = f" WHERE {' AND '.join(conds)}" if conds else ""
            cte = f"agg_{i}"
            ctes.append(
                f"{cte} AS (SELECT m.{d.ident(ROW)} AS {d.ident(ROW)}, {', '.join(_agg_sql(step, d, 'r'))} "
                f"FROM {main_ref} AS m JOIN {src} AS r ON r.{d.ident(step.key)} = m.{d.ident(step.on)}"
                f"{where} GROUP BY m.{d.ident(ROW)})"
            )
            step_ctes.append((cte, step))
        else:
            if has_time:
                assert as_of is not None and step.time_column is not None
                if as_of.column is not None:
                    raise ConfigError("Nested aggregation with a time column needs a constant features.as_of.value")
                t = f"r.{d.ident(step.time_column)}"
                t = d.epoch(t) if time.datetime else t
                ref = params.add(time.as_of_value)
                conds.append(f"{t} {'<=' if as_of.inclusive else '<'} {ref}")
                if step.window is not None:
                    conds.append(f"{t} >= {ref} - {params.add(_window_seconds(step.window, time.datetime))}")
            where = f" WHERE {' AND '.join(conds)}" if conds else ""
            grouped = f"nest_{i}"
            ctes.append(
                f"{grouped} AS (SELECT r.{d.ident(step.key)} AS {d.ident('__key')}, {', '.join(_agg_sql(step, d, 'r'))} "
                f"FROM {src} AS r{where} GROUP BY r.{d.ident(step.key)})"
            )
            counts = {o.name for o in step.outputs if o.func == "count"}
            picked = ", ".join(
                f"COALESCE(n.{d.ident(o.name)}, 0) AS {d.ident(o.name)}"
                if o.name in counts
                else f"n.{d.ident(o.name)} AS {d.ident(o.name)}"
                for o in step.outputs
            )
            extended = f"ext_{i}"
            ctes.append(
                f"{extended} AS (SELECT p.*, {picked} FROM {current[step.into]} AS p "
                f"LEFT JOIN {grouped} AS n ON n.{d.ident('__key')} = p.{d.ident(step.on)})"
            )
            current[step.into] = extended

    outputs = plan.aggregate_names
    select = [f"m.{d.ident(ROW)} AS {d.ident(ROW)}"]
    joins = []
    for cte, step in step_ctes:
        for o in step.outputs:
            ref = f"{cte}.{d.ident(o.name)}"
            select.append(
                f"COALESCE({ref}, 0) AS {d.ident(o.name)}" if o.func == "count" else f"{ref} AS {d.ident(o.name)}"
            )
        joins.append(f"LEFT JOIN {cte} ON {cte}.{d.ident(ROW)} = m.{d.ident(ROW)}")
    with_clause = f"WITH {', '.join(ctes)} " if ctes else ""
    sql = f"{with_clause}SELECT {', '.join(select)} FROM {main_ref} AS m {' '.join(joins)} ORDER BY m.{d.ident(ROW)}"
    return CompiledPlan(sql=sql, params=params.values, main_columns=main_columns, outputs=outputs)
