"""Feature engines: run a `FeaturePlan`'s aggregations.

An engine is a plugin of kind ``engine``. It gets the main table (in memory), the plan
and one entry per related table (a `Source` or a DataFrame), and returns the aggregate
columns aligned with the main table's rows. Main-table derived features are computed
afterwards in pandas by `build_features`, whatever the engine.

``pandas`` (built in) is the reference engine: other engines must give the same values.
"""

from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd

from caketool.core.errors import ConfigError
from caketool.core.registry import plugins
from caketool.data.sources import Source

from .expr import evaluate, to_feature, to_mask
from .plan import AggStep, FeaturePlan, as_of_value

TableInput = Source | pd.DataFrame

_NUMERIC_FUNCS = {"mean", "sum", "min", "max", "std"}


@runtime_checkable
class FeatureEngine(Protocol):
    """Computes the aggregations of a plan."""

    name: str

    def aggregate(self, main: pd.DataFrame, plan: FeaturePlan, tables: Mapping[str, TableInput]) -> pd.DataFrame:
        """Aggregate columns (``plan.aggregate_names``), one row per row of ``main``."""
        ...


def window_delta(window: Any, time_values: pd.Series) -> Any:
    """``window`` in the unit of ``time_values``: a number, or a Timedelta for datetimes."""
    if pd.api.types.is_datetime64_any_dtype(time_values):
        if isinstance(window, str):
            try:
                return pd.Timedelta(window)
            except ValueError as e:
                raise ConfigError(f"Window {window!r} is not a duration such as '90d'") from e
        raise ConfigError(f"Window {window!r} on a datetime column must be a duration such as '90d'")
    if isinstance(window, str):
        raise ConfigError(f"Window {window!r} is a duration but the time column is not a datetime")
    return window


def _is_time(value: Any) -> bool:
    return isinstance(value, pd.Timestamp) or pd.api.types.is_datetime64_any_dtype(getattr(value, "dtype", None))


def _to_time(values: Any) -> Any:
    """Datetimes without a zone; zoned times are converted to UTC first."""
    if isinstance(values, pd.Series):
        times = values if pd.api.types.is_datetime64_any_dtype(values) else pd.to_datetime(values.astype(object))
        if getattr(times.dt, "tz", None) is not None:
            times = times.dt.tz_convert("UTC").dt.tz_localize(None)
        return times
    stamp = pd.Timestamp(values)
    return stamp.tz_convert("UTC").tz_localize(None) if stamp.tzinfo is not None else stamp


def align_times(times: Any, as_of: Any) -> tuple[Any, Any]:
    """Make event times and ``as_of`` comparable: both datetimes if either one is."""
    if _is_time(times) or _is_time(as_of):
        return _to_time(times), _to_time(as_of)
    return times, as_of


def time_mask(times: pd.Series, as_of: Any, window: Any, inclusive: bool) -> np.ndarray:
    """Rows strictly before ``as_of`` (or at it, if ``inclusive``) and within ``window``."""
    times, as_of = align_times(times, as_of)
    keep = (times <= as_of) if inclusive else (times < as_of)
    if window is not None:
        keep = keep & (times >= as_of - window_delta(window, times))
    return np.asarray(pd.Series(keep).fillna(False), dtype=bool)


def _aggregate(grouped: Any, step: AggStep, rows_index: pd.Index | None) -> pd.DataFrame:
    """Aggregate a groupby into the step's output columns."""
    cols: dict[str, pd.Series] = {}
    for out in step.outputs:
        if out.column is None:
            series = grouped.size()
        else:
            g = grouped[out.column]
            if out.func == "count":
                series = g.count()
            elif out.func == "nunique":
                series = g.nunique()
            elif out.func == "sum":
                series = g.sum(min_count=1)
            elif out.func == "std":
                series = g.std(ddof=1)
            else:
                series = getattr(g, out.func)()
        cols[out.name] = series.astype(float)
    frame = pd.DataFrame(cols)
    if rows_index is not None:
        frame = frame.reindex(rows_index)
    return frame


def _fill_counts(frame: pd.DataFrame, step: AggStep) -> pd.DataFrame:
    counts = [o.name for o in step.outputs if o.func == "count"]
    if counts:
        frame[counts] = frame[counts].fillna(0.0)
    return frame


def _prepare_columns(rel: pd.DataFrame, step: AggStep) -> pd.DataFrame:
    for out in step.outputs:
        if out.column is None:
            continue
        if out.column not in rel.columns:
            raise ConfigError(f"Table {step.table!r} has no column {out.column!r}")
        s = rel[out.column]
        if out.func in _NUMERIC_FUNCS:
            if s.notna().sum() == 0:  # empty or all missing (e.g. a header-only CSV reads as text)
                rel[out.column] = pd.Series(np.nan, index=s.index, dtype=float)
            elif pd.api.types.is_bool_dtype(s) or str(s.dtype) == "boolean":
                rel[out.column] = s.astype("Float64").astype(float)
            elif not pd.api.types.is_numeric_dtype(s):
                raise ConfigError(
                    f"{out.func} of {step.table}.{out.column} needs a numeric column (it is {s.dtype}); "
                    "derive a numeric column first, e.g. CREDIT_ACTIVE == 'Active'"
                )
    return rel


@plugins.register("engine", "pandas")
class PandasEngine:
    """Reference engine: reads every related table into pandas and aggregates there."""

    name = "pandas"

    def __init__(self, **_: Any) -> None:
        pass

    def aggregate(self, main: pd.DataFrame, plan: FeaturePlan, tables: Mapping[str, TableInput]) -> pd.DataFrame:
        frames = {name: self._load(name, tables, plan) for name in self._needed(plan)}
        out: dict[str, pd.Series] = {}
        for step in plan.steps:
            rel = frames[step.table]
            mask = np.ones(len(rel), dtype=bool)
            if step.where is not None:
                mask &= to_mask(evaluate(step.where, rel))
            target = main if step.into is None else frames[step.into]
            if step.on not in target.columns:
                where = "main table" if step.into is None else f"table {step.into!r}"
                raise ConfigError(f"Join column {step.on!r} is not in the {where}")
            if step.key not in rel.columns:
                raise ConfigError(f"Table {step.table!r} has no key column {step.key!r}")
            as_of = plan.as_of if step.time_column is not None else None
            if as_of is not None and step.time_column not in rel.columns:
                raise ConfigError(f"Table {step.table!r} has no time column {step.time_column!r}")
            if as_of is not None and as_of.column is not None and step.into is None:
                result = self._per_row(main, rel[mask], step, as_of.column, as_of.inclusive)
            else:
                sub = rel[mask]
                if as_of is not None:
                    sub = sub[time_mask(sub[step.time_column], as_of_value(as_of), step.window, as_of.inclusive)]
                sub = _prepare_columns(sub.copy(), step)
                agg = _aggregate(sub.groupby(step.key, sort=False), step, None)
                result = agg.reindex(target[step.on].to_numpy())
                result.index = target.index
            result = _fill_counts(result, step)
            if step.into is None:
                for name in result.columns:
                    out[name] = result[name].to_numpy()
            else:
                clash = sorted(set(result.columns) & set(target.columns))
                if clash:
                    raise ConfigError(f"Columns {clash} already exist in table {step.into!r}")
                frames[step.into] = pd.concat([target, result], axis=1)
        return pd.DataFrame(out, index=main.index, columns=plan.aggregate_names, dtype=float)

    @staticmethod
    def _needed(plan: FeaturePlan) -> list[str]:
        names = list(plan.tables_used())
        names += [s.into for s in plan.steps if s.into is not None and s.into not in names]
        return names

    @staticmethod
    def _load(name: str, tables: Mapping[str, TableInput], plan: FeaturePlan) -> pd.DataFrame:
        if name not in tables:
            raise ConfigError(f"No data for table {name!r}")
        value = tables[name]
        frame = value.copy() if isinstance(value, pd.DataFrame) else value.read()
        for col, expr in plan.table_derived.get(name, []):
            if col in frame.columns:
                raise ConfigError(f"Derived column {col!r} already exists in table {name!r}")
            frame[col] = to_feature(evaluate(expr, frame))
        return frame

    @staticmethod
    def _per_row(main: pd.DataFrame, rel: pd.DataFrame, step: AggStep, as_of_col: str, inclusive: bool) -> pd.DataFrame:
        if as_of_col not in main.columns:
            raise ConfigError(f"as_of column {as_of_col!r} is not in the main table")
        assert step.time_column is not None
        left = pd.DataFrame(
            {"__row": np.arange(len(main)), "__key": main[step.on].to_numpy(), "__as_of": main[as_of_col].to_numpy()}
        )
        right = pd.DataFrame({"__key": rel[step.key].to_numpy(), "__time": rel[step.time_column].to_numpy()})
        for column in dict.fromkeys(o.column for o in step.outputs if o.column):
            if column not in rel.columns:
                raise ConfigError(f"Table {step.table!r} has no column {column!r}")
            right[column] = rel[column].to_numpy()
        merged = left.merge(right, on="__key", how="inner")
        keep = time_mask(merged["__time"], merged["__as_of"], step.window, inclusive)
        merged = _prepare_columns(merged[keep].copy(), step)
        agg = _aggregate(merged.groupby("__row", sort=False), step, pd.RangeIndex(len(main)))
        agg.index = main.index
        return agg
