"""Build features: run a `FeaturesConfig` against a main table.

`build_features` expands the configured feature groups from their catalog, opens each
related table (its configured source, or a DataFrame or `Source` you pass), lets the
engine compute the aggregations, then computes the main-table derived features in
pandas. It never reads the target.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from caketool.core.config import ConnectionConfig, FeatureGroup, FeaturesConfig
from caketool.core.errors import ConfigError
from caketool.core.logging import get_logger
from caketool.core.registry import plugins
from caketool.data.sources import Source, SourceInfo, open_source

from .catalog import FeatureCatalog, expand_groups
from .engines import FeatureEngine, TableInput
from .expr import evaluate, to_feature
from .plan import FeaturePlan, as_of_value, build_plan

logger = get_logger(__name__)


@dataclass
class FeatureBuild:
    """Result of `build_features`."""

    frame: pd.DataFrame
    plan: FeaturePlan
    features: list[str]
    sources: dict[str, SourceInfo] = field(default_factory=dict)
    engine: str = "pandas"
    groups: list[FeatureGroup] = field(default_factory=list)
    bytes_processed: int | None = None  # BigQuery engine: bytes its query scanned

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible description: engine, groups, sources and one record per feature."""
        out: dict[str, Any] = {
            "engine": self.engine,
            "bytes_processed": self.bytes_processed,
            "rows": len(self.frame),
            "features": self.plan.describe(),
            "sources": {k: v.model_dump(mode="json") for k, v in self.sources.items()},
        }
        if self.groups:
            out["groups"] = [
                {"name": g.name, "version": g.version, "hash": g.hash, "owner": g.owner} for g in self.groups
            ]
        return out


def get_engine(
    name: str, connections: Mapping[str, ConnectionConfig] | None = None, connection: str | None = None
) -> FeatureEngine:
    """Build the engine plugin ``name`` with the named ``connection``."""
    factory = plugins.get("engine", name)
    return factory(connections=dict(connections or {}), connection=connection)


def resolve_tables(
    config: FeaturesConfig,
    connections: Mapping[str, ConnectionConfig] | None = None,
    tables: Mapping[str, TableInput] | None = None,
) -> dict[str, TableInput]:
    """One input per configured table: the one given in ``tables``, else its source."""
    given = dict(tables or {})
    unknown = sorted(set(given) - set(config.tables))
    if unknown:
        raise ConfigError(f"Tables {unknown} are not defined in features.tables")
    return {
        name: given[name] if name in given else open_source(table.source, dict(connections or {}))
        for name, table in config.tables.items()
    }


def build_features(
    df: pd.DataFrame,
    config: FeaturesConfig,
    connections: Mapping[str, ConnectionConfig] | None = None,
    tables: Mapping[str, TableInput] | None = None,
    catalog: FeatureCatalog | None = None,
) -> FeatureBuild:
    """Add the configured features to ``df``.

    Parameters
    ----------
    df : DataFrame
        Main table, one row per observation.
    config : FeaturesConfig
    connections : mapping, optional
        Named connections used by the table sources and the engine.
    tables : mapping, optional
        DataFrames or `Source` objects replacing configured table sources by name
        (for example the same tables at prediction time, or data already in memory).
        Tables of feature groups are named ``{group}__{table}``.
    catalog : FeatureCatalog, optional
        Where ``config.groups`` are read from (default: ``config.catalog``).

    Returns
    -------
    FeatureBuild
        ``frame`` is ``df`` with the new columns appended (same index and row order).

    Raises
    ------
    ConfigError
        If a feature name collides with an existing column, a column is missing, or an
        expression is invalid.
    """
    config, groups = expand_groups(config, catalog)
    clash = sorted(set(build_plan(config).output_names) & set(df.columns))
    if clash:
        raise ConfigError(f"Feature names collide with existing columns: {clash}")
    work, config = floor_as_of(df, config)
    plan = build_plan(config)
    inputs = resolve_tables(config, connections, tables)
    sources = {n: v.describe() for n, v in inputs.items() if isinstance(v, Source) and n in _used(plan)}
    engine = get_engine(config.engine, connections, config.connection)
    aggregates = engine.aggregate(work, plan, {n: inputs[n] for n in _used(plan)}) if plan.steps else None
    frame = df if aggregates is None else pd.concat([df, aggregates[plan.aggregate_names]], axis=1)
    if plan.derived:
        frame = frame.copy()
        for name, expr in plan.derived:
            frame[name] = to_feature(evaluate(expr, frame))
    logger.info("Built %d features with the %s engine", len(plan.output_names), engine.name)
    return FeatureBuild(
        frame=frame,
        plan=plan,
        features=plan.output_names,
        sources=sources,
        engine=engine.name,
        groups=groups,
        bytes_processed=getattr(engine, "bytes_processed", None),
    )


AS_OF_DAY = "__caketool_as_of"


def floor_day(values: Any) -> Any:
    """Start of the day of datetimes (UTC, without zone), or ``floor`` of numbers."""
    if isinstance(values, pd.Series):
        if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
            return np.floor(values.astype(float))
        times = values if pd.api.types.is_datetime64_any_dtype(values) else pd.to_datetime(values.astype(object))
        if getattr(times.dt, "tz", None) is not None:
            times = times.dt.tz_convert("UTC").dt.tz_localize(None)
        return times.dt.floor("D")
    if isinstance(values, (int, float)) and not isinstance(values, bool):
        return float(np.floor(values))
    stamp = pd.Timestamp(values)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert("UTC").tz_localize(None)
    return stamp.floor("D")


def floor_as_of(df: pd.DataFrame, config: FeaturesConfig) -> tuple[pd.DataFrame, FeaturesConfig]:
    """Apply ``as_of.granularity``: the frame and config the engine sees (``df`` is unchanged)."""
    as_of = config.as_of
    if as_of is None or as_of.granularity is None:
        return df, config
    if as_of.column is not None:
        if as_of.column not in df.columns:
            raise ConfigError(f"as_of column {as_of.column!r} is not in the main table")
        work = df.assign(**{AS_OF_DAY: floor_day(df[as_of.column])})
        new = as_of.model_copy(update={"column": AS_OF_DAY, "granularity": None})
    else:
        work = df
        value = floor_day(as_of_value(as_of))
        new = as_of.model_copy(
            update={"value": value.isoformat() if isinstance(value, pd.Timestamp) else value, "granularity": None}
        )
    return work, config.model_copy(update={"as_of": new})


def _used(plan: FeaturePlan) -> list[str]:
    names = plan.tables_used()
    return names + [s.into for s in plan.steps if s.into is not None and s.into not in names]
