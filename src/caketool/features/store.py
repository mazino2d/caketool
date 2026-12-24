"""Batch scoring from feature group snapshots built by dbt.

Training computes a group's features from its raw tables with ``as_of`` floored to the
day; dbt builds the same features every day into ``<group>_v<N>`` (`dbt_export`). At
scoring time `GroupSnapshots` reads one ``snapshot_date`` of those tables instead of
recomputing: `fill_from_snapshots` merges them onto the rows to score by the group's
entity, then the experiment's own features are built from raw as usual.

An entity without a row in the snapshot had no rows in the group's tables during the
export's ``lookback``: its counts are 0 and its other aggregates missing, which holds
only for windows within the lookback, so a group with longer (or no) windows raises
instead of guessing.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from caketool.core.config import FeatureGroup, FeaturesConfig
from caketool.core.errors import ConfigError, SchemaError
from caketool.core.logging import get_logger
from caketool.data.bigquery import to_frame

from .catalog import FeatureCatalog, expand_groups, get_catalog
from .dbt_export import SNAPSHOT, _OneGroup, model_name
from .plan import build_plan

logger = get_logger(__name__)


@dataclass
class SnapshotRead:
    """What `fill_from_snapshots` read: per group ref, the snapshot date, rows and entities not found."""

    groups: dict[str, dict[str, Any]] = field(default_factory=dict)


class GroupSnapshots:
    """Read daily feature snapshots of groups from the BigQuery tables a dbt project built.

    Parameters
    ----------
    manifest : str
        The dbt ``manifest.json`` (compiled for the target to read: dev, prod, ...).
    project, location : str, optional
        BigQuery job project and location.
    client : optional
        A ``google.cloud.bigquery.Client`` (tests).
    """

    def __init__(
        self, manifest: str | Path, project: str | None = None, location: str | None = None, client: Any = None
    ) -> None:
        try:
            self.manifest = json.loads(Path(manifest).read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise ConfigError(f"Cannot read the dbt manifest {manifest}: {e}") from e
        self.project, self.location = project, location
        self._client = client

    @property
    def client(self) -> Any:
        if self._client is None:
            from caketool.data.bigquery import bigquery_module

            self._client = bigquery_module().Client(project=self.project, location=self.location)
        return self._client

    def _node(self, group: FeatureGroup) -> dict[str, Any]:
        name = model_name(group)
        for node in self.manifest.get("nodes", {}).values():
            if node.get("resource_type") == "model" and node.get("name") == name:
                return node
        raise ConfigError(f"The dbt manifest has no model {name} for feature group {group.ref}: export and build it")

    def relation(self, group: FeatureGroup) -> str:
        from caketool.data.dbt import dbt_relation

        return dbt_relation(self.manifest, model_name(group))

    def build_meta(self, group: FeatureGroup) -> dict[str, Any]:
        node = self._node(group)
        meta = (node.get("config") or {}).get("meta") or node.get("meta") or {}
        published = meta.get("caketool")
        if published and FeatureGroup.model_validate(published).hash != group.hash:
            raise ConfigError(
                f"The dbt model {model_name(group)} was exported from another definition of {group.ref} "
                "(hash differs): export it again"
            )
        return dict(meta.get("caketool_build") or {})

    def _query(self, sql: str) -> pd.DataFrame:
        return to_frame(self.client.query(sql))

    def read(self, group: FeatureGroup, snapshot_date: str | None = None) -> tuple[str, pd.DataFrame]:
        """``(snapshot_date, rows)`` of one snapshot: the latest by default; a missing one raises."""
        from .sql import DIALECTS, sql_literal

        d = DIALECTS["bigquery"]
        table, snap = d.ident(self.relation(group)), d.ident(SNAPSHOT)
        if snapshot_date is None:
            latest = self._query(f"SELECT MAX({snap}) AS d FROM {table}")
            value = latest["d"].iloc[0] if len(latest) else None
            if value is None or pd.isna(value):
                raise SchemaError(f"{self.relation(group)} has no snapshot yet")
            snapshot_date = str(value)[:10]
        day = f"DATE {sql_literal(str(snapshot_date), d)}"
        rows = self._query(f"SELECT * FROM {table} WHERE {snap} = {day}")
        if rows.empty:
            raise SchemaError(f"{self.relation(group)} has no rows for snapshot_date {snapshot_date}")
        return str(snapshot_date), rows


def _fill_missing(group: FeatureGroup, merged: pd.DataFrame, missing: np.ndarray, lookback: str | None) -> pd.DataFrame:
    config, _ = expand_groups(FeaturesConfig(as_of={"value": 0}, groups=[group.ref]), _OneGroup(group))
    plan = build_plan(config)
    if lookback is None:
        raise SchemaError(
            f"{int(missing.sum())} rows have no {group.entity} in the snapshot of {group.ref}, and its dbt model "
            "records no lookback: export it again"
        )
    reach = pd.Timedelta(lookback)
    for step in plan.steps:
        if step.window is None or pd.Timedelta(step.window) > reach:
            raise SchemaError(
                f"{int(missing.sum())} rows have no {group.entity} in the snapshot of {group.ref}, whose window "
                f"{step.window!r} is longer than its lookback {lookback}: their features are unknown"
            )
    from .expr import evaluate, to_feature

    for step in plan.steps:
        for o in step.outputs:
            merged.loc[missing, o.name] = 0.0 if o.func == "count" else np.nan
    if plan.derived:
        part = merged.loc[missing]
        for name, expr in plan.derived:
            part[name] = to_feature(evaluate(expr, part))
        merged.loc[missing, [n for n, _ in plan.derived]] = part[[n for n, _ in plan.derived]].to_numpy()
    return merged


def fill_from_snapshots(
    df: pd.DataFrame,
    features: FeaturesConfig,
    snapshots: GroupSnapshots,
    snapshot_date: str | None = None,
    catalog: FeatureCatalog | None = None,
) -> tuple[pd.DataFrame, FeaturesConfig, SnapshotRead]:
    """Merge the group features of ``features`` from their snapshots onto ``df``.

    Returns the frame, the features config left to build (the experiment's own
    aggregations and derived features, without the groups) and what was read.

    Raises
    ------
    SchemaError
        If a snapshot is missing, ``df`` lacks a group's entity column, or rows whose
        entity is not in the snapshot cannot be filled (windows beyond the lookback).
    """
    _, groups = expand_groups(features, catalog or (get_catalog(features.catalog) if features.groups else None))
    frame = df.copy()
    read = SnapshotRead()
    for group in groups:
        if group.entity not in frame.columns:
            raise SchemaError(f"Rows to score lack {group.entity!r}, the entity of feature group {group.ref}")
        build = snapshots.build_meta(group)
        day, rows = snapshots.read(group, snapshot_date)
        config, _ = expand_groups(FeaturesConfig(as_of={"value": 0}, groups=[group.ref]), _OneGroup(group))
        names = build_plan(config).output_names
        lacking = [n for n in names if n not in rows.columns]
        if lacking:
            raise SchemaError(f"Snapshot of {group.ref} lacks features {lacking[:5]}: export and build it again")
        clash = [n for n in names if n in frame.columns]
        if clash:
            raise SchemaError(f"Rows to score already have features of {group.ref}: {clash[:5]}")
        rows = rows[[group.entity, *names]].drop_duplicates(group.entity)
        key = frame[group.entity].astype(object)
        merged = frame.merge(
            rows.assign(**{group.entity: rows[group.entity].astype(object)}), on=group.entity, how="left"
        )
        merged.index = frame.index
        found = key.isin(set(rows[group.entity].astype(object))).to_numpy()
        missing = ~found
        if missing.any():
            merged = _fill_missing(group, merged, missing, build.get("lookback"))
        frame = merged
        read.groups[group.ref] = {
            "snapshot_date": day,
            "relation": snapshots.relation(group),
            "rows": len(rows),
            "not_in_snapshot": int(missing.sum()),
        }
        logger.info(
            "Read %s from %s at %s (%d of %d rows found)",
            group.ref,
            read.groups[group.ref]["relation"],
            day,
            int(found.sum()),
            len(found),
        )
    rest = features.model_copy(update={"groups": [], "catalog": None})
    return frame, rest, read
