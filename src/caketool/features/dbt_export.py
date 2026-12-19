"""Export a feature group as a dbt model: daily snapshots of its features per entity.

The model holds one row per ``(entity, snapshot_date)``: the group's features for an
entity as seen at 00:00 of ``snapshot_date`` (events strictly before it), which is what
training computes with ``as_of: {column: ..., granularity: day}``. Entities are those
with rows in the group's timed tables during the ``lookback`` before the snapshot.

The SQL comes from the same compiler as the SQL feature engines, with literals written
inline (dbt models take no query parameters). Tables must be dbt sources
(``{type: dbt, table: model}`` → ``{{ ref('model') }}``, ``source_name.table`` →
``{{ source(...) }}``) or BigQuery tables. The model is incremental
(``insert_overwrite`` by ``snapshot_date``): each run (re)builds the snapshot dates
``var('snapshot_from')`` … ``var('snapshot_to')`` (default: the run's date).

The ``.yml`` file carries the group in ``meta.caketool``, so the dbt catalog reads the
published group back from the dbt project.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from caketool.core.config import FeatureGroup, FeaturesConfig
from caketool.core.errors import ConfigError

from .catalog import FeatureCatalog, expand_groups
from .plan import build_plan, clean_name
from .sql import AS_OF, DIALECTS, MAIN, ROW, Dialect, Params, TimeSpec, compile_plan, feature_sql, sql_literal

SNAPSHOT = "snapshot_date"


class _OneGroup(FeatureCatalog):
    def __init__(self, group: FeatureGroup) -> None:
        self.group = group

    def list(self) -> list[FeatureGroup]:
        return [self.group]


@dataclass
class DbtModel:
    """An exported dbt model: its name, SQL and schema YAML."""

    name: str
    sql: str
    yml: str
    features: list[str]

    def write(self, directory: str | Path) -> list[Path]:
        """Write ``<name>.sql`` and ``<name>.yml`` into ``directory``."""
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        paths = [out / f"{self.name}.sql", out / f"{self.name}.yml"]
        paths[0].write_text(self.sql, encoding="utf-8")
        paths[1].write_text(self.yml, encoding="utf-8")
        return paths


def model_name(group: FeatureGroup) -> str:
    """``hn.activity`` version 1 → ``hn_activity_v1``."""
    return f"{clean_name(group.name)}_v{group.version}"


def _table_ref(name: str, group: FeatureGroup, d: Dialect) -> str:
    table = group.tables[name]
    source = table.source
    if source.type == "dbt" and source.table:
        if "." in source.table:
            src, tbl = source.table.split(".", 1)
            return f"{{{{ source({json.dumps(src)}, {json.dumps(tbl)}) }}}}"
        return f"{{{{ ref({json.dumps(source.table)}) }}}}"
    if source.type == "bigquery" and source.table:
        return d.ident(source.table)
    raise ConfigError(
        f"Table {name!r} of {group.ref} must be a dbt source ({{type: dbt, table: <model>}}) or a "
        f"bigquery table to be exported, not {source.type!r}"
    )


def _dates_sql(d: Dialect) -> str:
    start, end = "{{ snapshot_from }}", "{{ snapshot_to }}"
    if d.name == "bigquery":
        return (
            f"SELECT {d.ident(SNAPSHOT)} FROM UNNEST(GENERATE_DATE_ARRAY(DATE '{start}', DATE '{end}')) "
            f"AS {d.ident(SNAPSHOT)}"
        )
    return (
        f"SELECT CAST(g.d AS DATE) AS {d.ident(SNAPSHOT)} "
        f"FROM generate_series(DATE '{start}', DATE '{end}', INTERVAL 1 DAY) AS g(d)"
    )


def export_dbt_model(group: FeatureGroup, lookback: str = "90d", dialect: str = "bigquery") -> DbtModel:
    """The dbt model of ``group``.

    Parameters
    ----------
    group : FeatureGroup
    lookback : str
        Entities with rows in the group's timed tables during this duration before a
        snapshot get a row in it.
    dialect : {"bigquery", "duckdb"}
        ``duckdb`` exists to test the SQL locally.

    Raises
    ------
    ConfigError
        If a table cannot be referenced from dbt, an aggregation into the main table does
        not join on the group's entity, a timed nested aggregation is used (it needs a
        constant ``as_of``), or the group has no timed table to find entities.
    """
    d = DIALECTS[dialect]
    try:
        lookback_seconds = pd.Timedelta(lookback).total_seconds()
    except ValueError as e:
        raise ConfigError(f"lookback {lookback!r} is not a duration such as '90d'") from e
    config, _ = expand_groups(FeaturesConfig(as_of={"column": SNAPSHOT}, groups=[group.ref]), _OneGroup(group))
    plan = build_plan(config)
    slug = clean_name(group.name)
    original = {f"{slug}__{t}": t for t in group.tables}
    refs = {name: _table_ref(original[name], group, d) for name in plan.tables_used()}
    for s in plan.steps:
        if s.into is not None and s.into not in refs:
            refs[s.into] = _table_ref(original[s.into], group, d)
    entity = d.ident(group.entity)
    timed = []
    for s in plan.steps:
        if s.into is not None:
            continue
        if s.on != group.entity:
            raise ConfigError(f"Aggregations of {group.ref} into the main table must join on {group.entity!r}")
        if s.time_column is not None:
            timed.append((s.table, s.key, s.time_column))
    if not timed:
        raise ConfigError(f"{group.ref} has no aggregation of a table with a time_column to find its entities")

    params = Params(d, inline=True)
    snap = d.epoch(f"s.{d.ident(SNAPSHOT)}")
    activity = " UNION DISTINCT " if d.name == "bigquery" else " UNION "
    activity = activity.join(
        f"SELECT DISTINCT s.{d.ident(SNAPSHOT)}, r.{d.ident(key)} AS {entity} FROM snapshots AS s "
        f"INNER JOIN {refs[table]} AS r ON {d.epoch(f'r.{d.ident(time)}')} < {snap} "
        f"AND {d.epoch(f'r.{d.ident(time)}')} >= {snap} - {params.add(lookback_seconds)}"
        for table, key, time in dict.fromkeys(timed)
    )
    refs[MAIN] = "spine"
    compiled = compile_plan(plan, dialect, refs, TimeSpec(datetime=True), inline=True)

    aggregates = plan.aggregate_names
    base_cols = [f"spine.{d.ident(SNAPSHOT)}", f"spine.{entity}"] + [f"f.{d.ident(a)}" for a in aggregates]
    ctes = [
        f"snapshots AS ({_dates_sql(d)})",
        f"activity AS ({activity})",
        f"spine AS (SELECT ROW_NUMBER() OVER (ORDER BY a.{d.ident(SNAPSHOT)}, a.{entity}) AS {d.ident(ROW)}, "
        f"a.{d.ident(SNAPSHOT)}, a.{entity}, {d.epoch(f'a.{d.ident(SNAPSHOT)}')} AS {d.ident(AS_OF)} "
        f"FROM activity AS a)",
        f"features AS ({compiled.sql})",
        f"base AS (SELECT {', '.join(base_cols)} FROM spine INNER JOIN features AS f "
        f"ON f.{d.ident(ROW)} = spine.{d.ident(ROW)})",
    ]
    columns = [SNAPSHOT, group.entity] + aggregates
    last = "base"
    for i, (name, expr) in enumerate(plan.derived):
        cte = f"derived_{i}"
        ctes.append(f"{cte} AS (SELECT b.*, {feature_sql(expr, d, params, 'b')} AS {d.ident(name)} FROM {last} AS b)")
        columns.append(name)
        last = cte
    select = ", ".join(d.ident(c) for c in columns)
    body = "WITH " + ",\n".join(ctes) + f"\nSELECT {select} FROM {last}"

    name = model_name(group)
    header = [
        f"-- Feature group {group.ref} (hash {group.hash[:12]}), generated by `caketool features export`.",
        "-- Do not edit: change the group, publish a new version and export again.",
        "{{ config(materialized='incremental', incremental_strategy='insert_overwrite', "
        f"partition_by={{'field': '{SNAPSHOT}', 'data_type': 'date'}}, on_schema_change='fail') }}}}",
        "{%- set snapshot_to = var('snapshot_to', var('snapshot_date', run_started_at.strftime('%Y-%m-%d'))) -%}",
        "{%- set snapshot_from = var('snapshot_from', snapshot_to) -%}",
    ]
    sql = "\n".join(header) + "\n" + body + "\n"

    described = {r["name"]: r for r in plan.describe()}
    meta = group.model_dump(mode="json", exclude_defaults=True)
    for table in meta["tables"].values():  # bound per environment by the dbt catalog
        source = table.get("source", {})
        source.get("options", {}).pop("manifest", None)
        if not source.get("options"):
            source.pop("options", None)
    meta["version"] = group.version
    doc = {
        "version": 2,
        "models": [
            {
                "name": name,
                "description": (
                    f"{(group.description or '').strip()} Feature group {group.ref}, owner {group.owner or '-'}: "
                    f"one row per {group.entity} and {SNAPSHOT}, features as of 00:00 of {SNAPSHOT}. "
                    "Generated by caketool; do not edit."
                ).strip(),
                "config": {"meta": {"caketool": meta}},
                "tests": [
                    {"dbt_utils.unique_combination_of_columns": {"combination_of_columns": [group.entity, SNAPSHOT]}}
                ],
                "columns": [
                    {"name": SNAPSHOT, "tests": ["not_null"]},
                    {"name": group.entity, "tests": ["not_null"]},
                ]
                + [{"name": c, "description": _describe(described.get(c))} for c in columns[2:]],
            }
        ],
    }
    yml = yaml.safe_dump(doc, sort_keys=False, width=100, allow_unicode=True)
    return DbtModel(name=name, sql=sql, yml=yml, features=columns[2:])


def _describe(row: dict[str, Any] | None) -> str:
    if row is None:
        return ""
    if row["kind"] == "derived":
        return f"derived: {row.get('expr')}"
    parts = [row.get("func"), f"of {row['column']}" if row.get("column") else "of rows", f"in {row['table']}"]
    if row.get("window") is not None:
        parts.append(f"over the last {row['window']}")
    if row.get("where"):
        parts.append(f"where {row['where']}")
    return " ".join(str(p) for p in parts if p)


@dataclass
class VerifyReport:
    """Outcome of `verify_snapshot`: rows compared and mismatches per feature."""

    snapshot_date: str
    rows: int
    mismatches: dict[str, int]
    examples: list[dict[str, Any]]

    @property
    def ok(self) -> bool:
        return self.rows > 0 and not any(self.mismatches.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "snapshot_date": self.snapshot_date,
            "rows": self.rows,
            "ok": self.ok,
            "mismatches": self.mismatches,
            "examples": self.examples,
        }


def compare_features(
    expected: pd.DataFrame,
    actual: pd.DataFrame,
    features: list[str],
    keys: list[str],
    exact: Any = (),
    rtol: float = 1e-7,
    atol: float = 1e-9,
) -> tuple[dict[str, int], list[dict[str, Any]]]:
    """Mismatching rows per feature between two aligned frames (missing on both sides agrees).

    Features in ``exact`` (counts) compare exactly; others within ``rtol``/``atol``. Returns the counts and
    up to 10 example mismatches.
    """
    import numpy as np

    mismatches: dict[str, int] = {}
    examples: list[dict[str, Any]] = []
    for name in features:
        if name not in expected.columns or name not in actual.columns:
            mismatches[name] = len(expected)
            continue
        a = pd.to_numeric(expected[name], errors="coerce").to_numpy(dtype=float)
        b = pd.to_numeric(actual[name], errors="coerce").to_numpy(dtype=float)
        same = np.isnan(a) & np.isnan(b)
        both = ~np.isnan(a) & ~np.isnan(b)
        close = np.zeros(len(a), dtype=bool)
        close[both] = (a[both] == b[both]) if name in exact else np.isclose(a[both], b[both], rtol=rtol, atol=atol)
        bad = ~(same | close)
        mismatches[name] = int(bad.sum())
        for i in np.flatnonzero(bad)[: max(0, 10 - len(examples))]:
            row = {k: str(expected[k].iloc[i]) for k in keys}
            examples.append({**row, "feature": name, "dbt": a[i], "caketool": b[i]})
    return mismatches, examples


def snapshot_sql(relation: str, entity: str, sample: int, snapshot_date: str | None) -> str:
    """BigQuery query for up to ``sample`` rows of one snapshot (the latest by default), a stable sample."""
    d = DIALECTS["bigquery"]
    table = d.ident(relation)
    snap = d.ident(SNAPSHOT)
    day = f"DATE {sql_literal(str(snapshot_date), d)}" if snapshot_date else f"(SELECT MAX({snap}) FROM {table})"
    return (
        f"SELECT * FROM {table} WHERE {snap} = {day} "
        f"ORDER BY FARM_FINGERPRINT(CAST({d.ident(entity)} AS STRING)) LIMIT {int(sample)}"
    )


def verify_snapshot(
    group: FeatureGroup,
    rows: pd.DataFrame,
    connections: Any = None,
    engine: str = "pandas",
    connection: str | None = None,
    tables: Any = None,
) -> VerifyReport:
    """Recompute ``rows`` (from the group's dbt model) with caketool and compare.

    ``rows`` holds ``snapshot_date``, the entity and the features; caketool computes the
    features as of the start of each ``snapshot_date`` from the group's own tables.
    """
    if rows.empty:
        return VerifyReport(snapshot_date="", rows=0, mismatches={}, examples=[])
    main = rows[[SNAPSHOT, group.entity]].reset_index(drop=True)
    main = main.assign(**{SNAPSHOT: pd.to_datetime(main[SNAPSHOT].astype(str))})
    config = FeaturesConfig(
        engine=engine,
        connection=connection,
        as_of={"column": SNAPSHOT, "granularity": "day"},
        groups=[group.ref],
    )
    from .build import build_features

    built = build_features(main, config, connections=connections, tables=tables, catalog=_OneGroup(group))
    exact = {o.name for s in built.plan.steps for o in s.outputs if o.func in ("count", "nunique")}
    mismatches, examples = compare_features(
        rows.reset_index(drop=True), built.frame, built.features, [SNAPSHOT, group.entity], exact
    )
    dates = sorted({str(v)[:10] for v in rows[SNAPSHOT]})
    return VerifyReport(snapshot_date=",".join(dates), rows=len(rows), mismatches=mismatches, examples=examples)
