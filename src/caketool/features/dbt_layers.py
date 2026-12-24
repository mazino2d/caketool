"""Two-layer incremental export of a feature group: daily partials, then a rollup per snapshot.

The single model of `export_dbt_model` reads the group's whole tables for every snapshot.
Here a first model, ``<group>_partials_v<N>``, holds per entity and day (``partial_date``,
the UTC date of the time column) what each aggregation needs: row counts, counts, sums,
sums of squares, minimum, maximum, and a sketch of distinct values. Each run rebuilds
only the days from ``snapshot_from - reload`` to the day before ``snapshot_to``, so late
or corrected rows within ``reload`` are picked up. The features model ``<group>_v<N>``
then adds up the partials of the days in each window: the same columns and values as the
single model, from a table far smaller than the raw rows.

It needs every aggregation to combine across days: main-level aggregations of tables with
a ``time_column``, windows of whole days (or none). Counts, sums, means, minimum, maximum
and standard deviation are exact (std up to floating point); ``nunique`` uses BigQuery's
HyperLogLog++ sketches (``HLL_COUNT``), exact for small counts and approximate (about 0.5%)
for large ones. The DuckDB dialect, for tests, keeps exact lists of distinct values.
"""

from dataclasses import dataclass, field
from typing import Any

import yaml

from caketool.core.config import FeatureGroup
from caketool.core.errors import ConfigError

from .dbt_export import (
    SNAPSHOT,
    DbtModel,
    _dates_sql,
    _duration,
    _features_model,
    _header,
    _prepare,
    model_name,
)
from .plan import AggStep, FeaturePlan, clean_name
from .sql import DIALECTS, Dialect, Params, compile_expr, feature_sql

PARTIAL_DATE = "partial_date"
_STATS = {
    "count": ("cnt",),
    "sum": ("sum",),
    "mean": ("sum", "cnt"),
    "std": ("sum", "sq", "cnt"),
    "min": ("min",),
    "max": ("max",),
    "nunique": ("hll",),
}


def partials_name(group: FeatureGroup) -> str:
    """``hn.activity`` version 1 → ``hn_activity_partials_v1``."""
    return f"{clean_name(group.name)}_partials_v{group.version}"


@dataclass
class _Source:
    """Rows of one table passing one ``where``: the partial columns aggregations need."""

    index: int
    table: str
    key: str
    time: str
    where: Any
    columns: dict[str, set[str]] = field(default_factory=dict)

    def col(self, column: str | None, stat: str) -> str:
        if column is None:
            return f"k{self.index}_n"
        return f"k{self.index}_c{list(self.columns).index(column)}_{stat}"


def _days(window: Any, what: str) -> int:
    seconds = _duration(window, what) if isinstance(window, str) else None
    if seconds is None or seconds <= 0 or seconds % 86400:
        raise ConfigError(f"{what} {window!r} must be a whole number of days, such as '30d', for a two-layer export")
    return int(seconds // 86400)


def _sources(group: FeatureGroup, plan: FeaturePlan) -> tuple[list[_Source], dict[int, _Source]]:
    """One source per (table, where), plus each table unfiltered (it finds the entities)."""
    sources: dict[tuple[str, str | None], _Source] = {}

    def source(step: AggStep, where: Any, text: str | None) -> _Source:
        k = (step.table, text)
        if k not in sources:
            assert step.time_column is not None
            sources[k] = _Source(len(sources), step.table, step.key, step.time_column, where)
        return sources[k]

    by_step: dict[int, _Source] = {}
    for i, step in enumerate(plan.steps):
        if step.into is not None:
            raise ConfigError(f"{group.ref}: nested aggregations (into) cannot be exported in two layers")
        if step.time_column is None:
            raise ConfigError(f"{group.ref}: table {step.table!r} needs a time_column for a two-layer export")
        if step.window is not None:
            _days(step.window, "window")
        source(step, None, None)
        src = source(step, step.where, step.where_text)
        for out in step.outputs:
            if out.column is not None:
                src.columns.setdefault(out.column, set()).update(_STATS[out.func])
        by_step[i] = src
    return list(sources.values()), by_step


class _Sql:
    """Dialect pieces the two layers need beyond the feature compiler."""

    def __init__(self, d: Dialect) -> None:
        self.d = d

    def day(self, sql: str) -> str:
        # DATE(col) keeps BigQuery's partition pruning; DATE(TIMESTAMP(col)) would not.
        return f"DATE({sql})" if self.d.name == "bigquery" else f"CAST({sql} AS DATE)"

    def days_before(self, date_sql: str, days: int) -> str:
        if self.d.name == "bigquery":
            return f"DATE_SUB({date_sql}, INTERVAL {days} DAY)"
        return f"CAST({date_sql} - INTERVAL {days} DAY AS DATE)"

    def date(self, text: str) -> str:
        return f"DATE '{text}'"

    def num(self, sql: str) -> str:
        return f"CAST({sql} AS {self.d.float_type})"

    def sketch(self, col: str) -> str:
        if self.d.name == "bigquery":
            return f"HLL_COUNT.INIT(CAST({col} AS STRING))"
        return f"COALESCE(LIST(DISTINCT {col}) FILTER (WHERE {col} IS NOT NULL), [])"

    def merge(self, sketch: str) -> str:
        if self.d.name == "bigquery":
            return f"HLL_COUNT.MERGE({sketch})"
        return f"len(list_distinct(flatten(LIST({sketch}))))"


def _partials_sql(
    group: FeatureGroup, plan: FeaturePlan, refs: dict[str, str], sources: list[_Source], d: Dialect, reload_days: int
) -> str:
    q = _Sql(d)
    params = Params(d, inline=True)
    entity = d.ident(group.entity)
    pdate = d.ident(PARTIAL_DATE)
    every = [s.col(None, "n") for s in sources] + [
        s.col(c, stat) for s in sources for c, stats in s.columns.items() for stat in sorted(stats)
    ]
    selects = []
    for s in sources:
        base = refs[s.table]
        derived = plan.table_derived.get(s.table) or []
        if derived:
            extra = ", ".join(f"{feature_sql(e, d, params, 't')} AS {d.ident(col)}" for col, e in derived)
            base = f"(SELECT t.*, {extra} FROM {base} AS t)"
        day = q.day(f"r.{d.ident(s.time)}")
        conds = [f"r.{d.ident(s.key)} IS NOT NULL", f"{day} < {q.date('{{ snapshot_to }}')}"]
        if s.where is not None:
            conds.append(compile_expr(s.where, d, params, "r"))
        own = {s.col(None, "n"): "COUNT(*)"}
        for c, stats in s.columns.items():
            v = q.num(f"r.{d.ident(c)}")
            for stat in sorted(stats):
                own[s.col(c, stat)] = {
                    "cnt": f"COUNT(r.{d.ident(c)})",
                    "sum": f"SUM({v})",
                    "sq": f"SUM({v} * {v})",
                    "min": f"MIN({v})",
                    "max": f"MAX({v})",
                    "hll": q.sketch(f"r.{d.ident(c)}"),
                }[stat]
        cols = ", ".join(f"{own.get(name, 'NULL')} AS {d.ident(name)}" for name in every)
        incremental = (
            "{% if is_incremental() %} AND "
            + f"{day} >= {q.days_before(q.date('{{ snapshot_from }}'), reload_days)}"
            + " {% endif %}"
        )
        selects.append(
            f"SELECT r.{d.ident(s.key)} AS {entity}, {day} AS {pdate}, {cols} FROM {base} AS r "
            f"WHERE {' AND '.join(conds)}{incremental} GROUP BY r.{d.ident(s.key)}, {day}"
        )
    merged = ", ".join(f"MAX({d.ident(name)}) AS {d.ident(name)}" for name in every)
    union = "\nUNION ALL\n".join(selects)
    return (
        f"WITH rows_per_source AS (\n{union}\n)\n"
        f"SELECT {entity}, {pdate}, {merged} FROM rows_per_source GROUP BY {entity}, {pdate}"
    )


def _rollup(step: AggStep, src: _Source, q: _Sql, d: Dialect) -> list[str]:
    cond = None
    if step.window is not None:
        cond = f"p.{d.ident(PARTIAL_DATE)} >= {q.days_before(f'sp.{d.ident(SNAPSHOT)}', _days(step.window, 'window'))}"

    def total(col: str) -> str:
        x = f"p.{d.ident(col)}"
        return f"SUM(CASE WHEN {cond} THEN {x} END)" if cond else f"SUM({x})"

    rows = total(src.col(None, "n"))
    out = []
    for o in step.outputs:
        name = d.ident(o.name)
        if o.column is None:
            out.append(f"{q.num(f'COALESCE({rows}, 0)')} AS {name}")
            continue
        column = o.column

        def col(stat: str, column: str = column) -> str:
            return src.col(column, stat)

        if o.func == "count":
            sql = q.num(f"COALESCE({total(col('cnt'))}, 0)")
        elif o.func == "sum":
            sql = q.num(total(col("sum")))
        elif o.func == "mean":
            sql = d.safe_div(total(col("sum")), total(col("cnt")))
        elif o.func in ("min", "max"):
            x = f"p.{d.ident(col(o.func))}"
            x = f"CASE WHEN {cond} THEN {x} END" if cond else x
            sql = q.num(f"{o.func.upper()}({x})")
        elif o.func == "std":
            n, s1, s2 = total(col("cnt")), total(col("sum")), total(col("sq"))
            var = f"({s2} - {s1} * {s1} / {n}) / ({n} - 1)"
            sql = f"CASE WHEN {n} > 1 THEN SQRT(GREATEST({var}, 0)) END"
        else:  # nunique
            x = f"p.{d.ident(col('hll'))}"
            x = f"CASE WHEN {cond} THEN {x} END" if cond else x
            sql = q.num(f"CASE WHEN {rows} > 0 THEN {q.merge(x)} END")
        out.append(f"{sql} AS {name}")
    return out


def export_dbt_layers(
    group: FeatureGroup, lookback: str = "90d", reload: str = "30d", dialect: str = "bigquery"
) -> list[DbtModel]:
    """The partials model and the features model of ``group``.

    Parameters
    ----------
    group : FeatureGroup
    lookback : str
        Entities with rows in the group's tables during this many days before a snapshot
        get a row in it.
    reload : str
        Each incremental run rebuilds the partials of this many days before
        ``snapshot_from``, for rows that arrive late or change.
    dialect : {"bigquery", "duckdb"}

    Raises
    ------
    ConfigError
        If an aggregation does not combine across days (nested, untimed, a window that is
        not whole days), or a table cannot be referenced from dbt.
    """
    d = DIALECTS[dialect]
    q = _Sql(d)
    lookback_days = _days(lookback, "lookback")
    reload_days = _days(reload, "reload")
    plan, refs, _ = _prepare(group, d)
    sources, by_step = _sources(group, plan)
    entity = d.ident(group.entity)
    snap, pdate = d.ident(SNAPSHOT), d.ident(PARTIAL_DATE)
    partials = partials_name(group)

    header = _header(group, PARTIAL_DATE)
    header[0] = header[0].replace("Feature group", "Daily partials of feature group")
    partials_sql = "\n".join(header) + "\n" + _partials_sql(group, plan, refs, sources, d, reload_days) + "\n"
    partials_doc = {
        "version": 2,
        "models": [
            {
                "name": partials,
                "description": (
                    f"Daily partial aggregates of feature group {group.ref}, one row per {group.entity} and "
                    f"{PARTIAL_DATE}, read by {model_name(group)}. Generated by caketool; do not edit."
                ),
                "tests": [
                    {
                        "dbt_utils.unique_combination_of_columns": {
                            "combination_of_columns": [group.entity, PARTIAL_DATE]
                        }
                    }
                ],
                "columns": [
                    {"name": group.entity, "tests": ["not_null"]},
                    {"name": PARTIAL_DATE, "tests": ["not_null"]},
                ],
            }
        ],
    }
    partials_model = DbtModel(
        name=partials,
        sql=partials_sql,
        yml=yaml.safe_dump(partials_doc, sort_keys=False, width=100, allow_unicode=True),
        features=[],
    )

    windows = [s.window for s in plan.steps]
    reach = None if any(w is None for w in windows) else max([lookback_days] + [_days(w, "window") for w in windows])
    bounds = [f"p.{pdate} < {q.date('{{ snapshot_to }}')}"]
    if reach is not None:
        bounds.append(f"p.{pdate} >= {q.days_before(q.date('{{ snapshot_from }}'), reach)}")
    ref = f"{{{{ ref('{partials}') }}}}"
    rollups = [sql for i, step in enumerate(plan.steps) for sql in _rollup(step, by_step[i], q, d)]
    in_reach = f" AND p.{pdate} >= {q.days_before(f'sp.{snap}', reach)}" if reach is not None else ""
    ctes = [
        f"snapshots AS ({_dates_sql(d)})",
        f"partials AS (SELECT * FROM {ref} AS p WHERE {' AND '.join(bounds)})",
        f"spine AS (SELECT DISTINCT s.{snap}, p.{entity} FROM snapshots AS s INNER JOIN partials AS p "
        f"ON p.{pdate} < s.{snap} AND p.{pdate} >= {q.days_before(f's.{snap}', lookback_days)})",
        f"base AS (SELECT sp.{snap}, sp.{entity}, {', '.join(rollups)} FROM spine AS sp "
        f"LEFT JOIN partials AS p ON p.{entity} = sp.{entity} AND p.{pdate} < sp.{snap}{in_reach} "
        f"GROUP BY sp.{snap}, sp.{entity})",
    ]
    approximate = [o.name for s in plan.steps for o in s.outputs if o.func == "nunique"] if d.name == "bigquery" else []
    build = {"layers": 2, "partials": partials, "lookback": lookback, "reload": reload}
    if approximate:
        build["approximate"] = approximate
    features = _features_model(group, plan, d, Params(d, inline=True), ctes, _header(group, SNAPSHOT), build)
    return [partials_model, features]


def approximate_features(build: dict[str, Any] | None) -> list[str]:
    """Features a model's ``meta.caketool_build`` marks as approximate (HyperLogLog ``nunique``)."""
    return list((build or {}).get("approximate") or [])


def _model_meta(manifest: dict[str, Any], name: str) -> dict[str, Any] | None:
    for node in manifest.get("nodes", {}).values():
        if node.get("resource_type") == "model" and node.get("name") == name:
            return (node.get("config") or {}).get("meta") or node.get("meta") or {}
    return None


def model_approximate(manifest: dict[str, Any], name: str) -> list[str]:
    """Approximate features of dbt model ``name`` in a parsed manifest (none if it is not two-layer)."""
    meta = _model_meta(manifest, name)
    return approximate_features(meta.get("caketool_build")) if meta else []


def model_group(manifest: dict[str, Any], name: str) -> FeatureGroup | None:
    """The group dbt model ``name`` was generated from (its ``meta.caketool``), if any."""
    meta = _model_meta(manifest, name)
    if not meta or not meta.get("caketool"):
        return None
    try:
        return FeatureGroup.model_validate(meta["caketool"])
    except Exception as e:
        raise ConfigError(f"Invalid meta.caketool in dbt model {name}: {e}") from e


__all__ = [
    "PARTIAL_DATE",
    "approximate_features",
    "export_dbt_layers",
    "model_approximate",
    "model_group",
    "partials_name",
]
