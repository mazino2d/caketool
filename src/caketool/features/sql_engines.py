"""SQL feature engines: compile the plan (`caketool.features.sql`) and run it where the
data lives; only the feature table (one row per main row) comes back.

- ``bigquery``: runs in BigQuery. Related tables must be BigQuery sources (a table or a
  query); the main table's join keys and ``as_of`` are loaded into a temporary table in
  ``scratch_dataset`` and deleted afterwards. A dry run checks the bytes the query would
  scan against ``max_bytes_billed`` before anything runs.
- ``duckdb``: runs in an in-process DuckDB database (``[duckdb]`` extra). Tables are
  registered from pandas, so it accepts any source. Used to test the generated SQL
  against the pandas engine, and useful for large local data.
"""

import uuid
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd

from caketool.core.config import ConnectionConfig
from caketool.core.deps import check_dependencies
from caketool.core.errors import ConfigError
from caketool.core.logging import get_logger
from caketool.data.bigquery import to_frame
from caketool.data.sources import resolve_options

from .engines import TableInput
from .plan import FeaturePlan, as_of_value
from .sql import AS_OF, DIALECTS, MAIN, ROW, CompiledPlan, TimeSpec, compile_plan

logger = get_logger(__name__)


def _epoch_seconds(values: pd.Series) -> pd.Series:
    times = pd.to_datetime(values)
    if getattr(times.dt, "tz", None) is not None:
        times = times.dt.tz_convert("UTC").dt.tz_localize(None)
    seconds = (times - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)
    return seconds.astype(float)


def time_spec(main: pd.DataFrame, plan: FeaturePlan) -> TimeSpec:
    """Whether the plan compares datetimes, and the constant ``as_of`` in SQL units."""
    as_of = plan.as_of
    if as_of is None:
        return TimeSpec(datetime=False)
    if as_of.column is not None:
        if as_of.column not in main.columns:
            raise ConfigError(f"as_of column {as_of.column!r} is not in the main table")
        col = main[as_of.column]
        is_dt = pd.api.types.is_datetime64_any_dtype(col)
        if not is_dt and col.dtype == object:
            try:
                pd.to_datetime(col.dropna().head(100))
                is_dt = True
            except (ValueError, TypeError):
                is_dt = False
        return TimeSpec(datetime=is_dt)
    value = as_of_value(as_of)
    if isinstance(value, pd.Timestamp):
        return TimeSpec(datetime=True, as_of_value=float(_epoch_seconds(pd.Series([value]))[0]))
    return TimeSpec(datetime=False, as_of_value=value)


def main_frame(main: pd.DataFrame, plan: FeaturePlan, compiled_columns: list[str], time: TimeSpec) -> pd.DataFrame:
    """The ``__main`` table: row number, join keys and ``as_of`` of each main row."""
    frame = pd.DataFrame({ROW: np.arange(len(main), dtype="int64")})
    for col in compiled_columns:
        if col == ROW:
            continue
        if col == AS_OF:
            assert plan.as_of is not None and plan.as_of.column is not None
            values = main[plan.as_of.column]
            frame[AS_OF] = _epoch_seconds(values).to_numpy() if time.datetime else values.to_numpy()
            continue
        if col not in main.columns:
            raise ConfigError(f"Join column {col!r} is not in the main table")
        frame[col] = main[col].to_numpy()
    return frame


def _result(main: pd.DataFrame, plan: FeaturePlan, result: pd.DataFrame) -> pd.DataFrame:
    result = result.set_index(ROW).reindex(np.arange(len(main)))
    out = pd.DataFrame(index=main.index)
    for name in plan.aggregate_names:
        out[name] = pd.to_numeric(result[name], errors="coerce").astype(float).to_numpy()
    return out


class DuckDBEngine:
    """Runs the compiled SQL in an in-process DuckDB database."""

    name = "duckdb"

    def __init__(self, **_: Any) -> None:
        check_dependencies("duckdb")

    def compile(self, main: pd.DataFrame, plan: FeaturePlan) -> tuple[CompiledPlan, TimeSpec]:
        d = DIALECTS["duckdb"]
        names = _tables_used(plan)
        refs = {name: d.ident(f"t_{name}") for name in names}
        time = time_spec(main, plan)
        return compile_plan(plan, "duckdb", refs, time), time

    def aggregate(self, main: pd.DataFrame, plan: FeaturePlan, tables: Mapping[str, TableInput]) -> pd.DataFrame:
        import duckdb

        compiled, time = self.compile(main, plan)
        con = duckdb.connect()
        con.execute("SET TimeZone = 'UTC'")  # zoned times compare in UTC, as in BigQuery and pandas
        try:
            for name in _tables_used(plan):
                if name not in tables:
                    raise ConfigError(f"No data for table {name!r}")
                value = tables[name]
                frame = value if isinstance(value, pd.DataFrame) else value.read()
                con.register(f"t_{name}", frame)
            con.register(MAIN, main_frame(main, plan, compiled.main_columns, time))
            result = con.execute(compiled.sql, compiled.params).fetchdf()
        finally:
            con.close()
        return _result(main, plan, result)


def _tables_used(plan: FeaturePlan) -> list[str]:
    names = plan.tables_used()
    return names + [s.into for s in plan.steps if s.into is not None and s.into not in names]


def _bq_param(bigquery: Any, name: str, value: Any) -> Any:
    if isinstance(value, bool):
        kind = "BOOL"
    elif isinstance(value, (int, np.integer)):
        kind = "INT64"
    elif isinstance(value, (float, np.floating)):
        kind = "FLOAT64"
    elif isinstance(value, str):
        kind = "STRING"
    else:
        raise ConfigError(f"Unsupported query parameter value {value!r}")
    return bigquery.ScalarQueryParameter(name, kind, value)


class BigQueryEngine:
    """Runs the compiled SQL in BigQuery.

    Options come from the connection named by ``features.connection`` (type
    ``bigquery``): ``project``, ``location``, ``scratch_dataset`` (``dataset`` or
    ``project.dataset`` for the temporary main table, required) and
    ``max_bytes_billed``.
    """

    name = "bigquery"

    def __init__(
        self,
        connections: Mapping[str, ConnectionConfig] | None = None,
        connection: str | None = None,
        client: Any = None,
        **_: Any,
    ) -> None:
        if connection is None:
            raise ConfigError("The bigquery engine needs features.connection (a 'bigquery' connection)")
        conn = (connections or {}).get(connection)
        if conn is None:
            raise ConfigError(f"Connection {connection!r} is not defined in connections")
        if conn.type != "bigquery":
            raise ConfigError(f"The bigquery engine needs a 'bigquery' connection, not {conn.type!r}")
        self.options = resolve_options(conn.options)
        if not self.options.get("scratch_dataset"):
            raise ConfigError("The bigquery connection needs scratch_dataset for the temporary main table")
        self._client = client
        self.bytes_processed: int | None = None

    @property
    def client(self) -> Any:
        if self._client is None:
            from caketool.data.bigquery import bigquery_module

            self._client = bigquery_module().Client(
                project=self.options.get("project"), location=self.options.get("location")
            )
        return self._client

    def _refs(self, plan: FeaturePlan, tables: Mapping[str, TableInput]) -> dict[str, str]:
        from caketool.data.bigquery import BigQuerySource

        refs = {}
        for name in _tables_used(plan):
            value = tables.get(name)
            if not isinstance(value, BigQuerySource):
                kind = "a DataFrame" if isinstance(value, pd.DataFrame) else type(value).__name__
                raise ConfigError(
                    f"The bigquery engine runs in BigQuery: table {name!r} must be a bigquery source, not {kind}"
                )
            refs[name] = value.sql_ref()
        return refs

    def compile(
        self, main: pd.DataFrame, plan: FeaturePlan, tables: Mapping[str, TableInput]
    ) -> tuple[CompiledPlan, TimeSpec, str]:
        refs = self._refs(plan, tables)
        scratch = str(self.options["scratch_dataset"])
        project = self.options.get("project") or getattr(self.client, "project", None)
        dataset = scratch if "." in scratch or not project else f"{project}.{scratch}"
        table_id = f"{dataset}.caketool_main_{uuid.uuid4().hex[:12]}"
        refs[MAIN] = DIALECTS["bigquery"].ident(table_id)
        time = time_spec(main, plan)
        return compile_plan(plan, "bigquery", refs, time), time, table_id

    def aggregate(self, main: pd.DataFrame, plan: FeaturePlan, tables: Mapping[str, TableInput]) -> pd.DataFrame:
        from caketool.data.bigquery import bigquery_module

        bigquery = bigquery_module()
        compiled, time, table_id = self.compile(main, plan, tables)
        client = self.client
        params = [_bq_param(bigquery, k, v) for k, v in compiled.params.items()]
        limit = self.options.get("max_bytes_billed")
        load = client.load_table_from_dataframe(
            main_frame(main, plan, compiled.main_columns, time),
            table_id,
            job_config=bigquery.LoadJobConfig(write_disposition="WRITE_TRUNCATE"),
        )
        load.result()
        try:
            table = client.get_table(table_id)
            table.expires = datetime.now(timezone.utc) + timedelta(days=1)
            client.update_table(table, ["expires"])
            dry = client.query(
                compiled.sql,
                job_config=bigquery.QueryJobConfig(query_parameters=params, dry_run=True, use_query_cache=False),
            )
            scanned = int(dry.total_bytes_processed or 0)
            self.bytes_processed = scanned
            logger.info("BigQuery feature query will scan %.1f MB", scanned / 1e6)
            if limit is not None and scanned > int(limit):
                raise ConfigError(
                    f"The feature query would scan {scanned:,} bytes, above max_bytes_billed {int(limit):,}"
                )
            config = bigquery.QueryJobConfig(query_parameters=params)
            if limit is not None:
                config.maximum_bytes_billed = int(limit)
            result = to_frame(client.query(compiled.sql, job_config=config))
        finally:
            client.delete_table(table_id, not_found_ok=True)
        return _result(main, plan, result)
