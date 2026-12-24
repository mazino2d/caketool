"""BigQuery source (``[bigquery]`` extra): a table or a query, through a ``bigquery``
connection (``project``, ``location``, ``max_bytes_billed``). Credentials come from
Application Default Credentials, never from the config.

``describe()`` reads table metadata (last modified time, rows, bytes) or hashes the
query text, without scanning data. ``read()`` downloads the table or the query result;
the ``bigquery`` feature engine instead runs its SQL against the source in place.
"""

import hashlib
import importlib
from typing import Any

import pandas as pd

from caketool.core.config import ConnectionConfig, SourceConfig
from caketool.core.deps import check_dependencies
from caketool.core.errors import ConfigError

from .sources import SourceInfo, _fingerprint, resolve_options


def to_frame(result: Any) -> pd.DataFrame:
    """``result.to_dataframe()`` for a query job or rows, falling back to the REST API.

    With ``google-cloud-bigquery-storage`` installed (Feast and other packages pull it in)
    the client downloads through the Storage Read API, which needs
    ``bigquery.readsessions.create``; when that is denied, download again over REST
    (the query is not run again).
    """
    try:
        return result.to_dataframe()
    except Exception as e:
        if "readsessions" not in str(e):
            raise
        return result.to_dataframe(create_bqstorage_client=False)


def bigquery_module() -> Any:
    """The ``google.cloud.bigquery`` module, with an install hint if it is missing."""
    check_dependencies("google.cloud.bigquery")
    return importlib.import_module("google.cloud.bigquery")


class BigQuerySource:
    """A BigQuery table (``project.dataset.table``) or a ``query``."""

    def __init__(
        self,
        table: str | None = None,
        query: str | None = None,
        project: str | None = None,
        location: str | None = None,
        max_bytes_billed: int | None = None,
        client: Any = None,
    ) -> None:
        if (table is None) == (query is None):
            raise ConfigError("A bigquery source needs exactly one of table or query")
        self.table = table
        self.query = query
        self.project = project
        self.location = location
        self.max_bytes_billed = max_bytes_billed
        self._client = client

    @property
    def client(self) -> Any:
        if self._client is None:
            self._client = bigquery_module().Client(project=self.project, location=self.location)
        return self._client

    def sql_ref(self) -> str:
        """``FROM`` item for this source in BigQuery SQL."""
        from caketool.features.sql import DIALECTS

        if self.table is not None:
            return DIALECTS["bigquery"].ident(self.table)
        return f"({self.query})"

    def _query_sha(self) -> str:
        return hashlib.sha256((self.query or "").encode("utf-8")).hexdigest()

    def describe(self) -> SourceInfo:
        if self.table is not None:
            t = self.client.get_table(self.table)
            version = {
                "modified": str(getattr(t, "modified", None)),
                "num_rows": getattr(t, "num_rows", None),
                "num_bytes": getattr(t, "num_bytes", None),
            }
            location = self.table
        else:
            version = {"query_sha256": self._query_sha()}
            location = f"query:{self._query_sha()[:12]}"
        return SourceInfo(type="bigquery", location=location, version=version, fingerprint=_fingerprint(version))

    def read(self) -> pd.DataFrame:
        if self.table is not None:
            kind = getattr(self.client.get_table(self.table), "table_type", "TABLE")
            if kind in (None, "TABLE", "EXTERNAL", "SNAPSHOT"):
                return to_frame(self.client.list_rows(self.table))
            # views (dbt staging models) cannot be listed: query them
            return self._query(f"SELECT * FROM {self.sql_ref()}")
        assert self.query is not None
        return self._query(self.query)

    def _query(self, sql: str) -> pd.DataFrame:
        bigquery = bigquery_module()
        dry = self.client.query(sql, job_config=bigquery.QueryJobConfig(dry_run=True, use_query_cache=False))
        scanned = int(dry.total_bytes_processed or 0)
        if self.max_bytes_billed is not None and scanned > int(self.max_bytes_billed):
            raise ConfigError(
                f"The source query would scan {scanned:,} bytes, above max_bytes_billed {int(self.max_bytes_billed):,}"
            )
        config = bigquery.QueryJobConfig()
        if self.max_bytes_billed is not None:
            config.maximum_bytes_billed = int(self.max_bytes_billed)
        return to_frame(self.client.query(sql, job_config=config))


def bigquery_source(config: SourceConfig, connection: ConnectionConfig | None = None) -> BigQuerySource:
    """Build a `BigQuerySource`; the connection (optional) must be of type ``bigquery``."""
    options: dict[str, Any] = {}
    if connection is not None:
        if connection.type != "bigquery":
            raise ConfigError(f"A bigquery source needs a 'bigquery' connection, not {connection.type!r}")
        options.update(connection.options)
    options.update(config.options)
    options = resolve_options(options)
    known = {"project", "location", "max_bytes_billed"}
    unknown = sorted(set(options) - known - {"scratch_dataset"})
    if unknown:
        raise ConfigError(f"Unknown bigquery options: {unknown}")
    return BigQuerySource(
        table=config.table,
        query=config.query,
        **{k: v for k, v in options.items() if k in known},
    )
