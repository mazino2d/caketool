"""Data: quality checks, content fingerprints, schemas and reproducible splits.

- `run_checks` / `check_split`: data quality findings as a `QualityReport`.
- `dataset_fingerprint`: content hash tying a run to its exact data.
- `DataSchema`: inferred from training features, enforced at serving with drift warnings.
  `SchemaReport` contains findings and per-column observed rates (`ColumnStats`).
- `make_split`: the splitter named in the config (``random``, ``stratified``, ``time``,
  ``group``, ``kfold``); returns a `Split` of row positions with its own fingerprint.
- `load_dataset`, `feature_columns`, `split_xy`: read data and pick feature columns.
- `FileSource`, `open_source`, `data_source`: where data lives (local or ``gs://`` CSV/Parquet,
  BigQuery tables and queries; source plugins), described cheaply as a `SourceInfo` and
  read into pandas.
"""

from caketool.core.registry import plugins as _plugins

from .checks import (
    DEFAULT_CHECKS,
    CheckContext,
    CheckResult,
    QualityReport,
    check,
    check_split,
    run_checks,
)
from .fingerprint import array_fingerprint, dataset_fingerprint
from .io import data_source, feature_columns, load_dataset, load_from_config, role_columns, split_xy
from .schema import ColumnSchema, ColumnStats, DataSchema, SchemaIssue, SchemaReport, column_kind
from .sources import FileSource, Source, SourceInfo, open_source, resolve_options
from .splitters import Split, make_split, splitter

_plugins.register_lazy("source", "bigquery", "caketool.data.bigquery:bigquery_source")
_plugins.register_lazy("source", "dbt", "caketool.data.dbt:dbt_source")

__all__ = [
    "DEFAULT_CHECKS",
    "CheckContext",
    "CheckResult",
    "ColumnSchema",
    "ColumnStats",
    "DataSchema",
    "FileSource",
    "QualityReport",
    "SchemaIssue",
    "SchemaReport",
    "Source",
    "SourceInfo",
    "Split",
    "array_fingerprint",
    "check",
    "check_split",
    "column_kind",
    "data_source",
    "dataset_fingerprint",
    "feature_columns",
    "load_dataset",
    "load_from_config",
    "make_split",
    "open_source",
    "resolve_options",
    "role_columns",
    "run_checks",
    "split_xy",
    "splitter",
]
