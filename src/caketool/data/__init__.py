"""Data: quality checks, content fingerprints, schemas and reproducible splits.

- `run_checks` / `check_split`: data quality findings as a `QualityReport`.
- `dataset_fingerprint`: content hash tying a run to its exact data.
- `DataSchema`: inferred from training features, enforced at serving.
- `make_split`: the splitter named in the config (``random``, ``stratified``, ``time``,
  ``group``, ``kfold``); returns a `Split` of row positions with its own fingerprint.
- `load_dataset`, `feature_columns`, `split_xy`: read data and pick feature columns.
"""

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
from .io import feature_columns, load_dataset, load_from_config, role_columns, split_xy
from .schema import ColumnSchema, DataSchema, SchemaIssue, SchemaReport, column_kind
from .splitters import Split, make_split, splitter

__all__ = [
    "DEFAULT_CHECKS",
    "CheckContext",
    "CheckResult",
    "ColumnSchema",
    "DataSchema",
    "QualityReport",
    "SchemaIssue",
    "SchemaReport",
    "Split",
    "array_fingerprint",
    "check",
    "check_split",
    "column_kind",
    "dataset_fingerprint",
    "feature_columns",
    "load_dataset",
    "load_from_config",
    "make_split",
    "role_columns",
    "run_checks",
    "split_xy",
    "splitter",
]
