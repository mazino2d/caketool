"""Feature engineering and selection.

- `build_features`: adds aggregates of related tables (point-in-time when
  ``features.as_of`` is set) and derived columns to a main table, as described by
  `FeaturesConfig`. Built before the split, from data only (never the target).
- `parse_expr` / `evaluate`: the portable expression language used by ``where``,
  ``expr`` and table ``derived`` columns.
- Engines (plugin kind ``engine``): ``pandas`` (reference), ``duckdb`` and ``bigquery``
  (`caketool.features.sql` compiles the plan to SQL; only the feature table comes back).
- `select_features`: selection steps (plugin kind ``selector``) run on training rows
  only: ``missing``, ``constant``, ``correlation``, ``stability``, ``importance``.
- `FeatureEncoders`: target and WOE encoders fitted inside the model, out of fold.
- Feature groups and catalogs (plugin kind ``catalog``): ``local``, ``dbt`` and ``feast``;
  `expand_groups` resolves ``features.groups`` into tables and aggregations.
"""

from caketool.core.registry import plugins as _plugins

from .build import FeatureBuild, build_features, get_engine, resolve_tables
from .catalog import DbtCatalog, FeatureCatalog, LocalCatalog, expand_groups, get_catalog, group_usage, parse_ref
from .dbt_export import DbtModel, export_dbt_model, verify_snapshot
from .dbt_layers import export_dbt_layers
from .encoders import FeatureEncoders, WOEColumn
from .engines import FeatureEngine, PandasEngine
from .expr import Expr, evaluate, parse_expr
from .feast_catalog import FeastCatalog
from .plan import FeaturePlan, build_plan
from .selection import SelectionContext, SelectionResult, select_features, selector

_plugins.register_lazy("engine", "duckdb", "caketool.features.sql_engines:DuckDBEngine")
_plugins.register_lazy("engine", "bigquery", "caketool.features.sql_engines:BigQueryEngine")

__all__ = [
    "DbtCatalog",
    "FeastCatalog",
    "DbtModel",
    "Expr",
    "export_dbt_layers",
    "export_dbt_model",
    "verify_snapshot",
    "FeatureCatalog",
    "FeatureBuild",
    "FeatureEncoders",
    "FeatureEngine",
    "FeaturePlan",
    "LocalCatalog",
    "PandasEngine",
    "SelectionContext",
    "SelectionResult",
    "WOEColumn",
    "build_features",
    "build_plan",
    "evaluate",
    "expand_groups",
    "get_catalog",
    "get_engine",
    "group_usage",
    "parse_expr",
    "parse_ref",
    "resolve_tables",
    "select_features",
    "selector",
]
