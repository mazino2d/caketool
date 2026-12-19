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
"""

from caketool.core.registry import plugins as _plugins

from .build import FeatureBuild, build_features, get_engine, resolve_tables
from .encoders import FeatureEncoders, WOEColumn
from .engines import FeatureEngine, PandasEngine
from .expr import Expr, evaluate, parse_expr
from .plan import FeaturePlan, build_plan
from .selection import SelectionContext, SelectionResult, select_features, selector

_plugins.register_lazy("engine", "duckdb", "caketool.features.sql_engines:DuckDBEngine")
_plugins.register_lazy("engine", "bigquery", "caketool.features.sql_engines:BigQueryEngine")

__all__ = [
    "Expr",
    "FeatureBuild",
    "FeatureEncoders",
    "FeatureEngine",
    "FeaturePlan",
    "PandasEngine",
    "SelectionContext",
    "SelectionResult",
    "WOEColumn",
    "build_features",
    "build_plan",
    "evaluate",
    "get_engine",
    "parse_expr",
    "resolve_tables",
    "select_features",
    "selector",
]
