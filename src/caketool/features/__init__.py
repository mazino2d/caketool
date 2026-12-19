"""Feature engineering and selection.

- `build_features`: adds aggregates of related tables (point-in-time when
  ``features.as_of`` is set) and derived columns to a main table, as described by
  `FeaturesConfig`. Built before the split, from data only (never the target).
- `parse_expr` / `evaluate`: the portable expression language used by ``where``,
  ``expr`` and table ``derived`` columns.
- Engines (plugin kind ``engine``): ``pandas`` (reference).
- `select_features`: selection steps (plugin kind ``selector``) run on training rows
  only: ``missing``, ``constant``, ``correlation``, ``stability``.
"""

from .build import FeatureBuild, build_features, get_engine, resolve_tables
from .engines import FeatureEngine, PandasEngine
from .expr import Expr, evaluate, parse_expr
from .plan import FeaturePlan, build_plan
from .selection import SelectionContext, SelectionResult, select_features, selector

__all__ = [
    "Expr",
    "FeatureBuild",
    "FeatureEngine",
    "FeaturePlan",
    "PandasEngine",
    "SelectionContext",
    "SelectionResult",
    "build_features",
    "build_plan",
    "evaluate",
    "get_engine",
    "parse_expr",
    "resolve_tables",
    "select_features",
    "selector",
]
