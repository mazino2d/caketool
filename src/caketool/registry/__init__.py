"""Model registry: versioned models, aliases (``candidate``/``staging``/``prod``) and
promotion gates.

- `register_run`: turn a finished training run into a new model version (model, schema,
  metrics, lineage to the run).
- `ModelRegistry.promote`: move an alias to a version if it passes a `PromotionGate`
  (metric floor/ceiling, must beat the current holder).
- References: ``name`` (latest), ``name:3`` (version), ``name@prod`` (alias).
- `LocalRegistry` stores everything under ``.caketool``; ``registry.backend: mlflow``
  uses the MLflow Model Registry (`caketool.registry.mlflow.MLflowRegistry`, extra
  ``caketool[mlflow]``). Others plug in through the ``registry`` plugin kind.
"""

from caketool.core.registry import plugins as _plugins  # noqa: E402

from .base import (
    STANDARD_ALIASES,
    ModelRegistry,
    ModelVersion,
    PromotionResult,
    evaluate_gate,
    parse_ref,
)
from .local import LocalRegistry
from .runs import get_registry, register_run

_plugins.register_lazy("registry", "mlflow", "caketool.registry.mlflow:MLflowRegistry")

__all__ = [
    "STANDARD_ALIASES",
    "LocalRegistry",
    "ModelRegistry",
    "ModelVersion",
    "PromotionResult",
    "evaluate_gate",
    "get_registry",
    "parse_ref",
    "register_run",
]
