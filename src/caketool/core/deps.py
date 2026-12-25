"""Optional-dependency helpers: dynamic imports and install hints for extras."""

import functools
import importlib
import importlib.util
import sys
from collections.abc import Callable
from typing import Any, TypeVar

F = TypeVar("F", bound=Callable[..., Any])

# pip install target for optional modules, keyed by module path prefix.
_INSTALL_HINTS = {
    "xgboost": "caketool[xgboost]",
    "lightgbm": "caketool[lightgbm]",
    "optuna": "caketool[optuna]",
    "mlflow": "caketool[mlflow]",
    "wandb": "caketool[wandb]",
    "google.cloud.aiplatform": "caketool[vertex]",
    "fastapi": "caketool[serve]",
    "uvicorn": "caketool[serve]",
    "httpx": "caketool[serve]",
    "pyarrow": "caketool[parquet]",
    "fsspec": "caketool[gcs]",
    "gcsfs": "caketool[gcs]",
    "duckdb": "caketool[duckdb]",
    "google.cloud.bigquery": "caketool[bigquery]",
    "db_dtypes": "caketool[bigquery]",
}


def import_object(path: str) -> Any:
    """Import and return an object from a dotted path.

    Accepts ``"package.module.Name"`` or ``"package.module:Name"``. Without ``:``, the
    longest importable module prefix is used and the rest is resolved as attributes, so
    ``"sklearn.linear_model.LogisticRegression"`` works.

    Raises
    ------
    ImportError
        If no module prefix can be imported, or a dependency of the module is missing.
    AttributeError
        If the module does not define the attribute.
    """
    if ":" in path:
        module_path, _, attrs = path.partition(":")
        obj: Any = importlib.import_module(module_path)
        for attr in attrs.split("."):
            obj = getattr(obj, attr)
        return obj

    parts = path.split(".")
    for i in range(len(parts), 0, -1):
        module_path = ".".join(parts[:i])
        try:
            obj = importlib.import_module(module_path)
        except ModuleNotFoundError as e:
            # A missing dependency inside the module must surface, not be mistaken for an attribute path.
            if e.name is None or not module_path.startswith(e.name):
                raise
            continue
        for attr in parts[i:]:
            obj = getattr(obj, attr)
        return obj
    raise ImportError(f"Cannot import {path!r}")


def is_installed(module: str) -> bool:
    """Return ``True`` if the full dotted ``module`` path can be imported."""
    if sys.modules.get(module) is not None:
        return True
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def install_hint(module: str) -> str:
    """Return the ``pip install`` target for ``module``."""
    for prefix, hint in _INSTALL_HINTS.items():
        if module == prefix or module.startswith(prefix + "."):
            return hint
    return module.split(".")[0]


def check_dependencies(*modules: str) -> None:
    """Raise `ImportError` naming the extra to install if any of ``modules`` is missing."""
    missing = [m for m in modules if not is_installed(m)]
    if missing:
        hints = list(dict.fromkeys(install_hint(m) for m in missing))
        targets = " ".join(repr(h) if "[" in h else h for h in hints)
        raise ImportError(f"Missing optional dependencies: {', '.join(missing)}. Install with: pip install {targets}")


def require_dependencies(*modules: str) -> Callable[[F], F]:
    """Decorator: check ``modules`` are importable before calling the function.

    Examples
    --------
    >>> @require_dependencies("mlflow")
    ... def start():
    ...     import mlflow
    """

    def decorator(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            check_dependencies(*modules)
            return func(*args, **kwargs)

        return wrapper  # type: ignore[return-value]

    return decorator
