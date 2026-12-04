"""Plugin registry: every extension point (model, tracker, splitter, check, drift metric…)
is looked up by ``kind`` and ``name``.

Built-in plugins that need an optional extra register a *lazy* import path, so the extra
is imported only when the plugin is used. Third-party packages add plugins through the
``caketool.plugins`` entry-point group, named ``"<kind>.<name>"``::

    [project.entry-points."caketool.plugins"]
    "model.catboost" = "my_pkg.adapters:CatBoostAdapter"
"""

from collections.abc import Callable
from importlib.metadata import entry_points
from typing import Any, TypeVar

from .deps import import_object, install_hint
from .errors import PluginError

T = TypeVar("T")

ENTRY_POINT_GROUP = "caketool.plugins"


class _Lazy:
    __slots__ = ("path",)

    def __init__(self, path: str) -> None:
        self.path = path


class PluginRegistry:
    """Maps ``(kind, name)`` to an object, a class or a factory.

    Parameters
    ----------
    entry_point_group : str or None
        Entry-point group to load third-party plugins from, on first lookup. ``None``
        disables entry points (useful in tests).
    """

    def __init__(self, entry_point_group: str | None = ENTRY_POINT_GROUP) -> None:
        self._entries: dict[str, dict[str, Any]] = {}
        self._group = entry_point_group
        self._entry_points_loaded = entry_point_group is None

    def register(self, kind: str, name: str, obj: Any = None, *, override: bool = False) -> Any:
        """Register ``obj`` as ``kind``/``name``; without ``obj``, return a decorator.

        Raises
        ------
        PluginError
            If the name is taken and ``override`` is false.

        Examples
        --------
        >>> registry = PluginRegistry(entry_point_group=None)
        >>> @registry.register("tracker", "noop")
        ... class NoopTracker: ...
        """
        if obj is None:

            def decorator(target: T) -> T:
                self._put(kind, name, target, override)
                return target

            return decorator
        self._put(kind, name, obj, override)
        return obj

    def register_lazy(self, kind: str, name: str, path: str, *, override: bool = False) -> None:
        """Register an import path (``"pkg.module:Name"``) resolved on first `get`."""
        self._put(kind, name, _Lazy(path), override)

    def _put(self, kind: str, name: str, value: Any, override: bool) -> None:
        bucket = self._entries.setdefault(kind, {})
        if name in bucket and not override:
            raise PluginError(f"{kind} plugin {name!r} is already registered")
        bucket[name] = value

    def get(self, kind: str, name: str) -> Any:
        """Return the plugin registered as ``kind``/``name``, importing it if lazy.

        Raises
        ------
        PluginError
            If no such plugin is registered or its import fails for a reason other than a
            missing optional dependency.
        ImportError
            If the plugin needs an optional extra that is not installed.
        """
        self._load_entry_points()
        bucket = self._entries.get(kind, {})
        if name not in bucket:
            known = ", ".join(sorted(bucket)) or "none"
            raise PluginError(f"Unknown {kind} plugin {name!r}. Registered: {known}")
        value = bucket[name]
        if isinstance(value, _Lazy):
            try:
                value = import_object(value.path)
            except ModuleNotFoundError as e:
                if e.name and install_hint(e.name).startswith("caketool["):
                    raise ImportError(
                        f"{kind} plugin {name!r} needs {e.name!r}. Install with: pip install '{install_hint(e.name)}'"
                    ) from e
                raise PluginError(f"Cannot load {kind} plugin {name!r} from {value.path!r}: {e}") from e
            except (ImportError, AttributeError) as e:
                raise PluginError(f"Cannot load {kind} plugin {name!r} from {value.path!r}: {e}") from e
            bucket[name] = value
        return value

    def names(self, kind: str) -> list[str]:
        """Sorted names registered under ``kind``."""
        self._load_entry_points()
        return sorted(self._entries.get(kind, {}))

    def kinds(self) -> list[str]:
        """Sorted plugin kinds that have at least one entry."""
        self._load_entry_points()
        return sorted(k for k, v in self._entries.items() if v)

    def _load_entry_points(self) -> None:
        if self._entry_points_loaded:
            return
        self._entry_points_loaded = True
        for ep in entry_points(group=self._group):
            kind, sep, name = ep.name.partition(".")
            if not sep or not name:
                raise PluginError(f"Entry point {ep.name!r} in {self._group!r} must be named '<kind>.<name>'")
            self._put(kind, name, _Lazy(ep.value), override=False)


plugins = PluginRegistry()
"""The process-wide registry used by caketool."""


def register(kind: str, name: str, obj: Any = None, *, override: bool = False) -> Any:
    """Register on the global registry. See `PluginRegistry.register`."""
    return plugins.register(kind, name, obj, override=override)


def get_plugin(kind: str, name: str) -> Any:
    """Look up on the global registry. See `PluginRegistry.get`."""
    return plugins.get(kind, name)


def list_plugins(kind: str) -> list[str]:
    """Names registered under ``kind`` on the global registry."""
    return plugins.names(kind)


def build_plugin(kind: str, name: str, **kwargs: Any) -> Any:
    """Look up ``kind``/``name`` and call it with ``kwargs`` (class or factory)."""
    factory: Callable[..., Any] = get_plugin(kind, name)
    return factory(**kwargs)
