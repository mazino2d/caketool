"""Feature catalog: where teams publish feature groups and find each other's.

A catalog is a plugin of kind ``catalog``:

- ``local`` (default): one YAML file per group version, ``<uri>/<group>/v<version>.yaml``,
  in a directory or an fsspec URL such as ``gs://bucket/features``.
- ``dbt``: groups defined in ``meta.caketool`` of dbt models, read from a dbt
  ``manifest.json``. Read-only. Tables whose source is ``{type: dbt, table: <model>}``
  resolve to the model's BigQuery relation through the same manifest.
- ``feast``: groups as Feast feature views in a Feast registry (``feast`` extra), see
  `caketool.features.feast_catalog`.

`expand_groups` turns the ``groups`` of a `FeaturesConfig` into plain tables,
aggregations and derived features, so engines never see groups.
"""

import json
from abc import ABC, abstractmethod
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml

from caketool.core.config import CatalogConfig, FeatureGroup, FeaturesConfig
from caketool.core.errors import ConfigError
from caketool.core.registry import plugins

from .plan import clean_name

DEFAULT_URI = ".caketool/features"


def parse_ref(ref: str) -> tuple[str, int | None]:
    """``"hn.activity:2"`` → ``("hn.activity", 2)``; ``"hn.activity"`` → ``("hn.activity", None)``."""
    name, _, version = ref.partition(":")
    if version and not version.isdigit():
        raise ConfigError(f"Feature group reference {ref!r} is not 'name' or 'name:version'")
    return name, int(version) if version else None


class FeatureCatalog(ABC):
    """Where feature groups are published and read."""

    @abstractmethod
    def list(self) -> list[FeatureGroup]:
        """Every published version of every group, sorted by name then version."""

    def get(self, name: str, version: int | None = None) -> FeatureGroup:
        """A group version, or its latest version if ``version`` is ``None``.

        Raises
        ------
        ConfigError
            If the group or the version is not in the catalog.
        """
        versions = [g for g in self.list() if g.name == name]
        if not versions:
            raise ConfigError(f"Feature group {name!r} is not in the catalog")
        if version is None:
            return max(versions, key=lambda g: g.version)
        for g in versions:
            if g.version == version:
                return g
        known = ", ".join(str(g.version) for g in versions)
        raise ConfigError(f"Feature group {name!r} has no version {version} (versions: {known})")

    def publish(self, group: FeatureGroup) -> FeatureGroup:
        """Publish ``group``; republishing an identical version is a no-op.

        Raises
        ------
        ConfigError
            If the catalog is read-only, or the version exists with another definition.
        """
        raise ConfigError(f"The {type(self).__name__} catalog is read-only")


class LocalCatalog(FeatureCatalog):
    """YAML files ``<uri>/<group>/v<version>.yaml`` in a directory or an fsspec URL."""

    def __init__(self, uri: str | None = None, **storage_options: Any) -> None:
        self.uri = (uri or DEFAULT_URI).rstrip("/")
        self.storage_options = storage_options

    def _fs(self) -> tuple[Any, str]:
        if "://" not in self.uri:
            return None, self.uri
        import fsspec

        return fsspec.core.url_to_fs(self.uri, **self.storage_options)

    def _paths(self) -> Iterable[str]:
        fs, root = self._fs()
        if fs is None:
            yield from (str(p) for p in sorted(Path(root).glob("*/v*.yaml")))
        else:
            yield from sorted(fs.glob(f"{root}/*/v*.yaml"))

    def _read(self, path: str) -> str:
        fs, _ = self._fs()
        if fs is None:
            return Path(path).read_text(encoding="utf-8")
        with fs.open(path, "r", encoding="utf-8") as f:
            return f.read()

    def list(self) -> list[FeatureGroup]:
        groups = []
        for path in self._paths():
            try:
                groups.append(FeatureGroup.model_validate(yaml.safe_load(self._read(path))))
            except Exception as e:
                raise ConfigError(f"Invalid feature group file {path}: {e}") from e
        return sorted(groups, key=lambda g: (g.name, g.version))

    def publish(self, group: FeatureGroup) -> FeatureGroup:
        try:
            existing = self.get(group.name, group.version)
        except ConfigError:
            existing = None
        if existing is not None:
            if existing.hash != group.hash:
                raise ConfigError(
                    f"{group.ref} is already published with another definition; published versions "
                    f"never change, so publish it as version {self.get(group.name).version + 1}"
                )
            return existing
        text = yaml.safe_dump(group.model_dump(mode="json", exclude_defaults=True), sort_keys=False)
        fs, root = self._fs()
        path = f"{root}/{group.name}/v{group.version}.yaml"
        if fs is None:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_text(text, encoding="utf-8")
        else:
            with fs.open(path, "w", encoding="utf-8") as f:
                f.write(text)
        return group


def bind_dbt_sources(group: FeatureGroup, manifest: str | None, connection: str | None) -> FeatureGroup:
    """Point the group's dbt table sources at ``manifest`` and ``connection`` where they set none."""
    if manifest is None and connection is None:
        return group
    tables = {}
    for name, table in group.tables.items():
        source = table.source
        if source.type == "dbt":
            update: dict[str, Any] = {}
            if manifest is not None and "manifest" not in source.options:
                update["options"] = {**source.options, "manifest": manifest}
            if source.connection is None and connection is not None:
                update["connection"] = connection
            source = source.model_copy(update=update)
        tables[name] = table.model_copy(update={"source": source})
    return group.model_copy(update={"tables": tables})


class DbtCatalog(FeatureCatalog):
    """Groups from ``meta.caketool`` of the models in a dbt ``manifest.json`` (``uri``).

    ``options``: ``connection`` sets the connection of dbt table sources that have none.
    """

    def __init__(self, uri: str | None = None, connection: str | None = None) -> None:
        if not uri:
            raise ConfigError("The dbt catalog needs uri: the path of a dbt manifest.json")
        self.uri = uri
        self.connection = connection

    def list(self) -> list[FeatureGroup]:
        try:
            manifest = json.loads(Path(self.uri).read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise ConfigError(f"Cannot read the dbt manifest {self.uri}: {e}") from e
        groups = []
        for node_id, node in manifest.get("nodes", {}).items():
            meta = (node.get("config") or {}).get("meta") or node.get("meta") or {}
            data = meta.get("caketool")
            if not data:
                continue
            try:
                group = FeatureGroup.model_validate(data)
            except Exception as e:
                raise ConfigError(f"Invalid meta.caketool in {node_id}: {e}") from e
            groups.append(self._with_manifest(group))
        return sorted(groups, key=lambda g: (g.name, g.version))

    def _with_manifest(self, group: FeatureGroup) -> FeatureGroup:
        return bind_dbt_sources(group, self.uri, self.connection)


plugins.register("catalog", "local", LocalCatalog)
plugins.register("catalog", "dbt", DbtCatalog)


def get_catalog(config: CatalogConfig | None = None) -> FeatureCatalog:
    """Build the catalog plugin named by ``config.backend`` (default: local)."""
    config = config or CatalogConfig()
    return plugins.get("catalog", config.backend)(uri=config.uri, **config.options)


def expand_groups(
    config: FeaturesConfig, catalog: FeatureCatalog | None = None
) -> tuple[FeaturesConfig, list[FeatureGroup]]:
    """Replace ``config.groups`` with the groups' tables, aggregations and derived features.

    Group tables are renamed ``{group}__{table}``; aggregations into the main table join
    on the group's ``entity`` unless they or their table set ``on``; aggregation columns
    default to the prefix ``{group}_{table}``. Group features come first, then the
    experiment's own.

    Raises
    ------
    ConfigError
        If a group is missing, listed twice, or its tables collide with configured ones.
    """
    if not config.groups:
        return config, []
    catalog = catalog or get_catalog(config.catalog)
    tables: dict[str, Any] = {}
    aggregations: list[Any] = []
    derived: list[Any] = []
    groups: list[FeatureGroup] = []
    for ref in config.groups:
        group = catalog.get(*parse_ref(ref))
        if any(g.name == group.name for g in groups):
            raise ConfigError(f"Feature group {group.name!r} is listed twice in features.groups")
        groups.append(group)
        slug = clean_name(group.name)
        names = {t: f"{slug}__{t}" for t in group.tables}
        for t, table in group.tables.items():
            tables[names[t]] = table.model_dump()
        for agg in group.aggregations:
            data = agg.model_dump()
            data["table"] = names[agg.table]
            data["prefix"] = agg.prefix or f"{slug}_{clean_name(agg.table)}"
            if agg.into is not None:
                data["into"] = names[agg.into]
            elif agg.on is None and group.tables[agg.table].on is None:
                data["on"] = group.entity
            aggregations.append(data)
        derived += [d.model_dump() for d in group.derived]
    clash = sorted(set(tables) & set(config.tables))
    if clash:
        raise ConfigError(f"features.tables {clash} collide with feature group tables")
    data = config.model_dump()
    data.update(
        tables={**tables, **data["tables"]},
        aggregations=aggregations + data["aggregations"],
        derived=derived + data["derived"],
        groups=[],
        catalog=None,
    )
    try:
        return FeaturesConfig.model_validate(data), groups
    except Exception as e:
        raise ConfigError(f"features with groups {config.groups}: {e}") from e


def group_usage(tracker: Any, name: str, limit: int | None = None) -> list[dict[str, Any]]:
    """Runs whose features used group ``name``: run id, experiment, version, metrics."""
    rows = []
    for run in tracker.search_runs(limit=limit):
        refs = run.params.get("features.groups") or []
        for ref in refs if isinstance(refs, list) else []:
            group, version = parse_ref(ref)
            if group == name:
                rows.append(
                    {
                        "run_id": run.run_id,
                        "experiment": run.experiment,
                        "version": version,
                        "started": run.start_time,
                        "metrics": dict(run.metrics),
                    }
                )
    return rows
