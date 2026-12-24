"""Feast catalog: feature groups published as Feast feature views in a Feast registry.

Each group version becomes:

- an ``Entity`` named after the group's ``entity`` (join key of the same name);
- a ``BigQuerySource`` on the group's dbt features table, named like the dbt model,
  ``<group>_v<N>``. Feast needs a TIMESTAMP event column and the table's
  ``snapshot_date`` is a DATE, so the source is a query adding
  ``snapshot_ts = TIMESTAMP(snapshot_date)``;
- a ``FeatureView`` of the same name with one ``Field`` per feature, ``ttl`` one day
  (a snapshot holds the features as of 00:00 of its date), the group's ``owner`` and
  ``description``, and tags ``caketool.version``, ``caketool.hash`` and
  ``caketool.group`` (the definition as JSON).

caketool is the only writer: `FeastCatalog.list` refuses a view whose definition no
longer matches its ``caketool.hash`` tag. Feast reads the same registry, so published
groups are visible to ``feast`` tools and ``FeatureStore.get_historical_features``.

Needs the ``feast`` extra (Python 3.11+).
"""

from __future__ import annotations

import json
from datetime import timedelta
from typing import Any

from caketool.core.config import FeatureGroup
from caketool.core.errors import ConfigError
from caketool.core.registry import plugins

from .catalog import FeatureCatalog, bind_dbt_sources
from .plan import build_plan

SNAPSHOT = "snapshot_date"
EVENT_TS = "snapshot_ts"
TAG_TABLE = "caketool.table"
TAG_GROUP = "caketool.group"
TAG_HASH = "caketool.hash"
TAG_VERSION = "caketool.version"
INT_FUNCS = frozenset({"count", "nunique"})
ENTITY_TYPES = {"string": "STRING", "int64": "INT64"}


def feast_module() -> Any:
    try:
        import feast
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ConfigError("The feast catalog needs the feast extra: pip install 'caketool[feast]'") from e
    return feast


def view_name(group: FeatureGroup) -> str:
    """The feature view (and dbt model) of ``group``: ``<group>_v<N>``."""
    from .dbt_export import model_name

    return model_name(group)


def group_features(group: FeatureGroup) -> list[tuple[str, str]]:
    """``(feature, "int" | "float")`` for every feature column of the group's dbt model."""
    from caketool.core.config import FeaturesConfig

    from .catalog import expand_groups
    from .dbt_export import _OneGroup

    config, _ = expand_groups(FeaturesConfig(as_of={"column": SNAPSHOT}, groups=[group.ref]), _OneGroup(group))
    plan = build_plan(config)
    kinds = {r["name"]: "int" if r.get("func") in INT_FUNCS else "float" for r in plan.describe()}
    return [(name, kinds.get(name, "float")) for name in plan.output_names]


def _stored(group: FeatureGroup) -> str:
    """The definition kept in the registry, without where tables live in one environment."""
    data = group.model_dump(mode="json", exclude_defaults=True)
    data["version"] = group.version
    for table in data["tables"].values():
        source = table.get("source", {})
        source.pop("connection", None)
        source.get("options", {}).pop("manifest", None)
        if "options" in source and not source["options"]:
            source.pop("options")
    return json.dumps(data, sort_keys=True, separators=(",", ":"))


class FeastCatalog(FeatureCatalog):
    """Feature groups as feature views in the Feast registry at ``uri``.

    Parameters
    ----------
    uri : str
        Registry path: ``gs://bucket/registry.db`` or a local file.
    project : str
        Feast project (default ``caketool``).
    table : str, optional
        BigQuery table of a group's features, with ``{model}`` for the dbt model name,
        for example ``my-project.features.{model}``. Needed to publish.
    entity_type : {"string", "int64"}
        Type of the groups' entity columns (default ``string``). Declared so Feast never
        has to query the warehouse to infer it.
    manifest, connection : str, optional
        Bind the groups' dbt table sources, as the dbt catalog does, so experiments can
        build features from groups read here.
    offline_store : dict, optional
        Feast offline store settings, for ``get_historical_features``. Default
        ``{"type": "bigquery", "project_id": <the project of table>}``; set ``location``
        and ``dataset`` (where Feast creates temporary tables, default ``feast``) as needed.
    """

    def __init__(
        self,
        uri: str | None = None,
        project: str = "caketool",
        table: str | None = None,
        entity_type: str = "string",
        manifest: str | None = None,
        connection: str | None = None,
        offline_store: dict[str, Any] | None = None,
    ) -> None:
        if not uri:
            raise ConfigError("The feast catalog needs uri: the registry path, such as gs://bucket/registry.db")
        self.uri = uri
        self.project = project
        self.table = table
        if entity_type not in ENTITY_TYPES:
            raise ConfigError(
                f"The feast catalog's entity_type must be one of {sorted(ENTITY_TYPES)}, not {entity_type!r}"
            )
        self.entity_type = entity_type
        self.manifest = manifest
        self.connection = connection
        if offline_store is None:
            # Never fall back to the default project of the machine's credentials.
            project_id = table.split(".")[0] if table and table.count(".") == 2 else None
            offline_store = {"type": "bigquery", **({"project_id": project_id} if project_id else {})}
        self.offline_store = offline_store
        self._store: Any = None

    @property
    def store(self) -> Any:
        """The ``feast.FeatureStore`` on this registry (no online store)."""
        if self._store is None:
            feast = feast_module()
            from feast.repo_config import RepoConfig

            config = RepoConfig(
                project=self.project,
                provider="local",
                registry={"registry_type": "file", "path": self.uri, "cache_ttl_seconds": 0},
                offline_store=self.offline_store,
                online_store={"type": "sqlite", "path": ":memory:"},
                entity_key_serialization_version=3,
            )
            self._store = feast.FeatureStore(config=config)
        return self._store

    def _views(self) -> list[Any]:
        try:
            return [v for v in self.store.list_feature_views() if TAG_GROUP in (v.tags or {})]
        except FileNotFoundError:
            return []

    def list(self) -> list[FeatureGroup]:
        groups = []
        for view in self._views():
            try:
                group = FeatureGroup.model_validate(json.loads(view.tags[TAG_GROUP]))
            except Exception as e:
                raise ConfigError(f"Invalid {TAG_GROUP} tag on feature view {view.name}: {e}") from e
            if group.hash != view.tags.get(TAG_HASH):
                raise ConfigError(
                    f"Feature view {view.name} does not match its {TAG_HASH} tag: it was changed outside "
                    "caketool; publish the group again from its definition"
                )
            groups.append(bind_dbt_sources(group, self.manifest, self.connection))
        return sorted(groups, key=lambda g: (g.name, g.version))

    def objects(self, group: FeatureGroup) -> list[Any]:
        """The Feast ``Entity``, ``BigQuerySource`` and ``FeatureView`` of ``group``."""
        if not self.table or "{model}" not in self.table:
            raise ConfigError(
                "Publishing to the feast catalog needs the table option: the BigQuery table of a group's "
                "features with {model} for the dbt model, such as my-project.features.{model}"
            )
        feast = feast_module()
        from feast.types import Float64, Int64

        name = view_name(group)
        entity = feast.Entity(
            name=group.entity,
            join_keys=[group.entity],
            value_type=getattr(feast.ValueType, ENTITY_TYPES[self.entity_type]),
        )
        table = self.table.format(model=name)
        source = feast.BigQuerySource(
            name=name,
            query=f"SELECT *, TIMESTAMP({SNAPSHOT}) AS {EVENT_TS} FROM `{table}`",
            timestamp_field=EVENT_TS,
            owner=group.owner or "",
        )
        types = {"int": Int64, "float": Float64}
        view = feast.FeatureView(
            name=name,
            entities=[entity],
            schema=[feast.Field(name=f, dtype=types[kind]) for f, kind in group_features(group)],
            source=source,
            ttl=timedelta(days=1),
            online=False,
            owner=group.owner or "",
            description=(group.description or "").strip(),
            tags={TAG_VERSION: str(group.version), TAG_HASH: group.hash, TAG_TABLE: table, TAG_GROUP: _stored(group)},
        )
        return [entity, source, view]

    def publish(self, group: FeatureGroup) -> FeatureGroup:
        """Publish ``group``; republishing an identical version re-applies its Feast objects."""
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
            # Same definition: apply again so the Feast objects follow this caketool version
            # and the table option, keeping the published owner and description.
            self.store.apply(self.objects(existing))
            return existing
        self.store.apply(self.objects(group))
        return group

    def feature_refs(self, group: FeatureGroup) -> list[str]:
        """``view:feature`` references of ``group`` for ``store.get_historical_features``."""
        name = view_name(group)
        return [f"{name}:{f}" for f, _ in group_features(group)]


plugins.register("catalog", "feast", FeastCatalog)
