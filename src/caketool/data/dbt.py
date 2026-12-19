"""dbt source (``[bigquery]`` extra): the BigQuery relation of a dbt model, seed or snapshot.

``table`` names the node (``stg_hn_items``), or a dbt source as ``source_name.table_name``.
The ``manifest`` option is the path of a dbt ``manifest.json``; its relation names follow
the target the project was compiled for (dev, ci or prod), so the same config reads the
right dataset in each environment. The rest of the options and the connection are those
of a ``bigquery`` source.
"""

import json
from pathlib import Path
from typing import Any

from caketool.core.config import ConnectionConfig, SourceConfig
from caketool.core.errors import ConfigError

from .bigquery import BigQuerySource, bigquery_source
from .sources import resolve_options

_NODE_TYPES = {"model", "seed", "snapshot"}


def dbt_relation(manifest: dict[str, Any], name: str) -> str:
    """``project.dataset.table`` of node or source ``name`` in a parsed manifest.

    Raises
    ------
    ConfigError
        If the manifest has no such node, or several.
    """
    if "." in name:
        source_name, table = name.split(".", 1)
        hits = [
            s
            for s in manifest.get("sources", {}).values()
            if s.get("source_name") == source_name and s.get("name") == table
        ]
    else:
        hits = [
            n
            for n in manifest.get("nodes", {}).values()
            if n.get("resource_type") in _NODE_TYPES and n.get("name") == name
        ]
    if not hits:
        raise ConfigError(f"dbt manifest has no model, seed, snapshot or source named {name!r}")
    if len(hits) > 1:
        raise ConfigError(f"dbt manifest has several nodes named {name!r}")
    node = hits[0]
    relation = node.get("relation_name")
    if relation:
        return relation.replace("`", "").replace('"', "")
    parts = [node.get("database"), node.get("schema"), node.get("alias") or node.get("identifier") or node.get("name")]
    if not all(parts):
        raise ConfigError(f"dbt manifest node {name!r} has no relation name")
    return ".".join(parts)


def dbt_source(config: SourceConfig, connection: ConnectionConfig | None = None) -> BigQuerySource:
    """Build a `BigQuerySource` for the dbt node ``config.table``."""
    options = resolve_options(dict(config.options))
    manifest_path = options.pop("manifest", None)
    if not manifest_path:
        raise ConfigError("A dbt source needs the manifest option: the path of a dbt manifest.json")
    try:
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ConfigError(f"Cannot read the dbt manifest {manifest_path}: {e}") from e
    table = dbt_relation(manifest, config.table or "")
    bq = SourceConfig(type="bigquery", table=table, connection=config.connection, options=options)
    return bigquery_source(bq, connection)
