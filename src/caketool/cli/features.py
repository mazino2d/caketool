"""Feature catalog commands: ``features list/show/publish/usage``."""

from pathlib import Path
from typing import Annotated, Any

import typer
import yaml

from .app import UriOption, app, cli_errors

features_app = typer.Typer(help="Browse and publish feature groups.", no_args_is_help=True)
app.add_typer(features_app, name="features")

BackendOption = Annotated[str, typer.Option("--backend", help="Catalog backend: local or dbt.")]
CatalogOption = Annotated[
    str | None,
    typer.Option("--catalog", help="Catalog location: a directory or URL (local), a manifest.json (dbt)."),
]
ConfigOption = Annotated[
    Path | None, typer.Option("--config", "-c", help="Use the catalog of this experiment config's features.")
]


def _catalog(backend: str, catalog: str | None, config: Path | None) -> Any:
    from caketool.core.config import CatalogConfig, load_config
    from caketool.features.catalog import get_catalog

    if config is not None:
        cfg = load_config(config)
        return get_catalog(cfg.features.catalog if cfg.features is not None else None)
    return get_catalog(CatalogConfig(backend=backend, uri=catalog))


@features_app.command("list")
@cli_errors
def features_list(backend: BackendOption = "local", catalog: CatalogOption = None, config: ConfigOption = None) -> None:
    """List feature groups: latest version, owner, entity and feature count."""
    from caketool.core.config import FeaturesConfig
    from caketool.features.catalog import expand_groups
    from caketool.features.plan import build_plan

    cat = _catalog(backend, catalog, config)
    groups = cat.list()
    if not groups:
        typer.echo("(none)")
        return
    latest: dict[str, Any] = {}
    for g in groups:
        latest[g.name] = g
    for g in latest.values():
        features, _ = expand_groups(FeaturesConfig(as_of={"value": 0}, groups=[g.ref]), cat)
        count = len(build_plan(features).output_names)
        typer.echo(f"{g.ref:<32} entity={g.entity:<16} features={count:<5} owner={g.owner or '-'}")
        if g.description:
            typer.echo(f"    {g.description}")


@features_app.command("show")
@cli_errors
def features_show(
    ref: Annotated[str, typer.Argument(help="Group as name or name:version.")],
    backend: BackendOption = "local",
    catalog: CatalogOption = None,
    config: ConfigOption = None,
) -> None:
    """Show a group's definition, hash and the features it adds."""
    from caketool.core.config import FeaturesConfig
    from caketool.features.catalog import expand_groups, parse_ref
    from caketool.features.plan import build_plan

    cat = _catalog(backend, catalog, config)
    group = cat.get(*parse_ref(ref))
    typer.echo(f"# {group.ref}  hash={group.hash[:12]}")
    typer.echo(yaml.safe_dump(group.model_dump(mode="json", exclude_defaults=True), sort_keys=False).rstrip())
    features, _ = expand_groups(FeaturesConfig(as_of={"value": 0}, groups=[group.ref]), cat)
    typer.echo("# features")
    for row in build_plan(features).describe():
        typer.echo(f"  {row['name']}")


@features_app.command("publish")
@cli_errors
def features_publish(
    path: Annotated[Path, typer.Argument(help="YAML file with one feature group.")],
    catalog: CatalogOption = None,
) -> None:
    """Publish a feature group to a local catalog (a published version never changes)."""
    from caketool.core.config import CatalogConfig, FeatureGroup
    from caketool.features.catalog import get_catalog

    group = FeatureGroup.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    published = get_catalog(CatalogConfig(uri=catalog)).publish(group)
    typer.echo(f"published {published.ref}  hash={published.hash[:12]}")


@features_app.command("usage")
@cli_errors
def features_usage(
    name: Annotated[str, typer.Argument(help="Group name.")],
    metric: Annotated[str | None, typer.Option("--metric", "-m", help="Metric to show.")] = None,
    uri: UriOption = ".caketool",
) -> None:
    """Runs that used a feature group, most recent first."""
    from caketool.features.catalog import group_usage
    from caketool.tracking import LocalTracker

    rows = group_usage(LocalTracker(uri), name)
    if not rows:
        typer.echo("(none)")
        return
    for r in rows:
        value = r["metrics"].get(metric) if metric else None
        extra = f"  {metric}={value:.6g}" if value is not None else ""
        started = r["started"].strftime("%Y-%m-%d %H:%M") if r["started"] else ""
        typer.echo(f"{r['run_id']}  {r['experiment']:<24} v{r['version'] or '-'}  {started}{extra}")
