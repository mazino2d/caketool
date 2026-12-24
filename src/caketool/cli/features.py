"""Feature catalog commands: ``features list/show/publish/usage``."""

from pathlib import Path
from typing import Annotated, Any

import typer
import yaml

from .app import UriOption, app, cli_errors

features_app = typer.Typer(help="Browse and publish feature groups.", no_args_is_help=True)
app.add_typer(features_app, name="features")

BackendOption = Annotated[str, typer.Option("--backend", help="Catalog backend: local, dbt or feast.")]
CatalogOption = Annotated[
    str | None,
    typer.Option(
        "--catalog",
        help="Catalog location: a directory or URL (local), a manifest.json (dbt), a registry path (feast).",
    ),
]
CatalogOptions = Annotated[
    list[str] | None,
    typer.Option("--option", "-o", help="Catalog backend option KEY=VALUE, such as table=p.features.{model}."),
]
ConfigOption = Annotated[
    Path | None, typer.Option("--config", "-c", help="Use the catalog of this experiment config's features.")
]


def _options(pairs: list[str] | None) -> dict[str, str]:
    from .app import fail

    options = {}
    for pair in pairs or []:
        key, sep, value = pair.partition("=")
        if not sep or not key:
            raise fail(f"--option {pair!r} is not KEY=VALUE")
        options[key] = value
    return options


def _catalog(backend: str, catalog: str | None, config: Path | None, options: list[str] | None = None) -> Any:
    from caketool.core.config import CatalogConfig, load_config
    from caketool.features.catalog import get_catalog

    if config is not None:
        cfg = load_config(config)
        return get_catalog(cfg.features.catalog if cfg.features is not None else None)
    return get_catalog(CatalogConfig(backend=backend, uri=catalog, options=_options(options)))


@features_app.command("list")
@cli_errors
def features_list(
    backend: BackendOption = "local",
    catalog: CatalogOption = None,
    config: ConfigOption = None,
    option: CatalogOptions = None,
) -> None:
    """List feature groups: latest version, owner, entity and feature count."""
    from caketool.core.config import FeaturesConfig
    from caketool.features.catalog import expand_groups
    from caketool.features.plan import build_plan

    cat = _catalog(backend, catalog, config, option)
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
    option: CatalogOptions = None,
) -> None:
    """Show a group's definition, hash and the features it adds."""
    from caketool.core.config import FeaturesConfig
    from caketool.features.catalog import expand_groups, parse_ref
    from caketool.features.plan import build_plan

    cat = _catalog(backend, catalog, config, option)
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
    backend: BackendOption = "local",
    catalog: CatalogOption = None,
    option: CatalogOptions = None,
) -> None:
    """Publish a feature group to a local or feast catalog (a published version never changes)."""
    from caketool.core.config import FeatureGroup

    group = FeatureGroup.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    published = _catalog(backend, catalog, None, option).publish(group)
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


@features_app.command("export")
@cli_errors
def features_export(
    ref: Annotated[str, typer.Argument(help="Group as name or name:version.")],
    out: Annotated[Path, typer.Option("--out", "-o", help="Directory of the dbt models.")] = Path("models/features"),
    lookback: Annotated[
        str, typer.Option("--lookback", help="Entities active in this duration before a snapshot get a row.")
    ] = "90d",
    layers: Annotated[
        int, typer.Option("--layers", help="1: one model over the raw tables; 2: daily partials + rollup.")
    ] = 1,
    reload: Annotated[
        str, typer.Option("--reload", help="Two layers: days of partials each incremental run rebuilds.")
    ] = "30d",
    backend: BackendOption = "local",
    catalog: CatalogOption = None,
    config: ConfigOption = None,
    option: CatalogOptions = None,
) -> None:
    """Write a group's dbt model (daily feature snapshots) and its schema YAML."""
    from caketool.features.catalog import parse_ref
    from caketool.features.dbt_export import export_dbt_model
    from caketool.features.dbt_layers import export_dbt_layers

    from .app import fail

    group = _catalog(backend, catalog, config, option).get(*parse_ref(ref))
    if layers not in (1, 2):
        raise fail("--layers is 1 or 2")
    models = [export_dbt_model(group, lookback=lookback)] if layers == 1 else export_dbt_layers(group, lookback, reload)
    for model in models:
        for path in model.write(out):
            typer.echo(f"wrote {path}")
    typer.echo(f"{models[-1].name}: {len(models[-1].features)} features")


@features_app.command("verify")
@cli_errors
def features_verify(
    ref: Annotated[str, typer.Argument(help="Group as name or name:version.")],
    manifest: Annotated[
        str | None, typer.Option("--manifest", help="dbt manifest.json (default: the dbt catalog's).")
    ] = None,
    relation: Annotated[
        str | None, typer.Option("--relation", help="project.dataset.table of the model (default: from the manifest).")
    ] = None,
    snapshot_date: Annotated[
        str | None, typer.Option("--snapshot-date", help="YYYY-MM-DD (default: the latest).")
    ] = None,
    sample: Annotated[int, typer.Option("--sample", help="Entities to recompute.")] = 1000,
    engine: Annotated[str, typer.Option("--engine", help="Engine that recomputes: pandas or bigquery.")] = "pandas",
    connection: Annotated[str | None, typer.Option("--connection", help="Connection of the engine (--config).")] = None,
    scratch_dataset: Annotated[
        str | None,
        typer.Option("--scratch-dataset", help="bigquery engine without --config: dataset for its temporary table."),
    ] = None,
    project: Annotated[str | None, typer.Option("--project", help="BigQuery project of the query.")] = None,
    location: Annotated[str | None, typer.Option("--location", help="BigQuery location.")] = None,
    backend: BackendOption = "dbt",
    catalog: CatalogOption = None,
    config: ConfigOption = None,
    option: CatalogOptions = None,
) -> None:
    """Recompute a sample of a group's dbt model with caketool; exit 1 on any mismatch."""
    import json

    from caketool.core.config import load_config
    from caketool.data.bigquery import bigquery_module, to_frame
    from caketool.data.dbt import dbt_relation
    from caketool.features.catalog import parse_ref
    from caketool.features.dbt_export import model_name, snapshot_sql, verify_snapshot
    from caketool.features.dbt_layers import model_approximate, model_group

    from .app import fail

    cat = _catalog(backend, catalog, config, option)
    group = cat.get(*parse_ref(ref))
    path = manifest or (getattr(cat, "uri", None) if backend == "dbt" else getattr(cat, "manifest", None))
    parsed = json.loads(Path(path).read_text(encoding="utf-8")) if path else None
    if parsed is not None:
        published = model_group(parsed, model_name(group))
        if published is not None and published.hash != group.hash:
            raise fail(
                f"The dbt model {model_name(group)} was generated from another definition of {group.ref} "
                f"than the {backend} catalog's (hash {published.hash[:12]} vs {group.hash[:12]}): export it again"
            )
    if relation is None:
        if parsed is None:
            raise fail("Give --relation, or --manifest / the dbt catalog to find the model")
        relation = dbt_relation(parsed, model_name(group))
    approximate = model_approximate(parsed, model_name(group)) if parsed else []
    connections = load_config(config).connections if config is not None else None
    if engine == "bigquery" and connection is None:
        if scratch_dataset is None:
            raise fail("The bigquery engine needs --scratch-dataset, or --config with --connection")
        from caketool.core.config import ConnectionConfig

        options = {"project": project, "location": location, "scratch_dataset": scratch_dataset}
        connection = "verify"
        connections = {
            **(connections or {}),
            connection: ConnectionConfig(type="bigquery", options={k: v for k, v in options.items() if v}),
        }
    client = bigquery_module().Client(project=project, location=location)
    rows = to_frame(client.query(snapshot_sql(relation, group.entity, sample, snapshot_date)))
    report = verify_snapshot(
        group, rows, connections=connections, engine=engine, connection=connection, approximate=approximate
    )
    typer.echo(f"{relation}  snapshot={report.snapshot_date or '-'}  rows={report.rows}")
    for name, count in report.mismatches.items():
        if count:
            typer.echo(f"  MISMATCH {name}: {count} rows")
    for ex in report.examples:
        typer.echo(f"    {ex}")
    if not report.ok:
        raise fail("verify failed" if report.rows else "no rows in the snapshot")
    typer.echo(f"ok: {len(report.mismatches)} features match")


@features_app.command("evaluate")
@cli_errors
def features_evaluate(
    config: Annotated[Path, typer.Argument(help="Experiment YAML with every feature (baseline + new).")],
    new: Annotated[list[str], typer.Option("--new", "-n", help="New feature or feature group; repeatable.")],
    folds: Annotated[int, typer.Option("--folds", help="Cross-validation folds.")] = 5,
    json_out: Annotated[Path | None, typer.Option("--json", help="Also write the report as JSON.")] = None,
) -> None:
    """Does a new feature help? Train with and without it on the same folds and compare."""
    import json

    from caketool.core.config import load_config
    from caketool.features.evaluation import evaluate_features

    report = evaluate_features(load_config(config), new, folds=folds)
    typer.echo(report.summary())
    if json_out is not None:
        json_out.write_text(json.dumps(report.to_dict(), indent=2, default=str), encoding="utf-8")
        typer.echo(f"wrote {json_out}")
