"""Read-only commands: ``runs list/show/compare`` and ``models list/show``."""

import json
from typing import Annotated

import pandas as pd
import typer

from .app import UriOption, app, cli_errors

runs_app = typer.Typer(help="Browse tracked runs.", no_args_is_help=True)
models_app = typer.Typer(help="Browse registered models.", no_args_is_help=True)
app.add_typer(runs_app, name="runs")
app.add_typer(models_app, name="models")


def _table(df: pd.DataFrame) -> None:
    if df.empty:
        typer.echo("(none)")
        return
    with pd.option_context("display.max_columns", None, "display.width", 200, "display.max_colwidth", 40):
        typer.echo(df.to_string(index=False))


@runs_app.command("list")
@cli_errors
def runs_list(
    experiment: Annotated[str | None, typer.Option("--experiment", "-e", help="Only this experiment.")] = None,
    metric: Annotated[
        list[str] | None, typer.Option("--metric", "-m", help="Metric column to show; repeatable.")
    ] = None,
    limit: Annotated[int, typer.Option(help="Most recent N runs.")] = 20,
    all_runs: Annotated[bool, typer.Option("--all", help="Include child runs (tuning trials).")] = False,
    uri: UriOption = ".caketool",
) -> None:
    """List runs, most recent first."""
    from caketool.tracking import LocalTracker

    runs = [r for r in LocalTracker(uri).search_runs(experiment=experiment) if all_runs or r.parent_run_id is None]
    runs = runs[:limit]
    rows = []
    for r in runs:
        row = {
            "run_id": r.run_id,
            "experiment": r.experiment,
            "name": r.name or "",
            "status": r.status,
            "started": r.start_time.strftime("%Y-%m-%d %H:%M") if r.start_time else "",
        }
        for m in metric or []:
            value = r.metrics.get(m)
            row[m] = "" if value is None else f"{value:.6g}"
        rows.append(row)
    _table(pd.DataFrame(rows))


@runs_app.command("show")
@cli_errors
def runs_show(run_id: Annotated[str, typer.Argument(help="Run id.")], uri: UriOption = ".caketool") -> None:
    """Show a run's tags, params, metrics and artifacts."""
    from caketool.tracking import LocalTracker

    tracker = LocalTracker(uri)
    info = tracker.get_run(run_id)
    typer.echo(f"run {info.run_id}  experiment={info.experiment}  status={info.status}  name={info.name or ''}")
    for title, data in (("tags", info.tags), ("params", info.params), ("metrics", info.metrics)):
        typer.echo(f"{title}:")
        for key in sorted(data):
            value = data[key]
            text = (
                f"{value:.6g}"
                if isinstance(value, float)
                else json.dumps(value)
                if isinstance(value, (list, dict))
                else value
            )
            typer.echo(f"  {key}: {text}")
    typer.echo("artifacts:")
    for path in tracker.list_artifacts(run_id):
        typer.echo(f"  {path}")


@runs_app.command("compare")
@cli_errors
def runs_compare(
    run_ids: Annotated[list[str], typer.Argument(help="Two or more run ids.")],
    show_all: Annotated[bool, typer.Option("--all", help="Also show rows where every run agrees.")] = False,
    uri: UriOption = ".caketool",
) -> None:
    """Params and metrics of several runs side by side (differences only by default)."""
    from caketool.tracking import LocalTracker, compare_runs

    frame = compare_runs(LocalTracker(uri), run_ids, only_diff=not show_all)
    frame.columns = [c[:12] for c in frame.columns]
    _table(frame.reset_index(names="key"))


@models_app.command("list")
@cli_errors
def models_list(uri: UriOption = ".caketool") -> None:
    """Registered models with their latest version and aliases."""
    from caketool.registry import LocalRegistry

    registry = LocalRegistry(uri)
    rows = []
    for name in registry.list_models():
        versions = registry.list_versions(name)
        aliases = {a: v.version for v in versions for a in v.aliases}
        rows.append(
            {
                "model": name,
                "versions": len(versions),
                "latest": versions[-1].version,
                "aliases": ", ".join(f"@{a}=v{v}" for a, v in sorted(aliases.items())),
            }
        )
    _table(pd.DataFrame(rows))


@models_app.command("show")
@cli_errors
def models_show(name: Annotated[str, typer.Argument(help="Model name.")], uri: UriOption = ".caketool") -> None:
    """Versions of a model with their primary metric, run and aliases."""
    from caketool.core.errors import RegistryError
    from caketool.registry import LocalRegistry

    versions = LocalRegistry(uri).list_versions(name)
    if not versions:
        raise RegistryError(f"Unknown model {name!r}")
    rows = []
    for v in versions:
        metric = v.metrics.get(v.primary_metric) if v.primary_metric else None
        rows.append(
            {
                "version": v.version,
                "created": v.created_at.strftime("%Y-%m-%d %H:%M"),
                "metric": v.primary_metric or "",
                "value": "" if metric is None else f"{metric:.6g}",
                "run_id": v.run_id or "",
                "aliases": ", ".join(f"@{a}" for a in v.aliases),
            }
        )
    _table(pd.DataFrame(rows))
