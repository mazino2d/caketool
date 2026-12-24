"""Lifecycle commands: train, eval, reproduce, register, promote, predict, serve, drift."""

import json
from pathlib import Path
from typing import Annotated, Any

import typer

from .app import OverrideOption, UriOption, app, cli_errors, fail

ModelArg = Annotated[str, typer.Argument(help="Model reference: name (latest), name:3 or name@prod.")]


def _echo_metrics(metrics: dict[str, float]) -> None:
    width = max((len(k) for k in metrics), default=0)
    for key in sorted(metrics):
        typer.echo(f"  {key:<{width}}  {metrics[key]:.6g}")


@app.command()
@cli_errors
def train(
    config: Annotated[Path, typer.Argument(help="Experiment YAML.")],
    override: OverrideOption = None,
    register: Annotated[bool, typer.Option("--register/--no-register", help="Register the run as a version.")] = True,
    promote: Annotated[str | None, typer.Option(help="Alias to promote to if the gate passes, e.g. prod.")] = None,
) -> None:
    """Train from a config: checks, split, tuning, fit, evaluation, tracking, registration."""
    from caketool.pipelines import run_training_pipeline

    result = run_training_pipeline(config, overrides=override or [], register=register, promote_to=promote)
    typer.echo(f"run: {result.run_id}")
    _echo_metrics({k: v for k, v in result.metrics.items() if not k.startswith("train.")})
    if result.version is not None:
        typer.echo(f"registered: {result.version.ref}")
    if result.promotion is not None:
        p = result.promotion
        if p.promoted:
            typer.echo(f"promoted: {result.version.ref} -> @{p.alias}")  # type: ignore[union-attr]
        else:
            typer.secho(f"not promoted to @{p.alias}: {'; '.join(p.reasons)}", fg=typer.colors.YELLOW)


@app.command("eval")
@cli_errors
def evaluate(
    model: ModelArg,
    data: Annotated[Path, typer.Option("--data", "-d", help="Labeled data (CSV or Parquet).")],
    target: Annotated[str | None, typer.Option(help="Target column; default: from the training config.")] = None,
    uri: UriOption = ".caketool",
) -> None:
    """Evaluate a registered model on labeled data."""
    from caketool.pipelines import evaluate_model

    _echo_metrics(evaluate_model(model, data, registry=uri, target=target))


@app.command()
@cli_errors
def reproduce(
    run_id: Annotated[str, typer.Argument(help="Run to reproduce.")],
    data: Annotated[
        Path | None, typer.Option("--data", "-d", help="Data file; default: the config's data.path.")
    ] = None,
    uri: UriOption = ".caketool",
) -> None:
    """Retrain from a run's stored config; exit 1 if the metrics differ."""
    from caketool.pipelines import reproduce_run

    result = reproduce_run(run_id, data_path=data, uri=uri)
    typer.echo(f"new run: {result.new_run_id}")
    for w in result.warnings:
        typer.secho(f"warning: {w}", fg=typer.colors.YELLOW)
    if result.identical:
        typer.secho(f"identical: {len(result.new_metrics)} metrics match", fg=typer.colors.GREEN)
        return
    for key, (a, b) in result.differences.items():
        typer.echo(f"  {key}: {a:.6g} -> {b:.6g}")
    raise fail("not reproduced: metrics differ" if result.differences else "not reproduced: data changed")


@app.command()
@cli_errors
def register(
    run_id: Annotated[str, typer.Argument(help="Finished training run.")],
    name: Annotated[str, typer.Option("--name", "-n", help="Model name.")],
    description: Annotated[str | None, typer.Option(help="Version description.")] = None,
    uri: UriOption = ".caketool",
) -> None:
    """Register a training run as a new model version."""
    from caketool.registry import LocalRegistry, register_run
    from caketool.tracking import LocalTracker

    version = register_run(run_id, name, LocalTracker(uri), LocalRegistry(uri), description=description)
    metric = (
        f" ({version.primary_metric}={version.metrics[version.primary_metric]:.6g})" if version.primary_metric else ""
    )
    typer.echo(f"registered: {version.ref}{metric}")


@app.command()
@cli_errors
def promote(
    name: Annotated[str, typer.Argument(help="Model name.")],
    version: Annotated[int, typer.Argument(help="Version number.")],
    alias: Annotated[str, typer.Option("--alias", "-a", help="Alias to move.")] = "prod",
    metric: Annotated[str | None, typer.Option(help="Gate metric; default: the version's primary metric.")] = None,
    min_value: Annotated[
        float | None, typer.Option(help="Gate threshold (floor, or ceiling for loss metrics).")
    ] = None,
    allow_worse: Annotated[
        bool, typer.Option("--allow-worse", help="Do not require beating the current holder.")
    ] = False,
    no_gate: Annotated[bool, typer.Option("--no-gate", help="Promote without any condition.")] = False,
    uri: UriOption = ".caketool",
) -> None:
    """Point an alias at a version if it passes the promotion gate; exit 1 if rejected."""
    from caketool.core.config import PromotionGate
    from caketool.pipelines import promote_version

    gate = None if no_gate else PromotionGate(metric=metric, min_value=min_value, must_beat_current=not allow_worse)
    result = promote_version(name, version, alias, registry=uri, gate=gate)
    if not result.promoted:
        raise fail(f"rejected: {'; '.join(result.reasons)}")
    previous = f" (was v{result.previous_version})" if result.previous_version not in (None, version) else ""
    typer.echo(f"promoted: {name}:{version} -> @{alias}{previous}")


@app.command()
@cli_errors
def predict(
    model: ModelArg,
    input: Annotated[Path, typer.Option("--input", "-i", help="Data to score (CSV or Parquet).")],
    output: Annotated[Path, typer.Option("--output", "-o", help="Where to write predictions (.csv or .parquet).")],
    id_column: Annotated[list[str] | None, typer.Option("--id", help="Id column to copy; repeatable.")] = None,
    output_type: Annotated[str, typer.Option("--output-type", help="label, score, proba or all.")] = "all",
    chunk_size: Annotated[int, typer.Option(help="Rows per chunk.")] = 100_000,
    log_dir: Annotated[Path | None, typer.Option(help="Prediction log directory, for monitoring.")] = None,
    table: Annotated[
        list[str] | None,
        typer.Option(
            "--table", help="Related table for features, name=path (default: the training sources); repeatable."
        ),
    ] = None,
    snapshots: Annotated[
        str | None,
        typer.Option(
            "--snapshots", help="dbt manifest.json: read feature groups from their daily snapshots, not raw tables."
        ),
    ] = None,
    snapshot_date: Annotated[
        str | None, typer.Option("--snapshot-date", help="Snapshot to read, YYYY-MM-DD (default: the latest).")
    ] = None,
    project: Annotated[str | None, typer.Option("--project", help="BigQuery project for --snapshots.")] = None,
    location: Annotated[str | None, typer.Option("--location", help="BigQuery location for --snapshots.")] = None,
    uri: UriOption = ".caketool",
) -> None:
    """Batch-score a file with a registered model (building its features, if any)."""
    from caketool.core.errors import ConfigError
    from caketool.data.sources import FileSource
    from caketool.pipelines import run_batch_inference

    tables = {}
    for item in table or []:
        name, sep, path = item.partition("=")
        if not sep or not name or not path:
            raise ConfigError(f"--table {item!r} must look like name=path")
        tables[name] = FileSource(path)
    target: Any = model
    if snapshots is not None:
        from caketool.features.store import GroupSnapshots
        from caketool.serving import Predictor

        store = GroupSnapshots(snapshots, project=project, location=location)
        target = Predictor.from_registry(model, uri, snapshots=store, snapshot_date=snapshot_date)
    out = run_batch_inference(
        target,
        input,
        output,
        registry=uri,
        id_columns=id_column,
        output=output_type,
        chunk_size=chunk_size,
        log=log_dir,
        tables=tables or None,
    )
    typer.echo(f"wrote {out}")


@app.command()
@cli_errors
def serve(
    model: ModelArg,
    host: Annotated[str, typer.Option(help="Bind address.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port.")] = 8000,
    log_dir: Annotated[Path | None, typer.Option(help="Prediction log directory, for monitoring.")] = None,
    uri: UriOption = ".caketool",
) -> None:
    """Serve a registered model over HTTP (needs caketool[serve])."""
    from caketool.serving import PredictionLog
    from caketool.serving import serve as run_server

    run_server(model, registry=uri, host=host, port=port, log=PredictionLog(log_dir) if log_dir else None)


@app.command()
@cli_errors
def drift(
    model: ModelArg,
    current: Annotated[Path | None, typer.Option("--current", "-c", help="Current data (CSV or Parquet).")] = None,
    log_dir: Annotated[Path | None, typer.Option(help="Use the prediction log instead of --current.")] = None,
    start: Annotated[str | None, typer.Option(help="Log window start (ISO time).")] = None,
    end: Annotated[str | None, typer.Option(help="Log window end, exclusive (ISO time).")] = None,
    metric: Annotated[str, typer.Option(help="Status statistic: psi, js or ks.")] = "psi",
    fail_on: Annotated[str, typer.Option(help="Exit 2 on this status or worse: warn, drift or never.")] = "never",
    as_json: Annotated[bool, typer.Option("--json", help="Print the full report as JSON.")] = False,
    track: Annotated[bool, typer.Option("--track/--no-track", help="Log the report as a monitor run.")] = True,
    uri: UriOption = ".caketool",
) -> None:
    """Drift of current data (or of logged predictions) against the model's reference."""
    from caketool.core.errors import ConfigError
    from caketool.monitoring import DriftThresholds
    from caketool.pipelines import run_monitoring
    from caketool.tracking import LocalTracker

    if fail_on not in ("warn", "drift", "never"):
        raise ConfigError("--fail-on must be warn, drift or never")
    if (current is None) == (log_dir is None):
        raise ConfigError("Give exactly one of --current or --log-dir")
    report = run_monitoring(
        model,
        current,
        registry=uri,
        log=log_dir,
        start=start,
        end=end,
        thresholds=DriftThresholds(metric=metric),  # type: ignore[arg-type]
        tracker=LocalTracker(uri) if track else None,
    )
    typer.echo(json.dumps(report.model_dump(mode="json"), indent=2) if as_json else report.summary())
    rank = {"ok": 0, "warn": 1, "drift": 2, "missing": 3}
    if fail_on != "never" and rank[report.status] >= rank[fail_on]:
        raise typer.Exit(code=2)
