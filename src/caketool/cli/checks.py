"""Standalone pre-training and serving data checks."""

from pathlib import Path
from typing import Annotated, Literal, cast

import typer

from .app import OverrideOption, UriOption, app, cli_errors

FailOn = Literal["error", "warn", "never"]


@app.command()
@cli_errors
def check(
    input: Annotated[Path, typer.Argument(help="Experiment YAML, or inference CSV/Parquet with --against.")],
    against: Annotated[str | None, typer.Option(help="Registered model: name, name:3 or name@prod.")] = None,
    fail_on: Annotated[
        str | None, typer.Option(help="Exit 2 on error, warn or never (default: data.fail_on, or error for inference).")
    ] = None,
    override: OverrideOption = None,
    uri: UriOption = ".caketool",
) -> None:
    """Check data quality or a model's input schema without training or predicting."""
    from pydantic import ValidationError

    from caketool.core.config import load_config
    from caketool.core.errors import ConfigError, SchemaError
    from caketool.data import DataSchema, load_dataset, load_from_config, run_checks
    from caketool.features import build_features
    from caketool.registry import LocalRegistry

    if fail_on is not None and fail_on not in ("error", "warn", "never"):
        raise ConfigError("--fail-on must be error, warn or never")
    if against is None:
        cfg = load_config(input, overrides=override or [])
        df = load_from_config(cfg.data, cfg.connections)
        if cfg.features is not None:
            df = build_features(df, cfg.features, cfg.connections).frame
        report = run_checks(df, cfg.data, cfg.task)
        threshold = cast(FailOn, fail_on) if fail_on is not None else cfg.data.fail_on
        typer.echo(f"Data quality: {len(report.errors)} error(s), {len(report.warnings)} warning(s)")
        typer.echo(report.summary())
        failed = report.failed(threshold)
    else:
        if override:
            raise ConfigError("--set is only supported when checking an experiment config")
        registry = LocalRegistry(uri)
        version = registry.resolve(against)
        schema_path = registry.version_path(version.name, version.version) / "schema.json"
        if not schema_path.is_file():
            raise SchemaError(f"Model {version.ref} has no saved schema")
        # Only the metadata is needed; do not load an estimator or run predictions.
        try:
            schema = DataSchema.model_validate_json(schema_path.read_text(encoding="utf-8"))
        except ValidationError as exc:
            raise SchemaError(f"Invalid saved schema for {version.ref}: {exc}") from exc
        schema_report = schema.check(load_dataset(input))
        threshold = cast(FailOn, fail_on) if fail_on is not None else "error"
        typer.echo(
            f"Schema {version.ref}: {len(schema_report.errors)} error(s), {len(schema_report.warnings)} warning(s)"
        )
        typer.echo(schema_report.summary(include_errors=True) or "  no findings")
        failed = schema_report.failed(threshold)
    if failed:
        raise typer.Exit(code=2)
