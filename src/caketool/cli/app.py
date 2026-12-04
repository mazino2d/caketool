"""Typer application. Each lifecycle command lives in its own module and registers here."""

from pathlib import Path
from typing import Annotated

import typer

from caketool import __version__
from caketool.core.config import load_config
from caketool.core.env import capture_environment
from caketool.core.errors import CaketoolError

app = typer.Typer(
    name="caketool",
    help="Reproducible ML lifecycle: train, track, register, serve and monitor models.",
    no_args_is_help=True,
    add_completion=False,
)


@app.command()
def version() -> None:
    """Print the caketool version."""
    typer.echo(f"caketool {__version__}")


@app.command()
def env() -> None:
    """Print the environment snapshot recorded with every run."""
    import json

    typer.echo(json.dumps(capture_environment(), indent=2))


@app.command("validate-config")
def validate_config(
    config: Annotated[Path, typer.Argument(help="Path to the experiment YAML.")],
    override: Annotated[
        list[str] | None, typer.Option("--set", "-s", help="Override as dotted.key=value; repeatable.")
    ] = None,
) -> None:
    """Validate a config file and print the resolved config and its hash."""
    import yaml

    try:
        cfg = load_config(config, overrides=override or [])
    except CaketoolError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(code=1) from e
    typer.echo(yaml.safe_dump(cfg.to_dict(), sort_keys=False), nl=False)
    typer.echo(f"# config_hash: {cfg.config_hash()}")


def main() -> None:
    """Console-script entry point."""
    app()
