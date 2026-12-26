"""Typer application: setup commands here, lifecycle commands in `caketool.cli.lifecycle`,
run and model listings in `caketool.cli.listing`."""

import functools
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, TypeVar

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


F = TypeVar("F", bound=Callable[..., Any])

UriOption = Annotated[str, typer.Option("--uri", help="Local tracking/registry store.")]
OverrideOption = Annotated[
    list[str] | None, typer.Option("--set", "-s", help="Override as dotted.key=value; repeatable.")
]


def fail(message: str, code: int = 1) -> typer.Exit:
    typer.secho(message, err=True, fg=typer.colors.RED)
    return typer.Exit(code=code)


def cli_errors(func: F) -> F:
    """Turn caketool errors into a one-line message and exit code 1 (no traceback)."""

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return func(*args, **kwargs)
        except (CaketoolError, FileExistsError, FileNotFoundError) as e:
            raise fail(str(e)) from e

    return wrapper  # type: ignore[return-value]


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
    override: OverrideOption = None,
) -> None:
    """Validate a config file and print the resolved config and its hash."""
    import yaml

    try:
        cfg = load_config(config, overrides=override or [])
    except CaketoolError as e:
        raise fail(str(e)) from e
    typer.echo(yaml.safe_dump(cfg.to_dict(), sort_keys=False), nl=False)
    typer.echo(f"# config_hash: {cfg.config_hash()}")


_TEMPLATE = """\
# caketool experiment config: `caketool train {file}`
name: {name}
task: {task}  # binary | multiclass | regression
seed: 42
data:
  path: {data}
  target: {target}
  id_columns: []
  # features: [a, b, c]   # default: every column except target/id/time/group/drop
  # time_column: event_time
split:
  # method: stratified    # random | stratified | time | group | kfold
  test_size: 0.2
  valid_size: 0.1
model:
  type: sklearn  # sklearn | xgboost | lightgbm
  params: {{}}
  # early_stopping_rounds: 50
# evaluation:
#   primary_metric: auc
tracking:
  uri: .caketool
registry:
  uri: .caketool
  gate:
    must_beat_current: true
    # min_value: 0.75
"""


@app.command()
def init(
    path: Annotated[Path, typer.Argument(help="Config file to create.")] = Path("config.yaml"),
    name: Annotated[str, typer.Option(help="Experiment and model name.")] = "my-model",
    task: Annotated[str, typer.Option(help="binary, multiclass or regression.")] = "binary",
    target: Annotated[str, typer.Option(help="Target column.")] = "target",
    data: Annotated[str, typer.Option(help="Training data file (CSV or Parquet).")] = "data/train.csv",
    force: Annotated[bool, typer.Option("--force", help="Overwrite an existing file.")] = False,
) -> None:
    """Write a starter experiment config."""
    if path.exists() and not force:
        raise fail(f"{path} exists; use --force to overwrite")
    text = _TEMPLATE.format(file=path, name=name, task=task, target=target, data=data)
    try:
        load_config(__import__("yaml").safe_load(text))
    except CaketoolError as e:
        raise fail(str(e)) from e
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    typer.echo(f"Wrote {path}. Next: caketool train {path}")


from . import checks, features, lifecycle, listing  # noqa: E402,F401  (register commands)


def main() -> None:
    """Console-script entry point."""
    app()
