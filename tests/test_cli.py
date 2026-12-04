from typer.testing import CliRunner

from caketool import __version__
from caketool.cli import app

runner = CliRunner()


def test_version():
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert __version__ in result.stdout


def test_validate_config(tmp_path):
    path = tmp_path / "cfg.yaml"
    path.write_text("name: demo\ntask: binary\ndata:\n  target: y\n")
    result = runner.invoke(app, ["validate-config", str(path), "--set", "seed=3"])
    assert result.exit_code == 0, result.output
    assert "seed: 3" in result.stdout
    assert "config_hash:" in result.stdout


def test_validate_config_error(tmp_path):
    path = tmp_path / "cfg.yaml"
    path.write_text("name: demo\ntask: ranking\ndata:\n  target: y\n")
    result = runner.invoke(app, ["validate-config", str(path)])
    assert result.exit_code == 1
    assert "task" in result.output
