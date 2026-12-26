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


class TestCheck:
    def test_quality_gate(self, tmp_path):
        import pandas as pd

        data = tmp_path / "train.csv"
        cfg = tmp_path / "cfg.yaml"
        cfg.write_text(
            f"name: demo\ntask: binary\ndata:\n  target: y\n  path: '{data.as_posix()}'\n"
            "  checks: [missing_rate, target]\n"
        )
        df = pd.DataFrame({"x": range(20), "y": [0, 1] * 10})
        df.to_csv(data, index=False)
        args = ["check", str(cfg)]
        clean = runner.invoke(app, [*args, "--fail-on", "warn"])
        assert clean.exit_code == 0, clean.output
        assert "0 error(s), 0 warning(s)" in clean.output

        df.assign(x=[None] * 12 + list(range(8))).to_csv(data, index=False)
        for level, code in [("error", 0), ("warn", 2), ("never", 0)]:
            result = runner.invoke(app, [*args, "--fail-on", level])
            assert result.exit_code == code, result.output
            assert "WARN" in result.output and "missing_rate" in result.output
        assert runner.invoke(app, [*args, "--set", "data.fail_on=warn"]).exit_code == 2

        df.drop(columns="y").to_csv(data, index=False)
        for level, code in [("error", 2), ("warn", 2), ("never", 0)]:
            result = runner.invoke(app, [*args, "--fail-on", level])
            assert result.exit_code == code, result.output
            assert "ERROR" in result.output and "target column" in result.output
        invalid = runner.invoke(app, [*args, "--fail-on", "invalid"])
        assert invalid.exit_code == 1 and "--fail-on" in invalid.output
        assert not (tmp_path / ".caketool").exists()

    def test_registered_schema_gate(self, tmp_path, registered):
        registry, _, df = registered
        uri = tmp_path / "store"
        data = tmp_path / "infer.csv"
        args = ["check", str(data), "--against", "churn@prod", "--uri", str(uri)]
        features = df.drop(columns="y")
        features.to_csv(data, index=False)
        clean = runner.invoke(app, args)
        assert clean.exit_code == 0, clean.output
        assert "Schema churn:1" in clean.output

        features.assign(c="new").to_csv(data, index=False)
        for level, code in [("error", 0), ("warn", 2), ("never", 0)]:
            result = runner.invoke(app, [*args, "--fail-on", level])
            assert result.exit_code == code, result.output
            assert "WARN unseen" in result.output and "100.0% of rows" in result.output

        features.drop(columns="a").to_csv(data, index=False)
        for level, code in [("error", 2), ("warn", 2), ("never", 0)]:
            result = runner.invoke(app, [*args, "--fail-on", level])
            assert result.exit_code == code, result.output
            assert "ERROR missing_column" in result.output

        schema_path = registry.version_path("churn", 1) / "schema.json"
        schema_path.unlink()
        missing = runner.invoke(app, [*args, "--fail-on", "never"])
        assert missing.exit_code == 1 and "no saved schema" in missing.output

    def test_parquet_against_registry(self, tmp_path, registered):
        import pytest

        pytest.importorskip("pyarrow")
        _, _, df = registered
        data = tmp_path / "input.parquet"
        df.drop(columns="y").to_parquet(data)
        result = runner.invoke(app, ["check", str(data), "--against", "churn:1", "--uri", str(tmp_path / "store")])
        assert result.exit_code == 0, result.output
