import sys

import numpy as np
import pandas as pd
import pytest

from caketool.core import ConfigError, ConnectionConfig, DataConfig, ExperimentConfig, SourceConfig, load_config
from caketool.data import FileSource, Source, data_source, load_dataset, load_from_config, open_source, resolve_options

fsspec = pytest.importorskip("fsspec")

BASE = {"name": "x", "task": "binary"}


@pytest.fixture
def df():
    rng = np.random.default_rng(0)
    return pd.DataFrame({"id": range(50), "a": rng.normal(size=50), "c": rng.choice(list("xyz"), 50), "y": [0, 1] * 25})


@pytest.fixture
def memfs():
    fs = fsspec.filesystem("memory")
    yield fs
    fs.store.clear()
    fs.pseudo_dirs.clear()
    fs.pseudo_dirs.append("")


def _write_mem(fs, path, frame, fmt):
    with fs.open(path, "wb") as f:
        frame.to_parquet(f, index=False) if fmt == "parquet" else frame.to_csv(f, index=False)


class TestFileSourceLocal:
    def test_csv_round_trip_exact(self, df, tmp_path):
        path = tmp_path / "d.csv"
        df.to_csv(path, index=False)
        src = FileSource(path)
        assert isinstance(src, Source) and src.format == "csv"
        pd.testing.assert_frame_equal(src.read(), df)

    def test_parquet_file_and_directory(self, df, tmp_path):
        pytest.importorskip("pyarrow")
        df.to_parquet(tmp_path / "d.parquet", index=False)
        assert FileSource(tmp_path / "d.parquet").format == "parquet"
        part = tmp_path / "parts"
        part.mkdir()
        df.iloc[:20].to_parquet(part / "0.parquet", index=False)
        df.iloc[20:].to_parquet(part / "1.parquet", index=False)
        src = FileSource(part)
        assert src.format == "parquet"
        assert len(src.read()) == len(df)
        assert src.describe().version["files"] == 2

    def test_file_scheme_and_explicit_format(self, df, tmp_path):
        path = tmp_path / "d.txt"
        df.to_csv(path, index=False)
        assert len(FileSource(f"file://{path}", format="csv").read()) == len(df)

    def test_describe_changes_with_content(self, df, tmp_path):
        path = tmp_path / "d.csv"
        df.to_csv(path, index=False)
        first = FileSource(path).describe()
        assert first.type == "file" and first.location == str(path) and first.version["size"] > 0
        assert FileSource(path).describe().fingerprint == first.fingerprint
        df.iloc[:10].to_csv(path, index=False)
        assert FileSource(path).describe().fingerprint != first.fingerprint

    def test_missing(self, tmp_path):
        for call in (FileSource(tmp_path / "nope.csv").read, FileSource(tmp_path / "nope.csv").describe):
            with pytest.raises(ConfigError, match="not found"):
                call()

    def test_storage_options_need_url(self, tmp_path):
        with pytest.raises(ConfigError, match="URLs only"):
            FileSource(tmp_path / "d.csv", storage_options={"project": "p"})


class TestFileSourceRemote:
    @pytest.mark.parametrize("fmt", ["csv", "parquet"])
    def test_read_and_describe(self, df, memfs, fmt):
        if fmt == "parquet":
            pytest.importorskip("pyarrow")
        _write_mem(memfs, f"/bucket/d.{fmt}", df, fmt)
        src = FileSource(f"memory://bucket/d.{fmt}")
        assert src.format == fmt
        pd.testing.assert_frame_equal(src.read(), df)
        info = src.describe()
        assert info.location == f"memory://bucket/d.{fmt}" and info.version["size"] > 0

    def test_remote_parquet_directory(self, df, memfs):
        pytest.importorskip("pyarrow")
        _write_mem(memfs, "/bucket/parts/0.parquet", df.iloc[:25], "parquet")
        _write_mem(memfs, "/bucket/parts/1.parquet", df.iloc[25:], "parquet")
        src = FileSource("memory://bucket/parts/")
        assert src.format == "parquet"
        assert len(src.read()) == len(df)
        assert src.describe().version["files"] == 2

    def test_remote_missing(self, memfs):
        with pytest.raises(ConfigError, match="not found"):
            FileSource("memory://bucket/nope.csv").read()

    def test_gcs_needs_extra(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "gcsfs", None)
        with pytest.raises(ImportError, match=r"caketool\[gcs\]"):
            FileSource("gs://bucket/d.parquet").describe()


class TestOptions:
    def test_env_resolution(self, monkeypatch):
        monkeypatch.setenv("CAKE_TOKEN", "secret")
        assert resolve_options({"token": "env:CAKE_TOKEN", "project": "p", "n": 1}) == {
            "token": "secret",
            "project": "p",
            "n": 1,
        }
        monkeypatch.delenv("CAKE_TOKEN")
        with pytest.raises(ConfigError, match="CAKE_TOKEN"):
            resolve_options({"token": "env:CAKE_TOKEN"})

    def test_connection_options_merge_and_stay_unrecorded(self, monkeypatch):
        monkeypatch.setenv("CAKE_TOKEN", "secret")
        conn = ConnectionConfig(type="storage", options={"project": "p", "token": "env:CAKE_TOKEN"})
        src = open_source(
            SourceConfig(uri="memory://b/d.csv", connection="lake", options={"project": "q"}), {"lake": conn}
        )
        assert src.storage_options == {"project": "q", "token": "secret"}
        cfg = ExperimentConfig(
            name="x",
            task="binary",
            data={"target": "y", "source": {"uri": "memory://b/d.csv", "connection": "lake"}},
            connections={"lake": conn},
        )
        assert "secret" not in str(cfg.to_dict())

    def test_wrong_or_unknown_connection(self):
        with pytest.raises(ConfigError, match="storage"):
            open_source(SourceConfig(uri="memory://b/d.csv", connection="w"), {"w": ConnectionConfig(type="bigquery")})
        with pytest.raises(ConfigError, match="not defined"):
            open_source(SourceConfig(uri="memory://b/d.csv", connection="nope"), {})


class TestConfig:
    def test_existing_configs_keep_their_hash(self):
        # Hashes computed with caketool 2.0.0, before data.source and connections existed.
        assert (
            load_config("examples/end_to_end/config.yaml").config_hash()
            == "cf7567153ee591678492cd8540241e42daa8e4ef5b24dab241b5501ac2f9d39d"
        )
        cfg = ExperimentConfig(**BASE, data={"target": "y", "path": "d.csv"})
        assert cfg.config_hash() == "63e52dad636ec2ed301275bba890ae20ced5859c0dd651429929f799564987cb"
        assert "source" not in cfg.to_dict()["data"] and "connections" not in cfg.to_dict()

    def test_source_round_trips_and_changes_hash(self):
        cfg = load_config({**BASE, "data": {"target": "y", "source": {"uri": "gs://b/d.parquet"}}})
        assert cfg.to_dict()["data"]["source"]["uri"] == "gs://b/d.parquet"
        assert load_config(cfg).config_hash() == cfg.config_hash()
        other = load_config(cfg, overrides=["data.source.uri=gs://b/other.parquet"])
        assert other.config_hash() != cfg.config_hash()

    def test_validation(self):
        with pytest.raises(ConfigError, match="not both"):
            load_config({**BASE, "data": {"target": "y", "path": "a.csv", "source": {"uri": "b.csv"}}})
        with pytest.raises(ConfigError, match="needs a uri"):
            load_config({**BASE, "data": {"target": "y", "source": {}}})
        with pytest.raises(ConfigError, match="not defined in connections"):
            load_config({**BASE, "data": {"target": "y", "source": {"uri": "b.csv", "connection": "lake"}}})


class TestLoading:
    def test_path_shorthand_equals_source(self, df, tmp_path):
        path = tmp_path / "d.csv"
        df.to_csv(path, index=False)
        a = load_from_config(DataConfig(target="y", path=str(path)))
        b = load_from_config(DataConfig(target="y", source={"uri": str(path)}))
        pd.testing.assert_frame_equal(a, b)
        assert data_source(DataConfig(target="y", path=str(path))).describe().location == str(path)

    def test_load_dataset_url(self, df, memfs):
        _write_mem(memfs, "/bucket/d.csv", df, "csv")
        pd.testing.assert_frame_equal(load_dataset("memory://bucket/d.csv"), df)

    def test_training_records_source(self, df, memfs, tmp_path):
        from caketool.modeling import Trainer
        from caketool.tracking import LocalTracker

        _write_mem(memfs, "/bucket/train.csv", df, "csv")
        cfg = load_config(
            {
                **BASE,
                "data": {"target": "y", "id_columns": ["id"], "source": {"uri": "memory://bucket/train.csv"}},
                "model": {"type": "sklearn"},
            }
        )
        tracker = LocalTracker(tmp_path / ".caketool")
        result = Trainer(cfg, tracker=tracker).fit()
        run = tracker.get_run(result.run_id)
        assert run.params["data.source.location"] == "memory://bucket/train.csv"
        assert run.params["data.source.type"] == "file"
        assert "source.json" in tracker.list_artifacts(result.run_id)
