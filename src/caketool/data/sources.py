"""Data sources: where a dataset lives, described cheaply and read into pandas.

A source only knows where the data is. ``describe()`` returns a `SourceInfo` without
reading the data (location, format and a version token such as size + mtime, an etag
or a GCS generation), so a run can record what it read. ``read()`` loads it.

Sources are plugins of kind ``source``, built from a `SourceConfig` and the optional
`ConnectionConfig` it names:

- ``file`` (built in): CSV or Parquet from a local path or an fsspec URL
  (``gs://`` with the ``[gcs]`` extra; other schemes with their fsspec package).

Option values ``env:NAME`` are resolved from the environment when the source is opened
and never recorded.
"""

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import pandas as pd
from pydantic import BaseModel, Field

from caketool.core.config import ConnectionConfig, SourceConfig
from caketool.core.deps import check_dependencies
from caketool.core.errors import ConfigError
from caketool.core.registry import plugins

ENV_PREFIX = "env:"

# fsspec implementation package per URL scheme, for a clear install hint.
_SCHEME_MODULES = {"gs": "gcsfs", "gcs": "gcsfs", "s3": "s3fs", "s3a": "s3fs", "abfs": "adlfs", "az": "adlfs"}

# Keys of fsspec's ``info()`` that identify a remote object's version.
_VERSION_KEYS = ("generation", "etag", "ETag", "md5Hash", "crc32c", "LastModified", "updated", "mtime")


class SourceInfo(BaseModel):
    """What a source points at, recorded with every run that reads it.

    ``fingerprint`` hashes ``version``: it changes when the underlying object changes
    (as far as its metadata shows) and is cheap to compute. The content fingerprint of
    the loaded DataFrame is recorded separately (``data.full.fingerprint``).
    """

    type: str
    location: str
    format: str | None = None
    version: dict[str, Any] = Field(default_factory=dict)
    fingerprint: str


@runtime_checkable
class Source(Protocol):
    """A readable dataset."""

    def describe(self) -> SourceInfo:
        """Describe the data without reading it."""
        ...

    def read(self) -> pd.DataFrame:
        """Load the data."""
        ...


def resolve_options(options: dict[str, Any]) -> dict[str, Any]:
    """Return ``options`` with ``env:NAME`` string values read from the environment.

    Raises
    ------
    ConfigError
        If a referenced environment variable is not set.
    """
    resolved = {}
    for key, value in options.items():
        if isinstance(value, str) and value.startswith(ENV_PREFIX):
            name = value[len(ENV_PREFIX) :]
            if name not in os.environ:
                raise ConfigError(f"Option {key!r} reads environment variable {name!r}, which is not set")
            value = os.environ[name]
        resolved[key] = value
    return resolved


def _fingerprint(version: dict[str, Any]) -> str:
    canonical = json.dumps(version, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _scheme(uri: str) -> str | None:
    scheme, sep, _ = uri.partition("://")
    return scheme.lower() if sep and scheme.lower() != "file" else None


class FileSource:
    """CSV or Parquet from a local path or an fsspec URL.

    Parameters
    ----------
    uri : str
        A local path (``file://`` allowed), or a URL such as ``gs://bucket/data.parquet``.
        A Parquet directory (partitioned dataset) is read as one table.
    format : {"auto", "csv", "parquet"}
        ``auto``: parquet for ``.parquet``/``.pq`` and directories, else csv.
    storage_options : dict, optional
        Passed to fsspec for URLs (for example ``{"project": "my-gcp-project"}``).

    Examples
    --------
    >>> FileSource("data/train.csv").format
    'csv'
    """

    def __init__(
        self,
        uri: str | Path,
        format: Literal["auto", "csv", "parquet"] = "auto",
        storage_options: dict[str, Any] | None = None,
    ) -> None:
        self.uri = str(uri)
        self.scheme = _scheme(self.uri)
        self.storage_options = dict(storage_options or {})
        if self.scheme is None and self.storage_options:
            raise ConfigError(f"storage options apply to URLs only, not to the local path {self.uri!r}")
        self._requested_format = format
        self._fs: tuple[Any, str] | None = None

    @property
    def local_path(self) -> Path | None:
        if self.scheme is not None:
            return None
        return Path(self.uri.removeprefix("file://"))

    @property
    def format(self) -> str:
        if self._requested_format != "auto":
            return self._requested_format
        suffix = Path(self.uri.rstrip("/")).suffix.lower()
        if suffix in (".parquet", ".pq"):
            return "parquet"
        local = self.local_path
        if local is not None and local.is_dir():
            return "parquet"
        return "parquet" if self.uri.endswith("/") else "csv"

    def _filesystem(self) -> tuple[Any, str]:
        module = _SCHEME_MODULES.get(self.scheme or "")
        check_dependencies("fsspec", *([module] if module else []))
        import fsspec

        if self._fs is None:
            self._fs = fsspec.core.url_to_fs(self.uri, **self.storage_options)
        return self._fs

    def _missing(self) -> ConfigError:
        return ConfigError(f"Data file not found: {self.uri}")

    def describe(self) -> SourceInfo:
        """Location, format and a version token (size + mtime locally, object metadata remotely)."""
        local = self.local_path
        if local is not None:
            if not local.exists():
                raise self._missing()
            files = sorted(p for p in local.rglob("*") if p.is_file()) if local.is_dir() else [local]
            stats = [p.stat() for p in files]
            version: dict[str, Any] = {
                "files": len(files),
                "size": sum(s.st_size for s in stats),
                "mtime_ns": max((s.st_mtime_ns for s in stats), default=0),
            }
        else:
            fs, path = self._filesystem()
            if not fs.exists(path):
                raise self._missing()
            info = fs.info(path)
            if info.get("type") == "directory":
                files = [fs.info(p) for p in sorted(fs.find(path))]
                version = {
                    "files": len(files),
                    "size": sum(int(f.get("size") or 0) for f in files),
                    "objects": [{k: f[k] for k in _VERSION_KEYS if k in f} for f in files],
                }
            else:
                version = {"size": info.get("size"), **{k: info[k] for k in _VERSION_KEYS if k in info}}
        return SourceInfo(
            type="file", location=self.uri, format=self.format, version=version, fingerprint=_fingerprint(version)
        )

    def read(self) -> pd.DataFrame:
        """Read the file (or Parquet directory) into a DataFrame."""
        fmt = self.format
        local = self.local_path
        if local is not None:
            if not local.exists():
                raise self._missing()
            target: Any = local
            kwargs: dict[str, Any] = {}
        else:
            fs, path = self._filesystem()
            if not fs.exists(path):
                raise self._missing()
            target, kwargs = self.uri, {"storage_options": self.storage_options or None}
        if fmt == "parquet":
            check_dependencies("pyarrow")
            return pd.read_parquet(target, **kwargs)
        return pd.read_csv(target, float_precision="round_trip", **kwargs)  # exact floats on pandas 2 too


@plugins.register("source", "file")
def file_source(config: SourceConfig, connection: ConnectionConfig | None = None) -> FileSource:
    """Build a `FileSource`; a connection must be of type ``storage``."""
    options: dict[str, Any] = {}
    if connection is not None:
        if connection.type != "storage":
            raise ConfigError(f"A file source needs a 'storage' connection, not {connection.type!r}")
        options.update(connection.options)
    options.update(config.options)
    return FileSource(config.uri or "", config.format, resolve_options(options))


def open_source(config: SourceConfig, connections: dict[str, ConnectionConfig] | None = None) -> Source:
    """Build the source plugin named by ``config.type`` with its connection.

    Raises
    ------
    ConfigError
        If ``config.connection`` is not in ``connections``.
    """
    connection = None
    if config.connection is not None:
        connection = (connections or {}).get(config.connection)
        if connection is None:
            raise ConfigError(f"Connection {config.connection!r} is not defined in connections")
    return plugins.get("source", config.type)(config, connection)
