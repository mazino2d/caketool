"""Local tracker: SQLite for run records, a directory per run for artifacts.

Layout under ``uri`` (default ``.caketool``)::

    tracking.db
    artifacts/<run_id>/...

No server, safe for several processes on one machine (SQLite locking). Not meant for a
network file system shared by many writers; use the MLflow backend for that.
"""

import json
import math
import shutil
import sqlite3
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from caketool.core.errors import TrackingError
from caketool.core.registry import register

from .base import MetricPoint, RunInfo, RunStatus, Tracker, check_metric_value, flatten

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    experiment TEXT NOT NULL,
    name TEXT,
    status TEXT NOT NULL,
    start_time REAL NOT NULL,
    end_time REAL,
    parent_run_id TEXT
);
CREATE INDEX IF NOT EXISTS runs_experiment ON runs (experiment, start_time);
CREATE TABLE IF NOT EXISTS params (
    run_id TEXT NOT NULL,
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    PRIMARY KEY (run_id, key)
);
CREATE TABLE IF NOT EXISTS metrics (
    run_id TEXT NOT NULL,
    key TEXT NOT NULL,
    value REAL,  -- NULL stores NaN (SQLite has no NaN)
    step INTEGER,
    timestamp REAL NOT NULL,
    seq INTEGER PRIMARY KEY AUTOINCREMENT
);
CREATE INDEX IF NOT EXISTS metrics_run_key ON metrics (run_id, key, seq);
CREATE TABLE IF NOT EXISTS tags (
    run_id TEXT NOT NULL,
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    PRIMARY KEY (run_id, key)
);
"""


def _ts(value: float | None) -> datetime | None:
    return datetime.fromtimestamp(value, tz=timezone.utc) if value is not None else None


def _nan(value: float | None) -> float:
    return math.nan if value is None else value


def _encode(value: Any) -> str:
    try:
        return json.dumps(value, sort_keys=True, default=str)
    except (TypeError, ValueError) as e:
        raise TrackingError(f"Parameter value {value!r} is not serialisable: {e}") from e


def _safe_relpath(path: str) -> str:
    rel = PurePosixPath(path.replace("\\", "/"))
    if rel.is_absolute() or ".." in rel.parts:
        raise TrackingError(f"Artifact path {path!r} must be relative and stay inside the run")
    return rel.as_posix().strip("/")


@register("tracker", "local")
class LocalTracker(Tracker):
    """Tracker storing runs in ``<uri>/tracking.db`` and artifacts in ``<uri>/artifacts``.

    Parameters
    ----------
    uri : str or Path
        Root directory, created on first use.
    """

    def __init__(self, uri: str | Path = ".caketool") -> None:
        self.root = Path(uri)
        self.root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "tracking.db"
        self.artifact_root = self.root / "artifacts"
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    def __repr__(self) -> str:
        return f"LocalTracker(uri={str(self.root)!r})"

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=30)
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _require_run(self, conn: sqlite3.Connection, run_id: str, active: bool = False) -> None:
        row = conn.execute("SELECT status FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            raise TrackingError(f"Unknown run {run_id!r}")
        if active and row[0] != "running":
            raise TrackingError(f"Run {run_id!r} is {row[0]}; it no longer accepts logging")

    # -- runs -------------------------------------------------------------------------

    def create_run(
        self,
        experiment: str,
        name: str | None = None,
        tags: dict[str, str] | None = None,
        parent_run_id: str | None = None,
    ) -> str:
        if not experiment:
            raise TrackingError("experiment name must not be empty")
        run_id = uuid.uuid4().hex
        with self._connect() as conn:
            if parent_run_id is not None:
                self._require_run(conn, parent_run_id)
            conn.execute(
                "INSERT INTO runs (run_id, experiment, name, status, start_time, parent_run_id) VALUES (?, ?, ?, ?, ?, ?)",
                (run_id, experiment, name, "running", time.time(), parent_run_id),
            )
        (self.artifact_root / run_id).mkdir(parents=True, exist_ok=True)
        if tags:
            self.set_tags(run_id, tags)
        return run_id

    def end_run(self, run_id: str, status: RunStatus = "finished") -> None:
        if status == "running":
            raise TrackingError("end_run status must be finished, failed or killed")
        with self._connect() as conn:
            self._require_run(conn, run_id)
            conn.execute("UPDATE runs SET status = ?, end_time = ? WHERE run_id = ?", (status, time.time(), run_id))

    # -- logging ----------------------------------------------------------------------

    def log_params(self, run_id: str, params: dict[str, Any]) -> None:
        flat = {k: _encode(v) for k, v in flatten(params).items()}
        with self._connect() as conn:
            self._require_run(conn, run_id, active=True)
            for key, value in flat.items():
                row = conn.execute("SELECT value FROM params WHERE run_id = ? AND key = ?", (run_id, key)).fetchone()
                if row is not None:
                    if row[0] != value:
                        raise TrackingError(
                            f"Parameter {key!r} already logged as {json.loads(row[0])!r}; parameters are immutable"
                        )
                    continue
                conn.execute("INSERT INTO params (run_id, key, value) VALUES (?, ?, ?)", (run_id, key, value))

    def log_metrics(self, run_id: str, metrics: dict[str, float], step: int | None = None) -> None:
        values = {k: check_metric_value(k, v) for k, v in metrics.items()}
        now = time.time()
        with self._connect() as conn:
            self._require_run(conn, run_id, active=True)
            conn.executemany(
                "INSERT INTO metrics (run_id, key, value, step, timestamp) VALUES (?, ?, ?, ?, ?)",
                [(run_id, k, None if math.isnan(v) else v, step, now) for k, v in values.items()],
            )

    def set_tags(self, run_id: str, tags: dict[str, str]) -> None:
        with self._connect() as conn:
            self._require_run(conn, run_id)
            conn.executemany(
                "INSERT OR REPLACE INTO tags (run_id, key, value) VALUES (?, ?, ?)",
                [(run_id, str(k), str(v)) for k, v in tags.items()],
            )

    # -- artifacts --------------------------------------------------------------------

    def _run_dir(self, run_id: str) -> Path:
        with self._connect() as conn:
            self._require_run(conn, run_id)
        return self.artifact_root / run_id

    def log_artifact(self, run_id: str, local_path: str | Path, artifact_path: str | None = None) -> str:
        src = Path(local_path)
        if not src.exists():
            raise TrackingError(f"Artifact source not found: {src}")
        with self._connect() as conn:
            self._require_run(conn, run_id, active=True)
        rel = _safe_relpath(artifact_path) if artifact_path else src.name
        dst = self.artifact_root / run_id / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst)
        return rel

    def download_artifact(self, run_id: str, artifact_path: str, dst: str | Path | None = None) -> Path:
        src = self._run_dir(run_id) / _safe_relpath(artifact_path)
        if not src.exists():
            raise TrackingError(f"Run {run_id!r} has no artifact {artifact_path!r}")
        if dst is None:
            return src
        target = Path(dst) / src.name
        target.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, target, dirs_exist_ok=True)
        else:
            shutil.copy2(src, target)
        return target

    def list_artifacts(self, run_id: str) -> list[str]:
        root = self._run_dir(run_id)
        return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())

    # -- queries ----------------------------------------------------------------------

    def _load(self, conn: sqlite3.Connection, row: tuple) -> RunInfo:
        run_id, experiment, name, status, start, end, parent = row
        params = {
            k: json.loads(v) for k, v in conn.execute("SELECT key, value FROM params WHERE run_id = ?", (run_id,))
        }
        tags = dict(conn.execute("SELECT key, value FROM tags WHERE run_id = ?", (run_id,)).fetchall())
        metrics = {
            k: _nan(v)
            for k, v in conn.execute(
                "SELECT m.key, m.value FROM metrics m JOIN "
                "(SELECT key, MAX(seq) AS seq FROM metrics WHERE run_id = ? GROUP BY key) last "
                "ON m.seq = last.seq",
                (run_id,),
            ).fetchall()
        }
        return RunInfo(
            run_id=run_id,
            experiment=experiment,
            name=name,
            status=status,
            start_time=_ts(start),
            end_time=_ts(end),
            parent_run_id=parent,
            params=params,
            metrics=metrics,
            tags=tags,
            artifact_uri=str((self.artifact_root / run_id).resolve()),
        )

    _COLUMNS = "run_id, experiment, name, status, start_time, end_time, parent_run_id"

    def get_run(self, run_id: str) -> RunInfo:
        with self._connect() as conn:
            row = conn.execute(f"SELECT {self._COLUMNS} FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            if row is None:
                raise TrackingError(f"Unknown run {run_id!r}")
            return self._load(conn, row)

    def search_runs(
        self,
        experiment: str | None = None,
        status: RunStatus | None = None,
        tags: dict[str, str] | None = None,
        parent_run_id: str | None = None,
        limit: int | None = None,
    ) -> list[RunInfo]:
        clauses, args = [], []
        if experiment is not None:
            clauses.append("experiment = ?")
            args.append(experiment)
        if status is not None:
            clauses.append("status = ?")
            args.append(status)
        if parent_run_id is not None:
            clauses.append("parent_run_id = ?")
            args.append(parent_run_id)
        for key, value in (tags or {}).items():
            clauses.append("run_id IN (SELECT run_id FROM tags WHERE key = ? AND value = ?)")
            args += [key, str(value)]
        sql = f"SELECT {self._COLUMNS} FROM runs"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY start_time DESC, rowid DESC"
        if limit is not None:
            sql += " LIMIT ?"
            args.append(int(limit))
        with self._connect() as conn:
            return [self._load(conn, row) for row in conn.execute(sql, args).fetchall()]

    def metric_history(self, run_id: str, key: str) -> list[MetricPoint]:
        with self._connect() as conn:
            self._require_run(conn, run_id)
            rows = conn.execute(
                "SELECT step, value, timestamp FROM metrics WHERE run_id = ? AND key = ? ORDER BY seq", (run_id, key)
            ).fetchall()
        return [MetricPoint(step=s, value=_nan(v), timestamp=_ts(t)) for s, v, t in rows]
