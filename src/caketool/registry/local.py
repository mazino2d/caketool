"""Local model registry: SQLite metadata plus one directory per version.

Layout under ``uri`` (default ``.caketool``, shared with the local tracker)::

    registry.db
    models/<name>/v<version>/model/          saved adapter
    models/<name>/v<version>/<extra files>   schema.json, reference profile, ...
    models/<name>/v<version>/version.json    the ModelVersion record
"""

import shutil
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from caketool.core.errors import RegistryError
from caketool.core.registry import register

from .base import ModelRegistry, ModelVersion, check_alias, check_name

_SCHEMA = """
CREATE TABLE IF NOT EXISTS versions (
    name TEXT NOT NULL,
    version INTEGER NOT NULL,
    created_at REAL NOT NULL,
    record TEXT NOT NULL,
    PRIMARY KEY (name, version)
);
CREATE TABLE IF NOT EXISTS aliases (
    name TEXT NOT NULL,
    alias TEXT NOT NULL,
    version INTEGER NOT NULL,
    PRIMARY KEY (name, alias)
);
CREATE TABLE IF NOT EXISTS alias_history (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    alias TEXT NOT NULL,
    version INTEGER,
    action TEXT NOT NULL,
    timestamp REAL NOT NULL
);
"""


@register("registry", "local")
class LocalRegistry(ModelRegistry):
    """Registry under ``<uri>/registry.db`` and ``<uri>/models``."""

    def __init__(self, uri: str | Path = ".caketool") -> None:
        self.root = Path(uri)
        self.root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "registry.db"
        self.models_root = self.root / "models"
        conn = sqlite3.connect(self.db_path, timeout=30)
        try:
            conn.executescript(_SCHEMA)
        finally:
            conn.close()

    def __repr__(self) -> str:
        return f"LocalRegistry(uri={str(self.root)!r})"

    @contextmanager
    def _connect(self, immediate: bool = False) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=30, isolation_level=None)
        try:
            conn.execute("BEGIN IMMEDIATE" if immediate else "BEGIN")
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            conn.execute("COMMIT")
        finally:
            conn.close()

    def _aliases_of(self, conn: sqlite3.Connection, name: str, version: int) -> list[str]:
        rows = conn.execute("SELECT alias FROM aliases WHERE name = ? AND version = ? ORDER BY alias", (name, version))
        return [r[0] for r in rows]

    def _record(self, conn: sqlite3.Connection, row: tuple) -> ModelVersion:
        mv = ModelVersion.model_validate_json(row[0])
        mv.aliases = self._aliases_of(conn, mv.name, mv.version)
        mv.path = str(self.version_path(mv.name, mv.version).resolve())
        return mv

    def version_path(self, name: str, version: int) -> Path:
        return self.models_root / name / f"v{version}"

    # -- versions -----------------------------------------------------------------------

    def create_version(
        self,
        name: str,
        model_dir: str | Path,
        *,
        run_id: str | None = None,
        experiment: str | None = None,
        task: str | None = None,
        metrics: dict[str, float] | None = None,
        primary_metric: str | None = None,
        greater_is_better: bool = True,
        tags: dict[str, str] | None = None,
        description: str | None = None,
        extra_files: dict[str, str | Path] | None = None,
    ) -> ModelVersion:
        check_name(name)
        src = Path(model_dir)
        if not (src / "model.joblib").exists():
            raise RegistryError(f"{src} is not a saved model directory (no model.joblib)")
        for target, path in (extra_files or {}).items():
            if not Path(path).exists():
                raise RegistryError(f"Extra file for {target!r} not found: {path}")
            if Path(target).is_absolute() or ".." in Path(target).parts or target in ("model", "version.json"):
                raise RegistryError(f"Invalid extra file name {target!r}")
        with self._connect(immediate=True) as conn:
            row = conn.execute("SELECT MAX(version) FROM versions WHERE name = ?", (name,)).fetchone()
            version = (row[0] or 0) + 1
            dst = self.version_path(name, version)
            if dst.exists():
                shutil.rmtree(dst)  # leftover of an interrupted registration
            shutil.copytree(src, dst / "model")
            for target, path in (extra_files or {}).items():
                out = dst / target
                out.parent.mkdir(parents=True, exist_ok=True)
                if Path(path).is_dir():
                    shutil.copytree(path, out)
                else:
                    shutil.copy2(path, out)
            mv = ModelVersion(
                name=name,
                version=version,
                created_at=datetime.now(timezone.utc),
                run_id=run_id,
                experiment=experiment,
                task=task,
                metrics=dict(metrics or {}),
                primary_metric=primary_metric,
                greater_is_better=greater_is_better,
                tags={k: str(v) for k, v in (tags or {}).items()},
                description=description,
            )
            record = mv.model_dump_json(exclude={"aliases", "path"})
            (dst / "version.json").write_text(record, encoding="utf-8")
            conn.execute(
                "INSERT INTO versions (name, version, created_at, record) VALUES (?, ?, ?, ?)",
                (name, version, time.time(), record),
            )
        mv.path = str(dst.resolve())
        return mv

    def get_version(self, name: str, version: int) -> ModelVersion:
        with self._connect() as conn:
            row = conn.execute("SELECT record FROM versions WHERE name = ? AND version = ?", (name, version)).fetchone()
            if row is None:
                raise RegistryError(f"Model {name!r} has no version {version}")
            return self._record(conn, row)

    def latest_version(self, name: str) -> ModelVersion:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT record FROM versions WHERE name = ? ORDER BY version DESC LIMIT 1", (name,)
            ).fetchone()
            if row is None:
                raise RegistryError(f"Unknown model {name!r}")
            return self._record(conn, row)

    def list_versions(self, name: str) -> list[ModelVersion]:
        with self._connect() as conn:
            rows = conn.execute("SELECT record FROM versions WHERE name = ? ORDER BY version", (name,)).fetchall()
            return [self._record(conn, r) for r in rows]

    def list_models(self) -> list[str]:
        with self._connect() as conn:
            return [r[0] for r in conn.execute("SELECT DISTINCT name FROM versions ORDER BY name")]

    # -- aliases ------------------------------------------------------------------------

    def get_alias(self, name: str, alias: str) -> ModelVersion:
        with self._connect() as conn:
            row = conn.execute("SELECT version FROM aliases WHERE name = ? AND alias = ?", (name, alias)).fetchone()
            if row is None:
                raise RegistryError(f"Model {name!r} has no alias @{alias}")
            rec = conn.execute("SELECT record FROM versions WHERE name = ? AND version = ?", (name, row[0])).fetchone()
            return self._record(conn, rec)

    def set_alias(self, name: str, alias: str, version: int) -> None:
        check_alias(alias)
        with self._connect(immediate=True) as conn:
            exists = conn.execute("SELECT 1 FROM versions WHERE name = ? AND version = ?", (name, version)).fetchone()
            if exists is None:
                raise RegistryError(f"Model {name!r} has no version {version}")
            conn.execute(
                "INSERT OR REPLACE INTO aliases (name, alias, version) VALUES (?, ?, ?)", (name, alias, version)
            )
            conn.execute(
                "INSERT INTO alias_history (name, alias, version, action, timestamp) VALUES (?, ?, ?, 'set', ?)",
                (name, alias, version, time.time()),
            )

    def delete_alias(self, name: str, alias: str) -> None:
        with self._connect(immediate=True) as conn:
            cur = conn.execute("DELETE FROM aliases WHERE name = ? AND alias = ?", (name, alias))
            if cur.rowcount == 0:
                raise RegistryError(f"Model {name!r} has no alias @{alias}")
            conn.execute(
                "INSERT INTO alias_history (name, alias, version, action, timestamp) VALUES (?, ?, NULL, 'delete', ?)",
                (name, alias, time.time()),
            )

    def alias_history(self, name: str, alias: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT alias, version, action, timestamp FROM alias_history WHERE name = ?"
        args: list[Any] = [name]
        if alias is not None:
            sql += " AND alias = ?"
            args.append(alias)
        with self._connect() as conn:
            rows = conn.execute(sql + " ORDER BY seq", args).fetchall()
        return [
            {"alias": a, "version": v, "action": act, "timestamp": datetime.fromtimestamp(t, tz=timezone.utc)}
            for a, v, act, t in rows
        ]
