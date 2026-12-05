"""Prediction log: what was scored, by which model version, and when.

Each `PredictionLog.write` call stores one file (Parquet when ``pyarrow`` is installed,
else CSV) under ``<root>/<model>/v<version>/``. A row holds the request's id columns,
the model's feature values (for drift monitoring), the predictions and two metadata
columns: ``_model`` (``name:version``) and ``_predicted_at`` (UTC). Monitoring reads the
log back with `PredictionLog.read` and joins delayed ground truth on the id columns.
"""

import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from caketool.core.deps import is_installed

from .bundle import ModelBundle

MODEL_COLUMN = "_model"
TIME_COLUMN = "_predicted_at"


class PredictionLog:
    """Append-only prediction log on the local filesystem.

    Parameters
    ----------
    root : str or Path
        Default ``.caketool/predictions``.
    include_features : bool
        Store feature values next to predictions (needed for input drift).
    """

    def __init__(self, root: str | Path = ".caketool/predictions", include_features: bool = True) -> None:
        self.root = Path(root)
        self.include_features = include_features

    def __repr__(self) -> str:
        return f"PredictionLog(root={str(self.root)!r})"

    def _dir(self, name: str | None, version: int | None) -> Path:
        return self.root / (name or "unregistered") / (f"v{version}" if version is not None else "unversioned")

    def write(
        self,
        bundle: ModelBundle,
        inputs: pd.DataFrame,
        predictions: pd.DataFrame,
        predicted_at: datetime | None = None,
    ) -> Path:
        """Store one batch; ``predictions`` must be row-aligned with ``inputs``."""
        if len(inputs) != len(predictions):
            raise ValueError(f"inputs ({len(inputs)} rows) and predictions ({len(predictions)} rows) differ")
        frame = predictions.reset_index(drop=True).copy()
        if self.include_features:
            feats = [f for f in bundle.metadata.features if f in inputs.columns and f not in frame.columns]
            frame = pd.concat([frame, inputs[feats].reset_index(drop=True)], axis=1)
        when = predicted_at or datetime.now(timezone.utc)
        frame[MODEL_COLUMN] = bundle.ref
        frame[TIME_COLUMN] = _utc(when)
        directory = self._dir(bundle.metadata.name, bundle.metadata.version)
        directory.mkdir(parents=True, exist_ok=True)
        stem = f"{when.strftime('%Y%m%dT%H%M%S%f')}-{uuid.uuid4().hex[:8]}"
        if is_installed("pyarrow"):
            path = directory / f"{stem}.parquet"
            frame.to_parquet(path, index=False)
        else:
            path = directory / f"{stem}.csv"
            frame.to_csv(path, index=False)
        return path

    def files(self, name: str | None = None, version: int | None = None) -> list[Path]:
        """Log files, oldest first, optionally for one model / version."""
        if name is None:
            base = self.root
        elif version is None:
            base = self.root / name
        else:
            base = self._dir(name, version)
        if not base.exists():
            return []
        files = [p for p in base.rglob("*") if p.suffix in (".parquet", ".csv")]
        return sorted(files, key=lambda p: p.name)

    def read(
        self,
        name: str | None = None,
        version: int | None = None,
        start: datetime | str | None = None,
        end: datetime | str | None = None,
    ) -> pd.DataFrame:
        """Concatenate logged predictions; ``start``/``end`` filter ``_predicted_at`` (end exclusive)."""
        frames = []
        for path in self.files(name, version):
            df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, float_precision="round_trip")
            frames.append(df)
        if not frames:
            return pd.DataFrame(columns=[MODEL_COLUMN, TIME_COLUMN])
        out = pd.concat(frames, ignore_index=True)
        out[TIME_COLUMN] = pd.to_datetime(out[TIME_COLUMN], utc=True, format="ISO8601")
        if start is not None:
            out = out[out[TIME_COLUMN] >= _utc(start)]
        if end is not None:
            out = out[out[TIME_COLUMN] < _utc(end)]
        return out.reset_index(drop=True)


def _utc(value: datetime | str) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
