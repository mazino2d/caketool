"""Predictor: validated scoring of DataFrames, files and API requests.

The same `Predictor` is used in a notebook, a batch job and the online service, so the
input checks and output format never drift apart:

- input is checked against the bundle's `DataSchema`; hard errors (missing column,
  incompatible type) raise `SchemaError`, warnings (unseen category, value outside the
  training range, unexpected nulls) are logged, or raise too with ``strict=True``;
- binary labels use the training config's ``evaluation.threshold`` (default 0.5), the
  same rule the evaluator used for label metrics;
- `predict_frame` returns id columns plus ``prediction``, ``score`` and ``proba_<class>``.
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from caketool.core.deps import check_dependencies
from caketool.core.errors import ConfigError, SchemaError
from caketool.core.logging import get_logger
from caketool.data.schema import SchemaIssue, SchemaReport
from caketool.registry.base import ModelRegistry

from .bundle import ModelBundle
from .logs import PredictionLog

logger = get_logger(__name__)

Output = Literal["label", "score", "proba", "all"]
OUTPUTS = ("label", "score", "proba", "all")


class Predictor:
    """Score data with a `ModelBundle`.

    Parameters
    ----------
    bundle : ModelBundle
    strict : bool
        Treat schema warnings as errors.
    threshold : float, optional
        Binary decision threshold; default: the bundle's training threshold, else 0.5.

    Examples
    --------
    >>> predictor = Predictor.from_registry("churn@prod")  # doctest: +SKIP
    >>> predictor.predict_frame(df, id_columns=["customer_id"])  # doctest: +SKIP
    """

    def __init__(self, bundle: ModelBundle, *, strict: bool = False, threshold: float | None = None) -> None:
        self.bundle = bundle
        self.strict = strict
        self.threshold = threshold if threshold is not None else (bundle.metadata.threshold or 0.5)
        if not 0 < self.threshold < 1:
            raise ConfigError(f"threshold must be in (0, 1), got {self.threshold}")
        self.last_report: SchemaReport | None = None
        self._warned: set[frozenset] = set()

    def __repr__(self) -> str:
        return f"Predictor(ref={self.ref!r}, task={self.task!r})"

    @classmethod
    def from_registry(
        cls, ref: str, registry: ModelRegistry | str | Path | None = None, **kwargs: object
    ) -> "Predictor":
        """Predictor for ``name``, ``name:3`` or ``name@prod`` (default registry: local ``.caketool``)."""
        return cls(ModelBundle.from_registry(ref, registry), **kwargs)  # type: ignore[arg-type]

    @classmethod
    def load(cls, path: str | Path, **kwargs: object) -> "Predictor":
        """Predictor for an exported bundle or registry version directory."""
        return cls(ModelBundle.load(path), **kwargs)  # type: ignore[arg-type]

    @property
    def ref(self) -> str:
        return self.bundle.ref

    @property
    def task(self) -> str:
        return self.bundle.task

    @property
    def features(self) -> list[str]:
        return list(self.bundle.metadata.features)

    @property
    def classes(self) -> np.ndarray | None:
        return self.bundle.model.classes_

    # -- validation ---------------------------------------------------------------------

    def validate(self, df: pd.DataFrame) -> SchemaReport:
        """Check ``df`` against the schema and return the report (does not raise)."""
        if not isinstance(df, pd.DataFrame):
            raise SchemaError(f"Expected a pandas DataFrame, got {type(df).__name__}")
        schema = self.bundle.schema
        if schema is not None:
            return schema.check(df)
        missing = [f for f in self.features if f not in df.columns]
        return SchemaReport(
            issues=[
                SchemaIssue(level="error", column=c, message="missing column", kind="missing_column") for c in missing
            ]
        )

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate ``df`` and return the feature columns in training order."""
        report = self.validate(df)
        self.last_report = report
        report.raise_for_errors()
        if report.warnings:
            if self.strict:
                lines = "\n".join(f"  {i.column}: {i.message}" for i in report.warnings)
                raise SchemaError(f"Input has schema warnings (strict mode):\n{lines}")
            signature = frozenset((i.column, i.kind) for i in report.warnings)
            log = logger.debug if signature in self._warned else logger.warning
            self._warned.add(signature)
            log(
                "%s: %d schema warning(s) on %d rows (full list: last_report):\n%s",
                self.ref,
                len(report.warnings),
                len(df),
                report.summary(),
            )
        return df[self.features]

    # -- scoring ------------------------------------------------------------------------

    def _labels(self, proba: np.ndarray) -> np.ndarray:
        classes = self.classes
        assert classes is not None
        if self.task == "binary":
            return np.where(proba[:, 1] >= self.threshold, classes[1], classes[0])
        return classes[np.argmax(proba, axis=1)]

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Labels (classification) or predicted values (regression)."""
        X = self.prepare(df)
        if self.task == "regression":
            return self.bundle.model.predict(X)
        return self._labels(self.bundle.model.predict_proba(X))

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Class probabilities, columns in ``classes`` order."""
        return self.bundle.model.predict_proba(self.prepare(df))

    def predict_score(self, df: pd.DataFrame) -> np.ndarray:
        """Positive-class probability (binary), max probability (multiclass) or prediction."""
        return self.bundle.model.predict_score(self.prepare(df))

    def predict_frame(
        self, df: pd.DataFrame, *, id_columns: list[str] | None = None, output: Output = "all"
    ) -> pd.DataFrame:
        """Predictions as a DataFrame aligned with ``df``'s rows.

        Columns: ``id_columns`` (copied), then ``prediction`` (``label``/``all``),
        ``score`` (``score``/``all``, classification) and ``proba_<class>``
        (``proba``/``all``, classification).
        """
        if output not in OUTPUTS:
            raise ConfigError(f"output must be one of {OUTPUTS}, got {output!r}")
        id_columns = list(id_columns or [])
        missing = [c for c in id_columns if c not in df.columns]
        if missing:
            raise SchemaError(f"id column(s) not in input: {missing}")
        X = self.prepare(df)
        out = df[id_columns].reset_index(drop=True).copy()
        model = self.bundle.model
        if self.task == "regression":
            out["prediction"] = model.predict(X) if len(X) else np.empty(0)
            return out
        assert self.classes is not None
        proba = model.predict_proba(X) if len(X) else np.empty((0, len(self.classes)))
        if output in ("label", "all"):
            out["prediction"] = self._labels(proba)
        if output in ("score", "all"):
            out["score"] = proba[:, 1] if self.task == "binary" else proba.max(axis=1)
        if output in ("proba", "all"):
            for i, c in enumerate(self.classes):
                out[f"proba_{c}"] = proba[:, i]
        return out

    # -- batch --------------------------------------------------------------------------

    def _chunks(self, source: pd.DataFrame | str | Path, chunk_size: int) -> Iterator[pd.DataFrame]:
        if isinstance(source, pd.DataFrame):
            for start in range(0, max(len(source), 1), chunk_size):
                yield source.iloc[start : start + chunk_size]
            return
        path = Path(source)
        if not path.exists():
            raise ConfigError(f"Input file not found: {path}")
        if path.suffix.lower() in (".parquet", ".pq"):
            check_dependencies("pyarrow")
            import pyarrow.parquet as pq

            for batch in pq.ParquetFile(path).iter_batches(batch_size=chunk_size):
                yield batch.to_pandas()
            return
        yield from pd.read_csv(path, chunksize=chunk_size, float_precision="round_trip")

    def predict_batch(
        self,
        source: pd.DataFrame | str | Path,
        output_path: str | Path | None = None,
        *,
        id_columns: list[str] | None = None,
        output: Output = "all",
        chunk_size: int = 100_000,
        log: PredictionLog | None = None,
    ) -> pd.DataFrame | Path:
        """Score a DataFrame or a CSV/Parquet file in chunks.

        Parameters
        ----------
        source : DataFrame or path
        output_path : path, optional
            Write predictions here (``.csv`` or ``.parquet``) and return the path;
            otherwise return the predictions DataFrame.
        id_columns, output
            See `predict_frame`.
        chunk_size : int
            Rows per chunk; every chunk is validated on its own.
        log : PredictionLog, optional
            Record inputs and predictions for monitoring.
        """
        if chunk_size < 1:
            raise ConfigError("chunk_size must be >= 1")
        frames = []
        n = 0
        for chunk in self._chunks(source, chunk_size):
            if len(chunk) == 0 and n:
                continue
            pred = self.predict_frame(chunk, id_columns=id_columns, output=output)
            if log is not None and len(chunk):
                log.write(self.bundle, chunk, pred)
            frames.append(pred)
            n += len(chunk)
        result = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        logger.info("%s scored %d rows", self.ref, n)
        if output_path is None:
            return result
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.suffix.lower() in (".parquet", ".pq"):
            check_dependencies("pyarrow")
            result.to_parquet(out, index=False)
        else:
            result.to_csv(out, index=False)
        return out
