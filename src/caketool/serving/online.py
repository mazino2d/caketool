"""Online serving: a FastAPI app over a `Predictor` (extra ``caketool[serve]``).

Endpoints
---------
``GET /health``
    ``{"status": "ok", "model": "<name:version>"}``
``GET /metadata``
    Bundle metadata and the feature schema.
``POST /predict``
    Body ``{"records": [{feature: value, ...}, ...], "id_columns": [...], "output": "all"}``.
    Returns ``{"model": ..., "predictions": [...], "warnings": [...]}``. Inputs that do
    not match the schema get HTTP 422 with the list of problems.
"""

import json
from pathlib import Path
from typing import Any

import pandas as pd

from caketool.core.deps import require_dependencies
from caketool.core.errors import ConfigError, SchemaError
from caketool.data.schema import DataSchema
from caketool.registry.base import ModelRegistry

from .logs import PredictionLog
from .predictor import OUTPUTS, Predictor

_NUMERIC_KINDS = ("integer", "numeric", "bool")


def records_to_frame(records: list[dict[str, Any]], schema: DataSchema | None) -> pd.DataFrame:
    """Build a DataFrame from JSON records, restoring column types JSON cannot carry.

    All-null columns become float (numeric/bool kinds) and ISO strings become datetimes.
    Values that do not convert are left alone, so the schema check reports them.
    """
    df = pd.DataFrame.from_records(records)
    if schema is None:
        return df
    for col in schema.columns:
        if col.name not in df.columns:
            continue
        s = df[col.name]
        if col.kind in _NUMERIC_KINDS and not (pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s)):
            if s.isna().all():
                df[col.name] = s.astype(float)
            else:
                try:
                    df[col.name] = pd.to_numeric(s)
                except (ValueError, TypeError):
                    pass
        elif col.kind == "datetime" and not pd.api.types.is_datetime64_any_dtype(s):
            try:
                df[col.name] = pd.to_datetime(s, format="ISO8601")
            except (ValueError, TypeError):
                pass
    return df


@require_dependencies("fastapi")
def create_app(
    predictor: Predictor,
    *,
    log: PredictionLog | None = None,
    default_output: str = "all",
    max_records: int = 10_000,
) -> Any:
    """FastAPI application serving ``predictor``."""
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field

    if default_output not in OUTPUTS:
        raise ConfigError(f"default_output must be one of {OUTPUTS}")

    class PredictRequest(BaseModel):
        records: list[dict[str, Any]] = Field(min_length=1)
        id_columns: list[str] | None = None
        output: str | None = None

    app = FastAPI(title=f"caketool: {predictor.ref}", version=predictor.bundle.metadata.caketool_version or "")
    app.state.predictor = predictor

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "model": predictor.ref}

    @app.get("/metadata")
    def metadata() -> dict[str, Any]:
        bundle = predictor.bundle
        return {
            "model": predictor.ref,
            "metadata": json.loads(bundle.metadata.model_dump_json()),
            "schema": None if bundle.schema is None else bundle.schema.model_dump(mode="json"),
            "threshold": predictor.threshold if predictor.task == "binary" else None,
        }

    @app.post("/predict")
    def predict(request: PredictRequest) -> dict[str, Any]:
        if len(request.records) > max_records:
            raise HTTPException(413, f"At most {max_records} records per request")
        output = request.output or default_output
        if output not in OUTPUTS:
            raise HTTPException(422, f"output must be one of {list(OUTPUTS)}")
        df = records_to_frame(request.records, predictor.bundle.schema)
        try:
            pred = predictor.predict_frame(df, id_columns=request.id_columns, output=output)  # type: ignore[arg-type]
        except SchemaError as e:
            raise HTTPException(422, str(e)) from e
        if log is not None:
            log.write(predictor.bundle, df, pred)
        report = predictor.last_report
        return {
            "model": predictor.ref,
            "predictions": json.loads(pred.to_json(orient="records", date_format="iso")),
            "warnings": [] if report is None else [f"{i.column}: {i.message}" for i in report.warnings],
        }

    return app


@require_dependencies("fastapi", "uvicorn")
def serve(
    model: Predictor | str,
    *,
    registry: ModelRegistry | str | Path | None = None,
    host: str = "127.0.0.1",
    port: int = 8000,
    log: PredictionLog | None = None,
    **kwargs: Any,
) -> None:
    """Run the app with uvicorn. ``model`` is a `Predictor` or a reference like ``churn@prod``."""
    import uvicorn

    # Online requests carry aggregate features already computed; derived ones are added here.
    predictor = (
        model if isinstance(model, Predictor) else Predictor.from_registry(model, registry, build_aggregates=False)
    )
    uvicorn.run(create_app(predictor, log=log, **kwargs), host=host, port=port)
