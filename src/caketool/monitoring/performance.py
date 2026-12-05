"""Model performance once ground truth arrives, possibly long after the prediction.

`join_ground_truth` matches logged predictions (`PredictionLog.read`) with labels on id
columns. When an id was scored more than once, the latest prediction made before the
label's time (and within ``max_delay`` of it) is kept, so a label is never credited to
a prediction made after the outcome was known.

`performance_over_time` then computes task metrics per period of prediction time, with
the label coverage of each period (labels arrive late, so recent periods are partial).
"""

from collections.abc import Sequence
from datetime import timedelta

import numpy as np
import pandas as pd

from caketool.core.errors import ConfigError, SchemaError

TIME_COLUMN = "_predicted_at"
TRUTH_COLUMN = "_truth"


def join_ground_truth(
    predictions: pd.DataFrame,
    truth: pd.DataFrame,
    *,
    on: str | Sequence[str],
    target: str,
    truth_time_column: str | None = None,
    max_delay: timedelta | str | None = None,
    time_column: str = TIME_COLUMN,
) -> pd.DataFrame:
    """Predictions with their label in column ``_truth`` (only rows that have one).

    Parameters
    ----------
    predictions : DataFrame
        Logged predictions with ``on`` columns and ``time_column``.
    truth : DataFrame
        Labels: ``on`` columns, ``target`` and optionally ``truth_time_column``.
    on : str or list of str
        Id columns shared by both frames.
    target : str
        Label column in ``truth``.
    truth_time_column : str, optional
        When the outcome was observed; predictions made after it are ignored.
    max_delay : timedelta or str, optional
        Ignore predictions made longer than this before the outcome (needs
        ``truth_time_column``), e.g. ``"30D"``.
    """
    keys = [on] if isinstance(on, str) else list(on)
    for name, frame, cols in (
        ("predictions", predictions, [*keys, time_column]),
        ("truth", truth, [*keys, target, *([truth_time_column] if truth_time_column else [])]),
    ):
        missing = [c for c in cols if c not in frame.columns]
        if missing:
            raise SchemaError(f"{name} is missing column(s) {missing}")
    if max_delay is not None and truth_time_column is None:
        raise ConfigError("max_delay needs truth_time_column")
    if truth.duplicated(keys).any():
        raise SchemaError(f"truth has duplicate keys on {keys}")
    if TRUTH_COLUMN in predictions.columns:
        raise SchemaError(f"predictions already has a {TRUTH_COLUMN!r} column")

    right = truth[[*keys, target, *([truth_time_column] if truth_time_column else [])]].rename(
        columns={target: TRUTH_COLUMN}
    )
    if truth_time_column:
        right = right.rename(columns={truth_time_column: "_truth_at"})
    joined = predictions.merge(right, on=keys, how="inner")
    joined[time_column] = pd.to_datetime(joined[time_column], utc=True)
    if truth_time_column:
        joined["_truth_at"] = pd.to_datetime(joined["_truth_at"], utc=True)
        keep = joined[time_column] <= joined["_truth_at"]
        if max_delay is not None:
            keep &= joined["_truth_at"] - joined[time_column] <= pd.Timedelta(max_delay)
        joined = joined[keep]
    joined = joined.sort_values(time_column, kind="stable").drop_duplicates(keys, keep="last")
    return joined.sort_values(time_column, kind="stable").reset_index(drop=True)


def evaluate_predictions(
    df: pd.DataFrame,
    task: str,
    *,
    classes: Sequence[str] | None = None,
    metrics: Sequence[str] | None = None,
    threshold: float = 0.5,
    truth_column: str = TRUTH_COLUMN,
) -> dict[str, float]:
    """Task metrics from logged prediction columns and labels.

    Uses ``score`` (binary), ``proba_<class>`` (multiclass) and ``prediction``
    (labels, regression values) as `Predictor.predict_frame` writes them. Binary label
    metrics apply ``threshold`` to ``score``.
    """
    from caketool.core.config import EvaluationConfig
    from caketool.modeling.evaluator import resolve_metrics

    if len(df) == 0:
        return {}
    resolved = resolve_metrics(task, EvaluationConfig(metrics=list(metrics) if metrics else None))  # type: ignore[arg-type]
    y = df[truth_column].to_numpy()
    inputs: dict[str, np.ndarray] = {}
    if task == "regression":
        inputs["value"] = df["prediction"].to_numpy(dtype=float)
        target = y.astype(float)
    else:
        if classes is None:
            raise ConfigError("classes are needed to evaluate classification predictions")
        classes = [str(c) for c in classes]
        index = {c: i for i, c in enumerate(classes)}
        labels = pd.Series(y).map(lambda v: index.get(str(v)))
        if labels.isna().any():
            unknown = sorted({str(v) for v, i in zip(y, labels, strict=True) if pd.isna(i)})
            raise SchemaError(f"Labels not among the model's classes {classes}: {unknown[:5]}")
        target = labels.to_numpy(dtype=int)
        if task == "binary":
            if "score" not in df.columns:
                raise SchemaError("binary evaluation needs the 'score' column")
            inputs["score"] = df["score"].to_numpy(dtype=float)
            inputs["label"] = (inputs["score"] >= threshold).astype(int)
            inputs["proba"] = np.column_stack([1 - inputs["score"], inputs["score"]])
        else:
            cols = [f"proba_{c}" for c in classes]
            missing = [c for c in cols if c not in df.columns]
            if missing:
                raise SchemaError(f"multiclass evaluation needs columns {missing}")
            inputs["proba"] = df[cols].to_numpy(dtype=float)
            inputs["label"] = inputs["proba"].argmax(axis=1)
    return {m.name: m(target, inputs[m.needs]) for m in resolved}


def performance_over_time(
    predictions: pd.DataFrame,
    truth: pd.DataFrame,
    *,
    on: str | Sequence[str],
    target: str,
    task: str,
    classes: Sequence[str] | None = None,
    freq: str = "W",
    metrics: Sequence[str] | None = None,
    threshold: float = 0.5,
    truth_time_column: str | None = None,
    max_delay: timedelta | str | None = None,
    time_column: str = TIME_COLUMN,
) -> pd.DataFrame:
    """Metrics per period of prediction time.

    Returns one row per period with ``period``, ``n_predictions``, ``n_labeled``,
    ``coverage`` (labeled share) and one column per metric (NaN when a period has no
    labels or the metric is undefined, e.g. AUC with one class).
    """
    if time_column not in predictions.columns:
        raise SchemaError(f"predictions is missing {time_column!r}")
    joined = join_ground_truth(
        predictions,
        truth,
        on=on,
        target=target,
        truth_time_column=truth_time_column,
        max_delay=max_delay,
        time_column=time_column,
    )
    keys = [on] if isinstance(on, str) else list(on)
    preds = predictions.assign(**{time_column: pd.to_datetime(predictions[time_column], utc=True)})
    preds = preds.sort_values(time_column, kind="stable").drop_duplicates(keys, keep="last")

    def period(ts: pd.Series) -> pd.Series:
        return ts.dt.tz_convert(None).dt.to_period(freq)

    totals = preds.groupby(period(preds[time_column])).size()
    rows = []
    groups = dict(list(joined.groupby(period(joined[time_column])))) if len(joined) else {}
    for p, n_pred in totals.items():
        part = groups.get(p, joined.iloc[0:0])
        row: dict[str, object] = {
            "period": p,
            "n_predictions": int(n_pred),
            "n_labeled": len(part),
            "coverage": len(part) / n_pred if n_pred else np.nan,
        }
        row.update(evaluate_predictions(part, task, classes=classes, metrics=metrics, threshold=threshold))
        rows.append(row)
    return pd.DataFrame(rows)
