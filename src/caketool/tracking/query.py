"""Query helpers: runs as DataFrames, side-by-side comparison, best run."""

from collections.abc import Sequence
from typing import Literal

import pandas as pd

from caketool.core.errors import TrackingError

from .base import RunInfo, Tracker


def runs_to_frame(runs: Sequence[RunInfo]) -> pd.DataFrame:
    """One row per run: id, experiment, name, status, times, ``metrics.*`` and ``params.*``."""
    rows = []
    for r in runs:
        row = {
            "run_id": r.run_id,
            "experiment": r.experiment,
            "name": r.name,
            "status": r.status,
            "start_time": r.start_time,
            "end_time": r.end_time,
            "parent_run_id": r.parent_run_id,
        }
        row.update({f"metrics.{k}": v for k, v in sorted(r.metrics.items())})
        row.update({f"params.{k}": v for k, v in sorted(r.params.items())})
        rows.append(row)
    return pd.DataFrame(rows)


def compare_runs(tracker: Tracker, run_ids: Sequence[str], only_diff: bool = True) -> pd.DataFrame:
    """Params and metrics of several runs as columns (one column per run).

    With ``only_diff``, rows where every run has the same value are dropped.
    """
    runs = [tracker.get_run(r) for r in run_ids]
    data = {}
    for r in runs:
        col = {f"metrics.{k}": v for k, v in r.metrics.items()}
        col.update({f"params.{k}": repr(v) if isinstance(v, (list, dict)) else v for k, v in r.params.items()})
        data[r.run_id] = col
    frame = pd.DataFrame(data).sort_index()
    if only_diff and len(runs) > 1:
        same = frame.astype(str).nunique(axis=1, dropna=False) <= 1
        frame = frame[~same]
    return frame


def best_run(
    tracker: Tracker,
    metric: str,
    experiment: str | None = None,
    mode: Literal["max", "min"] = "max",
    status: Literal["finished"] | None = "finished",
) -> RunInfo:
    """The run with the highest (``max``) or lowest (``min``) latest value of ``metric``."""
    runs = [r for r in tracker.search_runs(experiment=experiment, status=status) if metric in r.metrics]
    runs = [r for r in runs if r.metrics[metric] == r.metrics[metric]]  # drop NaN
    if not runs:
        raise TrackingError(f"No run with metric {metric!r}")
    key = (lambda r: r.metrics[metric]) if mode == "max" else (lambda r: -r.metrics[metric])
    return max(runs, key=key)
