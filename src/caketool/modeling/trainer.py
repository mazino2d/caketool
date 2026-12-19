"""Trainer: config + DataFrame → checked, split, (tuned), fitted, evaluated, tracked model.

Order of operations, all inside one tracked run:

1. fingerprint the dataset, build the configured features (``features``: aggregates of
   related tables and derived columns, never from the target) and run data quality
   checks (``data.fail_on``);
2. split (``split.method``) and check the parts for id/group overlap and time order;
3. select features on training rows only (``selection``) and infer the feature schema
   from the training rows;
4. tune hyperparameters on validation rows or CV folds (never on test), if enabled;
5. cross-validate (``kfold``), fit the final model, evaluate train/valid/test;
6. store model, schema, split, quality report, drift reference profile and feature
   importance as artifacts.
"""

import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from caketool.core.config import ExperimentConfig
from caketool.core.errors import ConfigError
from caketool.core.logging import get_logger
from caketool.core.registry import build_plugin
from caketool.data.checks import QualityReport, check_split, run_checks
from caketool.data.io import data_source, feature_columns
from caketool.data.schema import DataSchema
from caketool.data.splitters import Split, make_split
from caketool.features.build import FeatureBuild, TableInput, build_features
from caketool.features.selection import SelectionContext, SelectionResult, select_features
from caketool.monitoring.reference import ReferenceProfile
from caketool.tracking.base import Tracker
from caketool.tracking.run import Run, start_run

from .adapters import ModelAdapter, build_model
from .evaluator import Evaluator, aggregate_folds
from .tuning import TuningResult

logger = get_logger(__name__)

_BOOSTERS = ("xgboost", "lightgbm")


@dataclass
class TrainResult:
    """Everything a training run produced."""

    run_id: str
    model: ModelAdapter
    metrics: dict[str, float]
    split: Split
    schema: DataSchema
    quality: QualityReport
    features: list[str]
    params: dict[str, Any]
    cv_metrics: dict[str, float] = field(default_factory=dict)
    tuning: TuningResult | None = None
    feature_build: FeatureBuild | None = None
    selection: SelectionResult | None = None


def feature_report(
    candidates: list[str],
    train_rows: np.ndarray,
    df: pd.DataFrame,
    build: FeatureBuild | None,
    selection: SelectionResult | None,
    importance: pd.Series | None,
    model: ModelAdapter,
) -> dict[str, Any]:
    """One record per candidate feature: origin, kept or dropped (step and reason),
    training missing rate, final-model importance and, for WOE-encoded columns, IV."""
    origins = {}
    if build is not None:
        origins = {f["name"]: f for f in build.plan.describe()}
    iv = getattr(getattr(model, "encoders_", None), "iv_", {}) or {}
    dropped = selection.dropped if selection is not None else {}
    train = df.iloc[train_rows]
    rows = []
    for name in candidates:
        origin = origins.get(name, {"kind": "input"})
        rows.append(
            {
                "name": name,
                "origin": origin.get("kind", "input"),
                "table": origin.get("table"),
                "func": origin.get("func"),
                "window": origin.get("window"),
                "kept": name not in dropped,
                "step": dropped.get(name, {}).get("step"),
                "reason": dropped.get(name, {}).get("reason"),
                "missing_rate": float(train[name].isna().mean()) if len(train) else None,
                "importance": None if importance is None or name not in importance.index else float(importance[name]),
                "iv": iv.get(name),
            }
        )
    return {
        "candidates": len(candidates),
        "kept": sum(r["kept"] for r in rows),
        "features": rows,
    }


class Trainer:
    """Train a model as described by an `ExperimentConfig`.

    Parameters
    ----------
    config : ExperimentConfig
    tracker : Tracker, optional
        Default: built from ``config.tracking``.

    Examples
    --------
    >>> result = Trainer(cfg).fit(df)  # doctest: +SKIP
    >>> result.metrics["test.auc"]  # doctest: +SKIP
    """

    def __init__(self, config: ExperimentConfig, tracker: Tracker | None = None) -> None:
        self.config = config
        self.tracker = tracker
        self.evaluator = Evaluator(config.task, config.evaluation)

    # -- helpers ------------------------------------------------------------------------

    def _xy(self, df: pd.DataFrame, positions: np.ndarray, features: list[str]) -> tuple[pd.DataFrame, pd.Series]:
        part = df.iloc[positions]
        return part[features], part[self.config.data.target]

    def _fit(
        self,
        params: dict[str, Any],
        train: tuple[pd.DataFrame, pd.Series],
        valid: tuple[pd.DataFrame, pd.Series] | None,
    ) -> ModelAdapter:
        # encoders on the columns present: the importance step fits on candidates only
        specs = self.config.features.encoders if self.config.features is not None else []
        encoders = []
        for spec in specs:
            columns = [c for c in spec.columns if c in train[0].columns]
            if columns:
                encoders.append(spec if columns == spec.columns else spec.model_copy(update={"columns": columns}))
        model = build_model(
            self.config.model,
            self.config.task,
            seed=self.config.seed,
            params=params,
            encoders=encoders or None,
        )
        if valid is not None and len(valid[0]):
            return model.fit(train[0], train[1], valid[0], valid[1])
        return model.fit(train[0], train[1])

    def _fold_scores(
        self, df: pd.DataFrame, split: Split, features: list[str], params: dict[str, Any]
    ) -> tuple[list[dict[str, float]], list[int]]:
        scores, best_iters = [], []
        for tr, va in split.folds:
            fold_valid = self._xy(df, va, features)
            model = self._fit(params, self._xy(df, tr, features), fold_valid)
            scores.append(self.evaluator.evaluate(model, *fold_valid))
            if model.best_iteration_ is not None:
                best_iters.append(model.best_iteration_)
        return scores, best_iters

    def _tune(
        self, run: Run, df: pd.DataFrame, split: Split, features: list[str], base: dict[str, Any]
    ) -> TuningResult:
        cfg = self.config.tuning
        primary = self.evaluator.primary
        metric_name = cfg.metric or primary.name
        if metric_name != primary.name:
            raise ConfigError("tuning.metric must equal evaluation.primary_metric (or be omitted)")
        direction = cfg.direction or ("maximize" if primary.greater_is_better else "minimize")
        if not split.folds and len(split.valid) == 0:
            raise ConfigError("Tuning needs validation rows: set split.valid_size > 0 or split.method: kfold")
        train = self._xy(df, split.train, features)
        valid = self._xy(df, split.valid, features) if len(split.valid) else None
        trial_no = 0

        def objective(trial_params: dict[str, Any]) -> float:
            nonlocal trial_no
            trial_no += 1
            params = {**base, **trial_params}
            with start_run(name=f"trial-{trial_no}", tags={"kind": "tuning-trial"}) as child:
                child.log_params({"trial": trial_params})
                if split.folds:
                    scores, _ = self._fold_scores(df, split, features, params)
                    value = float(np.nanmean([s[primary.name] for s in scores]))
                else:
                    assert valid is not None
                    model = self._fit(params, train, valid)
                    value = self.evaluator.evaluate(model, *valid)[primary.name]
                child.log_metrics({primary.name: value})
            return value

        tuner = build_plugin("tuner", cfg.backend)
        result = tuner.optimize(
            objective, cfg.search_space, cfg.n_trials, direction, seed=self.config.seed, timeout=cfg.timeout
        )
        run.log_metrics({f"tuning.best.{primary.name}": result.best_value})
        run.log_dict(result.model_dump(), "tuning.json")
        return result

    # -- main entry point ---------------------------------------------------------------

    def fit(
        self,
        df: pd.DataFrame | None = None,
        run_name: str | None = None,
        tags: dict[str, str] | None = None,
        tables: dict[str, TableInput] | None = None,
    ) -> TrainResult:
        """Run the full training procedure; returns a `TrainResult`.

        ``tables`` replaces configured ``features.tables`` sources by name with
        DataFrames or `Source` objects.

        Raises
        ------
        DataQualityError
            If quality or split checks fail at the ``data.fail_on`` level.
        """
        cfg = self.config
        if tables and cfg.features is None:
            raise ConfigError("tables were given but the config has no features section")
        source_info = None
        if df is None:
            source = data_source(cfg.data, cfg.connections)
            source_info = source.describe()
            df = source.read()
        with start_run(cfg, tracker=self.tracker, name=run_name, tags={"kind": "train", **(tags or {})}) as run:
            if source_info is not None:
                run.log_params({"data.source": source_info.model_dump(mode="json", exclude={"version"})})
                run.log_dict(source_info.model_dump(mode="json"), "source.json")
            run.log_dataset(df, "full")
            build = None
            if cfg.features is not None:
                build = build_features(df, cfg.features, cfg.connections, tables)
                df = build.frame
                params: dict[str, Any] = {"engine": build.engine, "count": len(build.features)}
                if build.groups:
                    params["groups"] = [g.ref for g in build.groups]
                run.log_params({"features": params})
                run.log_dict(build.to_dict(), "features.json")
                if build.features:
                    run.log_dataset(df[build.features], "features")
            quality = run_checks(df, cfg.data, cfg.task)
            split = make_split(df, cfg)
            parts = split.apply(df)
            quality = quality.merge(check_split(parts, cfg.data, time_ordered=split.method == "time"))
            run.log_dict(quality.model_dump(), "quality.json")
            if quality.results:
                logger.info("Data quality findings:\n%s", quality.summary("warn"))
            quality.raise_if_failed(cfg.data.fail_on)

            run.log_params({"split": {**split.sizes, "folds": len(split.folds), "fingerprint": split.fingerprint()}})
            with tempfile.TemporaryDirectory() as tmp:
                arrays = {"train": split.train, "valid": split.valid, "test": split.test}
                for i, (tr, va) in enumerate(split.folds):
                    arrays[f"fold{i}_train"], arrays[f"fold{i}_valid"] = tr, va
                np.savez_compressed(Path(tmp) / "split.npz", **arrays)
                run.log_artifact(Path(tmp) / "split.npz", "split.npz")

            features = feature_columns(df, cfg.data)
            if build is not None and cfg.data.features is not None:
                features += [f for f in build.features if f not in features]
            candidates = list(features)
            selection = None
            if cfg.selection is not None and cfg.selection.steps:
                rows = df.iloc[split.train]
                context = SelectionContext(
                    y=rows[cfg.data.target],
                    time=rows[cfg.data.time_column] if cfg.data.time_column else None,
                    task=cfg.task,
                    seed=cfg.seed,
                    fit_model=lambda X, y, **o: self._fit({**cfg.model.params, **o}, (X, y), None),
                )
                # encoder inputs are the encoders' to handle: selection never drops them
                encoders = cfg.features.encoders if cfg.features is not None else []
                encoded = [c for e in encoders for c in e.columns if c in features]
                protect = [c for c in dict.fromkeys(encoded) if c not in cfg.selection.keep]
                sel_cfg = cfg.selection.model_copy(update={"keep": [*cfg.selection.keep, *protect]})
                selection = select_features(rows[features], sel_cfg, context)
                features = selection.kept
                run.log_params({"selection": {"kept": len(selection.kept), "dropped": len(selection.dropped)}})
                run.log_dict(selection.to_dict(), "selection.json")
            train = self._xy(df, split.train, features)
            valid = self._xy(df, split.valid, features)
            test = self._xy(df, split.test, features)
            schema = DataSchema.infer(train[0])
            run.log_dict(schema.model_dump(mode="json"), "schema.json")

            params = dict(cfg.model.params)
            tuning = None
            if cfg.tuning.enabled:
                tuning = self._tune(run, df, split, features, params)
                params.update(tuning.best_params)

            cv_metrics: dict[str, float] = {}
            if split.folds:
                scores, best_iters = self._fold_scores(df, split, features, params)
                cv_metrics = aggregate_folds(scores)
                run.log_metrics(cv_metrics)
                if best_iters and cfg.model.type in _BOOSTERS and cfg.model.early_stopping_rounds:
                    # No validation rows left for the final fit: use the CV-average stopping point.
                    params["n_estimators"] = int(np.mean(best_iters)) + 1

            model = self._fit(params, train, valid if len(valid[0]) else None)
            run.log_params({"final_params": params})
            if model.best_iteration_ is not None:
                run.log_metrics({"best_iteration": model.best_iteration_})

            metrics = self.evaluator.evaluate_parts(model, {"train": train, "valid": valid, "test": test})
            run.log_metrics(metrics)

            with tempfile.TemporaryDirectory() as tmp:
                run.log_artifact(model.save(Path(tmp) / "model"), "model")
            # Drift reference: training features; scores from the most out-of-sample part.
            score_part = next(part for part in (test, valid, train) if len(part[0]))
            reference = ReferenceProfile.from_frame(train[0], scores=model.predict_score(score_part[0]))
            run.log_dict(reference.model_dump(mode="json"), "reference.json")

            importance = model.feature_importance()
            if importance is not None:
                run.log_frame(
                    importance.rename_axis("feature").reset_index(name="importance"), "feature_importance.csv"
                )
            if build is not None or selection is not None or cfg.features is not None:
                report = feature_report(candidates, split.train, df, build, selection, importance, model)
                run.log_dict(report, "feature_report.json")

            return TrainResult(
                run_id=run.run_id,
                model=model,
                metrics=metrics,
                split=split,
                schema=schema,
                quality=quality,
                features=features,
                params=params,
                cv_metrics=cv_metrics,
                tuning=tuning,
                feature_build=build,
                selection=selection,
            )
