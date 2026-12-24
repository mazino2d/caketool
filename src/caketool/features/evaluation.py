"""Does a new feature help? Baseline vs baseline + new features, on the same folds.

`evaluate_features` builds the experiment's features once, then trains the configured
model twice per cross-validation fold (same seed, same rows): without the new features
(baseline) and with them (candidate). It reports the primary metric per fold, the mean
difference and its standard deviation across folds, how many folds improved, and for
each new feature its importance in the candidate models, missing rate and stability
(PSI between the earliest and latest quarter of rows by ``data.time_column``).
"""

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from caketool.core.config import ExperimentConfig
from caketool.core.errors import ConfigError
from caketool.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class FeatureEvaluation:
    """Result of `evaluate_features`."""

    metric: str
    greater_is_better: bool
    baseline: list[float]
    candidate: list[float]
    new_features: list[dict[str, Any]]
    baseline_features: int
    candidate_features: int
    rows: int
    bytes_processed: int | None = None
    groups: list[str] = field(default_factory=list)

    @property
    def deltas(self) -> np.ndarray:
        return np.asarray(self.candidate) - np.asarray(self.baseline)

    @property
    def delta_mean(self) -> float:
        return float(np.mean(self.deltas))

    @property
    def delta_std(self) -> float:
        return float(np.std(self.deltas, ddof=1)) if len(self.deltas) > 1 else 0.0

    @property
    def wins(self) -> int:
        """Folds where the candidate is better."""
        sign = 1 if self.greater_is_better else -1
        return int(np.sum(sign * self.deltas > 0))

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "delta_mean": self.delta_mean,
            "delta_std": self.delta_std,
            "wins": self.wins,
            "folds": len(self.baseline),
        }

    def summary(self) -> str:
        better = "higher" if self.greater_is_better else "lower"
        lines = [
            f"{self.rows} rows, {len(self.baseline)} folds, {self.metric} ({better} is better)",
            f"baseline  {np.mean(self.baseline):.5f} ± {np.std(self.baseline, ddof=1):.5f}  "
            f"({self.baseline_features} features)",
            f"candidate {np.mean(self.candidate):.5f} ± {np.std(self.candidate, ddof=1):.5f}  "
            f"({self.candidate_features} features)",
            f"delta     {self.delta_mean:+.5f} ± {self.delta_std:.5f}, better in {self.wins}/{len(self.baseline)} folds",
        ]
        if self.bytes_processed is not None:
            lines.append(f"feature build scanned {self.bytes_processed / 1e6:.1f} MB")
        lines.append("new feature                                   importance  missing    psi")
        for f in self.new_features:
            imp = "-" if f["importance"] is None else f"{f['importance']:.4f}"
            psi = "-" if f["psi"] is None else f"{f['psi']:.3f}"
            lines.append(f"  {f['name']:<44}{imp:>10}  {f['missing_rate']:>7.1%}  {psi:>5}")
        return "\n".join(lines)


def _psi(early: pd.Series, late: pd.Series, bins: int = 10) -> float | None:
    from caketool.monitoring.drift import psi

    a = pd.to_numeric(early, errors="coerce").dropna().to_numpy(float)
    b = pd.to_numeric(late, errors="coerce").dropna().to_numpy(float)
    if len(a) < bins or len(b) < bins:
        return None
    edges = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    return float(psi(np.histogram(a, edges)[0] + 0.5, np.histogram(b, edges)[0] + 0.5))


def _folds(df: pd.DataFrame, config: ExperimentConfig, n: int) -> list[tuple[np.ndarray, np.ndarray]]:
    from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold

    rows = np.arange(len(df))
    if config.data.group_column:
        groups = df[config.data.group_column].astype(str).to_numpy()
        return list(GroupKFold(n_splits=n).split(rows, groups=groups))
    if config.task in ("binary", "multiclass"):
        y = df[config.data.target].to_numpy()
        return list(StratifiedKFold(n_splits=n, shuffle=True, random_state=config.seed).split(rows, y))
    return list(KFold(n_splits=n, shuffle=True, random_state=config.seed).split(rows))


def resolve_new(new: list[str], build: Any, available: list[str]) -> list[str]:
    """Feature names for ``new``: feature names, or feature groups (name or ref) of the build."""
    from caketool.core.config import FeaturesConfig

    from .catalog import expand_groups
    from .dbt_export import _OneGroup
    from .plan import build_plan

    names: list[str] = []
    groups = {g.name: g for g in (build.groups if build is not None else [])}
    groups.update({g.ref: g for g in groups.values()})
    for item in new:
        if item in groups:
            group = groups[item]
            config, _ = expand_groups(FeaturesConfig(as_of={"value": 0}, groups=[group.ref]), _OneGroup(group))
            names += build_plan(config).output_names
        elif item in available:
            names.append(item)
        else:
            raise ConfigError(f"{item!r} is neither a feature nor a feature group of the experiment")
    return list(dict.fromkeys(names))


def evaluate_features(
    config: ExperimentConfig,
    new: list[str],
    df: pd.DataFrame | None = None,
    tables: dict[str, Any] | None = None,
    folds: int = 5,
) -> FeatureEvaluation:
    """Compare the experiment with and without ``new`` features on the same folds.

    Parameters
    ----------
    config : ExperimentConfig
        The experiment with every feature (baseline + new).
    new : list of str
        New features: names, or feature groups of ``config.features.groups``.
    df : DataFrame, optional
        Main table (default: ``config.data``'s source).
    tables : dict, optional
        Related tables replacing configured sources.
    folds : int
        Cross-validation folds (grouped by ``data.group_column`` if set, else stratified
        for classification).
    """
    from caketool.data.io import data_source, feature_columns
    from caketool.modeling.evaluator import Evaluator
    from caketool.modeling.trainer import Trainer

    from .build import build_features

    if folds < 2:
        raise ConfigError("folds must be at least 2")
    if df is None:
        df = data_source(config.data, config.connections).read()
    # Same result whatever order the rows come in (a warehouse query has none): sort by content.
    order = np.argsort(pd.util.hash_pandas_object(df, index=False).to_numpy(), kind="stable")
    df = df.iloc[order].reset_index(drop=True)
    build = None
    if config.features is not None:
        build = build_features(df, config.features, config.connections, tables)
        df = build.frame
    features = feature_columns(df, config.data)
    if build is not None and config.data.features is not None:
        features += [f for f in build.features if f not in features]
    names = resolve_new(new, build, features)
    missing = [n for n in names if n not in features]
    if missing:
        raise ConfigError(f"New features not among the experiment's features: {missing[:5]}")
    baseline = [f for f in features if f not in names]
    if not baseline:
        raise ConfigError("Nothing is left for the baseline: every feature is new")

    trainer = Trainer(config)
    evaluator = Evaluator(config.task, config.evaluation)
    primary = evaluator.primary
    target = config.data.target
    params = dict(config.model.params)
    scores: dict[str, list[float]] = {"baseline": [], "candidate": []}
    importance: dict[str, list[float]] = {n: [] for n in names}
    for i, (tr, va) in enumerate(_folds(df, config, folds)):
        train, valid = df.iloc[tr], df.iloc[va]
        for kind, cols in (("baseline", baseline), ("candidate", features)):
            model = trainer._fit(params, (train[cols], train[target]), (valid[cols], valid[target]))
            scores[kind].append(float(evaluator.evaluate(model, valid[cols], valid[target])[primary.name]))
            if kind == "candidate":
                imp = model.feature_importance()
                if imp is not None:
                    total = float(imp.abs().sum()) or 1.0
                    for n in names:
                        importance[n].append(float(abs(imp.get(n, 0.0))) / total)
        logger.info("fold %d: baseline %.5f candidate %.5f", i, scores["baseline"][-1], scores["candidate"][-1])

    early = late = None
    if config.data.time_column and config.data.time_column in df.columns:
        order = df[config.data.time_column].rank(method="first").to_numpy()
        quarter = max(1, len(df) // 4)
        early = df[order <= quarter]
        late = df[order > len(df) - quarter]
    report = [
        {
            "name": n,
            "importance": float(np.mean(importance[n])) if importance[n] else None,
            "missing_rate": float(df[n].isna().mean()),
            "psi": _psi(early[n], late[n]) if early is not None and late is not None else None,
        }
        for n in names
    ]
    return FeatureEvaluation(
        metric=primary.name,
        greater_is_better=primary.greater_is_better,
        baseline=scores["baseline"],
        candidate=scores["candidate"],
        new_features=report,
        baseline_features=len(baseline),
        candidate_features=len(features),
        rows=len(df),
        bytes_processed=getattr(build, "bytes_processed", None),
        groups=[g.ref for g in build.groups] if build is not None else [],
    )
