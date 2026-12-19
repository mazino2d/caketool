"""Experiment configuration: one validated object describes a run end to end.

A config is loaded from YAML (or a dict), overridden with ``dotted.key=value`` strings,
validated by Pydantic, and hashed. The hash and the resolved config are stored with every
run, so a run can be reproduced from them.
"""

import hashlib
import json
from pathlib import Path
from typing import Any, ClassVar, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_serializer, model_validator

from .errors import ConfigError
from .seed import DEFAULT_SEED

Task = Literal["binary", "multiclass", "regression"]


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    # Fields added after 2.0.0 that are left out of the resolved config while they hold
    # their default, so configs written before them keep their config hash.
    _omit_when_default: ClassVar[frozenset[str]] = frozenset()

    @model_serializer(mode="wrap")
    def _omit_defaults(self, handler: Any) -> Any:
        data = handler(self)
        for name in self._omit_when_default:
            if name in data and getattr(self, name) == type(self).model_fields[name].get_default(
                call_default_factory=True
            ):
                del data[name]
        return data


class SourceConfig(_Section):
    """Where a dataset is read from. ``type`` names a source plugin.

    ``file`` (built in) reads ``uri``: a local path, or a URL such as ``gs://bucket/x.parquet``
    (needs the ``[gcs]`` extra). ``format`` ``auto`` picks parquet for ``.parquet``/``.pq``
    and for directories, else csv. ``connection`` names an entry of the top-level
    ``connections`` whose options are passed to the reader; ``options`` adds or overrides
    them for this source. An option value ``env:NAME`` is read from the environment
    variable ``NAME`` when the data is opened, so secrets stay out of the config.

    Examples
    --------
    >>> SourceConfig(uri="gs://bucket/train.parquet").type
    'file'
    """

    type: str = "file"
    uri: str | None = None
    format: Literal["auto", "csv", "parquet"] = "auto"
    connection: str | None = None
    options: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_file(self) -> "SourceConfig":
        if self.type == "file" and not self.uri:
            raise ValueError("a file source needs a uri")
        return self


class ConnectionConfig(_Section):
    """A named connection shared by sources: a ``type`` and its options.

    ``storage`` connections hold filesystem options for file sources (for example a
    GCS ``project`` or ``token``). Option values ``env:NAME`` are read from the
    environment when the data is opened.
    """

    type: str
    options: dict[str, Any] = Field(default_factory=dict)


class DataConfig(_Section):
    """Where the data is and what its columns mean.

    ``features`` ``None`` means every column except ``target``, ``id_columns``,
    ``time_column``, ``group_column`` and ``drop_columns``.

    The data comes from ``source`` (see `SourceConfig`) or, as a shorthand for a file
    source, ``path`` and ``format``; set one or the other.

    ``checks`` names the data quality checks to run (``None``: the default set);
    ``check_params`` passes options per check, e.g. ``{"missing_rate": {"warn": 0.5}}``;
    ``fail_on`` decides which level stops a pipeline.
    """

    _omit_when_default: ClassVar[frozenset[str]] = frozenset({"source"})

    path: str | None = None
    format: Literal["auto", "csv", "parquet"] = "auto"
    source: SourceConfig | None = None
    target: str
    features: list[str] | None = None
    id_columns: list[str] = Field(default_factory=list)
    time_column: str | None = None
    group_column: str | None = None
    drop_columns: list[str] = Field(default_factory=list)
    checks: list[str] | None = None
    check_params: dict[str, dict[str, Any]] = Field(default_factory=dict)
    fail_on: Literal["error", "warn", "never"] = "error"

    @model_validator(mode="after")
    def _check_roles(self) -> "DataConfig":
        if self.source is not None and (self.path is not None or self.format != "auto"):
            raise ValueError("set data.source or data.path/data.format, not both")
        special = [self.target, *self.id_columns, *self.drop_columns]
        special += [c for c in (self.time_column, self.group_column) if c]
        if self.features is not None:
            overlap = sorted(set(self.features) & set(special))
            if overlap:
                raise ValueError(f"features overlap with target/id/time/group/drop columns: {overlap}")
        if self.target in self.id_columns or self.target in self.drop_columns:
            raise ValueError(f"target {self.target!r} is also listed in id_columns or drop_columns")
        return self


class SplitConfig(_Section):
    """How to hold out data. ``method`` names a splitter plugin; ``None`` picks
    ``stratified`` for classification and ``random`` for regression.

    ``test_size`` and ``valid_size`` are fractions of all rows; ``cutoff`` (for the ``time``
    method) is an ISO timestamp: rows at or after it go to test.
    """

    method: str | None = None
    test_size: float = Field(0.2, gt=0, lt=1)
    valid_size: float = Field(0.0, ge=0, lt=1)
    n_splits: int = Field(5, ge=2)
    cutoff: str | None = None
    shuffle: bool = True

    @model_validator(mode="after")
    def _check_sizes(self) -> "SplitConfig":
        if self.test_size + self.valid_size >= 1:
            raise ValueError("test_size + valid_size must be below 1")
        return self


class ModelConfig(_Section):
    """Which model to train. ``type`` names a model adapter plugin.

    For ``type: sklearn``, ``estimator`` is the import path of the estimator class, e.g.
    ``sklearn.ensemble.HistGradientBoostingClassifier``.

    Preprocessing (fitted on training rows only): ``categorical`` encodes non-numeric
    columns (``auto``: one-hot for estimators that cannot take NaN, such as linear
    models, ordinal otherwise); ``impute`` fills numeric NaN with the training median
    (``auto``: only when the estimator cannot take NaN); ``scale`` standardises numeric
    columns.

    ``target_transform`` (regression only): ``log1p`` fits the model on ``log(1 + y)``
    and maps predictions back with ``exp(p) - 1``, so predictions and metrics stay on
    the original scale (use the ``rmsle`` metric to score on the log scale).
    """

    type: str = "sklearn"
    estimator: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    early_stopping_rounds: int | None = Field(None, ge=1)
    categorical: Literal["auto", "ordinal", "onehot"] = "auto"
    impute: Literal["auto", "always", "never"] = "auto"
    scale: bool = False
    target_transform: Literal["none", "log1p"] = "none"


class TuningConfig(_Section):
    """Hyperparameter search. ``search_space`` maps a param to a spec such as
    ``{"type": "int", "low": 2, "high": 8}``; the backend defines the spec format."""

    enabled: bool = False
    backend: str = "optuna"
    n_trials: int = Field(20, ge=1)
    timeout: float | None = Field(None, gt=0)
    metric: str | None = None
    direction: Literal["maximize", "minimize"] | None = None
    search_space: dict[str, dict[str, Any]] = Field(default_factory=dict)


class EvaluationConfig(_Section):
    """Metrics to compute. ``None`` uses the task defaults; ``primary_metric`` drives
    tuning, model comparison and promotion gates; ``threshold`` turns binary scores into
    labels for label metrics (accuracy, f1, …)."""

    metrics: list[str] | None = None
    primary_metric: str | None = None
    threshold: float = Field(0.5, gt=0, lt=1)


class TrackingConfig(_Section):
    """Where runs are recorded. ``backend`` names a tracker plugin."""

    backend: str = "local"
    uri: str = ".caketool"
    experiment: str | None = None
    tags: dict[str, str] = Field(default_factory=dict)


class PromotionGate(_Section):
    """Conditions a model version must meet before taking an alias."""

    metric: str | None = None
    min_value: float | None = None
    must_beat_current: bool = True


class RegistryConfig(_Section):
    """Where model versions are stored. ``backend`` names a registry plugin."""

    backend: str = "local"
    uri: str = ".caketool"
    model_name: str | None = None
    gate: PromotionGate = Field(default_factory=PromotionGate)


class ExperimentConfig(_Section):
    """Root configuration of a run.

    Examples
    --------
    >>> cfg = ExperimentConfig(name="churn", task="binary", data={"target": "churned"})
    >>> cfg.split.method
    'stratified'
    """

    _omit_when_default: ClassVar[frozenset[str]] = frozenset({"connections"})

    name: str = Field(min_length=1)
    task: Task
    seed: int = Field(DEFAULT_SEED, ge=0, lt=2**32)
    description: str | None = None
    data: DataConfig
    split: SplitConfig = Field(default_factory=SplitConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    tuning: TuningConfig = Field(default_factory=TuningConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    registry: RegistryConfig = Field(default_factory=RegistryConfig)
    connections: dict[str, ConnectionConfig] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_task(self) -> "ExperimentConfig":
        source = self.data.source
        if source is not None and source.connection is not None and source.connection not in self.connections:
            raise ValueError(f"data.source.connection {source.connection!r} is not defined in connections")
        if self.split.method is None:
            default = "random" if self.task == "regression" else "stratified"
            object.__setattr__(self.split, "method", default)
        elif self.task == "regression" and self.split.method == "stratified":
            raise ValueError("split.method 'stratified' needs a classification task; use 'random' for regression")
        if self.model.target_transform != "none" and self.task != "regression":
            raise ValueError("model.target_transform applies to regression tasks only")
        return self

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible dict of the resolved config (defaults included)."""
        return self.model_dump(mode="json")

    def config_hash(self) -> str:
        """SHA-256 of the canonical JSON of the resolved config. Same config, same hash."""
        return config_hash(self)


def _parse_override(item: str) -> tuple[list[str], Any]:
    key, sep, raw = item.partition("=")
    key = key.strip()
    if not sep or not key:
        raise ConfigError(f"Override {item!r} must look like 'dotted.key=value'")
    parts = key.split(".")
    if any(not p for p in parts):
        raise ConfigError(f"Override key {key!r} has an empty segment")
    try:
        value = yaml.safe_load(raw) if raw.strip() else None
    except yaml.YAMLError as e:
        raise ConfigError(f"Override {item!r}: value is not valid YAML: {e}") from e
    return parts, value


def apply_overrides(data: dict[str, Any], overrides: list[str] | tuple[str, ...]) -> dict[str, Any]:
    """Return a copy of ``data`` with ``dotted.key=value`` overrides applied.

    Values are parsed as YAML: ``3`` is an int, ``0.1`` a float, ``true`` a bool,
    ``[a, b]`` a list, ``null`` None. Missing intermediate keys are created.

    Raises
    ------
    ConfigError
        If an override is malformed or would descend into a non-mapping value.
    """
    result = json.loads(json.dumps(data, default=str))
    for item in overrides:
        parts, value = _parse_override(item)
        node = result
        for i, part in enumerate(parts[:-1]):
            child = node.setdefault(part, {})
            if not isinstance(child, dict):
                raise ConfigError(f"Override {item!r}: {'.'.join(parts[: i + 1])} is not a mapping")
            node = child
        node[parts[-1]] = value
    return result


def _format_validation_error(err: ValidationError) -> str:
    lines = []
    for e in err.errors():
        loc = ".".join(str(p) for p in e["loc"]) or "<root>"
        lines.append(f"  {loc}: {e['msg']}")
    return "Invalid config:\n" + "\n".join(lines)


def load_config(
    source: str | Path | dict[str, Any] | ExperimentConfig, overrides: list[str] | tuple[str, ...] = ()
) -> ExperimentConfig:
    """Load and validate an experiment config.

    Parameters
    ----------
    source : str, Path, dict or ExperimentConfig
        A YAML file path, a mapping, or an existing config (copied, then overridden).
    overrides : list of str
        ``dotted.key=value`` strings applied before validation, e.g.
        ``["model.params.max_depth=6", "seed=7"]``.

    Returns
    -------
    ExperimentConfig

    Raises
    ------
    ConfigError
        If the file is missing or not a YAML mapping, an override is malformed, or
        validation fails (the message lists every invalid field).
    """
    if isinstance(source, ExperimentConfig):
        data = source.to_dict()
    elif isinstance(source, dict):
        data = source
    else:
        path = Path(source)
        if not path.is_file():
            raise ConfigError(f"Config file not found: {path}")
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except yaml.YAMLError as e:
            raise ConfigError(f"Config file {path} is not valid YAML: {e}") from e
        if data is None:
            data = {}
        if not isinstance(data, dict):
            raise ConfigError(f"Config file {path} must contain a mapping at the top level")
    data = apply_overrides(data, overrides)
    try:
        return ExperimentConfig.model_validate(data)
    except ValidationError as e:
        raise ConfigError(_format_validation_error(e)) from e


def save_config(config: ExperimentConfig, path: str | Path) -> Path:
    """Write the resolved config (defaults included) to ``path`` as YAML."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config.to_dict(), sort_keys=False), encoding="utf-8")
    return path


def config_hash(config: ExperimentConfig) -> str:
    """SHA-256 of the canonical JSON (sorted keys) of the resolved config."""
    canonical = json.dumps(config.to_dict(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
