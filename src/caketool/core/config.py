"""Experiment configuration: one validated object describes a run end to end.

A config is loaded from YAML (or a dict), overridden with ``dotted.key=value`` strings,
validated by Pydantic, and hashed. The hash and the resolved config are stored with every
run, so a run can be reproduced from them.
"""

import hashlib
import json
import re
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
    (needs the ``[gcs]`` extra). ``bigquery`` (``[bigquery]`` extra) reads a ``table``
    (``project.dataset.table``) or the result of a ``query``. ``dbt`` (``[bigquery]`` extra)
    reads the BigQuery relation of a dbt model, seed or snapshot named by ``table`` (or a
    dbt source as ``source_name.table_name``), looked up in the ``manifest`` option (a dbt
    ``manifest.json``, so the relation follows the dbt target it was compiled for). ``format`` ``auto`` picks parquet for ``.parquet``/``.pq``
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
    table: str | None = None
    query: str | None = None
    connection: str | None = None
    options: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_file(self) -> "SourceConfig":
        if self.type == "file":
            if not self.uri:
                raise ValueError("a file source needs a uri")
            if self.table is not None or self.query is not None:
                raise ValueError("a file source takes a uri, not a table or query")
        if self.type == "bigquery":
            if (self.table is None) == (self.query is None):
                raise ValueError("a bigquery source needs exactly one of table or query")
            if self.uri is not None:
                raise ValueError("a bigquery source takes a table or query, not a uri")
        if self.type == "dbt" and (self.table is None or self.uri is not None or self.query is not None):
            raise ValueError("a dbt source needs a table (a dbt model, or source_name.table_name) only")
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


class DerivedFeature(_Section):
    """A column computed from an expression over other columns of the same table.

    ``expr`` uses caketool's portable expression language (see
    `caketool.features.parse_expr`): columns, numbers, strings, ``+ - * /``, comparisons,
    ``and``/``or``/``not``, ``in [...]``, ``a if cond else b`` and a few functions such
    as ``log1p``, ``coalesce`` and ``isnull``. Division by zero gives a missing value.
    """

    name: str = Field(min_length=1)
    expr: str = Field(min_length=1)


class TableConfig(_Section):
    """A related table: where it is and how its rows join the table they describe.

    ``key`` is the table's column that identifies the entity (for example the customer
    id); ``on`` is the matching column of the table its aggregates go into (default: the
    same name as ``key``). ``time_column`` is when each row happened, used to keep only
    rows before the main row's ``as_of`` time. ``derived`` adds columns to this table
    before it is aggregated.
    """

    source: SourceConfig
    key: str
    on: str | None = None
    time_column: str | None = None
    derived: list[DerivedFeature] = Field(default_factory=list)


AggFunc = Literal["count", "mean", "sum", "min", "max", "std", "nunique"]


class AggregationConfig(_Section):
    """Aggregates of a related table's rows per entity.

    One output column per ``column × func × window`` (``count`` without ``columns``
    counts rows), named ``{prefix}_{column}_{func}[_w{window}]``; ``prefix`` defaults to
    the table name. ``where`` keeps only matching rows (an expression). ``windows`` lists
    look-back lengths in the time column's unit (a number, or a duration such as
    ``"90d"`` for datetime columns); ``null`` means all history before ``as_of``.
    ``into`` names another table to aggregate into (two-level aggregation, e.g.
    ``bureau_balance`` into ``bureau``); by default aggregates go into the main table.
    ``key``/``on`` override the table's join columns for this aggregation.
    """

    table: str
    columns: list[str] = Field(default_factory=list)
    funcs: list[AggFunc] = Field(min_length=1)
    where: str | None = None
    windows: list[int | float | str | None] = Field(default_factory=lambda: [None])
    prefix: str | None = None
    into: str | None = None
    key: str | None = None
    on: str | None = None

    @model_validator(mode="after")
    def _check_funcs(self) -> "AggregationConfig":
        if not self.columns and set(self.funcs) != {"count"}:
            raise ValueError("an aggregation without columns can only use the 'count' func")
        if not self.windows:
            raise ValueError("windows must not be empty (use [null] for all history)")
        return self


class EncoderConfig(_Section):
    """An encoder fitted on the target inside the model (training rows only, out of fold).

    ``target``: smoothed target mean per category (``smooth``: ``None`` for automatic).
    ``woe``: weight of evidence per bin (``bins`` quantile bins for numeric columns,
    categories otherwise); binary tasks only. Each column is replaced by
    ``<column>_te`` / ``<column>_woe`` unless ``keep_original``. Feature selection never
    drops an encoder's columns.
    """

    type: Literal["target", "woe"]
    columns: list[str] = Field(min_length=1)
    cv: int = Field(5, ge=2)
    smooth: float | None = None
    bins: int = Field(10, ge=2)
    keep_original: bool = False


class AsOfConfig(_Section):
    """The observation time of each main row: a ``column`` of the main table, or one
    ``value`` for all rows (for example ``0`` when time columns count days relative to
    the application). Related rows count only if their time is strictly before it
    (``inclusive: true`` also keeps rows at exactly ``as_of``). ``granularity: day``
    truncates ``as_of`` to the start of its day (UTC for zoned times; ``floor`` for
    numbers), so a row observed on day D sees events before 00:00 of D: the rule a daily
    feature snapshot built by dbt follows."""

    _omit_when_default: ClassVar[frozenset[str]] = frozenset({"granularity"})

    column: str | None = None
    value: int | float | str | None = None
    inclusive: bool = False
    granularity: Literal["day"] | None = None

    @model_validator(mode="after")
    def _check_one(self) -> "AsOfConfig":
        if (self.column is None) == (self.value is None):
            raise ValueError("as_of needs exactly one of column or value")
        return self


GROUP_NAME = r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)*$"


def _check_aggregations(
    tables: dict[str, "TableConfig"], aggregations: list["AggregationConfig"], where: str
) -> set[str]:
    """Aggregations reference defined tables, and nested ones come first."""
    done: set[str] = set()
    for i, agg in enumerate(aggregations):
        if agg.table not in tables:
            raise ValueError(f"aggregations[{i}]: table {agg.table!r} is not defined in {where}.tables")
        if agg.into is not None:
            if agg.into not in tables:
                raise ValueError(f"aggregations[{i}]: into {agg.into!r} is not defined in {where}.tables")
            if agg.into == agg.table:
                raise ValueError(f"aggregations[{i}]: a table cannot be aggregated into itself")
            if agg.into in done:
                raise ValueError(
                    f"aggregations[{i}]: {agg.table!r} is aggregated into {agg.into!r} after {agg.into!r} "
                    "was already aggregated; list nested aggregations first"
                )
        done.add(agg.table)
    return done


class FeatureGroup(_Section):
    """A named, versioned set of features that teams share through a feature catalog.

    ``entity`` is the column of the main table the group's features describe (for example
    ``user_name``); each table joins on it unless it sets its own ``on``. The group has no
    ``as_of``: an experiment using the group decides the observation time. Aggregation
    columns are named ``{prefix}_...`` with ``prefix`` defaulting to
    ``{group}_{table}`` (dots in the group name become ``_``), so groups never collide.

    A published version never changes: ``hash`` covers everything that affects feature
    values (not ``owner`` or ``description``), and a catalog refuses to publish a different
    definition under an existing version.

    Examples
    --------
    >>> g = FeatureGroup(name="hn.activity", entity="user_name", tables={
    ...     "items": {"source": {"type": "dbt", "table": "stg_hn_items"}, "key": "user_name",
    ...               "time_column": "created_at"}},
    ...     aggregations=[{"table": "items", "funcs": ["count"], "windows": [None, "30d"]}])
    >>> g.ref
    'hn.activity:1'
    """

    name: str = Field(pattern=GROUP_NAME)
    version: int = Field(1, ge=1)
    entity: str = Field(min_length=1)
    owner: str | None = None
    description: str | None = None
    tables: dict[str, TableConfig] = Field(min_length=1)
    aggregations: list[AggregationConfig] = Field(default_factory=list)
    derived: list[DerivedFeature] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check(self) -> "FeatureGroup":
        _check_aggregations(self.tables, self.aggregations, "group")
        if not self.aggregations and not self.derived:
            raise ValueError("a feature group needs aggregations or derived features")
        return self

    @property
    def ref(self) -> str:
        """``name:version``."""
        return f"{self.name}:{self.version}"

    @property
    def hash(self) -> str:
        """SHA-256 of the definition, without ``owner``, ``description`` and where tables are
        read from in one environment (a source's ``connection`` and dbt ``manifest`` option)."""
        data = self.model_dump(mode="json", exclude={"owner", "description"})
        for table in data["tables"].values():
            table["source"].pop("connection", None)
            table["source"].get("options", {}).pop("manifest", None)
        return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class CatalogConfig(_Section):
    """Where feature groups are published: ``backend`` names a catalog plugin.

    ``local`` (default) keeps one YAML file per group version under ``uri`` (a directory,
    or an fsspec URL such as ``gs://bucket/features``; default ``.caketool/features``).
    ``dbt`` reads groups from ``meta.caketool`` of the models in a dbt ``manifest.json``
    (``uri``); it is read-only. ``feast`` keeps groups as feature views in the Feast
    registry at ``uri`` (``feast`` extra; options ``project``, ``table``, ``manifest``,
    ``connection``). ``options`` are passed to the backend.
    """

    backend: str = "local"
    uri: str | None = None
    options: dict[str, Any] = Field(default_factory=dict)


class FeaturesConfig(_Section):
    """Feature engineering: aggregates of related tables and derived columns.

    Features are built before the split from data only (never the target), so they are
    safe to compute on all rows; aggregations are point-in-time when ``as_of`` is set.
    ``engine`` names the engine plugin that runs the aggregations: ``pandas`` (default),
    ``duckdb`` or ``bigquery`` (runs in BigQuery; needs ``connection``, a ``bigquery``
    connection with a ``scratch_dataset``, and bigquery table sources).
    Main-table ``derived`` features are computed after the aggregations and may use them.
    ``encoders`` (target, WOE) are fitted on the target inside the model, on training
    rows only, and saved with it.

    ``groups`` adds published feature groups from the ``catalog`` (see `FeatureGroup`):
    ``name`` for the latest version or ``name:version``. Their tables are named
    ``{group}__{table}`` (for ``tables=`` overrides) and their features join on the group's
    ``entity`` column of the main table; the experiment's own aggregations and derived
    features are added to them.
    """

    _omit_when_default: ClassVar[frozenset[str]] = frozenset({"groups", "catalog"})

    engine: str = "pandas"
    connection: str | None = None
    as_of: AsOfConfig | None = None
    tables: dict[str, TableConfig] = Field(default_factory=dict)
    aggregations: list[AggregationConfig] = Field(default_factory=list)
    derived: list[DerivedFeature] = Field(default_factory=list)
    encoders: list[EncoderConfig] = Field(default_factory=list)
    groups: list[str] = Field(default_factory=list)
    catalog: CatalogConfig | None = None

    @model_validator(mode="after")
    def _check_tables(self) -> "FeaturesConfig":
        _check_aggregations(self.tables, self.aggregations, "features")
        for i, agg in enumerate(self.aggregations):
            if agg.into is None and any(w is not None for w in agg.windows) and self.as_of is None:
                raise ValueError(f"aggregations[{i}]: windows need features.as_of")
        for ref in self.groups:
            name, _, version = ref.partition(":")
            if not re.match(GROUP_NAME, name) or (version and not version.isdigit()):
                raise ValueError(f"groups: {ref!r} is not 'name' or 'name:version'")
        return self


class SelectionStep(BaseModel):
    """One feature selection step: ``type`` names a selector plugin, the other keys are
    its options (for example ``{type: missing, max_rate: 0.95}``)."""

    model_config = ConfigDict(extra="allow")

    type: str


class SelectionConfig(_Section):
    """Feature selection, run on training rows only, in order.

    Built-in steps: ``missing`` (``max_rate``), ``constant`` (``max_share``),
    ``correlation`` (``threshold``), ``stability`` (``max_psi``, needs a time column),
    ``importance`` (null importance: drops features whose importance is not above the
    ``percentile`` of their importance over ``null_runs`` fits on a shuffled target;
    ``keep_top`` keeps the most important; ``params`` overrides model params for these
    fits, e.g. fewer trees).
    Statistics use at most ``max_rows`` training rows (seeded sample). ``keep`` lists
    features no step may drop.
    """

    steps: list[SelectionStep] = Field(default_factory=list)
    max_rows: int = Field(200_000, ge=100)
    keep: list[str] = Field(default_factory=list)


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

    _omit_when_default: ClassVar[frozenset[str]] = frozenset({"connections", "features", "selection"})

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
    features: FeaturesConfig | None = None
    selection: SelectionConfig | None = None

    @model_validator(mode="after")
    def _check_task(self) -> "ExperimentConfig":
        sources = {"data.source": self.data.source}
        if self.features is not None:
            sources.update({f"features.tables.{n}.source": t.source for n, t in self.features.tables.items()})
            if self.features.connection is not None and self.features.connection not in self.connections:
                raise ValueError(f"features.connection {self.features.connection!r} is not defined in connections")
        for where, source in sources.items():
            if source is not None and source.connection is not None and source.connection not in self.connections:
                raise ValueError(f"{where}.connection {source.connection!r} is not defined in connections")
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
