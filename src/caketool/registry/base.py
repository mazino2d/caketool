"""Model registry interface: versions, aliases and promotion gates."""

import math
import re
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from caketool.core.config import PromotionGate
from caketool.core.errors import RegistryError

ALIAS_PATTERN = re.compile(r"^[a-z][a-z0-9_-]{0,63}$")
NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
STANDARD_ALIASES = ("candidate", "staging", "prod")


class ModelVersion(BaseModel):
    """One registered version of a model."""

    name: str
    version: int
    created_at: datetime
    run_id: str | None = None
    experiment: str | None = None
    task: str | None = None
    metrics: dict[str, float] = Field(default_factory=dict)
    primary_metric: str | None = None
    greater_is_better: bool = True
    tags: dict[str, str] = Field(default_factory=dict)
    description: str | None = None
    aliases: list[str] = Field(default_factory=list)
    path: str | None = None

    @property
    def ref(self) -> str:
        return f"{self.name}:{self.version}"


class PromotionResult(BaseModel):
    """Outcome of `ModelRegistry.promote`."""

    name: str
    alias: str
    version: int
    promoted: bool
    previous_version: int | None = None
    reasons: list[str] = Field(default_factory=list)


def parse_ref(ref: str) -> tuple[str, int | None, str | None]:
    """Split ``name``, ``name:3`` or ``name@prod`` into ``(name, version, alias)``.

    A bare name means the latest version.
    """
    if "@" in ref:
        name, _, alias = ref.partition("@")
        if not name or not alias:
            raise RegistryError(f"Invalid model reference {ref!r}")
        return name, None, alias
    if ":" in ref:
        name, _, version = ref.partition(":")
        if not name or not version.isdigit():
            raise RegistryError(f"Invalid model reference {ref!r}; expected name:<version number>")
        return name, int(version), None
    if not ref:
        raise RegistryError("Empty model reference")
    return ref, None, None


def check_name(name: str) -> None:
    if not NAME_PATTERN.match(name):
        raise RegistryError(f"Invalid model name {name!r}: letters, digits, '.', '_' and '-' only")


def check_alias(alias: str) -> None:
    if not ALIAS_PATTERN.match(alias):
        raise RegistryError(f"Invalid alias {alias!r}: lowercase letter first, then [a-z0-9_-]")
    if alias == "latest":
        raise RegistryError("'latest' is reserved: a bare model name already means the latest version")


def evaluate_gate(candidate: ModelVersion, current: ModelVersion | None, gate: PromotionGate) -> list[str]:
    """Return the reasons ``candidate`` fails ``gate`` (empty list: it passes).

    ``gate.metric`` defaults to the version's ``primary_metric``. ``min_value`` is a floor
    for metrics where higher is better and a ceiling otherwise. ``must_beat_current``
    requires a strictly better value than the version currently holding the alias.
    """
    metric = gate.metric or candidate.primary_metric
    if metric is None:
        if gate.min_value is not None or (gate.must_beat_current and current is not None):
            return ["no gate metric: set registry.gate.metric or register with a primary metric"]
        return []
    value = candidate.metrics.get(metric)
    if value is None or math.isnan(value):
        return [f"{candidate.ref} has no value for {metric!r}"]
    higher = candidate.greater_is_better
    reasons = []
    if gate.min_value is not None:
        ok = value >= gate.min_value if higher else value <= gate.min_value
        if not ok:
            word = "below" if higher else "above"
            reasons.append(f"{metric}={value:.6g} is {word} the threshold {gate.min_value:.6g}")
    if gate.must_beat_current and current is not None and current.version != candidate.version:
        cur = current.metrics.get(metric)
        if cur is not None and not math.isnan(cur):
            better = value > cur if higher else value < cur
            if not better:
                reasons.append(f"{metric}={value:.6g} does not beat {current.ref} ({cur:.6g})")
    return reasons


class ModelRegistry(ABC):
    """Stores model versions and the aliases pointing at them."""

    @abstractmethod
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
        """Copy ``model_dir`` (a saved adapter) and ``extra_files`` into a new version."""

    @abstractmethod
    def get_version(self, name: str, version: int) -> ModelVersion: ...

    @abstractmethod
    def latest_version(self, name: str) -> ModelVersion: ...

    @abstractmethod
    def get_alias(self, name: str, alias: str) -> ModelVersion: ...

    @abstractmethod
    def list_versions(self, name: str) -> list[ModelVersion]: ...

    @abstractmethod
    def list_models(self) -> list[str]: ...

    @abstractmethod
    def set_alias(self, name: str, alias: str, version: int) -> None: ...

    @abstractmethod
    def delete_alias(self, name: str, alias: str) -> None: ...

    @abstractmethod
    def alias_history(self, name: str, alias: str | None = None) -> list[dict[str, Any]]: ...

    @abstractmethod
    def version_path(self, name: str, version: int) -> Path:
        """Local directory holding the version's files."""

    def resolve(self, ref: str) -> ModelVersion:
        """``name`` (latest), ``name:3`` or ``name@alias`` → `ModelVersion`."""
        name, version, alias = parse_ref(ref)
        if alias is not None:
            return self.get_alias(name, alias)
        if version is not None:
            return self.get_version(name, version)
        return self.latest_version(name)

    def promote(
        self,
        name: str,
        version: int,
        alias: str = "prod",
        gate: PromotionGate | None = None,
        raise_on_reject: bool = False,
    ) -> PromotionResult:
        """Point ``alias`` at ``version`` if it passes ``gate`` (default: no conditions)."""
        check_alias(alias)
        candidate = self.get_version(name, version)
        try:
            current = self.get_alias(name, alias)
        except RegistryError:
            current = None
        reasons = evaluate_gate(candidate, current, gate or PromotionGate(must_beat_current=False))
        result = PromotionResult(
            name=name,
            alias=alias,
            version=version,
            promoted=not reasons,
            previous_version=current.version if current else None,
            reasons=reasons,
        )
        if reasons:
            if raise_on_reject:
                raise RegistryError(f"Promotion of {candidate.ref} to @{alias} rejected: " + "; ".join(reasons))
            return result
        if current is None or current.version != version:
            self.set_alias(name, alias, version)
        return result

    def load_model(self, ref: str) -> Any:
        """Load the model adapter of a version."""
        from caketool.modeling.adapters import ModelAdapter

        mv = self.resolve(ref)
        return ModelAdapter.load(self.version_path(mv.name, mv.version) / "model")
