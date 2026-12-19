"""Model bundle: everything needed to score new data, in one directory.

A bundle holds the fitted adapter (preprocessing + estimator), the feature `DataSchema`
inferred at training time, the drift reference profile (when there is one) and
metadata: model name and version, task, metrics, lineage to the training run.

A registry version directory is already a bundle, so `ModelBundle.load` reads both a
registry version and a directory written by `ModelBundle.export`::

    <dir>/model/          saved adapter
    <dir>/schema.json     feature schema (optional)
    <dir>/reference.json  drift reference profile (optional)
    <dir>/config.yaml     training config (optional)
    <dir>/bundle.json     metadata (exported bundle) or version.json (registry version)
"""

import json
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from caketool.core.errors import SchemaError
from caketool.data.schema import DataSchema
from caketool.modeling.adapters import ModelAdapter
from caketool.registry.base import ModelRegistry, ModelVersion

BUNDLE_FILE = "bundle.json"


class BundleMetadata(BaseModel):
    """Descriptive metadata of a bundle."""

    name: str | None = None
    version: int | None = None
    run_id: str | None = None
    task: str
    features: list[str]
    classes: list[str] | None = None
    metrics: dict[str, float] = Field(default_factory=dict)
    primary_metric: str | None = None
    threshold: float | None = None
    tags: dict[str, str] = Field(default_factory=dict)
    created_at: datetime | None = None
    caketool_version: str | None = None

    @property
    def ref(self) -> str:
        if self.name is None:
            return "unregistered"
        return self.name if self.version is None else f"{self.name}:{self.version}"


def _read_threshold(path: Path) -> float | None:
    cfg = path / "config.yaml"
    if not cfg.exists():
        return None
    data = yaml.safe_load(cfg.read_text(encoding="utf-8")) or {}
    value = (data.get("evaluation") or {}).get("threshold")
    return None if value is None else float(value)


@dataclass
class ModelBundle:
    """A fitted model with its schema, reference profile and metadata.

    Examples
    --------
    >>> bundle = ModelBundle.from_registry("churn@prod")  # doctest: +SKIP
    >>> bundle.export("dist/churn")  # doctest: +SKIP
    """

    model: ModelAdapter
    metadata: BundleMetadata
    schema: DataSchema | None = None
    reference: dict[str, Any] | None = None
    config_text: str | None = None

    def __repr__(self) -> str:
        return f"ModelBundle(ref={self.ref!r}, task={self.metadata.task!r}, features={len(self.metadata.features)})"

    @property
    def ref(self) -> str:
        return self.metadata.ref

    @property
    def config(self) -> Any:
        """The training `ExperimentConfig`, if the bundle carries ``config.yaml``."""
        if self.config_text is None:
            return None
        from caketool.core.config import load_config

        return load_config(yaml.safe_load(self.config_text) or {})

    @property
    def task(self) -> str:
        return self.metadata.task

    # -- construction -------------------------------------------------------------------

    @classmethod
    def from_model(
        cls,
        model: ModelAdapter,
        schema: DataSchema | None = None,
        *,
        name: str | None = None,
        version: int | None = None,
        **metadata: Any,
    ) -> "ModelBundle":
        """Wrap a fitted adapter (e.g. ``TrainResult.model``) without going through a registry."""
        from caketool import __version__

        meta = BundleMetadata(
            name=name,
            version=version,
            task=model.task,
            features=model.feature_names_,
            classes=None if model.classes_ is None else [str(c) for c in model.classes_],
            caketool_version=__version__,
            **metadata,
        )
        return cls(model=model, metadata=meta, schema=schema)

    @classmethod
    def load(cls, path: str | Path) -> "ModelBundle":
        """Read an exported bundle or a registry version directory."""
        path = Path(path)
        if not (path / "model").is_dir():
            raise SchemaError(f"{path} is not a model bundle (no model/ directory)")
        model = ModelAdapter.load(path / "model")
        schema = None
        if (path / "schema.json").exists():
            schema = DataSchema.model_validate_json((path / "schema.json").read_text(encoding="utf-8"))
        reference = None
        if (path / "reference.json").exists():
            reference = json.loads((path / "reference.json").read_text(encoding="utf-8"))
        config_text = (path / "config.yaml").read_text(encoding="utf-8") if (path / "config.yaml").exists() else None

        if (path / BUNDLE_FILE).exists():
            meta = BundleMetadata.model_validate_json((path / BUNDLE_FILE).read_text(encoding="utf-8"))
        else:
            base = cls.from_model(model).metadata
            if (path / "version.json").exists():
                mv = ModelVersion.model_validate_json((path / "version.json").read_text(encoding="utf-8"))
                base = base.model_copy(
                    update={
                        "name": mv.name,
                        "version": mv.version,
                        "run_id": mv.run_id,
                        "metrics": mv.metrics,
                        "primary_metric": mv.primary_metric,
                        "tags": mv.tags,
                        "created_at": mv.created_at,
                        "caketool_version": mv.tags.get("caketool.version", base.caketool_version),
                    }
                )
            meta = base.model_copy(update={"threshold": _read_threshold(path)})
        return cls(model=model, metadata=meta, schema=schema, reference=reference, config_text=config_text)

    @classmethod
    def from_registry(cls, ref: str, registry: ModelRegistry | str | Path | None = None) -> "ModelBundle":
        """Load ``name``, ``name:3`` or ``name@prod`` from a registry (default: local ``.caketool``)."""
        reg = resolve_registry(registry)
        mv = reg.resolve(ref)
        return cls.load(reg.version_path(mv.name, mv.version))

    # -- export -------------------------------------------------------------------------

    def export(self, path: str | Path, overwrite: bool = False) -> Path:
        """Write the bundle to directory ``path``; returns it."""
        path = Path(path)
        if path.exists() and any(path.iterdir()):
            if not overwrite:
                raise FileExistsError(f"{path} is not empty; pass overwrite=True to replace it")
            shutil.rmtree(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save(path / "model")
        if self.schema is not None:
            (path / "schema.json").write_text(self.schema.model_dump_json(indent=2), encoding="utf-8")
        if self.reference is not None:
            (path / "reference.json").write_text(json.dumps(self.reference, indent=2, default=str), encoding="utf-8")
        if self.config_text is not None:
            (path / "config.yaml").write_text(self.config_text, encoding="utf-8")
        (path / BUNDLE_FILE).write_text(self.metadata.model_dump_json(indent=2), encoding="utf-8")
        return path


def resolve_registry(registry: ModelRegistry | str | Path | None) -> ModelRegistry:
    """A registry object, a local registry path, or ``None`` (local ``.caketool``)."""
    if isinstance(registry, ModelRegistry):
        return registry
    from caketool.registry.local import LocalRegistry

    return LocalRegistry(registry if registry is not None else ".caketool")
