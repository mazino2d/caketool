"""Core building blocks: configuration, plugin registry, seeding, environment capture,
errors, logging and optional-dependency helpers."""

from .config import (
    DataConfig,
    EvaluationConfig,
    ExperimentConfig,
    ModelConfig,
    PromotionGate,
    RegistryConfig,
    SplitConfig,
    Task,
    TrackingConfig,
    TuningConfig,
    apply_overrides,
    config_hash,
    load_config,
    save_config,
)
from .deps import check_dependencies, import_object, require_dependencies
from .env import capture_environment, git_info
from .errors import (
    CaketoolError,
    ConfigError,
    DataQualityError,
    PluginError,
    RegistryError,
    SchemaError,
    TrackingError,
)
from .logging import get_logger, set_verbosity
from .registry import PluginRegistry, build_plugin, get_plugin, list_plugins, plugins, register
from .seed import seed_everything

__all__ = [
    "CaketoolError",
    "ConfigError",
    "DataConfig",
    "DataQualityError",
    "EvaluationConfig",
    "ExperimentConfig",
    "ModelConfig",
    "PluginError",
    "PluginRegistry",
    "PromotionGate",
    "RegistryConfig",
    "RegistryError",
    "SchemaError",
    "SplitConfig",
    "Task",
    "TrackingConfig",
    "TrackingError",
    "TuningConfig",
    "apply_overrides",
    "build_plugin",
    "capture_environment",
    "check_dependencies",
    "config_hash",
    "get_logger",
    "get_plugin",
    "git_info",
    "import_object",
    "list_plugins",
    "load_config",
    "plugins",
    "register",
    "require_dependencies",
    "save_config",
    "seed_everything",
    "set_verbosity",
]
