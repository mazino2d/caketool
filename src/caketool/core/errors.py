"""Exception hierarchy. Every error raised on purpose by caketool derives from `CaketoolError`."""


class CaketoolError(Exception):
    """Base class for all caketool errors."""


class ConfigError(CaketoolError):
    """A configuration file or override is invalid."""


class PluginError(CaketoolError):
    """A plugin is not registered, registered twice, or cannot be loaded."""


class DataQualityError(CaketoolError):
    """Input data failed a quality check at the ``error`` level."""


class SchemaError(CaketoolError):
    """Input data does not match the expected schema."""


class RegistryError(CaketoolError):
    """A model registry operation failed (unknown model, version or alias, rejected promotion)."""


class TrackingError(CaketoolError):
    """A tracking operation failed (unknown run, run not active, backend error)."""
