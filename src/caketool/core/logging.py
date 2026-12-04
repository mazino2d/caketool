"""Package logger. caketool never configures the root logger; it logs under ``caketool.*``."""

import logging

_ROOT = "caketool"


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a logger under the ``caketool`` namespace.

    Parameters
    ----------
    name : str, optional
        Sub-name, e.g. ``"tracking"`` gives ``caketool.tracking``. A name that already
        starts with ``caketool`` (such as a module's ``__name__``) is used as is.

    Returns
    -------
    logging.Logger
    """
    if not name:
        return logging.getLogger(_ROOT)
    if name == _ROOT or name.startswith(_ROOT + "."):
        return logging.getLogger(name)
    return logging.getLogger(f"{_ROOT}.{name}")


def set_verbosity(level: int | str = logging.INFO) -> None:
    """Send caketool logs to stderr at ``level``. Meant for scripts, notebooks and the CLI."""
    logger = logging.getLogger(_ROOT)
    logger.setLevel(level)
    if not any(getattr(h, "_caketool", False) for h in logger.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        handler._caketool = True  # type: ignore[attr-defined]
        logger.addHandler(handler)
