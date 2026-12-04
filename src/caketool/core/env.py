"""Capture the runtime environment of a run: Python, OS, package versions and git state."""

import platform
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

# Packages whose versions decide whether a run can be reproduced bit for bit.
DEFAULT_PACKAGES = (
    "caketool",
    "numpy",
    "pandas",
    "scikit-learn",
    "scipy",
    "xgboost",
    "lightgbm",
    "optuna",
    "pyarrow",
)


def package_versions(packages: tuple[str, ...] | list[str] = DEFAULT_PACKAGES) -> dict[str, str]:
    """Return ``{distribution: version}`` for the installed ones among ``packages``."""
    out: dict[str, str] = {}
    for name in packages:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            continue
    return out


def _git(args: list[str], cwd: Path) -> str | None:
    try:
        result = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=5, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def git_info(path: str | Path | None = None) -> dict[str, Any] | None:
    """Return ``{"sha", "branch", "dirty"}`` for the git work tree containing ``path``.

    Returns ``None`` outside a work tree or when git is not installed. The remote URL is
    not captured: it can embed credentials.
    """
    cwd = Path(path) if path is not None else Path.cwd()
    sha = _git(["rev-parse", "HEAD"], cwd)
    if sha is None:
        return None
    branch = _git(["rev-parse", "--abbrev-ref", "HEAD"], cwd)
    status = _git(["status", "--porcelain", "--untracked-files=no"], cwd)
    return {"sha": sha, "branch": branch, "dirty": bool(status)}


def capture_environment(
    packages: tuple[str, ...] | list[str] = DEFAULT_PACKAGES, path: str | Path | None = None
) -> dict[str, Any]:
    """Snapshot the environment for run metadata.

    Returns
    -------
    dict
        ``python``, ``implementation``, ``platform``, ``machine``, ``packages`` and ``git``
        (``None`` outside a git work tree). All values are JSON-serialisable.
    """
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "executable": sys.executable,
        "packages": package_versions(packages),
        "git": git_info(path),
    }
