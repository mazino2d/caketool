"""Hyperparameter tuning hook. Tuners are registered under the ``tuner`` plugin kind.

Search space format (per parameter)::

    max_depth: {type: int, low: 2, high: 8}
    learning_rate: {type: float, low: 0.01, high: 0.3, log: true}
    subsample: {type: float, low: 0.5, high: 1.0, step: 0.1}
    booster: {type: categorical, choices: [gbtree, dart]}
"""

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, Field

from caketool.core.deps import require_dependencies
from caketool.core.errors import ConfigError
from caketool.core.registry import plugins

Objective = Callable[[dict[str, Any]], float]


class TuningResult(BaseModel):
    best_params: dict[str, Any]
    best_value: float
    n_trials: int
    trials: list[dict[str, Any]] = Field(default_factory=list)


def validate_search_space(space: dict[str, dict[str, Any]]) -> None:
    """Raise `ConfigError` for a malformed search space."""
    if not space:
        raise ConfigError("tuning.search_space is empty")
    for name, spec in space.items():
        kind = spec.get("type")
        if kind in ("int", "float"):
            if "low" not in spec or "high" not in spec:
                raise ConfigError(f"search_space.{name}: {kind} needs low and high")
            if spec["low"] > spec["high"]:
                raise ConfigError(f"search_space.{name}: low > high")
            if spec.get("log") and spec["low"] <= 0:
                raise ConfigError(f"search_space.{name}: log scale needs low > 0")
            unknown = set(spec) - {"type", "low", "high", "log", "step"}
        elif kind == "categorical":
            if not spec.get("choices"):
                raise ConfigError(f"search_space.{name}: categorical needs a non-empty choices list")
            unknown = set(spec) - {"type", "choices"}
        else:
            raise ConfigError(f"search_space.{name}: type must be int, float or categorical, got {kind!r}")
        if unknown:
            raise ConfigError(f"search_space.{name}: unknown keys {sorted(unknown)}")


class Tuner(ABC):
    """Search hyperparameters that optimise ``objective(params) -> score``."""

    @abstractmethod
    def optimize(
        self,
        objective: Objective,
        search_space: dict[str, dict[str, Any]],
        n_trials: int,
        direction: Literal["maximize", "minimize"],
        seed: int,
        timeout: float | None = None,
    ) -> TuningResult: ...


@plugins.register("tuner", "optuna")
class OptunaTuner(Tuner):
    """TPE search with Optuna, seeded for reproducible trial sequences."""

    @require_dependencies("optuna")
    def optimize(self, objective, search_space, n_trials, direction, seed, timeout=None):  # type: ignore[no-untyped-def]
        import optuna

        validate_search_space(search_space)
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        def suggest(trial: "optuna.Trial") -> dict[str, Any]:
            params = {}
            for name, spec in search_space.items():
                kind = spec["type"]
                if kind == "int":
                    params[name] = trial.suggest_int(
                        name,
                        int(spec["low"]),
                        int(spec["high"]),
                        step=int(spec.get("step", 1)),
                        log=bool(spec.get("log")),
                    )
                elif kind == "float":
                    params[name] = trial.suggest_float(
                        name, float(spec["low"]), float(spec["high"]), step=spec.get("step"), log=bool(spec.get("log"))
                    )
                else:
                    params[name] = trial.suggest_categorical(name, list(spec["choices"]))
            return params

        study = optuna.create_study(direction=direction, sampler=optuna.samplers.TPESampler(seed=seed))
        study.optimize(lambda t: objective(suggest(t)), n_trials=n_trials, timeout=timeout)
        done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        if not done:
            raise ConfigError("No tuning trial completed (every objective value was NaN or failed)")
        return TuningResult(
            best_params=dict(study.best_params),
            best_value=float(study.best_value),
            n_trials=len(study.trials),
            trials=[{"number": t.number, "params": t.params, "value": t.value} for t in done],
        )
