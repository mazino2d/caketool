"""Model adapters: one interface over scikit-learn, XGBoost and LightGBM.

An adapter owns the whole path from a feature DataFrame to predictions: preprocessing
(`TabularPreprocessor`, fitted on training rows only), label encoding for classification,
the estimator, and early stopping on a validation set. Adapters are registered under the
``model`` plugin kind and built from `ModelConfig` with `build_model`.

Classification labels can be any hashable values; ``classes_`` lists them sorted, and
``predict_proba`` columns follow that order. For binary tasks the positive class is
``classes_[1]``.
"""

import inspect
import json
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from caketool.core.config import ModelConfig, Task
from caketool.core.deps import import_object, require_dependencies
from caketool.core.errors import ConfigError, SchemaError
from caketool.core.logging import get_logger
from caketool.core.registry import get_plugin, plugins

from .preprocess import TabularPreprocessor

logger = get_logger(__name__)

MODEL_FILE = "model.joblib"
META_FILE = "adapter.json"


def _allows_nan(estimator: Any) -> bool:
    try:
        from sklearn.utils import get_tags

        return bool(get_tags(estimator).input_tags.allow_nan)
    except (ImportError, AttributeError):  # scikit-learn < 1.6
        tags = getattr(estimator, "_get_tags", lambda: {})()
        return bool(tags.get("allow_nan", False))


class ModelAdapter(ABC):
    """Base adapter. Subclasses build the estimator and run the fit.

    Parameters
    ----------
    task : {"binary", "multiclass", "regression"}
    params : dict
        Estimator hyperparameters.
    seed : int
        Passed to the estimator's random state.
    early_stopping_rounds : int, optional
        Stop when the validation score has not improved for this many rounds (only when
        a validation set is given to `fit` and the backend supports it).
    categorical, impute, scale
        Preprocessing options, see `ModelConfig`.
    target_transform : {"none", "log1p"}
        Regression only: fit on ``log1p(y)``, predict ``expm1``.
    encoders : list of EncoderConfig or dict, optional
        Target/WOE encoders fitted on the training target (out of fold) before
        preprocessing; see `caketool.features.encoders`.
    """

    name: str = "base"
    native_nan: bool = True

    def __init__(
        self,
        task: Task,
        params: dict[str, Any] | None = None,
        seed: int = 42,
        early_stopping_rounds: int | None = None,
        categorical: str = "auto",
        impute: str = "auto",
        scale: bool = False,
        target_transform: str = "none",
        encoders: list[Any] | None = None,
        **_: Any,
    ) -> None:
        self.task = task
        self.params = dict(params or {})
        self.seed = seed
        self.early_stopping_rounds = early_stopping_rounds
        self.categorical = categorical
        self.impute = impute
        self.scale = scale
        if target_transform not in ("none", "log1p"):
            raise ConfigError(f"Unknown target_transform {target_transform!r}")
        if target_transform != "none" and task != "regression":
            raise ConfigError("target_transform applies to regression tasks only")
        self.target_transform = target_transform
        from caketool.core.config import EncoderConfig

        self.encoder_specs = [EncoderConfig.model_validate(e) for e in (encoders or [])]
        self.encoders_: Any = None
        self.input_features_: list[str] | None = None
        self.estimator_: Any = None
        self.preprocessor_: TabularPreprocessor | None = None
        self.label_encoder_: LabelEncoder | None = None
        self.best_iteration_: int | None = None

    # -- subclass hooks -----------------------------------------------------------------

    @abstractmethod
    def _build(self) -> Any:
        """Return an unfitted estimator."""

    def _fit_estimator(
        self, est: Any, X: np.ndarray, y: np.ndarray, X_valid: np.ndarray | None, y_valid: np.ndarray | None
    ) -> Any:
        if X_valid is not None and self.early_stopping_rounds:
            logger.info("%s does not support early stopping on a validation set; training on train only", self.name)
        return est.fit(X, y)

    def _estimator_allows_nan(self, est: Any) -> bool:
        return self.native_nan

    def _estimator_input(self, Xt: np.ndarray) -> Any:
        """The preprocessed matrix in the form the estimator gets at fit and predict."""
        return Xt

    # -- public API ---------------------------------------------------------------------

    @property
    def is_classifier(self) -> bool:
        return self.task in ("binary", "multiclass")

    @property
    def classes_(self) -> np.ndarray | None:
        return None if self.label_encoder_ is None else self.label_encoder_.classes_

    @property
    def feature_names_(self) -> list[str]:
        """Input feature columns, in training order."""
        self._check_fitted()
        assert self.preprocessor_ is not None
        inputs = getattr(self, "input_features_", None)  # None for models saved before 2.1
        return list(inputs) if inputs else list(self.preprocessor_.feature_names_in_)

    def _encode(self, X: pd.DataFrame) -> pd.DataFrame:
        encoders = getattr(self, "encoders_", None)
        return X if encoders is None else encoders.transform(X)

    def get_params(self) -> dict[str, Any]:
        """Hyperparameters as given (not including estimator defaults)."""
        return dict(self.params)

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series | np.ndarray,
        X_valid: pd.DataFrame | None = None,
        y_valid: pd.Series | np.ndarray | None = None,
    ) -> "ModelAdapter":
        """Fit preprocessing, labels and estimator on ``(X, y)``; ``(X_valid, y_valid)``
        is used only for early stopping."""
        if len(X) == 0:
            raise SchemaError("Cannot fit on zero rows")
        y = np.asarray(y)
        self.input_features_ = [str(c) for c in X.columns]
        yv = np.asarray(y_valid) if y_valid is not None else None
        if self.encoder_specs:
            from caketool.features.encoders import FeatureEncoders

            if self.is_classifier:
                y_codes = LabelEncoder().fit_transform(y)
            else:
                y_codes = np.log1p(np.asarray(y, dtype=float)) if self._log_target else np.asarray(y, dtype=float)
            self.encoders_ = FeatureEncoders(self.encoder_specs, self.task, seed=self.seed)
            X = self.encoders_.fit_transform(X, y_codes)
            X_valid = self.encoders_.transform(X_valid) if X_valid is not None else None
        else:
            self.encoders_ = None
        est = self._build()
        allows_nan = self._estimator_allows_nan(est)
        categorical = self.categorical if self.categorical != "auto" else ("ordinal" if allows_nan else "onehot")
        impute = {"always": True, "never": False}.get(self.impute, not allows_nan)
        self.preprocessor_ = TabularPreprocessor(categorical=categorical, impute=impute, scale=self.scale).fit(X)
        Xt = self._estimator_input(self.preprocessor_.transform(X))
        Xv = self._estimator_input(self.preprocessor_.transform(X_valid)) if X_valid is not None else None
        if self._log_target:
            y = self._forward(y, "training")
            yv = self._forward(yv, "validation") if yv is not None else None
        if self.is_classifier:
            self.label_encoder_ = LabelEncoder().fit(y)
            n_classes = len(self.label_encoder_.classes_)
            if n_classes < 2:
                raise SchemaError(f"Classification needs at least 2 classes in training data, found {n_classes}")
            if self.task == "binary" and n_classes != 2:
                raise SchemaError(f"Binary task needs exactly 2 classes, found {n_classes}")
            y = self.label_encoder_.transform(y)
            if yv is not None:
                unknown = set(np.unique(yv)) - set(self.label_encoder_.classes_)
                if unknown:
                    raise SchemaError(f"Validation labels not seen in training: {sorted(map(str, unknown))}")
                yv = self.label_encoder_.transform(yv)
        self.estimator_ = self._fit_estimator(est, Xt, y, Xv, yv)
        return self

    @property
    def _log_target(self) -> bool:
        return getattr(self, "target_transform", "none") == "log1p"  # models saved before 2.0.0b2

    @staticmethod
    def _forward(y: np.ndarray, part: str) -> np.ndarray:
        y = np.asarray(y, dtype=float)
        if (y <= -1).any():
            raise SchemaError(f"target_transform log1p needs {part} targets > -1")
        return np.log1p(y)

    def _check_fitted(self) -> None:
        if self.estimator_ is None or self.preprocessor_ is None:
            raise SchemaError(f"{type(self).__name__} is not fitted")

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Preprocessed feature matrix as the estimator sees it."""
        self._check_fitted()
        assert self.preprocessor_ is not None
        return self.preprocessor_.transform(self._encode(X))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Labels (classification, original values) or predictions (regression)."""
        self._check_fitted()
        raw = np.asarray(self.estimator_.predict(self._estimator_input(self.transform(X))))
        if self.is_classifier:
            assert self.label_encoder_ is not None
            return self.label_encoder_.inverse_transform(raw.astype(int).ravel())
        out = raw.ravel().astype(float)
        return np.expm1(out) if self._log_target else out

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Class probabilities, shape ``(n, n_classes)``, columns in ``classes_`` order."""
        self._check_fitted()
        if not self.is_classifier:
            raise ConfigError("predict_proba is only available for classification tasks")
        return np.asarray(self.estimator_.predict_proba(self._estimator_input(self.transform(X))), dtype=float)

    def predict_score(self, X: pd.DataFrame) -> np.ndarray:
        """One score per row: positive-class probability (binary), max probability
        (multiclass) or the prediction (regression)."""
        if self.task == "binary":
            return self.predict_proba(X)[:, 1]
        if self.task == "multiclass":
            return self.predict_proba(X).max(axis=1)
        return self.predict(X)

    def feature_importance(self) -> pd.Series | None:
        """Importance per input feature (encoded columns summed back), if available."""
        self._check_fitted()
        values = getattr(self.estimator_, "feature_importances_", None)
        if values is None:
            coef = getattr(self.estimator_, "coef_", None)
            if coef is None:
                return None
            values = np.abs(np.atleast_2d(coef)).sum(axis=0)
        assert self.preprocessor_ is not None
        out_names = self.preprocessor_.feature_names_out_
        if len(values) != len(out_names):
            return None
        series = pd.Series(np.asarray(values, dtype=float), index=out_names)
        groups = {}
        for col in self.preprocessor_.onehot_cols_:
            prefix = f"{col}_"
            groups.update({n: str(col) for n in out_names if n.startswith(prefix)})
        encoded = getattr(getattr(self, "encoders_", None), "output_columns_", {})
        groups = {n: encoded.get(g, g) for n, g in groups.items()}
        groups.update({n: src for n, src in encoded.items() if n not in groups})
        return series.groupby(lambda n: groups.get(n, n)).sum().sort_values(ascending=False)

    # -- persistence --------------------------------------------------------------------

    def save(self, path: str | Path) -> Path:
        """Write the fitted adapter to directory ``path`` (``model.joblib`` + ``adapter.json``)."""
        self._check_fitted()
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path / MODEL_FILE)
        meta = {
            "adapter": self.name,
            "class": f"{type(self).__module__}:{type(self).__qualname__}",
            "task": self.task,
            "params": self.params,
            "features": self.feature_names_,
            "classes": None if self.classes_ is None else [str(c) for c in self.classes_],
            "best_iteration": self.best_iteration_,
            "target_transform": getattr(self, "target_transform", "none"),
        }
        (path / META_FILE).write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
        return path

    @staticmethod
    def load(path: str | Path) -> "ModelAdapter":
        """Load an adapter written by `save`."""
        obj = joblib.load(Path(path) / MODEL_FILE)
        if not isinstance(obj, ModelAdapter):
            raise SchemaError(f"{path} does not contain a caketool model adapter")
        return obj


# -- scikit-learn ---------------------------------------------------------------------------

_SKLEARN_DEFAULTS = {
    "binary": "sklearn.ensemble.HistGradientBoostingClassifier",
    "multiclass": "sklearn.ensemble.HistGradientBoostingClassifier",
    "regression": "sklearn.ensemble.HistGradientBoostingRegressor",
}


@plugins.register("model", "sklearn")
class SklearnAdapter(ModelAdapter):
    """Any scikit-learn compatible estimator, given by import path.

    ``estimator`` defaults to HistGradientBoosting (classifier or regressor). The seed is
    passed as ``random_state`` when the estimator accepts it and it is not set in params.
    """

    name = "sklearn"

    def __init__(self, task: Task, estimator: str | None = None, **kwargs: Any) -> None:
        super().__init__(task, **kwargs)
        self.estimator = estimator or _SKLEARN_DEFAULTS[task]

    def _build(self) -> Any:
        try:
            cls = import_object(self.estimator)
        except (ImportError, AttributeError) as e:
            raise ConfigError(f"Cannot import estimator {self.estimator!r}: {e}") from e
        params = dict(self.params)
        try:
            est = cls(**params)
        except TypeError as e:
            raise ConfigError(f"Invalid params for {self.estimator}: {e}") from e
        if "random_state" in est.get_params() and "random_state" not in params:
            est.set_params(random_state=self.seed)
        if self.is_classifier and not hasattr(est, "predict_proba"):
            raise ConfigError(f"{self.estimator} has no predict_proba; caketool classifiers need probabilities")
        return est

    def _estimator_allows_nan(self, est: Any) -> bool:
        return _allows_nan(est)


# -- XGBoost --------------------------------------------------------------------------------


@plugins.register("model", "xgboost")
class XGBoostAdapter(ModelAdapter):
    """XGBoost ``XGBClassifier`` / ``XGBRegressor`` with early stopping on the validation set."""

    name = "xgboost"

    @require_dependencies("xgboost")
    def _build(self) -> Any:
        import xgboost as xgb

        params = {"random_state": self.seed, "n_jobs": -1, **self.params}
        if self.early_stopping_rounds:
            params.setdefault("early_stopping_rounds", self.early_stopping_rounds)
        cls = xgb.XGBRegressor if self.task == "regression" else xgb.XGBClassifier
        try:
            return cls(**params)
        except TypeError as e:
            raise ConfigError(f"Invalid XGBoost params: {e}") from e

    def _fit_estimator(self, est, X, y, X_valid, y_valid):  # type: ignore[no-untyped-def]
        if X_valid is None:
            if est.get_params().get("early_stopping_rounds"):
                est.set_params(early_stopping_rounds=None)
            return est.fit(X, y, verbose=False)
        est.fit(X, y, eval_set=[(X_valid, y_valid)], verbose=False)
        best = getattr(est, "best_iteration", None)
        self.best_iteration_ = int(best) if best is not None else None
        return est


# -- LightGBM -------------------------------------------------------------------------------


@plugins.register("model", "lightgbm")
class LightGBMAdapter(ModelAdapter):
    """LightGBM ``LGBMClassifier`` / ``LGBMRegressor`` with early stopping on the validation set."""

    name = "lightgbm"

    @require_dependencies("lightgbm")
    def _build(self) -> Any:
        import lightgbm as lgb

        params = {"random_state": self.seed, "n_jobs": -1, "verbosity": -1, **self.params}
        cls = lgb.LGBMRegressor if self.task == "regression" else lgb.LGBMClassifier
        try:
            return cls(**params)
        except TypeError as e:
            raise ConfigError(f"Invalid LightGBM params: {e}") from e

    def _estimator_input(self, Xt: np.ndarray) -> pd.DataFrame:
        # LightGBM < 4.7 records "Column_N" feature names even for arrays, so sklearn warns
        # at predict. Named frames on both sides avoid that; names drop JSON characters,
        # which LightGBM rejects.
        assert self.preprocessor_ is not None
        names, seen = [], set()
        for i, n in enumerate(self.preprocessor_.feature_names_out_):
            name = re.sub(r"[^0-9A-Za-z_]+", "_", str(n)) or f"f{i}"
            if name in seen:
                name = f"{name}_{i}"
            seen.add(name)
            names.append(name)
        return pd.DataFrame(Xt, columns=names)

    def _fit_estimator(self, est, X, y, X_valid, y_valid):  # type: ignore[no-untyped-def]
        import lightgbm as lgb

        if X_valid is None:
            return est.fit(X, y)
        callbacks = (
            [lgb.early_stopping(self.early_stopping_rounds, verbose=False)] if self.early_stopping_rounds else []
        )
        if "eval_X" in inspect.signature(est.fit).parameters:  # LightGBM >= 4.7
            est.fit(X, y, eval_X=(X_valid,), eval_y=(y_valid,), callbacks=callbacks)
        else:
            est.fit(X, y, eval_set=[(X_valid, y_valid)], callbacks=callbacks)
        best = getattr(est, "best_iteration_", None)
        self.best_iteration_ = int(best) if best else None
        return est


def build_model(
    config: ModelConfig,
    task: Task,
    seed: int = 42,
    params: dict[str, Any] | None = None,
    encoders: list[Any] | None = None,
) -> ModelAdapter:
    """Build the adapter named by ``config.type``; ``params`` override ``config.params``."""
    cls = get_plugin("model", config.type)
    return cls(
        task=task,
        estimator=config.estimator,
        params={**config.params, **(params or {})},
        seed=seed,
        early_stopping_rounds=config.early_stopping_rounds,
        categorical=config.categorical,
        impute=config.impute,
        scale=config.scale,
        target_transform=config.target_transform,
        encoders=encoders,
    )
